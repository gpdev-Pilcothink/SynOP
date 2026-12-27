# 10. E/S de modèles (GGUF & Safetensors), accélération HuggingFace, parité PyTorch & benchmarks matériels

SynOP sépare les **formats de poids de production de premier ordre** (**GGUF** et **Safetensors**) des **formats d'importation hérités subordonnés** (`.pt`, `.pth`, `.bin`, `.h5`), offre une accélération Rust en 1 ligne pour les modèles HuggingFace/PyTorch actifs, impose une exécution agnostique du matériel (`accel()`), et fournit des benchmarks matériels vérifiés sur 7 générations NVIDIA accompagnés d'une CI multi-OS.

---

## 1. Formats de checkpoints et de poids de modèles

SynOP standardise le stockage des modèles de production autour de deux formats primaires sans pickle et sûrs en mémoire, et traite les exports hérités spécifiques aux frameworks comme des formats d'importation subordonnés.

### 1.1 Formats primaires (principaux — recommandés pour tous les pipelines)

| Format | Rôle principal | Propriétés clés | Points d'entrée SynOP |
| :--- | :--- | :--- | :--- |
| **GGUF (v3 mmap)** | Inférence quantifiée, edge & serving local | `mmap` zéro-copie, blocs quantifiés natifs `Q4_0` / `Q4_K_M` / `Q8_0` / `FP8` / `NVFP4`, tokenizer & métadonnées intégrés, RAM hôte minimale | `synop_io::GgufReader`, `synop.io`, `synop.serve` |
| **Safetensors** | Entraînement pleine précision & BF16/FP16, fine-tuning, poids LLM fragmentés | Sûreté mémoire sans pickle, fichier unique (`model.safetensors`) & fragmenté (`model.safetensors.index.json`), `F32`/`F64`/`F16`/`BF16`/`I64`/`I32`/`I16`/`I8`/`U8`/`BOOL` | `synop.load("model.safetensors")`, `synop.load_safetensors_file(...)`, `synop.from_pretrained(dir)` |

```python
import synop

# Primary 1: Load a single or sharded Safetensors HuggingFace directory (zero-dependency)
bundle = synop.from_pretrained("./Qwen2.5-7B-Instruct")
print(bundle.architecture, bundle.num_tensors, bundle.num_parameters)

# Primary 2: Load a standalone Safetensors weight file directly
weights = synop.load("model.safetensors", map_location="auto")
```

### 1.2 Formats d'importation subordonnés / hérités (sous-formats de compatibilité)

Les formats hérités sont pris en charge pour **importer des checkpoints existants** dans SynOP sans nécessiter l'installation de frameworks externes ; pour l'entraînement ou le serving en production, convertissez les poids importés en **Safetensors** ou **GGUF**.

| Sous-format | Origine | Mécanisme de prise en charge dans SynOP | Remarques |
| :--- | :--- | :--- | :--- |
| **`.pt` / `.pth`** | Archives ZIP PyTorch `torch.save` | `Unpickler` restreint sans dépendance (`synop.io_pytorch`, routé automatiquement via `synop.load`) | Reconstruit `F32`/`F64`/`F16`/`BF16`/`I64`/`Bool` & les vues à pas (strided) directement en `synop.Tensor` sans importer `torch` |
| **`.bin`** | Fichiers hérités HuggingFace `pytorch_model.bin` (unique & fragmenté `pytorch_model.bin.index.json`) | Détection automatique par `synop.from_pretrained(dir)` et `synop.load(...)` | Préférez `model.safetensors` dès qu'il est disponible |
| **`.h5` / `.hdf5`** | Archives HDF5 Keras / TensorFlow / scientifiques | Importation subordonnée via extraction standard de tenseurs HDF5 vers `synop.from_numpy(...)` / `synop.from_dlpack(...)` | Exportez vers `.safetensors` ou `.gguf` une fois ingéré |

```python
import synop

# Subordinate import: read a PyTorch .pt/.pth/.bin checkpoint with zero `torch` dependency
sd = synop.load("legacy_checkpoint.pt", map_location="cpu")
model.load_state_dict(sd, strict=True)
```

---

## 2. Accélération Rust en direct pour HuggingFace & PyTorch (`synop.accelerate`)

Plutôt que de dupliquer les écosystèmes HuggingFace Hub, tokenizer et `datasets`, SynOP permet aux utilisateurs de charger des modèles et des jeux de données avec les outils HuggingFace standard et de les accélérer immédiatement en 1 ligne :

```python
import synop
import synop.nn as snn

# 1. Convert any live PyTorch / HuggingFace nn.Module into Rust-accelerated SynOP layers
s_model = synop.accelerate(hf_or_pt_model, device="auto")
print(s_model.synop_report)  # converted_layers, acceleration_ratio, layer_map

# 2. Stream a HuggingFace datasets.Dataset directly into synop.Tensor batches
loader = synop.data.from_hf_dataset(hf_dataset, batch_size=8, columns=["inputs", "labels"])

# 3. Train natively on Rust Tape autograd with synop.optim
s_model.train()
opt = synop.optim.AdamW(s_model.parameters(), lr=1e-3)
loss_fn = snn.CrossEntropyLoss()
for batch in loader:
    opt.zero_grad()
    loss = loss_fn(s_model(batch["inputs"]), batch["labels"])
    loss.backward()
    opt.step()
```

- Reconnaît automatiquement les conventions de normalisation/blocs HuggingFace (`LlamaRMSNorm`, `Qwen2RMSNorm`, `MistralRMSNorm`, `GemmaRMSNorm`) ainsi que `Linear`, `LayerNorm`, `Embedding`, `RNNCell`/`LSTMCell`/`GRUCell` (avec BPTT sur `Tape` Rust), 18 activations et `Sequential`/`ModuleList`/`ModuleDict`.
- Transfère les poids via **DLPack zéro-copie** (`Complex64`/`Complex128` pris en charge nativement dans `src/python/dlpack.rs`).

---

## 3. Exécution agnostique du matériel & `AnalysisEngine` unifié

SynOP impose deux garde-fous architecturaux pour éliminer le verrouillage fournisseur et les bogues d'état de gradient :

1. **Aucun verrouillage fournisseur `.cuda()`** : `Tensor.cuda()`, `Module.cuda()` et `synop.cuda` sont volontairement exclus afin que le code utilisateur ne casse jamais lors d'une migration entre **CUDA, ROCm, Metal, Vulkan, TPU, NPU et CPU**.
   - Utilisez **`tensor.accel()`** / **`module.accel()`** (route vers `"auto"`, le meilleur accélérateur disponible) ainsi que **`synop.accelerator`** (`list_devices`, `current_accelerator`, `is_available`, `device_count`, `synchronize`, `empty_cache`).
2. **Cycle de vie des gradients unifié par `AnalysisEngine`** : `nn.Module` omet intentionnellement `zero_grad()` et `requires_grad_()`. Toute vérification, écrêtage (clipping) et accumulation des gradients sont gouvernés exclusivement par `AnalysisEngine` (`synop.calculus_engine`) et `synop.optim`.
3. **Gardes `strict_finite` locaux et globaux + audit de précision & édition déterministe des poids (`synop.inspect`)** :
   - Activez `with synop.strict_finite():` (ou `synop.set_strict_finite(True)`) pour rejeter dès leur création tout `NaN`/`Inf` produit par l'ensemble des opérateurs, fonctions de perte et couches, et appelez `synop.verify_finite(tensor)` sur toute frontière de tenseur CPU/accélérateur.
   - **Détection forensique (`audit_model`, `audit_activations`, `audit_grads`, `audit_tensor`)** (`crates/synop-inspect/src/weight_editor.rs`, `#![forbid(unsafe_code)]`) : signale les coordonnées exactes des `NaN`/`+Inf`/`-Inf`, les lignes mortes, les éléments explosifs, les lignes dupliquées effondrées, le rang effectif SVD et le nombre de conditionnement, les anomalies d'activation des sous-modules imbriqués (`NaN`/saturation/activations mortes même masquées par `ReLU`), ainsi que les anomalies de gradient (`NaN`/disparition/explosion de `||g||/||w||`).
   - **Édition déterministe des poids (`WeightEditor`)** : modification explicite des poids avec suivi par reçu et retour arrière par instantané (`snapshot_weights` / `restore_weights`) : `patch_weights`, `reinit_rows` (`kaiming`/`xavier`/`orthogonal`), `rescale_spectral`, `project_out_direction` ($W(I - vv^\top)$), `rank1_update` contraint à l'espace nul, et `blend_weights` (`lerp`/`slerp`).

---

## 4. Surface d'API Python compatible PyTorch (470+ API vérifiées)

Tous les espaces de noms cœur sont vérifiés 1:1 par rapport à PyTorch (`tests/test_longtail_80_ops.py`, `tests/test_pytorch_full_parity.py`, `tests/test_tensor_methods_and_autograd.py`, `tests/test_pytorch_surface_131.py`, `tests/test_native_autograd_and_pt_loader.py`, `tests/test_hf_accelerate_bridge.py`) :

| Espace de noms | Couverture | Points clés |
| :--- | :--- | :--- |
| `synop.Tensor` | **116 méthodes** | Vues `PyTensor` natives en Rust (`t`, `flatten`, `unflatten`, `unbind`, `narrow`, `select`), conversions (`float`/`half`/`bfloat16`/`long`/`bool`), `numpy()` zéro-copie, chaînage en place véritable via `PyRefMut` (`add_`/`mul_`/`zero_`/`fill_`/`clamp_`), `accel()` |
| `synop.nn.init` | **15 fonctions** | `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `trunc_normal_`, `orthogonal_`, `dirac_`, `sparse_`, `calculate_gain`, etc. |
| `synop.nn.*Loss` | **21 modules** | `CrossEntropyLoss`, `NLLLoss`, `BCEWithLogitsLoss`, `BCELoss`, `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss`, `CTCLoss`, `TripletMarginLoss`, etc. (les 8 cœurs câblés directement sur le `Tape` Rust) |
| `synop.nn.functional` | **71 fonctions** | 20 fonctions de perte + 51 couches/pooling/normalisations/activations/SDPA (`linear`, `conv1d/2d/3d`, `max_pool2d`, `layer_norm`, `group_norm`, `rms_norm`, `scaled_dot_product_attention` câblés sur le `Tape` Rust) |
| `synop.nn` & `nn.utils` | **90+ modules + 8 utilitaires** | Conteneurs (`ModuleList`/`ModuleDict`/`ParameterList`/`ParameterDict`), `RNN`/`LSTM`/`GRU` + cellules BPTT sur `Tape`, `Transformer`, `RMSNorm`, `clip_grad_norm_`, `weight_norm`, `spectral_norm`, `fuse_conv_bn_eval` |
| `synop.ops` (Long-Tail) | **80 opérateurs** | Indexation (`index_put`/`searchsorted`/`cdist`/`pdist`), mathématiques spéciales (`erf`/`digamma`/`bessel`/bit-à-bit), algèbre linéaire (`lu_factor`/`lstsq`/`eigvals`/`kron`/`tensordot`), signal/vision (`fftn`/`unfold`/`fold`/`pixel_shuffle`/`affine_grid`), statistiques/distributions, creux CSR/COO, tenseurs imbriqués |
| `synop.optim` & `lr_scheduler` | **12 optimiseurs + 15 planificateurs** | `AdamW`, `Adam`, `SGD`, `RMSprop`, `Lion`, `Muon`, `Adagrad`, `Adadelta`, `Adamax`, `ASGD`, `NAdam`, `RAdam`, `LBFGS`, `CosineAnnealingLR`, `OneCycleLR`, `CyclicLR`, `SequentialLR`, `ChainedScheduler` |
| `synop.data` | **18 classes/fonctions** | `Dataset`, `IterableDataset`, `TensorDataset`, `ConcatDataset`, `Subset`, `DataLoader`, `DistributedSampler`, `WeightedRandomSampler`, `BatchSampler`, `random_split`, `from_hf_dataset` |
| `synop.special` & `synop.func` | **18 fonctions** | `erf`, `erfc`, `gammaln`, `digamma`, `expit`, `logit`, `logsumexp`, `entr`, `ndtr`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `vjp` |

---

## 5. Contrôle multilingue des threads CPU au runtime

SynOP ne sature jamais les CPU hôtes au repos (les threads se mettent en veille sur le `Condvar` de l'OS à **0% CPU au repos**) et expose un contrôle des threads au runtime identique dans tous les langages hôtes :

- **Valeur d'environnement par défaut** : `SYNOP_NUM_THREADS=<N>`
- **Rust** : `synop_hal::set_num_threads(n)` / `synop_hal::get_num_threads()`
- **Python** : `synop.set_num_threads(n)` / `synop.get_num_threads()`
- **C99 FFI** : `synop_set_num_threads(n)` / `synop_get_num_threads()`
- **Node.js / TypeScript** : `setNumThreads(n)` / `getNumThreads()`

---

## 6. Vérification sur matériel physique 7 générations & multi-OS

SynOP a été évalué 1:1 face à PyTorch sur **7 architectures GPU NVIDIA consécutives (`SM 7.0 -> SM 12.0`)** sur des systèmes physiques bi-GPU (ainsi qu'en CI continue multi-OS sur GitHub Actions sous `ubuntu-latest`, `windows-latest` et `macos-latest`). Les tableaux complets sont archivés dans `benchmarks/results/hw/README.md`.

| Génération | GPU (2x physique) | SM | Interconnexion | Points clés vérifiés |
| :--- | :--- | :---: | :---: | :--- |
| **Volta** | Tesla V100-SXM2-16GB | 7.0 | NVLink2 | 111/111 exécutables OK, portage FA1 C-ABI 5/5 PASS, accélération CPU Xeon AVX2+FMA BLIS 3.95x–5.89x |
| **Turing** | Tesla T4 | 7.5 | PCIe | 117/117 OK, 25/25 SPMD >= 0.99x, UltraSpeed 282 tok/s |
| **Ampere** | A100-SXM4-80GB | 8.0 | NVLink12 | 25/25 SPMD >= 0.99x, DDP2 2.09x, FlashDecoding Split-KV 108-SM 1.64x |
| **Ada** | RTX 4090 | 8.9 | PCIe | **GPU 39/39 (100% >= PyTorch)**, UltraSpeed 1,691 tok/s AR / 2,393 tok/s DFlash, CudaGraph 3.04x |
| **Hopper** | H100-SXM5-80GB | 9.0 | NVLink6 | VRAM 38/39 (97.4%), RAM 36/38 (94.7%), FA2 CPU tuilé L1 & IRFFT sans tampon temporaire (zero-scratch) |
| **Blackwell DC** | B200 | 10.0 | NVLink18 | **4,778.9 TFLOPS NVFP4**, 3,059.4 TFLOPS FP8, FA4 `tcgen05+TMEM` 57.84 TFLOPS, UltraSpeed 1,646 tok/s AR / 2,385 tok/s DFlash |
| **Blackwell WS** | RTX 5060 Ti | 12.0 | PCIe | 117/117 OK, VRAM 38/39 (97.4%), NVFP4 331.2 TFLOPS, UltraSpeed 808 tok/s, 24/25 SPMD >= 1.00x |

### 6.1 Comparaison directe SM89 (`RTX 4090`) vs SM120 (`RTX 5060 Ti`)

| Métrique | Ada Lovelace `SM 8.9` (`2× RTX 4090 24GB`) | Blackwell WS `SM 12.0` (`2× RTX 5060 Ti 16GB`) |
| :--- | :---: | :---: |
| **Calcul mono-GPU (`>= 1.0× PT`)** | **`39/39 (100%)`** | `37/39 (94.9%)` |
| **VRAM (`<= PT`) / RAM (`<= PT`)** | `36/39` · `35/38` | **`38/39 (97.4%)`** · `35/38` |
| **BF16 GEMM / NVFP4 GEMM** | **`136.8 TFLOPS`** / — | `48.4 TFLOPS` / **`331.2 TFLOPS`** |
| **Décodage UltraSpeed (`AR` / `DFlash`)** | **`1,691.1 tok/s` / `2,393.3 tok/s`** | **`808.1 tok/s` / `798.8 tok/s`** |
| **Accélération de rejeu CudaGraph** | **`3.04×`** | **`3.76×`** |
| **SPMD bi-GPU (`>= 0.98×`)** | `23/25` (`ep2 1.05×`, `tp2 1.03×`, `ddp2 1.03×`) | **`24/25 (>= 1.00×)`** |
| **Modèle réel `Qwen/Qwen3.5-4B` (`SynOP-Serve` externe)** | En attente d'un GPU SM89 disponible\* | **`36.5 tok/s` (`paged_sink+tq3_qjl`), `30.79×` (`sink+tq3_qjl` @ 2K)** |

*\*Les GPU locaux `4× RTX 6000 Ada (SM 8.9)` étaient occupés (`92–99%`) lors de l'exécution ; les chiffres SM89 non mesurés pour Qwen3.5-4B sont volontairement laissés en attente.*

### 6.2 Matrice de serving composable découplée (`SM 12.0`, modèle réel `Qwen/Qwen3.5-4B` via `SynOP-Serve` externe)

Le cœur de `SynOP` fournit des **primitives de serving orthogonales et agnostiques du modèle** (`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink` × `F32`, `INT8`, `FP8_E4M3FN`, `TurboQuant 2/3/4-bit ± 1-bit QJL`). Les moteurs de serving spécifiques à un modèle résident **en dehors** de la bibliothèque cœur (ex. `../SynOP-Serve/`). Rapport JSON/MD complet : `benchmarks/results/hw/serving_composable_matrix.md`.

| Long. prompt | Combinaison (`mode+codec`) | KV actif | Comp. vs BF16 | Cos / Corresp. Étape 10 | Prefill (tok/s) | Decode (tok/s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `30` | `flash+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `556.5` | `33.8` |
| `30` | `flash+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98616` · **24/24** | **`591.6`** | `36.0` |
| `30` | `paged+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `562.0` | `30.0` |
| `30` | `paged+int8` | `861.2 KB` | `1.97×` | `0.99982` · **24/24** | `553.1` | `32.9` |
| `30` | `paged+fp8_e4m3` | `861.2 KB` | `1.97×` | `0.99972` · **24/24** | `553.5` | `26.4` |
| `30` | `paged+tq3_fast` | `331.2 KB` | **`5.12×`** | `0.98389` · **24/24** | `557.8` | **`36.5`** |
| `30` | `paged+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.2` | `36.4` |
| `30` | `paged+tq4_qjl` | `496.9 KB` | **`3.41×`** | `0.99776` · **24/24** | `554.0` | `36.4` |
| `30` | `sink+tq3_qjl` (4 sinks FP32) | `617.4 KB` | **`2.75×`** | `0.99065` · **24/24** | `559.5` | `35.2` |
| `30` | `paged_sink+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.1` | `36.4` |
| `2,048` | `paged+f32` | `128.94 MiB` | `0.50×` | — | `674.1` | `12.0` |
| `2,048` | `paged+fp8_e4m3` | `32.74 MiB` | `1.97×` | — | `672.3` | `6.2` |
| `2,048` | `paged+tq3_fast` | `12.59 MiB` | **`5.12×`** | — | `672.8` | `33.1` |
| `2,048` | `paged_sink+tq3_qjl` | `14.86 MiB` | **`4.34×`** | — | **`1,016.5`** | **`36.5`** |
| `2,048` | `sink+tq3_qjl` (4 FP32 + fenêtre 256) | **`2.09 MiB`** | **`30.79×`** | — | `674.8` | `32.0` |

- **Référence officielle HF `transformers 5.27.1` (`cuda:1`, BF16)** : `17.2 tok/s` (`prefill cos = 0.999834`, correspondance Top-1 exacte).
- **Décodage spéculatif MTP à 1 étape en lot de 2 (Batched-2)** : `lossless=True`, **taux d'acceptation de `83.3%` (`10/12`)**, `21.6 tok/s`.
- **Remarque 2-bit** : `paged+tq2_qjl` a atteint une compression de `5.95×` et `36.3 tok/s` (`cos=0.95527`, divergence gloutonne de `2/24` jetons sur le prompt de test) ; tous les modes 3-bit et 4-bit ont obtenu une correspondance exacte de **`24/24`**.
