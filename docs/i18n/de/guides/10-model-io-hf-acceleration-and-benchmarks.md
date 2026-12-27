# 10. Modell-I/O (GGUF & Safetensors), HuggingFace-Beschleunigung, PyTorch-Parität & Hardware-Benchmarks

SynOP trennt **erstklassige Produktions-Gewichtsformate** (**GGUF** und **Safetensors**) von **nachrangigen Legacy-Importformaten** (`.pt`, `.pth`, `.bin`, `.h5`), bietet einzeilige Rust-Beschleunigung für laufende HuggingFace-/PyTorch-Modelle, erzwingt hardware-agnostische Ausführung (`accel()`) und liefert verifizierte Hardware-Benchmarks über 7 NVIDIA-Generationen hinweg samt Multi-OS-CI.

---

## 1. Checkpoint- & Modellgewichtsformate

SynOP standardisiert die Produktions-Modellspeicherung auf zwei Zero-Pickle-, speichersichere Primärformate und behandelt ältere frameworkspezifische Dumps als nachrangige Importformate.

### 1.1 Primärformate (Standard — für alle Pipelines empfohlen)

| Format | Primäre Rolle | Zentrale Eigenschaften | SynOP-Einstiegspunkte |
| :--- | :--- | :--- | :--- |
| **GGUF (v3 mmap)** | Quantisierte Inferenz, Edge- & lokales Serving | Zero-Copy-`mmap`, native quantisierte Blöcke (`Q4_0` / `Q4_K_M` / `Q8_0` / `FP8` / `NVFP4`), eingebetteter Tokenizer & Metadaten, minimaler Host-RAM | `synop_io::GgufReader`, `synop.io`, `synop.serve` |
| **Safetensors** | Training in voller Präzision & BF16/FP16, Fine-Tuning, geshardete LLM-Gewichte | Zero-Pickle-Speichersicherheit, Einzeldatei (`model.safetensors`) & geshardet (`model.safetensors.index.json`), `F32`/`F64`/`F16`/`BF16`/`I64`/`I32`/`I16`/`I8`/`U8`/`BOOL` | `synop.load("model.safetensors")`, `synop.load_safetensors_file(...)`, `synop.from_pretrained(dir)` |

```python
import synop

# Primary 1: Load a single or sharded Safetensors HuggingFace directory (zero-dependency)
bundle = synop.from_pretrained("./Qwen2.5-7B-Instruct")
print(bundle.architecture, bundle.num_tensors, bundle.num_parameters)

# Primary 2: Load a standalone Safetensors weight file directly
weights = synop.load("model.safetensors", map_location="auto")
```

### 1.2 Nachrangige / Legacy-Importformate (Kompatibilitäts-Unterformate)

Legacy-Formate werden für den **Import bestehender Checkpoints** in SynOP unterstützt, ohne dass externe Framework-Installationen erforderlich sind; für Produktionstraining oder Serving sollten importierte Gewichte in **Safetensors** oder **GGUF** konvertiert werden.

| Unterformat | Herkunft | Unterstützungsmechanismus in SynOP | Hinweise |
| :--- | :--- | :--- | :--- |
| **`.pt` / `.pth`** | PyTorch-`torch.save`-ZIP-Archive | Abhängigkeitsfreier, eingeschränkter `Unpickler` (`synop.io_pytorch`, automatisches Dispatch über `synop.load`) | Rekonstruiert `F32`/`F64`/`F16`/`BF16`/`I64`/`Bool` & Strided Views direkt in `synop.Tensor`, ohne `torch` zu importieren |
| **`.bin`** | Legacy-HuggingFace-`pytorch_model.bin` (einzeln & geshardet via `pytorch_model.bin.index.json`) | Automatisch erkannt durch `synop.from_pretrained(dir)` und `synop.load(...)` | Wenn verfügbar, stets `model.safetensors` bevorzugen |
| **`.h5` / `.hdf5`** | Keras- / TensorFlow- / wissenschaftliche HDF5-Archive | Nachrangiger Import über Standard-HDF5-Tensor-Extraktion in `synop.from_numpy(...)` / `synop.from_dlpack(...)` | Nach dem Einlesen nach `.safetensors` oder `.gguf` exportieren |

```python
import synop

# Subordinate import: read a PyTorch .pt/.pth/.bin checkpoint with zero `torch` dependency
sd = synop.load("legacy_checkpoint.pt", map_location="cpu")
model.load_state_dict(sd, strict=True)
```

---

## 2. Live-Rust-Beschleunigung für HuggingFace & PyTorch (`synop.accelerate`)

Anstatt die Ökosysteme rund um HuggingFace Hub, Tokenizer und `datasets` zu duplizieren, ermöglicht SynOP das Laden von Modellen und Datensätzen mit Standard-HuggingFace-Werkzeugen und deren sofortige Beschleunigung in 1 Zeile:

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

- Erkennt automatisch HuggingFace-Norm-/Block-Konventionen (`LlamaRMSNorm`, `Qwen2RMSNorm`, `MistralRMSNorm`, `GemmaRMSNorm`) sowie `Linear`, `LayerNorm`, `Embedding`, `RNNCell`/`LSTMCell`/`GRUCell` (mit Rust-`Tape`-BPTT), 18 Aktivierungsfunktionen und `Sequential`/`ModuleList`/`ModuleDict`.
- Überträgt Gewichte über **Zero-Copy-DLPack** (`Complex64`/`Complex128` werden nativ in `src/python/dlpack.rs` unterstützt).

---

## 3. Hardware-agnostische Ausführung & vereinheitlichte `AnalysisEngine`

SynOP erzwingt zwei architektonische Leitplanken, um Vendor-Lock-in und Fehler im Gradientenzustand zu eliminieren:

1. **Kein `.cuda()`-Vendor-Lock-in**: `Tensor.cuda()`, `Module.cuda()` und `synop.cuda` sind bewusst ausgeschlossen, damit Benutzercode beim Wechsel zwischen **CUDA, ROCm, Metal, Vulkan, TPU, NPU und CPU** niemals bricht.
   - Verwenden Sie **`tensor.accel()`** / **`module.accel()`** (leitet auf `"auto"`, den besten verfügbaren Beschleuniger, weiter) und **`synop.accelerator`** (`list_devices`, `current_accelerator`, `is_available`, `device_count`, `synchronize`, `empty_cache`).
2. **Vereinheitlichter `AnalysisEngine`-Gradienten-Lebenszyklus**: `nn.Module` verzichtet bewusst auf `zero_grad()` und `requires_grad_()`. Die gesamte Gradientenprüfung, das Clipping und die Akkumulation werden ausschließlich von `AnalysisEngine` (`synop.calculus_engine`) und `synop.optim` gesteuert.
3. **Bereichsgebundene & globale `strict_finite`-Guards + Präzisions-Auditing & deterministische Gewichtsbearbeitung (`synop.inspect`)**:
   - Aktivieren Sie `with synop.strict_finite():` (oder `synop.set_strict_finite(True)`), um jedes über alle Ops, Losses und Layer hinweg erzeugte `NaN`/`Inf` bereits zum Entstehungszeitpunkt abzulehnen, und rufen Sie `synop.verify_finite(tensor)` an jeder CPU-/Beschleuniger-Tensorgrenze auf.
   - **Forensische Erkennung (`audit_model`, `audit_activations`, `audit_grads`, `audit_tensor`)** (`crates/synop-inspect/src/weight_editor.rs`, `#![forbid(unsafe_code)]`): meldet exakte Koordinaten von `NaN`/`+Inf`/`-Inf`, toten Zeilen, explodierenden Elementen, kollabierten doppelten Zeilen, effektivem SVD-Rang & Konditionszahl, Aktivierungsanomalien in verschachtelten Submodulen (`NaN`/Sättigung/tote Aktivierungen selbst bei Maskierung durch `ReLU`) sowie Gradientenanomalien (`NaN`/verschwindendes/explodierendes `||g||/||w||`).
   - **Deterministische Gewichtsbearbeitung (`WeightEditor`)**: explizite, quittungsverfolgte Gewichtsmodifikation mit Snapshot-Rollback (`snapshot_weights` / `restore_weights`): `patch_weights`, `reinit_rows` (`kaiming`/`xavier`/`orthogonal`), `rescale_spectral`, `project_out_direction` ($W(I - vv^\top)$), Nullraum-beschränktes `rank1_update` sowie `blend_weights` (`lerp`/`slerp`).

---

## 4. PyTorch-kompatible Python-API-Oberfläche (470+ verifizierte APIs)

Alle Kern-Namensräume sind 1:1 gegen PyTorch verifiziert (`tests/test_longtail_80_ops.py`, `tests/test_pytorch_full_parity.py`, `tests/test_tensor_methods_and_autograd.py`, `tests/test_pytorch_surface_131.py`, `tests/test_native_autograd_and_pt_loader.py`, `tests/test_hf_accelerate_bridge.py`):

| Namensraum | Abdeckung | Highlights |
| :--- | :--- | :--- |
| `synop.Tensor` | **116 Methoden** | Native Rust-`PyTensor`-Views (`t`, `flatten`, `unflatten`, `unbind`, `narrow`, `select`), Casts (`float`/`half`/`bfloat16`/`long`/`bool`), Zero-Copy-`numpy()`, echtes `PyRefMut`-In-Place-Chaining (`add_`/`mul_`/`zero_`/`fill_`/`clamp_`), `accel()` |
| `synop.nn.init` | **15 Funktionen** | `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `trunc_normal_`, `orthogonal_`, `dirac_`, `sparse_`, `calculate_gain` usw. |
| `synop.nn.*Loss` | **21 Module** | `CrossEntropyLoss`, `NLLLoss`, `BCEWithLogitsLoss`, `BCELoss`, `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss`, `CTCLoss`, `TripletMarginLoss` usw. (die 8 Kern-Losses direkt an das Rust-`Tape` angebunden) |
| `synop.nn.functional` | **71 Funktionen** | 20 Loss-Funktionen + 51 Layer/Pooling/Normen/Aktivierungen/SDPA (`linear`, `conv1d/2d/3d`, `max_pool2d`, `layer_norm`, `group_norm`, `rms_norm`, `scaled_dot_product_attention` an das Rust-`Tape` angebunden) |
| `synop.nn` & `nn.utils` | **90+ Module + 8 Hilfsfunktionen** | Container (`ModuleList`/`ModuleDict`/`ParameterList`/`ParameterDict`), `RNN`/`LSTM`/`GRU` + `Tape`-BPTT-Zellen, `Transformer`, `RMSNorm`, `clip_grad_norm_`, `weight_norm`, `spectral_norm`, `fuse_conv_bn_eval` |
| `synop.ops` (Long-Tail) | **80 Operatoren** | Indizierung (`index_put`/`searchsorted`/`cdist`/`pdist`), spezielle Mathematik (`erf`/`digamma`/`bessel`/bitweise), lineare Algebra (`lu_factor`/`lstsq`/`eigvals`/`kron`/`tensordot`), Signal/Vision (`fftn`/`unfold`/`fold`/`pixel_shuffle`/`affine_grid`), Statistik/Verteilungen, Sparse-CSR/COO, verschachtelte Tensoren |
| `synop.optim` & `lr_scheduler` | **12 Optimierer + 15 Scheduler** | `AdamW`, `Adam`, `SGD`, `RMSprop`, `Lion`, `Muon`, `Adagrad`, `Adadelta`, `Adamax`, `ASGD`, `NAdam`, `RAdam`, `LBFGS`, `CosineAnnealingLR`, `OneCycleLR`, `CyclicLR`, `SequentialLR`, `ChainedScheduler` |
| `synop.data` | **18 Klassen/Funktionen** | `Dataset`, `IterableDataset`, `TensorDataset`, `ConcatDataset`, `Subset`, `DataLoader`, `DistributedSampler`, `WeightedRandomSampler`, `BatchSampler`, `random_split`, `from_hf_dataset` |
| `synop.special` & `synop.func` | **18 Funktionen** | `erf`, `erfc`, `gammaln`, `digamma`, `expit`, `logit`, `logsumexp`, `entr`, `ndtr`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `vjp` |

---

## 5. Sprachübergreifende Laufzeit-Steuerung der CPU-Threads

SynOP lastet Host-CPUs im Leerlauf niemals aus (Threads parken auf OS-`Condvar` bei **0% Leerlauf-CPU**) und stellt über alle Host-Sprachen hinweg eine identische Laufzeit-Thread-Steuerung bereit:

- **Umgebungs-Standard**: `SYNOP_NUM_THREADS=<N>`
- **Rust**: `synop_hal::set_num_threads(n)` / `synop_hal::get_num_threads()`
- **Python**: `synop.set_num_threads(n)` / `synop.get_num_threads()`
- **C99 FFI**: `synop_set_num_threads(n)` / `synop_get_num_threads()`
- **Node.js / TypeScript**: `setNumThreads(n)` / `getNumThreads()`

---

## 6. Physische Hardware-Verifikation über 7 Generationen & Multi-OS-CI

SynOP wurde 1:1 gegen PyTorch über **7 aufeinanderfolgende NVIDIA-GPU-Architekturen (`SM 7.0 -> SM 12.0`)** auf physischen 2-GPU-Systemen gebenchmarkt (zusätzlich zu kontinuierlicher Multi-OS-CI über GitHub Actions auf `ubuntu-latest`, `windows-latest` und `macos-latest`). Vollständige Tabellen sind in `benchmarks/results/hw/README.md` archiviert.

| Generation | GPU (2x physisch) | SM | Interconnect | Zentrale verifizierte Highlights |
| :--- | :--- | :---: | :---: | :--- |
| **Volta** | Tesla V100-SXM2-16GB | 7.0 | NVLink2 | 111/111 ausführbar OK, FA1-C-ABI-Port 5/5 PASS, Xeon AVX2+FMA BLIS 3.95x–5.89x CPU-Speedup |
| **Turing** | Tesla T4 | 7.5 | PCIe | 117/117 OK, 25/25 SPMD >= 0.99x, UltraSpeed 282 tok/s |
| **Ampere** | A100-SXM4-80GB | 8.0 | NVLink12 | 25/25 SPMD >= 0.99x, DDP2 2.09x, 108-SM Split-KV FlashDecoding 1.64x |
| **Ada** | RTX 4090 | 8.9 | PCIe | **GPU 39/39 (100% >= PyTorch)**, UltraSpeed 1,691 tok/s AR / 2,393 tok/s DFlash, CudaGraph 3.04x |
| **Hopper** | H100-SXM5-80GB | 9.0 | NVLink6 | VRAM 38/39 (97.4%), RAM 36/38 (94.7%), L1-gekacheltes CPU-FA2 & Zero-Scratch-IRFFT |
| **Blackwell DC** | B200 | 10.0 | NVLink18 | **4,778.9 TFLOPS NVFP4**, 3,059.4 TFLOPS FP8, FA4 `tcgen05+TMEM` 57.84 TFLOPS, UltraSpeed 1,646 tok/s AR / 2,385 tok/s DFlash |
| **Blackwell WS** | RTX 5060 Ti | 12.0 | PCIe | 117/117 OK, VRAM 38/39 (97.4%), NVFP4 331.2 TFLOPS, UltraSpeed 808 tok/s, 24/25 SPMD >= 1.00x |

### 6.1 Live-Direktvergleich: SM89 (`RTX 4090`) vs. SM120 (`RTX 5060 Ti`)

| Metrik | Ada Lovelace `SM 8.9` (`2× RTX 4090 24GB`) | Blackwell WS `SM 12.0` (`2× RTX 5060 Ti 16GB`) |
| :--- | :---: | :---: |
| **Single-GPU-Compute (`>= 1.0× PT`)** | **`39/39 (100%)`** | `37/39 (94.9%)` |
| **VRAM (`<= PT`) / RAM (`<= PT`)** | `36/39` · `35/38` | **`38/39 (97.4%)`** · `35/38` |
| **BF16-GEMM / NVFP4-GEMM** | **`136.8 TFLOPS`** / — | `48.4 TFLOPS` / **`331.2 TFLOPS`** |
| **UltraSpeed-Decode (`AR` / `DFlash`)** | **`1,691.1 tok/s` / `2,393.3 tok/s`** | **`808.1 tok/s` / `798.8 tok/s`** |
| **CudaGraph-Replay-Speedup** | **`3.04×`** | **`3.76×`** |
| **2-GPU-SPMD (`>= 0.98×`)** | `23/25` (`ep2 1.05×`, `tp2 1.03×`, `ddp2 1.03×`) | **`24/25 (>= 1.00×)`** |
| **Reales `Qwen/Qwen3.5-4B` (externes `SynOP-Serve`)** | Ausstehend bis freie SM89-GPU verfügbar\* | **`36.5 tok/s` (`paged_sink+tq3_qjl`), `30.79×` (`sink+tq3_qjl` @ 2K)** |

*\*Lokale `4× RTX 6000 Ada (SM 8.9)`-GPUs waren während des Durchlaufs ausgelastet (`92–99%`); ungemessene SM89-Werte für Qwen3.5-4B bleiben bewusst ausstehend.*

### 6.2 Entkoppelte, zusammensetzbare Serving-Matrix (`SM 12.0`, reales `Qwen/Qwen3.5-4B` über externes `SynOP-Serve`)

Der `SynOP`-Kern bietet **orthogonale, modellagnostische Serving-Primitive** (`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink` × `F32`, `INT8`, `FP8_E4M3FN`, `TurboQuant 2/3/4-bit ± 1-bit QJL`). Modellspezifische Serving-Engines leben **außerhalb** der Kernbibliothek (z. B. `../SynOP-Serve/`). Vollständiger JSON-/MD-Bericht: `benchmarks/results/hw/serving_composable_matrix.md`.

| Prompt-Länge | Kombination (`mode+codec`) | Aktiver KV | Komp. vs. BF16 | Schritt-10-Cos / Treffer | Prefill (tok/s) | Decode (tok/s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `30` | `flash+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `556.5` | `33.8` |
| `30` | `flash+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98616` · **24/24** | **`591.6`** | `36.0` |
| `30` | `paged+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `562.0` | `30.0` |
| `30` | `paged+int8` | `861.2 KB` | `1.97×` | `0.99982` · **24/24** | `553.1` | `32.9` |
| `30` | `paged+fp8_e4m3` | `861.2 KB` | `1.97×` | `0.99972` · **24/24** | `553.5` | `26.4` |
| `30` | `paged+tq3_fast` | `331.2 KB` | **`5.12×`** | `0.98389` · **24/24** | `557.8` | **`36.5`** |
| `30` | `paged+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.2` | `36.4` |
| `30` | `paged+tq4_qjl` | `496.9 KB` | **`3.41×`** | `0.99776` · **24/24** | `554.0` | `36.4` |
| `30` | `sink+tq3_qjl` (4 FP32-Sinks) | `617.4 KB` | **`2.75×`** | `0.99065` · **24/24** | `559.5` | `35.2` |
| `30` | `paged_sink+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.1` | `36.4` |
| `2,048` | `paged+f32` | `128.94 MiB` | `0.50×` | — | `674.1` | `12.0` |
| `2,048` | `paged+fp8_e4m3` | `32.74 MiB` | `1.97×` | — | `672.3` | `6.2` |
| `2,048` | `paged+tq3_fast` | `12.59 MiB` | **`5.12×`** | — | `672.8` | `33.1` |
| `2,048` | `paged_sink+tq3_qjl` | `14.86 MiB` | **`4.34×`** | — | **`1,016.5`** | **`36.5`** |
| `2,048` | `sink+tq3_qjl` (4 FP32 + 256 Fenster) | **`2.09 MiB`** | **`30.79×`** | — | `674.8` | `32.0` |

- **Offizielle HF-`transformers 5.27.1`-Baseline (`cuda:1`, BF16)**: `17.2 tok/s` (`prefill cos = 0.999834`, exakte Top-1-Übereinstimmung).
- **Batched-2 1-Step-MTP Speculative Decode**: `lossless=True`, **`83.3%` Akzeptanz (`10/12`)**, `21.6 tok/s`.
- **Hinweis zu 2-Bit**: `paged+tq2_qjl` erreichte `5.95×` Kompression und `36.3 tok/s` (`cos=0.95527`, `2/24` Greedy-Token-Abweichung auf dem Test-Prompt); alle 3-Bit- und 4-Bit-Modi trafen **`24/24`**.
