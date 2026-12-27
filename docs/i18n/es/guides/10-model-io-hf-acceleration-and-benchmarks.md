# 10. E/S de modelos (GGUF y Safetensors), aceleración de HuggingFace, paridad con PyTorch y benchmarks de hardware

SynOP separa los **formatos de pesos de producción de primera clase** (**GGUF** y **Safetensors**) de los **formatos subordinados heredados de importación** (`.pt`, `.pth`, `.bin`, `.h5`), ofrece aceleración en Rust en 1 línea para modelos activos de HuggingFace/PyTorch, exige una ejecución independiente del hardware (`accel()`) e incluye benchmarks verificados en 7 generaciones de hardware NVIDIA junto con CI multi-SO.

---

## 1. Formatos de checkpoints y pesos de modelos

SynOP estandariza el almacenamiento de modelos en producción en torno a dos formatos primarios sin pickle y seguros para la memoria, y trata los volcados heredados específicos de otros frameworks como formatos subordinados de importación.

### 1.1 Formatos primarios (Principales — recomendados para todos los pipelines)

| Formato | Rol principal | Propiedades clave | Puntos de entrada de SynOP |
| :--- | :--- | :--- | :--- |
| **GGUF (v3 mmap)** | Inferencia cuantizada, edge y serving local | `mmap` sin copia, bloques cuantizados nativos `Q4_0` / `Q4_K_M` / `Q8_0` / `FP8` / `NVFP4`, tokenizador y metadatos integrados, RAM de host mínima | `synop_io::GgufReader`, `synop.io`, `synop.serve` |
| **Safetensors** | Entrenamiento en precisión completa y BF16/FP16, ajuste fino, pesos de LLM particionados | Seguridad de memoria sin pickle, archivo único (`model.safetensors`) y particionado (`model.safetensors.index.json`), `F32`/`F64`/`F16`/`BF16`/`I64`/`I32`/`I16`/`I8`/`U8`/`BOOL` | `synop.load("model.safetensors")`, `synop.load_safetensors_file(...)`, `synop.from_pretrained(dir)` |

```python
import synop

# Primary 1: Load a single or sharded Safetensors HuggingFace directory (zero-dependency)
bundle = synop.from_pretrained("./Qwen2.5-7B-Instruct")
print(bundle.architecture, bundle.num_tensors, bundle.num_parameters)

# Primary 2: Load a standalone Safetensors weight file directly
weights = synop.load("model.safetensors", map_location="auto")
```

### 1.2 Formatos subordinados / heredados de importación (Subformatos de compatibilidad)

Los formatos heredados se admiten para **importar checkpoints existentes** en SynOP sin necesidad de instalar frameworks externos; para entrenamiento o serving en producción, convierte los pesos importados a **Safetensors** o **GGUF**.

| Subformato | Origen | Mecanismo de soporte en SynOP | Notas |
| :--- | :--- | :--- | :--- |
| **`.pt` / `.pth`** | Archivos ZIP `torch.save` de PyTorch | `Unpickler` restringido sin dependencias (`synop.io_pytorch`, despachado automáticamente mediante `synop.load`) | Reconstruye `F32`/`F64`/`F16`/`BF16`/`I64`/`Bool` y vistas con strides directamente en `synop.Tensor` sin importar `torch` |
| **`.bin`** | `pytorch_model.bin` heredado de HuggingFace (único y particionado `pytorch_model.bin.index.json`) | Detectado automáticamente por `synop.from_pretrained(dir)` y `synop.load(...)` | Usa preferentemente `model.safetensors` siempre que esté disponible |
| **`.h5` / `.hdf5`** | Archivos HDF5 de Keras / TensorFlow y científicos | Importación subordinada mediante extracción estándar de tensores HDF5 en `synop.from_numpy(...)` / `synop.from_dlpack(...)` | Exporta a `.safetensors` o `.gguf` tras la ingesta |

```python
import synop

# Subordinate import: read a PyTorch .pt/.pth/.bin checkpoint with zero `torch` dependency
sd = synop.load("legacy_checkpoint.pt", map_location="cpu")
model.load_state_dict(sd, strict=True)
```

---

## 2. Aceleración en Rust para modelos activos de HuggingFace y PyTorch (`synop.accelerate`)

En lugar de duplicar los ecosistemas de HuggingFace Hub, tokenizadores y `datasets`, SynOP permite a los usuarios cargar modelos y conjuntos de datos con las herramientas estándar de HuggingFace y acelerarlos de inmediato en 1 línea:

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

- Reconoce automáticamente las convenciones de normalización y bloques de HuggingFace (`LlamaRMSNorm`, `Qwen2RMSNorm`, `MistralRMSNorm`, `GemmaRMSNorm`) junto con `Linear`, `LayerNorm`, `Embedding`, `RNNCell`/`LSTMCell`/`GRUCell` (con BPTT sobre `Tape` de Rust), 18 funciones de activación y `Sequential`/`ModuleList`/`ModuleDict`.
- Transfiere pesos mediante **DLPack sin copia** (`Complex64`/`Complex128` admitidos de forma nativa en `src/python/dlpack.rs`).

---

## 3. Ejecución independiente del hardware y `AnalysisEngine` unificado

SynOP impone dos barreras arquitectónicas para eliminar la dependencia de fabricante y los errores de estado de gradientes:

1. **Sin dependencia de fabricante con `.cuda()`**: `Tensor.cuda()`, `Module.cuda()` y `synop.cuda` se excluyen deliberadamente para que el código de usuario nunca se rompa al moverse entre **CUDA, ROCm, Metal, Vulkan, TPU, NPU y CPU**.
   - Usa **`tensor.accel()`** / **`module.accel()`** (enruta al mejor acelerador disponible mediante `"auto"`) y **`synop.accelerator`** (`list_devices`, `current_accelerator`, `is_available`, `device_count`, `synchronize`, `empty_cache`).
2. **Ciclo de vida de gradientes unificado en `AnalysisEngine`**: `nn.Module` omite intencionadamente `zero_grad()` y `requires_grad_()`. Toda la verificación, el recorte (clipping) y la acumulación de gradientes se gobiernan exclusivamente mediante `AnalysisEngine` (`synop.calculus_engine`) y `synop.optim`.
3. **Guardas `strict_finite` con ámbito y globales + auditoría de precisión y edición determinista de pesos (`synop.inspect`)**:
   - Activa `with synop.strict_finite():` (o `synop.set_strict_finite(True)`) para rechazar cualquier `NaN`/`Inf` producido en todas las operaciones, pérdidas y capas en el momento de su creación, y llama a `synop.verify_finite(tensor)` en cualquier frontera de tensores entre CPU y acelerador.
   - **Detección forense (`audit_model`, `audit_activations`, `audit_grads`, `audit_tensor`)** (`crates/synop-inspect/src/weight_editor.rs`, `#![forbid(unsafe_code)]`): informa las coordenadas exactas de `NaN`/`+Inf`/`-Inf`, filas muertas, elementos que explotan, filas duplicadas colapsadas, rango efectivo SVD y número de condición, anomalías de activación en submódulos anidados (`NaN`/saturación/activaciones muertas incluso cuando quedan enmascaradas por `ReLU`) y anomalías de gradientes (`NaN`/desvanecimiento/explosión de `||g||/||w||`).
   - **Edición determinista de pesos (`WeightEditor`)**: modificación explícita de pesos con registro de recibos y reversión mediante instantáneas (`snapshot_weights` / `restore_weights`): `patch_weights`, `reinit_rows` (`kaiming`/`xavier`/`orthogonal`), `rescale_spectral`, `project_out_direction` ($W(I - vv^\top)$), `rank1_update` restringido al espacio nulo y `blend_weights` (`lerp`/`slerp`).

---

## 4. Superficie de API de Python compatible con PyTorch (470+ APIs verificadas)

Todos los espacios de nombres centrales están verificados 1:1 frente a PyTorch (`tests/test_longtail_80_ops.py`, `tests/test_pytorch_full_parity.py`, `tests/test_tensor_methods_and_autograd.py`, `tests/test_pytorch_surface_131.py`, `tests/test_native_autograd_and_pt_loader.py`, `tests/test_hf_accelerate_bridge.py`):

| Espacio de nombres | Cobertura | Aspectos destacados |
| :--- | :--- | :--- |
| `synop.Tensor` | **116 métodos** | Vistas nativas de `PyTensor` en Rust (`t`, `flatten`, `unflatten`, `unbind`, `narrow`, `select`), conversiones de tipo (`float`/`half`/`bfloat16`/`long`/`bool`), `numpy()` sin copia, encadenamiento in-place real con `PyRefMut` (`add_`/`mul_`/`zero_`/`fill_`/`clamp_`), `accel()` |
| `synop.nn.init` | **15 funciones** | `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `trunc_normal_`, `orthogonal_`, `dirac_`, `sparse_`, `calculate_gain`, etc. |
| `synop.nn.*Loss` | **21 módulos** | `CrossEntropyLoss`, `NLLLoss`, `BCEWithLogitsLoss`, `BCELoss`, `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss`, `CTCLoss`, `TripletMarginLoss`, etc. (las 8 principales conectadas directamente al `Tape` de Rust) |
| `synop.nn.functional` | **71 funciones** | 20 funciones de pérdida + 51 capas/pooling/normalizaciones/activaciones/SDPA (`linear`, `conv1d/2d/3d`, `max_pool2d`, `layer_norm`, `group_norm`, `rms_norm`, `scaled_dot_product_attention` conectadas al `Tape` de Rust) |
| `synop.nn` y `nn.utils` | **90+ módulos + 8 utilidades** | Contenedores (`ModuleList`/`ModuleDict`/`ParameterList`/`ParameterDict`), `RNN`/`LSTM`/`GRU` + celdas BPTT sobre `Tape`, `Transformer`, `RMSNorm`, `clip_grad_norm_`, `weight_norm`, `spectral_norm`, `fuse_conv_bn_eval` |
| `synop.ops` (Long-Tail) | **80 operadores** | Indexación (`index_put`/`searchsorted`/`cdist`/`pdist`), matemática especial (`erf`/`digamma`/`bessel`/operaciones bit a bit), álgebra lineal (`lu_factor`/`lstsq`/`eigvals`/`kron`/`tensordot`), señal/visión (`fftn`/`unfold`/`fold`/`pixel_shuffle`/`affine_grid`), estadística/distribuciones, tensores dispersos CSR/COO, tensores anidados |
| `synop.optim` y `lr_scheduler` | **12 optimizadores + 15 planificadores** | `AdamW`, `Adam`, `SGD`, `RMSprop`, `Lion`, `Muon`, `Adagrad`, `Adadelta`, `Adamax`, `ASGD`, `NAdam`, `RAdam`, `LBFGS`, `CosineAnnealingLR`, `OneCycleLR`, `CyclicLR`, `SequentialLR`, `ChainedScheduler` |
| `synop.data` | **18 clases/funciones** | `Dataset`, `IterableDataset`, `TensorDataset`, `ConcatDataset`, `Subset`, `DataLoader`, `DistributedSampler`, `WeightedRandomSampler`, `BatchSampler`, `random_split`, `from_hf_dataset` |
| `synop.special` y `synop.func` | **18 funciones** | `erf`, `erfc`, `gammaln`, `digamma`, `expit`, `logit`, `logsumexp`, `entr`, `ndtr`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `vjp` |

---

## 5. Control de hilos de CPU en tiempo de ejecución entre lenguajes

SynOP nunca satura las CPUs del host cuando está inactivo (los hilos quedan en espera sobre `Condvar` del SO con **0% de CPU en reposo**) y expone un control idéntico de hilos en tiempo de ejecución en todos los lenguajes anfitriones:

- **Valor por defecto de entorno**: `SYNOP_NUM_THREADS=<N>`
- **Rust**: `synop_hal::set_num_threads(n)` / `synop_hal::get_num_threads()`
- **Python**: `synop.set_num_threads(n)` / `synop.get_num_threads()`
- **C99 FFI**: `synop_set_num_threads(n)` / `synop_get_num_threads()`
- **Node.js / TypeScript**: `setNumThreads(n)` / `getNumThreads()`

---

## 6. Verificación en 7 generaciones de hardware físico y multi-SO

SynOP ha sido sometido a benchmarks 1:1 frente a PyTorch en **7 arquitecturas consecutivas de GPU NVIDIA (`SM 7.0 -> SM 12.0`)** sobre sistemas físicos de 2 GPUs (además de CI continuo multi-SO en GitHub Actions en `ubuntu-latest`, `windows-latest` y `macos-latest`). Las tablas completas están archivadas en `benchmarks/results/hw/README.md`.

| Generación | GPU (2x físicas) | SM | Interconexión | Resultados verificados clave |
| :--- | :--- | :---: | :---: | :--- |
| **Volta** | Tesla V100-SXM2-16GB | 7.0 | NVLink2 | 111/111 ejecutables OK, port FA1 C-ABI 5/5 PASS, aceleración de CPU Xeon AVX2+FMA BLIS 3.95x–5.89x |
| **Turing** | Tesla T4 | 7.5 | PCIe | 117/117 OK, 25/25 SPMD >= 0.99x, UltraSpeed 282 tok/s |
| **Ampere** | A100-SXM4-80GB | 8.0 | NVLink12 | 25/25 SPMD >= 0.99x, DDP2 2.09x, Split-KV FlashDecoding en 108-SM 1.64x |
| **Ada** | RTX 4090 | 8.9 | PCIe | **GPU 39/39 (100% >= PyTorch)**, UltraSpeed 1,691 tok/s AR / 2,393 tok/s DFlash, CudaGraph 3.04x |
| **Hopper** | H100-SXM5-80GB | 9.0 | NVLink6 | VRAM 38/39 (97.4%), RAM 36/38 (94.7%), CPU FA2 con mosaico L1 e IRFFT sin búfer temporal (zero-scratch) |
| **Blackwell DC** | B200 | 10.0 | NVLink18 | **4,778.9 TFLOPS NVFP4**, 3,059.4 TFLOPS FP8, FA4 `tcgen05+TMEM` 57.84 TFLOPS, UltraSpeed 1,646 tok/s AR / 2,385 tok/s DFlash |
| **Blackwell WS** | RTX 5060 Ti | 12.0 | PCIe | 117/117 OK, VRAM 38/39 (97.4%), NVFP4 331.2 TFLOPS, UltraSpeed 808 tok/s, 24/25 SPMD >= 1.00x |

### 6.1 Comparación directa en vivo: SM89 (`RTX 4090`) frente a SM120 (`RTX 5060 Ti`)

| Métrica | Ada Lovelace `SM 8.9` (`2× RTX 4090 24GB`) | Blackwell WS `SM 12.0` (`2× RTX 5060 Ti 16GB`) |
| :--- | :---: | :---: |
| **Cómputo en 1 GPU (`>= 1.0× PT`)** | **`39/39 (100%)`** | `37/39 (94.9%)` |
| **VRAM (`<= PT`) / RAM (`<= PT`)** | `36/39` · `35/38` | **`38/39 (97.4%)`** · `35/38` |
| **BF16 GEMM / NVFP4 GEMM** | **`136.8 TFLOPS`** / — | `48.4 TFLOPS` / **`331.2 TFLOPS`** |
| **Decodificación UltraSpeed (`AR` / `DFlash`)** | **`1,691.1 tok/s` / `2,393.3 tok/s`** | **`808.1 tok/s` / `798.8 tok/s`** |
| **Aceleración de reproducción CudaGraph** | **`3.04×`** | **`3.76×`** |
| **SPMD en 2 GPUs (`>= 0.98×`)** | `23/25` (`ep2 1.05×`, `tp2 1.03×`, `ddp2 1.03×`) | **`24/25 (>= 1.00×)`** |
| **`Qwen/Qwen3.5-4B` real (`SynOP-Serve` externo)** | Pendiente de GPU SM89 libre\* | **`36.5 tok/s` (`paged_sink+tq3_qjl`), `30.79×` (`sink+tq3_qjl` @ 2K)** |

*\*Las GPUs locales `4× RTX 6000 Ada (SM 8.9)` estaban ocupadas (`92–99%`) durante la ejecución; las cifras sin medir de Qwen3.5-4B en SM89 se dejan intencionadamente pendientes.*

### 6.2 Matriz de serving componible desacoplado (`SM 12.0`, `Qwen/Qwen3.5-4B` real mediante `SynOP-Serve` externo)

El núcleo de `SynOP` proporciona **primitivas de serving ortogonales e independientes del modelo** (`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink` × `F32`, `INT8`, `FP8_E4M3FN`, `TurboQuant 2/3/4-bit ± 1-bit QJL`). Los motores de serving específicos de cada modelo residen **fuera** de la biblioteca central (por ejemplo, `../SynOP-Serve/`). Informe completo en JSON/MD: `benchmarks/results/hw/serving_composable_matrix.md`.

| Long. de prompt | Combinación (`mode+codec`) | KV activo | Comp. vs BF16 | Cos paso 10 / Coincid. | Prefill (tok/s) | Decode (tok/s) |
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
| `2,048` | `sink+tq3_qjl` (4 FP32 + ventana 256) | **`2.09 MiB`** | **`30.79×`** | — | `674.8` | `32.0` |

- **Línea base oficial de HF `transformers 5.27.1` (`cuda:1`, BF16)**: `17.2 tok/s` (`prefill cos = 0.999834`, coincidencia exacta Top-1).
- **Decodificación especulativa MTP de 1 paso (Batched-2)**: `lossless=True`, **`83.3%` de aceptación (`10/12`)**, `21.6 tok/s`.
- **Nota sobre 2 bits**: `paged+tq2_qjl` ofreció una compresión de `5.95×` y `36.3 tok/s` (`cos=0.95527`, `2/24` de divergencia en tokens greedy en el prompt de prueba); todos los modos de 3 bits y 4 bits coincidieron **`24/24`**.
