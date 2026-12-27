# 10. 모델 I/O (GGUF & Safetensors), HuggingFace 가속, PyTorch 호환성 및 하드웨어 벤치마크

SynOP은 **1급 프로덕션 가중치 포맷**(**GGUF** 및 **Safetensors**)과 **하위 레거시 임포트 포맷**(`.pt`, `.pth`, `.bin`, `.h5`)을 명확히 구분하고, 실행 중인 HuggingFace/PyTorch 모델을 단 1줄로 Rust 가속하며, 하드웨어 비종속 실행(`accel()`)을 강제하고, Multi-OS CI와 함께 검증된 7세대 NVIDIA 하드웨어 벤치마크를 제공합니다.

---

## 1. 체크포인트 및 모델 가중치 포맷

SynOP은 피클 없는(zero-pickle) 메모리 안전 기본 포맷 두 가지를 중심으로 프로덕션 모델 저장을 표준화하며, 기존 프레임워크 종속 덤프는 하위 임포트 포맷으로 취급합니다.

### 1.1 기본 포맷 (메인 — 모든 파이프라인에 권장)

| 포맷 | 주요 역할 | 핵심 특성 | SynOP 진입점 |
| :--- | :--- | :--- | :--- |
| **GGUF (v3 mmap)** | 양자화 추론, 엣지 및 로컬 서빙 | 제로카피 `mmap`, 네이티브 `Q4_0` / `Q4_K_M` / `Q8_0` / `FP8` / `NVFP4` 양자화 블록, 내장 토크나이저 및 메타데이터, 최소 호스트 RAM | `synop_io::GgufReader`, `synop.io`, `synop.serve` |
| **Safetensors** | 전정밀도 및 BF16/FP16 학습, 파인튜닝, 샤딩 LLM 가중치 | 제로 피클 메모리 안전성, 단일 파일(`model.safetensors`) 및 샤딩(`model.safetensors.index.json`), `F32`/`F64`/`F16`/`BF16`/`I64`/`I32`/`I16`/`I8`/`U8`/`BOOL` | `synop.load("model.safetensors")`, `synop.load_safetensors_file(...)`, `synop.from_pretrained(dir)` |

```python
import synop

# Primary 1: Load a single or sharded Safetensors HuggingFace directory (zero-dependency)
bundle = synop.from_pretrained("./Qwen2.5-7B-Instruct")
print(bundle.architecture, bundle.num_tensors, bundle.num_parameters)

# Primary 2: Load a standalone Safetensors weight file directly
weights = synop.load("model.safetensors", map_location="auto")
```

### 1.2 하위 / 레거시 임포트 포맷 (호환 서브 포맷)

레거시 포맷은 외부 프레임워크 설치 없이 **기존 체크포인트를 SynOP으로 임포트**하기 위해 지원합니다. 프로덕션 학습이나 서빙에는 임포트한 가중치를 **Safetensors** 또는 **GGUF**로 변환해 사용하시기 바랍니다.

| 서브 포맷 | 출처 | SynOP 지원 메커니즘 | 비고 |
| :--- | :--- | :--- | :--- |
| **`.pt` / `.pth`** | PyTorch `torch.save` ZIP 아카이브 | 무의존성 제한 `Unpickler` (`synop.io_pytorch`, `synop.load`를 통해 자동 디스패치) | `torch` 임포트 없이 `F32`/`F64`/`F16`/`BF16`/`I64`/`Bool` 및 스트라이드 뷰를 `synop.Tensor`로 직접 재구성 |
| **`.bin`** | 레거시 HuggingFace `pytorch_model.bin` (단일 및 샤딩 `pytorch_model.bin.index.json`) | `synop.from_pretrained(dir)` 및 `synop.load(...)`에서 자동 감지 | 가능하면 항상 `model.safetensors` 사용을 권장 |
| **`.h5` / `.hdf5`** | Keras / TensorFlow / 과학용 HDF5 아카이브 | 표준 HDF5 텐서 추출 후 `synop.from_numpy(...)` / `synop.from_dlpack(...)`로 하위 임포트 | 적재 후 `.safetensors` 또는 `.gguf`로 내보내기 권장 |

```python
import synop

# Subordinate import: read a PyTorch .pt/.pth/.bin checkpoint with zero `torch` dependency
sd = synop.load("legacy_checkpoint.pt", map_location="cpu")
model.load_state_dict(sd, strict=True)
```

---

## 2. 라이브 HuggingFace 및 PyTorch Rust 가속 (`synop.accelerate`)

SynOP은 HuggingFace Hub, 토크나이저, `datasets` 생태계를 중복 구현하는 대신, 표준 HuggingFace 도구로 모델과 데이터셋을 불러온 뒤 단 1줄로 즉시 가속할 수 있도록 지원합니다.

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

- `Linear`, `LayerNorm`, `Embedding`, `RNNCell`/`LSTMCell`/`GRUCell`(Rust `Tape` BPTT 지원), 18종 활성화 함수, `Sequential`/`ModuleList`/`ModuleDict`와 함께 HuggingFace 정규화·블록 규약(`LlamaRMSNorm`, `Qwen2RMSNorm`, `MistralRMSNorm`, `GemmaRMSNorm`)을 자동으로 인식합니다.
- **제로카피 DLPack**을 통해 가중치를 전송합니다(`src/python/dlpack.rs`에서 `Complex64`/`Complex128` 네이티브 지원).

---

## 3. 하드웨어 비종속 실행 및 통합 `AnalysisEngine`

SynOP은 벤더 종속과 기울기 상태 버그를 제거하기 위한 아키텍처 가드레일과 정밀 수치 감사·편집 체계를 강제합니다.

1. **`.cuda()` 벤더 종속 제거**: 사용자 코드가 **CUDA, ROCm, Metal, Vulkan, TPU, NPU, CPU** 간에 이동해도 깨지지 않도록 `Tensor.cuda()`, `Module.cuda()`, `synop.cuda`를 의도적으로 제외했습니다.
   - **`tensor.accel()`** / **`module.accel()`**(`"auto"` 기준으로 사용 가능한 최적 가속기로 라우팅)과 **`synop.accelerator`**(`list_devices`, `current_accelerator`, `is_available`, `device_count`, `synchronize`, `empty_cache`)를 사용합니다.
2. **통합 `AnalysisEngine` 기울기 라이프사이클**: `nn.Module`에서는 `zero_grad()`와 `requires_grad_()`를 의도적으로 생략했습니다. 모든 기울기 검증, 클리핑, 누적은 전적으로 `AnalysisEngine`(`synop.calculus_engine`)과 `synop.optim`이 관리합니다.
3. **스코프·전역 `strict_finite` 가드 + 정밀 감사 및 결정론적 가중치 편집 (`synop.inspect`)**:
   - `with synop.strict_finite():`(또는 `synop.set_strict_finite(True)`)를 활성화하면 모든 연산·손실·레이어에서 생성되는 `NaN`/`Inf`를 생성 시점에 즉시 거부하며, 모든 CPU/가속기 텐서 경계에서 `synop.verify_finite(tensor)`를 호출할 수 있습니다.
   - **포렌식 감지 (`audit_model`, `audit_activations`, `audit_grads`, `audit_tensor`)** (`crates/synop-inspect/src/weight_editor.rs`, `#![forbid(unsafe_code)]`): `NaN`/`+Inf`/`-Inf`의 정확한 좌표, 죽은 행(dead rows), 폭발 원소, 붕괴된 중복 행, SVD 유효 랭크(effective rank) 및 조건수(condition number), 중첩 서브모듈 활성화 이상(`ReLU`로 가려진 경우까지 포함한 `NaN`/포화/죽은 활성화), 기울기 이상(`NaN`/소실/폭발 `||g||/||w||`)을 보고합니다.
   - **결정론적 가중치 편집 (`WeightEditor`)**: 스냅샷 롤백(`snapshot_weights` / `restore_weights`)을 갖춘 명시적·영수증 추적 기반 가중치 수정을 제공합니다. `patch_weights`, `reinit_rows`(`kaiming`/`xavier`/`orthogonal`), `rescale_spectral`, `project_out_direction`($W(I - vv^\top)$), 영공간(null-space) 제약 `rank1_update`, `blend_weights`(`lerp`/`slerp`)를 지원합니다.

---

## 4. PyTorch 호환 Python API 표면 (470+ 검증 완료 API)

모든 핵심 네임스페이스는 PyTorch와 1:1로 검증되었습니다(`tests/test_longtail_80_ops.py`, `tests/test_pytorch_full_parity.py`, `tests/test_tensor_methods_and_autograd.py`, `tests/test_pytorch_surface_131.py`, `tests/test_native_autograd_and_pt_loader.py`, `tests/test_hf_accelerate_bridge.py`).

| 네임스페이스 | 지원 범위 | 주요 내용 |
| :--- | :--- | :--- |
| `synop.Tensor` | **116개 메서드** | 네이티브 Rust `PyTensor` 뷰(`t`, `flatten`, `unflatten`, `unbind`, `narrow`, `select`), 형변환(`float`/`half`/`bfloat16`/`long`/`bool`), 제로카피 `numpy()`, 진정한 `PyRefMut` 인플레이스 체이닝(`add_`/`mul_`/`zero_`/`fill_`/`clamp_`), `accel()` |
| `synop.nn.init` | **15개 함수** | `xavier_uniform_`, `xavier_normal_`, `kaiming_uniform_`, `kaiming_normal_`, `trunc_normal_`, `orthogonal_`, `dirac_`, `sparse_`, `calculate_gain` 등 |
| `synop.nn.*Loss` | **21개 모듈** | `CrossEntropyLoss`, `NLLLoss`, `BCEWithLogitsLoss`, `BCELoss`, `MSELoss`, `L1Loss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss`, `CTCLoss`, `TripletMarginLoss` 등 (핵심 8종은 Rust `Tape`에 직접 연결) |
| `synop.nn.functional` | **71개 함수** | 손실 함수 20종 + 레이어/풀링/정규화/활성화/SDPA 51종(`linear`, `conv1d/2d/3d`, `max_pool2d`, `layer_norm`, `group_norm`, `rms_norm`, `scaled_dot_product_attention`을 Rust `Tape`에 직접 연결) |
| `synop.nn` & `nn.utils` | **90+ 모듈 + 8개 유틸** | 컨테이너(`ModuleList`/`ModuleDict`/`ParameterList`/`ParameterDict`), `RNN`/`LSTM`/`GRU` + `Tape` BPTT 셀, `Transformer`, `RMSNorm`, `clip_grad_norm_`, `weight_norm`, `spectral_norm`, `fuse_conv_bn_eval` |
| `synop.ops` (롱테일) | **80개 연산자** | 인덱싱(`index_put`/`searchsorted`/`cdist`/`pdist`), 특수 수학(`erf`/`digamma`/`bessel`/비트 연산), 선형대수(`lu_factor`/`lstsq`/`eigvals`/`kron`/`tensordot`), 신호/비전(`fftn`/`unfold`/`fold`/`pixel_shuffle`/`affine_grid`), 통계/분포, 희소 CSR/COO, 중첩 텐서 |
| `synop.optim` & `lr_scheduler` | **12개 옵티마이저 + 15개 스케줄러** | `AdamW`, `Adam`, `SGD`, `RMSprop`, `Lion`, `Muon`, `Adagrad`, `Adadelta`, `Adamax`, `ASGD`, `NAdam`, `RAdam`, `LBFGS`, `CosineAnnealingLR`, `OneCycleLR`, `CyclicLR`, `SequentialLR`, `ChainedScheduler` |
| `synop.data` | **18개 클래스/함수** | `Dataset`, `IterableDataset`, `TensorDataset`, `ConcatDataset`, `Subset`, `DataLoader`, `DistributedSampler`, `WeightedRandomSampler`, `BatchSampler`, `random_split`, `from_hf_dataset` |
| `synop.special` & `synop.func` | **18개 함수** | `erf`, `erfc`, `gammaln`, `digamma`, `expit`, `logit`, `logsumexp`, `entr`, `ndtr`, `vmap`, `jacrev`, `jacfwd`, `hessian`, `vjp` |

---

## 5. 다중 언어 런타임 CPU 스레드 제어

SynOP은 유휴 상태에서 호스트 CPU를 점유하지 않으며(스레드가 OS `Condvar`에서 대기해 **유휴 CPU 0%** 유지), 모든 호스트 언어에 동일한 런타임 스레드 제어 인터페이스를 제공합니다.

- **환경 변수 기본값**: `SYNOP_NUM_THREADS=<N>`
- **Rust**: `synop_hal::set_num_threads(n)` / `synop_hal::get_num_threads()`
- **Python**: `synop.set_num_threads(n)` / `synop.get_num_threads()`
- **C99 FFI**: `synop_set_num_threads(n)` / `synop_get_num_threads()`
- **Node.js / TypeScript**: `setNumThreads(n)` / `getNumThreads()`

---

## 6. 7세대 물리 하드웨어 및 Multi-OS 검증

SynOP은 물리 2-GPU 시스템에서 **7세대 연속 NVIDIA GPU 아키텍처(`SM 7.0 -> SM 12.0`)** 전반에 걸쳐 PyTorch와 1:1 벤치마크를 수행했습니다(`ubuntu-latest`, `windows-latest`, `macos-latest` 대상 상시 Multi-OS GitHub Actions CI 포함). 전체 결과표는 `benchmarks/results/hw/README.md`에 아카이브되어 있습니다.

| 세대 | GPU (물리 2x) | SM | 인터커넥트 | 주요 검증 결과 |
| :--- | :--- | :---: | :---: | :--- |
| **Volta** | Tesla V100-SXM2-16GB | 7.0 | NVLink2 | 111/111 실행 OK, FA1 C-ABI 포트 5/5 PASS, Xeon AVX2+FMA BLIS 3.95x–5.89x CPU 가속 |
| **Turing** | Tesla T4 | 7.5 | PCIe | 117/117 OK, 25/25 SPMD >= 0.99x, UltraSpeed 282 tok/s |
| **Ampere** | A100-SXM4-80GB | 8.0 | NVLink12 | 25/25 SPMD >= 0.99x, DDP2 2.09x, 108-SM Split-KV FlashDecoding 1.64x |
| **Ada** | RTX 4090 | 8.9 | PCIe | **GPU 39/39 (100% >= PyTorch)**, UltraSpeed 1,691 tok/s AR / 2,393 tok/s DFlash, CudaGraph 3.04x |
| **Hopper** | H100-SXM5-80GB | 9.0 | NVLink6 | VRAM 38/39 (97.4%), RAM 36/38 (94.7%), L1 타일 CPU FA2 및 제로 스크래치 IRFFT |
| **Blackwell DC** | B200 | 10.0 | NVLink18 | **4,778.9 TFLOPS NVFP4**, 3,059.4 TFLOPS FP8, FA4 `tcgen05+TMEM` 57.84 TFLOPS, UltraSpeed 1,646 tok/s AR / 2,385 tok/s DFlash |
| **Blackwell WS** | RTX 5060 Ti | 12.0 | PCIe | 117/117 OK, VRAM 38/39 (97.4%), NVFP4 331.2 TFLOPS, UltraSpeed 808 tok/s, 24/25 SPMD >= 1.00x |

### 6.1 SM89 (`RTX 4090`) vs SM120 (`RTX 5060 Ti`) 실시간 병렬 비교

| 지표 | Ada Lovelace `SM 8.9` (`2× RTX 4090 24GB`) | Blackwell WS `SM 12.0` (`2× RTX 5060 Ti 16GB`) |
| :--- | :---: | :---: |
| **단일 GPU 연산 (`>= 1.0× PT`)** | **`39/39 (100%)`** | `37/39 (94.9%)` |
| **VRAM (`<= PT`) / RAM (`<= PT`)** | `36/39` · `35/38` | **`38/39 (97.4%)`** · `35/38` |
| **BF16 GEMM / NVFP4 GEMM** | **`136.8 TFLOPS`** / — | `48.4 TFLOPS` / **`331.2 TFLOPS`** |
| **UltraSpeed 디코드 (`AR` / `DFlash`)** | **`1,691.1 tok/s` / `2,393.3 tok/s`** | **`808.1 tok/s` / `798.8 tok/s`** |
| **CudaGraph 리플레이 가속비** | **`3.04×`** | **`3.76×`** |
| **2-GPU SPMD (`>= 0.98×`)** | `23/25` (`ep2 1.05×`, `tp2 1.03×`, `ddp2 1.03×`) | **`24/25 (>= 1.00×)`** |
| **실제 `Qwen/Qwen3.5-4B` (외부 `SynOP-Serve`)** | 유휴 SM89 GPU 대기 중\* | **`36.5 tok/s` (`paged_sink+tq3_qjl`), `30.79×` (`sink+tq3_qjl` @ 2K)** |

*\*측정 당시 로컬 `4× RTX 6000 Ada (SM 8.9)` GPU가 점유 상태(`92–99%`)였기 때문에, 미측정 SM89 Qwen3.5-4B 수치는 의도적으로 대기 상태로 남겨 두었습니다.*

### 6.2 분리형 조합 가능 서빙 매트릭스 (`SM 12.0`, 외부 `SynOP-Serve` 기반 실제 `Qwen/Qwen3.5-4B`)

코어 `SynOP`은 **직교하는 모델 비종속 서빙 프리미티브**(`FlashAttention`, `PagedAttention`, `AttentionSink`, `PagedAttentionSink` × `F32`, `INT8`, `FP8_E4M3FN`, `TurboQuant 2/3/4-bit ± 1-bit QJL`)를 제공합니다. 모델별 서빙 엔진은 코어 라이브러리 **외부**에 위치합니다(예: `../SynOP-Serve/`). 전체 JSON/MD 리포트는 `benchmarks/results/hw/serving_composable_matrix.md`에서 확인할 수 있습니다.

| 프롬프트 길이 | 조합 (`mode+codec`) | 활성 KV | BF16 대비 압축률 | Step-10 코사인 / 일치 | 프리필 (tok/s) | 디코드 (tok/s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `30` | `flash+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `556.5` | `33.8` |
| `30` | `flash+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98616` · **24/24** | **`591.6`** | `36.0` |
| `30` | `paged+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `562.0` | `30.0` |
| `30` | `paged+int8` | `861.2 KB` | `1.97×` | `0.99982` · **24/24** | `553.1` | `32.9` |
| `30` | `paged+fp8_e4m3` | `861.2 KB` | `1.97×` | `0.99972` · **24/24** | `553.5` | `26.4` |
| `30` | `paged+tq3_fast` | `331.2 KB` | **`5.12×`** | `0.98389` · **24/24** | `557.8` | **`36.5`** |
| `30` | `paged+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.2` | `36.4` |
| `30` | `paged+tq4_qjl` | `496.9 KB` | **`3.41×`** | `0.99776` · **24/24** | `554.0` | `36.4` |
| `30` | `sink+tq3_qjl` (4 FP32 싱크) | `617.4 KB` | **`2.75×`** | `0.99065` · **24/24** | `559.5` | `35.2` |
| `30` | `paged_sink+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.1` | `36.4` |
| `2,048` | `paged+f32` | `128.94 MiB` | `0.50×` | — | `674.1` | `12.0` |
| `2,048` | `paged+fp8_e4m3` | `32.74 MiB` | `1.97×` | — | `672.3` | `6.2` |
| `2,048` | `paged+tq3_fast` | `12.59 MiB` | **`5.12×`** | — | `672.8` | `33.1` |
| `2,048` | `paged_sink+tq3_qjl` | `14.86 MiB` | **`4.34×`** | — | **`1,016.5`** | **`36.5`** |
| `2,048` | `sink+tq3_qjl` (4 FP32 + 256 Win) | **`2.09 MiB`** | **`30.79×`** | — | `674.8` | `32.0` |

- **공식 HF `transformers 5.27.1` 베이스라인 (`cuda:1`, BF16)**: `17.2 tok/s` (`prefill cos = 0.999834`, Top-1 정확 일치).
- **Batched-2 1-Step MTP 투기적 디코딩**: `lossless=True`, **수락률 `83.3%` (`10/12`)**, `21.6 tok/s`.
- **2-bit 참고**: `paged+tq2_qjl`은 `5.95×` 압축과 `36.3 tok/s`를 달성했으며(`cos=0.95527`, 테스트 프롬프트에서 그리디 토큰 `2/24` 분기), 모든 3-bit 및 4-bit 모드는 **`24/24`** 일치를 기록했습니다.
