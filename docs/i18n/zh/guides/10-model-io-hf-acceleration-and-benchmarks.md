# 10. 模型 I/O（GGUF 与 Safetensors）、HuggingFace 加速、PyTorch 对等与硬件基准

SynOP 将**一等生产级权重格式**（**GGUF** 与 **Safetensors**）与**从属历史导入格式**（`.pt`、`.pth`、`.bin`、`.h5`）明确分离，为运行中的 HuggingFace/PyTorch 模型提供 1 行代码的 Rust 加速，强制执行硬件无关调度（`accel()`），并随多操作系统 CI 附带经实测验证的 7 代 NVIDIA 硬件基准数据。

---

## 1. 检查点与模型权重格式

SynOP 围绕两种零 pickle、内存安全的主格式统一生产模型存储，并将传统框架专属转储文件作为从属导入格式处理。

### 1.1 主格式（主力方案 — 推荐用于所有管线）

| 格式 | 主要定位 | 核心特性 | SynOP 入口 |
| :--- | :--- | :--- | :--- |
| **GGUF (v3 mmap)** | 量化推理、边缘端与本地推理服务 | 零拷贝 `mmap`、原生 `Q4_0` / `Q4_K_M` / `Q8_0` / `FP8` / `NVFP4` 量化块、内嵌分词器与元数据、极低主机内存占用 | `synop_io::GgufReader`、`synop.io`、`synop.serve` |
| **Safetensors** | 全精度及 BF16/FP16 训练、微调、分片 LLM 权重 | 零 pickle 内存安全、单文件（`model.safetensors`）与分片（`model.safetensors.index.json`）、`F32`/`F64`/`F16`/`BF16`/`I64`/`I32`/`I16`/`I8`/`U8`/`BOOL` | `synop.load("model.safetensors")`、`synop.load_safetensors_file(...)`、`synop.from_pretrained(dir)` |

```python
import synop

# Primary 1: Load a single or sharded Safetensors HuggingFace directory (zero-dependency)
bundle = synop.from_pretrained("./Qwen2.5-7B-Instruct")
print(bundle.architecture, bundle.num_tensors, bundle.num_parameters)

# Primary 2: Load a standalone Safetensors weight file directly
weights = synop.load("model.safetensors", map_location="auto")
```

### 1.2 从属 / 历史导入格式（兼容子格式）

支持历史格式是为了在无需安装外部框架的前提下**将现有检查点导入** SynOP；用于生产训练或推理服务时，请将导入后的权重转换为 **Safetensors** 或 **GGUF**。

| 子格式 | 来源 | SynOP 支持机制 | 说明 |
| :--- | :--- | :--- | :--- |
| **`.pt` / `.pth`** | PyTorch `torch.save` ZIP 归档 | 零依赖受限 `Unpickler`（`synop.io_pytorch`，经由 `synop.load` 自动分发） | 无需导入 `torch`，直接将 `F32`/`F64`/`F16`/`BF16`/`I64`/`Bool` 及跨步视图重建为 `synop.Tensor` |
| **`.bin`** | 旧版 HuggingFace `pytorch_model.bin`（单文件与分片 `pytorch_model.bin.index.json`） | 由 `synop.from_pretrained(dir)` 与 `synop.load(...)` 自动识别 | 只要存在 `model.safetensors`，均应优先使用 |
| **`.h5` / `.hdf5`** | Keras / TensorFlow / 科学计算 HDF5 归档 | 通过标准 HDF5 张量提取并接入 `synop.from_numpy(...)` / `synop.from_dlpack(...)` 进行从属导入 | 导入完成后建议导出为 `.safetensors` 或 `.gguf` |

```python
import synop

# Subordinate import: read a PyTorch .pt/.pth/.bin checkpoint with zero `torch` dependency
sd = synop.load("legacy_checkpoint.pt", map_location="cpu")
model.load_state_dict(sd, strict=True)
```

---

## 2. 实时 HuggingFace 与 PyTorch Rust 加速（`synop.accelerate`）

SynOP 并不重复构建 HuggingFace Hub、分词器与 `datasets` 生态，而是允许用户继续使用标准 HuggingFace 工具加载模型与数据集，并通过 1 行代码立即加速：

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

- 自动识别 HuggingFace 归一化层与模块约定（`LlamaRMSNorm`、`Qwen2RMSNorm`、`MistralRMSNorm`、`GemmaRMSNorm`），同时覆盖 `Linear`、`LayerNorm`、`Embedding`、`RNNCell`/`LSTMCell`/`GRUCell`（基于 Rust `Tape` 的 BPTT）、18 种激活函数以及 `Sequential`/`ModuleList`/`ModuleDict`。
- 通过**零拷贝 DLPack** 传输权重（`src/python/dlpack.rs` 原生支持 `Complex64`/`Complex128`）。

---

## 3. 硬件无关执行与统一 `AnalysisEngine`

SynOP 强制实施两项架构护栏，以消除厂商锁定与梯度状态缺陷：

1. **杜绝 `.cuda()` 厂商锁定**：刻意排除 `Tensor.cuda()`、`Module.cuda()` 与 `synop.cuda`，确保用户代码在 **CUDA、ROCm、Metal、Vulkan、TPU、NPU 与 CPU** 之间迁移时永不中断。
   - 使用 **`tensor.accel()`** / **`module.accel()`**（自动路由至 `"auto"` 最佳可用加速器）以及 **`synop.accelerator`**（`list_devices`、`current_accelerator`、`is_available`、`device_count`、`synchronize`、`empty_cache`）。
2. **统一 `AnalysisEngine` 梯度生命周期**：`nn.Module` 刻意省略 `zero_grad()` 与 `requires_grad_()`。所有梯度校验、裁剪与累积均专属由 `AnalysisEngine`（`synop.calculus_engine`）与 `synop.optim` 管控。
3. **作用域与全局 `strict_finite` 守卫 + 精度审计与确定性权重编辑（`synop.inspect`）**：
   - 启用 `with synop.strict_finite():`（或 `synop.set_strict_finite(True)`），在生成时刻即拒绝全部算子、损失与网络层产生的任何 `NaN`/`Inf`，并在任意 CPU/加速器张量边界调用 `synop.verify_finite(tensor)`。
   - **取证级检测（`audit_model`、`audit_activations`、`audit_grads`、`audit_tensor`）**（`crates/synop-inspect/src/weight_editor.rs`，`#![forbid(unsafe_code)]`）：报告 `NaN`/`+Inf`/`-Inf` 的精确坐标、死行、爆炸元素、坍塌重复行、SVD 有效秩与条件数、嵌套子模块激活异常（即便被 `ReLU` 掩蔽仍可检出 `NaN`/饱和/死激活）以及梯度异常（`NaN`/消失/爆炸 `||g||/||w||`）。
   - **确定性权重编辑（`WeightEditor`）**：显式、带回执追踪且支持快照回滚（`snapshot_weights` / `restore_weights`）的权重修改操作：`patch_weights`、`reinit_rows`（`kaiming`/`xavier`/`orthogonal`）、`rescale_spectral`、`project_out_direction`（$W(I - vv^\top)$）、零空间约束 `rank1_update` 与 `blend_weights`（`lerp`/`slerp`）。

---

## 4. 兼容 PyTorch 的 Python API 表面（470+ 经验证 API）

所有核心命名空间均与 PyTorch 完成 1:1 对等验证（`tests/test_longtail_80_ops.py`、`tests/test_pytorch_full_parity.py`、`tests/test_tensor_methods_and_autograd.py`、`tests/test_pytorch_surface_131.py`、`tests/test_native_autograd_and_pt_loader.py`、`tests/test_hf_accelerate_bridge.py`）：

| 命名空间 | 覆盖范围 | 核心亮点 |
| :--- | :--- | :--- |
| `synop.Tensor` | **116 个方法** | 原生 Rust `PyTensor` 视图（`t`、`flatten`、`unflatten`、`unbind`、`narrow`、`select`）、类型转换（`float`/`half`/`bfloat16`/`long`/`bool`）、零拷贝 `numpy()`、真正的 `PyRefMut` 原地链式调用（`add_`/`mul_`/`zero_`/`fill_`/`clamp_`）、`accel()` |
| `synop.nn.init` | **15 个函数** | `xavier_uniform_`、`xavier_normal_`、`kaiming_uniform_`、`kaiming_normal_`、`trunc_normal_`、`orthogonal_`、`dirac_`、`sparse_`、`calculate_gain` 等 |
| `synop.nn.*Loss` | **21 个模块** | `CrossEntropyLoss`、`NLLLoss`、`BCEWithLogitsLoss`、`BCELoss`、`MSELoss`、`L1Loss`、`SmoothL1Loss`、`HuberLoss`、`KLDivLoss`、`CTCLoss`、`TripletMarginLoss` 等（核心 8 项直连 Rust `Tape`） |
| `synop.nn.functional` | **71 个函数** | 20 个损失函数 + 51 个网络层/池化/归一化/激活函数/SDPA（`linear`、`conv1d/2d/3d`、`max_pool2d`、`layer_norm`、`group_norm`、`rms_norm`、`scaled_dot_product_attention` 直连 Rust `Tape`） |
| `synop.nn` 与 `nn.utils` | **90+ 个模块 + 8 个工具** | 容器（`ModuleList`/`ModuleDict`/`ParameterList`/`ParameterDict`）、`RNN`/`LSTM`/`GRU` + `Tape` BPTT 单元、`Transformer`、`RMSNorm`、`clip_grad_norm_`、`weight_norm`、`spectral_norm`、`fuse_conv_bn_eval` |
| `synop.ops`（长尾算子） | **80 个算子** | 索引（`index_put`/`searchsorted`/`cdist`/`pdist`）、特殊数学函数（`erf`/`digamma`/`bessel`/按位运算）、线性代数（`lu_factor`/`lstsq`/`eigvals`/`kron`/`tensordot`）、信号/视觉（`fftn`/`unfold`/`fold`/`pixel_shuffle`/`affine_grid`）、统计/分布、稀疏 CSR/COO、嵌套张量 |
| `synop.optim` 与 `lr_scheduler` | **12 个优化器 + 15 个调度器** | `AdamW`、`Adam`、`SGD`、`RMSprop`、`Lion`、`Muon`、`Adagrad`、`Adadelta`、`Adamax`、`ASGD`、`NAdam`、`RAdam`、`LBFGS`、`CosineAnnealingLR`、`OneCycleLR`、`CyclicLR`、`SequentialLR`、`ChainedScheduler` |
| `synop.data` | **18 个类/函数** | `Dataset`、`IterableDataset`、`TensorDataset`、`ConcatDataset`、`Subset`、`DataLoader`、`DistributedSampler`、`WeightedRandomSampler`、`BatchSampler`、`random_split`、`from_hf_dataset` |
| `synop.special` 与 `synop.func` | **18 个函数** | `erf`、`erfc`、`gammaln`、`digamma`、`expit`、`logit`、`logsumexp`、`entr`、`ndtr`、`vmap`、`jacrev`、`jacfwd`、`hessian`、`vjp` |

---

## 5. 跨语言运行时 CPU 线程控制

SynOP 在空闲时绝不占满主机 CPU（线程在操作系统 `Condvar` 上挂起，保持 **0% 空闲 CPU** 占用），并在全部宿主语言中暴露完全一致的运行时线程控制接口：

- **环境变量默认值**：`SYNOP_NUM_THREADS=<N>`
- **Rust**：`synop_hal::set_num_threads(n)` / `synop_hal::get_num_threads()`
- **Python**：`synop.set_num_threads(n)` / `synop.get_num_threads()`
- **C99 FFI**：`synop_set_num_threads(n)` / `synop_get_num_threads()`
- **Node.js / TypeScript**：`setNumThreads(n)` / `getNumThreads()`

---

## 6. 7 代物理硬件与多操作系统验证

SynOP 已在物理双卡系统上跨越 **7 代连续 NVIDIA GPU 架构（`SM 7.0 -> SM 12.0`）** 与 PyTorch 进行 1:1 基准实测（并配合覆盖 `ubuntu-latest`、`windows-latest` 与 `macos-latest` 的多操作系统 GitHub Actions 持续集成）。完整结果表格归档于 `benchmarks/results/hw/README.md`。

| 架构世代 | GPU（双卡物理机） | SM | 互连方式 | 关键验证亮点 |
| :--- | :--- | :---: | :---: | :--- |
| **Volta** | Tesla V100-SXM2-16GB | 7.0 | NVLink2 | 111/111 项可执行 OK、FA1 C-ABI 移植 5/5 PASS、Xeon AVX2+FMA BLIS 3.95x–5.89x CPU 加速 |
| **Turing** | Tesla T4 | 7.5 | PCIe | 117/117 OK、25/25 SPMD >= 0.99x、UltraSpeed 282 tok/s |
| **Ampere** | A100-SXM4-80GB | 8.0 | NVLink12 | 25/25 SPMD >= 0.99x、DDP2 2.09x、108-SM Split-KV FlashDecoding 1.64x |
| **Ada** | RTX 4090 | 8.9 | PCIe | **GPU 39/39 (100% >= PyTorch)**、UltraSpeed 1,691 tok/s AR / 2,393 tok/s DFlash、CudaGraph 3.04x |
| **Hopper** | H100-SXM5-80GB | 9.0 | NVLink6 | VRAM 38/39 (97.4%)、RAM 36/38 (94.7%)、L1 分块 CPU FA2 与零临时缓冲 IRFFT |
| **Blackwell DC** | B200 | 10.0 | NVLink18 | **4,778.9 TFLOPS NVFP4**、3,059.4 TFLOPS FP8、FA4 `tcgen05+TMEM` 57.84 TFLOPS、UltraSpeed 1,646 tok/s AR / 2,385 tok/s DFlash |
| **Blackwell WS** | RTX 5060 Ti | 12.0 | PCIe | 117/117 OK、VRAM 38/39 (97.4%)、NVFP4 331.2 TFLOPS、UltraSpeed 808 tok/s、24/25 SPMD >= 1.00x |

### 6.1 SM89（`RTX 4090`）与 SM120（`RTX 5060 Ti`）实时并排对比

| 指标 | Ada Lovelace `SM 8.9`（`2× RTX 4090 24GB`） | Blackwell WS `SM 12.0`（`2× RTX 5060 Ti 16GB`） |
| :--- | :---: | :---: |
| **单卡计算（`>= 1.0× PT`）** | **`39/39 (100%)`** | `37/39 (94.9%)` |
| **VRAM（`<= PT`） / RAM（`<= PT`）** | `36/39` · `35/38` | **`38/39 (97.4%)`** · `35/38` |
| **BF16 GEMM / NVFP4 GEMM** | **`136.8 TFLOPS`** / — | `48.4 TFLOPS` / **`331.2 TFLOPS`** |
| **UltraSpeed 解码（`AR` / `DFlash`）** | **`1,691.1 tok/s` / `2,393.3 tok/s`** | **`808.1 tok/s` / `798.8 tok/s`** |
| **CudaGraph 重放加速** | **`3.04×`** | **`3.76×`** |
| **双卡 SPMD（`>= 0.98×`）** | `23/25`（`ep2 1.05×`、`tp2 1.03×`、`ddp2 1.03×`） | **`24/25 (>= 1.00×)`** |
| **真实 `Qwen/Qwen3.5-4B`（外部 `SynOP-Serve`）** | 待空闲 SM89 GPU 实测\* | **`36.5 tok/s`（`paged_sink+tq3_qjl`）、`30.79×`（`sink+tq3_qjl` @ 2K）** |

*\*测试期间本地 `4× RTX 6000 Ada (SM 8.9)` GPU 处于占用状态（`92–99%`）；未实测的 SM89 Qwen3.5-4B 数据刻意留待补测。*

### 6.2 解耦可组合推理服务矩阵（`SM 12.0`，经由外部 `SynOP-Serve` 运行真实 `Qwen/Qwen3.5-4B`）

核心库 `SynOP` 提供**正交、模型无关的推理服务原语**（`FlashAttention`、`PagedAttention`、`AttentionSink`、`PagedAttentionSink` × `F32`、`INT8`、`FP8_E4M3FN`、`TurboQuant 2/3/4-bit ± 1-bit QJL`）。面向特定模型的推理引擎位于核心库**之外**（例如 `../SynOP-Serve/`）。完整 JSON/MD 报告见 `benchmarks/results/hw/serving_composable_matrix.md`。

| 提示长度 | 组合（`mode+codec`） | 活跃 KV | 相对 BF16 压缩比 | 第 10 步余弦 / 匹配 | Prefill (tok/s) | Decode (tok/s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `30` | `flash+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `556.5` | `33.8` |
| `30` | `flash+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98616` · **24/24** | **`591.6`** | `36.0` |
| `30` | `paged+f32` | `3,392.0 KB` | `0.50×` | `0.99998` · **24/24** | `562.0` | `30.0` |
| `30` | `paged+int8` | `861.2 KB` | `1.97×` | `0.99982` · **24/24** | `553.1` | `32.9` |
| `30` | `paged+fp8_e4m3` | `861.2 KB` | `1.97×` | `0.99972` · **24/24** | `553.5` | `26.4` |
| `30` | `paged+tq3_fast` | `331.2 KB` | **`5.12×`** | `0.98389` · **24/24** | `557.8` | **`36.5`** |
| `30` | `paged+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.2` | `36.4` |
| `30` | `paged+tq4_qjl` | `496.9 KB` | **`3.41×`** | `0.99776` · **24/24** | `554.0` | `36.4` |
| `30` | `sink+tq3_qjl`（4 个 FP32 sink） | `617.4 KB` | **`2.75×`** | `0.99065` · **24/24** | `559.5` | `35.2` |
| `30` | `paged_sink+tq3_qjl` | `390.9 KB` | **`4.34×`** | `0.98961` · **24/24** | `559.1` | `36.4` |
| `2,048` | `paged+f32` | `128.94 MiB` | `0.50×` | — | `674.1` | `12.0` |
| `2,048` | `paged+fp8_e4m3` | `32.74 MiB` | `1.97×` | — | `672.3` | `6.2` |
| `2,048` | `paged+tq3_fast` | `12.59 MiB` | **`5.12×`** | — | `672.8` | `33.1` |
| `2,048` | `paged_sink+tq3_qjl` | `14.86 MiB` | **`4.34×`** | — | **`1,016.5`** | **`36.5`** |
| `2,048` | `sink+tq3_qjl`（4 个 FP32 + 256 窗口） | **`2.09 MiB`** | **`30.79×`** | — | `674.8` | `32.0` |

- **官方 HF `transformers 5.27.1` 基线（`cuda:1`，BF16）**：`17.2 tok/s`（`prefill cos = 0.999834`，Top-1 精确一致）。
- **批大小 2 单步 MTP 投机解码**：`lossless=True`，**`83.3%` 接受率（`10/12`）**，`21.6 tok/s`。
- **2-bit 说明**：`paged+tq2_qjl` 实现 `5.95×` 压缩比与 `36.3 tok/s`（`cos=0.95527`，在测试提示词上出现 `2/24` 贪心 token 分歧）；所有 3-bit 与 4-bit 模式均达到 **`24/24`** 精确匹配。
