# 连续批处理、零填充变长打包与 YaRN 长上下文适配

:::tldr
- **目标** | 跨 L1 计算层、L3 自动微分层、L5 纯推理服务层、L6 上下文扩展训练层与外部 `SynOP-Serve`，消除推理服务中的填充（padding）浪费以及长上下文训练（`32K–128K`）中的平方级 $[T, T]$ 掩码与注意力显存开销。
- **四大核心支柱** | （1）**零填充变长序列打包（Zero-Padding Varlen Sequence Packing）**（`varlen_pack`、`VarlenBatchPacker`、`ComposableKvCache::attend_varlen_packed_layer` 单内核快速路径，`max_abs_err < 1e-5`）；（2）外部 `SynOP-Serve` 中的**在线迭代级连续批处理（Online Iteration-Level Continuous Batching）**（`LlmModel::forward_varlen_packed`、`UniversalLlmEngine::step_continuous_varlen` + PyO3 绑定，100% 贪婪 Token 一致性）；（3）**7 变体 YaRN / 长上下文 RoPE 缩放**（`RopeScalingConfig`、`rope_scaled_varlen_{fwd,bwd}`，经由 `UniversalHfConfig::parse_rope_scaling()` 自动加载）；（4）**$O(T)$ 显存文档打包训练**（`flash_attn_varlen_bwd` CPU + 无竞争 3 阶段 CUDA NVRTC、`Tape::{rope_scaled_varlen, flash_attn_varlen}`、`ContextExtensionTrainer`）。
- **验证范围** | 所有 CPU 路径、有限差分梯度、贪婪服务一致性以及 `32,768` Token 的 $O(T)$ 打包不变量均已在 `CUDA_VISIBLE_DEVICES=` 环境下完成验证。CUDA NVRTC 内核（`rope_scaled_varlen_*`、`synop_flash_attn_varlen_bwd_*`）已通过静态编译与检查，尚待实机 GPU 执行验证。
:::

---

## 1. 跨层架构（`L1` → `L3` → `L5` → `L6` → 外部 `SynOP-Serve`）

SynOP 使核心 crate 严格保持模型无关（`INV-5`、`synop-serve` 中零训练循环、零第三方 Rust crate 依赖），同时在推理与训练之间统一了不规则（ragged）序列打包、长上下文 RoPE 缩放以及 $O(T)$ 显存变长注意力机制。

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute（不规则打包、7 变体 RoPE 与 O(T) 变长 FlashAttn）"]
        VP["varlen_pack.rs: VarlenCuSeqlensMeta | pack_varlen_f32 | unpack_varlen_f32 | pack_varlen_slices | gather_varlen_{indices,last_tokens}"]:::teal
        RS["rope_scaling.rs: RopeScalingConfig（7 变体） | RopeFreqTable::build | yarn_get_mscale | rope_scaled_varlen_{fwd,bwd}"]:::teal
        FA["flash_attn_varlen_bwd: O(T) 流式 CPU + 3 阶段无竞争 CUDA NVRTC（delta -> dq -> dkv，0 atomicAdd）"]:::copper
        VP --> RS
        RS --> FA
    end

    subgraph L3["L3 synop-math（反向模式自动微分）"]
        TAPE["Tape::rope_scaled_varlen (OpRecord::RopeScaledVarlen) | Tape::flash_attn_varlen (OpRecord::FlashAttnVarlen)"]:::teal
    end

    subgraph L5["L5 synop-serve（纯推理变长打包与 KV 快速路径，INV-5）"]
        PACK["VarlenBatchPacker: pack_step_plan | pack_mixed_inputs -> VarlenPackedBatch (VarlenSeqSlot / VarlenSlotKind)"]:::copper
        CKV["ComposableKvCache::attend_varlen_packed_layer: 单内核快速路径 + 安全回退"]:::teal
        PACK --> CKV
    end

    subgraph L6["L6 synop-framework（32K-128K 文档打包长度适配）"]
        DOC["pack_documents_for_length_adaptation: DocumentPackedBatch（pos 重置=0，-100 边界掩码，O(T)）"]:::slate
        TRN["ContextExtensionCurriculum（4K->128K ABF+YaRN） -> ContextExtensionTrainer"]:::copper
        DOC --> TRN
    end

    subgraph EXT["外部 SynOP-Serve（INV-5 单向边界）"]
        LLM["LlmModel::forward_varlen_packed | StandardDecoderLlm 原生不规则 GEMM | UniversalHfConfig::parse_rope_scaling()"]:::warn
        ENG["UniversalLlmEngine: ContinuousBatchConfig | step_continuous_varlen | generate_continuous_varlen_batch (+ PyO3)"]:::warn
        LLM --> ENG
    end

    VP --> PACK
    RS --> TAPE
    FA --> TAPE
    TAPE --> TRN
    CKV -.->|"仅限 INV-5 公开 API"| LLM
    RS -.->|"仅限 INV-5 公开 API"| LLM
```

:::cards
@card [VARLEN PACK] 零填充不规则序列打包
`synop_compute::varlen_pack` + `synop_serve::VarlenBatchPacker` 去除填充 Token，将序列压缩为带累积偏移 `cu_seqlens` 的 `[total_tokens, H]` 张量，并送入 `ComposableKvCache::attend_varlen_packed_layer` 单内核快速路径（对比顺序执行 `max_abs_err < 1e-5`）。

@card [CONT BATCH] 在线连续批处理（`INV-5`）
外部 `SynOP-Serve` 通过 `LlmModel::forward_varlen_packed` 与 `UniversalLlmEngine::step_continuous_varlen`（含 PyO3 绑定）在单次不规则 GEMM 中协同执行分块预填充（chunked prefill）与解码，实现 100% 贪婪一致性与 `AutoPrefixCache` 命中。

@card [YARN ROPE] 7 变体长上下文 RoPE
`RopeScalingConfig`（`Standard`、`Linear`、`NtkAware`、`DynamicNtk`、`YaRN`、`Llama3`、`LongRoPE`）提供精确的前向/反向传播（36 组组合下误差 `5.65e-5 < 1e-4`），并将 HF `rope_scaling` 自动加载到 Standard、MoE 与 DeepSeek MLA LLM 中。

@card [O(T) TRAIN] 32K–128K 文档打包训练
`flash_attn_varlen_bwd`（CPU + 无竞争 3 阶段 CUDA NVRTC，零 `atomicAdd`）、`Tape::{rope_scaled_varlen, flash_attn_varlen}` 与 `ContextExtensionTrainer` 彻底消除 `[T, T]` 显存分配，并将跨文档泄漏严格控制在 `0.000e0`。
:::

:::compare
@col a 稠密填充批处理与 $O(T^2)$ 掩码
- 将批次内所有序列填充至 `max_seqlen`，在填充 Token 上白白浪费线性层/FFN 算力与 HBM 带宽。
- 将预填充（prefill）与解码（decode）阶段割裂，或令活跃解码请求被新到达的长提示词阻塞。
- 预先物化分配 `[T, T]` 因果/文档注意力掩码（在 $T = 32{,}768$ 时，仅一个 `F32` 掩码每个微批次就会消耗 `4 GiB` 显存）。
- 未经频段缩放的朴素上下文外推在超出 `orig_max_pos` 后会出现困惑度崩溃。

@col b SynOP 变长打包、连续批处理与 YaRN
- **零填充**：将活跃的分块预填充与解码 Token 打包为带 `cu_seqlens` 元数据的 `[total_tokens, H]` 张量（`padding_tokens_saved > 0`）。
- **混合迭代步**：在单次不规则 GEMM 与单次 `flash_attn_varlen` 调用中协同执行分块预填充与解码。
- **严格 $O(T)$ 显存**：绝不物化 `[T, T]` 掩码或注意力分数矩阵；由 `cu_seqlens` 强制保证 `0.000e0` 跨文档泄漏。
- **7 变体 RoPE + 课程学习**：推理服务自动加载 HF `rope_scaling`，训练侧通过分阶段 ABF + YaRN 将模型上下文从 `4K` 平滑扩展至 `128K`。
:::

---

## 2. 支柱 1：零填充变长序列打包（`L1` 与 `L5`）

### 2.1 Layer 1 不规则打包原语（`synop_compute::varlen_pack`）

`synop_compute::varlen_pack` 提供全局 `#![forbid(unsafe_code)]` 的不规则序列打包、解包与选择性 Token 提取原语，在训练与推理服务之间完全共享：

- **`VarlenCuSeqlensMeta`**：校验每条序列的长度，构建累积偏移量 `cu_seqlens: Vec<i32>`（`length = num_seqs + 1`），追踪 `max_seqlen`、`total_tokens` 与 `padding_tokens_saved = num_seqs * max_seqlen - total_tokens`，支持物化设备端 `I32` 张量（`to_i32_tensor`）并提取 `last_token_indices()`。
- **`pack_varlen_f32` / `unpack_varlen_f32`**：去除 `[B, max_S, D]` 或 `[B, max_S, H, D]` `F32` 张量中的填充，将其压缩为不规则布局 `[total_tokens, D]` / `[total_tokens, H, D]`；并支持使用调用方指定的 `pad_value` 还原为稠密填充布局。
- **`pack_varlen_slices`**：沿第 `0` 轴拼接异构长度的 `[S_i, ...]` 切片为 `[total_tokens, ...]`，同时保持原有的 dtype 与设备放置不变。
- **`gather_varlen_indices` 与 `gather_varlen_last_tokens`**：在投影到 `[active_outputs, vocab_size]` 之前，仅选择性提取需要计算 LM-head logits 的 Token 行（例如解码 Token 以及每个预填充序列的最后一个分块 Token）。

### 2.2 Layer 5 批打包与 `ComposableKvCache` 单内核快速路径（`synop_serve`）

在 Layer 5（`synop_serve`）中，`VarlenBatchPacker` 将 `ContinuousBatchScheduler` 生成的 `StepSchedulePlan` 直接桥接至不规则执行路径：

- **描述符**：`VarlenSlotKind` 区分预填充块与解码步；每条序列在由 `VarlenBatchPacker::pack_step_plan` 或 `VarlenBatchPacker::pack_mixed_inputs` 从 `VarlenSequenceInput` 构建的 `VarlenPackedBatch` 中占据一个 `VarlenSeqSlot`。
- **`ComposableKvCache::attend_varlen_packed_layer`**：
  1. **单内核快速路径**：当该层使用标准连续/分页稠密注意力且未启用异构驱逐策略时，追加新的 K/V Token，并通过**右下角因果对齐（bottom-right causal alignment）**向所有打包查询与缓存键值下发**单次** `flash_attn_varlen` 内核调用：
     $$\text{local\_k} \le \text{local\_q} + (k_{\text{len}} - q_{\text{len}})$$
     这条统一对齐规则可在单次内核启动中同时处理首次预填充（$k_{\text{len}} = q_{\text{len}}$）、续接分块预填充（$k_{\text{len}} > q_{\text{len}} > 1$）以及单步解码 Token（$q_{\text{len}} = 1$）。
  2. **安全策略回退**：当混合批次中启用了专用 KV 策略（`DuoAttention`、`AttentionSink`、`SnapKV`、`FastKV` 或量化编解码器）时，`attend_varlen_packed_layer` 会自动切换至逐槽位回退路径，避免静默破坏已驱逐或已量化的缓存。
  3. **已验证精度一致性**：混合分块预填充 + 解码批次与逐请求顺序执行的注意力结果高度一致，误差满足 **`max_abs_err < 1e-5`**。

---

## 3. 支柱 2：外部 `SynOP-Serve` 中的在线迭代级连续批处理（`INV-5`）

遵循 `INV-5`（将特定模型的服务循环隔离在核心 `SynOP/crates/` 之外），外部 **`SynOP-Serve`** 将 Layer 1/5 变长打包直接接入多请求在线 LLM 推理服务：

- **`LlmModel::forward_varlen_packed`**：面向全部架构的通用 trait 入口，默认提供安全的顺序执行回退；同时在 **`StandardDecoderLlm`** 中提供原生的**单次 GEMM 不规则 `[total_tokens, H]`** 实现——直接在无填充打包 Token 流上完成 QKV 投影、RoPE、`ComposableKvCache::attend_varlen_packed_layer`、输出投影与 SwiGLU MLP，并仅在 LM-head 处收集需要产出 logit 的行。
- **`UniversalLlmEngine` 在线调度循环**：
  - **配置与遥测**：`ContinuousBatchConfig` 控制 Token 预算与批次并发度；`ContinuousBatchTelemetry` 记录累计 `padding_tokens_saved`、`mixed_prefill_decode_steps` 以及吞吐量计数器；每次迭代都会返回一个 `ContinuousStepOutcome`。
  - **生命周期 API（+ PyO3 Python 绑定）**：`submit_continuous_request` 用于提交提示词入队（支持在已有请求正在解码时动态中途插入新请求），`step_continuous_varlen` 执行单次迭代级分块预填充 + 解码步，`take_continuous_output` 取出已完成的序列，`generate_continuous_varlen_batch` 驱动整批请求直至全部完成。
- **已验证在线一致性**：在异构提示词长度 `(3, 11, 5, 17)`、请求中途动态到达以及 `AutoPrefixCache` 命中场景下，连续变长推理服务与单序列 `generate()` 达成 **100% 精确贪婪 Token 一致性**，同时证实 **`padding_tokens_saved > 0`** 且 **`mixed_prefill_decode_steps > 0`**。

:::tabs group=varlen-api
@tab [py] Python（`SynOP-Serve` PyO3 连续变长批处理）
```python
# Submit heterogeneous prompts (3, 11, 5, 17 tokens) with zero-padding continuous batching
cfg = ContinuousBatchConfig(max_batch_tokens=256, max_active_seqs=16)
req_ids = [engine.submit_continuous_request(p, max_new_tokens=32) for p in prompts]

# Drive iteration-level mixed prefill + decode steps (new requests can arrive mid-flight)
while True:
    outcome = engine.step_continuous_varlen()
    if outcome.active_seqs == 0:
        break

outputs = [engine.take_continuous_output(rid) for rid in req_ids]
assert telemetry.padding_tokens_saved > 0 and telemetry.mixed_prefill_decode_steps > 0
```

@tab [rs] Rust（`synop_compute` YaRN + `synop_framework` `ContextExtensionTrainer`）
```rust
use synop_compute::{RopeFreqTable, RopeScalingConfig};
use synop_framework::supervised::context_extension::{
    pack_documents_for_length_adaptation, ContextExtensionCurriculum, ContextExtensionTrainer,
};

// 1. Pack variable-length docs into O(T) batch (position_ids reset to 0, -100 doc-end mask)
let batch = pack_documents_for_length_adaptation(&docs, 32_768)?;
assert_eq!(batch.position_ids[batch.cu_seqlens[1] as usize], 0);

// 2. Build YaRN frequency table (4K -> 128K, factor = 32.0) and staged 4K->128K curriculum
let yarn = RopeScalingConfig::yarn(32.0, 4_096);
let freq_table = RopeFreqTable::build(500_000.0, 128, &yarn, 131_072)?;
let curriculum = ContextExtensionCurriculum::standard_yarn_4k_to_128k(128, 1_000)?;
let _ = (freq_table.mscale, curriculum.total_steps(), core::any::type_name::<ContextExtensionTrainer>());
```
:::

---

## 4. 支柱 3：YaRN 与长上下文 RoPE 缩放（7 变体 + 精确反向传播 + HF 自动加载）

`synop_compute::rope_scaling` 在统一的 `RopeScalingConfig` 枚举与 `RopeFreqTable::build` 接口下，完整实现了全部七大生产级长上下文 RoPE 频率缩放家族：

| 变体（`RopeScalingConfig`） | 参数 | 频率与温度机制 |
| :--- | :--- | :--- |
| **`Standard`** | *（无）* | 基线频率 $\omega_i = \theta^{-2i/d}$，`mscale = 1.0`。 |
| **`Linear`** | `factor` | 位置插值（Position Interpolation，Chen et al., 2023）：$\omega_i' = \omega_i / s$。 |
| **`NtkAware`** | `factor` | 静态基频缩放 $\theta' = \theta \cdot s^{d/(d-2)}$。 |
| **`DynamicNtk`** | `factor`、`orig_max_pos` | 当 `active_seq_len > orig_max_pos` 时动态激活 NTK 基频缩放。 |
| **`YaRN`** | `factor`、`orig_max_pos`、`beta_fast`、`beta_slow`、`mscale`、`mscale_all_dim` | 按频段 NTK（NTK-by-parts）在高低波长频段间线性过渡（`beta_fast = 32`、`beta_slow = 1`），并结合注意力温度因子 `yarn_get_mscale`（同时支持标准 YaRN 与 DeepSeek-V3 `mscale_all_dim`）。 |
| **`Llama3`** | `factor`、`low_freq_factor`、`high_freq_factor`、`orig_max_pos` | Llama-3.1/3.2/3.3 采用的平滑三区间波长阈值插值。 |
| **`LongRoPE`** | `short_factor`、`long_factor`、`orig_max_pos`、`factor` | 逐维度进化搜索缩放因子（`short_factor` 与 `long_factor`）+ `mscale`（Microsoft LongRoPE / Phi-3）。 |

### YaRN 温度系数与精确反向旋转

`yarn_get_mscale(scale, mscale)` 计算对称作用于旋转后查询/键幅值的注意力温度乘子：

$$\mathrm{mscale}(s, m) = \begin{cases} 1.0 & \text{if } s \le 1.0 \text{ or } m = 0.0 \\ 0.1 \cdot m \cdot \ln(s) + 1.0 & \text{otherwise} \end{cases}$$

对于任意以角度 $\phi = p \cdot \omega_i'$ 旋转并经 $m_{\text{attn}}$ 缩放的旋转维度对 $(x_a, x_b)$，前向算子 `rope_scaled_varlen_fwd` 施加变换 $m_{\text{attn}} R(\phi)$，因此 `rope_scaled_varlen_bwd` 中的精确伴随算子施加转置旋转 $m_{\text{attn}} R(-\phi)$——同时在 Partial RoPE 模式下对未旋转维度 `rotary_dim..D` 保持 `1.0` 透传缩放：

$$\begin{bmatrix} g_a \\ g_b \end{bmatrix} = m_{\text{attn}} \begin{bmatrix} \cos\phi & \sin\phi \\ -\sin\phi & \cos\phi \end{bmatrix} \begin{bmatrix} dy_a \\ dy_b \end{bmatrix}$$

- **布局与形状覆盖**：同时支持 **3D 不规则 `[T, H, D]`**（面向文档边界位置重置与连续批处理的任意逐 Token `position_ids`）与 **4D 批处理 `[B, H, S, D]`**、Partial RoPE（`rotary_dim <= D`），以及 **NeoX 半分割（half-split）** 和 **奇偶交错（even/odd interleaved）** 两种布局。
- **梯度精度**：跨 **36 种布局/变体/形状组合** 经中心有限差分校验，最大绝对误差为 **`5.65e-5 < 1e-4`**。
- **外部 `SynOP-Serve` HF 自动加载**：`UniversalHfConfig::parse_rope_scaling()` 自动解析 HuggingFace `config.json` 中的 `rope_scaling` 字典，并将激活的 `RopeScalingConfig` 注入 **`StandardDecoderLlm`**、**`MoeDecoderLlm`** 与 **`DeepSeekMlaLlm`**。

---

## 5. 支柱 4：$O(T)$ 显存长上下文文档打包训练（`32K–128K`）

### 5.1 $O(T)$ `flash_attn_varlen_bwd`（CPU + 无竞争 3 阶段 CUDA NVRTC）

标准注意力反向传播需要物化 `[T, T]` 分数/概率矩阵，在 `32K–128K` 长度下会直接撑爆 HBM。`synop_compute::flash_attn_varlen_bwd` 基于前向保存的 log-sum-exp（`lse`）在严格 **$O(T)$ 显存** 内实时重算注意力分块：

- **流式 CPU 内核**：相互独立地处理每条打包序列 `[cu_q[s]..cu_q[s+1])`，实现零跨文档读取与零 `[T, T]` 内存分配。
- **无竞争 3 阶段 CUDA NVRTC 流水线**（**零 `atomicAdd`**、**零 `[T, T]` 显存分配**）：
  1. `synop_flash_attn_varlen_bwd_delta`：按查询 Token 与注意力头计算 $D_i = \sum_d dO_{i,d} \cdot O_{i,d}$。
  2. `synop_flash_attn_varlen_bwd_dq`：沿查询行 `i` 并行，严格在线程局部寄存器中累加 $dQ_i$。
  3. `synop_flash_attn_varlen_bwd_dkv`：沿 KV 行 `j` 并行（在无竞争情况下跨 GQA 查询头分组规约），不使用任何原子操作直接写出 $dK_j, dV_j$。
- **已验证数值精度**：在 **10 组组合**（MHA/GQA、因果/非因果、异构 `cu_seqlens`、右下角对齐）测试中，中心有限差分误差介于 **`5.75e-6` 至 `4.12e-5`** 之间，且**跨文档梯度隔离度 = `0.000e0`**。

### 5.2 反向模式自动微分（`synop_math`）

`synop_math::Tape` 通过 **`Tape::rope_scaled_varlen`** 与 **`Tape::flash_attn_varlen`** 将两个变长算子作为一等可微原语暴露（对应 `OpRecord::RopeScaledVarlen` 与 `OpRecord::FlashAttnVarlen`）：

- 端到端自动微分有限差分检验确认误差为 **`dq = 2.87e-5`**、**`dk = 5.65e-5`** 与 **`dv = 1.25e-5`**。
- 在组合计算图 `rope_scaled_varlen` → `flash_attn_varlen` 上，全量反向遍历 **`Tape::backward`** 与选择性求导 **`Tape::grad`** 逐比特完全一致。

### 5.3 Layer 6 长度适配（`synop_framework::supervised::context_extension`）

Layer 6 将上述原语组装为面向 `32K–128K` 的端到端继续预训练（continued-pretraining）训练器：

- **`pack_documents_for_length_adaptation`**：在严格 **$O(T)$ 主机内存** 下构建 `DocumentPackedBatch`（已在 **`max_seq_len = 32_768`** 下验证全程无 `[T, T]` 掩码分配），在每个文档边界将 `position_ids` 重置为 `0`，并在每个文档末尾目标位置填充 **`-100`（`IGNORE_INDEX`）**，确保下一 Token 预测损失绝不跨打包文档串染。
- **`ContextExtensionCurriculum`**：管理分阶段长度扩展课程（`4K → 128K`），将 ABF `rope_theta` 递增与 YaRN（或 7 种 `RopeScalingConfig` 变体中的任意一种）、分阶段 `lr_scale` 及步数预算相结合。
- **`ContextExtensionTrainer`**：执行真实的 `synop_math::Tape` 训练步（`Tape::rope_scaled_varlen` → `Tape::flash_attn_varlen` → 边界掩码交叉熵损失 → `VerifiedGrads` → `AdamW`/`Sgd`）。实测训练过程稳定收敛，损失从 **`3.6987 → 0.3051`**，同时在扰动尾部打包文档时验证了**跨文档 logit 扰动为 `0.00e0`**。

---

## 6. 验证矩阵与硬件范围边界

| 组件 / 子系统 | 实测指标 / 不变量 | 验证状态 |
| :--- | :--- | :--- |
| **`varlen_pack` + `ComposableKvCache::attend_varlen_packed_layer`** | 混合预填充 + 解码对比顺序执行 `max_abs_err < 1e-5`；安全策略回退 | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **外部 `SynOP-Serve` `UniversalLlmEngine` 连续批处理** | 提示词 `(3, 11, 5, 17)`、中途到达与 `AutoPrefixCache` 场景下 100% 贪婪 Token 一致性；`padding_tokens_saved > 0`、`mixed_prefill_decode_steps > 0` | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **`rope_scaled_varlen_{fwd,bwd}`（7 变体）与 HF `parse_rope_scaling`** | 36 组组合中心有限差分最大误差 `5.65e-5 < 1e-4`；自动加载至 Standard/MoE/MLA LLM | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **`flash_attn_varlen_bwd`（CPU）与 `Tape::{rope_scaled_varlen, flash_attn_varlen}`** | 10 组组合有限差分 `5.75e-6 ~ 4.12e-5`；跨文档梯度 `0.000e0`；自动微分 `dq=2.87e-5`、`dk=5.65e-5`、`dv=1.25e-5`，`backward == grad` | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **`ContextExtensionTrainer` + `pack_documents_for_length_adaptation`** | 在 `max_seq_len = 32_768` 下验证严格 $O(T)$；损失 `3.6987 -> 0.3051`；跨文档 logit 差值 `0.00e0` | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **CUDA NVRTC 内核（`rope_scaled_varlen_*`、`synop_flash_attn_varlen_bwd_*`）** | 无竞争 3 阶段 `delta`/`dq`/`dkv` 着色器源码与 Rust 启动绑定在零 `atomicAdd` 下干净通过编译 | **已完成静态编译与检查；待实机 GPU 执行** |

**配套文档**：
- [03 — 核心计算栈：HAL、计算、自动微分、神经网络与领域模块](../guides/03-core-stack-compute-nn-domains.md)
- [04 — 模型与高吞吐推理服务（`synop-model` 与 `synop-serve`）](../guides/04-models-and-serving.md)
- [原生 CUTLASS 3.x 引擎（CuTe + PVT/EVT）与 SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
- [循环模型与 DLoop 加速架构](looped-models-and-dloop-acceleration.md)
