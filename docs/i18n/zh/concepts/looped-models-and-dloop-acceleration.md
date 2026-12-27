# 循环架构、NAVER DLoop 推测解码与硬件感知 TPS 加速

:::tldr
- **解决的问题** | 权重共享的循环（循环深度，recurrent-depth）Transformer 在不增加参数量的前提下提升了推理深度，但朴素的 $K$ 次循环解码会将 HBM 权重带宽放大 $K\times$、使注意力 KV 显存按 $O(K)$ 线性膨胀，并让推测解码频繁受阻于目标模型的完整验证。
- **统一技术栈** | Layer 0（`synop-hal`）暴露 CUDA L2 持久驻留锁定原语（`L2CacheCapabilities`、`L2AccessPolicyWindow`、`StreamL2PinGuard`）；Layer 1（`synop-compute`）提供 CPU + CUDA NVRTC 混合循环计算内核（`gated_deltaproduct_recurrence`、`adaln_rmsnorm`、`adaptive_delta_state_update`）；Layer 3（`synop-nn`）实现 NAVER AI Lab **DLoop**（`arXiv:2610.07659`，ICLR 2027）零额外参数置信度门控循环推测草稿器（`DLoopSpeculativeDrafter<D>`）；Layer 5（`synop-serve`）提供 `RecurrentKvCacheMode::{PerLoop, LastLoop}`、按层 KV 回退与硬件感知循环调度引擎（`LoopedL2ResidencyPlanner`、`CrossLoopBatchScheduler`、`ContinuousDepthBatcher`、`LoopFoldPlanner`、`LoopCacheCycleBatcher`、`LoopedTpsRooflineEstimator`）；Layer 6（`synop-framework::distill`）提供 `DepthDistillationTrainer`（第 24 个生产级训练器，严格非 RL）。
- **平台解耦与多语言对等** | 核心 `SynOP` 保持 100% 模型无关（`INV-5`）。外部 `SynOP-Serve` 在这些原语之上托管 NVIDIA Nemotron Dory 2.0（`dory2` / `Dory2ForCausalLM`），全部 7 种宿主语言（**Rust · Python 零 NumPy · TypeScript Node-API v9 · C99/C++20 · C#/.NET 8 · Java 23 Panama FFM · Go 1.22+ cgo**）均提供经过验证的原生对等接口。
:::

---

## 1. 循环 Transformer 的带宽瓶颈

每个 Token 将权重共享的核心计算块重复执行 $K$ 次，是以循环计算深度换取参数规模的典型范式。在朴素的单序列解码下，执行 $K$ 次循环会使每个输出 Token 从 HBM 读取核心权重张量 $W$ 达 $K$ 次（$K \cdot |W|$ 字节/Token），为每个循环注意力块分配 $K$ 个相互独立的 KV 缓存层，并迫使推测草稿器在每次草稿突发后都必须与完整的 $K$ 次循环目标模型同步验证。

SynOP 在保持严格无环 crate 边界的同时，在各自对应的架构层级逐一消除这些瓶颈：

```mermaid
flowchart LR
    L0["L0 synop-hal<br/>CUDA L2 驻留锁定<br/>StreamL2PinGuard"]:::copper
    L1["L1 synop-compute<br/>GDP · AdaLN-RMSNorm<br/>Adaptive-Delta"]:::teal
    L3["L3 synop-nn<br/>DLoopSpeculativeDrafter<br/>循环感知损失"]:::teal
    L5["L5 synop-serve<br/>LastLoop KV · CDB<br/>LoopFold · LoopCache"]:::copper
    L6["L6 synop-framework<br/>distill::DepthDistillation<br/>Ladder / TopTeacher"]:::slate

    L0 --> L1 --> L3 --> L5
    L3 --> L6
    L5 --> L6
```

:::compare
@col a 朴素 K 次循环自回归执行
- 每个 Token 需从 HBM 流式读取核心权重 $K$ 次（生成 $T$ 个 Token 共需 $T \cdot K$ 遍读取）。
- 跨循环迭代分配 $O(K)$ 个独立的 KV 缓存层（仅支持 `PerLoop`）。
- 提前停机的 Token 会产生 warp/批次气泡，直到最慢的序列跑完 $K_{\max}$ 次循环。
- 标准推测草稿生成在每一个草稿阶段之后都会触发一次完整的目标模型验证。

@col b 硬件感知循环加速 + DLoop
- **L2 持久驻留 + 波前折叠**：将小型核心或 1–2 层微循环锁定在 GPU L2 SRAM 中（`StreamL2PinGuard`），并通过对角 `(t, k)` 波前折叠（`LoopFoldPlanner`）将 $T \cdot K$ 遍权重读取缩减至 $T + K - 1$ 遍。
- **$O(1)$ 循环 KV（`LastLoop`）**：经由 `ComposableKvCache::rewind_layer_sequence`，每个循环层复用单一 KV 槽位。
- **循环步回填与压缩**：`ContinuousDepthBatcher` 与 `DynamicHaltingCompactor` 压缩 ACT/Engram 提前退出项，并在 `loop = 0` 处即时回填空闲槽位。
- **置信度门控 DLoop**：`DLoopSpeculativeDrafter<D>` 借助自生成隐状态 $\tilde{h}$ 串联多个连续未验证阶段，随后再执行单次联合目标验证。
:::

---

## 2. Layer 0 原生 CUDA L2 持久驻留锁定（`synop-hal`）

权重共享的循环层在第 $2, \dots, K$ 次循环中反复使用同一块参数缓冲区。Layer 0（`crates/synop-hal/src/core/{types,device}.rs`、`crates/synop-hal/src/accel/cuda/driver/backend.rs`）通过动态 `libcuda` 分发直接对接 CUDA 11+ Driver API，向上层暴露硬件无关的 L2 缓存持久驻留原语：

- **能力探测（`L2CacheCapabilities`）**：按 CUDA 设备从 `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`（`108`）与 `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE` 探测硬件参数，汇报 `l2_cache_bytes`、`max_persisting_l2_bytes`、`max_access_policy_window_bytes` 及 `supports_l2_pinning`。不支持的后端（CPU、Metal、Ampere 之前的 GPU）会干净地返回 `L2CacheCapabilities::unsupported_with_l2(...)` 且 `supports_l2_pinning = false`。
- **经校验的流访问窗口（`L2AccessPolicyWindow` 与 `L2AccessProperty`）**：直接映射至 `CUaccessPolicyWindow` 与 `CUaccessProperty`（`Normal = 0`、`Streaming = 1`、`Persisting = 2`）。`L2AccessPolicyWindow::persisting(base_ptr, num_bytes, hit_ratio)` 将 `hit_prop = Persisting` 且 `miss_prop = Streaming`，并在 `num_bytes > 0` 且 `base_ptr == 0` 时拒绝（返回 `HalError::NullPointer`），同时拒绝非有限值或超出 `[0.0, 1.0]` 范围的 `hit_ratio`。
- **上下文与流驱动操作（`HardwareDevice`）**：
  - `set_persisting_l2_cache_size(bytes)` 将 `bytes` 裁剪至 `max_persisting_l2_bytes` 并调用 `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`。
  - `reset_persisting_l2_cache()` 调用 `cuCtxResetPersistingL2Cache()`。
  - `set_stream_l2_access_window(stream, window)` / `clear_stream_l2_access_window(stream)` 调用 `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`。
- **RAII 作用域守卫（`StreamL2PinGuard<'a>`）**：`StreamL2PinGuard::pin(device, stream, window)` 将持久 L2 访问窗口绑定到 `stream`，并在 `Drop` 或显式调用 `release()` 时自动清除该窗口（`num_bytes = 0`、`Normal`）。

---

## 3. Layer 1 混合循环与循环条件化原语（`synop-compute`）

Layer 1（`crates/synop-compute/src/hybrid_ops.rs`）提供三项模型无关的稠密 `F32` 计算原语，具备语义完全一致的 CPU 与融合 CUDA NVRTC 执行路径及 C99 FFI 对等接口（`synop_c_compute.h`）：

### 3.1 广义 Householder 门控 DeltaProduct（`gated_deltaproduct_recurrence`）

将秩-1 的 Gated DeltaNet 扩展为每个 Token 执行 $n_h \ge 1$ 个连续秩-1 Householder 微步，同时支持预填充（$S \ge 1$）与 $O(1)$ 解码（$S = 1$），并支持分组值注意力（Grouped-Value Attention，`H_v % H_k == 0`，`hk = hv / (H_v / H_k)`），原地更新 `state: [B, H_v, D_k, D_v]`：

- **输入**：`q: [B, S, H_k, D_k]`、`k: [B, S, n_h, H_k, D_k]`、`v: [B, S, n_h, H_v, D_v]`、`a: [B, S, H_v]`、`b: [B, S, n_h, H_v]`、`a_log: [H_v]`、`dt_bias: [H_v]`、`allow_neg_eigval: bool`、`&mut state: [B, H_v, D_k, D_v]`。
- **逐 Token 递推**（$t = 0 \dots S-1$）：

$$g_t = -\exp(a_{\log}) \cdot \operatorname{softplus}(a_t + b_{\Delta t}), \qquad S \leftarrow \exp(g_t)\, S$$

对每个 Householder 步 $j = 0 \dots n_h - 1$：

$$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + \varepsilon}}, \qquad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2.0 & \text{if } \texttt{allow\_neg\_eigval} \\ 1.0 & \text{otherwise} \end{cases}$$

$$S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}\left(v_{t,j} - S^\top \hat{k}_{t,j}\right)\right)^\top, \qquad y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + \varepsilon}\,\sqrt{D_k}}\right)$$

当 `allow_neg_eigval = true` 时，$\beta_{t,j} \in (0, 2)$ 允许状态转移算子 $I - \beta_{t,j}\hat{k}_{t,j}\hat{k}_{t,j}^\top$ 出现负特征值（当 $\beta_{t,j} \to 2$ 时趋近 Householder 反射），从而为每个 Token 产生秩-$n_h$ 的正交状态更新。

### 3.2 自适应层归一化 RMSNorm（`adaln_rmsnorm`）

使用逐循环或逐 Token 的条件向量调制 RMSNorm 输出（`x: [..., D]`、`weight: [D]`、可广播的 `scale` 与 `shift`、有限值 `eps >= 0`）：

$$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$

### 3.3 自适应增量循环接缝状态更新（`adaptive_delta_state_update`）

在循环边界之间平滑插值循环状态（`state`、`proposal: [..., D]`、`gate_logits: [..., 1 | D]`、`base_alpha_raw: [1 | D]`）：

$$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$

其中采用数值稳定的 $\operatorname{softplus}(u)$（当 $u > 20$ 时取 $u$，当 $u < -20$ 时取 $e^u$，其余情况取 $\ln(1 + e^u)$）。

---

## 4. Layer 3 推测草稿生成：NAVER AI Lab DLoop（`arXiv:2610.07659`，ICLR 2027）

`crates/synop-nn/src/speculative_draft.rs` 将 **DLoop: Looped Speculative Decoding** 实现为零额外参数的高阶包装器 `DLoopSpeculativeDrafter<D: SpeculativeDrafter>`，可直接组合封装在 `MtpModuleChain`、`DFlashBlockDiffusionDrafter`、`DSparkConfidenceDrafter` 或任意自定义 `SpeculativeDrafter` 之上。

### 4.1 未验证自隐状态延续与置信度门控

每个 `DraftProposal` 都携带 `final_hidden: Option<DenseTensor>`（$\tilde{h} \in \mathbb{R}^{B \times D}$）——即草稿器自身为阶段 $s$ 中最后一个提议 Token 生成的未验证最终隐状态。在 `DLoopSpeculativeDrafter::propose_looped_draft` 内部：

1. 执行内层草稿器的第 $s$ 阶段，并将其输出截断为 `remaining = max_total_draft_tokens - total_tokens`。
2. 通过 `dloop_stage_confidence(&probs[..take_k], config.metric)` 为批内每个样本计算置信度分数，并使用批最小值 $c_s = \min_b c_{s,b}$ 安全同步整个批次。
3. 追加草稿 Token、概率、置信度及可选 logits；记录一条 `DLoopStageRecord { stage_index, tokens_proposed, confidence_score, continued_loop }`。
4. 若同时满足 `stage_idx + 1 < max_draft_loops`、`total_tokens < max_total_draft_tokens`、`final_hidden` 存在且 $c_s \ge \tau$（`config.confidence_threshold`，默认 `-0.5`），则更新 `cur_ctx.last_hidden = self_hidden` 与 `cur_ctx.anchor_tokens = last_drafted_tokens`，同时保留已验证的 `DraftContext.target_layer_contexts`——以 **零目标模型调用** 直接进入第 $s + 1$ 阶段。
5. 返回 `DLoopLoopedProposal`，汇报 `stages_executed`、`saved_target_verifies = stages_executed.saturating_sub(1)` 以及 `stopped_by_confidence_gate`。

| `DLoopConfidenceMetric` 变体 | 计算公式（$\varepsilon = 10^{-7}$，`f64` 累加） | 默认阈值含义 | C99 标签（`synop_c_nn.h`） |
| :--- | :--- | :--- | :---: |
| **`SumLogProb`** *（默认）* | $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | $\tau = -0.5 \iff \prod_i q_i \ge e^{-0.5} \approx 0.6065$ | `SYNOP_NN_DLOOP_SUM_LOG_PROB`（`0`） |
| **`MeanLogProb`** | $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | 与长度无关的逐 Token 对数概率下限 | `SYNOP_NN_DLOOP_MEAN_LOG_PROB`（`1`） |
| **`ProductProb`** | $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$ | 阶段联合接受概率下限 | `SYNOP_NN_DLOOP_PRODUCT_PROB`（`2`） |

### 4.2 零额外参数循环感知训练（`compute_dloop_loop_aware_loss`）

仅在已验证目标隐状态上训练的标准草稿器，在阶段 $s \ge 1$ 改由自生成隐状态 $\tilde{h}$ 作为条件输入时会遭遇分布偏移。`DLoopSpeculativeDrafter::run_loop_aware_training_rollout` 连续运行 `num_stages` 个未验证串联阶段（跳过推理置信度门控），并交由 `compute_dloop_loop_aware_loss(ctx, stage_logits, stage_targets, stage_weights)` 计算损失：

$$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \, \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$

返回 `DLoopLoopAwareLossReport`（`per_stage_ce_loss`、`weighted_total_loss`、`per_stage_mean_confidence`、`stages_trained`），且不引入任何额外可训练参数。

---

## 5. Layer 5 循环 KV 分配与硬件感知 TPS 加速（`synop-serve`）

### 5.1 双模式循环 KV（`RecurrentKvCacheMode`）与按层回退

`crates/synop-serve/src/exec/composable_kv/{spec,cache}.rs` 将循环 KV 分配策略与注意力布局（`Flash`、`Paged`、`AttentionSink`、`PagedAttentionSink`、`CascadePrefixPaged`）以及压缩编解码器（`F32`、`INT8`、`FP8`、`TurboQuant 2/3/4-bit`）正交解耦：

- **`RecurrentKvCacheMode::PerLoop`**（`effective_loop_slots(K) = max(K, 1)`）：为每次循环迭代分配独立的 KV 层槽位（$O(K)$ 注意力 KV 显存）。
- **`RecurrentKvCacheMode::LastLoop`**（`effective_loop_slots(K) = 1`）：所有 $K$ 遍前向共享每个循环注意力层的单一 KV 槽位（$O(1)$ 注意力 KV 显存，与 `max_loops` 无关）。在中间迭代中，调用方通过 `ComposableKvCache::rewind_layer_sequence(&ctx, seq_id, layer_idx, new_len)` 仅回退并覆写 `layer_idx` 的活跃 Token 条目，同时保持非循环层与 `seen_len` 原封不动。

### 5.2 循环推测解码策略（`SpecDraftStrategy`）

`crates/synop-serve/src/exec/spec_and_lora.rs` 为 `SpecDraftStrategy`（共 10 种内置策略）扩展了两种循环变体：

- **`SpecDraftStrategy::SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }`**：单检查点自推测解码（`loop_draft`），以低成本的 `draft_loops` 生成草稿，再在 `target_loops` 下并行验证（`1 <= draft_loops < target_loops`）。
- **`SpecDraftStrategy::DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }`**：置信度门控多阶段 DLoop 草稿生成，阈值采用有符号毫奈特（millinats）表示（`-500` millinats $= -0.5$ nats `SumLogProb`）。

#### `loop_draft` × NAVER `DLoop` 置信度门控推测验证协议

```mermaid
sequenceDiagram
    autonumber
    participant SCH as 推理服务调度器
    participant DRF as DLoop 草稿器 (k=1)
    participant KV as KV 与 GDP 状态
    participant TGT as 目标验证 (k=4)

    SCH->>KV: 快照草稿前 KV 长度与 GDP 状态
    SCH->>DRF: 阶段 1 草稿生成 (已验证 h, k=1)
    DRF-->>SCH: 候选 Token t_1..t_a + 概率 + h_tilde
    Note over SCH,DRF: 阶段门控：sum ln(q_i) >= tau (-0.5 nats) -> 继续
    SCH->>DRF: 阶段 2..M (传递 h_tilde, k=1)
    DRF-->>SCH: 链式草稿 Token + h_tilde_M
    Note over SCH,DRF: 当 sum ln(q_i) < tau 或达到 M 时停止 (节省 M-1 次验证)
    SCH->>KV: 回退草稿 KV 并恢复 GDP 状态
    SCH->>TGT: 单次批量验证 (t_1..t_N, k=4)
    TGT-->>SCH: 验证后 logits 与接受前缀 L
    SCH->>KV: 提交 L 个已接受 Token + 额外奖励 Token
    Note over SCH,TGT: 与完整 k=4 解码逐位完全无损一致
```

### 5.3 硬件感知循环加速引擎（`synop-serve::exec::cross_loop`）

`crates/synop-serve/src/exec/cross_loop.rs`（`#![forbid(unsafe_code)]`）将 L2 驻留规划、动态停机压缩、循环步回填、对角波前折叠、周期对齐 KV 合批以及解析屋顶线估计整合为七条协同加速轴：

```mermaid
flowchart TD
    subgraph MEM["轴 1-2：L2 缓存驻留与锁定"]
        L2CAP["1. L0 CUDA L2 驻留锁定<br/>L2AccessPolicyWindow<br/>StreamL2PinGuard"]:::copper
        L2PLN["2. LoopedL2ResidencyPlanner<br/>WholeBlock · MicroLoop<br/>或 HBM 受限回退"]:::teal
    end

    subgraph BATCH["轴 3-5：波前折叠、CDB 与压缩"]
        CDB["3. ContinuousDepthBatcher<br/>k=0 处循环步回填<br/>零流水线气泡"]:::teal
        FOLD["4. LoopFoldPlanner<br/>因果对角线 t+k=d<br/>T*K -> T+K-1 遍"]:::teal
        HALT["5. DynamicHaltingCompactor<br/>ACT 停机 + Engram 跳过<br/>CrossLoopWave GEMM"]:::teal
    end

    subgraph SPEC["轴 6-7：周期对齐 KV 与循环推测解码"]
        LCYC["6. LoopCacheCycleBatcher<br/>loop_idx % cycle_period<br/>LastLoop=1 · PerLoop=K"]:::teal
        DLOOP["7. loop_draft x NAVER DLoop<br/>k=1 自隐状态链<br/>置信度门控验证"]:::copper
    end

    ROOF["LoopedTpsRooflineEstimator<br/>HBM 流量加速 · 解码 TPS<br/>求解时间加速"]:::safe

    L2CAP --> L2PLN
    L2PLN -->|"驻留锁定 / HBM 计划"| CDB
    L2PLN -->|"MicroLoop / 折叠"| FOLD
    CDB --> HALT
    FOLD --> HALT
    HALT -->|"周期对齐批次"| LCYC
    HALT -->|"草稿宽度 (4/6/8)"| DLOOP
    LCYC --> ROOF
    DLOOP --> ROOF
```

#### GPU L2 驻留硬件画像与 `LoopedL2ResidencyPlanner`

| `GpuL2HardwareProfile` 预设 | 总 L2 容量 | 最大持久 L2 容量 | 安全预算（$\min(\text{persisting}, 0.9 \cdot \text{L2})$） | HBM 带宽 | L2 带宽 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`h100_sxm()`**（NVIDIA H100 SXM） | `50 MiB` | `38 MiB` | `38 MiB` | `3,350 GB/s` | `12,000 GB/s` |
| **`rtx_4090()`**（NVIDIA RTX 4090） | `72 MiB` | `54 MiB` | `54 MiB` | `1,008 GB/s` | `4,800 GB/s` |
| **`rtx_5090()`**（NVIDIA RTX 5090） | `96 MiB` | `72 MiB` | `72 MiB` | `1,792 GB/s` | `6,500 GB/s` |
| **`rtx_a6000_ada()`**（RTX 6000 Ada） | `96 MiB` | `72 MiB` | `72 MiB` | `960 GB/s` | `5,000 GB/s` |
| **`blackwell_b200()`**（Blackwell B200） | `126 MiB` | `96 MiB` | `96 MiB` | `8,000 GB/s` | `24,000 GB/s` |

自定义或实时探测到的 GPU 可通过 `GpuL2HardwareProfile::from_hal_capabilities(&caps, hbm_gbps, l2_gbps)` 构建画像。给定 `(hw, LoopedWorkingSetSpec)`，`LoopedL2ResidencyPlanner::plan` 会在三种策略间自动选择：

1. `LoopedExecutionStrategy::L2PinnedWholeBlock`：完整的量化核心权重与活跃专家可全部装入 `safe_persisting_l2_budget()`；第 $2 \dots K$ 次循环直接命中 L2 SRAM。
2. `LoopedExecutionStrategy::L2PinnedMicroLoop`：当 `supports_micro_loop == true` 时，将 1–2 层微循环分块锁定在 L2 中。
3. `LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec`：工作集超出 L2 容量；推荐 `draft_loops = 1`，并根据 `l2_overflow_ratio` 选择 `recommended_verify_tokens`（`4`、`6` 或 `8`）。

调用 `LoopedL2Plan::try_pin_buffer(&ctx, buffer)` 可将驻留计划直接转换为活跃的 Layer 0 `Option<StreamL2PinGuard>`。

#### 调度、压缩、折叠与屋顶线组件

- **`DynamicHaltingCompactor` 与 `CrossLoopBatchScheduler`**：将处于异构循环索引的活跃 Token 合并为单一共享权重 GEMM 波次（`CrossLoopWave`），评估 `HaltDecision::{Continue, HaltedByAct, HaltedByBudget, SkippedByEngram}`。高置信度 Engram N-gram 查找（`engram_confidence >= engram_skip_threshold`）在进入循环前即刻将上限设为 `target_loops = min_loops`。
- **`ContinuousDepthBatcher`（CDB）**：在 **循环步粒度**（`step_cdb_wave` → `CdbStepReport`、`CdbStats`）下直接从 `waiting_queue` 在 `loop = 0` 处回填空出的执行槽位，在存活 Token 于同一 GEMM 波次推进至 `loop + 1` 的同时彻底消除迭代级流水线气泡。
- **`LoopFoldPlanner`**：调度满足 $t + k = d$ 的因果对角波前 `(token_idx = t, loop_idx = k)`（可选配置 `max_fold_width`），在同时严格保持因果 Token 顺序 $(t - 1, k) < (t, k)$ 与循环顺序 $(t, k - 1) < (t, k)$ 的前提下，即便在批大小为 1 时也能将串行 HBM 权重读取遍数从 $T \cdot K$ 降至 $T + K - 1$。
- **`LoopCacheCycleBatcher`**：通过 `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period`（或经由 `from_recurrent_kv_mode(mode, max_loops)` 对 `LastLoop` 取 `cycle_period = 1`、对 `PerLoop` 取 `K`）将待处理的 `LoopCacheTokenRole::{Draft, Verify}` Token 对齐到共享单次 HBM 权重读取的协同执行 `LoopCacheAlignedBatch` 遍次中。
- **`LoopedTpsRooflineEstimator`**：解析硬件屋顶线估计器（`estimate(&LoopedRooflineInput)` → `LoopedRooflineReport`），综合 L2 驻留锁定、跨循环合批、自推测解码与隐式 CoT Token 缩减效应，计算 `naive_hbm_bytes_per_tok`、`optimized_hbm_bytes_per_tok`、`hbm_traffic_speedup`、`estimated_decode_tps` 以及 `time_to_solution_speedup`。

---

## 6. Layer 6 弹性深度蒸馏（`synop-framework::distill::depth_distillation`）

弹性深度蒸馏严格归属于 Layer 6 的 **非 RL** `distill::` 模块（`crates/synop-framework/src/distill/depth_distillation.rs`），作为 `synop-framework` 中的 **第 24 个生产级训练器**，避免将非 RL 蒸馏逻辑混入 `rl::trainers`。

### 6.1 调度方案（`DepthDistillationMode`）与配置（`DepthDistillationConfig`）

`depth_ladder_schedule(max_loops, mode)` 为 $K_{\max} \ge 2$ 生成规范的 `(student_depth, teacher_depth)` 配对：

- **`DepthDistillationMode::Ladder`** *（默认）*：对 $k \in \{1, \dots, K_{\max} - 1\}$ 生成相邻配对 `(k, k + 1)`，使每个较浅深度向紧邻的更深一级蒸馏，同时深度 $K_{\max}$ 通过可选的冻结参考锚点进行正则化（`anchor_kl_weight`，默认 `0.05`）。
- **`DepthDistillationMode::TopTeacher`**：对每个较浅深度 $k \in \{1, \dots, K_{\max} - 1\}$ 直接生成 `(k, K_max)` 配对。

默认 `DepthDistillationConfig`：`max_loops = 4`、`temperature = 1.0`、`mode = Ladder`、`divergence = OpdDivergenceKind::ForwardKl`（同时支持 `ReverseKl`、`GeneralizedJsd { beta }` 与 `SkewKl { alpha }`）、`kl_weight = 1.0`、`ce_weight = 0.0`、`anchor_kl_weight = 0.05`。

### 6.2 精确 `f64` 目标函数、梯度与 `loop_draft` 接受率指标

给定学生 logits $z_S$、冻结教师 logits $z_T$、可选冻结锚点 logits $z_A$、可选真值 Token $y$ 及温度 $T > 0$，`depth_distillation_step` 计算精确的 `f64` 损失与解析梯度 $\partial \mathcal{L}_{\text{total}} / \partial z_S$：

$$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 \, D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}} \left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}} \, \mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$

除损失与 `d_student_logits` 之外，每个 `DepthDistillationStepOutput` 均汇报面向 `loop_draft` 的精确理论单 Token 自推测接受概率：

$$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

`DepthDistillationTrainer::step_multi_depth` 对全部 $K_{\max} - 1$ 组深度配对执行评估（在教师深度施加梯度截断，并对深度 $K_{\max}$ 施加锚点/CE 正则化），返回 `DepthDistillationBatchReport`（`per_depth_grads`、`mean_self_spec_accept_prob`、`top1_match_rate`、`depth_distill/*` 指标），并同步更新运行期累加器 `per_depth_mean_kl()` 与 `per_depth_mean_accept_prob()`。

---

## 7. 外部 `SynOP-Serve` 平台：NVIDIA Nemotron Dory 2.0（`dory2`）

遵循 SynOP 的 `INV-5` 架构边界，特定模型的推理服务引擎位于 `SynOP/crates/` 之外的独立 **`SynOP-Serve`**（`synop-llm-serve`）仓库中，直接消费上述模型无关原语：

```mermaid
flowchart LR
    IN["14 个输入层<br/>Embed + 混合前缀<br/>H=3072 · I=12288"]:::slate
    COND["Dory2LoopConditioner<br/>循环 k=1..K (cond=256)<br/>Dory2LoopSeam + AdaLN"]:::copper

    subgraph CORE["24 个共享循环核心层 (x K 次循环)"]
        GDP["Gated DeltaProduct<br/>Conv1d -> GDP (n_h=3)<br/>allow_neg_eigval=true"]:::teal
        GQA["FullAttention (NoPE GQA)<br/>Hq=24 · Hkv=8 · D=128<br/>ComposableKvCache"]:::teal
        MLP["Squared-ReLU MLP<br/>down(relu(up(x))^2)<br/>AdaLN 调制"]:::teal
    end

    UPD["Adaptive-Delta StateUpdate<br/>Dory2StateUpdate 接缝<br/>重复 K=4 (或 ACT 停机)"]:::copper
    KV["RecurrentKvCacheMode<br/>PerLoop O(K) vs<br/>LastLoop O(1) 回退"]:::safe
    OUT["14 个输出层<br/>Final Norm + LM Head<br/>Vocab = 131,072"]:::slate

    IN --> COND
    COND -->|"AdaLN-RMSNorm"| GDP
    COND -->|"AdaLN-RMSNorm"| GQA
    COND -->|"AdaLN-RMSNorm"| MLP
    GDP --> UPD
    GQA --> UPD
    MLP --> UPD
    GQA <-->|"rewind_layer_seq"| KV
    UPD -->|"loop == K"| OUT
```

- **模型架构（`dory2` / `Dory2ForCausalLM`，4B 官方布局）**：三个共享扁平层索引的顺序区段——**14 个输入层**、**24 个共享循环层**（`n_recurrent_loops = 4`，基于 `adaln_rmsnorm` + `adaptive_delta_state_update` 经由 `Dory2LoopConditioner`、`Dory2AdaLn`、`Dory2LoopSeam` 与 `Dory2StateUpdate` 实现循环条件化）以及 **14 个输出层**（`vocab = 131,072`、`H = 3072`、`I = 12,288`、`cond_dim = 256`）。
- **混合层组合（`Dory2LayerKind`）**：
  - `LinearAttention`：Gated DeltaProduct（GDP）线性 RNN（卷积核为 4 的 `causal_conv1d_silu` → $n_h = 3$、`allow_neg_eigval = true`、`H_k = 8`、`H_v = 96`、`D_k = 64`、`D_v = 32` 的 `gated_deltaproduct_recurrence` → `rmsnorm_gated`）。
  - `FullAttention`：分组查询注意力（默认 NoPE，可选 RoPE，`H_q = 24`、`H_kv = 8`、`D = 128`），无缝运行在各种 `ComposableKvCache` 模式与编解码器之上。
  - `Mlp`：独立 Squared-ReLU MLP（`down_proj(relu(up_proj(x))^2)`）。
- **推理服务加速**：同时支持 `RecurrentKvCacheMode::PerLoop` 与 `RecurrentKvCacheMode::LastLoop`（通过 `ComposableKvCache::rewind_layer_sequence` 回退中间循环 KV 并恢复步前 GDP 快照，使仅最终一次循环提交状态）、单检查点 `loop_draft` × NAVER `DLoop` 逐位完全无损自推测解码，以及 CDB / LoopFold / L2 驻留锁定调度。

---

## 8. 端到端执行流与 7 语言多语种对等

```mermaid
sequenceDiagram
    autonumber
    participant HAL as L0 synop-hal
    participant CMP as L1 synop-compute
    participant NN as L3 DLoop 草稿器
    participant SRV as L5 synop-serve
    participant DST as L6 DepthDistill

    HAL->>CMP: StreamL2PinGuard 锁定循环核心权重
    SRV->>CMP: CDB / LoopFold 波次 -> GDP + AdaLN + Adaptive-Delta
    CMP-->>NN: 隐状态与 DraftProposal.final_hidden
    NN->>NN: dloop_stage_confidence >= tau -> 串联阶段 s+1
    NN-->>SRV: DLoopLoopedProposal -> 验证与 LastLoop 回退
    SRV-->>DST: 多深度 logits (深度 1..K_max)
    DST-->>HAL: d_student_logits 与 self_spec_accept_prob
```

| 语言 | L1 混合循环计算（`GDP` / `AdaLN` / `Adaptive-Delta`） | L3/L5 `DLoop` 与循环 KV 策略 | L6 弹性深度蒸馏 |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop_nn::{DLoopSpeculativeDrafter, dloop_stage_confidence, compute_dloop_loop_aware_loss}`, `synop_serve::{RecurrentKvCacheMode, LoopedL2ResidencyPlanner, ContinuousDepthBatcher, LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator}` | `synop_framework::distill::{DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, depth_distillation_step, depth_ladder_schedule}` |
| **Python** *（零 NumPy）* | `synop.compute.{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop.nn.dloop_stage_confidence`, `synop.serve.recurrent_kv_effective_slots` | `synop.distill.depth_distillation_step` |
| **TypeScript** *（Node-API v9）* | `compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `nn.dloopStageConfidence`, `serve.recurrentKvEffectiveSlots` | `framework.depthDistillationStep` |
| **C99** (`synop_c_*.h`) | `synop_compute_gated_deltaproduct_recurrence`, `synop_compute_adaln_rmsnorm`, `synop_compute_adaptive_delta_state_update` | `synop_nn_dloop_stage_confidence`, `synop_serve_recurrent_kv_effective_slots` | `synop_distill_depth_step` (`SynopDepthDistillationResult`) |
| **C++20** (`synop/*.hpp`) | `synop::compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop::nn::dloop_stage_confidence`, `synop::serve::recurrent_kv_effective_slots` | `synop::rl::depth_distillation_step` |
| **C# / .NET 8** | `Compute.{GatedDeltaProductRecurrence, AdaLnRmsNorm, AdaptiveDeltaStateUpdate}` | `Nn.DLoopStageConfidence`, `Serve.RecurrentKvEffectiveSlots` | `Rl.DistillDepthStep` |
| **Java 23** *（Panama FFM）* | `Compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `Nn.dloopStageConfidence`, `Serve.recurrentKvEffectiveSlots` | `Rl.distillDepthStep` |
| **Go 1.22+** *（cgo，101 个 C99 符号）* | `synop.{GatedDeltaProductRecurrence, AdalnRmsnorm, AdaptiveDeltaStateUpdate}` | `synop.DLoopStageConfidence`, `synop.RecurrentKvEffectiveSlots` | `synop.DepthDistillationStep` |

:::details C99 ABI 定长布局 POD、函数与枚举标签常量
| 符号 / 常量 | 精确尺寸 / 取值 | 头文件 | 语义 |
| :--- | :---: | :--- | :--- |
| `SynopDepthDistillationResult` | `56 B` (`align 8`) | `synop_c_rl.h` | `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `self_spec_accept_prob`, `student_depth`, `teacher_depth`, `teacher_student_top1_match`, `_pad[7]` |
| `SYNOP_NN_DLOOP_*` | `0..2` (`SUM_LOG_PROB`, `MEAN_LOG_PROB`, `PRODUCT_PROB`) | `synop_c_nn.h` | 传入 `synop_nn_dloop_stage_confidence` 的 `uint32_t` 指标标签 |
| `SYNOP_SERVE_RECURRENT_KV_*` | `0..1` (`PER_LOOP`, `LAST_LOOP`) | `synop_c_serve.h` | 传入 `synop_serve_recurrent_kv_effective_slots` 的 `uint32_t` 模式标签 |
| `SYNOP_DISTILL_MODE_*` | `0..1` (`LADDER`, `TOP_TEACHER`) | `synop_c_rl.h` | 传入 `synop_distill_depth_step` 的 `uint32_t` 深度配对模式 |
| `SYNOP_DISTILL_DIV_*` | `0..3` (`FORWARD_KL`, `REVERSE_KL`, `JENSEN_SHANNON`, `SKEW_KL`) | `synop_c_rl.h` | 传入 `synop_distill_depth_step` 的 `uint32_t` 散度标签 |
| `synop_compute_gated_deltaproduct_recurrence` | C99 函数 | `synop_c_compute.h` | Householder GDP 递推（`allow_neg_eigval` 标志 + 原地 `state_inout`） |
| `synop_compute_adaln_rmsnorm` | C99 函数 | `synop_c_compute.h` | 支持可广播 `scale` / `shift` 的 AdaLN 调制 RMSNorm |
| `synop_compute_adaptive_delta_state_update` | C99 函数 | `synop_c_compute.h` | 门控自适应增量循环接缝状态插值 |
| `synop_nn_dloop_stage_confidence` | C99 函数 | `synop_c_nn.h` | 精确 `f64` 累加的 DLoop 阶段置信度分数 |
| `synop_serve_recurrent_kv_effective_slots` | C99 函数 | `synop_c_serve.h` | 解析 `PerLoop`（`max_loops`）与 `LastLoop`（`1`）KV 槽位数 |
| `synop_distill_depth_step` | C99 函数 | `synop_c_rl.h` | 单组 `(student_depth, teacher_depth)` 蒸馏损失、`d_student_logits` 与 `self_spec_accept_prob` |
:::

---

**相关指南**：[03 — 核心计算栈：HAL、计算、神经网络与领域模块](../guides/03-core-stack-compute-nn-domains.md) · [04 — 模型与高吞吐推理服务](../guides/04-models-and-serving.md) · [05 — 通用强化学习与后训练](../guides/05-universal-rl-and-post-training.md) · [08 — 多语言互操作与引擎](../guides/08-polyglot-interop-and-engines.md) · [校准 System-1 决策与 RLCD](../concepts/calibrated-decisions-and-rlcd.md)
