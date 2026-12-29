# MegaMoE：持久化融合 MoE、块级缩放 FP8/NVFP4 与 EP 计算-通信重叠

:::tldr
- **目标** | 消除混合专家（MoE）FFN 层中的中间 HBM 往返读写，并在 L1 计算、L1.5 分布式专家并行（EP）、L2/L3 自动微分以及外部 `SynOP-Serve` 中隐藏 EP All-to-All 通信延迟。
- **四大核心支柱** | （1）**L1 持久化融合 MoE 与块级缩放量化**（`synop-compute::megamoe`：`megamoe_fused_{fwd,bwd}`、`MegaMoePersistentPlan` 在参考测试中节省 `9,984 B` HBM 且 `max_abs_err = 7.451e-9`，`MXFP8 W8A8` 压缩率 `3.556x`、`NVFP4 W4A4` 压缩率 `5.333x`，以及 CUDA NVRTC 巨型核函数 `megamoe.cu`）；（2）**L1.5 三阶段 EP 重叠**（`synop-dist::megamoe_ep`：`EpSymmetricBuffer`、`MegaMoeEpOverlapScheduler` 实现 `2.250x` 波次加速 / `0.750` 重叠率，`megamoe_ep_overlapped_all_ranks` 的 `EP=2/4` 与 `EP=1` 相比 `max_abs_err = 1.863e-9`）；（3）**反向模式自动微分**（`synop-math` `Tape::megamoe_fused` / `OpRecord::MegaMoeFused`，`Tape::backward == Tape::grad`）；（4）**外部 `SynOP-Serve` `MoeDecoderLlm` 集成（`INV-5`）**（`set_megamoe_fused`，`F32` 下 `max_err = 1.79e-7`，`MXFP8` 下 `cos_sim = 0.999993`）。
- **验证范围** | 所有 CPU 路径、中心有限差分梯度校验、`EP=2/4` 一致性测试以及 `SynOP-Serve` 集成测试均已在 `CUDA_VISIBLE_DEVICES=` 下完成验证。GPU 实机上的 NVRTC 巨型核函数执行与多 GPU NVSHMEM 硬件基准测试待 GPU 就绪后进行。
:::

---

## 1. 跨层架构（`L1` → `L1.5` → `L2` → 外部 `SynOP-Serve`）

SynOP 严格保持核心 MoE 核函数的模型无关性（`INV-5`，零第三方 Rust crate，`synop-dist::megamoe_ep` 中启用 `#![forbid(unsafe_code)]`），同时在单卡训练、多卡专家并行以及生产级 LLM 服务中，将 `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU → Down Grouped GEMM → Weighted Combine`（以及可选的共享专家分支）完整融合。

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute::megamoe（持久化融合 MoE &amp; 块级缩放量化）"]
        PLAN["MegaMoePersistentPlan：MegaMoeTileWorkItem CTA 工作列表 &amp; 精确 HBM 节省量"]:::teal
        QUANT["MegaMoeQuantMode：F32 | MXFP8 W8A8 (bs=32, 3.556x) | NVFP4 W4A4 (bs=16, 5.333x)"]:::teal
        FWD["megamoe_fused_fwd / megamoe_fused_bwd（O(I) 暂存空间）+ CUDA NVRTC megamoe.cu"]:::copper
        PLAN --> FWD
        QUANT --> FWD
    end

    subgraph L15["L1.5 synop-dist::megamoe_ep（三阶段 EP 计算-通信重叠）"]
        SYM["EpSymmetricBuffer：类 NVSHMEM 分块环形缓冲区 + MXFP8 传输压缩"]:::slate
        SCHED["MegaMoeEpOverlapScheduler：Dispatch(w) | Compute(w-1) | Combine(w-2)（2.250x 波次加速）"]:::copper
        ALL["megamoe_ep_overlapped_all_ranks：分片 EP=2/4 执行（相对 EP=1 max_abs_err = 1.863e-9）"]:::teal
        SYM --> ALL
        SCHED --> ALL
    end

    subgraph L2["L2 synop-math（反向模式自动微分）"]
        TAPE["Tape::megamoe_fused (OpRecord::MegaMoeFused) -> 通过 megamoe_fused_bwd 计算 VJP"]:::teal
    end

    subgraph EXT["外部 SynOP-Serve（INV-5 单向边界）"]
        MOE["MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode) | 默认 false 以保留回退路径"]:::warn
    end

    FWD --> ALL
    FWD --> TAPE
    FWD -.->|"仅通过 INV-5 公共 API"| MOE
```

:::cards
@card [L1 FUSED MOE] 单遍持久化融合
`synop_compute::megamoe` 将重排（permute）、Gate/Up 分组 GEMM、SwiGLU、Down 分组 GEMM 与加权合并（weighted combine）收拢进 `megamoe_fused_fwd` + `megamoe_fused_bwd`，在参考形状上节省 `9,984 B` HBM，与未融合路径相比误差仅 `7.451e-9`。

@card [BLOCK QUANT] `MXFP8` 与 `NVFP4` 分组 GEMM
`MegaMoeQuantizedWeights` 与 `quantize_dequantize_block_scaled` 将权重和激活打包为 `MXFP8 (W8A8, block_size=32, 3.556x, rel_l2=0.01027)` 与 `NVFP4 (W4A4, block_size=16, 5.333x, rel_l2=0.03604)`。

@card [L1.5 EP OVERLAP] 三阶段软件流水线
`EpSymmetricBuffer` + `MegaMoeEpOverlapScheduler` 将 `Dispatch(w)`、`Compute(w-1)` 与 `Combine(w-2)` 重叠执行（`8` 个波次对比串行 `18` 个波次 = `2.250x` 加速，`0.750` 重叠率），并支持 `MXFP8` 传输压缩（节省 `3,680 B`）。

@card [AUTOGRAD + SERVE] `Tape` VJP 与 `MoeDecoderLlm`
`Tape::megamoe_fused` 接入精确的反向模式 VJP（`Tape::backward == Tape::grad`），同时外部 `SynOP-Serve` 暴露 `MoeDecoderLlm::set_megamoe_fused`（`F32` 下 `1.79e-7`，`MXFP8` 下 `cos_sim = 0.999993`），不破坏现有回退路径。
:::

:::compare
@col a 未融合多核启动 MoE 与同步 EP
- 为 token 重排、Gate/Up GEMM、SwiGLU、Down GEMM 和反重排/合并分别启动多个独立核函数。
- 在 HBM 中物化 `[M, H]`、`[M, 2*I]`、`[M, I]` 与 `[M, H]` 等 F32 中间张量（每阶段均需写入与重读），导致显存带宽饱和。
- 串行执行专家并行 `All-to-All Dispatch → 本地专家计算 → All-to-All Combine`（对 `C` 个分块需 `3 * C` 个波次），计算因通信延迟而停顿。
- 在 rank 间链路上直接传输未压缩的完整 FP32 token 隐藏向量。

@col b SynOP MegaMoE 持久化融合与三阶段 EP 重叠
- **零中间 HBM 物化**：持久化 CTA 分块计划（`MegaMoePersistentPlan`）将 Gate/Up/SwiGLU/Down 中间结果保留在寄存器/共享内存暂存区中（`hbm_bytes_saved_vs_unfused = 2 * 4 * M * (2H + 3I)`）。
- **块级缩放低精度**：同时为权重/激活以及 EP 分发传输载荷提供 `MXFP8 W8A8`（`3.556x`）与 `NVFP4 W4A4`（`5.333x`）支持。
- **三阶段 EP 流水化**：将 `Dispatch(w)`、`Compute(w-1)` 与 `Combine(w-2)` 重叠压缩至 `C + 2` 个波次（`6` 个分块下实现 `2.250x` 加速）。
- **可微分且符合 `INV-5` 边界**：精确的 $O(I)$ 暂存空间融合反向传播已接入 `synop-math::Tape`，并在外部 `SynOP-Serve` 中提供按需启用的 `MoeDecoderLlm::set_megamoe_fused`。
:::

---

## 2. 支柱 1：Layer 1 持久化融合 MoE 与块级缩放量化（`synop_compute::megamoe`）

### 2.1 持久化 CTA 分块规划器与精确 HBM 流量消除

对于包含 $M = T \cdot K$ 个路由 token-专家分配、隐藏维度 $H$ 和中间维度 $I$ 的未融合 MoE FFN，每一步需要向全局显存写入并重读四个 FP32 张量（`permuted_x [M, H]`、`gate_up [M, 2I]`、`swiglu [M, I]`、`expert_out [M, H]`）。`MegaMoePersistentPlan::build(topk_ids, &cfg)` 按专家将路由后的 token 划分为 `MegaMoeTileWorkItem` 分块（`expert_id`、`token_start`、`token_len`、`cta_slot`），分配到 `persistent_cta_count` 个槽位，并计算精确消除的 HBM 流量：

$$\text{hbm\_bytes\_saved\_vs\_unfused} = 2 \times 4 \times M \times (2H + 3I)$$

- **`megamoe_fused_fwd`**：单遍执行 `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU (silu(gate) * up) → Down Grouped GEMM → Weighted Combine`（以及可选的常驻激活共享专家 `(shared_w_gate_up, shared_w_down)`，支持通过 `MegaMoeConfig::shared_gate_sigmoid` 启用 sigmoid 门控），返回 `MegaMoeFwdOutput { out, plan }`。
- **已验证融合一致性**：在参考验证工作负载上，`megamoe_fused_fwd` 消除了 **`hbm_bytes_saved_vs_unfused = 9,984 B`** 的 HBM 流量，同时与未融合参考路径的数值误差保持在 **`max_abs_err = 7.451e-9`**。

### 2.2 块级缩放 `MXFP8 (W8A8)` 与 `NVFP4 (W4A4)` 量化

`MegaMoeQuantMode`、`quantize_dequantize_block_scaled` 与 `MegaMoeQuantizedWeights` 为权重（`w_gate_up`、`w_down`）和路由激活实现了逐块微缩放（microscaling）量化：

| `MegaMoeQuantMode` | 格式与码本 | 默认 `block_size` | 相对 FP32 实测压缩率 | 实测 `rel_l2` 误差 |
| :--- | :--- | :---: | :---: | :---: |
| **`F32`** | 完整 IEEE 754 `F32` 权重与激活 | — | `1.000x` | `0.0`（基线） |
| **`Mxfp8W8A8`** | OCP FP8 `E4M3FN`（`MXFP8_E4M3FN_MAX = 448.0`）+ 逐块 FP32 缩放因子 | `32` | **`3.556x`** | **`0.01027`** |
| **`Nvfp4W4A4`** | NVIDIA `NVFP4 E2M1`（`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`，每字节 2 个元素）+ 逐块 FP32 缩放因子 | `16` | **`5.333x`** | **`0.03604`** |

### 2.3 精确解析融合反向传播与 CUDA NVRTC 巨型核函数

- **`megamoe_fused_bwd`**：在严格 **$O(I)$ 暂存内存**内即时重算每个分配项的 `(gate, up, swiglu)` 隐藏状态（零 `[M, 2*I]` 或 `[M, I]` 全局显存物化），并以 `f64` 精度累积精确解析梯度 `MegaMoeBwdOutput { dx, d_topk_weights, dw_gate_up, dw_down }`。中心有限差分校验确认：
  - **`dx = 2.579e-7`** · **`d_topk_weights = 1.393e-7`** · **`dw_gate_up = 2.551e-7`** · **`dw_down = 1.581e-7`**。
- **CUDA NVRTC 持久化巨型核函数（`crates/synop-compute/src/kernels/shaders/megamoe.cu`）**：
  - `synop_megamoe_persistent_fwd_f32`：单次启动的持久化网格，按 CTA 分块工作项依次执行 `Gate/Up → SwiGLU → Down → Weighted Combine`。
  - `synop_megamoe_shared_expert_add_f32`：将可选的常驻激活共享专家残差分支直接融合累加至输出张量。

---

## 3. 支柱 2：Layer 1.5 专家并行计算-通信重叠（`synop_dist::megamoe_ep`）

`synop-dist::megamoe_ep`（`#![forbid(unsafe_code)]`）将持久化融合 MegaMoE 扩展至 `ep_world_size`（`1..=64`）个专家并行 rank，每个 rank 持有 `E_local = num_experts / ep_world_size` 个分片专家（`[E_local, 2*I, H]` 与 `[E_local, H, I]`）：

- **类 NVSHMEM 的 `EpSymmetricBuffer`**：为每个在途分块（`max_inflight_chunks`，默认为 `3`）建模 `ep_world_size` 个对称对等槽位，通过 `ready_mask`（`u64` 位掩码）追踪对端到达状态，并在 `EpDispatchedToken` 与 `EpCombinedToken` 传输过程中统计 `dispatched_bytes`、`combined_bytes` 以及 `wire_bytes_saved_by_quant`。
- **三阶段流水线重叠调度器（`MegaMoeEpOverlapScheduler`）**：将 token 划分为大小为 `chunk_tokens` 的微块，调度 `EpOverlapStage::{DispatchChunk, ComputeExpertChunk, CombineChunk}` 的并发波次（`EpOverlapOp`）：
  - 稳态下，波次 $w$ 并发执行 **`Dispatch(w)`**、**`Compute(w - 1)`** 与 **`Combine(w - 2)`**。
  - 当环形深度 $\ge 3$ 时，$C$ 个分块的总波次数从串行的 $3C$ 缩减为重叠后的 $C + 2$。在 6 分块参考工作负载上：**`8` 个重叠波次对比 `18` 个串行波次** → **`wave_speedup_ratio = 2.250x`**，**`compute_comm_overlap_ratio = 0.750`**。
- **多 Rank 一致性与传输压缩（`megamoe_ep_overlapped_all_ranks`）**：
  - `EP=2` 与 `EP=4` 分片执行结果与单 rank（`EP=1`）`megamoe_fused_fwd` 保持一致，误差不超过 **`max_abs_err = 1.863e-9`**。
  - 启用 `MegaMoeQuantMode::Mxfp8W8A8` 后，分发阶段的 token 向量在写入对称缓冲区传输前即完成压缩，录得 **`wire_bytes_saved_by_quant = 3,680 B`**，端到端误差 **`rel_l2 = 0.0124`**。

:::tabs group=megamoe-api
@tab [rs-core] Rust（`synop_compute` + `synop_dist` + `synop_math::Tape`）
```rust
use synop_compute::{megamoe_fused_fwd, MegaMoeConfig, MegaMoeQuantMode};
use synop_dist::{megamoe_ep_overlapped_all_ranks, MegaMoeEpConfig, MegaMoeEpOverlapScheduler};
use synop_math::Tape;

// 1. L1 持久化融合 MoE，启用 MXFP8 W8A8 块级缩放量化
let mut cfg = MegaMoeConfig::new(8, 2, 128, 256);
cfg.quant_mode = MegaMoeQuantMode::mxfp8_default();
let fwd = megamoe_fused_fwd(&ctx, &x, &topk_ids, &topk_weights, &w_gu, &w_dn, None, None, &cfg)?;
assert!(fwd.plan.hbm_bytes_saved_vs_unfused > 0);

// 2. L1.5 三阶段 EP 重叠（6 个分块 -> 8 波次对比 18 串行波次，2.250x 加速）
let ep_cfg = MegaMoeEpConfig::new(4, 8, 2, 128, 256, 4);
let sched = MegaMoeEpOverlapScheduler::build_schedule(24, &ep_cfg)?;
assert_eq!((sched.telemetry.total_waves, sched.telemetry.naive_sequential_waves), (8, 18));
let ep_out = megamoe_ep_overlapped_all_ranks(&ctx, &xs, &ids, &ws, &w_gus, &w_dns, &ep_cfg)?;

// 3. L2 通过 Tape::megamoe_fused 实现反向模式自动微分
let y = tape.megamoe_fused(&tx, &topk_ids, &ttw, &tw_gu, &tw_dn, &MegaMoeConfig::new(8, 2, 128, 256))?;
let _ = (ep_out.wire_bytes_saved_by_quant, y.id);
```

@tab [rs-serve] Rust（外部 `SynOP-Serve` `MoeDecoderLlm`）
```rust
use synop_compute::MegaMoeQuantMode;

// 默认值为 false：保留现有的未融合与量化回退路径
assert!(!moe_model.is_megamoe_fused());

// 启用 F32 持久化融合 MoE（相对未融合路径 max_err = 1.79e-7）
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::F32);
let logits_f32 = moe_model.forward(&tokens, &mut kv_cache)?;

// 切换至 MXFP8 W8A8 块级缩放融合 MoE（相对 F32 cos_sim = 0.999993）
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::mxfp8_default());
let logits_mxfp8 = moe_model.forward(&tokens, &mut kv_cache)?;
```
:::

---

## 4. 支柱 3：反向模式自动微分（`synop_math::Tape::megamoe_fused`）

`synop-math` 在 `Tape` 上将持久化融合 MegaMoE 暴露为一等可微算子：

- **`Tape::megamoe_fused(&x, &topk_ids, &topk_weights, &w_gate_up, &w_down, &cfg)`**：在前向记录阶段调用 `synop_compute::megamoe_fused_fwd`，并在任意可微输入（`x`、`topk_weights`、`w_gate_up` 或 `w_down`）需要梯度时向磁带压入 **`OpRecord::MegaMoeFused`**。
- **精确反向模式 VJP**：在反向传播期间，`OpRecord::MegaMoeFused` 直接委托 `synop_compute::megamoe_fused_bwd` 执行，避免 `[M, 2*I]` / `[M, I]` 激活在计算图磁带中膨胀，同时将梯度传播至全部四个可微叶子节点。
- **已验证数值精度**：
  - 覆盖完整 `Tape` 计算图的中心有限差分校验确认：**`dx = 5.42e-6`**、**`d_topk_weights = 7.91e-6`**、**`dw_gate_up = 5.10e-6`** 与 **`dw_down = 2.43e-6`**（均 `< 1e-4`）。
  - 全图反向遍历 **`Tape::backward`** 与选择性求导 **`Tape::grad`** 在全部四个梯度张量上逐位完全一致。

---

## 5. 支柱 4：外部 `SynOP-Serve` `MoeDecoderLlm` 集成（`INV-5`）

遵循 `INV-5` 约束（将特定模型的服务循环保留在核心 `SynOP/crates/` 之外），外部 **`SynOP-Serve`** 在 **`MoeDecoderLlm`** 中集成了 `synop_compute::megamoe_fused_fwd`：

- **按需启用运行时开关**：`MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode)`（配合 `is_megamoe_fused()` 与 `megamoe_quant_mode()`）为具备稠密 F32 SwiGLU 专家权重的层开启单遍持久化融合 MoE。
- **对现有路径零回归**：该开关默认值为 **`false`**，当关闭时或当某层使用非 F32 / 量化专家存储时，完整保留现有的未融合稠密 MoE 与量化专家回退路径。
- **已验证推理服务一致性**：
  - **`MegaMoeQuantMode::F32`**：端到端 `MoeDecoderLlm` logits 与未融合 MoE 路径的误差在 **`max_err = 1.79e-7`** 以内。
  - **`MegaMoeQuantMode::Mxfp8W8A8 { block_size: 32 }`**：端到端 `MoeDecoderLlm` logits 相对 FP32 基线达到 **`cos_sim = 0.999993`**。

---

## 6. 验证矩阵与硬件范围边界

| 组件 / 子系统 | 实测指标 / 不变量 | 验证状态 |
| :--- | :--- | :--- |
| **L1 `megamoe_fused_fwd` 与 `MegaMoePersistentPlan`** | `hbm_bytes_saved_vs_unfused = 9,984 B`；相对未融合 `max_abs_err = 7.451e-9` | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **L1 块级缩放 `MXFP8` 与 `NVFP4` 量化** | `MXFP8 (bs=32)`：`3.556x`，`rel_l2 = 0.01027`；`NVFP4 (bs=16)`：`5.333x`，`rel_l2 = 0.03604` | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **L1 `megamoe_fused_bwd` 解析梯度** | 中心有限差分：`dx = 2.579e-7`，`d_topk_weights = 1.393e-7`，`dw_gate_up = 2.551e-7`，`dw_down = 1.581e-7` | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **L1.5 `MegaMoeEpOverlapScheduler` 与 `megamoe_ep_overlapped_all_ranks`** | 6 个分块 → `8` 对比 `18` 波次（`2.250x`，`0.750` 重叠率）；`EP=2/4` 对比 `EP=1` `max_abs_err = 1.863e-9`；`MXFP8` 传输节省 `3,680 B`（`rel_l2 = 0.0124`） | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **L2 `synop-math` `Tape::megamoe_fused`（`OpRecord::MegaMoeFused`）** | 中心有限差分：`dx = 5.42e-6`，`d_topk_weights = 7.91e-6`，`dw_gate_up = 5.10e-6`，`dw_down = 2.43e-6`；`Tape::backward == Tape::grad` | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **外部 `SynOP-Serve` `MoeDecoderLlm::set_megamoe_fused`** | 默认 `false` 保留回退路径；`F32` `max_err = 1.79e-7`；`MXFP8 W8A8` `cos_sim = 0.999993` | **已验证（CPU，`CUDA_VISIBLE_DEVICES=`）** |
| **CUDA NVRTC `megamoe.cu` 与多 GPU NVSHMEM 硬件** | `synop_megamoe_persistent_fwd_f32` 与 `synop_megamoe_shared_expert_add_f32` 已通过静态编译 | **GPU 实机 NVRTC 与多 GPU NVSHMEM 基准测试待 GPU 就绪** |

:::note 验证范围
所有 CPU 执行路径、解析有限差分梯度校验、多 rank `EP=2/4` 一致性测试、`Tape::megamoe_fused` 自动微分检查以及外部 `SynOP-Serve` `MoeDecoderLlm` 集成测试均已在 `CUDA_VISIBLE_DEVICES=` 下完成验证。NVRTC 持久化巨型核函数（`crates/synop-compute/src/kernels/shaders/megamoe.cu`）的 GPU 实机执行与多 GPU NVSHMEM 硬件基准测试待 GPU 就绪后进行。
:::

**配套文档**：
- [03 — 核心技术栈：HAL、计算、自动微分、神经网络与领域模块](../guides/03-core-stack-compute-nn-domains.md)
- [04 — 模型与高吞吐推理服务](../guides/04-models-and-serving.md)
- [连续批处理、零填充 Varlen 打包与 YaRN 上下文适配](continuous-batching-varlen-and-yarn-adaptation.md)
- [原生 CUTLASS 3.x 引擎（CuTe + PVT/EVT）与 SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
