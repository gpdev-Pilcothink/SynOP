# 原生 CUTLASS 3.x 引擎（CuTe + PVT/EVT）与 SubCubic-LLM（`arXiv:2612.40290`）

:::tldr
- **设计目标** | 提供纯 Rust、零外部 crate 依赖的 CUTLASS 3.x 线性代数引擎（`CuteLayout` + `SwizzleAtom` + `TiledMmaAtom` + `MainloopSchedule` + 可组合 PVT/EVT 访问者树 + NVRTC CUDA PTX），在 L1 计算层、L1.5 张量并行层（Tensor Parallelism）与 L5 纯推理服务层驱动 **SubCubic-LLM**（`arXiv:2612.40290`）Strassen–Winograd 矩阵乘法。
- **四大算法与系统支柱** | （1）精确的 8 输入 / 7 乘积 / 7 输出 Strassen–Winograd 代数（Level 1 为 $7/8 = 0.875\times$ FLOPs，Level 2 为 $49/64 = 0.765625\times$），结合离群值均衡的 BF16/FP8/FP4 置换与 BF16 输出保真；（2）$\mathcal{K}_1 + 6\times\mathcal{K}_4$ EVT 算子融合与列交错（column-interleaved）SwiGLU；（3）基于 `SwOutputDependencyGraph` 的相邻分块交错调度（空闲波次 $\le 1$，对比基线的 2）及计算-通信重叠的 TP `AllReduce`（`SubCubicCommQueue`）；（4）`PrecomputedWeightInputSums`（$I^W$）、四状态 `SubCubicKvIwState` KV↔$I^W$ 状态机、二分逐出顺序（dyadic eviction order）、基于屋顶线模型（roofline）的解码阶段立方回退阈值（Decode Cubic Cut-Off）以及循环模型权重摊销。
- **严格边界与 7 语言对等** | 零第三方 Rust crate（`ZERO_EXT`），L1.5 / L5 / 公开 Rust API 全局启用 `#![forbid(unsafe_code)]`，`synop-serve` 零 Layer 6 导入（`INV-5`），并通过 **6 个纯 C99 FFI 符号**与 **2 个固定布局 POD**（`SynopSubCubicConfig` 40B、`SynopSubCubicPlanResult` 32B）在 **7 种宿主语言**间实现完整原生对等。
:::

---

## 1. 跨层架构（`L1` → `L1.5` → `L5` → 外部 `SynOP-Serve`）

SynOP 在三个无环核心 crate 以及纯 C99 ABI 边界之上原生实现了 CUTLASS 3.x 布局/尾声代数与 SubCubic-LLM 执行栈，并在 `INV-5` 约束下将特定模型的服务循环严格隔离在核心 crate 之外。

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute（原生 CUTLASS 3.x 引擎与 SubCubic 代数）"]
        CUTE["cute.rs: CuteLayout | SwizzleAtom | TiledMmaAtom | MainloopSchedule | quadrant_views_2x2"]:::teal
        EVT["evt.rs: PrologueVisitor (PVT) | EpilogueNode (EVT) | EvtPlan | evt_matmul"]:::teal
        SW["subcubic.rs: SubCubicPlan | SubCubicPermutationPlan | PrecomputedWeightInputSums | subcubic_matmul | subcubic_matmul_swiglu_fused"]:::copper
        CU["kernels/shaders/subcubic_sw.cu: K1 输入和 | W 输入和 | K4 输出合并 + SwiGLU | EVT 分块 GEMM (NVRTC PTX)"]:::slate
        CUTE --> EVT
        EVT --> SW
        SW --> CU
    end

    subgraph L15["L1.5 synop-dist（TP 通信-计算重叠）"]
        DEP["SwOutputDependencyGraph: 7 个子乘积 M0..M6 到 4 个象限 C00..C11"]:::teal
        INTL["SubCubicTileInterleaver: 相邻分块波次交错 (最大空闲波次 <= 1)"]:::teal
        COMMQ["SubCubicCommQueue 与 subcubic_tp_allreduce_overlapped: CommWarpDescriptor -> NcclCollectiveBackend"]:::copper
        DEP --> INTL
        INTL --> COMMQ
    end

    subgraph L5["L5 synop-serve（纯推理 KV <-> Iw 协同管理，INV-5 零训练依赖）"]
        FSM["SubCubicWeightKvController: 四状态 SubCubicKvIwState 状态机 + PagedKvPool 集成"]:::copper
        DYAD["dyadic_eviction_order: BFS 中点层组逐出与逆二分恢复"]:::teal
        ROOF["SubCubicRooflineParams: Ada / H100 / B200 屋顶线拐点与解码立方回退阈值"]:::slate
        DYAD --> FSM
        ROOF --> FSM
    end

    subgraph ABI["跨语言互操作（synop-ffi，6 个纯 C99 符号，2 个固定布局 POD）"]
        FFI["synop_cute_swizzle_offset | synop_evt_matmul | synop_subcubic_select_plan | synop_subcubic_matmul | synop_subcubic_matmul_swiglu_fused | synop_subcubic_dyadic_eviction_order"]:::safe
    end

    subgraph EXT["外部 SynOP-Serve（INV-5 单向边界）"]
        SERVE["外部 LLM / 循环模型 / Mobius 引擎（仅消费 L1/L1.5/L5 公开 API）"]:::warn
    end

    SW --> DEP
    SW --> FSM
    COMMQ --> FFI
    FSM --> FFI
    FSM -.->|"仅限 INV-5 公开 API"| SERVE
```

---

## 2. 原生 CUTLASS 3.x 三大核心支柱引擎（`cute.rs`、`evt.rs`、`subcubic_sw.cu`）

受 **NVIDIA CUTLASS 3.x**（CuTe 布局代数以及 Chen 等人在 ASPLOS '24 提出的 Epilogue Visitor Tree）启发，SynOP 在 `crates/synop-compute/src/` 中以三个正交、可组合的原语取代了零散的步幅计算与硬编码 GEMM 后处理操作。

### 2.1 CuTe 布局代数、无 Bank 冲突 Swizzle 与集合主循环（`cute.rs`）

- **`CuteLayout`**：以成对的 `(shape, stride)` 元组表示层级化张量映射，并提供精确的坐标代数运算：`coord_to_offset`、`linear_to_coord`、`linear_to_offset`、`coalesce`（合并连续维度）、`complement`（构造正交步幅覆盖布局）、`composition`（$A \circ B$）以及 `logical_divide`（层级化分块）。
- **`quadrant_views_2x2` 与 `CuteQuadrantSlice`（`QuadrantId::{Q00, Q01, Q10, Q11}`）**：在任意稠密矩阵 `[rows, cols]` 上实现零拷贝逻辑 $2\times 2$ 分块划分，无需预先物理复制各象限即可记录奇数维度的填充需求（`needs_padding()`）。
- **`SwizzleAtom(B, M, S)`**：计算精确的按位异或（bit-XOR）共享内存 bank 重排（swizzle）：
  $$\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right)$$
  强制满足 $S \ge B$ 可在数学上保证严格的**对合性（involution）**（$\mathrm{Swizzle}(\mathrm{Swizzle}(x)) = x$），从而使共享内存的写入与读取直接抵消，无需额外保存逆映射表。内置预设涵盖 `smem_bank_conflict_free_f16()`（`<3,3,3>`）、`smem_bank_conflict_free_fp8()`（`<3,4,3>`）与 `smem_bank_conflict_free_f32()`（`<3,2,3>`）。
- **`TiledMmaAtom` 与 `MainloopSchedule`**：将 Layer 0 的实时 `GpuArchProfile` 目标清晰映射至对应架构的 Tensor Core 原子指令与集合主循环流水线：

| 目标架构 | `TiledMmaAtom` (`tile_mnk`) | `MainloopSchedule` |
| :--- | :--- | :--- |
| **Ampere (`SM80`)** | `Sm80Mma16x8x16F16` `(16, 8, 16)` | `MultiStageCpAsync { stages }` |
| **Ada Lovelace (`SM89`)** | `Sm89Fp8Mma16x8x32` `(16, 8, 32)` | `MultiStageCpAsync { stages }` |
| **Hopper (`SM90`)** | `Sm90Wgmma64x128x16` `(64, 128, 16)` | `WarpSpecializedTmaWgmma { producer_warps, consumer_warps, comm_warps }` |
| **Blackwell DC (`SM100`)** | `Sm100Tcgen05Mma128x256` `(128, 256, 32)` | `Tcgen05Tmem { comm_warps }` |
| **Blackwell WS (`SM120`)** | `Sm120BlockScaledFp4Mma` `(16, 8, 64)` | `BlockScaledMma { comm_warps }` |
| **并行 CPU** | `CpuAvx2Fma8x8` `(8, 8, 1)` | `CpuTiled { tile_m, tile_n, tile_k }` |

### 2.2 可组合 PVT / EVT 访问者树（`evt.rs`）

`evt.rs` 实现了一个经过校验、深度受限（`MAX_EVT_DEPTH = 32`）的访问者有向无环图（DAG），将输入预处理（序言访问者树，Prologue Visitor Tree）与累加器后处理（尾声访问者树，Epilogue Visitor Tree）融合成单次 GEMM 遍历，从而消除中间结果的 HBM 往返访问（`EvtPlan::eliminated_hbm_roundtrips()`）：

- **`PrologueVisitor`（PVT）**：支持 `Identity`、`RowColPermute { row_perm, col_perm }`、`ScaleAndBias { scale, bias }`、`DequantFp8E4m3ToBf16 { scale }` 与 `SubCubicInputSumPrep { linear_weights: [i8; 4] }`。
- **`EpilogueNode`（EVT）**：基于 `AccumLoad`、`AuxLoad { slot }`、`RowBiasBroadcast { slot }`、`ScalarConst(f32)`、`Add`、`Sub`、`Mul`、`LinearComb { alpha, beta, left, right }`、`Relu`、`Gelu`、`Silu`、`SwiGluInterleaved`、`QuantizeFp8E4m3 { inv_scale, inner }` 与 `RoundBf16` 组成的可组合代数树。
- **`EvtPlan` 与 `evt_matmul`**：校验树深度、辅助张量槽位边界以及 `SwiGluInterleaved` 所需的偶数列不变量；生成内联 CUDA 表达式（`emit_cuda_epilogue_expr`），并在 CPU 与 CUDA NVRTC（`synop_evt_tiled_gemm_f32`）之间保持完全一致的执行语义。

### 2.3 NVRTC CUDA PTX 着色器套件（`kernels/shaders/subcubic_sw.cu`）

零静态 CUDA SDK 链接（`GATE-03`）：四个运行时编译的 `extern "C" __global__` 内核经由 `kernels/subcubic_cuda.rs` 执行全部原生 CUDA 路径：
1. `synop_subcubic_k1_input_sums_f32`：单遍融合象限读取 + Winograd $S_0 \dots S_3$ + 可选行/$K$ 维度置换 + BF16/FP8/FP4 量化。
2. `synop_subcubic_w_input_sums_f32`：面向 `PrecomputedWeightInputSums` 的单遍权重象限与 $T_0 \dots T_3$ 预计算。
3. `synop_subcubic_k4_output_combine_evt_f32`：将 7 项 Winograd 输出求和 $U_1 \dots U_7 \to C_{00} \dots C_{11}$ 与 CuTe `SwizzleAtom` 共享内存暂存、ReLU/GeLU/SiLU、BF16 舍入以及寄存器级 `SwiGluInterleaved` 融合在同一内核中。
4. `synop_evt_tiled_gemm_f32`：`16×16` `Swizzle<2,2,2>` 共享内存分块 GEMM + 融合偏置/残差/激活 + warp 洗牌（`__shfl_xor_sync`）`SwiGluInterleaved` + BF16/FP8 输出量化。

---

## 3. SubCubic-LLM 四大支柱（`arXiv:2612.40290`）

### 3.1 支柱一：精确 Strassen–Winograd 代数与低精度误差控制（`subcubic.rs`）

对于 $A \in \mathbb{R}^{M \times K}$ 与 $B \in \mathbb{R}^{K \times N}$ 的标准立方复杂度 GEMM，需要 $8$ 次半尺寸子矩阵乘法（每次乘加为 2 FLOPs，共 $2MNK$）。通过 `quadrant_views_2x2` 将 $A, B, C$ 划分为 $2\times 2$ 象限后，**Winograd 15 次加法变体**（Winograd 1971，基于 Strassen 1969）仅需 **8 次输入加减法、7 次子 GEMM 与 7 次输出加减法**即可精确计算 $C = AB$：

$$
\begin{aligned}
S_0 &= A_{10} + A_{11}, & S_1 &= S_0 - A_{00}, & S_2 &= A_{00} - A_{10}, & S_3 &= A_{01} - S_1 \\
T_0 &= B_{01} - B_{00}, & T_1 &= B_{11} - T_0, & T_2 &= B_{11} - B_{01}, & T_3 &= B_{10} - T_1
\end{aligned}
$$

$$
\begin{aligned}
M_0 &= A_{00} B_{00}, & M_1 &= A_{01} B_{10}, & M_2 &= S_0 T_0, & M_3 &= S_1 T_1, \\
M_4 &= S_2 T_2, & M_5 &= S_3 B_{11}, & M_6 &= A_{11} T_3
\end{aligned}
$$

$$
\begin{aligned}
U_1 &= M_0 + M_3, & U_2 &= U_1 + M_4, & U_3 &= U_1 + M_2, \\
C_{00} &= M_0 + M_1, & C_{01} &= U_3 + M_5, & C_{10} &= U_2 + M_6, & C_{11} &= U_2 + M_2
\end{aligned}
$$

- **渐近 FLOPs 缩减**：一层递归（`SubCubicRecursion::SwLevel1`）将乘加 FLOPs 降至 $7/8 = 0.875$（理论减少 12.5% FLOPs）；两层递归（`SubCubicRecursion::SwLevel2`，49 次子 GEMM）将 FLOPs 降至 $(7/8)^2 = 49/64 = 0.765625$（理论减少 23.4375% FLOPs）。
- **离群值均衡置换（`SubCubicPermutationPlan`）**：当 LLM 激活中的离群值（outlier）通道落入同一象限差分项（$S_i$ 或 $T_i$）时，朴素 Strassen–Winograd 会在 BF16/FP8/FP4 下放大动态范围并导致灾难性相消（catastrophic cancellation）。`SubCubicPermutationPlan::build_balanced` 度量逐行、逐 $K$ 维与逐列能量（$\max |x| + \mathrm{RMS}$），并将高能量索引对称配对到相对象限中——在保持精确代数等价性 $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$ 的同时严格约束低精度舍入误差。
- **BF16 输出保真（`SubCubicPrecisionMode`）**：在 `Fp8E4m3Bf16Out` 与 `Fp4E2m1Bf16Out` 模式下（`preserves_bf16_output() == true`），输入和会被量化以换取子 GEMM 吞吐量，而 7 项输出求和累加（$U_1 \dots U_7 \to C_{ij}$）保持在 FP32 中计算并舍入为 **BF16**，从而避免 Winograd 重组树上的双重量化崩溃。

### 3.2 支柱二：$\mathcal{K}_1 + 6\times\mathcal{K}_4$ 算子融合与列交错 SwiGLU（`subcubic.rs` + `evt.rs`）

若将 8 次输入求和 + 7 次子 GEMM + 7 次输出求和拆成 22 个独立内核依次执行，会迅速打满 HBM 带宽。SubCubic-LLM 将整个调度压缩为 SW-Level 1 的 **`1 × K1 + 6 × K4`**（以及 SW-Level 2 的 **`8 × K1 + 48 × K4`**），由 `SubCubicPlan::{k1_count, k4_count}` 原样报告：
- **$\mathcal{K}_1$（输入和融合）**：单遍内核同时计算 $S_0 \dots S_3$ 与 $A_{00}, A_{01}, A_{11}$（推理阶段 $T_0 \dots T_3$ 直接来自 `PrecomputedWeightInputSums`）。
- **$6 \times \mathcal{K}_4$（EVT 输出和融合）**：经由 `EpilogueNode`（`Add`/`Sub`/`LinearComb`）将 Winograd 输出加法直接融合进 GEMM 尾声累加器，彻底省去中间 $M_i$ 的写回开销。
- **列交错 SwiGLU（`pack_swiglu_interleaved_weights` + `subcubic_matmul_swiglu_fused`）**：将 $W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{K \times D_{\text{ff}}}$ 打包为单一交错矩阵 $W_{\text{interleaved}} \in \mathbb{R}^{K \times 2D_{\text{ff}}}$，其中相邻列对 `[2j, 2j+1]` 依次存放 `(up_j, gate_j)`。借助保持列对配对关系的能量置换（`build_balanced_swiglu_pairs`），单次 SubCubic GEMM 即可同时完成两个投影，并在 `SwiGluInterleaved` EVT 尾声中直接计算 $\mathrm{SiLU}(\text{gate}_j) \cdot \text{up}_j$（CUDA 端使用 warp 洗牌 `__shfl_xor_sync`），全程无需在 HBM 中落盘 `[M, 2*D_ff]` 中间张量。

### 3.3 支柱三：输出依赖图、分块交错调度与 TP `AllReduce` 重叠（`synop-dist::subcubic_comm`）

在张量并行（TP）中，如果等待全部 7 个子乘积 $M_0 \dots M_6$ 计算完成后才启动 `AllReduce`，通信将被串行排在计算之后。`crates/synop-dist/src/subcubic_comm.rs` 精确建模了象限就绪依赖图：

| 输出象限 | 所需子乘积（`SwOutputDependencyGraph`） | 触发就绪条件 |
| :--- | :--- | :--- |
| **`C00`** | `{M0, M1}` | 仅完成 2 个子乘积后即就绪 |
| **`C01`** | `{M0, M2, M3, M5}` | `M5` 完成时即就绪 |
| **`C11`** | `{M0, M2, M3, M4}` | `M4` 完成时即就绪 |
| **`C10`** | `{M0, M2, M3, M4, M6}` | `M6` 完成时即就绪 |

- **`SubCubicTileInterleaver`**：朴素单分块调度（`build_naive_schedule`）在各象限发射之间最多会留下 **2 个连续空闲通信波次**。`build_interleaved_schedule` 通过 7 波次节拍 `(t-1, M1)->C00, (t, M0), (t-1, M5)->C01, (t, M3), (t-1, M4)->C11, (t, M2), (t-1, M6)->C10` 对相邻分块 `(t-1, t)` 进行流水线交错，可证明满足 `max_idle_waves_between_emits <= 1`，且内存中同时活跃的分块数不超过 2 个（`TileInterleaveStats`）。
- **`SubCubicCommQueue` 与 `subcubic_tp_allreduce_overlapped`**：将每个新就绪象限压入有界 `CommWarpDescriptor` 环形队列，并以象限为粒度向 `NcclCollectiveBackend` 异步派发 `AllReduce` 集合通信（通过 `CommOverlapTelemetry` 追踪重叠效率）。

### 3.4 支柱四：权重输入和缓存、四状态 KV↔$I^W$ 状态机、二分逐出与解码立方回退（`synop-serve::exec::subcubic_kv`）

对于冻结的推理权重，`PrecomputedWeightInputSums`（$I^W = \{B_{00}, B_{10}, B_{11}, T_0, T_1, T_2, T_3\}$）以固定的额外 HBM 空间换取运行时零权重侧加法开销。在动态服务负载下，GPU 显存必须在 KV 缓存页（`PagedKvPool` 中的 $K_t$）与缓存的 $I^W$ 层组（每组 $T_G$ 层）之间弹性共享。`SubCubicWeightKvController` 实现了一个带迟滞（hysteresis）与严格 HBM 字节守恒约束的精确**四状态动态显存有限状态机（FSM）**（`#![forbid(unsafe_code)]`，零 Layer 6 导入）：

```mermaid
stateDiagram-v2
    direction LR
    state "LowKtFullIw (全部 Iw 驻留 GPU HBM | 运行 GPU 缓存 SubCubic)" as LowKtFullIw
    state "HighKtFullIw (KV > 高水位线 | 按二分顺序逐出 Tg 层组)" as HighKtFullIw
    state "LargeKtPartialIw (部分 Iw 位于 CPU | Prefill 流式传输 vs Decode 立方回退)" as LargeKtPartialIw
    state "FreeKtPartialIw (KV < 低水位线 | 按逆二分顺序恢复 Iw)" as FreeKtPartialIw

    [*] --> LowKtFullIw : 初始化（全部 Iw 驻留 GPU）
    LowKtFullIw --> HighKtFullIw : KV 压力 >= high_kv_watermark_ratio
    HighKtFullIw --> LargeKtPartialIw : 将下一二分层组逐出至 CPU RAM
    LargeKtPartialIw --> LargeKtPartialIw : KV 持续增长 -> 逐出下一二分层组
    LargeKtPartialIw --> FreeKtPartialIw : 请求完成且 KV <= low_kv_restore_ratio
    FreeKtPartialIw --> LargeKtPartialIw : 尚未完全恢复时 KV 再次激增
    FreeKtPartialIw --> LowKtFullIw : 所有被逐出 Iw 层组均已恢复（逆二分顺序）
```

- **二分逐出顺序（`dyadic_eviction_order`）**：不同于逐出连续层前缀（会导致连续 PCIe 停顿），BFS 二分划分中点排序使逐出到 CPU 的层组在网络深度上呈最大间距分布，从而让驻留 GPU 的层能够与 PCIe H2D 传输并行重叠。当 `num_groups = 8` 时：
  $$\mathrm{dyadic\_eviction\_order}(8) = [4,\; 2,\; 6,\; 1,\; 3,\; 5,\; 7,\; 0]$$
  当 KV 压力回落至 `low_kv_restore_ratio` 以下时，系统按精确的**逆二分（reverse-dyadic）**顺序恢复层组。
- **屋顶线解码立方回退阈值（`SubCubicRooflineParams`）**：内置硬件画像（`rtx_a6000_ada()`、`h100_pcie_gen5()`、`blackwell_b200()`）将单层 PCIe 流式传输延迟 $T_{\text{stream}}(I^W)$ 与 Strassen–Winograd 计算延迟 $T_{\text{compute}}(\text{S-W})$ 进行对比。在计算受限的 **Prefill** 阶段，当 $T_{\text{stream}} \le T_{\text{compute}}$ 时选择 `SubCubicExecutionChoice::SubCubicCpuStreamed`；而在延迟敏感的 **Decode** 阶段，一旦 $T_{\text{stream}}(I^W) > T_{\text{compute}}(\text{S-W})$ 或 `min(m, n, k) < min_subcubic_dim`，控制器将立即返回 `SubCubicExecutionChoice::CubicFallback { reason: StreamExceedsComputeDecodeCutoff | BelowDimensionThreshold }`。
- **与循环模型及 `Intern-S2-Mobius` 模型的协同效应**：在权重绑定的循环主干网络（`LoopedTransformerBlock`、`SharedMemoryFfnPool`、外部 `Dory 2.0` / `Intern-S2-Mobius`）中，同一份 `PrecomputedWeightInputSums` 张量可在全部 $K$ 次循环迭代中复用，将 $I^W$ 的 HBM 占用摊销至 $1/K$，并与 L0 CUDA L2 持久驻留固定（`StreamL2PinGuard`）及 L5 `RecurrentKvCacheMode::LastLoop` 无缝配合。

---

## 4. 7 种语言原生 API 接口面（`6` 个纯 C99 符号 + `2` 个固定布局 POD）

每种宿主语言均绑定到完全相同的 Rust 核心（零重复数学实现、零 NumPy、零外部运行时依赖包），并对两个新增固定布局 POD 实施字节大小锁定：`SynopSubCubicConfig`（**40 字节**，`align(8)`）与 `SynopSubCubicPlanResult`（**32 字节**，`align(8)`）。

| 能力 | C99 ABI (`libsynop_ffi`) | Rust (`synop_compute` / `synop_serve`) | Python (`synop`, 0 NumPy) | TypeScript (`@synop-rs/synop`) | C++20 (`synop::*`) | C# / .NET 8 / Unity | Java 23 Panama FFM | Go 1.22+ (`go/synop`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CuTe Swizzle** | `synop_cute_swizzle_offset` | `SwizzleAtom::apply` | `compute.cute_swizzle_offset` | `compute.cuteSwizzleOffset` | `compute::cute_swizzle_offset` | `Compute.CuteSwizzleOffset` | `Compute.cuteSwizzleOffset` | `synop.CuteSwizzleOffset` |
| **可组合 EVT GEMM** | `synop_evt_matmul` | `evt_matmul` | `compute.evt_matmul` | `compute.evtMatmul` | `compute::evt_matmul` | `Compute.EvtMatmul` | `Compute.evtMatmul` | `synop.EvtMatmul` |
| **SubCubic 计划选择** | `synop_subcubic_select_plan` | `SubCubicPlan::select` | `compute.subcubic_select_plan` | `compute.subcubicSelectPlan` | `compute::subcubic_select_plan` | `Compute.SubCubicSelectPlan` | `Compute.subCubicSelectPlan` | `synop.SubCubicSelectPlan` |
| **SubCubic S–W GEMM** | `synop_subcubic_matmul` | `subcubic_matmul` | `compute.subcubic_matmul` | `compute.subcubicMatmul` | `compute::subcubic_matmul` | `Compute.SubCubicMatmul` | `Compute.subCubicMatmul` | `synop.SubCubicMatmul` |
| **融合 SwiGLU S–W** | `synop_subcubic_matmul_swiglu_fused` | `subcubic_matmul_swiglu_fused` | `compute.subcubic_matmul_swiglu_fused` | `compute.subcubicMatmulSwigluFused` | `compute::subcubic_matmul_swiglu_fused` | `Compute.SubCubicMatmulSwiGluFused` | `Compute.subCubicMatmulSwiGluFused` | `synop.SubCubicMatmulSwigluFused` |
| **二分逐出顺序** | `synop_subcubic_dyadic_eviction_order` | `dyadic_eviction_order` | `serve.subcubic_dyadic_eviction_order` | `serve.subcubicDyadicEvictionOrder` | `serve::subcubic_dyadic_eviction_order` | `Serve.SubCubicDyadicEvictionOrder` | `Serve.subCubicDyadicEvictionOrder` | `synop.SubCubicDyadicEvictionOrder` |

### 可运行的零 NumPy Python 示例

请参阅 [`examples/python/cutlass_evt_subcubic_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/cutlass_evt_subcubic_quickstart.py) 获取端到端可运行脚本；该脚本显式屏蔽 `numpy`（`sys.modules["numpy"] = None`），并完整验证 CuTe 对合性、融合 EVT 偏置+残差+SiLU 矩阵乘法、SW-Level 1 与 SW-Level 2 计划/执行一致性、BF16/FP8 离群值均衡置换、列交错融合 SwiGLU 以及 `dyadic_eviction_order(8)` / `(16)`。

---

## 5. 已验证研究参考文献与关联文档

1. **Volker Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
2. **Shmuel Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
3. **Zhaodong Chen, Andrew Kerr, Richard Cai, Jack Kosaian, Haicheng Wu, Yufei Ding & Yuan Xie (2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` & **NVIDIA CUTLASS 3.x CuTe Architecture Documentation**.
4. **Abhinav Jangda (2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
5. **Abhinav Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**配套文档**：
- [论文百科第 6 卷：核心数值计算、量化、CUTLASS 3.x CuTe/EVT 与 SubCubic-LLM](papers-numerics-quant-distributed-and-domains.md)
- [研究论文与实现对象百科全书（总目录）](papers-research-catalog.md)
- [循环模型与 DLoop 加速架构](looped-models-and-dloop-acceleration.md)
- [正式 UML 架构图（组件 26 · 对象 73 · 时序 71 · 类 219）](../architecture/README.md)
