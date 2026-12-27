# 第 6 卷：核心数值计算、低比特量化、自动微分/JIT、优化器、分布式并行（FSDP2）、科学计算/GNN/SNN 领域与深度诊断

:::tldr
- **百科全书范围** | 面向源码实证的研究论文到实现对象参考手册，将 **74 篇经网络核验的研究论文** 精准映射至 **488+ 个逐字核对的 Rust 对象**，覆盖 `synop-dtype`、`synop-compute`、`synop-math`、`synop-tensor`、`synop-graph`、`synop-dist`、`synop-nn`、`synop-serve`、`synop-inspect`、`synop-io` 与 `synop-translate`（以及 `synop-hal` 中的硬件抽象层边界）。
- **零近似工程实现** | 纯 Rust `#![no_std]`/`#![forbid(unsafe_code)]` IEEE-754 SoftFloat 与 26 种内置量化编解码器（`MXFP4`/`MXFP6`/`MXFP8`、`NVFP4`、`NF4`、`AWQ`、`GPTQ`、`BitNet b1.58`、`HQQ`、`GGUF` K/I 量化、`TurboQuant`/`QJL`），原生 CUTLASS 3.x CuTe 布局/Swizzle + 可组合 PVT/EVT 访问者树 + SubCubic-LLM Strassen–Winograd 引擎（`arXiv:2612.40290`），确定性 `Philox4x32` PRNG，双模式自动微分（`Tape`、`DualTensor`、静态 SSA `IrGraph` + 通用 DAG 融合 + CUDA Graph），13 种优化器 + 9 种学习率调度器，基于运行时 `dlopen` 加载 `libnccl.so.2` 的 FSDP2/2D HSDP 与 5D LLM 集合通信，GNN/SNN/SciML 模块，谱/Jacobian/CKA/SQNR 深度诊断，零 Pickle `mmap` I/O，以及中心辐射式（Hub-and-Spoke）权重代数。
- **严格源码锚定与范围透明性** | 下文中的每一个标识符、模块路径、字节布局与常量均直接对照 Rust 源码树核验；对于未设置独立 Rust 结构体的对比文献方法（`Shampoo`、`SOAP`、`Schedule-Free`、`KAN`），均明确将其定位对照至已实现的原语（`Muon`、`Lbfgs`、`Sam`、`LrScheduler`、`Fno2dBlock`、`NeuralOdeAdjoint`、`ImplicitIftSolver`、`pinn_pde_derivatives`），绝不虚构符号。
:::

---

## 架构概览：从研究论文到核心基座对象

SynOP 强制执行严格的无环分层架构：从零依赖比特级数值层（`synop-dtype`）与操作系统/硬件抽象层（`synop-hal`）起步，逐层向上构建纯数学层（`synop-math`）、张量线性代数层（`synop-tensor`）、静态编译层（`synop-graph`）、分布式并行层（`synop-dist`）、领域神经网络模块层（`synop-nn`）、只读诊断层（`synop-inspect`）、零拷贝 I/O 层（`synop-io`）与跨框架转译层（`synop-translate`）。

```mermaid
flowchart LR
    subgraph M["数学基础层 (synop-math / synop-dtype)"]
        M1["SoftFloat 与比特级数值 (FloatSpec / GenericSoftFloatEngine / Fp8Codec / Philox4x32)"]
        M2["量化编解码器 (Mxfp4Codec / Nvfp4TwoLevelCodec / Nf4DoubleQuantCodec / AwqInt4Codec / GptqInt4Codec / BitNet158Codec / TurboQuantCodec)"]
        M3["类型状态与数值安全 (FiniteF32 / UnitIntervalF32 / TypedTensor / DeviceNumericStatus / VerifiedGrads)"]
        M4["几何与概率论 (Manifold / PoincareBall / StiefelManifold / SO3 / SE3 / AnalysisEngine / Dirichlet)"]
    end

    subgraph L["数值计算、线性代数与 SubCubic 计算层 (synop-compute / synop-tensor / synop-hal)"]
        L1["精确矩阵分解 (ExactDecompositionEngine / CusolverDnVTable / CudaLinalgBackend)"]
        L2["矩阵函数 (matrix_exp Pade-13 / matrix_sqrt_spd / newton_schulz_orthogonalize)"]
        L3["Krylov 与随机谱方法 (KrylovIterativeSolver / gpu_dot_f32 / RandomizedSpectralEngine)"]
        L4["稀疏与空间原语 (CooMatrix / CsrMatrix / knn_search / radius_search / scatter_reduce)"]
        L5["CUTLASS 3.x CuTe、EVT 与 SubCubic-LLM (CuteLayout / SwizzleAtom / EvtPlan / SubCubicPlan / SubCubicCommQueue / SubCubicWeightKvController)"]
    end

    subgraph G["自动微分、JIT、优化器与分布式层 (synop-graph / synop-math / synop-dist)"]
        G1["双模式自动微分与 SSA IR (Tape / DualTensor / IrGraph / GraphTracer / checkpoint)"]
        G2["编译器与分层 JIT (general_fusion_pass / MemoryPlanner / GraphExecutor / TieredJitEngine / SynopModelContainer)"]
        G3["优化器与调度器 (AdamW / Muon / Lion / Adafactor / Lbfgs / Sam / AsyncGradOffloader / CosineWarmupScheduler)"]
        G4["分布式并行与 FSDP2 (DTypeCompatibilityResolver / DeviceMesh / DTensor / FullyShardedModel / RingAttentionCp / ZeroBubblePpSchedule / DualPipeSchedule)"]
    end

    subgraph D["GNN、SNN、SciML 与权重初始化层 (synop-nn / synop-math)"]
        D1["图神经网络 (GcnConv / GatV2Conv / GraphSageConv / GinConv / MpnnEdgeConv / RGcnConv / GraphTransformerGpsBlock)"]
        D2["脉冲与神经形态网络 (PlifNeuron / AlifNeuron / AelifNeuron / IzhikevichNeuron / BitPackedSpikeLinear / EpropLinear / SpikformerBlock)"]
        D3["科学机器学习与隐式层 (SpectralConv2d / Fno2dBlock / TttLinearBlock / NeuralOdeAdjoint / ImplicitIftSolver / pinn_pde_derivatives)"]
        D4["权重初始化 (xavier_uniform / kaiming_normal / orthogonal Haar-QR / trunc_normal)"]
    end

    subgraph I["深度诊断、I/O 与转译层 (synop-inspect / synop-io / synop-translate)"]
        I1["谱与梯度探针 (JacobianLens / GradientChecker / NormChecker / DiagnosticsSuite / HessianSpectrumProbe)"]
        I2["取证分析与参数几何 (ActivationDistributionProbe / RepresentationSimilarityProbe / QuantSensitivityForensics / ParamMatrixSpectralAnalyzer)"]
        I3["零 Pickle I/O 与转译 (MmapFile / GgufFile / deserialize_safetensors / SynopTranslationHub / WeightTranslator)"]
    end

    M1 --> L1
    M2 --> L1
    M3 --> G1
    M4 --> L2
    M4 --> D3
    L1 --> G3
    L2 --> G3
    L3 --> I1
    L4 --> D1
    L5 --> G4
    G1 --> G2
    G2 --> G4
    G3 --> G4
    G4 --> D1
    G4 --> D2
    G4 --> D3
    D4 --> D1
    D4 --> D2
    D4 --> D3
    M2 --> I2
    G1 --> I1
    D1 --> I1
    D3 --> I1
    I2 --> I3
```

---

## 第一部分：核心数值计算、类型状态安全、SoftFloat、低比特量化与基于计数器的 PRNG

主要 crate：`crates/synop-dtype/src/`（`#![no_std]`、`#![forbid(unsafe_code)]`、零外部依赖、零 `libm`）、`crates/synop-hal/src/core/types.rs`、`crates/synop-compute/src/` 与 `crates/synop-dist/src/dtype_compat.rs`。

### 1.1 IEEE-754 参数化 SoftFloat、复数算术与存储格式

**论文引文**
- **R. L. Smith (1962)**, *"Algorithm 116: Complex division"*, *Communications of the ACM*, 5(8):435.

**核心数学公式**
为防止在 IEEE-754 指数边界附近计算 $\frac{a + bi}{c + di}$ 时发生中间结果上溢或下溢，Smith 算法根据 $|c| \ge |d|$ 与 $|d| > |c|$ 进行分支：
$$
r = \frac{d}{c}, \quad \text{denom} = c + d \cdot r, \quad \frac{a + bi}{c + di} = \frac{a + b r}{\text{denom}} + i \frac{b - a r}{\text{denom}} \quad (|c| \ge |d|)
$$
并在 $|d| > |c|$ 时对称地取 $r = c / d$，从而避免对 $c^2 + d^2$ 直接求平方。

对于由总位宽 $W$、符号位 $S \in \{0, 1\}$、指数位宽 $E$、尾数位宽 $M$ 与偏置 $B$ 定义的任意迷你浮点（minifloat）格式，类 IEEE-754 解码对正规数计算 $(-1)^s \cdot 2^{e - B} \cdot (1 + m \cdot 2^{-M})$，对次正规数计算 $(-1)^s \cdot 2^{1 - B} \cdot (m \cdot 2^{-M})$，并支持精确的最近偶数舍入（tie-to-even）、向奇数舍入（round-to-odd，免疫双重舍入误差）以及基于 Philox 的随机舍入（stochastic rounding）：
$$
\mathrm{SR}(x) = \begin{cases} \lceil x \rceil_q & \text{with prob. } \frac{x - \lfloor x \rfloor_q}{\lceil x \rceil_q - \lfloor x \rfloor_q} \\ \lfloor x \rfloor_q & \text{otherwise.} \end{cases}
$$

**逐对象源码拆解**
- **`StorageFormat`**（`crates/synop-dtype/src/format.rs`）：8 字节 `Copy` 描述符，统一表征稠密标量（`Dense(ScalarDType)`）、紧凑自定义浮点描述符（`CompactFloat(CompactFloatSpec)`）、内置分块量化方案（`Quant(QuantScheme)`）与开放式树外量化编解码器（`CustomQuant(CustomQuantId)`）。
- **`ScalarDType`**（`crates/synop-dtype/src/format.rs`）：1 字节非零空位优化（niche-optimized）`enum`，枚举 33 种标量格式，涵盖浮点数（`F64`、`F32`、`F16`、`BF16`、`TF32`、`F128`）、9 种 FP8 变体（`F8E4M3FN`、`F8E5M2`、`F8E4M3FNUZ`、`F8E5M2FNUZ`、`F8E8M0FNU`、`F8E5M3FNU`、`F8E3M4`、`F8E4M3`、`F8E4M3B11FNUZ`）、亚字节浮点（`F6E3M2`、`F6E2M3`、`F4E2M1`）、复数标量（`Complex64`、`Complex128`、`Complex256`）、有符号/无符号整数（`I64`、`I32`、`I16`、`I8`、`I4`、`U64`、`U32`、`U16`、`U8`、`U4`）以及 `Bool`。保证满足 `size_of::<Option<ScalarDType>>() == 1`。
- **`CompactFloatSpec`**（`crates/synop-dtype/src/format.rs`）：4 字节 `NonZeroU32` 位压缩描述符，无需堆分配即可编码任意自定义浮点布局。
- **`CustomQuantId`**（`crates/synop-dtype/src/format.rs`）：2 字节强类型句柄，用于索引注册在 `CustomQuantRegistry` 中的开放式树外量化编解码器。
- **`AccumulationPolicyTable`**（`crates/synop-dtype/src/format.rs`）：编译期策略查找表，将 `(input_dtype, weight_dtype)` 对映射至安全的最小累加器位宽（例如 `F16`/`BF16`/`FP8` -> `F32`，`F64` -> `F64`），防止低精度内积发生灾难性抵消。
- **`FloatSpec`**、**`GenericSoftFloatEngine`**、**`RoundingMode`**、**`OverflowPolicy`**、**`ZeroPolicy`**、**`NanEncoding`**（`crates/synop-dtype/src/softfloat.rs`）：`FloatSpec` 为 16 字节 10 属性声明式格式规范（`total_bits`、`exp_bits`、`mantissa_bits`、`bias`、`has_sign`、`has_inf`、`nan_encoding`、`zero_policy`、`overflow_policy`、`subnormals`）。`GenericSoftFloatEngine` 跨全部 5 种 `RoundingMode` 变体（`TowardZero`、`NearestEven`、`TiesAway`、`RoundToOdd`、`Stochastic(PhiloxKey)`）执行纯整数 `#![no_std]` 比特级精确的 `encode_f64` / `decode_to_f64`，在不依赖 `libm` 的前提下于 CPU、CUDA、ROCm、Metal 与 WASM 上保持比特完全一致。
- **`ScalarCodec`**、**`ComplexScalar`**、**`F16`**、**`BF16`**、**`TF32`**、**`Complex64`**、**`Complex128`**、**`F128`**、**`Complex256`**（`crates/synop-dtype/src/scalar.rs`）：基于原始比特表示的零成本 newtype 包装器，实现 `ScalarCodec`（比特级精确的 `f32`/`f64` 转换）与 `ComplexScalar`（Smith Algorithm 116 复数除法、避免 $a^2 + b^2$ 上溢的缩放 `hypot` 模长 `abs`，以及面向刚性 ODE 与病态特征求解器的 IEEE-128 软件四倍精度 `F128` / `Complex256`）。

---

### 1.2 FP8 格式与无分支 SWAR 校验

**论文引文**
- **P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu & H. Wu (NVIDIA, Arm, Intel, 2022)**, *"FP8 Formats for Deep Learning"*, `arXiv:2209.05433`.

**核心数学公式**
Micikevicius 等人标准化了两种互补的 8 比特浮点格式：
- **E4M3FN**（1 符号位、4 指数位、3 尾数位、偏置 7、仅有限数、最大正规数 $448.0$、NaN 位于 `0x7F`/`0xFF`）：优先保障尾数精度，适用于前向激活与权重。
- **E5M2**（1 符号位、5 指数位、2 尾数位、偏置 15、IEEE Inf/NaN、最大正规数 $57{,}344.0$）：动态范围与 FP16 对齐，适用于反向梯度。

**逐对象源码拆解**
- **`Fp8Codec`**（`crates/synop-dtype/src/fp8.rs`）：统一 trait，提供 `encode_f32`、`decode_f32`、`is_nan` 及批量切片编解码接口，依托编译期生成的 256 项 L1 缓存常驻 `DECODE_LUT: [f32; 256]` 查找表（每种格式仅占 $1\text{ KiB}$），彻底消除反量化过程中的运行时分支预测失败。
- **`F8E4M3FN`**、**`F8E5M2`**、**`F8E4M3FNUZ`**、**`F8E5M2FNUZ`**、**`F8E8M0FNU`**、**`F8E5M3FNU`**、**`F8E3M4`**、**`F8E4M3`**、**`F8E4M3B11FNUZ`**（`crates/synop-dtype/src/fp8.rs`）：完整的 9 变体 FP8 家族，覆盖 NVIDIA Hopper/Ada/Blackwell（`E4M3FN`、`E5M2`）、AMD MI300 CDNA3 无负零格式（`E4M3FNUZ`、`E5M2FNUZ`）、OCP MX 共享 2 次幂缩放指数（`E8M0FNU`）以及 Graphcore/Gaudi（`E4M3B11FNUZ`）。
- **`swar_has_nan_u64`**（`crates/synop-dtype/src/fp8.rs`）：无分支 8 通道寄存器内 SIMD（SWAR）NaN 检测器，利用无进位位掩码比较直接作用于打包的 `u64` 字（每周期处理 8 个 FP8 元素），支持在 GPU/NPU 派发前执行 $O(1)$ 分支开销的快速校验。

---

### 1.3 编译期类型状态、有限域与硬件 DType 守卫

**核心系统原理**
IEEE-754 硬件无法阻止算术单元内部产生 `NaN`/`Inf`（如 `0 / 0`、指数上溢），而在每个内核之后执行同步主机端检查则会阻塞 GPU 命令队列。SynOP 在三个零开销边界上强制保障数值安全：
1. 标量域 newtype（`#[repr(transparent)]`，将 `-0.0 -> +0.0` 规范化，从而使 `Eq`/`Hash`/`Ord` 成为全序关系）。
2. 张量幽灵类型状态（`Unverified` -> `MaskSafe` / `Finite`），配合 4 字节设备侧原子故障锁存器（`DeviceNumericStatus`），每个优化器步仅读取一次。
3. 启动前硬件/工具链/NCCL 能力协商，针对单 rank 或异构多 GPU 集群独立求解计算 DType 与集合通信线路（wire）DType。

**逐对象源码拆解**
- **`FiniteF32`**、**`FiniteF64`**、**`PositiveF32`**、**`NonNegativeF32`**、**`UnitIntervalF32`**、**`LogProbF32`**（`crates/synop-dtype/src/finite.rs`）：`#[repr(transparent)]` 4 字节/8 字节标量类型状态，在构造时即分别保证满足 `is_finite()`、`> 0.0`、`>= 0.0`、`[0.0, 1.0]` 与 `(-inf, 0.0]`。零内存开销并执行规范 `-0.0` 归零。
- **`NonFiniteError`**、**`DomainScalarError`**、**`validate_slice_f32`**、**`validate_slice_f64`**（`crates/synop-dtype/src/finite.rs`）：边界校验器，在 FFI、检查点与配置入口处以非 panic 方式拒绝非有限标量。
- **`Access`**、**`Mutable`**、**`Immutable`**、**`MutKey`**（`crates/synop-dtype/src/finite.rs`）：密封的零大小幽灵能力标记，在编译期严格隔离只读视图与独占可变缓冲区。
- **`DeviceAddr`（`NonZeroU64`）与 `NonZeroUsize` 分配不变量**（`crates/synop-hal/src/core/types.rs`）：将非空 GPU 虚拟地址与严格正字节容量编入 HAL 类型系统（`size_of::<Option<DeviceAddr>>() == 8`），杜绝空指针设备内核启动。
- **`TypedTensor<S>`（`Unverified` / `MaskSafe` / `Finite`）与 `DeviceNumericStatus`**（`crates/synop-compute/src/`）：零字节幽灵状态机，区分未校验的外部输入、合法携带 `-Inf` 的加性掩码张量以及严格有限的激活/权重；`DeviceNumericStatus` 是 4 字节设备侧锁存器，以零逐算子主机同步的代价记录故障位掩码与首个违规算子标签。
- **`DTypeCompatibilityResolver`**、**`RuntimeSystemProfile`**、**`DTypeFallbackPolicy`**、**`DTypeConflictReason`**、**`DTypeResolutionReport`**（`crates/synop-dist/src/dtype_compat.rs`）：构建于 `synop_hal::GpuArchProfile` 与 `NcclApiVTable::version_tuple()` 之上的 SynOP 硬件 DType 守卫实现。`resolve_rank` 与 `resolve_nvfp4` 分别独立校验 `resolved_compute`（SM/ROCm/Metal ISA + CUDA/ROCm 工具链版本，例如 FP8 要求 CUDA $\ge 11.8$，NVFP4 要求 CUDA $\ge 12.8$ + SM100/SM120）与 `resolved_collective_wire`（原生 FP8 归约要求 NCCL $\ge 2.24$，否则安全地将 FP8 计算与 BF16/U8 通信线路解耦）。`negotiate_cluster_dtype` 在异构 GPU 集群间求解全局最小公分母，返回 `bottleneck_rank`、在 `BF16 -> F16` 回退时给出 `GradScaler` 建议，并严格执行 `AutoFallback` 或 `StrictError` 策略。

---

### 1.4 微缩放（OCP MX 与 Blackwell NVFP4）、仅权重量化 LLM、GGUF K/I 量化与 TurboQuant/QJL

**论文引文**
- **B. Darvish Rouhani et al. (Microsoft, AMD, Intel, NVIDIA, Qualcomm et al., 2023)**, *"Microscaling Data Formats for Deep Learning"*, `arXiv:2310.10537` (OCP MX Specification v1.0).
- **T. Dettmers, A. Pagnoni, A. Holtzman & L. Zettlemoyer (NeurIPS 2023)**, *"QLoRA: Efficient Finetuning of Quantized LLMs"*, `arXiv:2305.14314`.
- **J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan & S. Han (MLSys 2024)**, *"AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration"*, `arXiv:2306.00978`.
- **E. Frantar, S. Ashkboos, T. Hoefler & D. Alistarh (ICLR 2023)**, *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"*, `arXiv:2210.17323`.
- **S. Ma, H. Wang, L. Ma et al. (Microsoft Research, 2024)**, *"The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits"*, `arXiv:2402.17764`.
- **H. Badri & A. Shaji (Mobius Labs, 2023)**, *"Half-Quadratic Quantization of Large Machine Learning Models"* (HQQ).
- **A. Zandieh, M. Daliri & I. Han (AAAI 2025)**, *"QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead"*, `arXiv:2406.03482`.
- **A. Zandieh, M. Daliri, M. Hadian & V. Mirrokni (Google Research, 2025)**, *"TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate"*, `arXiv:2504.19874`.
- *（注：SmoothQuant — Xiao et al., ICML 2023, `arXiv:2211.10438` — 在 `synop-inspect` 中实现为只读校准探针 `ActivationDistributionProbe::compute_channel_equalization`，详见第八部分。）*

**核心数学公式**
- **OCP 微缩放（MX）**：将 $k = 32$ 个元素分组并共享一个无符号 2 次幂指数 $X = 2^{e_{\text{E8M0}} - 127}$，通过 $x_i = X \cdot P_i$ 重建原值，其中 $P_i \in \{\text{FP4 E2M1}, \text{FP6 E2M3}, \text{FP6 E3M2}, \text{FP8 E4M3}, \text{FP8 E5M2}\}$。
- **Blackwell NVFP4 两级缩放**：将块大小收紧至 $k = 16$ 个 FP4 E2M1 元素（8 字节），搭配细粒度 `F8E4M3FN` 局部缩放因子 $s_{\text{block}}$ 与粗粒度 FP32 张量级缩放因子 $s_{\text{global}}$：$x_i = s_{\text{global}} \cdot s_{\text{block}} \cdot q_i$。
- **NF4 双重量化（QLoRA）**：将标准正态分布权重量化到 16 个等概率分位质心 $q_k = \Phi^{-1}\!\left(\frac{k + 0.5}{16}\right)$（围绕精确零点呈非对称分布），再使用动态 8 比特浮点（`BNB_DYNAMIC_FP8_LUT`）对分块缩放因子本身进行二次量化。
- **BitNet b1.58 三值算术**：权重 $w \in \{-1, 0, +1\}$（$\log_2 3 \approx 1.585$ 比特）将乘加运算替换为纯加减运算：$y = \gamma \sum_{w_i = +1} x_i - \gamma \sum_{w_i = -1} x_i$。
- **TurboQuant + QJL 残差草图（Residual Sketching）**：施加正交随机哈达玛变换（Randomized Hadamard Transform）$y = \frac{1}{\sqrt{d}} H D x$（将重尾坐标转化为近似独立同分布的高斯分量），执行标量 Lloyd-Max MSE 量化得到 $\hat{y}$，并存储 1 比特 Johnson-Lindenstrauss 残差草图 $s = \mathrm{sign}(S (y - \hat{y}))$，从而构造无偏内积估计器：
$$
\langle q, x \rangle \approx \langle \tilde{q}, \hat{y} \rangle + \sqrt{\frac{\pi}{2}} \frac{\|y - \hat{y}\|_2}{d} \langle S \tilde{q}, s \rangle.
$$

**逐对象源码拆解**
- **`QuantScheme`**、**`QuantBlockSpec`**、**`ScaleGranularity`**、**`ScaleStorageMode`**、**`QuantCodecPair`**、**`QuantBlockRegistry`**（`crates/synop-dtype/src/quant/spec.rs`）：注册表在对象安全的 `QuantCodecPair` trait（`encode_from_f32`、`decode_to_f32`、`block_elements`、`required_dst_bytes`、`required_scale_f32s`）之下统一 **26 种内置 `QuantScheme` 变体**，使下游 crate（`synop-compute`、`synop-inspect`、`synop-io`）能够以多态方式无缝操作全部量化方案。
- **`Mxfp4Codec`**、**`Mxfp6E2M3Codec`**、**`Mxfp6E3M2Codec`**、**`Mxfp8E4M3Codec`**、**`Mxfp8E5M2Codec`**（`crates/synop-dtype/src/quant/microscaling/mxfp.rs`）：精确遵循 OCP MX v1.0 规范的 32 元素分块编解码器，具备 E8M0 共享指数选择（`floor(log2(max_abs)) - max_normal_exp`）、比特级精确的 6 比特打包（4 元素 / 3 字节）以及舍入模式透传。
- **`Nvfp4TwoLevelCodec`**（`crates/synop-dtype/src/quant/microscaling/nvfp4.rs`）：Blackwell 原生 16 元素 FP4 E2M1 编解码器（每块 8 字节载荷 + 1 个 `F8E4M3FN` 局部缩放因子 + 1 个全局 `f32` 张量缩放因子），布局精准对齐 SM100/SM120 `tcgen05` 分块缩放 MMA。
- **`Nf4DoubleQuantCodec`**（`crates/synop-dtype/src/quant/weight_only/nf4.rs`）：采用精确 `NF4_LUT: [f32; 16]` 与用于双重量化 absmax 缩放因子的 `BNB_DYNAMIC_FP8_LUT: [f32; 256]` 实现 QLoRA NF4。
- **`AwqInt4Codec`**（`crates/synop-dtype/src/quant/weight_only/awq.rs`）：精确的 AutoAWQ INT4 8 合 1 `u32` 打包/解包器，遵循交错比特置换 `PACK_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]` / `UNPACK_ORDER`，实现 warp 友好的反量化。
- **`GptqInt4Codec`**（`crates/synop-dtype/src/quant/weight_only/gptq.rs`）：同时支持 GPTQ v1（`zero_point + 1` 偏置约定）与 v2（`zero_point`）打包 `u32` 权重，并提供 `decode_matrix_with_g_idx` 以支持按激活顺序（`desc_act`）的分组索引置换。
- **`BitNet158Codec`**（`crates/synop-dtype/src/quant/weight_only/bitnet.rs`）：将三值权重 $\{-1, 0, +1\}$ 编码为 2 比特打包字及 `interleaved_i2s`（兼容 `bitnet.cpp` 布局），提供零浮点乘法的 `dot_f32_add_only` 及 SWAR `0b11` 非法状态守卫，防止无效 2 比特模式污染累加结果。
- **`BnbFp4Codec`**、**`HqqInt4Codec`**、**`HqqInt2Codec`**（`crates/synop-dtype/src/quant/extended_llm.rs`）：BitsAndBytes FP4 E2M1 仅权重量化编解码器，以及配备闭式 $\ell_p$ 范数零点求解的半二次量化（HQQ）4 比特 / 2 比特分组非对称编解码器。
- **GGUF 分块编解码器（`GgufBlockCodec`、`GgufScaleUnpacker`、`GgufQ4_0Block`、`GgufQ8_0Block`、`GgufQ4KBlock`、`GgufQ5KBlock`、`GgufQ6KBlock`、`GgufIq2XxsBlock`、`GgufIq4NlBlock`、`GgufQ4_1Codec`、`GgufQ2KCodec`、`GgufQ3KCodec`、`GgufIq4XsCodec`、`GgufIq3XxsCodec`、`GgufIq1SCodec`）**（`crates/synop-dtype/src/quant/gguf/`）：与 llama.cpp GGUF 二进制布局完全兼容的纯 Rust 编解码器，覆盖经典 32 元素块（`Q4_0`/`Q4_1`/`Q8_0`）、256 元素超级块 K 量化（`Q2_K`–`Q6_K`，在 `GgufScaleUnpacker` 中执行 6 比特打包 scale/min 解包）以及重要性矩阵 I 量化（`IQ1_S`、带 E8 格点查表的 `IQ2_XXS`、`IQ3_XXS`、`IQ4_NL`、`IQ4_XS`）。
- **`TurboQuantBits`**、**`TurboQuantCodec`**、**`TurboQuantVector`**、**`rht_forward_inplace`**、**`rht_inverse_inplace`**、**`quantize_mse_into`**、**`dequantize_mse_into`**、**`qjl_sketch_residual_into`**、**`qjl_residual_inner_product`**（`crates/synop-dtype/src/turboquant.rs`）：完整的零堆分配 `#![no_std]` TurboQuant + QJL 向量量化栈，支持 1/2/3/4 比特 MSE 码本、原地 $O(d \log d)$ 2 次幂随机哈达玛变换（由 `PhiloxRng` 播种），以及面向 KV 缓存压缩的 1 比特 QJL 内积无偏修正。

---

### 1.5 基于计数器的并行 PRNG、位压缩脉冲与替代梯度

**论文引文**
- **J. K. Salmon, M. A. Moraes, R. O. Dror & D. E. Shaw (SC11 Best Paper, 2011)**, *"Parallel Random Numbers: As Easy as 1, 2, 3"*, *Proceedings of SC11*.
- **D. Lemire (ACM TOMACS 2019)**, *"Fast Random Integer Generation in an Interval"*, `arXiv:1805.10941`.
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE Signal Processing Magazine 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.

**核心数学公式**
Philox4x32-10 是一种无状态、基于计数器的双射函数 $E_k(c): \mathbb{Z}_{2^{32}}^4 \to \mathbb{Z}_{2^{32}}^4$，执行 10 轮类 Feistel 高位/低位乘法 S 盒迭代，采用 Weyl 密钥增量 $(W_0 = \texttt{0x9E3779B9}, W_1 = \texttt{0xBB67AE85})$ 与乘数 $(M_0 = \texttt{0xD2511F53}, M_1 = \texttt{0xCD9E8D57})$。由于输出仅取决于 `(key, counter)`，任意 CPU 核心或 CUDA warp 上的线程 $t$ 均可无锁竞争、无状态发散地在 $O(1)$ 时间内计算出完全一致的伪随机流。

Lemire 近似无除法算法仅需一次 `u64` 扩宽乘法 $m = x \cdot s$ 与单次拒绝阈值 $t = (-s) \bmod s$，即可将均匀分布 $x \in [0, 2^{32})$ 无模偏差地映射到区间 $[0, s)$。

**逐对象源码拆解**
- **`Philox4x32`**、**`PhiloxKey`**、**`PhiloxRng`**、**`RngDomain`**、**`fnv1a_64`**（`crates/synop-dtype/src/rng.rs`）：纯 Rust Philox4x32-10 引擎，内置 13 种强类型 `RngDomain` 域隔离标签（防止 dropout、初始化、随机 SVD、Hutchinson 探针、随机舍入与 RL rollout 之间出现意外相关）、基于 FNV-1a 64 位域混合的确定性层级 `.fork(substream_id)`、Lemire 去偏有界整数采样、Box-Muller `f32`/`f64` 高斯采样以及精确 Rademacher $\pm 1$ 采样。
- **`BitPackedWord`**、**`ActiveBitIter`**、**`BitPackedSliceCodec`**（`crates/synop-dtype/src/bitpacked.rs`）：64 位位压缩二值脉冲字（`u64`），相比 `f32` 激活实现 $32\times$ 内存压缩；`ActiveBitIter` 借助 `trailing_zeros()` 与 Brian Kernighan 清零技巧（`word &= word - 1`）仅遍历置位比特，将稀疏 SNN 矩阵乘法转化为事件驱动的 $O(\text{nnz})$ 加法。
- **`SurrogateKind`**、**`SurrogateParams`**、**`SurrogateEvaluator`**（`crates/synop-dtype/src/bitpacked.rs`）：16 字节 `#[repr(C)]` FFI 安全替代梯度描述符，支持 6 种 Heaviside 阶跃函数的平滑伪导数（`FastSigmoid`、`Arctan`、`PiecewiseLinear`、`Gaussian`、`MultiGaussian`、`SuperSpike`），在 CPU 与 CUDA NVRTC SNN 反向传播之间共享。

---

## 第二部分：纯数学基础、流形、李群、概率论与微分算子

主要 crate：`crates/synop-math/src/`（`#![forbid(unsafe_code)]`，零外部数学库依赖）。

### 2.1 单纯形投影、黎曼流形、李群与解析积分

**论文引文**
- **J. C. Duchi, S. Shalev-Shwartz, Y. Singer & T. D. Chandra (ICML 2008)**, *"Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions"*, *Proceedings of ICML 2008*.

**核心数学公式**
- **概率单纯形 $\Delta^{n-1}$ 上的欧氏投影（Duchi et al. 2008）**：将元素降序排列为 $u_1 \ge \dots \ge u_n$，找到 $\rho = \max\{j : u_j - \frac{1}{j}(\sum_{i=1}^j u_i - 1) > 0\}$，令 $\theta = \frac{1}{\rho}(\sum_{i=1}^\rho u_i - 1)$，并投影得到 $w_i = \max(v_i - \theta, 0)$。
- **庞加莱球模型 $\mathbb{D}_c^n$（Poincaré Ball）**：共形度量 $g_x = \lambda_x^2 I$（其中 $\lambda_x = \frac{2}{1 - c\|x\|^2}$）、Möbius 加法 $x \oplus_c y$、指数映射 $\exp_x^c(v)$、对数映射 $\log_x^c(y)$ 与双曲距离 $d_c(x, y) = \frac{2}{\sqrt{c}} \operatorname{atanh}(\sqrt{c}\|-x \oplus_c y\|)$。
- **黎曼曲率**：第二类 Christoffel 符号 $\Gamma^k_{ij} = \frac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$、黎曼曲率张量 $R^l_{ijk} = \partial_j \Gamma^l_{ik} - \partial_k \Gamma^l_{ij} + \Gamma^m_{ik}\Gamma^l_{mj} - \Gamma^m_{ij}\Gamma^l_{mk}$、Ricci 张量 $R_{ik} = R^j_{ijk}$、标量曲率 $R = g^{ik} R_{ik}$ 与截面曲率 $K(u, v)$。
- **李群 $\mathrm{SO}(3)$ 与 $\mathrm{SE}(3)$**：Rodrigues 指数映射 $\exp([\omega]_\times) = I + \frac{\sin\theta}{\theta}[\omega]_\times + \frac{1-\cos\theta}{\theta^2}[\omega]_\times^2$，在 $\theta \to 0$ 时自动切换至泰勒级数展开以消除 $0/0$ 奇点，并附带面向 $\mathfrak{se}(3)$ 刚体旋量的闭式左 Jacobian $V(\omega)$。

**逐对象源码拆解**
- **`Manifold`**（`crates/synop-math/src/geometry/manifolds.rs`）：统一投影/收缩（retraction）枚举，覆盖 `Euclidean`、`Sphere`（$S^{n-1}$ 投影与测地线 exp/log）、`Simplex`（Duchi et al. 2008 精确欧氏投影）与 `Birkhoff`（通过稳定化 Sinkhorn-Knopp 迭代缩放实现的双随机多面体）。
- **`PoincareBall`**（`crates/synop-math/src/geometry/manifolds.rs`）：曲率参数化双曲流形（$c > 0$），内置边界钳制 $\|x\| \le (1 - \varepsilon)/\sqrt{c}$ 防止 `atanh` 发散，支持 Möbius 加法、黎曼梯度重缩放 $\nabla_R = \lambda_x^{-2} \nabla_E$ 以及平行移动（parallel transport）。
- **`StiefelManifold`**（`crates/synop-math/src/geometry/manifolds.rs`）：标准正交标架流形 $\mathrm{St}(n, p) = \{X \in \mathbb{R}^{n \times p} : X^T X = I_p\}$，支持切空间投影 $P_X(Z) = Z - X \operatorname{sym}(X^T Z)$ 与 QR/Cayley 收缩。
- **`MetricTensor`**、**`christoffel_symbols`**、**`riemann_curvature_tensor`**、**`ricci_and_scalar_curvature`**、**`sectional_curvature`**（`crates/synop-math/src/geometry/manifolds.rs`）：有限差分/解析张量微积分原语，在 FP64 下计算局部微分几何不变量并执行对称性校验。
- **`SO3`**、**`SE3`**（`crates/synop-math/src/algebra/lie_groups.rs`）：三维旋转与刚体变换李群，实现 `exp`、`log`、`hat`、`vee`、`adjoint`、`compose` 与 `inverse`，配备小角度泰勒级数保护（$\theta < 10^{-6}$），服务于机器人学、SE(3) 等变网络与位姿优化。
- **`ModRing`**、**`PrimeField`**（`crates/synop-math/src/algebra/`）：精确模环与素数域算术（基于扩展欧几里得算法的素数域求逆），用于代数编码、离散傅里叶变换及密码学/组合数学内核。
- **`QuadratureRule`**、**`AnalysisEngine`**、**`CalculusMeta`**、**`CalculusOpKind`**、**`DifferentialTransform`**、**`Differential`**（`crates/synop-math/src/calculus.rs`）：纯 Rust 数值微积分引擎，提供 `QuadratureRule::{Trapezoid, Simpson, GaussLegendre4}`、`AnalysisEngine::{integrate_1d, integrate_tensor, ode_solve_rk4}` 及可组合微分算子元数据（`DifferentialTransform`、`Differential`），将符号微积分与张量派发清晰桥接。
- **`MathSpace`**、**`MathEngine`**、**`MathBridge`**、**`MathTensor`**、**`AnalyticScope`**、**`MathDomainController`**（`crates/synop-math/src/`）：领域控制平面，将数学算子组合与解析作用域从底层计算缓冲区中隔离，同时在适用设备后端时保证零主机拷贝往返。

---

### 2.2 特殊函数、概率分布与信息论

**核心数学公式**
- **对数伽马函数（Log-Gamma）**：9 项 Lanczos 近似（$g = 7$），在 $\mathbb{R}_{>0}$ 上达到接近 FP64 机器精度（$\approx 10^{-15}$），并通过反射公式实现解析延拓。
- **误差函数 $\operatorname{erf}(x)$**：在 $|x| < 1.5$ 处采用 Maclaurin 幂级数，在 $|x| \ge 1.5$ 处平滑衔接针对 $\operatorname{erfc}(x)$ 的改进 Lentz 连分数算法，防止尾部发生交错级数灾难性抵消。
- **一维 Wasserstein 距离**：基于排序后的经验累积分布函数（CDF），以 $O(n \log n)$ 复杂度精确计算顺序统计量最优传输 $W_1(p, q) = \int_{-\infty}^{\infty} |F_p(x) - F_q(x)|\,dx$。

**逐对象源码拆解**
- **`ln_gamma`**、**`digamma`**、**`erf_f64`**（`crates/synop-math/src/probability/distributions.rs`）：零 `libm` 依赖的纯 Rust FP64 特殊函数，分别采用 9 项 Lanczos 系数（`ln_gamma`）、递推平移 + 渐近 Bernoulli 展开（`digamma`）以及幂级数/Lentz 连分数混合算法（`erf_f64`）。
- **`Categorical`**、**`Normal`**、**`Dirichlet`**（`crates/synop-math/src/probability/distributions.rs`）：可微概率分布，提供对数概率、熵、KL 散度以及基于 Philox 播种的重参数化采样（`Normal::rsample`，以及经由 Marsaglia-Tsang Gamma 采样实现的 `Dirichlet`）。
- **`shannon_entropy`**、**`cross_entropy`**、**`kl_divergence`**、**`js_divergence`**、**`wasserstein_1d`**、**`mutual_information_2d`**（`crates/synop-math/src/probability/information.rs`）：数值稳定的信息论泛函，钳制零概率项（$0 \log 0 = 0$）并在 $[0, \ln 2]$ 内精确计算有界 Jensen-Shannon 散度。

---

## 第三部分：精确、Krylov、随机谱线性代数与稀疏/空间原语

主要 crate：`crates/synop-tensor/src/linalg/` 与 `crates/synop-tensor/src/sparse_spatial/`。

### 3.1 精确矩阵分解、矩阵函数与 cuSOLVER 运行时绑定

**论文引文**
- **N. J. Higham (SIAM J. Matrix Anal. Appl. 2005 / SIAM Review 2009)**, *"The Scaling and Squaring Method for the Matrix Exponential Revisited"*, *SIAM J. Matrix Anal. Appl.* 26(4):1179–1193 (2005).

**核心数学公式**
Higham (2005) 通过缩放 $B = 2^{-s} A$（其中 $s = \max(0, \lceil \log_2(\|A\|_1 / \theta_{13}) \rceil)$，$\theta_{13} = 5.371920351148152$）计算 $\exp(A)$，仅需 6 次矩阵乘法（$B_2 = B^2, B_4 = B_2^2, B_6 = B_2 B_4$）即可求得对角 Padé $[13/13]$ 近似 $r_{13}(B) = (V - U)^{-1}(V + U)$，随后执行 $s$ 次重复平方 $R \leftarrow R^2$。该方法在避免过度缩放的同时，保证 FP64 下的后向误差受限于机器精度 $u = 2^{-53}$。

**逐对象源码拆解**
- **`ExactDecompositionEngine`**（`crates/synop-tensor/src/linalg/exact/decompositions.rs` 与 `matrix_functions.rs`）：完备的稠密线性代数引擎，涵盖 `cholesky`（SPD 校验）、`lu`（部分主元）、`qr`（Householder 反射）、`eigh`（循环 Jacobi / 三对角对称特征分解）、`svd`（双边 Jacobi / Golub-Kahan）、`triangular_solve`、`solve`、`inv`、`pinv`（带相对截断阈值的 SVD Moore-Penrose 伪逆）、`slogdet`、`det`、`matrix_norm`、`nuclear_norm`、`cond`、批处理变体（`batched_cholesky`、`batched_solve`、`batched_svd`、`batched_eigh`）、**`matrix_exp`**（采用精确 `THETA_13 = 5.371920351148152` 的 Higham 2005 Padé `[13/13]` 算法）、**`matrix_sqrt_spd`**（带特征值钳制的谱分解 $Q \Lambda^{1/2} Q^T$）以及 **`newton_schulz_orthogonalize`**（$X_{k+1} = \frac{1}{2} X_k (3I - X_k^T X_k)$ 极因子分解）。
- **`SvdResult`**、**`QrResult`**、**`EighResult`**、**`LuResult`**（`crates/synop-tensor/src/linalg/exact/decompositions.rs`）：强类型分解因子容器，确保维度不变量与主元符号得以保留。
- **`LinalgBackend`**、**`LinalgBackendRegistry`**、**`CpuLinalgBackend`**、**`CudaLinalgBackend`**、**`CusolverDnVTable`**、**`CudaSolverHandle`**（`crates/synop-tensor/src/linalg/`）：可插拔后端注册表，将纯 Rust FP64 `CpuLinalgBackend` 与 `CudaLinalgBackend` 配对；后者在运行时通过 `synop_hal::pal::DynamicLib` 动态加载 `libcusolver.so.11`（`dlopen`/`LoadLibrary`，零编译期 `-lcusolver` 链接依赖），并将 `cusolverDnHandle_t` 封装于 RAII `CudaSolverHandle` 以确保安全释放。

---

### 3.2 无矩阵 Krylov 求解器与 GPU 驻留 NVRTC 原语

**论文引文**
- **M. R. Hestenes & E. Stiefel (1952)**, *"Methods of Conjugate Gradients for Solving Linear Systems"*, *Journal of Research of the National Bureau of Standards*, 49(6):409–436.
- **Y. Saad & M. H. Schultz (1986)**, *"GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems"*, *SIAM J. Sci. Stat. Comput.*, 7(3):856–869.
- **C. Lanczos (1950)**, *"An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators"*, *Journal of Research of the National Bureau of Standards*, 45(4):255–282.

**核心数学公式**
给定仅通过矩阵-向量乘积 $v \mapsto Av$ 访问的隐式线性算子 $A: \mathbb{R}^n \to \mathbb{R}^n$，Krylov 子空间方法在 $\mathcal{K}_m(A, r_0) = \operatorname{span}\{r_0, A r_0, \dots, A^{m-1} r_0\}$ 上极小化残差：
- **CG / PCG**：利用对称正定系统（$A = A^T \succ 0$）的 $A$-共轭性，仅需 $O(1)$ 向量存储即可求解。
- **GMRES($m$)**：通过**两遍修正 Gram-Schmidt（MGS2）**构造 Arnoldi 标准正交基 $A V_m = V_{m+1} \bar{H}_m$ 以免疫正交性丧失，并通过平面 Givens 旋转递进求解 $\min_y \|\beta e_1 - \bar{H}_m y\|_2$。
- **MINRES**：将对称不定系统归约为三对角 Lanczos 递推，并采用增量 Givens QR 分解求解。

**逐对象源码拆解**
- **`LinearOperator`**、**`DenseLinearOperator`**（`crates/synop-tensor/src/linalg/exact/krylov.rs`）：无矩阵线性算子抽象（`matvec`、`dim`），由 `DenseLinearOperator`、稀疏 `CsrMatrix` 与二阶自动微分 `HvpLinearOperator` 统一实现。
- **`KrylovIterativeSolver`**（`crates/synop-tensor/src/linalg/exact/krylov.rs`）：实现 **`solve_cg`**（SPD）、**`solve_pcg`**（预处理共轭梯度）、**`solve_gmres`**（带双遍 MGS 再正交化与 Givens 旋转的重启动 GMRES）、**`solve_bicgstab`**（非对称稳定双共轭梯度）及 **`solve_minres`**（对称不定 Lanczos + Givens），均具备显式残差容差与数值崩溃保护。
- **`gpu_axpy_f32`**、**`gpu_axpby_f32`**、**`gpu_sub_f32`**、**`gpu_scale_copy_f32`**、**`gpu_lincomb3_f32`**、**`gpu_dot_f32`**（`crates/synop-tensor/src/linalg/gpu_krylov.rs`）：NVRTC 编译的 CUDA 向量内核，全程在设备显存（VRAM）内执行 Krylov 更新而不产生 PCIe 往返；`gpu_dot_f32` 采用 warp-shuffle + 共享内存树形归约并写入 FP32/FP64 累加器。

---

### 3.3 随机谱线性代数与随机迹估计

**论文引文**
- **N. Halko, P.-G. Martinsson & J. A. Tropp (SIAM Review 2011)**, *"Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions"*, `arXiv:0909.4061`, DOI `10.1137/090771806`.
- **M. F. Hutchinson (1990)**, *"A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines"*, *Communications in Statistics — Simulation and Computation*, 19(2):433–450.

**核心数学公式**
- **随机值域探测 + 幂子空间迭代（Halko et al., Algorithm 4.4 / 5.1）**：采样高斯草图 $\Omega \in \mathbb{R}^{n \times (k + p)}$（含 $p$ 个过采样向量），构造 $Y = (A A^T)^q A \Omega$ 并在每一步幂迭代 $q$ 后执行 QR 再正交化（防止奇异值下溢），投影至低维矩阵 $B = Q^T A \in \mathbb{R}^{(k+p) \times n}$，再对极小矩阵 $B = \tilde{U} \Sigma V^T$ 做精确 SVD，得到 $A \approx (Q \tilde{U}) \Sigma V^T$。
- **Hutchinson 迹估计器**：对 Rademacher 随机向量 $z_i \in \{-1, +1\}^n$（满足 $\mathbb{E}[z z^T] = I$，在所有零均值单位方差探针中方差最小），估计 $\operatorname{tr}(A) = \mathbb{E}[z^T A z] \approx \frac{1}{m} \sum_{i=1}^m z_i^T A z_i$。

**逐对象源码拆解**
- **`RandomizedSpectralEngine`**（`crates/synop-tensor/src/linalg/randomized.rs`）：由确定性 `PhiloxRng` 播种的随机谱计算引擎，实现：
  - `randomized_svd`：Halko-Martinsson-Tropp 值域探测，结合幂迭代、中间 QR 稳定化与截断 SVD。
  - `randomized_eigh`：通过 Rayleigh-Ritz 投影 $H = Q^T A Q$ 实现的随机对称特征分解。
  - `hutchinson_trace`：直接作用于任意 `LinearOperator` 的无矩阵 Rademacher 随机迹估计器。

---

### 3.4 稀疏矩阵与空间/散射原语

**逐对象源码拆解**
- **`CooMatrix`**、**`CsrMatrix`**、**`CsrDeviceBuffers`**（`crates/synop-tensor/src/sparse_spatial/sparse.rs`）：坐标格式（COO）与压缩稀疏行（CSR）稀疏线性代数容器，支持合并去重、`spmm`（稀疏-稠密矩阵乘法）、`impl LinearOperator for CsrMatrix`（直接接入 `KrylovIterativeSolver`），以及用于零拷贝 GPU 驻留稀疏拓扑上传的 `CsrDeviceBuffers`。
- **`KnnResult`**、**`knn_search`**、**`radius_search`**、**`ScatterReduceOp`**、**`scatter_reduce`**、**`scatter_softmax`**（`crates/synop-tensor/src/sparse_spatial/spatial.rs`）：点云与几何图构建原语（`knn_search`、`radius_search`）搭配数值稳定的分段散射归约（`Sum`、`Mean`、`Max`、`Min` 以及经 log-sum-exp 稳定的 `scatter_softmax`），共同构成 `synop-nn` 中所有 GNN 图层的计算基干。

---

## 第四部分：双模式自动微分、静态 SSA 编译器、通用 DAG 融合、梯度检查点与分层 JIT

主要 crate：`crates/synop-math/src/{tape,forward_dual}.rs` 与 `crates/synop-graph/src/`（`#![forbid(unsafe_code)]`）。

### 4.1 即时反向模式磁带、前向模式泰勒射流与隐式微分

**核心数学公式**
- **反向模式 VJP**：给定 $y = f(x)$，在线性竞技场磁带（linear arena tape）上仅记录极简原值快照，并按逆拓扑序传播伴随量 $\bar{x} = J_f(x)^T \bar{y}$，针对每个标量损失仅需 $O(1)$ 趟反向遍历。
- **前向模式任意阶对偶/泰勒射流（Taylor Jets）**：沿算术规则传播截断多项式 $x(\varepsilon) = \sum_{k=0}^K \frac{x^{(k)}}{k!} \varepsilon^k \pmod{\varepsilon^{K+1}}$，实现精确方向导数 $D_v^k f(x)$、Jacobian-向量乘积（JVP）以及无矩阵的**前向套反向 Hessian-向量乘积** $H(x) v = \nabla_x (\nabla_x f(x) \cdot v)$，全程无需物化 $H \in \mathbb{R}^{n \times n}$。

**逐对象源码拆解**
- **`Tape`**、**`TrackedTensor`**、**`GradStore`**、**`NodeId`**、**`BoundaryVjpFn`**（`crates/synop-math/src/tape/mod.rs`）：即时反向模式自动微分竞技场，存储紧凑的 `NodeId` 边及自定义 `BoundaryVjpFn` 闭包（允许隐式层、SNN 替代梯度与融合 CUDA 内核在不污染算子枚举的前提下注册精确解析反向规则）。
- **`DiffLevelId`**、**`ForwardDualGuard`**、**`DualTensor`**、**`jvp`**、**`kth_directional_derivative`**、**`HvpLinearOperator`**（`crates/synop-math/src/forward_dual.rs`）：
  - `DiffLevelId`：4 字节 `NonZeroU32` 扰动标签，防止嵌套高阶微分中出现扰动混淆（perturbation confusion）。
  - `ForwardDualGuard`：12 字节 `#[repr(C)]`、`!Send + !Sync` RAII 作用域守卫，在调用线程上对嵌套前向微分层级强制实施 `MAX_NESTING_DEPTH = 32` 上限。
  - `DualTensor`：支持 `jvp` 与 `kth_directional_derivative` 的任意阶截断泰勒射流。
  - `HvpLinearOperator`：实现 `synop_tensor::linalg::LinearOperator`，将 Hessian-向量乘积直接输送至 `KrylovIterativeSolver`（Newton-CG）与 `RandomizedSpectralEngine` / `HessianSpectrumProbe`。

---

### 4.2 静态 SSA IR、梯度检查点、通用 DAG 融合与分层 JIT

**论文引文**
- **T. Chen, B. Xu, C. Zhang & C. Guestrin (2016)**, *"Training Deep Nets with Sublinear Memory Cost"*, `arXiv:1604.06174`.

**核心数学与编译器原理**
标准反向模式自动微分需保存全部 $L$ 层激活值（$O(L)$ 显存）。将计算图划分为 $\sqrt{L}$ 个检查点（checkpoint）分段后，前向执行时丢弃段内中间激活，在反向执行时按需重计算（rematerialize）各分段，以每段额外一次前向计算的代价将峰值激活显存降至 $O(\sqrt{L})$。关键在于，任何公共子表达式消除（CSE）遍（pass）**必须**尊重重计算边界；若将重计算节点错误合并回原始前向值，将会悄然破坏全部显存节省效果。

**逐对象源码拆解**
- **`IrGraph`**、**`IrNode`**、**`IrOp`**、**`ValueId`**、**`NodeId`**、**`ValueMeta`**、**`GraphBuilder`**、**`GraphTracer`**、**`TracedTensor`**（`crates/synop-graph/src/ir.rs` 与 `tracer.rs`）：静态单赋值（SSA）图 IR，其中每个 `IrNode` 均携带 `checkpoint_group: Option<u32>` 与 `remat_epoch: u32`。`GraphTracer` 与 `TracedTensor` 将包含 `checkpoint` 作用域在内的命令式 Rust/Python 模型追踪直接捕获为规范 SSA 图。
- **`GradGraphResult`**、**`build_mse_backward_graph`**、**`build_ce_backward_graph`**（`crates/synop-graph/src/autodiff.rs`）：图级反向模式微分器，将前向 `IrGraph` 变换为联合前向+反向 SSA 图，并自动完成分段重计算（为重计算的检查点分段分配全新的 `remat_epoch` 编号）。
- **`dce_pass`**、**`cse_pass`**、**`fusion_pass`**、**`general_fusion_pass`**、**`FusedRegionIr`**、**`FusedRegionKind`**、**`FusedMicroOp`**、**`FusionPolicy`**、**`GeneralFusionReport`**、**`optimize_graph`**、**`optimize_graph_general`**、**`PassReport`**（`crates/synop-graph/src/passes.rs` 与 `fusion/mod.rs`）：
  - `cse_pass`：**纪元作用域（Epoch-scoped）** CSE（以 `(op, inputs, remat_epoch)` 为键），确保检查点重计算节点绝不会被非法合并回前向激活。
  - `fusion_pass`：针对典型 Transformer 算子模式（`FusedAddRmsNorm`、`FusedBiasAct`）的规则融合。
  - `general_fusion_pass`：任意 DAG 多算子区域融合，在 `FusionPolicy` 寄存器与共享内存预算约束下，将无环逐元素/归约子图降级为以扁平 `FusedMicroOp` 程序表达的 `FusedRegionIr`（`Elementwise1D`、`Elementwise2D`、`RowRmsNormFused`）。
- **`MemoryPlanner`**、**`MemoryPlan`**、**`SlotSpec`**、**`StorageLoc`**（`crates/synop-graph/src/passes.rs`）：静态活跃区间缓冲区复用规划器，将互不重叠的 SSA 生命周期分配至共享设备/主机内存槽位（`StorageLoc`），在执行前最小化峰值显存分配。
- **`GraphExecutor`**、**`PointsToAliasDb`**、**`GuardKey7Layer`**、**`SymbolicGuardCache`**、**`SynopModelContainer`**（`crates/synop-graph/src/`）：
  - `GraphExecutor`：将整段静态子图捕获并重放为单个 CUDA Graph（`CUgraphExec`），消除主机端内核启动开销。
  - `PointsToAliasDb`：静态别名分析，防止不安全的原地缓冲区复用。
  - `GuardKey7Layer` 与 `SymbolicGuardCache`：7 维特化守卫（形状签名、步幅、dtype、设备、布局、别名关系、符号约束），以零误命中率缓存编译产物。
  - `SynopModelContainer`：二进制 AOT 封装容器（魔数头 `SYNPAOT3`），打包序列化 IR、内存规划方案与已编译设备二进制，实现零编译器开销部署。
- **`SymEngine`**、**`SymVarId`**、**`SymExpr`**、**`SymConstraint`**、**`SymbolicJitExecutor`**（`crates/synop-graph/src/`）：符号整数代数引擎（`SymVarId` / `SymExpr` / `SymConstraint`），支持动态批大小/序列维度而无需针对每个形状重新编译。
- **`TieredJitEngine`**、**`JitTier`**、**`LoopedGraphRunner`**、**`CpuJitKernelCache`**、**`emit_x86_64_avx2_kernel`**、**`CodegenRegistry`**、**`CodegenTarget`**、**`verify_spirv_binary`**（`crates/synop-graph/src/tiered_jit.rs`）：多级编译管线，将热点图从即时解释逐级提升至符号融合执行与原生代码生成（x86-64 CPU 上的 `emit_x86_64_avx2_kernel`、CUDA NVRTC PTX 以及经 `verify_spirv_binary` 校验的 SPIR-V 二进制），并提供面向固定深度/循环模型的 `LoopedGraphRunner` 图重放器。

---

## 第五部分：设备驻留与卸载优化器、梯度安全门控与学习率调度器

主要 crate：`crates/synop-math/src/optim/` 与 `crates/synop-math/src/scheduler.rs`。

### 5.1 核心一阶、自适应、正交化与二阶优化器

**论文引文**
- **I. Loshchilov & F. Hutter (ICLR 2019)**, *"Decoupled Weight Decay Regularization"*, `arXiv:1711.05101`.
- **K. Jordan et al. (2024) & J. Liu, J. Su, X. Yao et al. (Moonshot AI, 2025)**, *"Muon is Scalable for LLM Training"*, `arXiv:2502.16982`.
- **X. Chen, C. Liang, D. Huang, E. Real, K. Wang, Y. Liu, H. Pham, X. Dong, T. Luong, C.-J. Hsieh, Y. Lu & Q. V. Le (NeurIPS 2023)**, *"Symbolic Discovery of Optimization Algorithms"* (Lion), `arXiv:2302.06675`.
- **N. Shazeer & M. Stern (ICML 2018)**, *"Adafactor: Adaptive Learning Rates with Sublinear Memory Cost"*, `arXiv:1804.04235`.
- **D. C. Liu & J. Nocedal (1989)**, *"On the limited memory BFGS method for large scale optimization"*, *Mathematical Programming*, 45:503–528.
- **P. Foret, A. Kleiner, H. Mobahi & B. Neyshabur (ICLR 2021)**, *"Sharpness-Aware Minimization for Efficiently Improving Generalization"* (SAM), `arXiv:2010.01412`.
- **J. Kwon, J. Kim, H. Park & I. K. Choi (ICML 2021)**, *"ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks"*, `arXiv:2102.11600`.
- **J. Ren, S. Rajbhandari, R. Yazdani Aminabadi, O. Ruwase, S. Yang, M. Zhang, D. Li & Y. He (USENIX ATC 2021)**, *"ZeRO-Offload: Democratizing Billion-Scale Model Training"*, `arXiv:2101.06840`.
- *对比文献定位（无独立结构体）*：**V. Gupta, T. Koren & Y. Singer (ICML 2018)**, *"Shampoo: Preconditioned Stochastic Tensor Optimization"*, `arXiv:1802.09568`；**N. Vyas et al. (ICLR 2025)**, *"SOAP: Improving and Stabilizing Shampoo using Adam"*, `arXiv:2409.11321`；**A. Defazio et al. (NeurIPS 2024)**, *"The Road Less Scheduled"* (Schedule-Free), `arXiv:2405.15682`.

**核心数学公式**
- **AdamW（Loshchilov & Hutter 2019）**：将权重衰减与自适应预处理解耦：
$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad \theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}.
$$
- **Muon + 五次 Newton-Schulz 与 Moonshot RMS 缩放（Jordan 2024; Liu et al. 2025）**：通过 5 步五次迭代将二维隐藏矩阵动量 $B_t = \mu B_{t-1} + g_t$ 正交化至其极因子 $U V^T$：
$$
X_0 = \frac{B_t}{\|B_t\|_F + \varepsilon}, \quad X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k
$$
采用最优斜率系数 $(a, b, c) = (3.4445, -4.7750, 2.0315)$，随后施加解耦权重衰减与 Moonshot/Kimi 长宽比 RMS 匹配 $\eta_{\text{eff}} = \eta \cdot 0.2 \sqrt{\max(m, n)}$，从而确保超参数在宽度/深度扩展下可迁移（1D 参数与嵌入层路由至 AdamW）。
- **Lion（Chen et al. 2023）**：单动量符号更新，将优化器状态显存减半：$u_t = \operatorname{sign}(\beta_1 m_{t-1} + (1 - \beta_1) g_t)$，$m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t$，$\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta u_t$。
- **Adafactor（Shazeer & Stern 2018）**：用秩 1 行/列因子向量 $R \in \mathbb{R}^m, C \in \mathbb{R}^n$ 替代 $O(mn)$ 二阶矩矩阵 $V$：$\hat{V}_{ij} = R_i C_j / (\mathbf{1}^T R)$，结合更新 RMS 裁剪将状态内存压缩至 $O(m + n)$。
- **SAM / ASAM（Foret et al. 2021; Kwon et al. 2021）**：通过两步扰动 $\epsilon = \rho \frac{T_\theta^2 \nabla \mathcal{L}(\theta)}{\|T_\theta \nabla \mathcal{L}(\theta)\|_2}$（SAM 取 $T_\theta = I$，尺度不变 ASAM 取 $T_\theta = \operatorname{diag}(|\theta|)$）求解极小极大锐度目标 $\min_\theta \max_{\|\epsilon\|_2 \le \rho} \mathcal{L}(\theta + \epsilon)$。
- **L-BFGS（Liu & Nocedal 1989）**：两重循环递推，利用最近 $m$ 组曲率对 $(s_i, y_i)$ 重建 $H_k \nabla f_k$，配套 Armijo 回溯线搜索与曲率条件保护 $s_i^T y_i > 0$。

**逐对象源码拆解**
- **`Optimizer`**、**`ParamGroup`**、**`OptimizerStateDict`**（`crates/synop-math/src/optim/mod.rs`）：统一 trait，定义 `step`、**`step_verified(&mut self, verified: VerifiedGrads<'_>)`**、逐参数组超参数覆盖（`ParamGroup`）以及可序列化检查点的 `OptimizerStateDict`。
- **`Sgd`**、**`Adam`**、**`AdamW`**、**`Rmsprop`**、**`Adagrad`**、**`Adadelta`**、**`NAdam`**、**`RAdam`**（`crates/synop-math/src/optim/sgd_adam.rs`）：完整的经典与方差修正自适应一阶优化器家族（包含 `Sgd` 的 Nesterov 动量、`Adam`/`AdamW` 的 AMSGrad 最大二阶矩保护，以及 `RAdam` 中的方差修正项 $\rho_t$）。
- **`Lion`**、**`Adafactor`**、**`Muon`**、**`muon_newton_schulz_5`**、**`Lbfgs`**（`crates/synop-math/src/optim/second_order_muon.rs`）：
  - `Lion`：基于符号的单动量优化器。
  - `Adafactor`：配备 RMS 裁剪与相对步长计算的亚线性分解二阶矩估计器。
  - `Muon` 与 `muon_newton_schulz_5`：5 步五次 Newton-Schulz 正交化器（`a = 3.4445`、`b = -4.7750`、`c = 2.0315`），支持高矩阵（$m > n$）转置处理、Frobenius 归一化 epsilon 保护以及 Moonshot/Kimi 长宽比 RMS 缩放。
  - `Lbfgs`：有界历史拟牛顿求解器，采用两重循环递推与 Armijo 线搜索。
- **`Sam`**（`crates/synop-math/src/optim/sam.rs`）：包装任意基础优化器，执行 `first_step`（上升扰动）与 `second_step`（基于扰动点梯度的下降更新），同时支持欧氏 `SAM` 与参数缩放 `ASAM`。
- **`AsyncGradOffloader`**、**`OffloadOptimizerKind`**（`crates/synop-math/src/optim/offload.rs`）：受 ZeRO-Offload 启发的异构 CPU 优化器引擎，经由双槽位乒乓锁页主机内存（通过 `synop-hal` PAL 调用 `cuMemHostAlloc`）支持 7 种卸载优化器变体（`Sgd`、`Adam`、`AdamW`、`Rmsprop`、`Lion`、`Adafactor`、`Muon`），将 PCIe D2H 梯度拷贝与 GPU 反向传播完全重叠。
- **关于 Shampoo / SOAP / Schedule-Free 的架构定位**：SynOP 未内置独立的 `Shampoo`、`Soap` 或 `ScheduleFree` 结构体。矩阵预处理优化由显存与计算开销低得多的 `Muon`（无需 Kronecker 矩阵根求逆的 Newton-Schulz 极正交化）与 `Lbfgs` 承担；锐度平坦化泛化由 `Sam`（SAM/ASAM）覆盖；自适应与指标驱动的学习率控制则由下文的 `ReduceLROnPlateau` 及 8 种闭式 `LrScheduler` 实现共同提供。

---

### 5.2 梯度安全门控、动态损失缩放与学习率调度器

**逐对象源码拆解**
- **`VerifiedGrads<'a>`**（`crates/synop-math/src/optim/grad_utils.rs`）：仿射编译期证明令牌，仅在对全部参数梯度完成融合单遍有限性 + L2 范数校验（且 `DeviceNumericStatus == 0`）通过后方可构造。`Optimizer::step_verified` 消费 `VerifiedGrads<'a>`，使未经校验或含 `NaN`/`Inf` 的梯度无法污染优化器矩缓冲区（`m`、`v`），直接将此类错误拦截在编译期。
- **`GradScaler`**、**`clip_grad_norm_`**、**`GradAccumulator`**（`crates/synop-math/src/optim/grad_utils.rs`）：面向 FP16 混合精度训练的动态损失缩放（溢出时自动回退缩放因子 + 增长间隔）、融合全局 L2 梯度裁剪与微批梯度累积。
- **`LrScheduler`**、**`CosineWarmupScheduler`**、**`StepLR`**、**`MultiStepLR`**、**`ExponentialLR`**、**`LinearLR`**、**`PolynomialLR`**、**`OneCycleLR`**、**`CosineAnnealingWarmRestarts`**、**`ReduceLROnPlateau`**（`crates/synop-math/src/scheduler.rs`）：完备的确定性调度器套件，既包含无状态步数到学习率映射函数（`CosineWarmupScheduler`、`OneCycleLR`、SGDR `CosineAnnealingWarmRestarts`、多项式/线性/阶梯衰减），也包含指标响应式的 `ReduceLROnPlateau`。

---

## 第六部分：分布式并行、DeviceMesh、DTensor、FSDP2/HSDP 与 N 维 LLM 集合通信

主要 crate：`crates/synop-dist/src/`。

### 6.1 运行时加载的 NCCL 2.x ABI、DeviceMesh 与 DTensor

**论文引文**
- **S. Rajbhandari, J. Rasley, O. Ruwase & Y. He (SC20)**, *"ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"*, `arXiv:1910.02054`.
- **Y. Zhao, A. Gu, R. Varma, L. Luo, C.-C. Huang, M. Xu, L. Wright, H. Shojanazeri, M. Ott, S. Shleifer, A. Desmaison, C. Balioglu, P. Damania, B. Nguyen, G. Chauhan, Y. Hao, A. Mathews & S. Li (PVLDB 2023)**, *"PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel"*, `arXiv:2304.11277`.

**核心系统原理**
ZeRO 将训练中占主导地位的三大显存开销跨 $N_d$ 个数据并行 rank 切分——优化器状态（$P_{\text{os}}$，ZeRO-1）、梯度（$P_g$，ZeRO-2）与参数（$P_p$，ZeRO-3）——将混合精度 AdamW 的每 rank 持久显存从 $(2 + 2 + 12)\Psi = 16\Psi$ 字节压缩至 $16\Psi / N_d$。FSDP2 进一步演进了 ZeRO-3：将每个参数原生存储为在一维（`[shard]`）或二维 HSDP（`[replicate, shard]`）`DeviceMesh` 上沿 dim-0 分片的逐参数 `DTensor`，并借助专用异步集合通信流与设备事件等待（`cuStreamWaitEvent`），使前瞻 `AllGather` 预取与尾部 `ReduceScatter` 与计算重叠，全程零主机 CPU 阻塞。

**逐对象源码拆解**
- **`NcclApiVTable`**、**`NcclUniqueId`**、**`NcclDataType`**、**`NcclRedOp`**（`crates/synop-dist/src/nccl_sys.rs`）：经由 `synop_hal::pal::DynamicLib` 在运行时动态绑定 `libnccl.so.2` 的纯 Rust 封装（零编译期 `-lnccl` 链接依赖，符合 RFC 1857 安全释放顺序）。解析包括 `ncclCommSplit`（按网格轴切分子通信域）与 NCCL 2.24+ FP8 数据类型（`Float8e4m3`、`Float8e5m2`）在内的 NCCL 2.x 符号；同时 `NcclDataType::for_raw_transfer` 将 FP8 非归约集合通信（`AllGather`、`Broadcast`、`AllToAll`）透明映射为 1 字节 `Uint8`，使 FP8 权重传输在 SM80/SM89 Ada 及 SM90/SM100/SM120 上无缝运行。
- **`CollectiveBackend`**、**`NcclCollectiveBackend`**、**`InProcessCollectiveBackend`**、**`NcclSpmdCommunicator`**、**`CommStreamPool`**、**`CommWorkHandle`**、**`ReduceOp`**（`crates/synop-dist/src/backend/`）：统一集合通信 trait，跨真实多 GPU NCCL（`NcclCollectiveBackend`）与确定性单机/多线程测试后端（`InProcessCollectiveBackend`）提供 `all_reduce`、`all_gather`、`all_gather_coalesced`、`reduce_scatter`、`all_to_all` 与点对点 `send`/`recv`。`CommStreamPool` 将 `AllGather` 与 `ReduceScatter` 隔离至独立的非阻塞 CUDA 流；`CommWorkHandle` 追踪设备事件并保持暂存缓冲区存活直至 GPU 执行完成，绝不阻塞主机 CPU。
- **`DeviceMesh`**、**`init_device_mesh`**、**`MeshAxisGroup`**（`crates/synop-dist/src/mesh.rs`）：N 维进程组拓扑（例如 `[dp_replicate, dp_shard, cp, tp]` 或 `[pp, dp, ep]`），通过 `ncclCommSplit` 创建正交轴向子通信域并支持 `.submesh(...)` 切片。
- **`DTensor`**、**`DTensorSpec`**、**`Placement`**、**`distribute_tensor`**（`crates/synop-dist/src/dtensor.rs`）：分布式张量，将本地设备分片与 `DTensorSpec` 放置策略（`Placement::Shard(dim)`、`Placement::Replicate`、`Placement::Partial(ReduceOp)`）配对，并在网格轴间自动执行重分布（`AllGather`、`ReduceScatter`、`AllReduce`、`AllToAll`）。

---

### 6.2 FSDP1、FSDP2 与二维混合分片数据并行（HSDP）

**逐对象源码拆解**
- **`FsdpShardedParam`**（`crates/synop-dist/src/fsdp.rs`）：一维 ZeRO-3 参数分片原语，负责反分片（unshard）/重分片（reshard）生命周期管理。
- **`fully_shard`**、**`FullyShardedModel`**、**`FullyShardConfig`**、**`Fsdp2UnitState`**、**`MixedPrecisionPolicy`**、**`ReshardAfterForwardPolicy`**、**`CpuOffloadPolicy`**、**`ShardableUnit`**、**`MlpBlockUnit`**、**`Fsdp2StepTelemetry`**（`crates/synop-dist/src/fsdp2/`）：
  - `FullyShardedModel`：接受一维（`[shard]`）或二维（`[replicate, shard]`）`DeviceMesh` 的根级 FSDP2 / 2D HSDP 编排器。执行 `forward_backward_step`，具备深度为 `prefetch_depth` 的前瞻异步 `AllGather` 预取、合并参数分桶（`coalesce_all_gather`）、设备侧流事件同步（`wait_on_compute`）以及流上 D2D 尾部裁剪（`trim_and_shape_on_stream`）。
  - `ReshardAfterForwardPolicy`：在 ZeRO-3（`Always`，前向结束后立即释放反分片权重）与 ZeRO-2（`Never`，保留反分片权重以跳过反向 `AllGather`）之间干净切换。
  - `MixedPrecisionPolicy`：独立配置 `param_dtype`、`reduce_dtype` 与 `output_dtype`。
  - `CpuOffloadPolicy`：在持久设备显存驻留与主机锁页卸载之间切换（`permanent_device_bytes_per_rank` 对比 `permanent_host_offload_bytes_per_rank`）。
  - `Fsdp2StepTelemetry`：精确上报每 rank 持久字节数、瞬态峰值反分片字节数、合并分桶计数、ZeRO-2 跳过的 AllGather 次数以及零主机拷贝校验标志。

---

### 6.3 5D 与下一代 LLM 并行（TP、PP、Zero-Bubble、DualPipe、CP、Ring/Ulysses、MoE EP）

**论文引文**
- **M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper & B. Catanzaro (NVIDIA, 2019)**, *"Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"*, `arXiv:1909.08053`.
- **D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley et al. (SC21)**, *"Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"*, `arXiv:2104.04473`.
- **H. Liu, M. Zaharia & P. Abbeel (ICLR 2024)**, *"Ring Attention with Blockwise Transformers for Near-Infinite Context"*, `arXiv:2310.01889`.
- **S. A. Jacobs, M. Tanaka, C. Zhang, M. Zhang, S. L. Song, S. Rajbhandari & Y. He (Microsoft, 2023)**, *"DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models"*, `arXiv:2309.14509`.
- **J. Fang & S. Zhao (Tencent, 2024)**, *"USP: A Unified Sequence Parallelism Approach for Long Context Generative AI"*, `arXiv:2405.07719`.
- **P. Qi, X. Wan, G. Huang & M. Lin (ICLR 2024)**, *"Zero Bubble Pipeline Parallelism"*, `arXiv:2401.10241`.
- **DeepSeek-AI (2024)**, *"DeepSeek-V3 Technical Report"* (DualPipe), `arXiv:2412.19437`.

**核心系统原理**
- **Megatron-LM 张量并行（TP）**：将列并行线性层（$Y = [X A_1, X A_2]$，前向零通信，反向一次 `AllReduce`）与行并行线性层（$Z = \sum_r Y_r B_r$，前向一次 `AllReduce`，反向零通信）配对，每个 MLP/注意力块仅需 2 次 `AllReduce`。
- **Ring Attention vs. DeepSpeed-Ulysses vs. USP**：Ring Attention 将序列 Token 沿 $P_{\text{ring}}$ 个 rank 切分，通过点对点环形 `send`/`recv` 循环传递 K/V 分块并与在线 softmax FlashAttention 计算重叠（因果掩码下采用 Zig-Zag Token 置换实现负载均衡）。Ulysses 执行头维度到序列维度的 `AllToAll` 变换（要求 $P_{\text{ulysses}} \le H_{\text{kv}}$）。USP（`HybridUlyssesRingCp`）将节点内 NVLink Ulysses 内环与节点间 Ring Attention 外轴组合。
- **Zero-Bubble 与 DualPipe 流水线并行**：将反向传播 $B$ 拆分为位于关键路径上的激活梯度 $B_x$ 与可调度填补流水线空闲槽位的权重梯度 $W$，将气泡率从 1F1B 的 $\frac{p-1}{m + p - 1}$ 压缩至趋近于零（`ZB-H1`/`ZB-H2`/`ZB-V`）；DualPipe 则运行双向双端微批流，使前向/反向计算与跨节点 MoE `AllToAll` 派发充分重叠。

**逐对象源码拆解**
- **`DdpGroup`**（`crates/synop-dist/src/parallel/mod.rs`）：经典分桶分布式数据并行梯度 `AllReduce` 封装。
- **`ColwiseParallelLinear`**、**`RowwiseParallelLinear`**、**`TensorParallelMlp`**、**`AsyncTensorParallelLinear`**（`crates/synop-dist/src/parallel/tp.rs` 与 `llm_parallel/mod.rs`）：Megatron-LM 列/行分片线性层、配对的 `TensorParallelMlp`，以及将 GEMM 分块切片与 `AllGather`/`ReduceScatter` 重叠的 `AsyncTensorParallelLinear`。
- **`RingAttentionCp`**、**`ZigZagRingAttentionCp`**、**`UlyssesAllToAllCp`**、**`HybridUlyssesRingCp`**、**`MagiSparseCpEngine`**（`crates/synop-dist/src/parallel/cp.rs` 与 `llm_parallel/mod.rs`）：完整的上下文并行（Context Parallelism）套件，覆盖标准 Ring Attention、因果负载均衡 Zig-Zag Ring Attention、DeepSpeed-Ulysses `AllToAll`、USP 二维混合 Ulysses-Ring 以及超长上下文稀疏派发引擎（`MagiSparseCpEngine`）。
- **`PipelineSchedule1F1B`**、**`PipelineAction`**、**`Interleaved1F1BSchedule`**、**`ZeroBubblePpSchedule`**、**`ZeroBubbleVariant`**、**`DualPipeSchedule`**（`crates/synop-dist/src/parallel/pp.rs` 与 `llm_parallel/mod.rs`）：确定性流水线调度状态机，针对标准 1F1B、Megatron 交错 1F1B（虚拟阶段）、Zero Bubble（`B`/`W` 拆分变体）与 DeepSeek-V3 双向 `DualPipeSchedule` 输出有序 `PipelineAction` 序列。
- **`MoEAllToAllDispatcher`**、**`LatentMoEAllToAllDispatcher`**、**`DpAttnEpFfnRouter`**（`crates/synop-dist/src/parallel/ep.rs` 与 `llm_parallel/mod.rs`）：容量感知的 Token-到-专家 `AllToAll` 派发/合并引擎、压缩潜空间 MoE 路由（`LatentMoEAllToAllDispatcher`）以及数据并行注意力 / 专家并行 FFN 解耦路由（`DpAttnEpFfnRouter`）。
- **`PdDisaggregationCoordinator`**、**`AutoShardingPropagator`**、**`DistriFusionPatchCache`**、**`SpatialHaloExchange`**（`crates/synop-dist/src/llm_parallel/mod.rs`）：推理服务预填充-解码分离（Prefill-Decode Disaggregation）KV 传输协调器、自动 DTensor 放置传播器（`AutoShardingPropagator`）、位移分块并行扩散缓存（`DistriFusionPatchCache`）以及面向二维/三维 PDE 与高分辨率视觉的多 GPU 空间边界光环交换（`SpatialHaloExchange`）。

---

## 第七部分：图神经网络、脉冲/神经形态网络、科学机器学习与权重初始化

主要 crate：`crates/synop-nn/src/{domains,gnn,snn,scientific,init}.rs` 与 `crates/synop-math/src/implicit.rs`。

### 7.1 图神经网络（GNN）与图 Transformer

**论文引文**
- **T. N. Kipf & M. Welling (ICLR 2017)**, *"Semi-Supervised Classification with Graph Convolutional Networks"*, `arXiv:1609.02907`.
- **P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò & Y. Bengio (ICLR 2018)**, *"Graph Attention Networks"*, `arXiv:1710.10903`.
- **S. Brody, U. Alon & E. Yahav (ICLR 2022)**, *"How Attentive are Graph Attention Networks?"* (GATv2), `arXiv:2105.14491`.
- **W. L. Hamilton, R. Ying & J. Leskovec (NeurIPS 2017)**, *"Inductive Representation Learning on Large Graphs"* (GraphSAGE), `arXiv:1706.02216`.
- **K. Xu, W. Hu, J. Leskovec & S. Jegelka (ICLR 2019)**, *"How Powerful are Graph Neural Networks?"* (GIN), `arXiv:1810.00826`.
- **J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals & G. E. Dahl (ICML 2017)**, *"Neural Message Passing for Quantum Chemistry"* (MPNN), `arXiv:1704.01212`.
- **M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov & M. Welling (ESWC 2018)**, *"Modeling Relational Data with Graph Convolutional Networks"* (R-GCN), `arXiv:1703.06103`.
- **L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf & D. Beaini (NeurIPS 2022)**, *"Recipe for a General, Powerful, Scalable Graph Transformer"* (GraphGPS), `arXiv:2205.12454`.

**核心数学公式**
- **GCN（Kipf & Welling 2017）**：重归一化对称拉普拉斯传播 $H^{(l+1)} = \sigma(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)})$，其中 $\tilde{A} = A + I_N$。
- **GAT -> GATv2（Veličković et al. 2018; Brody et al. 2022）**：将 LeakyReLU 非线性移至注意力向量点积**之前**，彻底修复 GAT 的静态注意力坍塌问题：$e(h_i, h_j) = a^T \operatorname{LeakyReLU}(W_l h_i + W_r h_j)$，随后执行邻域 `scatter_softmax`。
- **GraphSAGE（Hamilton et al. 2017）**：归纳式邻域聚合 $h_v^{(k)} = \sigma(W \cdot [h_v^{(k-1)} \,\|\, \operatorname{AGG}(\{h_u^{(k-1)} : u \in \mathcal{N}(v)\})])$ 并结合 L2 归一化。
- **GIN（Xu et al. 2019）**：理论上达到 1-WL 最大判别力的单射多重集更新 $h_v^{(k)} = \operatorname{MLP}^{(k)}\!\left((1 + \varepsilon^{(k)}) h_v^{(k-1)} + \sum_{u \in \mathcal{N}(v)} h_u^{(k-1)}\right)$。
- **MPNN（Gilmer et al. 2017）**：边条件化消息传递 $m_v = \sum_{u \in \mathcal{N}(v)} M(h_v, h_u, e_{uv})$，$h_v' = U(h_v, m_v)$。
- **R-GCN（Schlichtkrull et al. 2018）**：多关系类型聚合，采用基分解 $W_r = \sum_{b=1}^B a_{rb} V_b$ 控制多关系知识图谱上的参数膨胀。
- **GraphGPS（Rampášek et al. 2022）**：并行局部 MPNN 与全局多头自注意力，搭配残差融合与位置编码。

**逐对象源码拆解**
- **`GcnConv`**（`crates/synop-nn/src/domains.rs`）：对称度归一化 GCN 层，支持自环插入与零度保护（当 $\tilde{d}_i = 0$ 时置 $\tilde{d}_i^{-1/2} = 0$）。
- **`GraphBatch`**（`crates/synop-nn/src/gnn.rs`）：批处理稀疏图容器，持有节点特征、COO 边索引 `(src, dst)`、可选边属性/关系 ID 以及图归属分段索引。
- **`GatV2Conv`**（`crates/synop-nn/src/gnn.rs`）：构建于稳定 `scatter_softmax` 之上的多头动态图注意力，实现 Brody et al. (ICLR 2022)。
- **`GraphSageConv`**（`crates/synop-nn/src/gnn.rs`）：带自身/邻域拼接投影的归纳式均值/最大值邻域聚合器。
- **`GinConv`**（`crates/synop-nn/src/gnn.rs`）：配备可学习 $\varepsilon$ 与两层 MLP 的求和聚合图同构网络（GIN）层。
- **`MpnnEdgeConv`**（`crates/synop-nn/src/gnn.rs`）：通用边特征消息传递块，通过 `scatter_reduce` 聚合 `edge_mlp([h_src, h_dst, e_uv])`。
- **`RGcnConv`**（`crates/synop-nn/src/gnn.rs`）：多关系图卷积，支持逐关系度归一化与可选基权重共享。
- **`GlobalGraphPool`**（`crates/synop-nn/src/gnn.rs`）：图级读出池化（`Sum`、`Mean`、`Max`），按图分段归约节点嵌入。
- **`GraphTransformerGpsBlock`**（`crates/synop-nn/src/gnn.rs`）：混合 GraphGPS 模块，并行执行局部 GNN 分支与全局 Transformer 注意力分支，并配备 Pre-Norm 残差连接与 FFN。

---

### 7.2 脉冲与神经形态神经网络（SNN）

**论文引文**
- **E. O. Neftci, H. Mostafa & F. Zenke (IEEE SPM 2019)**, *"Surrogate Gradient Learning in Spiking Neural Networks"*, `arXiv:1901.09948`.
- **W. Fang, Z. Yu, Y. Chen, T. Masquelier, T. Huang & Y. Tian (ICCV 2021)**, *"Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks"* (PLIF), `arXiv:2007.05785`.
- **G. Bellec, D. Salaj, A. Subramoney, R. Legenstein & W. Maass (NeurIPS 2018)**, *"Long short-term memory and learning-to-learn in networks of spiking neurons"* (LSNN / ALIF), `arXiv:1803.09574`.
- **G. Bellec, F. Scherr, A. Subramoney, E. Hajek, D. Salaj, R. Legenstein & W. Maass (Nature Communications 2020)**, *"A solution to the learning dilemma for recurrent networks of spiking neurons"* (e-prop), *Nat. Commun.* 11:3625.
- **E. M. Izhikevich (IEEE TNN 2003)**, *"Simple Model of Spiking Neurons"*, *IEEE Trans. Neural Networks*, 14(6):1569–1572.
- **R. Brette & W. Gerstner (J. Neurophysiology 2005)**, *"Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity"* (AdEx), *J. Neurophysiol.* 94(5):3637–3642.
- **Z. Zhou, Y. Zhu, C. He, Y. Wang, S. Yan, Y. Tian & L. Yuan (ICLR 2023)**, *"Spikformer: When Spiking Neural Network Meets Transformer"*, `arXiv:2209.15425`.

**核心数学公式**
- **PLIF 膜电位动力学**：$U[t] = U[t-1] + \frac{1}{\tau}(I[t] - (U[t-1] - U_{\text{reset}}))$，可学习时间常数 $\tau = 1 / \sigma(a) \in (1, \infty)$ 无需硬裁剪即可保证稳定性；脉冲发放 $S[t] = \Theta(U[t] - V_{\text{th}})$，替代梯度为 $\frac{\partial S}{\partial U} \approx \psi'(U - V_{\text{th}})$。
- **ALIF（LSNN）**：将膜电位与自适应发放阈值 $A[t] = V_{\text{th}} + \beta b[t]$、$b[t+1] = \rho b[t] + S[t]$ 耦合，赋予网络 LSTM 级别的长时序记忆能力。
- **AdEx（AELIF）**：$C \dot{V} = -g_L(V - E_L) + g_L \Delta_T \exp\!\left(\frac{V - V_T}{\Delta_T}\right) - w + I$，$\tau_w \dot{w} = a(V - E_L) - w$，并对指数自变量实施防溢出钳制。
- **Izhikevich 二维 ODE**：$\dot{v} = 0.04 v^2 + 5 v + 140 - u + I$，$\dot{u} = a(b v - u)$，能够复现常规发放（RS）、内在簇发放（IB）、震颤发放（CH）与快速发放（FS）等大脑皮层动力学模式。
- **e-prop 在线学习**：将 BPTT 分解为以 $O(1)$ 时间内存前向更新的局部资格迹（eligibility trace）$e_{ji}^t$ 与自顶向下学习信号 $L_j^t$：$\Delta W_{ji} = -\eta \sum_t L_j^t e_{ji}^t$。
- **Spikformer SSA**：以无乘法的二值脉冲自注意力替代 softmax 点积注意力：$\operatorname{SSA}(Q_s, K_s, V_s) = \operatorname{SN}(Q_s K_s^T V_s \cdot s)$。

**逐对象源码拆解**
- **`PlifNeuron`**（`crates/synop-nn/src/snn/neurons.rs`）：参数化 LIF 神经元，采用 sigmoid 参数化衰减 $\beta = \sigma(a)$、软/硬复位及 `SurrogateEvaluator` 反向钩子。
- **`AlifNeuron`**（`crates/synop-nn/src/snn/neurons.rs`）：自适应阈值 LIF 神经元（Bellec et al. 2018），为每个神经元维护适应迹 $b[t]$ 以支持时序工作记忆。
- **`IzhikevichNeuron`**（`crates/synop-nn/src/snn/neurons.rs`）：双变量生物皮层神经元，内置预设模式（`RS`、`IB`、`CH`、`FS`）及防止二次项发散的子步欧拉积分。
- **`AelifNeuron`**、**`AelifSpikingBlock`**（`crates/synop-nn/src/snn/neurons.rs` 与 `blocks.rs`）：带钳制指数激发项的自适应指数积分发放（AdEx）神经元及其多时间步模块封装。
- **`BitPackedSpikeLinear`**（`crates/synop-nn/src/snn/blocks.rs`）：事件驱动突触线性层，通过 `ActiveBitIter` 消费 `BitPackedWord` 切片，严格仅对发放脉冲的突触前神经元执行零乘法稀疏权重累加。
- **`EpropLinear`**、**`StdpSynapse`**（`crates/synop-nn/src/snn/plasticity.rs`）：具备生物合理性的局部学习规则——`EpropLinear` 维护经滤波的突触前/突触后资格迹，无需展开 BPTT 磁带即可实现 $O(1)$ 内存在线训练；`StdpSynapse` 实现脉冲时间依赖可塑性（STDP）的指数前后迹更新。
- **`SpikformerBlock`**、**`SpikformerConfig`**（`crates/synop-nn/src/snn/blocks.rs`）：完整的 Spikformer Transformer 模块，实现无 softmax 的脉冲自注意力（SSA），搭配脉冲形式 Q/K/V 与脉冲 MLP 残差路径。

---

### 7.3 科学机器学习（Neural ODE、DEQ、FNO、PINN、TTT-Linear）

**论文引文**
- **R. T. Q. Chen, Y. Rubanova, J. Bettencourt & D. Duvenaud (NeurIPS 2018)**, *"Neural Ordinary Differential Equations"*, `arXiv:1806.07366`.
- **S. Bai, J. Z. Kolter & V. Koltun (NeurIPS 2019)**, *"Deep Equilibrium Models"*, `arXiv:1909.01377`.
- **Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart & A. Anandkumar (ICLR 2021)**, *"Fourier Neural Operator for Parametric Partial Differential Equations"*, `arXiv:2010.08895`.
- **M. Raissi, P. Perdikaris & G. E. Karniadakis (J. Comput. Phys. 2019)**, *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations"*, *J. Comput. Phys.* 378:686–707.
- **Y. Sun, X. Li, K. Dalal et al. (2024 / ICML 2025)**, *"Learning to (Learn at Test Time): RNNs with Expressive Hidden States"* (TTT-Linear), `arXiv:2407.04620`.
- *对比文献定位（无独立结构体）*：**Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou & M. Tegmark (ICLR 2025)**, *"KAN: Kolmogorov-Arnold Networks"*, `arXiv:2404.19756`.

**核心数学公式**
- **Neural ODE 伴随法**：采用 RK4 演化状态 $\frac{dz}{dt} = f_\theta(z, t)$，随后以 $O(1)$ 内存从 $t_1$ 逆时间积分增广伴随状态至 $t_0$：
$$
\frac{da}{dt} = -a(t)^T \frac{\partial f}{\partial z}, \quad \frac{d\mathcal{L}}{d\theta} = -\int_{t_1}^{t_0} a(t)^T \frac{\partial f}{\partial \theta}\,dt.
$$
- **隐函数定理（DEQ）**：在不动点 $z^* = f_\theta(z^*, x)$ 处，通过无矩阵 GMRES（`KrylovIterativeSolver::solve_gmres`）求解线性伴随方程 $(I - J_{f, z^*})^T u = \frac{\partial \mathcal{L}}{\partial z^*}$，并直接返回 $\frac{\partial \mathcal{L}}{\partial \theta} = u^T \frac{\partial f_\theta(z^*, x)}{\partial \theta}$，无需穿透不动点迭代展开反向传播。
- **傅里叶神经算子（FNO 2D）**：在频域截取最低 $(k_{\max, 1}, k_{\max, 2})$ 个傅里叶模态执行谱卷积 $\mathcal{K}(v) = \mathcal{F}^{-1}(R_\phi \cdot \mathcal{F}(v))$，并与局部 $1 \times 1$ 空间旁路 $W v$ 相加，实现分辨率无关的 PDE 算子学习。
- **PINN 高阶 PDE 导数**：借助前向模式截断泰勒射流（`DualTensor`）计算精确时空导数 $\partial_t u, \nabla_x u, \Delta_x u$，以构造物理残差 $\mathcal{N}[u]\,(x, t) = 0$。
- **TTT-Linear**：将 RNN 隐藏状态视为快权重矩阵 $W_t$，在线通过自监督重建梯度下降 $W_t = W_{t-1} - \eta \nabla_W \|W_{t-1} \theta_K x_t - \theta_V x_t\|_2^2$ 进行更新，并辅以 LayerNorm 稳定。

**逐对象源码拆解**
- **`NeuralOdeAdjoint`**（`crates/synop-math/src/implicit.rs`）：RK4 前向积分器与逆时间增广伴随求解器耦合，以 $O(1)$ 内存给出关于初始状态与向量场参数的精确梯度。
- **`ImplicitIftSolver`**（`crates/synop-math/src/implicit.rs`）：不动点求根器配对基于 `KrylovIterativeSolver::solve_gmres` 的隐函数定理微分，服务于 DEQ 层与隐式优化模块。
- **`pinn_pde_derivatives`**（`crates/synop-math/src/implicit.rs`）：高阶微分算子辅助函数，依托 `DualTensor` 前向射流为物理信息神经网络（PINN）干净地计算一阶与二阶偏导数（梯度、拉普拉斯算子）。
- **`SpectralConv2d`**、**`Fno2dBlock`**（`crates/synop-nn/src/scientific.rs`）：分辨率无关的二维傅里叶神经算子层，执行 2D FFT、复数模态截断线性权重乘法（在正负共轭频率角上采用 `Complex64`）、逆 2D FFT 以及局部 $1 \times 1$ 残差通道混合。
- **`TttLinearBlock`**（`crates/synop-nn/src/scientific.rs`）：线性复杂度测试时训练（Test-Time Training）序列层，在小批分块上执行内环自监督快权重更新并经由 LayerNorm 输出投影。
- **关于 KAN 的架构定位**：SynOP 未内置独立的 `KanLayer` B 样条激活结构体；连续函数与算子逼近能力由频谱全局算子（`Fno2dBlock`）、连续深度动力学（`NeuralOdeAdjoint`）、隐式不动点求解器（`ImplicitIftSolver`）以及前向射流 PDE 残差（`pinn_pde_derivatives`）原生覆盖。

---

### 7.4 保方差与 Haar 正交权重初始化

**论文引文**
- **X. Glorot & Y. Bengio (AISTATS 2010)**, *"Understanding the Difficulty of Training Deep Feedforward Neural Networks"*, *PMLR* 9:249–256.
- **K. He, X. Zhang, S. Ren & J. Sun (ICCV 2015)**, *"Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"*, `arXiv:1502.01852`.
- **A. M. Saxe, J. L. McClelland & S. Ganguli (ICLR 2014)**, *"Exact solutions to the nonlinear dynamics of learning in deep linear neural networks"*, `arXiv:1312.6120`.
- **F. Mezzadri (Notices of the AMS 2007)**, *"How to Generate Random Matrices from the Classical Compact Groups"*, `arXiv:math-ph/0609050`.

**核心数学公式**
- **Xavier / Glorot**：针对线性/tanh 层保持前向与反向方差一致：$\operatorname{Var}(W) = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}$。
- **Kaiming / He**：计入半波整流（ReLU/LeakyReLU 斜率 $a$）：$\operatorname{Var}(W) = \frac{2}{(1 + a^2)\text{fan}_{\text{mode}}}$。
- **Haar 均匀正交初始化（Saxe et al. 2014; Mezzadri 2007）**：对独立同分布高斯矩阵直接做朴素 QR 分解 $G = Q R$ 并**不能**得到 Haar 均匀分布的正交矩阵，因为 $R$ 的对角元符号未受约束。Mezzadri 符号修正 $Q_{\text{Haar}} = Q \cdot \operatorname{diag}(\operatorname{sign}(\operatorname{diag}(R)))$ 保证了 $O(n)$ 上的精确 Haar 测度，将所有初始奇异值严格置于 $\sigma_i = 1$（动力学等距）。

**逐对象源码拆解**
- **`xavier_uniform`**、**`xavier_normal`**、**`kaiming_uniform`**、**`kaiming_normal`**、**`trunc_normal`**、**`orthogonal`**、**`constant`**、**`zeros`**、**`ones`**（`crates/synop-nn/src/init.rs`）：由确定性 `PhiloxRng` 播种的纯 Rust 初始化器。`orthogonal` 执行 FP64 Householder QR 分解并施加 Mezzadri 对角符号修正（`diag(R) -> +1`）；`trunc_normal` 采用逆 CDF / 拒绝采样在 $[a, b]$ 内生成无尾部截断尖峰的样本。

---

## 第八部分：谱、梯度、范数与量化深度诊断

主要 crate：`crates/synop-inspect/src/`（`#![forbid(unsafe_code)]`，零外部依赖，严格只读遥测隔离）。

### 8.1 Jacobian 动力学等距、Hessian 谱、表征 CKA、SmoothQuant 与重尾经验谱密度（ESD）

**论文引文**
- **Z. Yao, A. Gholami, K. Keutzer & M. W. Mahoney (IEEE BigData 2020)**, *"PyHessian: Neural Networks Through the Lens of the Hessian"*, `arXiv:1912.07145`.
- **S. Kornblith, M. Norouzi, H. Lee & G. Hinton (ICML 2019)**, *"Similarity of Neural Network Representations Revisited"* (Linear CKA), `arXiv:1905.00414`.
- **C. H. Martin & M. W. Mahoney (JMLR 2021)**, *"Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning"*, `arXiv:1810.01075`.
- **G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth & S. Han (ICML 2023)**, *"SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models"*, `arXiv:2211.10438`.

**核心数学公式**
- **动力学等距与无矩阵子空间 SVD**：利用确定性 Rademacher Hutchinson 探针 $\mathbb{E}[\|J v\|_2^2] = \|J\|_F^2$ 评估 $\chi_1 = \frac{1}{m}\|J\|_F^2$，并通过对 $J^T J$ 执行正交化两遍 MGS 子空间迭代与 Rayleigh-Ritz 对称 Jacobi 特征分解求得前 $k$ 个最大奇异值 $\sigma_1, \dots, \sigma_k$。
- **Richardson 四阶有限差分**：消除 $O(h^2)$ 截断误差以实现高精度梯度校验：
$$
D_{\text{Rich}}^{(4)} f(x) = \frac{4 D_c(h/2) - D_c(h)}{3} = f'(x) + O(h^4).
$$
- **线性中心核对齐（Linear CKA，Kornblith et al. 2019）**：对正交变换与各向同性缩放保持不变的表征相似度：
$$
\operatorname{CKA}_{\text{lin}}(X, Y) = \frac{\|\tilde{Y}^T \tilde{X}\|_F^2}{\|\tilde{X}^T \tilde{X}\|_F \|\tilde{Y}^T \tilde{Y}\|_F}
$$
其中 $\tilde{X}, \tilde{Y}$ 为按列中心化的激活矩阵。
- **SmoothQuant 迁移缩放因子（Xiao et al. 2023）**：通过逐通道因子 $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$（$\alpha \in [0, 1]$）将激活量化难度迁移至权重，同时保持数学等价性 $Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$。
- **重尾自正则化（Martin & Mahoney 2021）**：相对于 Marchenko-Pastur 主体上界 $\lambda_+ = \sigma^2(1 + \sqrt{Q})^2$，对 $W^T W$ 的经验谱密度（ESD）拟合 Hill 幂律尾指数 $\hat{\alpha}$，识别欠训练（$\alpha > 4$）或过度相关（$\alpha < 2$）的网络层。

**逐对象源码拆解**
- **`JacobianLens`**、**`JacobianLensConfig`**、**`JacobianSpectrumReport`**、**`LayerIsometryRecord`**、**`DynamicalIsometryProfile`**、**`SensitivityMap`**（`crates/synop-inspect/src/jacobian_lens/`）：当 $\min(m, n) \le 32$ 时自动派发精确 Jacobian 物化（`exact_jacobian_from_jvp`、`exact_jacobian_from_vjp`、`exact_jacobian_from_fd` + 较小 Gram 矩阵上的循环 Jacobi SVD），对更大维度则切换至 `analyze_matrix_free`（Philox Rademacher Hutchinson $\|J\|_F^2$ + MGS2 子空间迭代 + Rayleigh-Ritz），跨层汇总累积对数增益以及梯度消失/爆炸/秩坍塌诊断。
- **`GradientChecker`**、**`GradCheckConfig`**、**`FiniteDiffMethod`**、**`GradCheckReport`**、**`AdjointCheckReport`**、**`HessianSymmetryReport`**、**`DeterminismCheckReport`**（`crates/synop-inspect/src/grad_checker/`）：对照 `Forward1st`、`Central2nd` 与 `Richardson4th` 有限差分验证解析 VJP/JVP 导数，检验伴随一致性 $\langle J v, u \rangle = \langle v, J^T u \rangle$、Hessian 对称性 $\langle u, H v \rangle = \langle v, H u \rangle$ 以及多次重复运行间的比特级确定性。
- **`NormChecker`**、**`NormCheckerConfig`**、**`TensorNormMetrics`**、**`LayerNormInput`**、**`LayerNormHealth`**、**`LayerFlowRatio`**、**`NormCheckReport`**（`crates/synop-inspect/src/norm_checker/`）：监控逐层 L1/L2/Linf/RMS 范数、相邻层间的激活/梯度流比率，以及死神经元与饱和标志。
- **`DiagnosticsSuite`**、**`DiagnosticsSnapshot`**、**`NormLayerSummary`**、**`JacobianLayerSummary`**、**`GradCheckSummary`**（`crates/synop-inspect/src/diagnostics/`）：统一快照聚合器，将范数健康度、Jacobian 谱与梯度校验摘要整合为单份结构化报告。
- **`HessianSpectrumProbe`**、**`HessianSpectrumReport`**（`crates/synop-inspect/src/ext/probes.rs`）：消费 `HvpLinearOperator` 的 PyHessian 风格无矩阵前 $k$ 个 Hessian 特征值（Lanczos/幂迭代）与 Hutchinson 迹估计器。
- **`ActivationDistributionProbe`**、**`ActivationStatsRecord`**、**`ChannelEqualizationPlan`**（`crates/synop-inspect/src/ext/probes.rs`）：追踪逐通道离群值峰度（kurtosis）/最大绝对值统计，并附带零通道保护地计算只读 SmoothQuant `ChannelEqualizationPlan` 缩放因子（`s_j`）。
- **`RepresentationSimilarityProbe`**（`crates/synop-inspect/src/ext/probes.rs`）：跨检查点、网络层或模型对计算 Linear CKA（Kornblith et al. 2019）与正交 Procrustes 对齐距离。
- **`QuantSensitivityForensics`**、**`LayerQuantMetrics`**、**`CustomQuantMetrics`**、**`QuantPathRecommendation`**、**`QuantRecommendationReport`**（`crates/synop-inspect/src/ext/quant_forensics.rs`）：$O(1)$ 内存 N-Shadow SQNR 评估器，在影子缓冲区中运行真实 `QuantBlockRegistry` 编解码器（全部 26 种内置 `QuantScheme`）及开放式 `CustomQuantRegistry` 树外编解码器，以 FP64 累加信号/噪声能量并即时释放影子缓冲，输出满足 `min_safe_sqnr_db` 阈值的向下混合精度建议（`QuantRecommendationReport`）。
- **`ParamGeometryConfig`**、**`ParamMatrixSpectralAnalyzer`**、**`ParamDistributionAnalyzer`**、**`ParamSnapshotDeltaAnalyzer`**（`crates/synop-inspect/src/param_grad.rs`）：采用 64 字节 `#[repr(C)]` 配置的参数几何分析器，计算 ESD 谱、Marchenko-Pastur 边界检验、Hill 幂律尾指数 $\hat{\alpha}$（Martin & Mahoney 2021）、参数直方图及检查点间余弦/L2 漂移。
- **`GradTap`**、**`GradConflictAnalyzer`**、**`GradScaleAndSnrAnalyzer`**、**`scan_non_finite`**（`crates/synop-inspect/src/param_grad.rs`）：多任务梯度余弦冲突检测器、梯度-权重更新比与信噪比（SNR）追踪器，以及无分支非有限值扫描器。
- **`ActiveSessionRegistry`**、**`ProbeSession`**、**`StepBoundaryMarker`**、**`OnlineWelfordState`**、**`WeightAuditor`**、**`WeightEditor`**（`crates/synop-inspect/src/`）：线程安全会话生命周期管理、数值稳定的 Chan-Welford 在线均值/方差状态机（`OnlineWelfordState`），以及只读 `WeightAuditor` 与显式启用 `WeightEditor` 之间的严格隔离。

---

## 第九部分：零 Pickle 模型 I/O 与中心辐射式（Hub-and-Spoke）转译器

主要 crate：`crates/synop-io/src/` 与 `crates/synop-translate/src/`（`#![forbid(unsafe_code)]`，零外部依赖）。

### 9.1 零拷贝 Safetensors v1、GGUF v3 与并行数据加载

**核心系统原理**
彻底消除 Python `pickle` 反序列化不仅移除了任意代码执行（ACE）攻击面，还允许操作系统虚拟内存机制（Unix 上的 `mmap` / Windows 上的 `MapViewOfFile`）将数 GB 乃至数十 GB 的模型文件以零堆拷贝方式直接映射进进程地址空间。文件头解析器在返回不可变张量视图之前，严格执行防整数溢出、防张量字节区间重叠与防未对齐偏移的边界校验。

**逐对象源码拆解**
- **`MmapFile`**（`crates/synop-io/src/mmap.rs`）：跨操作系统只读内存映射文件句柄，将系统调用严格委托给 `synop_hal::OsMmapFile`（POSIX 的 `mmap`/`munmap`，Windows 的 `CreateFileMappingW`/`MapViewOfFile`），确保无任何原始 OS FFI 泄漏到 `synop-hal` 之外。
- **`serialize_safetensors`**、**`serialize_safetensors_with_metadata`**、**`save_safetensors`**、**`deserialize_safetensors`**、**`load_safetensors`**、**`IoError`**、**`IoResult`**（`crates/synop-io/src/safetensors.rs`）：零依赖 Safetensors v1 编解码器，校验 8 字节小端 JSON 头长度、互不重叠的 `[start, end)` 数据切片、精确的元素数量与字节长度一致性，并完整保留 `__metadata__`。
- **`GgufFile`**、**`GgufWriter`**、**`GgufMetaValue`**、**`GgufTensorInfo`**、**`ggml_type_to_storage_format`**、**`ggml_tensor_byte_len`**（`crates/synop-io/src/gguf.rs`）：完整的 GGUF v3 二进制读写器，支持对齐张量载荷、强类型 KV 元数据（`GgufMetaValue`），并将 `GGML_TYPE_{F32,F16,BF16,Q4_0,Q8_0,Q4_K,Q5_K,Q6_K,IQ2_XXS}` 无缝映射至 `synop_dtype::StorageFormat`，以供 `QuantBlockRegistry` 直接解码。
- **`DataLoaderConfig`**、**`Dataset`**、**`MapDataset`**、**`VecDataset`**、**`ParallelDataLoader`**、**`SamplerKind`**（`crates/synop-io/src/`）：基于确定性 Philox 洗牌的并行数据加载管线，支持顺序、随机与分布式分片 `SamplerKind` 策略及有界预取队列。

---

### 9.2 中心辐射式模型 IR 与权重代数

**核心系统原理**
在 $D$ 个机器学习框架之间直接两两转译模型需要维护 $O(D^2)$ 个脆弱的 AST 转换器。SynOP 实现了规范化的**中心辐射式 IR（Hub-and-Spoke IR）**（`SynopCanonicalModel`），将复杂度降至 $O(D)$ 个方言前端/代码发射器，并搭配可证明可逆的张量布局与旋转位置编码**权重代数（Weight Algebra）**变换。

**逐对象源码拆解**
- **`SynopTranslationHub`**、**`HubTranslationReceipt`**、**`SynopCanonicalModel`**、**`FrameworkDialect`**（`crates/synop-translate/src/lib.rs` 与 `ir/types.rs`）：支持 7 种方言（`SynopRust`、`SynopPython`、`PyTorch`、`HuggingFace`、`JaxFlaxLinen`、`JaxFlaxNnx`、`JaxPure`）的中心枢纽，通过 `transpile`、`transpile_hf_config` 与 `weave_all` 生成经认证的 `HubTranslationReceipt` 交付包。
- **`CanonicalDType`**、**`TensorLayout`**、**`ParamRole`**、**`ParamSpec`**、**`LayerKind`**（`crates/synop-translate/src/ir/types.rs`）：框架无关的规范 IR，精确刻画张量布局（`RowMajor`、`OutIn`、`InOut`、`Oihw`、`Hwio`、`Nchw`、`Nhwc`）、语义参数角色与层拓扑结构。
- **`DialectVerifier`**、**`VerificationReport`**、**`CodeEmitter`**、**`EmittedArtifact`**、**`HfIngest`**、**`ingest_hf_config_json`**、**`HubOracle`**、**`EquivalenceVerifier`**、**`certify_model_hub`**、**`RewriteRegistry`**（`crates/synop-translate/src/`）：端到端覆盖 HuggingFace `config.json` 摄取（`HfIngest`）、规范图重写（`RewriteRegistry`）、方言代码发射（`CodeEmitter`）以及往返数值/结构等价性认证（`HubOracle`、`EquivalenceVerifier`、`certify_model_hub`）。
- **`WeightTranslator`**、**`WeightRemapPlan`**、**`WeightRemapEntry`**、**`WeightTransform`**、**`build_remap_plan`**、**`apply_remap_plan`**、**`transpose_2d_f32`**、**`transpose_oihw_to_hwio_f32`**、**`transpose_hwio_to_oihw_f32`**、**`split_fused_qkv_f32`**、**`fuse_qkv_f32`**、**`rope_interleaved_to_half_f32`**、**`rope_half_to_interleaved_f32`**（`crates/synop-translate/src/weights/algebra.rs`）：精确双向权重变换代数，在 PyTorch（`OutIn` / `Oihw`）与 Flax/JAX（`InOut` / `Hwio`）、融合与拆分 QKV 投影以及交错式与半旋转（rotate-half）RoPE 权重置换之间实现零精度损失转换。

---

## 第十部分：原生 CUTLASS 3.x CuTe/EVT 代数与 SubCubic-LLM Strassen–Winograd 执行引擎

主要 crate：`crates/synop-compute/src/{cute.rs, evt.rs, subcubic.rs, kernels/subcubic_cuda.rs, kernels/shaders/subcubic_sw.cu}`、`crates/synop-dist/src/subcubic_comm.rs` 与 `crates/synop-serve/src/exec/subcubic_kv.rs`。配套概念指南：[原生 CUTLASS 3.x 引擎（CuTe + PVT/EVT）与 SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)。

### 10.1 CuTe 布局代数、对合 SMEM Swizzle 与可组合 PVT/EVT 访问者树

**论文与规范引文**
- **Z. Chen, A. Kerr, R. Cai, J. Kosaian, H. Wu, Y. Ding & Y. Xie (NVIDIA / UCSB, 2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` (Distinguished Artifact Award).
- **NVIDIA CUTLASS 3.x Architecture Documentation**, *"CUTLASS 3.x: Orthogonal, Reusable, and Composable Abstractions for GEMM Kernel Design (CuTe Layout Algebra & Collective Mainloop)"*.

**核心数学公式**
CuTe 层级化布局 $L = (S, D)$ 通过内积 $\phi_L(c) = \sum_i c_i d_i$ 将多维坐标 $c = (c_0, \dots, c_{r-1})$ 映射至线性偏移量，并在模式合并（coalescence）、正交补（complementation）、布局复合 $(A \circ B)(c) = A(B(c))$ 与逻辑分块 $A \oslash B = A \circ (B, B^*)$ 下封闭。无 bank 冲突的共享内存暂存施加按位异或（bit-XOR）swizzle 原子变换：
$$
\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right), \quad S \ge B \implies \mathrm{Swizzle}^2 = \mathrm{Id}.
$$
将序幕预处理（PVT）与尾声后处理（EVT）融合后，在写回 HBM 之前直接于寄存器内完成 $Y = \mathcal{E}(\mathrm{GEMM}(\mathcal{P}_A(A), B), \{\mathrm{Aux}_k\})$ 的求值，彻底消除中间显存往返。

**逐对象源码拆解（`cute.rs` 与 `evt.rs`）**
- **`QuadrantId`**（`crates/synop-compute/src/cute.rs`）：`#[repr(u8)]` 象限标签（`Q00 = 0`、`Q01 = 1`、`Q10 = 2`、`Q11 = 3`），用于索引 $2\times 2$ 分块划分。
- **`CuteQuadrantSlice`**（`crates/synop-compute/src/cute.rs`）：父矩阵 `[parent_rows, parent_cols]` 单个象限的零拷贝逻辑视图，包含 `row_offset`、`col_offset`、`padded_rows`、`padded_cols`、`CuteLayout`、`base_offset()`、`parent_offset(local_r, local_c)` 以及奇数维度填充守卫 `needs_padding()`。
- **`CuteLayout`**（`crates/synop-compute/src/cute.rs`）：层级化 `(shape, stride)` 坐标代数，支持 `row_major`、`col_major`、`rank`、`size`、`cosize`、`is_contiguous`、`coord_to_offset`、`linear_to_coord`、`linear_to_offset`、`coalesce`、`complement`、`composition`、`logical_divide` 与 `quadrant_views_2x2`。
- **`quadrant_views_2x2`**（`crates/synop-compute/src/cute.rs`）：为任意非空二维形状构造 `[CuteQuadrantSlice; 4]` $2\times 2$ 逻辑划分。
- **`SwizzleAtom`**（`crates/synop-compute/src/cute.rs`）：参数化 `(b_bits, m_base, s_shift)` 异或 swizzle，强制精确对合性（`s_shift >= b_bits`），内置无 bank 冲突预设 `identity()`、`smem_bank_conflict_free_f16()`（`<3,3,3>`）、`smem_bank_conflict_free_fp8()`（`<3,4,3>`）、`smem_bank_conflict_free_f32()`（`<3,2,3>`）与 `apply(offset)`。
- **`TiledMmaAtom`**（`crates/synop-compute/src/cute.rs`）：面向特定硬件架构的 MMA 分块描述符，涵盖 `Sm80Mma16x8x16F16`、`Sm89Fp8Mma16x8x32`、`Sm90Wgmma64x128x16`、`Sm100Tcgen05Mma128x256`、`Sm120BlockScaledFp4Mma` 与 `CpuAvx2Fma8x8`（`tile_mnk()`、`for_gpu_profile(GpuArchProfile)`）。
- **`MainloopSchedule`**（`crates/synop-compute/src/cute.rs`）：集合主循环流水线选择器（`MultiStageCpAsync`、`WarpSpecializedTmaWgmma`、`Tcgen05Tmem`、`BlockScaledMma`、`CpuTiled`），支持可选专用通信 warp（`for_gpu_profile`、`default_swizzle`）。
- **`MAX_EVT_DEPTH`**（`crates/synop-compute/src/evt.rs`）：编译期深度上限（`32`），防止病态访问者树递归。
- **`PrologueVisitor`**（`crates/synop-compute/src/evt.rs`）：可组合 PVT 输入变换（`Identity`、`RowColPermute`、`ScaleAndBias`、`DequantFp8E4m3ToBf16`、`SubCubicInputSumPrep { linear_weights: [i8; 4] }`），提供 `is_identity()` 与 `validate_and_output_shape(m, k)`。
- **`EpilogueNode`**（`crates/synop-compute/src/evt.rs`）：代数 EVT 抽象语法树（`AccumLoad`、`AuxLoad`、`RowBiasBroadcast`、`ScalarConst`、`Add`、`Sub`、`Mul`、`LinearComb`、`Relu`、`Gelu`、`Silu`、`SwiGluInterleaved`、`QuantizeFp8E4m3`、`RoundBf16`），配备符合人体工程学的树构造器。
- **`EvtPlan`**（`crates/synop-compute/src/evt.rs`）：经校验的 PVT+EVT 执行计划，暴露 `depth`、`has_swiglu_interleaved`、`required_aux_slots`、`eliminated_hbm_roundtrips` 以及 CUDA 代码发射器 `emit_cuda_epilogue_expr`。
- **`evt_matmul`**（`crates/synop-compute/src/evt.rs`）：统一 CPU + CUDA NVRTC（`synop_evt_tiled_gemm_f32`）融合 GEMM，执行任意经校验的 `PrologueVisitor` 与 `EpilogueNode` 访问者树。

---

### 10.2 Strassen–Winograd 代数、离群值均衡低精度置换与 SwiGLU 融合

**论文引文**
- **V. Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
- **S. Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
- **A. Jangda (Microsoft Research, 2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
- **A. Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**核心数学公式**
Winograd 的 15 次加法变体将 $2\times 2$ 分块乘法从 8 次子 GEMM 缩减至 7 次（渐近复杂度 $O(n^{\log_2 7}) \approx O(n^{2.807})$；Level 1 为 $7/8 = 0.875\times$ FLOPs，Level 2 为 $49/64 = 0.765625\times$ FLOPs）：
$$
S_0 = A_{10} + A_{11},\; S_1 = S_0 - A_{00},\; S_2 = A_{00} - A_{10},\; S_3 = A_{01} - S_1, \quad T_0 = B_{01} - B_{00},\; T_1 = B_{11} - T_0,\; T_2 = B_{11} - B_{01},\; T_3 = B_{10} - T_1
$$
$$
M_0 = A_{00}B_{00},\; M_1 = A_{01}B_{10},\; M_2 = S_0 T_0,\; M_3 = S_1 T_1,\; M_4 = S_2 T_2,\; M_5 = S_3 B_{11},\; M_6 = A_{11} T_3
$$
$$
U_1 = M_0 + M_3,\; U_2 = U_1 + M_4,\; U_3 = U_1 + M_2,\quad C_{00} = M_0 + M_1,\; C_{01} = U_3 + M_5,\; C_{10} = U_2 + M_6,\; C_{11} = U_2 + M_2.
$$
为消除 BF16/FP8/FP4 下 LLM 离群通道放大效应，正交置换矩阵满足 $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$，同时在象限间对称配对高能量通道。将输入和（$\mathcal{K}_1$）与 EVT 输出和（$6\times\mathcal{K}_4$）以及列交错 SwiGLU $W_{\text{interleaved}} = [\dots, w_{\text{up}, j}, w_{\text{gate}, j}, \dots]$ 融合后，可彻底消除中间 HBM 流量。

**逐对象源码拆解（`subcubic.rs` 与 `kernels/shaders/subcubic_sw.cu`）**
- **`SubCubicRecursion`**（`crates/synop-compute/src/subcubic.rs`）：精确递归深度选择器（`Cubic` = 1 次子 GEMM / $1.0\times$、`SwLevel1` = 7 次子 GEMM / $0.875\times$ / `1×K1 + 6×K4`、`SwLevel2` = 49 次子 GEMM / $0.765625\times$ / `8×K1 + 48×K4`）。
- **`SubCubicPrecisionMode`**（`crates/synop-compute/src/subcubic.rs`）：精度与误差控制策略（`Fp32`、`Bf16`、`Fp8E4m3Bf16Out`、`Fp4E2m1Bf16Out`），其 `preserves_bf16_output()` 保证在 FP8/FP4 子 GEMM 下输出和仍以 BF16 累加保真。
- **`SubCubicConfig`**（`crates/synop-compute/src/subcubic.rs`）：执行配置（`recursion`、`precision`、`enable_permutation`、`cubic_cutoff_min_dim`、`sw2_min_dim`、`seed`），提供预设 `sw1_f32`、`sw2_f32`、`sw1_bf16`、`sw1_fp8_bf16_out` 与 `sw1_fp4_bf16_out`。
- **`SubCubicPlan`**（`crates/synop-compute/src/subcubic.rs`）：确定性执行计划（`select`、`select_for_profile`），暴露 `theoretical_flop_ratio`、`sub_gemm_count`、`k1_count`、`k4_count`、`mainloop_schedule`、`precision` 与 `enable_permutation`。
- **`SubCubicPermutationPlan`**（`crates/synop-compute/src/subcubic.rs`）：前向/逆向行、$K$ 与列置换（`identity`、`build_balanced` 及成对保持的 SwiGLU 均衡置换），均衡各象限动态范围以维持低精度数值稳定性。
- **`PrecomputedWeightInputSums`**（`crates/synop-compute/src/subcubic.rs`）：缓存的 Winograd 权重操作数 `(b00, b10, b11, t0, t1, t2, t3)` 及存储的 `k_perm`/`col_perm`/`inv_col_perm`（`precompute`、`memory_bytes`），彻底消除运行时的权重侧加法开销。
- **`subcubic_matmul`**、**`subcubic_matmul_with_cached_weights`**、**`pack_swiglu_interleaved_weights`**、**`subcubic_matmul_swiglu_fused`**（`crates/synop-compute/src/subcubic.rs`）：端到端 CPU + NVRTC CUDA（`synop_subcubic_k1_input_sums_f32`、`synop_subcubic_w_input_sums_f32`、`synop_subcubic_k4_output_combine_evt_f32`）Strassen–Winograd GEMM 与列交错融合 SwiGLU 内核。

---

### 10.3 SubCubic-LLM TP 通信重叠与四状态 KV↔$I^W$ 二分内存控制器

**论文引文**
- **A. Jangda (2026)**, **SubCubic-LLM**, `arXiv:2612.40290` (Sections 5–6: Quadrant Dependency Interleaving & Dynamic KV/$I^W$ Memory Co-Management).

**逐对象源码拆解（`synop-dist::subcubic_comm` 与 `synop-serve::exec::subcubic_kv`）**
- **`SwSubProductId`**、**`SwOutputQuadrant`**、**`SwOutputDependencyGraph`**（`crates/synop-dist/src/subcubic_comm.rs`）：位掩码依赖 DAG（`M0..M6` -> `C00:{M0,M1}`、`C01:{M0,M2,M3,M5}`、`C11:{M0,M2,M3,M4}`、`C10:{M0,M2,M3,M4,M6}`），提供 `newly_ready_quadrants`、`validate_topological_order` 与 `validate_schedule`。
- **`TileOpStep`**、**`TileInterleaveStats`**、**`SubCubicTileInterleaver`**（`crates/synop-dist/src/subcubic_comm.rs`）：对照 `build_naive_schedule`（最大空闲间隙 `2` 个波次）与 `build_interleaved_schedule`（相邻双分块交错调度，在至多 2 个分块同时活跃的前提下将最大空闲波次间隙压缩至 `<= 1`）。
- **`CommWarpDescriptor`**、**`CommOverlapTelemetry`**、**`DispatchedQuadrantCollective`**、**`SubCubicCommQueue`**、**`AllRanksQuadrantTiles`**、**`subcubic_tp_allreduce_overlapped_all_ranks`**、**`subcubic_tp_allreduce_overlapped`**（`crates/synop-dist/src/subcubic_comm.rs`）：有界异步通信队列，将已就绪的输出象限派发至 `NcclCollectiveBackend`，与剩余子 GEMM 波次充分重叠。
- **`DEFAULT_SW1_FLOP_FACTOR`**、**`DEFAULT_SW2_FLOP_FACTOR`**、**`SubCubicKvIwState`**（`crates/synop-serve/src/exec/subcubic_kv.rs`）：严格遵循 `#![forbid(unsafe_code)]` 与 `INV-5`（零 Layer 6 导入）的精确 `#[repr(u8)]` 四状态动态内存有限状态机（`LowKtFullIw = 0`、`HighKtFullIw = 1`、`LargeKtPartialIw = 2`、`FreeKtPartialIw = 3`）。
- **`dyadic_eviction_order`**（`crates/synop-serve/src/exec/subcubic_kv.rs`）：BFS 二分中点置换（例如 `8 -> [4, 2, 6, 1, 3, 5, 7, 0]`），最大化被逐出至 CPU 的 $I^W$ 层组之间留驻 GPU 的层间距。
- **`SubCubicRooflineParams`**、**`CubicFallbackReason`**、**`IwStreamDescriptor`**、**`SubCubicExecutionChoice`**（`crates/synop-serve/src/exec/subcubic_kv.rs`）：确定性屋顶线估计器（`rtx_a6000_ada`、`h100_pcie_gen5`、`blackwell_b200`），精确决策 `SubCubicGpuCached`、`SubCubicCpuStreamed`（预填充阶段）或 `CubicFallback`（`BelowDimensionThreshold` / `StreamExceedsComputeDecodeCutoff` / `HostBufferUnavailable`）。
- **`SubCubicKvControllerConfig`**、**`LayerGroupResidence`**、**`EvictionReceipt`**、**`SubCubicControllerTelemetry`**、**`SubCubicWeightKvController`**（`crates/synop-serve/src/exec/subcubic_kv.rs`）：有状态 HBM 字节守恒控制器，耦合 `PagedKvPool` 内存压力（`on_kv_pool_pressure`、`on_kv_pool_freed`）、二分逐出（`evict_next_group`）、逆二分恢复（`restore_next_group`）、逐层执行规划（`plan_layer_execution`）以及有界 64 条状态迁移历史。

---

## 完整经验证参考文献目录

| # | 作者与年份 | 论文标题 | 会议 / 标识符 | 主要 SynOP Crate 与实现对象 |
|---:|---|---|---|---|
| 1 | Rouhani et al. (2023) | *Microscaling Data Formats for Deep Learning* | `arXiv:2310.10537` (OCP MX v1.0) | `synop-dtype`: `Mxfp4Codec`, `Mxfp6E2M3Codec`, `Mxfp6E3M2Codec`, `Mxfp8E4M3Codec`, `Mxfp8E5M2Codec`, `F8E8M0FNU` |
| 2 | Micikevicius et al. (2022) | *FP8 Formats for Deep Learning* | `arXiv:2209.05433` | `synop-dtype`: `Fp8Codec`, `F8E4M3FN`, `F8E5M2`, `swar_has_nan_u64` |
| 3 | Dettmers et al. (2023) | *QLoRA: Efficient Finetuning of Quantized LLMs* | NeurIPS 2023, `arXiv:2305.14314` | `synop-dtype`: `Nf4DoubleQuantCodec`, `BnbFp4Codec` |
| 4 | Xiao et al. (2023) | *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models* | ICML 2023, `arXiv:2211.10438` | `synop-inspect`: `ActivationDistributionProbe`, `ChannelEqualizationPlan` |
| 5 | Lin et al. (2024) | *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration* | MLSys 2024, `arXiv:2306.00978` | `synop-dtype`: `AwqInt4Codec` |
| 6 | Frantar et al. (2023) | *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* | ICLR 2023, `arXiv:2210.17323` | `synop-dtype`: `GptqInt4Codec` |
| 7 | Ma et al. (2024) | *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits* | `arXiv:2402.17764` | `synop-dtype`: `BitNet158Codec` |
| 8 | Badri & Shaji (2023) | *Half-Quadratic Quantization of Large Machine Learning Models* | Mobius Labs Technical Report | `synop-dtype`: `HqqInt4Codec`, `HqqInt2Codec` |
| 9 | Zandieh, Daliri & Han (2025) | *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead* | AAAI 2025, `arXiv:2406.03482` | `synop-dtype`: `qjl_sketch_residual_into`, `qjl_residual_inner_product` |
| 10 | Zandieh, Daliri, Hadian & Mirrokni (2025) | *TurboQuant: Online Vector Quantization with Near-Optimal Distortion Rate* | `arXiv:2504.19874` | `synop-dtype`: `TurboQuantCodec`, `TurboQuantVector`, `rht_forward_inplace` |
| 11 | Salmon, Moraes, Dror & Shaw (2011) | *Parallel Random Numbers: As Easy as 1, 2, 3* | SC11 (Best Paper) | `synop-dtype`: `Philox4x32`, `PhiloxKey`, `PhiloxRng`, `RngDomain` |
| 12 | Lemire (2019) | *Fast Random Integer Generation in an Interval* | ACM TOMACS 2019, `arXiv:1805.10941` | `synop-dtype`: `PhiloxRng` 有界整数采样 |
| 13 | Smith (1962) | *Algorithm 116: Complex division* | CACM 5(8):435 | `synop-dtype`: `ComplexScalar`, `Complex64`, `Complex128`, `Complex256` |
| 14 | Duchi, Shalev-Shwartz, Singer & Chandra (2008) | *Efficient Projections onto the $\ell_1$-Ball for Learning in High Dimensions* | ICML 2008 | `synop-math`: `Manifold::Simplex` 投影 |
| 15 | Halko, Martinsson & Tropp (2011) | *Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions* | SIAM Review 53(2), `arXiv:0909.4061` | `synop-tensor`: `RandomizedSpectralEngine::randomized_svd` |
| 16 | Higham (2005) | *The Scaling and Squaring Method for the Matrix Exponential Revisited* | SIAM J. Matrix Anal. Appl. 26(4) | `synop-tensor`: `ExactDecompositionEngine::matrix_exp` |
| 17 | Saad & Schultz (1986) | *GMRES: A Generalized Minimal Residual Algorithm for Solving Nonsymmetric Linear Systems* | SIAM J. Sci. Stat. Comput. 7(3) | `synop-tensor`: `KrylovIterativeSolver::solve_gmres` |
| 18 | Hestenes & Stiefel (1952) | *Methods of Conjugate Gradients for Solving Linear Systems* | J. Res. Nat. Bur. Standards 49(6) | `synop-tensor`: `KrylovIterativeSolver::solve_cg`, `solve_pcg` |
| 19 | Lanczos (1950) | *An Iteration Method for the Solution of the Eigenvalue Problem of Linear Differential and Integral Operators* | J. Res. Nat. Bur. Standards 45(4) | `synop-tensor`: `KrylovIterativeSolver::solve_minres` |
| 20 | Hutchinson (1990) | *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines* | Commun. Stat. Simul. Comput. 19(2) | `synop-tensor` 与 `synop-inspect`: `hutchinson_trace`, `JacobianLens` |
| 21 | Chen, Xu, Zhang & Guestrin (2016) | *Training Deep Nets with Sublinear Memory Cost* | `arXiv:1604.06174` | `synop-graph`: `IrNode::remat_epoch`, `TracedTensor::checkpoint`, `cse_pass` |
| 22 | Loshchilov & Hutter (2019) | *Decoupled Weight Decay Regularization* | ICLR 2019, `arXiv:1711.05101` | `synop-math`: `AdamW` |
| 23 | Jordan et al. (2024); Liu et al. (2025) | *Muon is Scalable for LLM Training* | `arXiv:2502.16982` | `synop-math`: `Muon`, `muon_newton_schulz_5` |
| 24 | Chen et al. (2023) | *Symbolic Discovery of Optimization Algorithms* (Lion) | NeurIPS 2023, `arXiv:2302.06675` | `synop-math`: `Lion` |
| 25 | Shazeer & Stern (2018) | *Adafactor: Adaptive Learning Rates with Sublinear Memory Cost* | ICML 2018, `arXiv:1804.04235` | `synop-math`: `Adafactor` |
| 26 | Liu & Nocedal (1989) | *On the limited memory BFGS method for large scale optimization* | Mathematical Programming 45 | `synop-math`: `Lbfgs` |
| 27 | Foret, Kleiner, Mobahi & Neyshabur (2021) | *Sharpness-Aware Minimization for Efficiently Improving Generalization* | ICLR 2021, `arXiv:2010.01412` | `synop-math`: `Sam` |
| 28 | Kwon, Kim, Park & Choi (2021) | *ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks* | ICML 2021, `arXiv:2102.11600` | `synop-math`: `Sam`（自适应缩放模式） |
| 29 | Ren et al. (2021) | *ZeRO-Offload: Democratizing Billion-Scale Model Training* | USENIX ATC 2021, `arXiv:2101.06840` | `synop-math` 与 `synop-dist`: `AsyncGradOffloader`, `CpuOffloadPolicy` |
| 30 | Gupta, Koren & Singer (2018) | *Shampoo: Preconditioned Stochastic Tensor Optimization* | ICML 2018, `arXiv:1802.09568` | 定位参考（`Muon` / `Lbfgs`） |
| 31 | Vyas et al. (2025) | *SOAP: Improving and Stabilizing Shampoo using Adam* | ICLR 2025, `arXiv:2409.11321` | 定位参考（`Muon` / `AdamW`） |
| 32 | Defazio et al. (2024) | *The Road Less Scheduled* (Schedule-Free) | NeurIPS 2024, `arXiv:2405.15682` | 定位参考（`LrScheduler` / `ReduceLROnPlateau`） |
| 33 | Rajbhandari, Rasley, Ruwase & He (2020) | *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models* | SC20, `arXiv:1910.02054` | `synop-dist`: `FsdpShardedParam`, `ReshardAfterForwardPolicy` |
| 34 | Zhao et al. (2023) | *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* | PVLDB 16(12), `arXiv:2304.11277` | `synop-dist`: `fully_shard`, `FullyShardedModel`, `DeviceMesh`, `DTensor` |
| 35 | Shoeybi et al. (2019) | *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* | `arXiv:1909.08053` | `synop-dist`: `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` |
| 36 | Narayanan et al. (2021) | *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* | SC21, `arXiv:2104.04473` | `synop-dist`: `PipelineSchedule1F1B`, `Interleaved1F1BSchedule` |
| 37 | Liu, Zaharia & Abbeel (2024) | *Ring Attention with Blockwise Transformers for Near-Infinite Context* | ICLR 2024, `arXiv:2310.01889` | `synop-dist`: `RingAttentionCp`, `ZigZagRingAttentionCp` |
| 38 | Jacobs et al. (2023) | *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models* | `arXiv:2309.14509` | `synop-dist`: `UlyssesAllToAllCp` |
| 39 | Fang & Zhao (2024) | *USP: A Unified Sequence Parallelism Approach for Long Context Generative AI* | `arXiv:2405.07719` | `synop-dist`: `HybridUlyssesRingCp` |
| 40 | Qi, Wan, Huang & Lin (2024) | *Zero Bubble Pipeline Parallelism* | ICLR 2024, `arXiv:2401.10241` | `synop-dist`: `ZeroBubblePpSchedule`, `ZeroBubbleVariant` |
| 41 | DeepSeek-AI (2024) | *DeepSeek-V3 Technical Report* (DualPipe) | `arXiv:2412.19437` | `synop-dist`: `DualPipeSchedule`, `DpAttnEpFfnRouter` |
| 42 | Kipf & Welling (2017) | *Semi-Supervised Classification with Graph Convolutional Networks* | ICLR 2017, `arXiv:1609.02907` | `synop-nn`: `GcnConv` |
| 43 | Veličković et al. (2018) | *Graph Attention Networks* | ICLR 2018, `arXiv:1710.10903` | `synop-nn`: `GatV2Conv`（超集动态注意力） |
| 44 | Brody, Alon & Yahav (2022) | *How Attentive are Graph Attention Networks?* (GATv2) | ICLR 2022, `arXiv:2105.14491` | `synop-nn`: `GatV2Conv` |
| 45 | Hamilton, Ying & Leskovec (2017) | *Inductive Representation Learning on Large Graphs* (GraphSAGE) | NeurIPS 2017, `arXiv:1706.02216` | `synop-nn`: `GraphSageConv` |
| 46 | Xu, Hu, Leskovec & Jegelka (2019) | *How Powerful are Graph Neural Networks?* (GIN) | ICLR 2019, `arXiv:1810.00826` | `synop-nn`: `GinConv` |
| 47 | Gilmer et al. (2017) | *Neural Message Passing for Quantum Chemistry* (MPNN) | ICML 2017, `arXiv:1704.01212` | `synop-nn`: `MpnnEdgeConv` |
| 48 | Schlichtkrull et al. (2018) | *Modeling Relational Data with Graph Convolutional Networks* (R-GCN) | ESWC 2018, `arXiv:1703.06103` | `synop-nn`: `RGcnConv` |
| 49 | Rampášek et al. (2022) | *Recipe for a General, Powerful, Scalable Graph Transformer* (GraphGPS) | NeurIPS 2022, `arXiv:2205.12454` | `synop-nn`: `GraphTransformerGpsBlock` |
| 50 | Neftci, Mostafa & Zenke (2019) | *Surrogate Gradient Learning in Spiking Neural Networks* | IEEE SPM 2019, `arXiv:1901.09948` | `synop-dtype` 与 `synop-nn`: `SurrogateKind`, `SurrogateEvaluator` |
| 51 | Fang et al. (2021) | *Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks* (PLIF) | ICCV 2021, `arXiv:2007.05785` | `synop-nn`: `PlifNeuron` |
| 52 | Bellec et al. (2018) | *Long short-term memory and learning-to-learn in networks of spiking neurons* (LSNN) | NeurIPS 2018, `arXiv:1803.09574` | `synop-nn`: `AlifNeuron` |
| 53 | Bellec et al. (2020) | *A solution to the learning dilemma for recurrent networks of spiking neurons* (e-prop) | Nature Communications 11:3625 | `synop-nn`: `EpropLinear` |
| 54 | Izhikevich (2003) | *Simple Model of Spiking Neurons* | IEEE Trans. Neural Networks 14(6) | `synop-nn`: `IzhikevichNeuron` |
| 55 | Brette & Gerstner (2005) | *Adaptive Exponential Integrate-and-Fire Model as an Effective Description of Neuronal Activity* | J. Neurophysiology 94(5) | `synop-nn`: `AelifNeuron`, `AelifSpikingBlock` |
| 56 | Zhou et al. (2023) | *Spikformer: When Spiking Neural Network Meets Transformer* | ICLR 2023, `arXiv:2209.15425` | `synop-nn`: `SpikformerBlock`, `SpikformerConfig` |
| 57 | Chen, Rubanova, Bettencourt & Duvenaud (2018) | *Neural Ordinary Differential Equations* | NeurIPS 2018, `arXiv:1806.07366` | `synop-math`: `NeuralOdeAdjoint` |
| 58 | Bai, Kolter & Koltun (2019) | *Deep Equilibrium Models* | NeurIPS 2019, `arXiv:1909.01377` | `synop-math`: `ImplicitIftSolver` |
| 59 | Li et al. (2021) | *Fourier Neural Operator for Parametric Partial Differential Equations* | ICLR 2021, `arXiv:2010.08895` | `synop-nn`: `SpectralConv2d`, `Fno2dBlock` |
| 60 | Raissi, Perdikaris & Karniadakis (2019) | *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear PDEs* | J. Comput. Phys. 378 | `synop-math`: `pinn_pde_derivatives` |
| 61 | Sun et al. (2024) | *Learning to (Learn at Test Time): RNNs with Expressive Hidden States* (TTT) | ICML 2025, `arXiv:2407.04620` | `synop-nn`: `TttLinearBlock` |
| 62 | Liu et al. (2025) | *KAN: Kolmogorov-Arnold Networks* | ICLR 2025, `arXiv:2404.19756` | 定位参考（`Fno2dBlock` / `NeuralOdeAdjoint` / `pinn_pde_derivatives`） |
| 63 | Glorot & Bengio (2010) | *Understanding the Difficulty of Training Deep Feedforward Neural Networks* | AISTATS 2010 (PMLR 9) | `synop-nn`: `xavier_uniform`, `xavier_normal` |
| 64 | He, Zhang, Ren & Sun (2015) | *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification* | ICCV 2015, `arXiv:1502.01852` | `synop-nn`: `kaiming_uniform`, `kaiming_normal` |
| 65 | Saxe, McClelland & Ganguli (2014) | *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks* | ICLR 2014, `arXiv:1312.6120` | `synop-nn` 与 `synop-inspect`: `orthogonal`, `DynamicalIsometryProfile` |
| 66 | Mezzadri (2007) | *How to Generate Random Matrices from the Classical Compact Groups* | Notices of the AMS, `arXiv:math-ph/0609050` | `synop-nn`: `orthogonal`（Haar 符号修正） |
| 67 | Yao, Gholami, Keutzer & Mahoney (2020) | *PyHessian: Neural Networks Through the Lens of the Hessian* | IEEE BigData 2020, `arXiv:1912.07145` | `synop-inspect`: `HessianSpectrumProbe`, `HessianSpectrumReport` |
| 68 | Kornblith, Norouzi, Lee & Hinton (2019) | *Similarity of Neural Network Representations Revisited* | ICML 2019, `arXiv:1905.00414` | `synop-inspect`: `RepresentationSimilarityProbe`（Linear CKA） |
| 69 | Martin & Mahoney (2021) | *Implicit Self-Regularization in Deep Neural Networks: Evidence from Random Matrix Theory and Implications for Learning* | JMLR 22(165), `arXiv:1810.01075` | `synop-inspect`: `ParamMatrixSpectralAnalyzer`（ESD / Hill $\hat{\alpha}$） |
| 70 | Strassen (1969) | *Gaussian Elimination is not Optimal* | Numerische Mathematik 13(4):354–356 | `synop-compute`: `SubCubicRecursion`, `subcubic_matmul` |
| 71 | Winograd (1971) | *On Multiplication of 2×2 Matrices* | Linear Algebra and its Applications 4(4):381–388 | `synop-compute`: 8 输入 / 7 乘积 / 7 输出 `subcubic.rs` 与 `subcubic_sw.cu` |
| 72 | Chen, Kerr, Cai, Kosaian, Wu, Ding & Xie (2024) | *EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree* (+ NVIDIA CUTLASS 3.x CuTe) | ASPLOS '24, DOI `10.1145/3620666.3651369` | `synop-compute`: `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul` |
| 73 | Jangda (2026) | *SubCuber: Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels* | PACMPL / PLDI 2026 | `synop-compute`: `SubCubicPlan`, `subcubic_sw.cu`（$\mathcal{K}_1 + 6\times\mathcal{K}_4$ 融合） |
| 74 | Jangda (2026) | *SubCubic-LLM: Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms* | `arXiv:2612.40290` | `synop-compute`, `synop-dist`, `synop-serve`: `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul_swiglu_fused`, `SwOutputDependencyGraph`, `SubCubicTileInterleaver`, `SubCubicCommQueue`, `SubCubicWeightKvController`, `dyadic_eviction_order` |
