# SynOP 研究论文与实现对象百科全书 — 总目录

:::tldr
- **去重研究文献库** | **316 篇经验证的独立研究论文与官方技术规范**（`283` 个独立 arXiv 标识符 + `33` 篇非 arXiv 同行评审论文及官方硬件/实验室发布），横跨 **6 卷百科全书** 共计 **365 次分卷引用**（含覆盖 `47` 篇多领域奠基性著作的 `49` 处跨卷关联）。
- **经验证的代码库锚定** | 将原始文献逐字映射至 **2,092 个独立活跃 Rust 符号**（`1,079` 个具体 `struct` / `enum` / `trait` / `type` 定义 + `1,013` 个经验证的 `fn` / `const` 内核与辅助函数），覆盖全部 **22 个无环 SynOP 工作区 crate**、**1,863 个纯 C99 FFI 符号**、**195 个固定布局 POD**、**31 个活跃后训练与 RL 训练器**、**7 种零依赖宿主语言**，以及受 `INV-5` 严格隔离的外部 **`SynOP-Serve`**。
- **架构可追溯性** | 与 **413 份 PlantUML 源码规范 / 414 张渲染 UML 图表**（从 `01-architecture` 至 `06-class`，含覆盖 `2,012` 个具体类型的 `219` 个原子类视图）及配套概念指南一一对应。
:::

---

## 1. 研究文献到系统架构的谱系图谱

这六卷百科全书勾勒出一条完整贯通的纵向链路：从原始数学与系统研究文献出发，贯穿 SynOP 零外部依赖的 Rust 核心基座（`Foundation` → `L0`–`L6`），经由 7 语言原生绑定层（`Interop`）向外延伸，并跨越严格的 `INV-5` 边界对接外部模型推理服务引擎。

```mermaid
flowchart TD
    subgraph LIT["经验证的研究文献库（316 篇独立论文与规范 / 365 次分卷引用）"]
        V1["第 1 卷：注意力、KV 与序列混合<br/>66 篇论文 | FA1-4, MLA, NSA, Sage, TurboQuant, Mamba-2, DeltaNet, MoE"]:::copper
        V2["第 2 卷：循环模型、Mobius 与投机解码<br/>35 篇论文 | CUDA L2, ACT, Dory 2.0, Intern-S2-Mobius, MDLM, DLoop, CDB"]:::copper
        V3["第 3 卷：扩散、流匹配、视频与世界模型<br/>65 篇论文 | MeanFlow, SCFM, TeaCache, FramePack, CausVid, ViR, V-JEPA 2"]:::copper
        V4["第 4 卷：语音、音频与物理 AI VLA<br/>59 篇论文 | Conformer, Parakeet-TDT, Moonshine, Moshi, FAST, RTC, FQL"]:::copper
        V5["第 5 卷：通用 RL、对齐、蒸馏与 RLCD<br/>66 篇论文 | 31 个训练器：SFT, DPO, OPD, GRPO, CascadeRL, ReinFlow, RLCD"]:::copper
        V6["第 6 卷：数值计算、CUTLASS 3.x、SubCubic-LLM 与多领域<br/>74 篇论文 | SoftFloat, MXFP4/NVFP4, CuTe/EVT, SubCubic-LLM, FSDP2, Muon, GNN, SNN, Inspect"]:::copper
    end

    subgraph SUB["SynOP 核心基座（Foundation + L0–L2，ZERO_EXT）"]
        FND["Foundation：synop-dtype 与 synop-opschema<br/>33 种 ScalarDTypes、26 种量化编解码器、Philox4x32、63 个 SSOT 算子"]:::slate
        L0["L0 synop-hal<br/>13 行 PAL、Parallel-CPU、CUDA L2 锁定、SM70-SM121、NCCL/RDMA"]:::teal
        L12["L1-L2 synop-compute, dist, graph, tensor, io<br/>FA1-4, CuTe/EVT, SubCubic-LLM, FP8/NVFP4, Radial/SVG2/Sage, TDT, FAST, FSDP2, SSA JIT"]:::teal
    end

    subgraph MOD["SynOP 神经网络、领域与服务层（L3–L6）"]
        L3["L3 synop-math, nn, vision, audio, 3d, inspect<br/>Looped-DiT, Mobius, DLoop, ViR/HiCo, TDT/Ergodic, 3DGS, JacobianLens"]:::teal
        L45["L4-L5 synop-model 与 synop-serve（INV-5 零训练依赖）<br/>LastLoop KV, SubCubic KV-Iw FSM, CDB/LoopFold, FramePack, DvD, UnifiedASR, 200Hz RTC, Decision"]:::copper
        L6["L6 synop-framework（严格四路后训练分区）<br/>31 个活跃训练器：1 SFT + 4 对齐 + 11 蒸馏 + 15 RL + RLCD"]:::copper
    end

    subgraph OUT["多语言互操作与外部服务边界"]
        INT["Interop：synop-translate 与 synop-ffi<br/>中心枢纽转译器（7 目标） | 1,863 个 C99 符号、195 个 POD | 7 种语言"]:::safe
        SRV["外部 SynOP-Serve（INV-5 隔离）<br/>Dory 2.0, Mobius, 视频/ASR/VLA 与 237 模型服务目录"]:::warn
    end

    V1 --> L12
    V2 --> L0
    V2 --> L3
    V3 --> L3
    V4 --> L3
    V5 --> L6
    V6 --> FND
    V6 --> L12
    FND --> L0
    L0 --> L12
    L12 --> L3
    L3 --> L45
    L45 --> L6
    L6 --> INT
    L45 -.->|"仅限 INV-5 公开 API"| SRV
```

---

## 2. 可点击的六卷百科全书目录

每一卷均提供完整的论文引文（经验证的 arXiv 编号、DOI 或官方实验室/硬件技术链接）、精确数学公式、逐字核对的 Rust `struct`/`enum`/`trait`/`fn` 签名、crate/模块路径，以及训练（Training）与推理服务（Serving）的生命周期边界。

| 卷次 | 百科全书分卷 | 经验证论文数 | 经验证活跃 Rust 符号 | 核心范围与前沿研究支柱 | 主要 Crate 与边界 |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **第 1 卷** | [**注意力、序列混合、长上下文 KV 压缩与稀疏/量化计算**](papers-attention-kv-and-sequence-mixing.md) | **66** *（63 篇 arXiv + 3 篇非 arXiv）* | **250** 个主目录条目 *（395 个活跃符号）* | FlashAttention 1–4、Flash-Decoding、FlashInfer、FlexAttention；GQA/MLA/RoPE/YaRN/M-RoPE/ALiBi；MSA2/NSA/DSA/SageAttention/Radial/SVG2；PagedAttention、RadixAttention、StreamingLLM、SnapKV、FastKV、DuoAttention、Quest、QJL 与 TurboQuant；Linear Attn、Mamba 1–2、DeltaNet、GDN、DeltaProduct、RWKV-7、TTT 与 Titans；Hyper-Connections、mHC/Raon-mHC、AttnRes、Engram 与 H-Net；可组合 6-SPI MoE；空间几何与 AlphaFold2 `SE(3)` IPA | `synop-compute`、`synop-nn`、`synop-serve`、外部 `SynOP-Serve` |
| **第 2 卷** | [**循环 Transformer、Intern-S2-Mobius、Dory 2.0、离散扩散语言模型与自投机推理服务**](papers-looped-models-mobius-and-speculative.md) | **35** *（33 篇 arXiv + 2 篇非 arXiv）* | **116** 个主目录条目 *（289 个活跃符号）* | CUDA L2 持久驻留锁定（`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`）；ACT、Universal Transformers、Huginn、Ouro 与 NVIDIA Dory 2.0；Householder Gated DeltaProduct 与 DiT AdaLN-RMSNorm；`Intern-S2-Mobius` 记忆-推理解耦、Looped-DiT 与 Dual-Loop Carry；MDLM、LLaDA、Dream 7B、BD3-LM 与 TiDAR 离散扩散语言模型；投机解码、MTP、Medusa、EAGLE 1–3、DFlash、DSpark 与 NAVER DLoop；CDB、PLT、LoopFold、LoopCache 与弹性深度蒸馏（Elastic Depth Distillation） | `synop-hal`、`synop-compute`、`synop-nn`、`synop-serve`、`synop-framework::distill`、外部 `SynOP-Serve` |
| **第 3 卷** | [**图像扩散、流匹配、视频生成、视觉/3D 与交互式世界模型**](papers-diffusion-flow-video-and-world-models.md) | **65** *（65 篇 arXiv）* | **187** 个具体类型 *（429 个活跃符号）* | 连续时间流匹配（Flow Matching）、Rectified Flow、DDPM/DDIM/EDM/DPM-Solver++；少步 MeanFlow、Shortcut/SCFM、sCM（TrigFlow）、DMD/DMD2、TeaCache 与 TaylorSeer；ReFL、DRaFT、Diffusion-DPO、DDPO、Flow-GRPO、DanceGRPO 与 GRPO-Guard；DiT/MMDiT/Wan 2.1–2.2、Radial/SVG2/Sage2 与潜空间循环移位（Latent Cycle Shift）；Diffusion Forcing、CausVid、Self-Forcing 与 FramePack；InternVL3.5（ViR、DvD、Cascade RL）与 InternVideo2.5/3（HiCo）；V-JEPA 2-AC、DreamerV3、Cosmos、DIAMOND 与 Genie；ViT/Swin/ConvNeXt/Deformable DETR、3DGS、Instant-NGP 与 PointNet++ | `synop-compute`、`synop-nn`、`synop-vision`、`synop-3d`、`synop-serve`、`synop-framework`、外部 `SynOP-Serve` |
| **第 4 卷** | [**语音识别（ASR）、流式全双工音频与具身物理 AI / 机器人 VLA 与 WAM**](papers-speech-audio-and-physical-ai-vla.md) | **59** *（55 篇 arXiv + 4 篇非 arXiv）* | **135** 个具体类型 *（285 个活跃符号）* | Griffin-Lim/FGLA、CTC、RNN-T、Conformer、FastConformer、Whisper、Parakeet-TDT、Moonshine v2 遍历滑动窗口（Ergodic Sliding-Window）与离线-流式一致性；SoundStream/EnCodec/DAC RVQ、FSQ、Moshi/Kyutai 延迟流建模（Delayed Streams Modeling）与 CoW 语音打断（Barge-In）；$\pi_0/\pi_{0.5}$、Helix、ACT、Diffusion Policy、FAST DCT 频谱动作编解码、实时分块（Real-Time Chunking，RTC）、异步双系统 S2↔S1 200 Hz 控制、V-JEPA 2-AC WAM、ReinFlow、Flow Q-Learning（FQL）与 `GATE-07` 执行器安全约束 | `synop-compute`、`synop-audio`、`synop-nn`、`synop-serve`、`synop-framework`、`synop-ffi`、外部 `SynOP-Serve` |
| **第 5 卷** | [**通用强化学习（全部 31 个活跃训练器）、偏好对齐、知识/深度蒸馏与校准 System-1 决策（RLCD）**](papers-rl-alignment-distillation-and-rlcd.md) | **66** *（61 篇 arXiv + 5 篇非 arXiv）* | **31** 个活跃训练器 + **249** 个类型 *（451 个活跃符号）* | 严格的 Layer-6 四路分区（`supervised::` 1 + `alignment::` 4 + `distill::` 11 + `rl::` 15）；GAE、GRPO/Dr.GRPO/DAPO/RLOO/CISPO/GSPO 掩码代理目标与 Schulman $k_1/k_2/k_3$ KL；SFT；DPO/IPO/SimPO/ORPO/KTO/cDPO/Bradley-Terry RM；OPD、Depth Distillation、DMD2、sCM、MeanFlow、SCFM、ASR Consistency、CausVid、Self-Forcing 与 ReFL；PPO、Agentic GRPO、Cascade RL、Flow-GRPO/GRPO-Guard、Video-GRPO、Audio-LM GRPO、SAC、DDQN、MAPPO、DreamerV3、RoboticsChunkPPO、ReinFlow 与 FQL；Layer 5 `CandidateSuffixTrie` / `TemperatureScaler` / `EscalationPolicy` + Layer 6 严格恰当评分 RLCD | `synop-serve::exec::decision`、`synop-framework::{supervised,alignment,distill,rl,runtime}`、`synop-ffi` |
| **第 6 卷** | [**核心数值计算、低比特量化、CUTLASS 3.x CuTe/EVT、SubCubic-LLM、自动微分/JIT、优化器、分布式并行（FSDP2）、科学计算/GNN/SNN 领域与深度诊断**](papers-numerics-quant-distributed-and-domains.md) | **74** *（55 篇 arXiv + 19 篇非 arXiv）* | **488+** 个主目录条目 *（548 个活跃符号）* | IEEE-754 SoftFloat、9× FP8、OCP MXFP4/6/8、NVFP4、NF4、AWQ、GPTQ、BitNet b1.58、HQQ、GGUF K/I 量化、Philox4x32 与类型状态安全（Typestate Safety）；原生 CUTLASS 3.x CuTe 布局/Swizzle + 可组合 PVT/EVT 访问者树 + SubCubic-LLM Strassen–Winograd（`arXiv:2612.40290`，离群值置换、$\mathcal{K}_1 + 6\times\mathcal{K}_4$ SwiGLU 融合、TP 分块交错 `AllReduce` 与四状态 KV↔$I^W$ 二分控制器）；黎曼流形（`PoincareBall`、`StiefelManifold`）、`SO3`/`SE3`、精确/Krylov/随机谱线性代数；双模式反向/前向 AD、二项式 Revolve、IFT/DEQ、Neural ODE 伴随法、静态 SSA JIT 与 DAG 融合；13 种优化器 + 9 种调度器；DeviceMesh、DTensor、FSDP2/HSDP、TP/SP/CP/PP；GNN、SNN、FNO/PINN；`JacobianLens`、`GradientChecker`、`NormChecker`、CKA 与 SQNR；零 Pickle `mmap` I/O 与中心枢纽转译器 | `synop-dtype`、`synop-compute`、`synop-math`、`synop-tensor`、`synop-graph`、`synop-dist`、`synop-nn`、`synop-serve`、`synop-inspect`、`synop-io`、`synop-translate` |
| **合计** | **六卷去重百科全书** | **316 篇独立文献** *（365 次分卷引用；283 篇 arXiv + 33 篇非 arXiv）* | **2,092 个独立活跃 Rust 符号** *（1,079 个类型 + 1,013 个函数/常量）* | 完整纵向覆盖序列计算、原生 CUTLASS 3.x CuTe/EVT 与 SubCubic-LLM、循环/投机模型、多模态扩散/视频/世界模型、流式语音与 200 Hz 具身物理 AI、全部 31 个后训练训练器与 RLCD，以及核心数值计算/量化/分布式/科学领域 | 全部 **22** 个 SynOP crate + **7** 种宿主语言 + 外部 **`SynOP-Serve`** |

---

## 3. 分层研究文献到实现对象速查矩阵

借助下表，可从任意架构层（`Foundation` → `L0` → `L6` → `Interop` → 外部 `SynOP-Serve`）直接跳转至对应的经验证 Rust 实现对象以及记录其原始数学公式的百科全书分卷。

| 架构层与 Crate | 核心研究基础 | 关键经验证 Rust / ABI 实现对象 | 所属百科全书分卷 |
| :--- | :--- | :--- | :--- |
| **Foundation（`no_std`）**<br/>`synop-dtype`、`synop-opschema` | IEEE-754 SoftFloat、FP8（E4M3/E5M2/FNUZ）、OCP MXFP4/6/8、NVFP4、NF4、AWQ、GPTQ、BitNet b1.58、HQQ、GGUF K 量化、Philox4x32-10、NaN/Inf 域类型状态 | `ScalarDType`, `FloatSpec`, `GenericSoftFloatEngine`, `Mxfp4Codec`, `Nvfp4TwoLevelCodec`, `Nf4DoubleQuantCodec`, `AwqInt4Codec`, `GptqInt4Codec`, `BitNet158Codec`, `HqqInt4Codec`, `Philox4x32`, `FiniteF32`, `UnitIntervalF32`, `LogProbF32`, `OpDescriptor`, `OpFlags` | [第 6 卷](papers-numerics-quant-distributed-and-domains.md) · [第 1 卷](papers-attention-kv-and-sequence-mixing.md) |
| **Layer 0（HAL）**<br/>`synop-hal` | CUDA L2 访问策略窗口（`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`）、OS PAL 隔离、NUMA 工作窃取、GPU Tensor Core 架构配置（`SM70`–`SM121`）、RDMA/NCCL 集合通信 | `L2CacheCapabilities`, `L2AccessProperty`, `L2AccessPolicyWindow`, `StreamL2PinGuard`, `DeviceAddr`, `DeviceBacking`, `DeviceNumericStatus`, `HardwareDevice`, `HalEventToken`, `CudaBackend`, `MetalBackend`, `VulkanBackend` | [第 2 卷](papers-looped-models-mobius-and-speculative.md) · [第 6 卷](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 1 与 1.5（计算、分布式与计算图）**<br/>`synop-compute`、`synop-dist`、`synop-graph` | FlashAttention 1–4、Flash-Decoding、FlexAttention、原生 CUTLASS 3.x CuTe/EVT 与 SubCubic-LLM（`arXiv:2612.40290`，Strassen–Winograd $\mathcal{K}_1+6\times\mathcal{K}_4$、SwiGLU 融合、TP 分块交错 `AllReduce`）、SageAttention 1–2、Radial Attention、SVG2、TurboQuant/QJL、Householder Gated DeltaProduct、AdaLN-RMSNorm、Parakeet-TDT 格网、FAST DCT 动作编解码、FSDP2/HSDP、5D LLM 集合通信、通用 DAG 融合与 CUDA Graphs | `TypedTensor`, `FlashAttnPort`, `CuteLayout`, `SwizzleAtom`, `TiledMmaAtom`, `MainloopSchedule`, `PrologueVisitor`, `EpilogueNode`, `EvtPlan`, `evt_matmul`, `SubCubicPlan`, `SubCubicPermutationPlan`, `PrecomputedWeightInputSums`, `subcubic_matmul`, `subcubic_matmul_swiglu_fused`, `SwOutputDependencyGraph`, `SubCubicTileInterleaver`, `SubCubicCommQueue`, `subcubic_tp_allreduce_overlapped`, `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `TurboQuantCodec`, `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`, `tdt_transducer_forward_loss`, `tdt_greedy_decode`, `fast_dct_action_encode`, `fast_dct_action_decode`, `DeviceMesh`, `DTensor`, `Fsdp2ShardPlan`, `IrGraph`, `TieredJitEngine` | [第 1 卷](papers-attention-kv-and-sequence-mixing.md) · [第 2 卷](papers-looped-models-mobius-and-speculative.md) · [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 6 卷](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 2（张量与零 Pickle I/O）**<br/>`synop-tensor`、`synop-io` | Higham 缩放平方法 `expm`、Newton-Schulz、GMRES、CG、Lanczos、Halko-Martinsson-Tropp 随机 SVD、Hutch++ 迹估计、CSR/CSC/COO/BSR 稀疏线性代数、SafeTensors 与 GGUF v3 64 位 `mmap` | `Tensor`, `TensorMeta`, `ExactDecompositionEngine`, `RandomizedSpectralEngine`, `SparseTensor`, `GraphTopology`, `SafetensorsReader`, `GgufV3Reader`, `ParallelDataLoader` | [第 6 卷](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 3a（数学、神经网络与领域模块）**<br/>`synop-math`、`synop-nn`、`synop-vision`、`synop-audio`、`synop-3d` | 黎曼/李群几何（`SO3`/`SE3`/`PoincareBall`/`Stiefel`）、反向/前向 AD、IFT/DEQ、Neural ODE 伴随法、13 种优化器（`Muon`/`AdamW`/`Lion`/`L-BFGS`/`SAM`）、MLA/GQA/RoPE/YaRN、Mamba-2/GDN/RWKV-7/TTT/Titans、mHC/Raon-mHC/Engram/H-Net、MoE、Looped-DiT 与 `Intern-S2-Mobius`、MDLM/LLaDA/BD3-LM、NAVER DLoop、InternVL3.5 ViR 与 InternVideo HiCo、V-JEPA 2-AC、Conformer/TDT/Moonshine Ergodic/Moshi DSM/RVQ/FSQ、RTC 分块拼接、3DGS/Instant-NGP/PointNet++、GNN/SNN（`e-prop`）/FNO/PINN | `PoincareBall`, `StiefelManifold`, `Tape`, `DualTensor`, `AdamW`, `Muon`, `Lbfgs`, `MlaAttention`, `Mamba2Block`, `GatedDeltaNetBlock`, `Rwkv7Block`, `HyperConnection`, `EngramMemory`, `HNetChunker`, `MoeLayer`, `FlowMapConditioner`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `TaylorSeerForecaster`, `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `DLoopSpeculativeDrafter`, `VisualResolutionRouter`, `HierarchicalVideoCompressor`, `Vjepa3dPredictorBlock`, `TdtTransducerHead`, `ErgodicSlidingWindowEncoder`, `DelayedStreamsCodecAdapter`, `ResidualVectorQuantizer`, `FsqQuantizer`, `RtcChunkStitcher`, `ActionConditionedDynamics`, `ContinuousActionHead`, `GaussianSplatRasterizer`, `Fno2dBlock`, `LifNeuron`, `GatV2Conv` | [第 1 卷](papers-attention-kv-and-sequence-mixing.md) · [第 2 卷](papers-looped-models-mobius-and-speculative.md) · [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 6 卷](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 3b（深度诊断）**<br/>`synop-inspect` | 动力学等距（Jacobi SVD / Hutchinson / Rayleigh-Ritz）、4 模式有限差分/伴随梯度校验、谱范数与 FP8 动态余量监控、线性 CKA / SVCCA、N-Shadow SQNR | `JacobianLens`, `GradientChecker`, `NormChecker`, `DiagnosticsSuite`, `DiagnosticsCallback`, `CkaSimilarity`, `SqnrProbe` | [第 6 卷](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 4（模型组合）**<br/>`synop-model` | 多网络拓扑分离、零拷贝权重绑定与共享、CoW 运行时状态库、LoRA/DoRA 适配器热切换、`GATE-07` 精度固定与执行器安全边界 | `NetRegistry`, `WeightBufferBinder`, `StateBank`, `PrecisionMapManager`, `AdapterBank`, `ActionSafetyConfig` | [第 1 卷](papers-attention-kv-and-sequence-mixing.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 6 卷](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 5（纯推理服务，`INV-5`）**<br/>`synop-serve` | PagedAttention、RadixAttention、StreamingLLM、SnapKV、FastKV、DuoAttention、Quest、SubCubic-LLM 四状态 KV↔$I^W$ 二分逐出与解码立方回退阈值、连续深度批处理（CDB）、LoopFold、LoopCache、循环 `LastLoop` KV、循环 L2 驻留规划、TeaCache/TaylorSeer 步跳过、FramePack $O(1)$ 视频 KV、InternVL3.5 DvD 预填充、统一流式/离线 ASR 与 CoW 语音打断、双系统 200 Hz RTC 机器人协调器、System-1 校准决策（字典树 + Newton-Raphson 温度缩放 + 升级策略） | `ComposableKvCache`, `RecurrentKvCacheMode`, `PrefixRadixCache`, `BlockSparseConfig`, `SubCubicWeightKvController`, `SubCubicKvIwState`, `SubCubicRooflineParams`, `dyadic_eviction_order`, `LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`, `RollingVideoKvCache`, `FramePackContextCompressor`, `DiffusionStepCacheRuntime`, `DecoupledVisionPrefillPipeline`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator`, `CandidateSuffixTrie`, `DecisionPrimitive`, `TemperatureScaler`, `EscalationPolicy`, `DecisionRuntime` | [第 1 卷](papers-attention-kv-and-sequence-mixing.md) · [第 2 卷](papers-looped-models-mobius-and-speculative.md) · [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) · [第 6 卷](papers-numerics-quant-distributed-and-domains.md) |
| **Layer 6（通用 RL 与后训练）**<br/>`synop-framework` | 覆盖 **31 个活跃训练器**的严格四路分区：`supervised::`（**1**：SFT）、`alignment::`（**4**：DPO/IPO/SimPO/ORPO/KTO、RewardModel、Diffusion-DPO、AudioLM-DPO）、`distill::`（**11**：OPD、Depth Distillation、DMD2、sCM、MeanFlow、Shortcut/SCFM、Offline-Streaming ASR Consistency、Self-Forcing、CausVid、ReFL、AudioLM-OPD）、`rl::`（**15**：PPO、GRPO/Dr.GRPO/DAPO/RLOO/CISPO/GSPO、Agentic GRPO、Cascade RL、Flow-GRPO + GRPO-Guard、Video-GRPO、AudioLM-GRPO + `-WER`、EnvPPO、SAC、DDQN、MAPPO、DreamerV3、RoboticsChunkPPO、ReinFlow、Flow Q-Learning FQL）+ 严格恰当评分 **RLCD** | `SftTrainer`, `DpoTrainer`, `RewardTrainer`, `DiffusionDpoTrainer`, `AudioLmDpoTrainer`, `OpdTrainer`, `DepthDistillationTrainer`, `DmdTrainer`, `ScmTrainer`, `MeanFlowTrainer`, `ShortcutScfmTrainer`, `OfflineStreamingConsistencyTrainer`, `SelfForcingTrainer`, `CausVidWorldDistillTrainer`, `ReflTrainer`, `AudioLmOpdTrainer`, `PpoTrainer`, `GrpoTrainer`, `AgenticGrpoTrainer`, `CascadeRlOrchestrator`, `FlowGrpoTrainer`, `GrpoGuardConfig`, `VideoGrpoTrainer`, `AudioLmGrpoTrainer`, `EnvPpoTrainer`, `SacTrainer`, `DdqnTrainer`, `MappoTrainer`, `DreamerTrainer`, `RoboticsChunkPpoTrainer`, `ReinFlowTrainer`, `FlowQlearningTrainer`, `ProperScoringRule`, `tree_path_calibrated_step`, `rlcd_reward_from_outcome` | [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) · [第 2 卷](papers-looped-models-mobius-and-speculative.md) · [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) |
| **互操作轴 1 与轴 2（中心枢纽与 7 种语言）**<br/>`synop-translate`、`synop-ffi`、`synop-node`、`src/python/`、`cpp/`、`csharp/`、`jvm/`、`go/`、`ios/` | 中心辐射式规范 IR（`N -> SynOP -> N`）、58 算子精准 AST 源码重写器、DLPack v1.3 零拷贝共享、纯 C99 ABI（`1,863` 个符号 · `195` 个固定布局 POD）、Rust/Python/TypeScript/C99-C++20-UE5/C#-Unity/Java 23 Panama-KMP-Android-iOS/Go 1.22+ `cgo` 原生能力对等 | `SynopCanonicalModel`, `DialectVerifier`, `WeightTranslator`, `HubOracle`, `CodeEmitter`, `RewriteRegistry`, `synop_ffi_*`（覆盖计算、CuTe/EVT/SubCubic-LLM、循环扩散、多模态前沿、校准决策、RLCD 与 20 个回调式 RL 训练器的 `1,863` 个 C99 导出符号）, `go/synop`（含 `subcubic_evt.go` 在内的 `122` 个 C99 符号） | [第 6 卷](papers-numerics-quant-distributed-and-domains.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) |
| **外部推理服务平台（`INV-5` 隔离）**<br/>`SynOP-Serve` *（独立仓库/crate 边界）* | 与核心 `SynOP/crates/` 彻底解耦的特定模型服务架构：Dory 2.0、Intern-S2-Mobius、循环与离散扩散 LLM、Wan/CogVideoX/FramePack 视频引擎、Parakeet/Moonshine/Moshi 流式 ASR 与音频生成引擎、$\pi_0$/Helix/OpenVLA 物理 AI 引擎（共 237 个模型 / 129 个 LLM 家族） | `Dory2Llm`, `MobiusDecoupledLlm`, `LoopedDecoderLlm`, `DiffusionAdaptiveLlm`, `UniversalVideoGenEngine`, `UniversalAudioGenEngine`, `AudioStreamEngine`, `UniversalVlaEngine` | [第 1 卷](papers-attention-kv-and-sequence-mixing.md) · [第 2 卷](papers-looped-models-mobius-and-speculative.md) · [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) |

---

## 4. 跨卷奠基性论文桥梁

共有 47 篇奠基性论文横跨两卷及以上，因为它们的数学原语在计算内核、神经网络架构、推理服务运行时与后训练训练器之间实现了纵向复用。关键桥梁包括：

| 奠基性论文 / 家族 | 主要标识符 | 跨卷分布 | 在 SynOP 中的纵向集成 |
| :--- | :--- | :--- | :--- |
| **DiT (AdaLN-Zero)** | `arXiv:2212.09748` | [第 2 卷](papers-looped-models-mobius-and-speculative.md) · [第 3 卷](papers-diffusion-flow-video-and-world-models.md) | L1 `adaln_rmsnorm` → L3 `LoopedDiTBlock` 与 `FlowMapConditioner` → L6 `MeanFlowTrainer` / `FlowGrpoTrainer` |
| **Flow Matching & Rectified Flow** | `arXiv:2210.02747` · `arXiv:2209.03003` | [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) | 图像/视频生成（`MeanFlow`、`Shortcut/SCFM`）+ 机器人动作流（`ReinFlow`、`FQL`、`RTC`） |
| **GRPO / DeepSeekMath & PPO** | `arXiv:2402.03300` · `arXiv:1707.06347` | [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) | LLM RLVR（`GrpoTrainer`）、扩散（`FlowGrpoTrainer`）、视频（`VideoGrpoTrainer`）、音频（`AudioLmGrpoTrainer`）、机器人（`RoboticsChunkPpoTrainer`） |
| **DPO & Preference Alignment** | `arXiv:2305.18290` · `arXiv:2311.12908` | [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) | 覆盖文本（`DpoTrainer`）、扩散（`DiffusionDpoTrainer`）与音频（`AudioLmDpoTrainer`）的 `alignment::` 离线偏好训练器 |
| **Speculative Decoding & DLoop** | `arXiv:2211.17192` · `arXiv:2302.01318` · `arXiv:2507.11079` | [第 2 卷](papers-looped-models-mobius-and-speculative.md) · [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) | L3 `DLoopSpeculativeDrafter<D>` → L5 `SpecDraftStrategy` 与 `CrossLoopBatchScheduler` → L6 `DepthDistillationTrainer` |
| **DreamerV3 & V-JEPA 2 World Models** | `arXiv:2301.04104` · `arXiv:2506.09985` | [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 4 卷](papers-speech-audio-and-physical-ai-vla.md) · [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) | L3 `Vjepa3dPredictorBlock` 与 `ActionConditionedDynamics` → L6 `DreamerTrainer` 与 `RoboticsChunkPpoTrainer` |
| **InternVL3.5 (ViR, DvD, Cascade RL)** | `arXiv:2508.18265` | [第 3 卷](papers-diffusion-flow-video-and-world-models.md) · [第 5 卷](papers-rl-alignment-distillation-and-rlcd.md) | L3 `VisualResolutionRouter` → L5 `DecoupledVisionPrefillPipeline` → L6 `CascadeRlOrchestrator` |
| **TurboQuant & QJL Online KV Quant** | `arXiv:2504.19874` · `arXiv:2406.03482` | [第 1 卷](papers-attention-kv-and-sequence-mixing.md) · [第 6 卷](papers-numerics-quant-distributed-and-domains.md) | Foundation `synop-dtype` 编解码器 → L1 `turboquant.rs` → L5 `ComposableKvCache`（`tq2`/`tq3`/`tq4` ± QJL） |

---

## 5. 验证标准与配套指南

- **零虚构符号**：六卷百科全书中的每一个 Rust `struct`、`enum`、`trait`、`fn`、`const`、C99 FFI 符号与 crate 路径均直接对照 `SynOP/crates/` 与 `SynOP-Serve/src/` 中的实时源码逐一核验。对于没有对应独立 Rust 类型的对比文献方法（例如 `Shampoo`、`SOAP`、`Schedule-Free`、`KAN`），各卷均明确将其概念映射至已实现的原语，绝不杜撰标识符。
- **严格的 `INV-5` 边界**：核心库 crate 仅承载模型无关的数学原语、纯推理服务运行时（`synop-serve` 含 0 个训练依赖导入），以及严格分区的后训练模块（`synop-framework::{supervised, alignment, distill, rl}`）。特定模型的推理服务引擎完全位于外部 `SynOP-Serve` 中。
- **配套概念与架构文档**：
  - [原生 CUTLASS 3.x 引擎（CuTe + PVT/EVT）与 SubCubic-LLM（`arXiv:2612.40290`）](cutlass-cute-evt-and-subcubic-llm.md)
  - [校准 System-1 决策与 RLCD](calibrated-decisions-and-rlcd.md)
  - [循环模型与 DLoop 加速](looped-models-and-dloop-acceleration.md)
  - [多模态、循环扩散、Intern-S2-Mobius 与具身物理 AI](multimodal-looped-diffusion-and-physical-ai.md)
  - [形式化 UML 架构仓库（413 份 `.puml` / 414 张渲染 PNG）](../architecture/README.md)
