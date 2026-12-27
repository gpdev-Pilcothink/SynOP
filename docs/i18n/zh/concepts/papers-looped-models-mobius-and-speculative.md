# 研究百科全书（第 2 卷）：循环 Transformer、Intern-S2-Mobius、Dory 2.0、离散扩散语言模型与自投机推理服务

:::tldr
- **覆盖范围** | 完整的论文到代码实现参考手册，将 **35 篇经验证的研究论文与硬件规范** 逐一映射至跨越 SynOP Layer 0、1、3、5、6 及外部 `SynOP-Serve` 的 **116 个逐字核对的 Rust `struct`、`enum`、`trait` 与 `fn` 对象**。
- **纵向架构** | 完整追踪硬件 L2 持久驻留锁定（**L0** `synop-hal`）、Householder Gated DeltaProduct / AdaLN-RMSNorm / Adaptive-Delta / 块扩散 GPU 内核（**L1** `synop-compute`）、权重共享循环 Transformer、`Intern-S2-Mobius` 记忆-推理解耦引擎、离散扩散调度器与 NAVER `DLoop` 投机草稿器（**L3** `synop-nn`）、硬件感知 CDB / `LoopFold` / `LoopCache` / `LastLoop` KV 推理服务运行时（**L5** `synop-serve`）以及非 RL 弹性深度蒸馏（**L6** `synop-framework::distill`），如何在严格遵循 `INV-5` 隔离原则的外部 **`SynOP-Serve`** 模型引擎之下协同组合。
- **边界纪律** | 核心 `SynOP/crates/` 仅容纳模型无关的底层原语；特定检查点架构（`Dory2Llm`、`MobiusDecoupledLlm`、`LoopedDecoderLlm`、`DiffusionAdaptiveLlm`）均位于核心 crate 之外的 `SynOP-Serve/src/models/` 中。
:::

---

## 1. 架构综合：从研究论文谱系到 L0–L6 + `SynOP-Serve`

权重共享的循环深度、解耦的知识-推理记忆、非自回归离散扩散与多阶段投机解码共同汇聚于同一个系统瓶颈：**权重读取的 HBM 带宽、按循环索引增长的 KV/状态显存，以及动态深度下的验证延迟**。SynOP 在严格无环的架构分层中逐一攻克这些制约，同时绝不向底层 crate 泄漏任何模型家族逻辑（`INV-5`）：

```mermaid
flowchart TD
    subgraph PAPERS["研究论文谱系（35 篇经验证文献）"]
        P_HW["硬件规范：CUDA L2 持久访问策略窗口"]
        P_LOOP["循环推理：ACT, Universal Transformers, Huginn, Ouro, Dory 2.0"]
        P_LIN["线性 RNN 与归一化：DeltaProduct (Householder), DiT (AdaLN-Zero)"]
        P_MOB["解耦与循环扩散：Intern-S2-Mobius, Looped-DiT, LoopMDM, Dual-Loop Carry, Mobius Video"]
        P_DLM["离散扩散语言模型：MDLM, LLaDA, Dream 7B, BD3-LM, TiDAR"]
        P_SPEC["投机解码：Leviathan/Chen, MTP, DeepSeek-V3, Medusa, EAGLE 1-3, DFlash, DSpark, DLoop"]
        P_SYS["循环推理服务与蒸馏：CDB, PLT, WaveFront, LoopFold, LoopCache, Hinton KD"]
    end

    subgraph L0["Layer 0：synop-hal（硬件抽象层）"]
        O_L0["L2AccessProperty, L2CacheCapabilities, L2AccessPolicyWindow, HardwareDevice L2 API, StreamL2PinGuard"]
    end

    subgraph L1["Layer 1：synop-compute（CPU + CUDA NVRTC 内核）"]
        O_L1A["gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update"]
        O_L1B["BlockDiffMaskTag, block_diffusion_attn_fwd, dlm_token_confidence_fwd, concat_last_dim_2d_fwd"]
    end

    subgraph L3["Layer 3：synop-nn（模型无关神经网络原语）"]
        O_L3A["LoopedTransformerBlock, LoopedTransformerConfig, InputInjectionMode"]
        O_L3B["LoopedDiTBlock, DualLoopStateCarry, LatentCycleShiftSchedule"]
        O_L3C["SharedMemoryFfnPool, MobiusBackwardResidual, MobiusAttentionReasoner, MobiusDecoupledBlock"]
        O_L3D["DiscreteDiffusionScheduler, DiscreteNoiseSchedule, RemaskPolicy, TiDarDualStepOutcome"]
        O_L3E["SpeculativeDrafter SPI, MtpModuleChain, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DLoopSpeculativeDrafter"]
    end

    subgraph L5["Layer 5：synop-serve（纯推理运行时，INV-5）"]
        O_L5A["LoopedL2ResidencyPlanner, CrossLoopBatchScheduler, DynamicHaltingCompactor, ContinuousDepthBatcher"]
        O_L5B["LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator"]
        O_L5C["RecurrentKvCacheMode, ComposableKvCache::rewind_layer_sequence, KvRewindReceipt, KvCacheManager"]
        O_L5D["SpecDraftStrategy (10 种模式，含 Medusa/EAGLE/SelfLoop/DLoop), SpeculativeDecodeCoordinator, FrontierSpeculativeBridge"]
    end

    subgraph L6["Layer 6：synop-framework::distill（非 RL 训练）"]
        O_L6["DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, OpdDivergenceKind, depth_distillation_step"]
    end

    subgraph EXT["外部 SynOP-Serve（模型专用推理服务引擎）"]
        O_EXT["Dory2Llm, MobiusDecoupledLlm, LoopedDecoderLlm, DiffusionAdaptiveLlm"]
    end

    P_HW --> O_L0
    P_LIN --> O_L1A
    P_DLM --> O_L1B
    P_LOOP --> O_L3A
    P_MOB --> O_L3B
    P_MOB --> O_L3C
    P_DLM --> O_L3D
    P_SPEC --> O_L3E
    P_SYS --> O_L5A
    P_SYS --> O_L5B
    P_LOOP --> O_L5C
    P_SPEC --> O_L5D
    P_SYS --> O_L6
    P_LOOP --> O_L6

    O_L0 --> O_L5A
    O_L0 --> O_EXT
    O_L1A --> O_L3B
    O_L1A --> O_EXT
    O_L1B --> O_L3D
    O_L1B --> O_L3E
    O_L1B --> O_EXT
    O_L3A --> O_EXT
    O_L3B --> O_EXT
    O_L3C --> O_EXT
    O_L3D --> O_EXT
    O_L3E --> O_L5D
    O_L5C --> O_L5B
    O_L5A --> O_EXT
    O_L5B --> O_EXT
    O_L5C --> O_EXT
    O_L5D --> O_EXT
    O_L6 -.->|"弹性深度对齐"| O_EXT
```

### 跨层执行生命周期

1. **L0（`synop-hal`）-> L5（`synop-serve`）**：`HardwareDevice::l2_cache_capabilities()` 探测 CUDA 持久 L2 缓存容量（`CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`）。`LoopedL2ResidencyPlanner` 将循环核心工作集划分为 `L2PinnedWholeBlock`、`L2PinnedMicroLoop` 或 `HbmBoundCrossLoopAndSelfSpec`，而 `LoopedL2Plan::try_pin_buffer` 会创建 RAII 守卫 `StreamL2PinGuard`，将 `L2AccessPolicyWindow` 绑定至当前活跃执行流。
2. **L1（`synop-compute`）-> L3（`synop-nn`）与 `SynOP-Serve`**：融合 CPU/CUDA NVRTC 内核提供精确秩-$n_h$ Householder 递推（`gated_deltaproduct_recurrence`）、循环条件化归一化（`adaln_rmsnorm`）、循环接缝状态插值（`adaptive_delta_state_update`）、5 模式离散扩散注意力（`block_diffusion_attn_fwd`），以及单内核 argmax/置信度/边际差/熵归约（`dlm_token_confidence_fwd`）。
3. **L3（`synop-nn`）-> L5（`synop-serve`）**：`SpeculativeDrafter` 的各个实现（`MtpModuleChain`、`DFlashBlockDiffusionDrafter`、`DSparkConfidenceDrafter`）可与零额外参数的 `DLoopSpeculativeDrafter<D>` 自由组合，并经由 `FrontierSpeculativeBridge` 与 `SpeculativeDecodeCoordinator` 直接接入 L5 `SpecTreeCandidate` 验证与回滚流程。
4. **L5（`synop-serve`）调度与 KV 协同设计**：`RecurrentKvCacheMode::{PerLoop, LastLoop}` 与 `ComposableKvCache::rewind_layer_sequence` 将循环注意力的 KV 显存控制在关于循环次数的 $O(1)$ 复杂度内；与此同时，`ContinuousDepthBatcher`、`CrossLoopBatchScheduler`、`LoopFoldPlanner` 与 `LoopCacheCycleBatcher` 跨越异构深度及 Draft/Verify 角色分摊 HBM 权重读取开销。
5. **L6（`synop-framework::distill`）-> 推理服务接受率**：`DepthDistillationTrainer` 将较浅循环分布 $p_S$ 向较深教师循环分布 $p_T$ 对齐，同时实时追踪单 Token `loop_draft` 自投机解码的精确理论接受概率 $p_{\text{accept}} = \sum_v \min(p_T(v), p_S(v))$，在不将推理运行时耦合至训练框架的前提下形成完整的训练-服务闭环。

---

## 2. 经验证的研究论文与硬件规范目录

以下每条引文均已核对原始 arXiv 标识符或官方技术文档。以官方技术发布形式而非 arXiv 预印本公开的成果，均直接给出其准确的官方 URL。

| # | 简称 | 经验证标题 | 作者 / 机构 | 会议 / 年份 | 经验证标识符 / URL | 映射层级与核心对象 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **ACT** | *Adaptive Computation Time for Recurrent Neural Networks* | Alex Graves (Google DeepMind) | arXiv 2016 | `arXiv:1603.08983` | L3 `LoopedTransformerBlock`; L5 `DynamicHaltingCompactor`, `HaltDecision`; `LoopedDecoderLlm` |
| 2 | **Universal Transformers** | *Universal Transformers* | Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (Google Brain / DeepMind / UvA) | ICLR 2019 | `arXiv:1807.03819` | L3 `LoopedTransformerBlock`, `InputInjectionMode::Additive`; `LoopedDecoderLlm` |
| 3 | **Huginn (Recurrent Depth)** | *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | Jonas Geiping, Tom Goldstein et al. (UMD / MPI / LLNL) | Feb 2025 | `arXiv:2502.05171` | L3 `LoopedTransformerConfig::huginn_gated`, `InputInjectionMode::Gated`; `LoopInjectionKind::ConcatAdapter`, `LoopedDecoderLlm` |
| 4 | **Ouro (LoopLM)** | *Scaling Latent Reasoning via Looped Language Models* | Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, ..., Tianle Cai, Ge Zhang, Wenhao Huang, Yoshua Bengio, Jason Eshraghian (ByteDance Seed et al.) | Oct 2025 | `arXiv:2510.25741` | L3 `LoopedTransformerBlock`; L5 `CrossLoopBatchScheduler`; `LoopedDecoderLlm` (`ouro`) |
| 5 | **Dory 2.0** | *NVIDIA Nemotron Labs Dory 2.0 (`Dory2.0-4B` — Elastic Latent Recurrence)* | NVIDIA Research / Nemotron Labs | 官方研究发布 | `https://research.nvidia.com/labs/nemotron/dory2.0/` | L1 `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`; L5 `RecurrentKvCacheMode::LastLoop`, `SpecDraftStrategy::SelfLoopDraft`; L6 `DepthDistillationTrainer`; `Dory2Llm` |
| 6 | **DeltaProduct** | *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products* | Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi | Feb 2025 | `arXiv:2502.10297` | L1 `gated_deltaproduct_recurrence`; `Dory2GatedDeltaProductLayer` |
| 7 | **DiT (AdaLN-Zero)** | *Scalable Diffusion Models with Transformers* | William Peebles, Saining Xie | ICCV 2023 | `arXiv:2212.09748` | L1 `adaln_rmsnorm`; L3 `LoopedDiTBlock::zero_init_adaln`; `Dory2AdaLn` |
| 8 | **Intern-S2-Mobius / Mobius-v0** | *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* | Intern-S2-Mobius Team (Kai Chen, Jifeng Ding, Ning Ding, Dahua Lin, et al., Shanghai AI Laboratory) | Aug 2026 | `arXiv:2608.14290` | L3 `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock`; `MobiusDecoupledLlm` |
| 9 | **Looped-DiT** | *Looped Diffusion Transformer (Looped-DiT)* | Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang, Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang (SenseTime / Tsinghua / NTU) | Sep 2026 | `arXiv:2609.40305` | L3 `LoopedDiTConfig`, `LoopedDiTBlock`（自调制注意力 + 深度监督） |
| 10 | **LoopMDM** | *Looped Diffusion Language Models* | Sanghyun Lee, Chunsan Hong, Seungryong Kim, Jonghyun Lee, Jongho Park, Dongmin Park | May 2026 | `arXiv:2605.26106` | L3 `DualLoopStateCarry`; `DiffusionAdaptiveVariant::LoopMdm`, `DiffusionAdaptiveLlm` |
| 11 | **Don't Restart the Loop** | *Don't Restart the Loop: Carrying State in Looped Diffusion Language Models* | Emmanouil Angelis, Tobias Höppe, Vincent Pauline, Kalyan Varma Nadimpalli, Stefan Bauer (Helmholtz AI / TUM / MCML) | Dec 2026 | `arXiv:2612.24815` | L3 `DualLoopStateCarry`（水平 + 垂直状态传递）；`DualLoopDlmOutput`, `DiffusionAdaptiveLlm::run_iterative_dlm_denoise` |
| 12 | **Mobius Video Looping** | *Mobius: Text to Seamless Looping Video Generation via Latent Shift* | Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao | SIGGRAPH / Feb 2025 | `arXiv:2502.20307` | L3 `LatentCycleShiftSchedule` |
| 13 | **MDLM** | *Simple and Effective Masked Diffusion Language Models* | Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, Volodymyr Kuleshov (Cornell) | NeurIPS 2024 | `arXiv:2406.07524` | L3 `DiscreteNoiseSchedule::{CosineMask, LogLinear}`, `DiscreteDiffusionScheduler` |
| 14 | **LLaDA** | *LLaDA: Large Language Diffusion Models* | Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li (RUC / Ant Group) | Feb 2025 | `arXiv:2502.09992` | L1 `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`; L3 `DiscreteDiffusionScheduler::llada_default`, `RemaskPolicy::{LowConfidence, SemiArBlock}`; `DiffusionAdaptiveVariant::{LLaDA, LLaDAMoe}` |
| 15 | **Dream 7B** | *Dream 7B: Diffusion Large Language Models* | Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, Lingpeng Kong (HKU / Huawei Noah's Ark Lab) | Aug 2025 | `arXiv:2508.15487` | L3 `RemaskPolicy::TopKMargin`, `DiscreteDiffusionScheduler`; `DiffusionAdaptiveVariant::Dream` |
| 16 | **Block Diffusion (BD3-LM)** | *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* | Marianne Arriola et al. (Cornell / Kuleshov Group) | ICLR 2025 (Oral) | `arXiv:2503.09573` | L1 `BlockDiffMaskTag::BlockDiffusion`; L3 `DiscreteDiffusionScheduler::diffusion_gemma_default`; `DiffusionAdaptiveVariant::DiffusionGemma` |
| 17 | **TiDAR** | *TiDAR: Think in Diffusion, Talk in Autoregression* | Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Jan Kautz, Ce Zhang, Pavlo Molchanov (NVIDIA / UChicago / GaTech) | Nov 2025 | `arXiv:2511.08923` | L1 `BlockDiffMaskTag::HybridPrefixBidirectional`; L3 `TiDarJointLossReport`, `TiDarDualStepOutcome`, `compute_tidar_joint_loss`, `tidar_verify_and_draft_step`; L5 `SpecDraftStrategy::TiDarSelfDraft`; `DiffusionAdaptiveVariant::TiDAR` |
| 18 | **Speculative Decoding** | *Fast Inference from Transformers via Speculative Decoding* | Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research) | ICML 2023 (Oral) | `arXiv:2211.17192` | L3 `DiscreteDiffusionScheduler::tidar_verify_and_draft_step`, `SpeculativeDrafter`; L5 `SpecDraftStrategy::DraftModel`, `SpeculativeDecodeCoordinator`; L6 `self_spec_accept_prob` |
| 19 | **Speculative Sampling** | *Accelerating Large Language Model Decoding with Speculative Sampling* | Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper (Google DeepMind) | Feb 2023 | `arXiv:2302.01318` | L5 `SpeculativeDecodeCoordinator::verify_and_commit_candidate`, `KvRewindReceipt` |
| 20 | **MTP (Multi-Token Prediction)** | *Better & Faster Large Language Models via Multi-token Prediction* | Gloeckle et al. (Meta FAIR) | ICML 2024 | `arXiv:2404.19737` | L3 `MtpDepthHead`, `MtpModuleChain`; L5 `SpecDraftStrategy::MtpChain` |
| 21 | **DeepSeek-V3 (Sequential MTP)** | *DeepSeek-V3 Technical Report* | DeepSeek-AI | Dec 2024 | `arXiv:2412.19437` | L3 `MtpDepthHead`, `MtpModuleChain::compute_mtp_training_loss` |
| 22 | **Medusa** | *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* | Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee et al. (Princeton / Together AI / UIUC / CMU) | ICML 2024 | `arXiv:2401.10774` | L5 `SpecDraftStrategy::MedusaHeads`, `SpecTreeCandidate` |
| 23 | **EAGLE** | *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (PKU / MSR / Waterloo / Vector) | ICML 2024 | `arXiv:2401.15077` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate`, `SpeculativeDecodeCoordinator` |
| 24 | **EAGLE-2** | *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | EMNLP 2024 | `arXiv:2406.16858` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate`（动态草稿树 `parent_indices` / `depths`） |
| 25 | **EAGLE-3** | *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | Mar 2025 | `arXiv:2503.01840` | L3 `DraftContext::target_layer_contexts`; L5 `SpecDraftStrategy::EagleTree` |
| 26 | **DFlash** | *DFlash: Block Diffusion for Flash Speculative Decoding* | Jian Chen, Yesheng Liang, Zhijian Liu (UC San Diego) | Feb 2026 | `arXiv:2602.06036` | L3 `DFlashBlockDiffusionDrafter`, `DrafterKind::DFlashBlockDiffusion`; L5 `SpecDraftStrategy::DFlashBlockDiffusion` |
| 27 | **DSpark** | *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation* | Xin Cheng, Xingkai Yu, Chenze Shao et al. (Peking University / DeepSeek-AI) | Jul 2026 | `arXiv:2607.05147` | L3 `DSparkConfidenceDrafter`, `VerificationLengthScheduler`, `HardwareAwareConfidenceScheduler`; L5 `SpecDraftStrategy::DSparkConfidence` |
| 28 | **NAVER DLoop** | *DLoop: Looped Speculative Decoding* | Geonmo Gu, Byeongho Heo, HeeJae Jun, Yoohoon Kang, Sangmin Lee, Sangdoo Yun, Dongyoon Han (NAVER AI Lab / NAVER AI Search Platform / Korea University) | Oct 2026 | `arXiv:2610.07659` | L3 `DLoopConfidenceMetric`, `dloop_stage_confidence`, `DLoopConfig`, `DLoopStageRecord`, `DLoopLoopedProposal`, `DLoopLoopAwareLossReport`, `compute_dloop_loop_aware_loss`, `DLoopSpeculativeDrafter<D>`; L5 `SpecDraftStrategy::DLoopConfidenceGated` |
| 29 | **Continuous Depth Batching (CDB)** | *Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching* | Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis | Aug 2026 | `arXiv:2608.09444` | L5 `PendingDepthToken`, `CdbStepReport`, `CdbStats`, `ContinuousDepthBatcher`, `CrossLoopBatchScheduler` |
| 30 | **Parallel Loop Transformer (PLT)** | *Parallel Loop Transformer for Efficient Test-Time Computation Scaling* | Bohong Wu et al. (ByteDance Seed) | Oct 2025 | `arXiv:2510.24824` | L5 `CrossLoopWave`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` |
| 31 | **WaveFront Decoding (WFD)** | *WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models* | Ha & Kim | Sep 2026 | `arXiv:2609.23033` | L5 `LoopFoldEntry`, `LoopFoldWave`, `LoopFoldSchedule`, `LoopFoldPlanner` |
| 32 | **LoopFold** | *LoopFold: Parallelizing Recurrent Depth in Looped Transformers* | Feichen Song, Boyi Zeng, Yiqin Hao, Shixiang Song, He Li, Yizhou Yang, Zitong Wang, Yifan Liu, Ziwei He, Zhouhan Lin | Oct 2026 | `arXiv:2610.35556` | L5 `LoopFoldPlanner`, `LoopFoldSchedule`; `Dory2Llm::forward_loop_folded_prefill` |
| 33 | **LoopCache** | *LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers* | Zizhuo Fu, Haochen Huang, Shengxuan Qiu, Linye Wei, Ziyu Tang, Runsheng Wang, Meng Li | Nov 2026 | `arXiv:2611.24301` | L5 `LoopCacheTokenRole`, `LoopCacheAlignedBatch`, `LoopCacheCycleBatcher` |
| 34 | **Knowledge Distillation** | *Distilling the Knowledge in a Neural Network* | Geoffrey Hinton, Oriol Vinyals, Jeff Dean (Google) | 2015 (NIPS 2014 Workshop) | `arXiv:1503.02531` | L6 `DepthDistillationConfig`（$T^2$ 缩放），`depth_distillation_step`, `DepthDistillationTrainer` |
| 35 | **CUDA L2 Cache Persistence** | *CUDA C++ Programming Guide — L2 Cache Access Management (`cudaAccessPolicyWindow` / `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`)* | NVIDIA Developer Documentation | CUDA 11.0+ (SM 8.0+) | `https://docs.nvidia.com/cuda/cuda-c-programming-guide/#l2-cache-access-management` | L0 `L2AccessProperty`, `L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`; L5 `GpuL2HardwareProfile`, `LoopedL2ResidencyPlanner` |

---

## 3. Layer 0：硬件 L2 缓存持久驻留锁定（`synop-hal`）

### 研究与硬件依据
- **规范来源**：Ampere（SM 8.0）及更新架构 GPU 上的 NVIDIA CUDA 11.0+ L2 缓存访问管理（`cudaAccessPolicyWindow`、`CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`、`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`、`cuCtxResetPersistingL2Cache`）。
- **核心洞见**：权重共享的循环核心与全局共享 FFN 池（`SharedMemoryFfnPool`、`Dory2Llm::recurrent_layers`）在第 $k = 1, 2, \dots, K$ 次循环中反复读取同一批权重张量。预留持久 L2 缓存保留区并将权重缓冲区标记为 `Persisting`，同时对流式激活值使用 `Streaming`，即可将热点权重留在片上 L2 SRAM（5–24 TB/s）中，避免在第 $2 \dots K$ 次循环中反复从 HBM/GDDR（1–8 TB/s）重新抓取。

### 逐对象拆解（`crates/synop-hal/src/`）

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 1 | `L2AccessProperty` | `enum` (`#[repr(i32)]`) | `crates/synop-hal/src/core/types.rs` |
| 2 | `L2CacheCapabilities` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 3 | `L2AccessPolicyWindow` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 4 | `HardwareDevice` L2 Persistence API | `trait` 方法 + `CudaDevice` 实现 | `crates/synop-hal/src/core/device.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs` |
| 5 | `StreamL2PinGuard<'a>` | `struct` (RAII) | `crates/synop-hal/src/core/device.rs` |

#### 1. `L2AccessProperty`（`synop_hal::L2AccessProperty`）
- **定义**：与 CUDA `CUaccessProperty` 严格对齐的 `#[repr(i32)]` 4 字节 ABI 锁定枚举：`Normal = 0`（默认）、`Streaming = 1`、`Persisting = 2`。
- **不变量与跨层角色**：在编译期验证 `size_of::<L2AccessProperty>() == 4`，并在 `accel/cuda/driver/ffi_vtable.rs` 内直接映射至 `CU_ACCESS_PROPERTY_*`。

#### 2. `L2CacheCapabilities`（`synop_hal::L2CacheCapabilities`）
- **字段**：`l2_cache_bytes: usize`、`max_persisting_l2_bytes: usize`、`max_access_policy_window_bytes: usize`、`supports_l2_pinning: bool`。
- **构造与探测**：`L2CacheCapabilities::unsupported_with_l2(l2_bytes)` 为 CPU、Metal 或 SM80 之前的后端提供安全回退。在 CUDA 后端上，`CudaDevice` 会探测 `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` 与 `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE`，并设置 `supports_l2_pinning = vtable.supports_l2_persistence_api() && max_persisting_l2_bytes > 0 && max_access_policy_window_bytes > 0`。
- **跨层角色**：由 Layer 5 的 `GpuL2HardwareProfile::from_hal_capabilities` 与 `LoopedL2Plan::try_pin_buffer` 消费。

#### 3. `L2AccessPolicyWindow`（`synop_hal::L2AccessPolicyWindow`）
- **字段**：`base_ptr: u64`、`num_bytes: usize`、`hit_ratio: f32`、`hit_prop: L2AccessProperty`、`miss_prop: L2AccessProperty`。
- **方法与不变量**：
  - `persisting(base_ptr, num_bytes, hit_ratio) -> HalResult<Self>`：将 `hit_prop = Persisting` 且 `miss_prop = Streaming`；当 `num_bytes > 0 && base_ptr == 0` 时返回 `HalError::NullPointer`，并拒绝非有限值或超出 `[0.0, 1.0]` 范围的 `hit_ratio`。
  - `disabled() -> Self`：官方 CUDA 重置窗口（`num_bytes = 0`、`Normal`/`Normal`）。
  - `validate() -> HalResult<()>`：根据 CUDA 规范额外禁止 `miss_prop == Persisting`。
  - `is_disabled() -> bool`：返回 `self.num_bytes == 0`。

#### 4. `HardwareDevice` L2 持久驻留 Trait API 与 `CudaDevice` 分发
- **Trait 方法（`crates/synop-hal/src/core/device.rs`）**：
  - `l2_cache_capabilities(&self) -> L2CacheCapabilities`
  - `set_persisting_l2_cache_size(&self, bytes: usize) -> HalResult<usize>`
  - `reset_persisting_l2_cache(&self) -> HalResult<()>`
  - `set_stream_l2_access_window(&self, stream: &dyn ExecutionStream, window: &L2AccessPolicyWindow) -> HalResult<()>`
  - `clear_stream_l2_access_window(&self, stream: &dyn ExecutionStream) -> HalResult<()>`（默认提交 `L2AccessPolicyWindow::disabled()`）。
- **CUDA 驱动绑定（`crates/synop-hal/src/accel/cuda/driver/backend.rs`）**：在调用 `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)` 前将 `bytes` 裁剪至 `max_persisting_l2_bytes`，调用 `cuCtxResetPersistingL2Cache()`，并在打包 64 字节 `CuStreamAttrValue` 供 `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)` 调用前校验 `window.num_bytes <= max_access_policy_window_bytes`。

#### 5. `StreamL2PinGuard<'a>`（`synop_hal::StreamL2PinGuard`）
- **字段（私有）**：`device: &'a dyn HardwareDevice`、`stream: &'a dyn ExecutionStream`、`window: L2AccessPolicyWindow`、`active: bool`。
- **方法与 RAII 不变量**：`StreamL2PinGuard::pin(device, stream, window)` 在 `stream` 上安装访问窗口；`window()` 与 `is_active()` 用于检查当前状态；`release(self) -> HalResult<()>` 显式清除窗口并解除 `Drop`；`Drop` 确保即便发生提前错误返回也会自动调用 `clear_stream_l2_access_window`，避免残留的持久缓存行污染后续非循环内核。

---

## 4. Layer 1：混合循环、循环条件化与离散扩散内核（`synop-compute`）

### 研究依据与核心数学原理
- **DeltaProduct（`arXiv:2502.10297`，Siems et al. 2025）**：标准 DeltaNet 每个 Token 仅执行一次秩-1 在线梯度步。DeltaProduct 将其推广为每个 Token 执行 $n_h \ge 1$ 个连续秩-1 Householder 微步，构成对角加秩-$n_h$ 的状态转移算子 $\prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$。允许 $\beta_{t,j} \in (0, 2)$（`allow_neg_eigval = true`）可引入负特征值（当 $\beta \to 2$ 时逼近 Householder 反射），从而实现精确的有限群状态追踪与更强的长度外推能力。
- **DiT AdaLN（`arXiv:2212.09748`，Peebles & Xie 2023）与 Dory 2.0（`research.nvidia.com/labs/nemotron/dory2.0/`）**：按循环索引条件化需要在 RMSNorm 之上施加仿射调制（`adaln_rmsnorm`），并在循环边界处执行平滑的残差状态插值（`adaptive_delta_state_update`）。
- **离散扩散注意力与置信度（`arXiv:2502.09992`、`arXiv:2503.09573`、`arXiv:2511.08923`）**：将 Causal、Bidirectional、Sliding-Window、Block-Diffusion（BD3-LM）与 TiDAR Hybrid Prefix-Causal + Block-Bidirectional 五种掩码统一至单个设备驻留在线 Softmax 内核中，彻底消除 DLM 推理热路径上的宿主机-设备同步开销。

### 逐对象拆解（`crates/synop-compute/src/`）

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 6 | `gated_deltaproduct_recurrence` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 7 | `adaln_rmsnorm` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 8 | `adaptive_delta_state_update` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 9 | `BlockDiffMaskTag` | `enum` (`#[repr(u32)]`) | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 10 | `block_diffusion_attn_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 11 | `dlm_token_confidence_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 12 | `concat_last_dim_2d_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |

#### 6. `gated_deltaproduct_recurrence`（`synop_compute::gated_deltaproduct_recurrence`）
- **签名与张量契约**：输入 `q: [B, S, H_k, D_k]`、`k: [B, S, n_h, H_k, D_k]`、`v: [B, S, n_h, H_v, D_v]`、`a: [B, S, H_v]`、`b: [B, S, n_h, H_v]`、`a_log: [H_v]`、`dt_bias: [H_v]`、`allow_neg_eigval: bool`、`&mut state: [B, H_v, D_k, D_v]`（稠密 `F32`，可变，满足 `H_v % H_k == 0` 且 `n_h >= 1`）；返回 `[B, S, H_v, D_v]`。
- **精确递推式**：对每个 Token $t \in [0, S)$ 以及映射到键头 $h_k = \lfloor h_v / (H_v / H_k) \rfloor$ 的值头 $h_v$：
  $$g_t = -\exp(a_{\log}[h_v]) \cdot \operatorname{softplus}(a_{t,h_v} + b_{\Delta t}[h_v]), \qquad S \leftarrow \exp(g_t)\, S$$
  对 $j = 0 \dots n_h - 1$：
  $$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + 10^{-6}}}, \quad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2 & \text{if } \texttt{allow\_neg\_eigval} \\ 1 & \text{otherwise} \end{cases}, \quad S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}(v_{t,j} - S^\top \hat{k}_{t,j})\right)^\top$$
  $$y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}\,\sqrt{D_k}}\right)$$
- **分发与跨层角色**：支持 `NativeCuda`（`hcuda::cuda_gated_deltaproduct_recurrence`）、`NativeCpu` 与 `HostBridged`，驱动 `SynOP-Serve` 中的 `Dory2GatedDeltaProductLayer`。

#### 7. `adaln_rmsnorm`（`synop_compute::adaln_rmsnorm`）
- **签名与张量契约**：`x: [..., D]`、`weight: [D]`、可广播的 `scale` 与 `shift`（`[D]` 或 `[..., D]`），有限值 `eps >= 0.0`（稠密 `F32`）。
- **公式**：
  $$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2, -1) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$
- **不变量与跨层角色**：当 `scale`/`shift` 为单行时，经由 `resolve_adaln_modulation` 解析逐行调制与广播调制而不产生多余内存分配。由 L3 `LoopedDiTBlock` 与 `SynOP-Serve` `Dory2AdaLn` 消费。

#### 8. `adaptive_delta_state_update`（`synop_compute::adaptive_delta_state_update`）
- **签名与张量契约**：`state: [..., D]`、`proposal: [..., D]`、`gate_logits: [..., 1 | D]`、`base_alpha_raw: [1 | D]`（稠密 `F32`）。
- **公式**：
  $$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$
  其中 $\operatorname{softplus}(u)$ 在 $u > 20$ 时平滑切换为 $u$、在 $u < -20$ 时切换为 $e^u$，以防止浮点上溢或下溢。
- **跨层角色**：驱动 `SynOP-Serve::Dory2StateUpdate` 中的循环接缝状态转移。

#### 9. `BlockDiffMaskTag`（`synop_compute::BlockDiffMaskTag`）
- **变体（`#[repr(u32)]`）**：
  - `Causal = 0`：$k_j \le q_i$
  - `Bidirectional = 1`：全量双向可见（LLaDA / Dream / DFlash）
  - `SlidingWindow = 2`：$k_j \le q_i < k_j + \text{param0}$
  - `BlockDiffusion = 3`：$\lfloor k_j / B \rfloor \le \lfloor q_i / B \rfloor$，其中 $B = \text{param0}$（BD3-LM / DiffusionGemma）
  - `HybridPrefixBidirectional = 4`：TiDAR 掩码——在前缀 $[0, P)$（$P = \text{param0}$）上采用因果注意力，而后缀 Token $q_i \ge P$ 对干净前缀 $[0, P)$ 采用因果注意力、在长度为 $\text{param1}$ 的后缀块内采用块双向注意力。

#### 10. `block_diffusion_attn_fwd`（`synop_compute::block_diffusion_attn_fwd`）
- **签名与张量契约**：`q: [B, H_q, S_q, D_k]`、`k: [B, H_kv, S_k, D_k]`、`v: [B, H_kv, S_k, D_v]`（`H_q % H_kv == 0`）、`mask: BlockDiffMaskTag`、`param0`、`param1`、`softcap: f32`；返回 `(out: [B, H_q, S_q, D_v], lse: [B, H_q, S_q])`。
- **不变量与跨层角色**：在 CUDA NVRTC（`synop_block_diffusion_attn_fwd`）或 CPU 上执行带可选 `softcap * tanh(score / softcap)` 的在线 Softmax。驱动 L3 `DFlashBlockDiffusionDrafter` 与 `SynOP-Serve::DiffusionAdaptiveLlm`。

#### 11. `dlm_token_confidence_fwd`（`synop_compute::dlm_token_confidence_fwd`）
- **签名与输出**：接收 `logits: [N, V]` 或 `[B, S, V]` 以及 `temperature: f32`（下界裁剪至 $\ge 10^{-4}$）；返回 4 个设备驻留张量：`(pred_ids: I32, conf: F32, margin: F32, entropy: F32)`，在单次融合 CUDA NVRTC 遍历（`synop_dlm_token_confidence_fwd`）中同时计算 argmax Token ID、最大概率 $p_{(1)}$、Top-2 边际差 $p_{(1)} - p_{(2)}$ 与香农熵 $-\sum_v p_v \ln p_v$。
- **跨层角色**：消除 L3 `DiscreteDiffusionScheduler`、L3 `MtpModuleChain` / `DFlashBlockDiffusionDrafter` / `DSparkConfidenceDrafter` 以及 `SynOP-Serve::DiffusionAdaptiveLlm` 中的 `[B, S, V]` 宿主机回读开销。

#### 12. `concat_last_dim_2d_fwd`（`synop_compute::concat_last_dim_2d_fwd`）
- **签名与角色**：设备驻留的二维末维拼接算子 `a: [N, Da], b: [N, Db] -> [N, Da + Db]`（`synop_concat_last_dim_2d_fwd`），消除 L3 `MtpDepthHead` 与 `DSparkConfidenceDrafter` 内部的宿主机往返传输。

*（`hybrid_ops.rs` 中同样被 `Dory2Llm` 调用的辅助 L1 混合内核还包括：用于原地 `[B, C, K-1]` 深度可分离因果卷积加 SiLU 的 `causal_conv1d_silu`，以及用于 SiLU 门控 RMSNorm 输出投影的 `rmsnorm_gated`。）*

---

## 5. Layer 3：循环 Transformer、循环扩散与 Intern-S2-Mobius（`synop-nn`）

### 5.1 权重共享循环深度 Transformer（`crates/synop-nn/src/looped_transformer.rs`）

- **研究论文**：
  - **ACT**（*Adaptive Computation Time for Recurrent Neural Networks*，Graves 2016，`arXiv:1603.08983`）：逐计算步的标量停机概率 $p_k = \sigma(w_h^\top h_k + b_h)$，当 $\sum_{j \le k} p_j \ge 1 - \epsilon$ 时停止循环，并以余项权重 $R = 1 - \sum_{j < k} p_j$ 输出凸加权状态 $y = \sum_k w_k h_k$。
  - **Universal Transformers**（Dehghani et al.，ICLR 2019，`arXiv:1807.03819`）：权重共享的并行自注意力 + FFN 模块结合步长坐标嵌入与 ACT 停机机制沿深度方向迭代执行。
  - **Huginn-0125**（*Scaling up Test-Time Compute with Latent Reasoning*，Geiping et al. 2025，`arXiv:2502.05171`）：采用 `prelude -> K × shared core -> coda` 结构并引入输入重注入适配器，在连续潜空间中扩展测试时计算量。
  - **Ouro**（*Scaling Latent Reasoning via Looped Language Models*，Zhu et al. / ByteDance Seed 2025，`arXiv:2510.25741`）：在 7.7T Token 上预训练的 LoopLM，结合门控循环深度与熵正则化深度分配机制。

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 13 | `InputInjectionMode` | `enum` | `crates/synop-nn/src/looped_transformer.rs` |
| 14 | `LoopedTransformerConfig` | `struct` | `crates/synop-nn/src/looped_transformer.rs` |
| 15 | `LoopedTransformerBlock` | `struct` (`Module`, `PortModule`) | `crates/synop-nn/src/looped_transformer.rs` |

#### 13. `InputInjectionMode`（`synop_nn::InputInjectionMode`）
- **变体**：
  - `None`：纯循环残差 $h_{\text{in}} = h_k$。
  - `Additive`：Universal Transformer / Inkling Mini 输入锚定，当 $k > 0$ 时 $h_{\text{in}} = h_k + x_0$。
  - `Gated`：Huginn/Ouro 凸锚定门控，当 $k > 0$ 时 $g = \sigma(W_g h_k)$、$h_{\text{in}} = g \odot h_k + (1 - g) \odot x_0$。

#### 14. `LoopedTransformerConfig`（`synop_nn::LoopedTransformerConfig`）
- **字段**：`d_model`、`d_ff`、`min_loops`、`max_loops`、`input_injection: InputInjectionMode`、`use_step_embedding: bool`、`halting_threshold: Option<f32>`、`norm_eps: f32`。
- **预设**：`inkling_mini(d_model, d_ff, max_loops)`（`Additive`、`use_step_embedding = true`、`halting_threshold = Some(0.92)`）与 `huginn_gated(d_model, d_ff, max_loops)`（`Gated`、`halting_threshold = None`）。

#### 15. `LoopedTransformerBlock`（`synop_nn::LoopedTransformerBlock`）
- **字段**：`cfg`、`prelude_proj: Linear`、`recurrent_body: Vec<HybridSequenceBlock>`、`injection_gate: Option<Linear>`、`halting_gate: Option<Linear>`、`coda_norm: RmsNorm`。
- **端口与方法**：导出 `PORT_LOOP_STEPS = "loop_steps"`。在 `recurrent_body` 中接受任意 `Vec<Arc<dyn SequenceMixer>>`（Softmax GQA/MLA、LinearAttention GDN/KDA 或 SSM `SsmBlock`），参数量严格保持 $O(1)$ 而与 `max_loops` 无关。`forward_looped_with_overlay` 依次执行前导投影 $x_0$、逐循环步输入锚定、正弦循环步嵌入 $e_k$（`NoiseFlowScheduler::sinusoidal_timestep_embedding`，基准周期 `1_000.0`）、共享 `recurrent_body` 遍历、可选的 ACT 停机累积（`mean_dim(h, 1)` -> `halting_gate` -> `Sigmoid`，在满足 `k + 1 >= min_loops && cum_halt + p_k >= thresh` 时停止）以及 `coda_norm`，并在每次迭代中透传 `ParamOverlay`（LoRA/QLoRA）。

---

### 5.2 循环视觉扩散、双循环状态传递与无缝视频循环（`crates/synop-nn/src/looped_diffusion_mobius.rs`）

- **研究论文**：
  - **Looped-DiT**（Chng et al.，Sep 2026，`arXiv:2609.40305`）：在每个去噪步内将权重共享的 DiT 模块迭代执行 $K$ 次，引入**自调制注意力（Self-Modulating Attention）**防止跨循环特征坍缩，并对全部 $K$ 次输出施加**中间循环深度监督**。
  - **LoopMDM**（*Looped Diffusion Language Models*，Lee et al.，May 2026，`arXiv:2605.26106`）与 **Don't Restart the Loop**（Angelis et al.，Dec 2026，`arXiv:2612.24815`）：跨外部去噪时间步 $t$（**水平传递，horizontal carry**）与内部深度迭代 $k$（**垂直传递，vertical carry**）保留内部潜状态，而非在每个去噪步重新清零隐状态。
  - **Mobius Video Looping**（*Mobius: Text to Seamless Looping Video Generation via Latent Shift*，Bi et al.，SIGGRAPH / Feb 2025，`arXiv:2502.20307`）：免训练的跨去噪步循环帧移位策略，使起止帧轮流处于内部感受野中，从而彻底消除时序循环接缝。

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 16 | `LoopedDiTConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 17 | `LoopedDiTBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 18 | `DualLoopStateCarry` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 19 | `LatentCycleShiftSchedule` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 16. `LoopedDiTConfig`（`synop_nn::LoopedDiTConfig`）
- **字段**：`d_model`、`d_cond`、`n_heads`、`n_kv_heads`、`d_ff`、`use_swiglu: bool`、`qk_norm: bool`、`mask_mode: AttentionMaskMode`、`pos_encoding: PositionEncodingKind`、`norm_eps: f32`。`standard()` 构造启用 Bidirectional、SwiGLU 与 QK-Norm 的标准配置。

#### 17. `LoopedDiTBlock`（`synop_nn::LoopedDiTBlock`）
- **字段**：`cfg`、`norm1_weight`、`norm2_weight`、`ada_ln_proj: Linear`（`d_cond -> 6 * d_model`）、`self_attn: UniversalAttention`、`self_mod_gate: Linear`、`mlp_gate: Option<Linear>`、`mlp_up: Linear`、`mlp_down: Linear`。
- **方法与数学不变量**：
  - `zero_init_adaln(&mut self, ctx)`：将 `ada_ln_proj` 的权重与偏置清零，实现精确的 AdaLN-Zero 恒等初始化（`arXiv:2212.09748`）。
  - `forward_single_loop_with_overlay`：将 `SiLU(cond_k)` 投影切分为 6 份（`shift_msa`、`scale_msa`、`tanh(gate_msa)`、`shift_mlp`、`scale_mlp`、`tanh(gate_mlp)`），执行 Layer 1 `adaln_rmsnorm`，施加**自调制注意力**（$\text{attn\_mod} = \text{attn\_raw} \odot \sigma(W_{\text{sm}} h_{\text{mod1}})$）及 `gated_residual`，随后执行 FFN 前置 `adaln_rmsnorm` + SwiGLU/GELU FFN + `gated_residual`。
  - `forward_looped` / `forward_looped_with_overlay`：执行 $K = \text{cond\_per\_loop.len()}$ 次权重共享迭代，并在 `collect_deep_supervision == true` 时收集全部 $K$ 个中间隐状态用于深度监督。

#### 18. `DualLoopStateCarry`（`synop_nn::DualLoopStateCarry`）
- **字段**：`d_model`、`norm_eps`、`cur_norm: RmsNorm`、`horiz_norm: RmsNorm`、`vert_norm: RmsNorm`、`horiz_gate_proj: Linear`（`2D -> D`）、`vert_gate_proj: Linear`（`2D -> D`）。
- **方法与数学不变量**：`carry_step` / `carry_step_with_overlay` 接受二维 `[N, D]` 或三维 `[B, S, D]` 的 `h_cur` 以及可选的 `h_prev_step_opt`（水平轴 $t$）与 `h_prev_loop_opt`（垂直轴 $k$）。每个激活轴执行凸 sigmoid 插值：
  $$g = \sigma\!\left(W \left[\operatorname{RMSNorm}(h_{\text{acc}});\,\operatorname{RMSNorm}(h_{\text{prev}})\right] + b\right) \in (0, 1), \qquad h_{\text{acc}} \leftarrow h_{\text{acc}} + g \odot (h_{\text{prev}} - h_{\text{acc}})$$
  保证精确的不动点保持性（$h_{\text{prev}} = h_{\text{acc}} \implies \text{output} = h_{\text{acc}}$）以及跨任意 $t \times k$ 轨迹的严格幅值有界性。由 `SynOP-Serve::DiffusionAdaptiveLlm` 在 `loop_mdm` 与 `dloop_dlm` 变体中消费。

#### 19. `LatentCycleShiftSchedule`（`synop_nn::LatentCycleShiftSchedule`）
- **字段**：`num_frames: usize`、`stride: usize`。
- **方法与精确可逆性**：
  - `step_shift_offset(step_idx, num_frames, stride)`：防溢出的 `u128` 模乘运算 `(step_idx * stride) % num_frames`。
  - `shift_frames(ctx, video_latent, shift_offset)` / `unshift_frames(ctx, shifted, shift_offset)`：在四维 `[B, F, S, D]` 视频潜张量上分别调用 `roll(ctx, tensor, -k, 1)` 与 `roll(ctx, tensor, +k, 1)`，使得 `out[:, f, :, :] == x[:, (f + k) % F, :, :]` 且按位精确满足 `unshift(shift(x, k), k) == x`。
  - 实例辅助方法：`offset_at`、`shift_at_step`、`unshift_at_step`。

---

### 5.3 知识-推理解耦：Intern-S2-Mobius（`crates/synop-nn/src/looped_diffusion_mobius.rs`）

- **研究论文**：*Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning*（Shanghai AI Laboratory，Aug 2026，`arXiv:2608.14290`）。
- **核心洞见**：标准 Transformer 将事实记忆（逐层 FFN）与组合推理（逐层自注意力）紧密耦合。Mobius-v0 / Intern-S2-Mobius 将二者彻底解耦为：**（1）单个全局共享的稀疏路由 FFN 记忆池**、**（2）$M$ 个相互独立的自注意力推理器（Attention Reasoner）**（通过隐状态载体迭代查询共享池），以及**（3）间接反向残差（Indirect Backward Residual）**（使深层阶段能够回访浅层表征，反之亦然）。据报道，其仅用 62.6% 的训练数据即可匹敌 7B 稠密 Transformer，并在 35B 规模下通过动态潜空间推理实现近 $4\times$ 的端到端加速。

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 20 | `SharedMemoryFfnPool` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 21 | `MobiusBackwardResidual` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 22 | `MobiusAttentionReasoner` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 23 | `MobiusDecoupledConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 24 | `MobiusReasoningOutput` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 25 | `MobiusDecoupledBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 20. `SharedMemoryFfnPool`（`synop_nn::SharedMemoryFfnPool`）
- **字段**：`d_model`、`d_ff`、`num_experts`、`top_k`、`norm: RmsNorm`、`router: Linear`、`expert_bank: SwiGluExpertBank`。
- **方法与不变量**：`query_memory` / `query_memory_with_overlay` 对输入 `[N, D]` 或 `[B, S, D]` 执行归一化，计算覆盖 `num_experts` 的 softmax 路由并重归一化 top-`k` 概率，经由 Layer 1 `moe_topk_permute_fwd` -> `SwiGluExpertBank::forward_grouped_with_overlay` -> `moe_unpermute_combine_fwd` 分发分组 SwiGLU 专家，最终返回 `(memory_output, selected_expert_ids)`。`expert_load_histogram` 统计路由负载均衡分布。封装于 `Arc<SharedMemoryFfnPool>` 中，使所有块与全部 $M$ 个推理器共享同一块物理权重板（零冗余副本、支持 L2 锁定）。

#### 21. `MobiusBackwardResidual`（`synop_nn::MobiusBackwardResidual`）
- **字段**：`d_model`、`capacity`、`norm_eps`、`carrier_norm: RmsNorm`、`query_proj: Linear`、`carrier_proj: Linear`、`bwd_gate_proj: Linear`（`2D -> D`），私有字段 `carriers: Vec<DenseTensor>`、`ring_cursor: usize`。
- **方法与数学不变量**：维护一个有界载体环形缓冲区；当 `capacity >= 2` 时，槽位 `0` 固定锚定浅层表征，槽位 `1..capacity` 循环覆写深层状态（`push_carrier`、`clear_carriers`、`carrier_count`、`carriers`、`step_and_fuse`）。`fuse_with_carriers` 在已存储载体上计算基于内容寻址的软注意力并执行门控残差注入：
  $$\alpha_i = \operatorname{softmax}_i\!\left(\frac{\langle W_q h_{\text{cur}},\,\operatorname{RMSNorm}(c_i)\rangle}{\sqrt{D}}\right), \qquad m = \sum_i \alpha_i c_i$$
  $$h_{\text{out}} = h_{\text{cur}} + \sigma\!\left(W_g [h_{\text{cur}};\, m]\right) \odot W_p(m)$$

#### 22. `MobiusAttentionReasoner`（`synop_nn::MobiusAttentionReasoner`）
- **字段**：`norm: RmsNorm`、`self_attn: UniversalAttention`。
- **方法**：`forward_with_overlay` 执行 Pre-RMSNorm GQA 自注意力与残差相加 $h \leftarrow h + \operatorname{Attn}(\operatorname{RMSNorm}(h))$。每个推理器拥有各自独立的注意力参数，同时共享查询同一个 FFN 记忆池。

#### 23. `MobiusDecoupledConfig`（`synop_nn::MobiusDecoupledConfig`）
- **字段**：`d_model`、`d_ff`、`n_heads`、`n_kv_heads`、`num_reasoners`（$M$）、`num_memory_experts`、`memory_top_k`、`carrier_capacity`、`qk_norm`、`mask_mode`、`pos_encoding`、`norm_eps`。`standard(...)` 默认设置 `carrier_capacity = num_reasoners.max(2) + 1`。

#### 24. `MobiusReasoningOutput`（`synop_nn::MobiusReasoningOutput`）
- **字段**：`hidden: DenseTensor`、`loop_states: Vec<DenseTensor>`（每个外层推理周期后的隐状态快照）、`expert_routing_history: Vec<Vec<usize>>`（每个 `(loop, reasoner)` 的专家选择记录）、`carrier_snapshots: Vec<DenseTensor>`。

#### 25. `MobiusDecoupledBlock`（`synop_nn::MobiusDecoupledBlock`）
- **字段**：`cfg: MobiusDecoupledConfig`、`reasoners: Vec<MobiusAttentionReasoner>`、`shared_memory: Arc<SharedMemoryFfnPool>`、`backward_residual: MobiusBackwardResidual`。
- **构造与执行**：`new()` 分配全新的共享池；`with_shared_memory()` 在多个块间绑定外部共享的 `Arc<SharedMemoryFfnPool>`。`forward_reasoning` / `forward_reasoning_with_overlay` 先用 `x` 初始化本地载体库的 0 号槽位，再运行 `num_loops` 个推理周期；每个周期内，所有推理器 $r \in 0..M$ 依次执行 **（1）** 自注意力推理 -> **（2）** `shared_memory.query_memory_with_overlay` 残差更新 -> **（3）** `backward_residual.fuse_with_carriers` 与载体环写入。

---

## 6. Layer 3：离散扩散语言模型（`synop-nn::discrete_diffusion`）

### 研究依据与核心数学原理
- **MDLM（`arXiv:2406.07524`，Sahoo et al.，NeurIPS 2024）**：推导出简化版 Rao-Blackwell 化连续时间吸收态掩码扩散 ELBO，以权重 $w(t) = |\alpha'_t| / (1 - \alpha_t)$ 加权掩码交叉熵损失。
- **LLaDA（`arXiv:2502.09992`，Nie et al. 2025）**：采用线性吸收噪声 $\alpha_t = 1 - t$ 与 ELBO 权重 $1/t$、均匀商余分配表 `get_num_transfer_tokens`、低置信度（Low-Confidence）去掩码以及半自回归分块（Semi-Autoregressive Block）解码。
- **Dream 7B（`arXiv:2508.15487`，Ye et al. 2025）**：开源 7B 离散扩散大语言模型，利用 Top-2 概率边际差（`TopKMargin`）与基于熵的去掩码调度。
- **Block Diffusion / BD3-LM（`arXiv:2503.09573`，Arriola et al.，ICLR 2025 Oral）**：将序列划分为块——块间采用因果注意力（支持任意长度生成与 KV 缓存），块内采用双向注意力。
- **TiDAR（`arXiv:2511.08923`，Liu et al. / NVIDIA 2025）**：*"Think in Diffusion, Talk in Autoregression"*——在 `HybridPrefixBidirectional` 掩码下通过单次前向传播，同步在干净前缀上以自回归方式验证先前草拟的 Token，并在后缀上以掩码扩散方式并行草拟下一块，采用联合 AR + 扩散目标进行训练。

### 逐对象拆解（`crates/synop-nn/src/discrete_diffusion.rs`）

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 26 | `token_distribution_entropy` | `fn` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 27 | `DiscreteNoiseSchedule` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 28 | `RemaskPolicy` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 29 | `UnmaskStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 30 | `TiDarJointLossReport` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 31 | `TiDarDualStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 32 | `DiscreteDiffusionScheduler` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |

#### 26. `token_distribution_entropy`（`synop_nn::token_distribution_entropy`）
- 通过 `synop_math::probability::shannon_entropy` 在 `f64` 精度下计算以 nat 为单位的精确香农熵（$H(p) = -\sum_v p_v \ln p_v$），再转换为 `f32`。

#### 27. `DiscreteNoiseSchedule`（`synop_nn::DiscreteNoiseSchedule`）
- **变体**：`LinearMask { min_t }`、`CosineMask { min_t }`、`LogLinear { eps }`。
- **方法**：
  - `mask_prob(t)`：分别返回 $t$（`LinearMask`）、$1 - \cos^2(\frac{\pi}{2} t)$（`CosineMask`）或 $\varepsilon + (1 - \varepsilon) t$（`LogLinear`）。
  - `elbo_weight(t)`：精确的连续时间 ELBO 重要性权重 $1/t$（`LinearMask`）、$\operatorname{clamp}(\frac{\pi \sin(\frac{\pi}{2}t)\cos(\frac{\pi}{2}t)}{1 - \cos^2(\frac{\pi}{2}t)}, 0.1, 100.0)$（`CosineMask`）或 $\frac{1}{\varepsilon + (1-\varepsilon)t}$（`LogLinear`）。

#### 28. `RemaskPolicy`（`synop_nn::RemaskPolicy`）
- **变体**：
  - `LowConfidence`：LLaDA 旗舰策略——对最大概率最高的 top-$k$ 个位置去掩码。
  - `TopKMargin`：Dream/DiffusionGemma 策略——对 Top-2 概率边际差 $p_{(1)} - p_{(2)}$ 最大的 top-$k$ 个位置去掩码。
  - `EntropyThreshold { max_entropy, min_unmask_per_step }`：自适应并行去掩码，将所有熵满足 $\le \text{max\_entropy}$ 的掩码 Token 一并去掩码（并保证每步至少去掩码 `min_unmask_per_step` 个）。
  - `Random`：基于无状态 `Philox4x32` 的均匀随机去掩码。
  - `SemiArBlock { block_size }`：通过 `LowConfidence` 优先完成最左侧未完成的长度为 `block_size` 的块，随后推进块级 KV 缓存。

#### 29. `UnmaskStepOutcome`（`synop_nn::UnmaskStepOutcome`）
- **字段**：`next_tokens: Vec<Vec<u32>>`、`confidences: Vec<Vec<f32>>`、`newly_unmasked_total: usize`、`remaining_masks_total: usize`。

#### 30. `TiDarJointLossReport`（`synop_nn::TiDarJointLossReport`）
- **字段**：`total_loss`、`ar_prefix_ce`、`diffusion_block_ce`、`masked_tokens_evaluated`。

#### 31. `TiDarDualStepOutcome`（`synop_nn::TiDarDualStepOutcome`）
- **字段**：`accepted_count: usize`、`committed_tokens: Vec<u32>`（已接受 Token + 1 个有保障的 AR 奖励/纠错 Token）、`next_draft_block: Vec<u32>`、`next_draft_confidences: Vec<f32>`。

#### 32. `DiscreteDiffusionScheduler`（`synop_nn::DiscreteDiffusionScheduler`）
- **字段与预设**：`mask_token_id: u32`、`vocab_size: usize`、`schedule: DiscreteNoiseSchedule`、`remask_policy: RemaskPolicy`、`temperature: f32`。预设：`llada_default`、`diffusion_gemma_default`、`tidar_default`。
- **方法与确定性不变量**：
  - `get_num_transfer_tokens(n_masked, steps)`：精确的 LLaDA 均匀商余分配预算（`base + (i < rem)`）。
  - `forward_corrupt_tokens` / `forward_corrupt_batch`：基于域分离的无状态 L0 `Philox4x32`（`RngDomain::DLM_CORRUPT`）加噪，当 `t > 0` 时通过无偏 Lemire 采样（`sample_bounded_u64`）确保至少有 1 个后缀 Token 被掩码。
  - `compute_masked_diffusion_elbo_loss`：精确计算 $\mathcal{L} = \frac{w(t)}{|\mathcal{M}_t|}\sum_{i \in \mathcal{M}_t} -\ln p_\theta(x_0^i \mid x_t)$。
  - `compute_tidar_joint_loss`：联合计算 $\lambda_{\text{ar}} \mathcal{L}_{\text{AR}}([0..P-1]) + \lambda_{\text{diff}} w(t) \mathcal{L}_{\text{diff}}([P..S])$。
  - `reverse_unmask_step`：调用 L1 `dlm_token_confidence_fwd`，经由带 softmax 前 `[MASK]` 抑制的 `sample_gumbel_max_logits`（`RngDomain::DLM_SAMPLE`）进行采样，并应用 `remask_policy`。
  - `tidar_verify_and_draft_step`：在同一次前向传播中，于前缀位置 $[0..P)$ 执行无损 53-bit `Philox4x32` 拒绝采样（`RngDomain::SPEC_VERIFY`）及精确 Leviathan 残差采样（`sample_lossless_residual_f64`），同时从后缀位置 $[P..S)$ 采样下一组并行扩散草稿块。

---

## 7. Layer 3：投机草稿 SPI 与 NAVER DLoop（`synop-nn::speculative_draft`）

### 研究依据与核心数学原理
- **投机解码（`arXiv:2211.17192`，Leviathan et al.，ICML 2023；`arXiv:2302.01318`，Chen et al. 2023）**：以概率 $\min(1, p(x_k)/q(x_k))$ 接受草稿 Token $x_k$，若拒绝则从 $\operatorname{norm}(\max(0, p - q))$ 中重采样，保证与目标分布按位严格等价，期望接受 Token 数为 $E[A(L)] = 1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} \alpha_j$。
- **多 Token 预测（`arXiv:2404.19737`，Gloeckle et al.，ICML 2024；`arXiv:2412.19437`，DeepSeek-V3）**：DeepSeek-V3 将顺序 MTP 模块串联为 $h^{(k)} = \operatorname{MTP}_k(\operatorname{RMSNorm}(h^{(k-1)}), \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k})))$，共享 `embed_tokens` 与 `lm_head`，同时支撑训练辅助损失与多 Token 投机草拟。
- **DFlash（`arXiv:2602.06036`，Chen, Liang & Liu，UCSD 2026）**：以轻量级单遍非因果块扩散草稿器替代顺序自回归草拟，借助**目标多层 KV 注入（Target Multi-Layer KV Injection）**条件化生成（`drafter_forward_passes == 1`）。
- **DSpark（`arXiv:2607.05147`，Cheng, Yu, Shao et al.，PKU / DeepSeek-AI 2026）**：将紧凑型半自回归门控 RNN 草稿器与**校准接受置信度头**及**硬件感知调度器**结合，动态选择最优验证长度 $L^\star = \arg\max_L \frac{E[A(L)]}{T_{\text{draft}}(L) + T_{\text{ver}}(L)}$。
- **NAVER AI Lab DLoop（`arXiv:2610.07659`，Gu, Heo, Jun, Kang, Lee, Yun & Han，Oct 2026）**：在草稿模型接受率较高时，通过草稿器自身末层隐状态 $\tilde{h}$ 在阶段置信度满足 $c_s \ge \tau$ 时**连续串联多个未验证草稿阶段**以消除冗余的目标模型验证，并结合零额外参数的**循环感知训练（loop-aware training）**覆盖未验证自隐状态展开（在 EAGLE-3、DFlash、Domino、DSpark 与 MTP 上实现 5%–41% 无损加速）。

### 逐对象拆解（`crates/synop-nn/src/speculative_draft.rs`）

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 33 | `DrafterKind` | `enum` | `crates/synop-nn/src/speculative_draft.rs` |
| 34 | `DraftContext` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 35 | `DraftProposal` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 36 | `VerificationLengthScheduler` | `trait` (dyn-safe) | `crates/synop-nn/src/speculative_draft.rs` |
| 37 | `StaticVerificationScheduler` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 38 | `HardwareAwareConfidenceScheduler` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 39 | `SpeculativeDrafter` | `trait` (dyn-safe) | `crates/synop-nn/src/speculative_draft.rs` |
| 40 | `MtpDepthHead` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 41 | `MtpModuleChain` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 42 | `DFlashBlockDiffusionDrafter` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 43 | `DSparkConfidenceDrafter` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 44 | `DLoopConfidenceMetric` | `enum` | `crates/synop-nn/src/speculative_draft.rs` |
| 45 | `dloop_stage_confidence` | `fn` | `crates/synop-nn/src/speculative_draft.rs` |
| 46 | `DLoopConfig` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 47 | `DLoopStageRecord` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 48 | `DLoopLoopedProposal` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 49 | `DLoopLoopAwareLossReport` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |
| 50 | `compute_dloop_loop_aware_loss` | `fn` | `crates/synop-nn/src/speculative_draft.rs` |
| 51 | `DLoopSpeculativeDrafter<D>` | `struct` | `crates/synop-nn/src/speculative_draft.rs` |

#### 33. `DrafterKind`（`synop_nn::DrafterKind`）
- **变体**：`MtpChain`、`DFlashBlockDiffusion`、`DSparkConfidence`。在 `FrontierSpeculativeBridge::strategy_descriptor` 中映射至 L5 `SpecDraftStrategy`。

#### 34. `DraftContext`（`synop_nn::DraftContext`）
- **字段**：`last_hidden: DenseTensor`（`[B, D]`）、`anchor_tokens: Vec<u32>`（`[B]`）、`target_layer_contexts: Vec<DenseTensor>`（`[L_sel][B, S_ctx, D]`，用于 DFlash/EAGLE-3 多层上下文注入）。

#### 35. `DraftProposal`（`synop_nn::DraftProposal`）
- **字段**：`kind: DrafterKind`、`draft_tokens: Vec<Vec<u32>>`、`draft_probs: Vec<Vec<f32>>`、`step_confidences: Vec<Vec<f32>>`、`drafter_forward_passes: usize`、`draft_logits: Option<DenseTensor>`（`[B, K, V]`）以及 `final_hidden: Option<DenseTensor>`（$\tilde{h} \in \mathbb{R}^{B \times D}$，支持零参数的 DLoop 阶段串联）。

#### 36. `VerificationLengthScheduler`（`synop_nn::VerificationLengthScheduler`）
- **Trait 方法**：`scheduler_name()`、`min_draft_len()`、`max_draft_len()`、`should_stop_drafting(step_confidences)`、`choose_verify_length(step_confidences)`。通过 `const _: Option<&dyn VerificationLengthScheduler> = None` 在编译期验证对象安全性。

#### 37. `StaticVerificationScheduler`（`synop_nn::StaticVerificationScheduler`）
- **字段与行为**：固定长度 `draft_len: usize`；在达到 `draft_len.max(1)` 时停止草拟，并验证 `step_confidences.len().min(draft_len).max(1)` 个 Token。

#### 38. `HardwareAwareConfidenceScheduler`（`synop_nn::HardwareAwareConfidenceScheduler`）
- **字段（默认值）**：`min_len = 1`、`max_len = 16`、`target_base_latency = 1.0`、`target_per_token_latency = 0.04`、`draft_per_token_latency = 0.06`、`survival_stop_threshold = 0.25`。
- **数学不变量**：当累积存活概率 $\prod_j c_j < \tau_{\text{stop}}$ 时终止草拟（`should_stop_drafting`），并精确选取使吞吐量最大化的验证长度：
  $$L^\star = \arg\max_{L \in [L_{\min}, L_{\max}]} \frac{1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} c_j}{t_0 + (t_{\text{ver}} + t_{\text{draft}}) L}$$

#### 39. `SpeculativeDrafter`（`synop_nn::SpeculativeDrafter`）
- **Trait 方法**：`drafter_name()`、`drafter_kind()`、`vocab_size()`、`d_model()`、`max_draft_tokens()`、`propose_draft(ctx, draft_ctx, scheduler, prefix, overlay) -> ComputeResult<DraftProposal>`。编译期强制检查对象安全性。

#### 40. `MtpDepthHead`（`synop_nn::MtpDepthHead`）
- **字段与前向**：`norm_hidden: RmsNorm`、`norm_embed: RmsNorm`、`fuse_proj: Linear`（`2D -> D`）、`refine_proj: Linear`（`D -> D`）。`step()` 计算 `cat = concat_last_dim_2d_fwd(RMSNorm(h_prev), RMSNorm(tok_emb))` 与 `fused = fuse_proj(cat)`，返回 `fused + refine_proj(SiLU(fused))`。

#### 41. `MtpModuleChain`（`synop_nn::MtpModuleChain`）
- **字段**：`d_model`、`vocab_size`、`depth`、`loss_weight`、`shared_embed: Embedding`、`shared_lm_head: Linear`、`heads: Vec<MtpDepthHead>`。
- **方法**：`compute_mtp_training_loss` 跨全部 `depth` 个预测步长评估 DeepSeek-V3 辅助交叉熵（按 `loss_weight` 加权），返回 `(weighted_mean_ce, per_depth_ce)`。实现 `SpeculativeDrafter`，利用 GPU `dlm_token_confidence_fwd` 执行 argmax 解码、通过 `scheduler` 提前停机并导出 `final_hidden = Some(h_cur)`。

#### 42. `DFlashBlockDiffusionDrafter`（`synop_nn::DFlashBlockDiffusionDrafter`）
- **字段**：`d_model`、`vocab_size`、`block_len`、`num_injected_layers`、`mask_slot_emb: DenseTensor`（`[block_len, D]`）、`kv_inject_proj`、`q_proj`、`k_proj`、`v_proj`、`o_proj`、`ffn_up`、`ffn_down`、`lm_head`、`norm`。
- **执行不变量**：对来自 `draft_ctx.target_layer_contexts` 的至多 `num_injected_layers` 个张量取平均并经 `kv_inject_proj` 投影，构造并行掩码查询 `anchor_hidden[:, None, :] + mask_slot_emb[:K, :]`，在拼接后的 `[k_tgt; k_blk]` / `[v_tgt; v_blk]` 上执行**仅单次** Layer 1 `block_diffusion_attn_fwd(..., BlockDiffMaskTag::Bidirectional, ...)` 前向传播（`drafter_forward_passes == 1`），通过 `scheduler.choose_verify_length` 截断，并从最后一个保留槽位导出 `final_hidden`。

#### 43. `DSparkConfidenceDrafter`（`synop_nn::DSparkConfidenceDrafter`）
- **字段**：`d_model`、`low_rank`、`vocab_size`、`max_steps`、`embed`、`init_proj`、`emb_down`、`gate_proj`、`cand_proj`、`out_up`、`lm_head`、`confidence_head`（`low_rank -> 1`）、`confidence_bias`（默认 `0.5`，构建器 `with_confidence_bias`）。
- **递推过程**：按 $g_k = \sigma(W_g[s_{k-1}; e_k])$、$\tilde{s}_k = \operatorname{SiLU}(W_u[s_{k-1}; e_k])$、$s_k = (1 - g_k)s_{k-1} + g_k \tilde{s}_k$ 维护紧凑型低秩状态 $s_k \in \mathbb{R}^r$；预测校准置信度 $c_k = \sigma(w_c^\top s_k + b_c)$ 并经由 `out_up -> lm_head` 生成下一 Token；每一步均检查 `scheduler.should_stop_drafting`；导出 `final_hidden = last_h_up`。

#### 44. `DLoopConfidenceMetric`（`synop_nn::DLoopConfidenceMetric`）
- **变体**：
  - `SumLogProb` *（默认）*：$c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$。
  - `MeanLogProb`：$c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$。
  - `ProductProb`：$c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$。

#### 45. `dloop_stage_confidence`（`synop_nn::dloop_stage_confidence`）
- 为保障数值稳定性，以 `f64` 精度计算 `DLoopConfidenceMetric`，拒绝空切片、NaN/Inf 或负概率输入。

#### 46. `DLoopConfig`（`synop_nn::DLoopConfig`）
- **字段（默认值）**：`max_draft_loops = 4`、`max_total_draft_tokens = 32`、`confidence_threshold = -0.5`（$\iff \prod q_i \ge e^{-0.5} \approx 0.6065$，在 `SumLogProb` 下）、`metric = SumLogProb`、`loop_aware_stage_weights: Vec<f32>`。方法：`validate()`、`effective_stage_weights(num_stages)`。

#### 47. `DLoopStageRecord`（`synop_nn::DLoopStageRecord`）
- **字段**：`stage_index`、`tokens_proposed`、`confidence_score`（批次同步最小值）、`continued_loop: bool`。

#### 48. `DLoopLoopedProposal`（`synop_nn::DLoopLoopedProposal`）
- **字段**：`proposal: DraftProposal`、`stages: Vec<DLoopStageRecord>`、`stages_executed: usize`、`saved_target_verifies: usize`（`stages_executed.saturating_sub(1)`）、`stopped_by_confidence_gate: bool`。

#### 49. `DLoopLoopAwareLossReport`（`synop_nn::DLoopLoopAwareLossReport`）
- **字段**：`per_stage_ce_loss: Vec<f32>`、`weighted_total_loss: f32`、`per_stage_mean_confidence: Vec<f32>`、`stages_trained: usize`。

#### 50. `compute_dloop_loop_aware_loss`（`synop_nn::compute_dloop_loop_aware_loss`）
- 对未验证多阶段展开的 logits `[B, K_s, V]` 或 `[N_s, V]` 与真实标签 `stage_targets` 计算 `f64` 累加的 log-softmax 交叉熵：
  $$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$
  并严格校验以防空输入、词表越界目标、非有限 logits 或零总权重。

#### 51. `DLoopSpeculativeDrafter<D: SpeculativeDrafter>`（`synop_nn::DLoopSpeculativeDrafter`）
- **字段**：`pub inner: D`、`pub config: DLoopConfig`（零额外可训练权重）。
- **方法**：
  - `new(inner, config)`：校验配置并封装任意 `SpeculativeDrafter`。
  - `propose_looped_draft`：在 `max_total_draft_tokens` 上限内至多串联 `max_draft_loops` 个阶段，以批次最小 `dloop_stage_confidence >= confidence_threshold` 作为继续循环的门控条件，将 `stage_prop.final_hidden`（$\tilde{h}$）与最后草拟的 Token 送入下一阶段，同时保留已验证的 `target_layer_contexts`，全程零目标模型调用。
  - `run_loop_aware_training_rollout`：无条件执行 `num_stages` 个串联未验证阶段（使草稿器充分暴露于自生成的 $\tilde{h}$ 分布），并调用 `compute_dloop_loop_aware_loss` 计算损失。
  - 实现 `SpeculativeDrafter`，使 `DLoopSpeculativeDrafter<D>` 与 Layer 5 `FrontierSpeculativeBridge` 即插即用兼容。

*（关于 Medusa 与 EAGLE/EAGLE-2/EAGLE-3 的说明：在 Layer 3，`speculative_draft.rs` 实现了 `MTP`、`DFlash`、`DSpark` 与 `DLoop` 草稿器模块；而 Medusa 多头树草拟与 EAGLE / EAGLE-2 / EAGLE-3 动态草稿树则作为一等策略描述符与树验证契约实现于 Layer 5 的 `synop-serve::exec::spec_and_lora` 中——详见第 8.3 节。）*

---

## 8. Layer 5：循环推理服务加速、循环 KV 分配与投机桥接（`synop-serve`）

### 8.1 硬件感知循环加速引擎（`crates/synop-serve/src/exec/cross_loop.rs`）

- **研究论文**：
  - **Continuous Depth Batching (CDB)**（*Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching*，Schwethelm, Rueckert & Kaissis，Aug 2026，`arXiv:2608.09444`）：采用循环步粒度的调度方式，彻底消除异构 ACT 提前退出引发的批次气泡。
  - **Parallel Loop Transformer (PLT)**（Wu et al. / ByteDance Seed，Oct 2025，`arXiv:2510.24824`）：跨循环并行（Cross-Loop Parallelism）将处于不同循环阶段的 Token 合并为单次共享权重遍历。
  - **WaveFront Decoding (WFD)**（Ha & Kim，Sep 2026，`arXiv:2609.23033`）与 **LoopFold**（Song, Zeng, Hao et al.，Oct 2026，`arXiv:2610.35556`）：对角波前折叠沿反对角线 $t + k = d$ 调度 $(t, k)$ 计算对，在严格保持因果 Token 依赖与循环依赖的前提下，将顺序 HBM 权重读取遍数从 $T \cdot K$ 压缩至 $T + K - 1$。
  - **LoopCache**（*LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers*，Fu, Huang, Qiu et al.，Nov 2026，`arXiv:2611.24301`）：循环 KV 槽位对齐在单次 HBM 遍历中协同执行共享同一循环 KV 周期槽位的待处理 `Draft` 与 `Verify` Token，避免 $R\times$ 的 KV 带宽膨胀。
  - **CUDA L2 持久驻留规范**：指导硬件 L2 驻留容量评估与持久保留区裕度（$\min(\text{max\_persisting}, 0.9 \cdot \text{L2})$）。

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 52 | `GpuL2HardwareProfile` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 53 | `LoopedWorkingSetSpec` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 54 | `LoopedExecutionStrategy` | `enum` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 55 | `LoopedL2Plan` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 56 | `LoopedL2ResidencyPlanner` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 57 | `HaltDecision` | `enum` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 58 | `CrossLoopTokenSlot` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 59 | `CrossLoopWave` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 60 | `CrossLoopCompactionReport` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 61 | `CrossLoopSchedulerStats` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 62 | `DynamicHaltingCompactor` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 63 | `CrossLoopBatchScheduler` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 64 | `PendingDepthToken` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 65 | `CdbStepReport` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 66 | `CdbStats` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 67 | `ContinuousDepthBatcher` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 68 | `LoopFoldEntry` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 69 | `LoopFoldWave` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 70 | `LoopFoldSchedule` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 71 | `LoopFoldPlanner` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 72 | `LoopCacheTokenRole` | `enum` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 73 | `LoopCacheAlignedBatch` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 74 | `LoopCacheCycleBatcher` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 75 | `LoopedRooflineInput` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 76 | `LoopedRooflineReport` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |
| 77 | `LoopedTpsRooflineEstimator` | `struct` | `crates/synop-serve/src/exec/cross_loop.rs` |

#### 52. `GpuL2HardwareProfile`
- **字段**：`name`、`l2_bytes`、`max_persisting_l2_bytes`、`max_window_bytes`、`hbm_bandwidth_gbps`、`l2_bandwidth_gbps`。
- **预设与方法**：内置 `const fn` 硬件画像：`h100_sxm()`（50 MiB L2 / 38 MiB 持久区 / 3,350 GB/s HBM / 12 TB/s L2）、`rtx_4090()`（72 / 54 MiB）、`rtx_5090()`（96 / 72 MiB）、`rtx_a6000_ada()`（96 / 72 MiB）、`blackwell_b200()`（126 / 96 MiB / 8 TB/s HBM / 24 TB/s L2）。另支持 `custom(...)`、`from_hal_capabilities(&L2CacheCapabilities, ...)`、`validate()` 与 `safe_persisting_l2_budget() = min(max_persisting_l2_bytes, 90% * l2_bytes)`。

#### 53. `LoopedWorkingSetSpec`
- **字段**：`core_layers`、`dense_params_per_core_layer`、`active_experts_per_loop`、`params_per_expert`、`bits_per_weight`、`supports_micro_loop`、`max_loops`。
- **方法**：`validate()`、防溢出的 `total_active_params() -> ServeResult<u128>`、`total_working_set_bytes()` 以及分摊后的 `single_layer_bytes()`。

#### 54. `LoopedExecutionStrategy`
- **变体**：
  - `L2PinnedWholeBlock { working_set_bytes, pin_window_bytes, hit_ratio }`：整个量化核心完整落入安全持久 L2 预算内。
  - `L2PinnedMicroLoop { chunk_layers, chunk_bytes, pin_window_bytes, hit_ratio }`：以 1–2 层微循环分块锁定至 L2（`MAX_MICRO_LOOP_CHUNK_LAYERS = 2`）。
  - `HbmBoundCrossLoopAndSelfSpec { working_set_bytes, l2_overflow_ratio, recommended_draft_loops, recommended_verify_tokens }`：受限于 HBM 带宽时的回退策略，推荐 `draft_loops = 1` 并按 `l2_overflow_ratio` 将验证宽度缩放为 `4` / `6` / `8`。

#### 55. `LoopedL2Plan`
- **字段**：`strategy`、`total_core_working_set_bytes`、`single_layer_bytes`、`l2_fit_ratio`、`estimated_l2_hit_fraction`、`persisting_l2_request_bytes`。
- **跨层桥接（`try_pin_buffer`）**：探测实时 `ctx.device().l2_cache_capabilities()`，调用 `set_persisting_l2_cache_size`，构造 `L2AccessPolicyWindow::persisting` 并返回 `Option<StreamL2PinGuard<'a>>`（在 CPU 或 HBM 受限方案下优雅返回 `None`）。

#### 56. `LoopedL2ResidencyPlanner`
- **方法**：`plan(hw, ws) -> ServeResult<LoopedL2Plan>` 确定性地解析上述三级策略体系，并计算 `estimated_l2_hit_fraction = ((K - 1) / K) * hit_ratio`。

#### 57. `HaltDecision`
- **变体**：`Continue`、`HaltedByAct`、`HaltedByBudget`、`SkippedByEngram`。

#### 58. `CrossLoopTokenSlot`
- **字段**：`slot_id`、`seq_id`、`token_pos`、`current_loop`、`min_loops`、`target_loops`、`cum_halt_prob`、`halted`、`engram_bypassed`。

#### 59. `CrossLoopWave`
- **字段**：`active_slots`、`seq_ids`、`loop_indices`、`target_loops`、`distinct_loop_stages`、`hbm_weight_reads_without_cross_loop`（`= distinct_loop_stages`）、`hbm_weight_reads_with_cross_loop`（`= 1`）、`weight_reuse_factor`。

#### 60. `CrossLoopCompactionReport`
- **字段**：`active_before`、`halted_by_act`、`halted_by_budget`、`skipped_by_engram`、`active_after`、`mean_effective_loops`、`hbm_read_reduction_fraction`。

#### 61. `CrossLoopSchedulerStats`
- **字段**：涵盖 `total_enqueued`、`active_slots`、`completed_slots`、`waves_executed`、`total_naive_hbm_weight_reads`、`total_actual_hbm_weight_reads`、`cumulative_weight_reuse_factor`、各类停机明细计数、`mean_effective_loops` 与 `token_loop_reduction_fraction` 的累积计数器。

#### 62. `DynamicHaltingCompactor`
- **字段与方法**：`halting_threshold`、`engram_skip_threshold`（均校验位于 `(0, 1]` 区间）。`should_engram_bypass(engram_confidence)` 对高置信度 Engram N-gram 查表命中（`>= engram_skip_threshold`）做标记以跳过深层循环（`target_loops = min_loops`）。`evaluate_slot_step(slot, step_halt_prob)` 递增 `current_loop`、累加 `cum_halt_prob` 并返回精确的 `HaltDecision`。`compact_active_slot_ids(slots)` 返回紧凑连续的存活槽位 ID 列表。

#### 63. `CrossLoopBatchScheduler`
- **方法**：`new(halting_threshold, engram_skip_threshold)`、`enqueue_token`、`enqueue_token_at_loop`（支持交错的中途循环准入）、`next_cross_loop_wave`、`step_wave_and_compact`（校验无重复或已停机槽位，推进全部槽位并记录朴素与合并后的 HBM 权重读取次数）、`take_completed_slots`、`active_slots`、`telemetry_summary`。

#### 64. `PendingDepthToken`
- **字段**：`seq_id`、`token_pos`、`min_loops`、`target_loops`、`engram_confidence: Option<f32>`。

#### 65. `CdbStepReport`
- **字段**：`wave: CrossLoopWave`、`compaction: CrossLoopCompactionReport`、`newly_completed`、`refilled_slot_ids`、`active_after_refill`、`waiting_remaining`、`step_slot_utilization`、`cumulative_slot_utilization_ratio`、`refills_performed_total`、`bubbles_avoided_total`。

#### 66. `CdbStats`
- **字段**：`max_active_slots`、`total_loop_steps`、`active_slots`、`waiting_tokens`、`completed_tokens`、`slot_utilization_ratio`、`refills_performed`、`bubbles_avoided`、`total_naive_hbm_reads`、`total_actual_hbm_reads`、`cumulative_weight_reuse_factor`。

#### 67. `ContinuousDepthBatcher`
- **核心机制（`arXiv:2608.09444`）**：维护固定宽度的活跃槽位（`max_active_slots`）与先进先出 `waiting_queue`。`submit_token` 在存在空余槽位时立即准入（`Ok(true)`），否则入队等待（`Ok(false)`）。`step_cdb_wave(step_halt_probs)` 推进一波共享权重 GEMM、压缩移除已停机 Token，并**立即从 `waiting_queue` 中以 `current_loop = 0` 回填空出槽位**，使停留在 `loop + 1` 的存活 Token 与新准入 Token 在下一波次中协同执行，实现零迭代级气泡。另暴露 `peek_next_wave`、`is_idle`、`active_slots` 与 `stats`。

#### 68. `LoopFoldEntry`
- **字段**：`token_idx: usize`、`loop_idx: usize`——对角波前内部的原子 `(t, k)` 执行单元。

#### 69. `LoopFoldWave`
- **字段**：`wave_step: usize`、`pairs: Vec<LoopFoldEntry>`——在单次共享权重 GEMM 遍历中执行的一组相互独立的 `(t, k)` 计算对。

#### 70. `LoopFoldSchedule`
- **字段与不变量验证**：`total_tokens`、`num_loops`、`naive_sequential_stages`（$T \cdot K$）、`folded_stages`、`stage_reduction_factor`、`waves`。`verify_causal_ordering()` 形式化验证每个 `(t, k)` 恰好出现一次，且同时满足 Token 因果序 $\text{wave}(t-1, k) < \text{wave}(t, k)$ 与循环因果序 $\text{wave}(t, k-1) < \text{wave}(t, k)$。

#### 71. `LoopFoldPlanner`
- **方法**：`plan(num_tokens, num_loops, max_fold_width) -> ServeResult<LoopFoldSchedule>` 沿反对角线 $t + k = d \in [0, T + K - 2]$ 划分计算单元（当设置 `max_fold_width` 时按宽度分块），即使在 batch size 为 1 时也能将顺序权重遍历次数从 $T \cdot K$ 降至 $T + K - 1$。在 `Dory2Llm::forward_loop_folded_prefill` 中实时执行。

#### 72. `LoopCacheTokenRole`
- **变体**：`Draft { seq_id, token_pos, loop_idx }` 与 `Verify { seq_id, token_pos, loop_idx }`，提供 `const fn` 访问器（`seq_id`、`token_pos`、`loop_idx`、`is_draft`、`is_verify`）。

#### 73. `LoopCacheAlignedBatch`
- **字段**：`cycle_slot`、`draft_items`、`verify_items`、`total_tokens`、`shared_hbm_reads`（`= 1`）、`saved_passes`（合并的不同 `(role, loop_idx)` 遍历数减 1）。

#### 74. `LoopCacheCycleBatcher`
- **核心机制（`arXiv:2611.24301`）**：通过 `new(cycle_period)` 或 `from_recurrent_kv_mode(mode, max_loops)` 构造（`LastLoop` 下 `cycle_period = 1`，`PerLoop` 下为 `K`）。`nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period`。`push` / `push_all` 将待处理的 `Draft` 与 `Verify` Token 入队；`build_aligned_batches` 与 `drain_aligned_batches`（基于 `BTreeMap`）按 `cycle_slot` 确定性地将其分组为协同执行的 `LoopCacheAlignedBatch` 波次，共享单次 HBM 权重与 KV 周期读取。

#### 75. `LoopedRooflineInput`
- **字段**：`hw: GpuL2HardwareProfile`、`ws: LoopedWorkingSetSpec`、`batch_size`、`mean_effective_loops`、`self_spec_draft_loops`、`self_spec_verify_len`、`self_spec_expected_accepted`、`latent_cot_token_reduction`（$\in [0, 1)$，例如 Dory 2.0 缩短 44% CoT 对应的 `0.44`）。

#### 76. `LoopedRooflineReport`
- **字段**：`naive_hbm_bytes_per_tok`、`optimized_hbm_bytes_per_tok`、`hbm_traffic_speedup`、`estimated_decode_tps`、`time_to_solution_speedup`、`l2_plan: LoopedL2Plan`。

#### 77. `LoopedTpsRooflineEstimator`
- **方法**：`estimate(&LoopedRooflineInput) -> ServeResult<LoopedRooflineReport>`。完整建模首次冷循环的 HBM 抓取与第 $2 \dots K$ 次重复循环按 L2 `hit_ratio` 切分的流量、自投机草拟+验证分摊（每周期产出 $1 + E[A]$ 个 Token）、跨循环批处理分摊（`batch_size`）、HBM 与 L2 带宽耗时 $t_{\text{tok}} = \frac{B_{\text{HBM}}}{\text{BW}_{\text{HBM}}} + \frac{B_{\text{L2}}}{\text{BW}_{\text{L2}}}$，以及潜空间 CoT 压缩效应（$\text{TTS Speedup} = \frac{\text{Decode TPS Speedup}}{1 - r_{\text{CoT}}}$）。

---

### 8.2 循环 KV 分配与原子回滚（`crates/synop-serve/src/{exec/composable_kv, core/kv}/`）

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 78 | `RecurrentKvCacheMode` | `enum` | `crates/synop-serve/src/exec/composable_kv/spec.rs` |
| 79 | `ComposableKvCache::rewind_layer_sequence` | `fn` | `crates/synop-serve/src/exec/composable_kv/cache.rs` |
| 80 | `KvRewindReceipt` | `struct` (32B POD) | `crates/synop-serve/src/core/kv/types.rs` |
| 81 | `KvCacheManager::rewind_sequence_pages` | `fn` | `crates/synop-serve/src/core/kv/manager.rs` |

#### 78. `RecurrentKvCacheMode`（`synop_serve::RecurrentKvCacheMode`）
- **变体**：
  - `PerLoop` *（默认）*：为每次循环迭代分配独立 KV 槽位（`effective_loop_slots(K) = K.max(1)`——$O(K)$ 显存）。
  - `LastLoop`：Dory 2.0 扁平 KV 策略——每个循环注意力层在全部 $K$ 次遍历间共享同一个 KV 槽位（`effective_loop_slots(K) = 1`——$O(1)$ 显存）。
- **方法**：`from_str_name`、`as_str`、`effective_loop_slots`。直接参数化 `LoopCacheCycleBatcher::from_recurrent_kv_mode` 与 `Dory2Llm`。

#### 79. `ComposableKvCache::rewind_layer_sequence`
- **签名**：`rewind_layer_sequence(&mut self, ctx, seq_id, layer_idx, new_len) -> ServeResult<()>`。
- **不变量**：在 Paged、Linear/Flash、AttentionSink 与 DuoAttention 布局上**仅**将 `layer_idx` 回退至 `new_len`，而不影响其他层或 `seen_len`，同时将回收的分页块干净地归还至 `paged_pools[layer_idx].free_blocks`。这是 `Dory2Llm` 中 `LastLoop` 中间迭代覆写机制的核心支撑。

#### 80. `KvRewindReceipt`（`synop_serve::KvRewindReceipt`）
- **内存布局**：精确 32 字节 `#[repr(C)]` POD（`seq_id_raw`、`reclaimed_bytes`、`previous_token_len`、`committed_token_len`、`reclaimed_immediately_pages`、`deferred_pinned_pages`）。汇报投机拒绝时的即时页回收与 DMA 锁定延迟回收详情。

#### 81. `KvCacheManager::rewind_sequence_pages`
- **签名**：`rewind_sequence_pages(&self, seq_id: SeqId, target_token_len: u32) -> ServeResult<KvRewindReceipt>`。
- **不变量**：经由 `KvBlockTable::truncate_to_tokens` 原子截断被拒绝的投机 Token 页，同时严格尊重活跃的 `PageLeaseGuard` DMA 锁定计数。

---

### 8.3 投机推理服务协调器、Medusa/EAGLE 策略与 L3-to-L5 桥接（`crates/synop-serve/src/{exec/spec_and_lora.rs, speculative_bridge.rs}`）

- **研究论文**：Speculative Decoding（`arXiv:2211.17192`、`arXiv:2302.01318`）、Medusa（`arXiv:2401.10774`）、EAGLE（`arXiv:2401.15077`）、EAGLE-2（`arXiv:2406.16858`）、EAGLE-3（`arXiv:2503.01840`）、MTP（`arXiv:2404.19737`、`arXiv:2412.19437`）、DFlash（`arXiv:2602.06036`）、DSpark（`arXiv:2607.05147`）、TiDAR（`arXiv:2511.08923`）、Dory 2.0 `SelfLoopDraft` 与 NAVER DLoop（`arXiv:2610.07659`）。

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 82 | `SpecDraftStrategy` | `enum` (10 变体) | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 83 | `SpecTreeCandidate` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 84 | `SpecVerifyOutcome` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 85 | `SpeculativeDecodeCoordinator` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 86 | `FrontierSpeculativeBridge` | `struct` | `crates/synop-serve/src/speculative_bridge.rs` |

#### 82. `SpecDraftStrategy`（`synop_serve::SpecDraftStrategy`）
- **全部 10 个经校验变体**：
  1. `DraftModel { draft_role, max_draft_tokens }`——Leviathan/Chen 辅助草稿模型。
  2. `MedusaHeads { num_heads, top_k_per_head, max_tree_nodes }`——Medusa（`arXiv:2401.10774`）多头树注意力。
  3. `EagleTree { draft_role, tree_depth, top_k_branch, max_tree_nodes }`——EAGLE / EAGLE-2 / EAGLE-3（`arXiv:2401.15077`、`2406.16858`、`2503.01840`）特征级与动态草稿树。
  4. `PromptNgram { min_ngram, max_ngram, max_draft_tokens }`——提示词查表 N-gram 投机。
  5. `MtpChain { depth }`——DeepSeek-V3 / Gloeckle MTP 链。
  6. `DFlashBlockDiffusion { block_len, injected_layers }`——DFlash 单遍非因果块扩散。
  7. `DSparkConfidence { min_draft_tokens, max_draft_tokens }`——DSpark 校准置信度调度。
  8. `TiDarSelfDraft { draft_block_len }`——TiDAR 单遍双重 AR 验证 + 扩散草拟。
  9. `SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }`——单检查点循环自投机（`1 <= draft_loops < target_loops`）。
  10. `DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }`——NAVER DLoop 置信度门控循环（`-500` millinats $= -0.5$ nats `SumLogProb`）。
- **方法**：`validate()`、`max_candidate_nodes()`。

#### 83. `SpecTreeCandidate`（`synop_serve::SpecTreeCandidate`）
- **字段**：`req_id`、`seq_id`、`token_ids`、`parent_indices: Vec<i16>`（支持 Medusa/EAGLE-2 的任意树拓扑或线性链 `-1, 0, 1, ...`）、`depths: Vec<u8>`、`draft_probs`、`kv_len_before_draft`、`state_snapshot: Option<StateSnapshotToken>`（用于原子 SSM/GDP CoW 回滚）。方法：`validate()`、`is_linear_chain()`。

#### 84. `SpecVerifyOutcome`（`synop_serve::SpecVerifyOutcome`）
- **字段与方法**：`req_id`、`seq_id`、`accepted_tokens`、`bonus_token`、`proposed_count`、`accepted_count`、`rejected_count`、`new_logical_kv_len`、`kv_rewind_receipt: KvRewindReceipt`、`state_rolled_back: bool`；辅助方法 `total_committed_tokens()` 与 `acceptance_ratio()`。

#### 85. `SpeculativeDecodeCoordinator`（`synop_serve::SpeculativeDecodeCoordinator`）
- **字段**：`strategy`、`target_role`、`model: Arc<dyn ModelExecutor>`、`kv_manager: Arc<KvCacheManager>`、`state_pool: Option<Arc<PagedStatePool>>`、`sampler: Arc<StatelessTokenSampler>`、`telemetry`、`max_batch_candidates`。
- **方法**：`propose_draft_chain` 执行真实草稿角色前向传播（支持可选 LoRA `AdapterId`）；`verify_and_commit_candidate` 执行单次批量目标前向传播 `[k+1, vocab]`，运行无损 L0 `Philox4x32` 拒绝采样（`verify_speculative_draft_batch`），经由 `kv_manager.rewind_sequence_pages` 原子回退 KV 页，并在 `rejected_count > 0` 时回滚 `PagedStatePool` CoW 循环快照。

#### 86. `FrontierSpeculativeBridge`（`synop_serve::FrontierSpeculativeBridge`）
- **字段**：`pub drafter: Arc<dyn SpeculativeDrafter>`、`pub scheduler: Arc<dyn VerificationLengthScheduler>`。
- **方法**：`strategy_descriptor()` 将 L3 `DrafterKind` 映射为 L5 `SpecDraftStrategy`；`draft_candidates` / `draft_candidates_with_overlay` 携实时 `ParamOverlay` LoRA 权重执行 L3 草稿器（包括 `DLoopSpeculativeDrafter<D>`），按 `scheduler.choose_verify_length` 截断，校验每一个 `SpecTreeCandidate`，并返回 `(candidates, proposal, verify_len)`。

---

## 9. Layer 6：弹性深度蒸馏（`synop-framework::distill`）

### 研究依据与核心数学原理
- **知识蒸馏（`arXiv:1503.02531`，Hinton, Vinyals & Dean 2015）**：带 $T^2$ 损失缩放的温度平滑软目标蒸馏保持 logits 梯度幅值不变（$\partial (T^2 D) / \partial z_S = T \cdot \partial D / \partial u_S$）。
- **NVIDIA Dory 2.0 深度蒸馏（`https://research.nvidia.com/labs/nemotron/dory2.0/`）**：在单个权重共享检查点上令深层循环监督浅层循环，提升 1 次循环基线准确率（38.5 -> 43.3）并拉近浅层与深层分布对齐度，从而提高自投机解码（`loop_draft`）接受率。
- **精确投机接受率恒等式（`arXiv:2211.17192`）**：由较深循环教师 $p_T^{(1)}$ 验证较浅循环学生 $p_S^{(1)}$ 时，单 Token 自投机解码的理论接受概率严格等于总变差重叠度（total variation overlap）：
  $$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

### 逐对象拆解（`crates/synop-framework/src/distill/`）

| # | 对象 | 种类 | 精确模块路径 |
| :-: | :--- | :--- | :--- |
| 87 | `OpdDivergenceKind` | `enum` | `crates/synop-framework/src/distill/losses.rs` |
| 88 | `DepthDistillationMode` | `enum` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 89 | `DepthDistillationConfig` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 90 | `DepthDistillationStepOutput` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 91 | `DepthDistillationBatchReport` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 92 | `depth_ladder_schedule` | `fn` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 93 | `depth_distillation_step` | `fn` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 94 | `DepthDistillationTrainer` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |

#### 87. `OpdDivergenceKind`（`synop_framework::distill::OpdDivergenceKind`）
- **变体**：`ForwardKl`（模式覆盖型 $\mathrm{KL}(p_T \| p_S)$）、`ReverseKl`（模式聚焦型 $\mathrm{KL}(p_S \| p_T)$）、`GeneralizedJsd { beta }`（$\beta \in (0, 1)$，在 $\beta = 0.5$ 时为对称 JSD）、`SkewKl { alpha }`（$\alpha \in [0, 1)$，$\mathrm{KL}(p_S \| \alpha p_S + (1-\alpha)p_T)$）。

#### 88. `DepthDistillationMode`（`synop_framework::distill::DepthDistillationMode`）
- **变体**：`Ladder` *（默认）* 对 $k \in 1..K_{\max}$ 构造相邻深度对 $(k, k + 1)$；`TopTeacher` 对所有较浅深度构造 $(k, K_{\max})$ 配对。

#### 89. `DepthDistillationConfig`（`synop_framework::distill::DepthDistillationConfig`）
- **字段（默认值）**：`max_loops = 4`、`temperature = 1.0`、`mode = Ladder`、`divergence = ForwardKl`、`kl_weight = 1.0`、`ce_weight = 0.0`、`anchor_kl_weight = 0.05`。提供流式构建器（`with_max_loops`、`with_temperature`、`with_mode`、`with_divergence`、`with_kl_weight`、`with_ce_weight`、`with_anchor_kl_weight`）以及严格校验 `validate()`（验证 `max_loops >= 2`、`temperature > 0`、权重非负与散度定义域边界）。

#### 90. `DepthDistillationStepOutput`（`synop_framework::distill::DepthDistillationStepOutput`）
- **字段**：`student_depth`、`teacher_depth`、`kl_loss`、`ce_loss`、`anchor_kl_loss`、`total_loss`、`teacher_student_top1_match: bool`、`self_spec_accept_prob: f64`、`d_student_logits: Vec<f64>`。

#### 91. `DepthDistillationBatchReport`（`synop_framework::distill::DepthDistillationBatchReport`）
- **字段**：`step`、`pair_outputs`（`len == max_loops - 1`）、`anchor_kl_loss`、`anchor_ce_loss`、`mean_pair_loss`、`total_loss`、`per_depth_grads: Vec<Vec<f64>>`（`[max_loops][vocab_size]`，在教师深度上施加 stop-gradient，并在深度 `max_loops` 处施加 anchor+CE 梯度）、`mean_self_spec_accept_prob`、`top1_match_rate`、`metrics: MetricMap`。

#### 92. `depth_ladder_schedule`（`synop_framework::distill::depth_ladder_schedule`）
- 纯调度生成器：在 `Ladder` 模式下返回 `[(1, 2), ..., (K-1, K)]`，在 `TopTeacher` 模式下返回 `[(1, K), ..., (K-1, K)]`（`K >= 2`）。

#### 93. `depth_distillation_step`（`synop_framework::distill::depth_distillation_step`）
- 以精确 `f64` 精度计算目标函数：
  $$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 D\!\left(p_T^{(T)}, p_S^{(T)}\right) + w_{\text{ce}}\left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  同时给出全部 4 类 `OpdDivergenceKind` 的精确闭式解析梯度 `d_student_logits` 以及精确的 `self_spec_accept_prob`。

#### 94. `DepthDistillationTrainer`（`synop_framework::distill::DepthDistillationTrainer`）
- **有状态非 RL 训练器（位于 `distill::` 模块，与 `rl::` 严格隔离）**：追踪 `total_steps`、滑动均值 `per_depth_mean_kl()`、`per_depth_mean_accept_prob()`、`last_total_loss()` 以及生命周期回调（`with_callback`，触发 `TrainEvent::StepEnd`）。`step_multi_depth` 接收覆盖 `1..=max_loops` 的 `&[&[f64]]` 各深度 logits、可选 `anchor_top_logits` 与可选 `target_token`，对教师深度执行 stop-gradient 语义并将最深循环锚定以防策略漂移。

---

## 10. 外部 `SynOP-Serve` 模型引擎（`INV-5` 隔离）

模型专用检查点、HuggingFace 配置解析器与具体推理服务计算图均严格位于 `SynOP/crates/` 之外的 `SynOP-Serve/src/models/` 中，仅通过公开的模型无关契约消费 Layer 0–5 原语。

### 10.1 NVIDIA Nemotron Dory 2.0（`SynOP-Serve/src/models/dory2.rs`）

- **参考文献**：NVIDIA Nemotron Labs Dory 2.0（`https://research.nvidia.com/labs/nemotron/dory2.0/`）+ DeltaProduct（`arXiv:2502.10297`）+ LoopFold（`arXiv:2610.35556`）。
- **官方 4B 架构布局**：共 52 个扁平层 = **14 个输入层** + **24 个共享循环层**（$k \in 1..4$）+ **14 个输出层**（`vocab = 131,072`、`H = 3072`、`I = 12,288`、`cond_dim = 256`、`max_position_embeddings = 262,144`，GQA `Hq = 24 / Hkv = 8 / D = 128` 默认 NoPE，GDP `Hk = 8 / Hv = 96 / Dk = 64 / Dv = 32 / conv_k = 4 / n_h = 3 / allow_neg_eigval = true`）。

| # | 对象 | 种类 | 精确文件路径 |
| :-: | :--- | :--- | :--- |
| 95 | `Dory2LayerKind` | `enum` | `SynOP-Serve/src/models/dory2.rs` |
| 96 | `Dory2Config` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 97 | `Dory2LoopConditioner` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 98 | `Dory2AdaLn` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 99 | `Dory2LoopSeam` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 100 | `Dory2StateUpdate` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 101 | `Dory2GatedDeltaProductLayer` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 102 | `Dory2FullAttentionLayer` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 103 | `Dory2Relu2MlpLayer` | `struct` | `SynOP-Serve/src/models/dory2.rs` |
| 104 | `Dory2Llm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/dory2.rs` |

- **95. `Dory2LayerKind`**：独立残差块判别枚举：`LinearAttention`（`"linear_attention"`、`'G'`）、`FullAttention`（`"full_attention"`、`'*'`）、`Mlp`（`"mlp"`、`'-'`）。
- **96. `Dory2Config`**：完整的几何结构、GDP、GQA、`cond_dim` 与 `recurrent_kv_cache_mode` 规范；提供构造器 `dory2_4b_official`、`tiny_preset`、`from_universal` 以及 `gdp_{q,k,v,z,conv}_dim()` 与 `validate()`。
- **97. `Dory2LoopConditioner`**：正弦 `(progress = (k+1)/K, budget = K/K_max)` 双层 SiLU MLP（`fc1`、`fc2`），输出 `c_i: [1, cond_dim]`。`new_zero_grafted` 将 `fc2 = 0` 置零，使得 `c_i = 0` 在嫁接初始化时让 AdaLN 恒等退化为普通 RMSNorm。
- **98. `Dory2AdaLn`**：将 `c_i` 映射为 `(scale, shift)`（`mod_proj`）并调用 L1 `synop_compute::adaln_rmsnorm`。同时暴露 `forward` 与 `forward_batched`（用于折叠对角波前中的逐行条件化）。
- **99. `Dory2LoopSeam`**：在 `loop_idx >= 1` 时激活；通过 `input_adaln` 对前导状态 `e_init` 归一化，并以 sigmoid 门控 $g = \sigma(W_s h + W_c c_i + b_c)$ 与 `h` 混合（支持 `forward` 与 `forward_batched`）。
- **100. `Dory2StateUpdate`**：循环退出接缝，调用 L1 `synop_compute::adaptive_delta_state_update(h_prev, h_proposal, gate_proj(x_input), base_alpha_raw)`。
- **101. `Dory2GatedDeltaProductLayer`**：执行 Q/K/V/Z/A/B 投影、调用 L1 `causal_conv1d_silu`、运行 L1 `gated_deltaproduct_recurrence`（原地更新 `[B, H_v, D_k, D_v]` 状态）、施加 L1 `rmsnorm_gated` 并经 `out_proj` 输出。支持量化 `LinearWeight`。
- **102. `Dory2FullAttentionLayer`**：NoPE/RoPE GQA 投影（`project_qkv`），100% 经由 L5 `ComposableKvCache`（Trifecta 布局 + 编解码器）执行。
- **103. `Dory2Relu2MlpLayer`**：独立平方 ReLU MLP：`down_proj(relu(up_proj(x))^2)`。
- **104. `Dory2Llm`**：完整的 `LlmModel` 实现，集成 `Dory2SlotLayout`（`PerLoop` $O(K)$ 对比 `LastLoop` $O(1)$ 结合 `rewind_layer_sequence` + 步前 GDP 快照恢复）、`set_recurrent_kv_cache_mode_direct`、`working_set_spec`、`plan_l2_residency`、`try_pin_core_layer_l2`（`StreamL2PinGuard`）、`estimate_roofline_tps`、`forward_loop_folded_prefill`（实时 `LoopFoldPlanner` 因果波前执行）、`set_loop_budget`、`to_safetensors_map` 以及量化加载（`from_weights_with_mode`）。

---

### 10.2 上海人工智能实验室 Intern-S2-Mobius（`SynOP-Serve/src/models/mobius_decoupled.rs`）

- **参考文献**：*Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning*（`arXiv:2608.14290`）。

| # | 对象 | 种类 | 精确文件路径 |
| :-: | :--- | :--- | :--- |
| 105 | `MobiusDecoupledLlmConfig` | `struct` | `SynOP-Serve/src/models/mobius_decoupled.rs` |
| 106 | `MobiusDecoupledLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/mobius_decoupled.rs` |

- **105. `MobiusDecoupledLlmConfig`**：HuggingFace 解析器（`from_universal`）与预设（面向 `intern_s2_mobius` 和 `mobius_v0` 的 `tiny_preset`），涵盖 `num_reasoners`、`num_memory_experts`、`memory_top_k`、`num_blocks`、`min_loops`、`max_loops`、`carrier_capacity`、RoPE 与 QK-Norm 不变量。
- **106. `MobiusDecoupledLlm`**：在全部 `num_blocks` 个 `MobiusDecoupledBlock` 与全部 $M$ 个推理器间绑定**单个全局 `Arc<SharedMemoryFfnPool>`**（在 `LlmModelSpec::weight_bytes` 中仅计入一次池字节数）。暴露 `working_set_spec`、`plan_l2_residency`、`try_pin_shared_memory_l2`（只要 L0 支持 CUDA L2 锁定，便在 `forward_reasoning_trace` 期间自动锁定共享 FFN 知识权重板）、`last_expert_routing_history`、`set_loop_budget` 与 `loop_telemetry`。

---

### 10.3 循环 / 递归深度解码器（`SynOP-Serve/src/models/looped_decoder.rs`）

- **参考文献**：Universal Transformers（`arXiv:1807.03819`）、ACT（`arXiv:1603.08983`）、Huginn（`arXiv:2502.05171`）、Ouro（`arXiv:2510.25741`）。

| # | 对象 | 种类 | 精确文件路径 |
| :-: | :--- | :--- | :--- |
| 107 | `LoopInjectionKind` | `enum` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 108 | `LoopedDecoderConfig` | `struct` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 109 | `tiny_preset` | `fn` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 110 | `LoopedDecoderLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/looped_decoder.rs` |

- **107. `LoopInjectionKind`**：`Additive`（`h + e_init`，Inkling Mini / UT）、`Gated`（`g * e_init + (1 - g) * h`，Ouro / Recursive Transformer）、`ConcatAdapter`（`adapter(cat([h, e_init]))`，Huginn-0125 / Huginn Raven）。
- **108. `LoopedDecoderConfig`**：配置 `n_prelude`、`n_core`、`n_coda`、`min_loops`、`max_loops`、`injection_kind`、`halting_threshold`、部分 RoPE、滑动窗口与 softcap；计算扁平化的循环索引 KV 层编号（`total_kv_layers`、`core_kv_layer_idx`、`coda_kv_layer_idx`）。
- **109. `tiny_preset`**：为全部 6 种 HuggingFace `model_type`（`inkling_mini`、`ouro`、`huginn`、`huginn_raven`、`looped_transformer`、`recursive_transformer`）生成紧凑的确定性测试配置。
- **110. `LoopedDecoderLlm`**：在按循环索引的 `ComposableKvCache` Trifecta 槽位上执行权重共享 `core_layers` 的 `LlmModel` 引擎，支持逐 Token ACT `halting_proj` 提前退出与 `LoopDepthTelemetry`、跨权重共享循环槽位的 DuoAttention 头顺序协调（`harmonize_duo_profile`）以及 FastKV Token 选择剪枝（`FastKvTspConfig`）。

---

### 10.4 离散与双循环扩散自适应模型（`SynOP-Serve/src/models/diffusion_adaptive.rs`）

- **参考文献**：LLaDA（`arXiv:2502.09992`）、Dream 7B（`arXiv:2508.15487`）、Block Diffusion / BD3-LM（`arXiv:2503.09573`）、TiDAR（`arXiv:2511.08923`）、LoopMDM（`arXiv:2605.26106`）、Don't Restart the Loop（`arXiv:2612.24815`）。

| # | 对象 | 种类 | 精确文件路径 |
| :-: | :--- | :--- | :--- |
| 111 | `DiffusionAdaptiveVariant` | `enum` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 112 | `DiffusionAdaptiveConfig` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 113 | `token_confidences` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 114 | `token_confidences_ex` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 115 | `DualLoopDlmOutput` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 116 | `DiffusionAdaptiveLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/diffusion_adaptive.rs` |

- **111. `DiffusionAdaptiveVariant`**：区分 `LLaDA`、`LLaDAMoe`、`Dream`、`TiDAR`、`DiffusionGemma`、`HNet`、`TttLinear`、`Titans`、`LoopMdm` 与 `DLoopDlm`；暴露 `from_model_type`、`uses_kv_cache`、`uses_recurrent_pool` 与 `is_dual_loop_dlm`。
- **112. `DiffusionAdaptiveConfig`**：统一配置解析器（`from_universal`、`norm_kind`、`act_kind`），覆盖双向掩码 DLM、TiDAR（`prefix_len`、`block_size`）、DiffusionGemma（`ZeroCenteredRmsNorm`、`GeGLU`、`attn_logit_softcapping = 30.0`、`sqrt(H)` 嵌入缩放）、LLaDA-MoE（`num_experts`、`num_experts_per_tok`）以及双循环 DLM（`mask_token_id`、`num_inner_loops`）。
- **113. `token_confidences`** 与 **114. `token_confidences_ex`**：直接封装 L1 `synop_compute::dlm_token_confidence_fwd`，为反向扩散循环返回逐 Token 最大概率置信度或完整的 `(pred_ids, conf, margin, entropy)` 四元组。
- **115. `DualLoopDlmOutput`**：面向双重迭代掩码扩散的结构化轨迹输出（`final_tokens`、`final_hidden`、`outer_step_confidences`、`outer_steps`、`inner_loops`）。
- **116. `DiffusionAdaptiveLlm`**：统一的 `LlmModel` 引擎，分发双向 LLaDA/Dream/LLaDA-MoE、`HybridPrefixBidirectional` TiDAR、`BlockDiffusion` DiffusionGemma（支持 `ComposableKvCache` Trifecta 解码）以及 `DualLoopTransformer` 主干（`has_dual_loop_carry`、`forward_dual_loop_step`、`run_iterative_dlm_denoise`），通过 L3 `DualLoopStateCarry` 沿外部去噪步 $t$ 水平传递状态并沿内部深度循环 $k$ 垂直传递状态。

---

## 11. 端到端跨层组合矩阵

| 目标工作负载 | L0（`synop-hal`） | L1（`synop-compute`） | L3（`synop-nn`） | L5（`synop-serve`） | L6（`synop-framework`） | 外部（`SynOP-Serve`） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dory 2.0 4B 弹性解码 + 自投机** | `L2CacheCapabilities`, `StreamL2PinGuard` | `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update` | `DLoopSpeculativeDrafter` | `RecurrentKvCacheMode::LastLoop`, `rewind_layer_sequence`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `SpecDraftStrategy::SelfLoopDraft`, `LoopedTpsRooflineEstimator` | `DepthDistillationTrainer` (`Ladder` / `TopTeacher`) | `Dory2Llm`, `Dory2GatedDeltaProductLayer`, `Dory2LoopConditioner`, `Dory2StateUpdate` |
| **Intern-S2-Mobius 解耦推理** | `L2AccessPolicyWindow`, `StreamL2PinGuard` | `moe_topk_permute_fwd`, `moe_unpermute_combine_fwd` | `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock` | `LoopedL2ResidencyPlanner`, `LoopedL2Plan::try_pin_buffer` | — | `MobiusDecoupledLlm`, `MobiusDecoupledLlmConfig` |
| **Ouro / Huginn / UT 深度自适应服务** | `StreamL2PinGuard` | `sdpa`, `rmsnorm` | `LoopedTransformerBlock`, `InputInjectionMode` | `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor` | `DepthDistillationTrainer` | `LoopedDecoderLlm`, `LoopInjectionKind` |
| **LLaDA / Dream / BD3-LM / TiDAR / LoopMDM** | `Philox4x32`（位于 `synop-dtype`） | `BlockDiffMaskTag`, `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd` | `DiscreteDiffusionScheduler`, `DiscreteNoiseSchedule`, `RemaskPolicy`, `DualLoopStateCarry` | `SpecDraftStrategy::TiDarSelfDraft`, `ComposableKvCache` | — | `DiffusionAdaptiveLlm`, `DiffusionAdaptiveVariant`, `DualLoopDlmOutput` |
| **Looped-DiT 与无缝循环视频** | `StreamL2PinGuard` | `adaln_rmsnorm`, `roll` | `LoopedDiTBlock`, `LatentCycleShiftSchedule` | `LoopedL2ResidencyPlanner` | — | Looped DiT / 视频管线 |
| **多阶段投机服务（MTP / DFlash / DSpark / Medusa / EAGLE × DLoop）** | `Philox4x32`（无损验证） | `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`, `concat_last_dim_2d_fwd` | `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`, `DLoopSpeculativeDrafter<D>`, `HardwareAwareConfidenceScheduler`, `compute_dloop_loop_aware_loss` | `FrontierSpeculativeBridge`, `SpecDraftStrategy`（10 变体）, `SpecTreeCandidate`, `SpeculativeDecodeCoordinator`, `KvRewindReceipt`, `KvCacheManager::rewind_sequence_pages` | — | 任意 `LlmModel` 目标模型 |

---

**相关概念**：[循环模型与 DLoop 加速](looped-models-and-dloop-acceleration.md) · [多模态、循环扩散与物理 AI](multimodal-looped-diffusion-and-physical-ai.md) · [序列混合与注意力](sequence-mixing-and-attention.md) · [分页 KV 与基数树前缀缓存](paged-kv-and-radix-prefix-cache.md)
