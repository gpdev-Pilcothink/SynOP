# Enciclopedia de investigación (Vol. 2): Transformers en bucle, Intern-S2-Mobius, Dory 2.0, LMs de difusión discreta y serving autoespeculativo

:::tldr
- **Alcance** | Referencia completa de artículos a objetos que mapea **35 artículos de investigación verificados y especificaciones de hardware** sobre **116 objetos Rust literales (`struct`, `enum`, `trait` y `fn`)** a través de las Capas 0, 1, 3, 5 y 6 de SynOP y el runtime externo `SynOP-Serve`.
- **Arquitectura vertical** | Traza cómo la fijación persistente en L2 por hardware (**L0** `synop-hal`), los kernels de GPU de Householder Gated DeltaProduct / AdaLN-RMSNorm / Adaptive-Delta / Block-Diffusion (**L1** `synop-compute`), los transformers en bucle con pesos compartidos, los razonadores de memoria desacoplada `Intern-S2-Mobius`, los planificadores de difusión discreta y los generadores de borrador especulativos `DLoop` de NAVER (**L3** `synop-nn`), los runtimes de serving KV conscientes del hardware CDB / `LoopFold` / `LoopCache` / `LastLoop` (**L5** `synop-serve`) y la destilación elástica de profundidad sin RL (**L6** `synop-framework::distill`) se componen bajo motores de modelos aislados por `INV-5` en **`SynOP-Serve`**.
- **Disciplina de fronteras** | El núcleo `SynOP/crates/` contiene exclusivamente primitivas agnósticas al modelo; las arquitecturas específicas de checkpoints (`Dory2Llm`, `MobiusDecoupledLlm`, `LoopedDecoderLlm`, `DiffusionAdaptiveLlm`) residen fuera de los crates principales en `SynOP-Serve/src/models/`.
:::

---

## 1. Síntesis arquitectónica: familias de artículos hacia L0–L6 + `SynOP-Serve`

La profundidad recurrente con pesos compartidos (*weight-tied*), la memoria desacoplada de conocimiento y razonamiento, la difusión discreta no autorregresiva y la decodificación especulativa multietapa convergen en un cuello de botella de sistemas compartido: **ancho de banda HBM de lectura de pesos, crecimiento de memoria KV/estado indexado por bucle y latencia de verificación bajo profundidad dinámica**. SynOP resuelve estas restricciones a través de capas estrictamente acíclicas sin filtrar lógica de familia de modelos hacia los crates inferiores (`INV-5`):

```mermaid
flowchart TD
    subgraph PAPERS["Familias de artículos de investigación (35 fuentes verificadas)"]
        P_HW["Especificación de hardware: Ventana de política de acceso persistente L2 CUDA"]
        P_LOOP["Razonamiento en bucle: ACT, Universal Transformers, Huginn, Ouro, Dory 2.0"]
        P_LIN["RNN lineal y normalización: DeltaProduct (Householder), DiT (AdaLN-Zero)"]
        P_MOB["Difusión desacoplada y en bucle: Intern-S2-Mobius, Looped-DiT, LoopMDM, Dual-Loop Carry, Mobius Video"]
        P_DLM["LMs de difusión discreta: MDLM, LLaDA, Dream 7B, BD3-LM, TiDAR"]
        P_SPEC["Decodificación especulativa: Leviathan/Chen, MTP, DeepSeek-V3, Medusa, EAGLE 1-3, DFlash, DSpark, DLoop"]
        P_SYS["Serving en bucle y destilación: CDB, PLT, WaveFront, LoopFold, LoopCache, Hinton KD"]
    end

    subgraph L0["Capa 0: synop-hal (Abstracción de hardware)"]
        O_L0["L2AccessProperty, L2CacheCapabilities, L2AccessPolicyWindow, HardwareDevice L2 API, StreamL2PinGuard"]
    end

    subgraph L1["Capa 1: synop-compute (CPU + kernels CUDA NVRTC)"]
        O_L1A["gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update"]
        O_L1B["BlockDiffMaskTag, block_diffusion_attn_fwd, dlm_token_confidence_fwd, concat_last_dim_2d_fwd"]
    end

    subgraph L3["Capa 3: synop-nn (Primitivas neuronales agnósticas al modelo)"]
        O_L3A["LoopedTransformerBlock, LoopedTransformerConfig, InputInjectionMode"]
        O_L3B["LoopedDiTBlock, DualLoopStateCarry, LatentCycleShiftSchedule"]
        O_L3C["SharedMemoryFfnPool, MobiusBackwardResidual, MobiusAttentionReasoner, MobiusDecoupledBlock"]
        O_L3D["DiscreteDiffusionScheduler, DiscreteNoiseSchedule, RemaskPolicy, TiDarDualStepOutcome"]
        O_L3E["SpeculativeDrafter SPI, MtpModuleChain, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DLoopSpeculativeDrafter"]
    end

    subgraph L5["Capa 5: synop-serve (Runtime de inferencia pura, INV-5)"]
        O_L5A["LoopedL2ResidencyPlanner, CrossLoopBatchScheduler, DynamicHaltingCompactor, ContinuousDepthBatcher"]
        O_L5B["LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator"]
        O_L5C["RecurrentKvCacheMode, ComposableKvCache::rewind_layer_sequence, KvRewindReceipt, KvCacheManager"]
        O_L5D["SpecDraftStrategy (10 modos incl. Medusa/EAGLE/SelfLoop/DLoop), SpeculativeDecodeCoordinator, FrontierSpeculativeBridge"]
    end

    subgraph L6["Capa 6: synop-framework::distill (Entrenamiento sin RL)"]
        O_L6["DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, OpdDivergenceKind, depth_distillation_step"]
    end

    subgraph EXT["SynOP-Serve externo (Motores de serving específicos de modelo)"]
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
    O_L6 -.->|"Alineación elástica de profundidad"| O_EXT
```

### Ciclo de vida de ejecución entre capas

1. **L0 (`synop-hal`) -> L5 (`synop-serve`)**: `HardwareDevice::l2_cache_capabilities()` consulta las capacidades de caché L2 persistente de CUDA (`CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`). `LoopedL2ResidencyPlanner` clasifica el conjunto de trabajo de un núcleo en bucle como `L2PinnedWholeBlock`, `L2PinnedMicroLoop` o `HbmBoundCrossLoopAndSelfSpec`, y `LoopedL2Plan::try_pin_buffer` crea una guarda RAII `StreamL2PinGuard` que vincula `L2AccessPolicyWindow` al flujo de ejecución activo.
2. **L1 (`synop-compute`) -> L3 (`synop-nn`) y `SynOP-Serve`**: Los kernels fusionados de CPU/CUDA NVRTC proporcionan recurrencia exacta de Householder de rango $n_h$ (`gated_deltaproduct_recurrence`), normalización condicionada por bucle (`adaln_rmsnorm`), interpolación en costuras de bucle (`adaptive_delta_state_update`), atención de difusión discreta en 5 modos (`block_diffusion_attn_fwd`) y reducción en un solo kernel de argmax/confianza/margen/entropía (`dlm_token_confidence_fwd`).
3. **L3 (`synop-nn`) -> L5 (`synop-serve`)**: Las implementaciones de `SpeculativeDrafter` (`MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`) se componen con `DLoopSpeculativeDrafter<D>` sin parámetros adicionales y se adaptan directamente a la verificación y reversión de `SpecTreeCandidate` en L5 mediante `FrontierSpeculativeBridge` y `SpeculativeDecodeCoordinator`.
4. **Codiseño de planificación y KV en L5 (`synop-serve`)**: `RecurrentKvCacheMode::{PerLoop, LastLoop}` y `ComposableKvCache::rewind_layer_sequence` acotan la memoria KV de atención recurrente a $O(1)$ respecto al número de bucles, mientras que `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` y `LoopCacheCycleBatcher` amortizan las lecturas de pesos en HBM entre profundidades heterogéneas y roles Draft/Verify.
5. **L6 (`synop-framework::distill`) -> Tasa de aceptación en serving**: `DepthDistillationTrainer` alinea las distribuciones de bucles menos profundos $p_S$ hacia las de bucles docentes más profundos $p_T$ mientras rastrea la probabilidad teórica exacta de aceptación autoespeculativa de un solo token `loop_draft` $p_{\text{accept}} = \sum_v \min(p_T(v), p_S(v))$, cerrando el ciclo de entrenamiento a serving sin acoplar los runtimes de inferencia a los frameworks de entrenamiento.

---

## 2. Catálogo verificado de artículos de investigación y especificaciones de hardware

Cada cita a continuación ha sido verificada frente a identificadores primarios de arXiv o documentación técnica oficial. Los trabajos publicados como lanzamientos técnicos oficiales en lugar de preprints en arXiv citan directamente sus URLs oficiales exactas.

| # | Nombre corto | Título verificado | Autores / Organización | Foro / Año | Identificador verificado / URL | Capas y objetos principales mapeados |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **ACT** | *Adaptive Computation Time for Recurrent Neural Networks* | Alex Graves (Google DeepMind) | arXiv 2016 | `arXiv:1603.08983` | L3 `LoopedTransformerBlock`; L5 `DynamicHaltingCompactor`, `HaltDecision`; `LoopedDecoderLlm` |
| 2 | **Universal Transformers** | *Universal Transformers* | Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (Google Brain / DeepMind / UvA) | ICLR 2019 | `arXiv:1807.03819` | L3 `LoopedTransformerBlock`, `InputInjectionMode::Additive`; `LoopedDecoderLlm` |
| 3 | **Huginn (Recurrent Depth)** | *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | Jonas Geiping, Tom Goldstein et al. (UMD / MPI / LLNL) | Feb 2025 | `arXiv:2502.05171` | L3 `LoopedTransformerConfig::huginn_gated`, `InputInjectionMode::Gated`; `LoopInjectionKind::ConcatAdapter`, `LoopedDecoderLlm` |
| 4 | **Ouro (LoopLM)** | *Scaling Latent Reasoning via Looped Language Models* | Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, ..., Tianle Cai, Ge Zhang, Wenhao Huang, Yoshua Bengio, Jason Eshraghian (ByteDance Seed et al.) | Oct 2025 | `arXiv:2510.25741` | L3 `LoopedTransformerBlock`; L5 `CrossLoopBatchScheduler`; `LoopedDecoderLlm` (`ouro`) |
| 5 | **Dory 2.0** | *NVIDIA Nemotron Labs Dory 2.0 (`Dory2.0-4B` — Elastic Latent Recurrence)* | NVIDIA Research / Nemotron Labs | Publicación oficial de investigación | `https://research.nvidia.com/labs/nemotron/dory2.0/` | L1 `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`; L5 `RecurrentKvCacheMode::LastLoop`, `SpecDraftStrategy::SelfLoopDraft`; L6 `DepthDistillationTrainer`; `Dory2Llm` |
| 6 | **DeltaProduct** | *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products* | Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi | Feb 2025 | `arXiv:2502.10297` | L1 `gated_deltaproduct_recurrence`; `Dory2GatedDeltaProductLayer` |
| 7 | **DiT (AdaLN-Zero)** | *Scalable Diffusion Models with Transformers* | William Peebles, Saining Xie | ICCV 2023 | `arXiv:2212.09748` | L1 `adaln_rmsnorm`; L3 `LoopedDiTBlock::zero_init_adaln`; `Dory2AdaLn` |
| 8 | **Intern-S2-Mobius / Mobius-v0** | *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* | Intern-S2-Mobius Team (Kai Chen, Jifeng Ding, Ning Ding, Dahua Lin, et al., Shanghai AI Laboratory) | Ago 2026 | `arXiv:2608.14290` | L3 `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock`; `MobiusDecoupledLlm` |
| 9 | **Looped-DiT** | *Looped Diffusion Transformer (Looped-DiT)* | Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang, Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang (SenseTime / Tsinghua / NTU) | Sep 2026 | `arXiv:2609.40305` | L3 `LoopedDiTConfig`, `LoopedDiTBlock` (Self-Modulating Attention + supervisión profunda) |
| 10 | **LoopMDM** | *Looped Diffusion Language Models* | Sanghyun Lee, Chunsan Hong, Seungryong Kim, Jonghyun Lee, Jongho Park, Dongmin Park | May 2026 | `arXiv:2605.26106` | L3 `DualLoopStateCarry`; `DiffusionAdaptiveVariant::LoopMdm`, `DiffusionAdaptiveLlm` |
| 11 | **Don't Restart the Loop** | *Don't Restart the Loop: Carrying State in Looped Diffusion Language Models* | Emmanouil Angelis, Tobias Höppe, Vincent Pauline, Kalyan Varma Nadimpalli, Stefan Bauer (Helmholtz AI / TUM / MCML) | Dic 2026 | `arXiv:2612.24815` | L3 `DualLoopStateCarry` (arrastre de estado horizontal + vertical); `DualLoopDlmOutput`, `DiffusionAdaptiveLlm::run_iterative_dlm_denoise` |
| 12 | **Mobius Video Looping** | *Mobius: Text to Seamless Looping Video Generation via Latent Shift* | Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao | SIGGRAPH / Feb 2025 | `arXiv:2502.20307` | L3 `LatentCycleShiftSchedule` |
| 13 | **MDLM** | *Simple and Effective Masked Diffusion Language Models* | Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, Volodymyr Kuleshov (Cornell) | NeurIPS 2024 | `arXiv:2406.07524` | L3 `DiscreteNoiseSchedule::{CosineMask, LogLinear}`, `DiscreteDiffusionScheduler` |
| 14 | **LLaDA** | *LLaDA: Large Language Diffusion Models* | Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li (RUC / Ant Group) | Feb 2025 | `arXiv:2502.09992` | L1 `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`; L3 `DiscreteDiffusionScheduler::llada_default`, `RemaskPolicy::{LowConfidence, SemiArBlock}`; `DiffusionAdaptiveVariant::{LLaDA, LLaDAMoe}` |
| 15 | **Dream 7B** | *Dream 7B: Diffusion Large Language Models* | Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, Lingpeng Kong (HKU / Huawei Noah's Ark Lab) | Ago 2025 | `arXiv:2508.15487` | L3 `RemaskPolicy::TopKMargin`, `DiscreteDiffusionScheduler`; `DiffusionAdaptiveVariant::Dream` |
| 16 | **Block Diffusion (BD3-LM)** | *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* | Marianne Arriola et al. (Cornell / Kuleshov Group) | ICLR 2025 (Oral) | `arXiv:2503.09573` | L1 `BlockDiffMaskTag::BlockDiffusion`; L3 `DiscreteDiffusionScheduler::diffusion_gemma_default`; `DiffusionAdaptiveVariant::DiffusionGemma` |
| 17 | **TiDAR** | *TiDAR: Think in Diffusion, Talk in Autoregression* | Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Jan Kautz, Ce Zhang, Pavlo Molchanov (NVIDIA / UChicago / GaTech) | Nov 2025 | `arXiv:2511.08923` | L1 `BlockDiffMaskTag::HybridPrefixBidirectional`; L3 `TiDarJointLossReport`, `TiDarDualStepOutcome`, `compute_tidar_joint_loss`, `tidar_verify_and_draft_step`; L5 `SpecDraftStrategy::TiDarSelfDraft`; `DiffusionAdaptiveVariant::TiDAR` |
| 18 | **Speculative Decoding** | *Fast Inference from Transformers via Speculative Decoding* | Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research) | ICML 2023 (Oral) | `arXiv:2211.17192` | L3 `DiscreteDiffusionScheduler::tidar_verify_and_draft_step`, `SpeculativeDrafter`; L5 `SpecDraftStrategy::DraftModel`, `SpeculativeDecodeCoordinator`; L6 `self_spec_accept_prob` |
| 19 | **Speculative Sampling** | *Accelerating Large Language Model Decoding with Speculative Sampling* | Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper (Google DeepMind) | Feb 2023 | `arXiv:2302.01318` | L5 `SpeculativeDecodeCoordinator::verify_and_commit_candidate`, `KvRewindReceipt` |
| 20 | **MTP (Multi-Token Prediction)** | *Better & Faster Large Language Models via Multi-token Prediction* | Gloeckle et al. (Meta FAIR) | ICML 2024 | `arXiv:2404.19737` | L3 `MtpDepthHead`, `MtpModuleChain`; L5 `SpecDraftStrategy::MtpChain` |
| 21 | **DeepSeek-V3 (Sequential MTP)** | *DeepSeek-V3 Technical Report* | DeepSeek-AI | Dic 2024 | `arXiv:2412.19437` | L3 `MtpDepthHead`, `MtpModuleChain::compute_mtp_training_loss` |
| 22 | **Medusa** | *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* | Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee et al. (Princeton / Together AI / UIUC / CMU) | ICML 2024 | `arXiv:2401.10774` | L5 `SpecDraftStrategy::MedusaHeads`, `SpecTreeCandidate` |
| 23 | **EAGLE** | *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (PKU / MSR / Waterloo / Vector) | ICML 2024 | `arXiv:2401.15077` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate`, `SpeculativeDecodeCoordinator` |
| 24 | **EAGLE-2** | *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | EMNLP 2024 | `arXiv:2406.16858` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate` (árbol dinámico `parent_indices` / `depths`) |
| 25 | **EAGLE-3** | *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | Mar 2025 | `arXiv:2503.01840` | L3 `DraftContext::target_layer_contexts`; L5 `SpecDraftStrategy::EagleTree` |
| 26 | **DFlash** | *DFlash: Block Diffusion for Flash Speculative Decoding* | Jian Chen, Yesheng Liang, Zhijian Liu (UC San Diego) | Feb 2026 | `arXiv:2602.06036` | L3 `DFlashBlockDiffusionDrafter`, `DrafterKind::DFlashBlockDiffusion`; L5 `SpecDraftStrategy::DFlashBlockDiffusion` |
| 27 | **DSpark** | *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation* | Xin Cheng, Xingkai Yu, Chenze Shao et al. (Peking University / DeepSeek-AI) | Jul 2026 | `arXiv:2607.05147` | L3 `DSparkConfidenceDrafter`, `VerificationLengthScheduler`, `HardwareAwareConfidenceScheduler`; L5 `SpecDraftStrategy::DSparkConfidence` |
| 28 | **NAVER DLoop** | *DLoop: Looped Speculative Decoding* | Geonmo Gu, Byeongho Heo, HeeJae Jun, Yoohoon Kang, Sangmin Lee, Sangdoo Yun, Dongyoon Han (NAVER AI Lab / NAVER AI Search Platform / Korea University) | Oct 2026 | `arXiv:2610.07659` | L3 `DLoopConfidenceMetric`, `dloop_stage_confidence`, `DLoopConfig`, `DLoopStageRecord`, `DLoopLoopedProposal`, `DLoopLoopAwareLossReport`, `compute_dloop_loop_aware_loss`, `DLoopSpeculativeDrafter<D>`; L5 `SpecDraftStrategy::DLoopConfidenceGated` |
| 29 | **Continuous Depth Batching (CDB)** | *Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching* | Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis | Ago 2026 | `arXiv:2608.09444` | L5 `PendingDepthToken`, `CdbStepReport`, `CdbStats`, `ContinuousDepthBatcher`, `CrossLoopBatchScheduler` |
| 30 | **Parallel Loop Transformer (PLT)** | *Parallel Loop Transformer for Efficient Test-Time Computation Scaling* | Bohong Wu et al. (ByteDance Seed) | Oct 2025 | `arXiv:2510.24824` | L5 `CrossLoopWave`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` |
| 31 | **WaveFront Decoding (WFD)** | *WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models* | Ha & Kim | Sep 2026 | `arXiv:2609.23033` | L5 `LoopFoldEntry`, `LoopFoldWave`, `LoopFoldSchedule`, `LoopFoldPlanner` |
| 32 | **LoopFold** | *LoopFold: Parallelizing Recurrent Depth in Looped Transformers* | Feichen Song, Boyi Zeng, Yiqin Hao, Shixiang Song, He Li, Yizhou Yang, Zitong Wang, Yifan Liu, Ziwei He, Zhouhan Lin | Oct 2026 | `arXiv:2610.35556` | L5 `LoopFoldPlanner`, `LoopFoldSchedule`; `Dory2Llm::forward_loop_folded_prefill` |
| 33 | **LoopCache** | *LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers* | Zizhuo Fu, Haochen Huang, Shengxuan Qiu, Linye Wei, Ziyu Tang, Runsheng Wang, Meng Li | Nov 2026 | `arXiv:2611.24301` | L5 `LoopCacheTokenRole`, `LoopCacheAlignedBatch`, `LoopCacheCycleBatcher` |
| 34 | **Knowledge Distillation** | *Distilling the Knowledge in a Neural Network* | Geoffrey Hinton, Oriol Vinyals, Jeff Dean (Google) | 2015 (NIPS 2014 Workshop) | `arXiv:1503.02531` | L6 `DepthDistillationConfig` (escalado $T^2$), `depth_distillation_step`, `DepthDistillationTrainer` |
| 35 | **CUDA L2 Cache Persistence** | *CUDA C++ Programming Guide — L2 Cache Access Management (`cudaAccessPolicyWindow` / `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`)* | NVIDIA Developer Documentation | CUDA 11.0+ (SM 8.0+) | `https://docs.nvidia.com/cuda/cuda-c-programming-guide/#l2-cache-access-management` | L0 `L2AccessProperty`, `L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`; L5 `GpuL2HardwareProfile`, `LoopedL2ResidencyPlanner` |

---

## 3. Capa 0: Fijación persistente en caché L2 por hardware (`synop-hal`)

### Fundamento de investigación y hardware
- **Especificación:** NVIDIA CUDA 11.0+ L2 Cache Access Management (`cudaAccessPolicyWindow`, `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`, `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`, `cuCtxResetPersistingL2Cache`) en GPUs Ampere (SM 8.0) y posteriores.
- **Idea central:** Los núcleos en bucle con pesos compartidos y los pools de FFN compartidos globalmente (`SharedMemoryFfnPool`, `Dory2Llm::recurrent_layers`) leen tensores de pesos idénticos en los bucles $k = 1, 2, \dots, K$. Reservar una cuota de caché L2 persistente y marcar los búferes de pesos como `Persisting`, mientras las activaciones en streaming usan `Streaming`, mantiene los pesos calientes en la SRAM L2 en chip (5–24 TB/s) en lugar de releerlos desde HBM/GDDR (1–8 TB/s) en los bucles $2 \dots K$.

### Desglose objeto por objeto (`crates/synop-hal/src/`)

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 1 | `L2AccessProperty` | `enum` (`#[repr(i32)]`) | `crates/synop-hal/src/core/types.rs` |
| 2 | `L2CacheCapabilities` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 3 | `L2AccessPolicyWindow` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 4 | `HardwareDevice` L2 Persistence API | métodos de `trait` + impl `CudaDevice` | `crates/synop-hal/src/core/device.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs` |
| 5 | `StreamL2PinGuard<'a>` | `struct` (RAII) | `crates/synop-hal/src/core/device.rs` |

#### 1. `L2AccessProperty` (`synop_hal::L2AccessProperty`)
- **Definición:** Enumeración de 4 bytes con ABI fijada (`#[repr(i32)]`) que corresponde a `CUaccessProperty` de CUDA: `Normal = 0` (por defecto), `Streaming = 1`, `Persisting = 2`.
- **Invariantes y rol entre capas:** Verificado en tiempo de compilación (`size_of::<L2AccessProperty>() == 4`) y traducido directamente a `CU_ACCESS_PROPERTY_*` dentro de `accel/cuda/driver/ffi_vtable.rs`.

#### 2. `L2CacheCapabilities` (`synop_hal::L2CacheCapabilities`)
- **Campos:** `l2_cache_bytes: usize`, `max_persisting_l2_bytes: usize`, `max_access_policy_window_bytes: usize`, `supports_l2_pinning: bool`.
- **Constructores y sondeo:** `L2CacheCapabilities::unsupported_with_l2(l2_bytes)` proporciona un respaldo seguro para CPU, Metal o backends anteriores a SM80. En CUDA, `CudaDevice` consulta `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` y `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE` y establece `supports_l2_pinning = vtable.supports_l2_persistence_api() && max_persisting_l2_bytes > 0 && max_access_policy_window_bytes > 0`.
- **Rol entre capas:** Consumido por `GpuL2HardwareProfile::from_hal_capabilities` y `LoopedL2Plan::try_pin_buffer` en la Capa 5.

#### 3. `L2AccessPolicyWindow` (`synop_hal::L2AccessPolicyWindow`)
- **Campos:** `base_ptr: u64`, `num_bytes: usize`, `hit_ratio: f32`, `hit_prop: L2AccessProperty`, `miss_prop: L2AccessProperty`.
- **Métodos e invariantes:**
  - `persisting(base_ptr, num_bytes, hit_ratio) -> HalResult<Self>`: asigna `hit_prop = Persisting`, `miss_prop = Streaming`; rechaza `num_bytes > 0 && base_ptr == 0` (`HalError::NullPointer`) y valores de `hit_ratio` no finitos o fuera de `[0.0, 1.0]`.
  - `disabled() -> Self`: ventana oficial de reinicio de CUDA (`num_bytes = 0`, `Normal`/`Normal`).
  - `validate() -> HalResult<()>`: prohíbe además `miss_prop == Persisting` conforme a la especificación de CUDA.
  - `is_disabled() -> bool`: devuelve `self.num_bytes == 0`.

#### 4. API del `trait` de persistencia L2 de `HardwareDevice` y despacho en `CudaDevice`
- **Métodos del `trait` (`crates/synop-hal/src/core/device.rs`):**
  - `l2_cache_capabilities(&self) -> L2CacheCapabilities`
  - `set_persisting_l2_cache_size(&self, bytes: usize) -> HalResult<usize>`
  - `reset_persisting_l2_cache(&self) -> HalResult<()>`
  - `set_stream_l2_access_window(&self, stream: &dyn ExecutionStream, window: &L2AccessPolicyWindow) -> HalResult<()>`
  - `clear_stream_l2_access_window(&self, stream: &dyn ExecutionStream) -> HalResult<()>` (por defecto envía `L2AccessPolicyWindow::disabled()`).
- **Enlace del controlador CUDA (`crates/synop-hal/src/accel/cuda/driver/backend.rs`):** Acota `bytes` a `max_persisting_l2_bytes` antes de llamar a `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`, invoca `cuCtxResetPersistingL2Cache()` y valida `window.num_bytes <= max_access_policy_window_bytes` antes de empaquetar un `CuStreamAttrValue` de 64 bytes para `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`.

#### 5. `StreamL2PinGuard<'a>` (`synop_hal::StreamL2PinGuard`)
- **Campos (privados):** `device: &'a dyn HardwareDevice`, `stream: &'a dyn ExecutionStream`, `window: L2AccessPolicyWindow`, `active: bool`.
- **Métodos e invariante RAII:** `StreamL2PinGuard::pin(device, stream, window)` instala la ventana en `stream`; `window()` e `is_active()` inspeccionan el estado; `release(self) -> HalResult<()>` limpia explícitamente la ventana y desarma `Drop`; `Drop` garantiza que `clear_stream_l2_access_window` se ejecute automáticamente incluso en retornos tempranos por error, evitando que líneas persistentes residuales contaminen kernels posteriores fuera de bucle.

---

## 4. Capa 1: Kernels híbridos recurrentes, de condicionamiento de bucle y de difusión discreta (`synop-compute`)

### Fundamento de investigación y formulación matemática central
- **DeltaProduct (`arXiv:2502.10297`, Siems et al. 2025):** DeltaNet estándar ejecuta un paso de gradiente en línea de rango 1 por token. DeltaProduct generaliza esto a $n_h \ge 1$ pasos secuenciales de Householder de rango 1 por token, formando un operador de transición diagonal-más-rango-$n_h$ $\prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$. Permitir $\beta_{t,j} \in (0, 2)$ (`allow_neg_eigval = true`) introduce autovalores negativos (reflexiones de Householder cuando $\beta \to 2$), habilitando seguimiento exacto de estados en grupos finitos y una extrapolación de longitud más sólida.
- **DiT AdaLN (`arXiv:2212.09748`, Peebles & Xie 2023) y Dory 2.0 (`research.nvidia.com/labs/nemotron/dory2.0/`):** El condicionamiento por índice de bucle requiere modulación afín sobre RMSNorm (`adaln_rmsnorm`) e interpolación suave del estado residual a través de las fronteras de bucle (`adaptive_delta_state_update`).
- **Atención y confianza de difusión discreta (`arXiv:2502.09992`, `arXiv:2503.09573`, `arXiv:2511.08923`):** Unificar las máscaras Causal, Bidireccional, Ventana Deslizante, Difusión por Bloques (BD3-LM) e Híbrida Prefijo-Causal + Bloque-Bidireccional de TiDAR en un único kernel de softmax en línea residente en dispositivo elimina la sincronización host-dispositivo en las rutas críticas de inferencia DLM.

### Desglose objeto por objeto (`crates/synop-compute/src/`)

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 6 | `gated_deltaproduct_recurrence` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 7 | `adaln_rmsnorm` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 8 | `adaptive_delta_state_update` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 9 | `BlockDiffMaskTag` | `enum` (`#[repr(u32)]`) | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 10 | `block_diffusion_attn_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 11 | `dlm_token_confidence_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 12 | `concat_last_dim_2d_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |

#### 6. `gated_deltaproduct_recurrence` (`synop_compute::gated_deltaproduct_recurrence`)
- **Firma y contratos tensoriales:** Entradas `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]` (`F32` denso, mutable, `H_v % H_k == 0`, `n_h >= 1`); devuelve `[B, S, H_v, D_v]`.
- **Recurrencia exacta:** Para cada token $t \in [0, S)$ y cabeza de valor $h_v$ mapeada a la cabeza de clave $h_k = \lfloor h_v / (H_v / H_k) \rfloor$:
  $$g_t = -\exp(a_{\log}[h_v]) \cdot \operatorname{softplus}(a_{t,h_v} + b_{\Delta t}[h_v]), \qquad S \leftarrow \exp(g_t)\, S$$
  Para $j = 0 \dots n_h - 1$:
  $$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + 10^{-6}}}, \quad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2 & \text{if } \texttt{allow\_neg\_eigval} \\ 1 & \text{otherwise} \end{cases}, \quad S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}(v_{t,j} - S^\top \hat{k}_{t,j})\right)^\top$$
  $$y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}\,\sqrt{D_k}}\right)$$
- **Despacho y rol entre capas:** Admite `NativeCuda` (`hcuda::cuda_gated_deltaproduct_recurrence`), `NativeCpu` y `HostBridged`. Impulsa `Dory2GatedDeltaProductLayer` en `SynOP-Serve`.

#### 7. `adaln_rmsnorm` (`synop_compute::adaln_rmsnorm`)
- **Firma y contratos tensoriales:** `x: [..., D]`, `weight: [D]`, `scale` y `shift` difundibles (`[D]` o `[..., D]`), `eps >= 0.0` finito (`F32` denso).
- **Fórmula:**
  $$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2, -1) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$
- **Invariantes y rol entre capas:** Resuelve modulación por fila frente a difusión (*broadcast*) mediante `resolve_adaln_modulation` sin asignaciones redundantes cuando `scale`/`shift` tienen una sola fila. Consumido por `LoopedDiTBlock` en L3 y `Dory2AdaLn` en `SynOP-Serve`.

#### 8. `adaptive_delta_state_update` (`synop_compute::adaptive_delta_state_update`)
- **Firma y contratos tensoriales:** `state: [..., D]`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]` (`F32` denso).
- **Fórmula:**
  $$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$
  donde $\operatorname{softplus}(u)$ conmuta suavemente a $u$ para $u > 20$ y a $e^u$ para $u < -20$ para evitar desbordamiento (*overflow*) o subdesbordamiento (*underflow*) en punto flotante.
- **Rol entre capas:** Impulsa las transiciones de estado en las costuras de bucle dentro de `SynOP-Serve::Dory2StateUpdate`.

#### 9. `BlockDiffMaskTag` (`synop_compute::BlockDiffMaskTag`)
- **Variantes (`#[repr(u32)]`):**
  - `Causal = 0`: $k_j \le q_i$
  - `Bidirectional = 1`: visibilidad total todos-con-todos (LLaDA / Dream / DFlash)
  - `SlidingWindow = 2`: $k_j \le q_i < k_j + \text{param0}$
  - `BlockDiffusion = 3`: $\lfloor k_j / B \rfloor \le \lfloor q_i / B \rfloor$ con $B = \text{param0}$ (BD3-LM / DiffusionGemma)
  - `HybridPrefixBidirectional = 4`: máscara TiDAR — causal sobre $[0, P)$ ($P = \text{param0}$), mientras que los tokens de sufijo $q_i \ge P$ atienden de forma causal al prefijo limpio $[0, P)$ y de forma bidireccional por bloques a lo largo de los bloques de sufijo de longitud $\text{param1}$.

#### 10. `block_diffusion_attn_fwd` (`synop_compute::block_diffusion_attn_fwd`)
- **Firma y contratos tensoriales:** `q: [B, H_q, S_q, D_k]`, `k: [B, H_kv, S_k, D_k]`, `v: [B, H_kv, S_k, D_v]` (`H_q % H_kv == 0`), `mask: BlockDiffMaskTag`, `param0`, `param1`, `softcap: f32`; devuelve `(out: [B, H_q, S_q, D_v], lse: [B, H_q, S_q])`.
- **Invariantes y rol entre capas:** Ejecuta softmax en línea con `softcap * tanh(score / softcap)` opcional en CUDA NVRTC (`synop_block_diffusion_attn_fwd`) o CPU. Impulsa `DFlashBlockDiffusionDrafter` en L3 y `SynOP-Serve::DiffusionAdaptiveLlm`.

#### 11. `dlm_token_confidence_fwd` (`synop_compute::dlm_token_confidence_fwd`)
- **Firma y salidas:** Recibe `logits: [N, V]` o `[B, S, V]` y `temperature: f32` (acotada $\ge 10^{-4}$); devuelve 4 tensores residentes en dispositivo: `(pred_ids: I32, conf: F32, margin: F32, entropy: F32)` calculando el ID de token argmax, la probabilidad máxima $p_{(1)}$, el margen top-2 $p_{(1)} - p_{(2)}$ y la entropía de Shannon $-\sum_v p_v \ln p_v$ en una única pasada fusionada CUDA NVRTC (`synop_dlm_token_confidence_fwd`).
- **Rol entre capas:** Elimina las lecturas de retorno al host de `[B, S, V]` en `DiscreteDiffusionScheduler` (L3), `MtpModuleChain` / `DFlashBlockDiffusionDrafter` / `DSparkConfidenceDrafter` (L3) y `SynOP-Serve::DiffusionAdaptiveLlm`.

#### 12. `concat_last_dim_2d_fwd` (`synop_compute::concat_last_dim_2d_fwd`)
- **Firma y rol:** Concatenación 2D en la última dimensión residente en dispositivo `a: [N, Da], b: [N, Db] -> [N, Da + Db]` (`synop_concat_last_dim_2d_fwd`), eliminando viajes de ida y vuelta al host dentro de `MtpDepthHead` y `DSparkConfidenceDrafter` en L3.

*(Otros kernels híbridos auxiliares en L1 dentro de `hybrid_ops.rs` también invocados por `Dory2Llm` incluyen `causal_conv1d_silu` para convolución causal depthwise en el sitio `[B, C, K-1]` + SiLU y `rmsnorm_gated` para proyección de salida RMSNorm con compuerta SiLU.)*

---

## 5. Capa 3: Transformers en bucle, difusión en bucle e Intern-S2-Mobius (`synop-nn`)

### 5.1 Transformers de profundidad recurrente con pesos compartidos (`crates/synop-nn/src/looped_transformer.rs`)

- **Artículos:**
  - **ACT** (*Adaptive Computation Time for Recurrent Neural Networks*, Graves 2016, `arXiv:1603.08983`): probabilidad escalar de detención por paso $p_k = \sigma(w_h^\top h_k + b_h)$, deteniéndose una vez que $\sum_{j \le k} p_j \ge 1 - \epsilon$ y emitiendo el estado ponderado convexamente $y = \sum_k w_k h_k$ con peso remanente $R = 1 - \sum_{j < k} p_j$.
  - **Universal Transformers** (Dehghani et al., ICLR 2019, `arXiv:1807.03819`): bloque paralelo de autoatención + FFN con pesos compartidos iterado en profundidad con embeddings de coordenadas de paso y detención ACT.
  - **Huginn-0125** (*Scaling up Test-Time Compute with Latent Reasoning*, Geiping et al. 2025, `arXiv:2502.05171`): `prelude -> K × shared core -> coda` con adaptador de reinyección de entrada que escala el cómputo en tiempo de prueba en el espacio latente continuo.
  - **Ouro** (*Scaling Latent Reasoning via Looped Language Models*, Zhu et al. / ByteDance Seed 2025, `arXiv:2510.25741`): LoopLMs preentrenados con 7.7T tokens con profundidad recurrente con compuerta y asignación de profundidad regularizada por entropía.

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 13 | `InputInjectionMode` | `enum` | `crates/synop-nn/src/looped_transformer.rs` |
| 14 | `LoopedTransformerConfig` | `struct` | `crates/synop-nn/src/looped_transformer.rs` |
| 15 | `LoopedTransformerBlock` | `struct` (`Module`, `PortModule`) | `crates/synop-nn/src/looped_transformer.rs` |

#### 13. `InputInjectionMode` (`synop_nn::InputInjectionMode`)
- **Variantes:**
  - `None`: residual recurrente puro $h_{\text{in}} = h_k$.
  - `Additive`: anclaje de entrada de Universal Transformer / Inkling Mini $h_{\text{in}} = h_k + x_0$ para $k > 0$.
  - `Gated`: compuerta de anclaje convexa de Huginn/Ouro $g = \sigma(W_g h_k)$, $h_{\text{in}} = g \odot h_k + (1 - g) \odot x_0$ para $k > 0$.

#### 14. `LoopedTransformerConfig` (`synop_nn::LoopedTransformerConfig`)
- **Campos:** `d_model`, `d_ff`, `min_loops`, `max_loops`, `input_injection: InputInjectionMode`, `use_step_embedding: bool`, `halting_threshold: Option<f32>`, `norm_eps: f32`.
- **Preajustes:** `inkling_mini(d_model, d_ff, max_loops)` (`Additive`, `use_step_embedding = true`, `halting_threshold = Some(0.92)`) y `huginn_gated(d_model, d_ff, max_loops)` (`Gated`, `halting_threshold = None`).

#### 15. `LoopedTransformerBlock` (`synop_nn::LoopedTransformerBlock`)
- **Campos:** `cfg`, `prelude_proj: Linear`, `recurrent_body: Vec<HybridSequenceBlock>`, `injection_gate: Option<Linear>`, `halting_gate: Option<Linear>`, `coda_norm: RmsNorm`.
- **Puertos y métodos:** Exporta `PORT_LOOP_STEPS = "loop_steps"`. Acepta cualquier `Vec<Arc<dyn SequenceMixer>>` (Softmax GQA/MLA, LinearAttention GDN/KDA o SSM `SsmBlock`) dentro de `recurrent_body` con conteo de parámetros $O(1)$ independiente de `max_loops`. `forward_looped_with_overlay` aplica la proyección de preludio $x_0$, anclaje de entrada por paso, embedding sinusoidal de paso de bucle $e_k$ (`NoiseFlowScheduler::sinusoidal_timestep_embedding` con período base `1_000.0`), recorrido compartido de `recurrent_body`, acumulación opcional de detención ACT (`mean_dim(h, 1)` -> `halting_gate` -> `Sigmoid`, deteniéndose una vez que `k + 1 >= min_loops && cum_halt + p_k >= thresh`) y `coda_norm`. Propaga `ParamOverlay` (LoRA/QLoRA) a través de cada iteración.

---

### 5.2 Difusión visual en bucle, arrastre de estado de doble bucle y vídeo en bucle continuo (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **Artículos:**
  - **Looped-DiT** (Chng et al., Sep 2026, `arXiv:2609.40305`): itera un bloque DiT con pesos compartidos $K$ veces dentro de cada paso de eliminación de ruido, introduciendo **Self-Modulating Attention** para evitar el colapso de características entre bucles y **supervisión profunda de bucles intermedios** sobre las $K$ salidas.
  - **LoopMDM** (*Looped Diffusion Language Models*, Lee et al., May 2026, `arXiv:2605.26106`) y **Don't Restart the Loop** (Angelis et al., Dic 2026, `arXiv:2612.24815`): preservan estados latentes internos tanto a través de los pasos de tiempo externos de eliminación de ruido $t$ (**arrastre horizontal**) como de las iteraciones internas de profundidad $k$ (**arrastre vertical**) en lugar de reiniciar los estados ocultos en cada paso de eliminación de ruido.
  - **Mobius Video Looping** (*Mobius: Text to Seamless Looping Video Generation via Latent Shift*, Bi et al., SIGGRAPH / Feb 2025, `arXiv:2502.20307`): desplazamiento cíclico de fotogramas sin entrenamiento a través de los pasos de eliminación de ruido para que los fotogramas inicial y final ocupen campos receptivos interiores, eliminando las costuras temporales de bucle.

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 16 | `LoopedDiTConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 17 | `LoopedDiTBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 18 | `DualLoopStateCarry` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 19 | `LatentCycleShiftSchedule` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 16. `LoopedDiTConfig` (`synop_nn::LoopedDiTConfig`)
- **Campos:** `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `use_swiglu: bool`, `qk_norm: bool`, `mask_mode: AttentionMaskMode`, `pos_encoding: PositionEncodingKind`, `norm_eps: f32`. `standard()` construye una configuración Bidireccional, SwiGLU y QK-Norm.

#### 17. `LoopedDiTBlock` (`synop_nn::LoopedDiTBlock`)
- **Campos:** `cfg`, `norm1_weight`, `norm2_weight`, `ada_ln_proj: Linear` (`d_cond -> 6 * d_model`), `self_attn: UniversalAttention`, `self_mod_gate: Linear`, `mlp_gate: Option<Linear>`, `mlp_up: Linear`, `mlp_down: Linear`.
- **Métodos e invariantes matemáticos:**
  - `zero_init_adaln(&mut self, ctx)`: pone a cero el peso y el sesgo de `ada_ln_proj` para una inicialización identidad AdaLN-Zero exacta (`arXiv:2212.09748`).
  - `forward_single_loop_with_overlay`: proyecta `SiLU(cond_k)` en 6 fragmentos (`shift_msa`, `scale_msa`, `tanh(gate_msa)`, `shift_mlp`, `scale_mlp`, `tanh(gate_mlp)`), ejecuta `adaln_rmsnorm` de Capa 1, aplica **Self-Modulating Attention** ($\text{attn\_mod} = \text{attn\_raw} \odot \sigma(W_{\text{sm}} h_{\text{mod1}})$) con `gated_residual`, y luego ejecuta `adaln_rmsnorm` pre-FFN + FFN SwiGLU/GELU + `gated_residual`.
  - `forward_looped` / `forward_looped_with_overlay`: ejecuta $K = \text{cond\_per\_loop.len()}$ iteraciones con pesos compartidos y recopila opcionalmente los $K$ estados ocultos intermedios para supervisión profunda (`collect_deep_supervision == true`).

#### 18. `DualLoopStateCarry` (`synop_nn::DualLoopStateCarry`)
- **Campos:** `d_model`, `norm_eps`, `cur_norm: RmsNorm`, `horiz_norm: RmsNorm`, `vert_norm: RmsNorm`, `horiz_gate_proj: Linear` (`2D -> D`), `vert_gate_proj: Linear` (`2D -> D`).
- **Métodos e invariantes matemáticos:** `carry_step` / `carry_step_with_overlay` acepta `h_cur` 2D `[N, D]` o 3D `[B, S, D]` más `h_prev_step_opt` opcional (eje horizontal $t$) y `h_prev_loop_opt` opcional (eje vertical $k$). Cada eje activo ejecuta una interpolación sigmoide convexa:
  $$g = \sigma\!\left(W \left[\operatorname{RMSNorm}(h_{\text{acc}});\,\operatorname{RMSNorm}(h_{\text{prev}})\right] + b\right) \in (0, 1), \qquad h_{\text{acc}} \leftarrow h_{\text{acc}} + g \odot (h_{\text{prev}} - h_{\text{acc}})$$
  Garantiza preservación exacta de puntos fijos ($h_{\text{prev}} = h_{\text{acc}} \implies \text{output} = h_{\text{acc}}$) y acotación estricta de amplitud a través de trayectorias $t \times k$ arbitrarias. Consumido por `SynOP-Serve::DiffusionAdaptiveLlm` para `loop_mdm` y `dloop_dlm`.

#### 19. `LatentCycleShiftSchedule` (`synop_nn::LatentCycleShiftSchedule`)
- **Campos:** `num_frames: usize`, `stride: usize`.
- **Métodos e invertibilidad exacta:**
  - `step_shift_offset(step_idx, num_frames, stride)`: producto modular seguro contra desbordamiento en `u128` `(step_idx * stride) % num_frames`.
  - `shift_frames(ctx, video_latent, shift_offset)` / `unshift_frames(ctx, shifted, shift_offset)`: aplica `roll(ctx, tensor, -k, 1)` y `roll(ctx, tensor, +k, 1)` sobre tensores latentes de vídeo 4D `[B, F, S, D]` de modo que `out[:, f, :, :] == x[:, (f + k) % F, :, :]` y `unshift(shift(x, k), k) == x` bit a bit.
  - Auxiliares de instancia: `offset_at`, `shift_at_step`, `unshift_at_step`.

---

### 5.3 Desacoplamiento de conocimiento y razonamiento: Intern-S2-Mobius (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **Artículo:** *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (Shanghai AI Laboratory, Ago 2026, `arXiv:2608.14290`).
- **Idea central:** Los Transformers estándar acoplan estrechamente la memoria factual (FFNs por capa) con el razonamiento composicional (autoatención por capa). Mobius-v0 / Intern-S2-Mobius los separa en **(1) UN pool global compartido de memoria FFN con enrutamiento disperso**, **(2) $M$ razonadores independientes de autoatención** que consultan iterativamente el pool compartido mediante portadores de estado oculto (*hidden-state carriers*), y **(3) una conexión residual inversa indirecta** (*Indirect Backward Residual*) que permite a las etapas profundas revisitar representaciones superficiales y viceversa. Según los resultados publicados, iguala a un Transformer denso de 7B con el 62.6% de los datos de entrenamiento y logra casi $4\times$ de aceleración de extremo a extremo a escala 35B mediante razonamiento latente dinámico.

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 20 | `SharedMemoryFfnPool` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 21 | `MobiusBackwardResidual` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 22 | `MobiusAttentionReasoner` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 23 | `MobiusDecoupledConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 24 | `MobiusReasoningOutput` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 25 | `MobiusDecoupledBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 20. `SharedMemoryFfnPool` (`synop_nn::SharedMemoryFfnPool`)
- **Campos:** `d_model`, `d_ff`, `num_experts`, `top_k`, `norm: RmsNorm`, `router: Linear`, `expert_bank: SwiGluExpertBank`.
- **Métodos e invariantes:** `query_memory` / `query_memory_with_overlay` normaliza la entrada `[N, D]` o `[B, S, D]`, calcula el enrutamiento softmax sobre `num_experts`, renormaliza las probabilidades top-`k`, despacha expertos SwiGLU agrupados mediante `moe_topk_permute_fwd` de Capa 1 -> `SwiGluExpertBank::forward_grouped_with_overlay` -> `moe_unpermute_combine_fwd`, y devuelve `(memory_output, selected_expert_ids)`. `expert_load_histogram` tabula el balance de enrutamiento. Envuelto en `Arc<SharedMemoryFfnPool>` para que todos los bloques y los $M$ razonadores compartan un único bloque físico de pesos (cero duplicación, fijable en L2).

#### 21. `MobiusBackwardResidual` (`synop_nn::MobiusBackwardResidual`)
- **Campos:** `d_model`, `capacity`, `norm_eps`, `carrier_norm: RmsNorm`, `query_proj: Linear`, `carrier_proj: Linear`, `bwd_gate_proj: Linear` (`2D -> D`), `carriers: Vec<DenseTensor>` privados, `ring_cursor: usize`.
- **Métodos e invariantes matemáticos:** Mantiene un anillo acotado de portadores donde la ranura `0` fija la representación de anclaje superficial cuando `capacity >= 2`, mientras las ranuras `1..capacity` rotan entre estados profundos (`push_carrier`, `clear_carriers`, `carrier_count`, `carriers`, `step_and_fuse`). `fuse_with_carriers` calcula atención suave direccionada por contenido sobre los portadores almacenados seguida de inyección residual con compuerta:
  $$\alpha_i = \operatorname{softmax}_i\!\left(\frac{\langle W_q h_{\text{cur}},\,\operatorname{RMSNorm}(c_i)\rangle}{\sqrt{D}}\right), \qquad m = \sum_i \alpha_i c_i$$
  $$h_{\text{out}} = h_{\text{cur}} + \sigma\!\left(W_g [h_{\text{cur}};\, m]\right) \odot W_p(m)$$

#### 22. `MobiusAttentionReasoner` (`synop_nn::MobiusAttentionReasoner`)
- **Campos:** `norm: RmsNorm`, `self_attn: UniversalAttention`.
- **Métodos:** `forward_with_overlay` ejecuta autoatención GQA Pre-RMSNorm con suma residual $h \leftarrow h + \operatorname{Attn}(\operatorname{RMSNorm}(h))$. Cada razonador posee parámetros de atención propios mientras consulta el mismo pool FFN compartido.

#### 23. `MobiusDecoupledConfig` (`synop_nn::MobiusDecoupledConfig`)
- **Campos:** `d_model`, `d_ff`, `n_heads`, `n_kv_heads`, `num_reasoners` ($M$), `num_memory_experts`, `memory_top_k`, `carrier_capacity`, `qk_norm`, `mask_mode`, `pos_encoding`, `norm_eps`. `standard(...)` fija `carrier_capacity = num_reasoners.max(2) + 1`.

#### 24. `MobiusReasoningOutput` (`synop_nn::MobiusReasoningOutput`)
- **Campos:** `hidden: DenseTensor`, `loop_states: Vec<DenseTensor>` (instantáneas tras cada ciclo externo de razonamiento), `expert_routing_history: Vec<Vec<usize>>` (selecciones de expertos por `(loop, reasoner)`), `carrier_snapshots: Vec<DenseTensor>`.

#### 25. `MobiusDecoupledBlock` (`synop_nn::MobiusDecoupledBlock`)
- **Campos:** `cfg: MobiusDecoupledConfig`, `reasoners: Vec<MobiusAttentionReasoner>`, `shared_memory: Arc<SharedMemoryFfnPool>`, `backward_residual: MobiusBackwardResidual`.
- **Constructores y ejecución:** `new()` asigna un pool compartido nuevo; `with_shared_memory()` vincula un `Arc<SharedMemoryFfnPool>` compartido externamente entre múltiples bloques. `forward_reasoning` / `forward_reasoning_with_overlay` inicializa la ranura 0 de un banco local de portadores con `x` y luego ejecuta `num_loops` ciclos; dentro de cada ciclo cada razonador $r \in 0..M$ ejecuta **(1)** razonamiento de autoatención -> **(2)** residual `shared_memory.query_memory_with_overlay` -> **(3)** `backward_residual.fuse_with_carriers` + inserción en el anillo de portadores.

---

## 6. Capa 3: Modelos de lenguaje de difusión discreta (`synop-nn::discrete_diffusion`)

### Fundamento de investigación y formulación matemática central
- **MDLM (`arXiv:2406.07524`, Sahoo et al., NeurIPS 2024):** Deriva el ELBO simplificado y Rao-Blackwellizado de difusión enmascarada con estado absorbente en tiempo continuo, ponderando la entropía cruzada enmascarada por $w(t) = |\alpha'_t| / (1 - \alpha_t)$.
- **LLaDA (`arXiv:2502.09992`, Nie et al. 2025):** Ruido absorbente lineal $\alpha_t = 1 - t$ con peso ELBO $1/t$, calendario uniforme de transferencia por cociente+residuo `get_num_transfer_tokens`, desenmascaramiento `LowConfidence` y decodificación por bloques semiautorregresiva.
- **Dream 7B (`arXiv:2508.15487`, Ye et al. 2025):** LLM de difusión discreta abierto de 7B que aprovecha el margen de probabilidad top-2 (`TopKMargin`) y calendarios de desenmascaramiento basados en entropía.
- **Block Diffusion / BD3-LM (`arXiv:2503.09573`, Arriola et al., ICLR 2025 Oral):** Particiona secuencias en bloques — causal entre bloques (habilitando generación de longitud arbitraria y almacenamiento en caché KV) y bidireccional dentro de cada bloque.
- **TiDAR (`arXiv:2511.08923`, Liu et al. / NVIDIA 2025):** *"Think in Diffusion, Talk in Autoregression"* — una única pasada *forward* bajo `HybridPrefixBidirectional` verifica simultáneamente tokens generados previamente de forma autorregresiva sobre el prefijo limpio y genera el borrador del siguiente bloque en paralelo mediante difusión enmascarada, entrenado con un objetivo conjunto AR + Difusión.

### Desglose objeto por objeto (`crates/synop-nn/src/discrete_diffusion.rs`)

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 26 | `token_distribution_entropy` | `fn` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 27 | `DiscreteNoiseSchedule` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 28 | `RemaskPolicy` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 29 | `UnmaskStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 30 | `TiDarJointLossReport` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 31 | `TiDarDualStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 32 | `DiscreteDiffusionScheduler` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |

#### 26. `token_distribution_entropy` (`synop_nn::token_distribution_entropy`)
- Calcula la entropía exacta de Shannon en nats ($H(p) = -\sum_v p_v \ln p_v$) en `f64` mediante `synop_math::probability::shannon_entropy` y la convierte a `f32`.

#### 27. `DiscreteNoiseSchedule` (`synop_nn::DiscreteNoiseSchedule`)
- **Variantes:** `LinearMask { min_t }`, `CosineMask { min_t }`, `LogLinear { eps }`.
- **Métodos:**
  - `mask_prob(t)`: devuelve $t$ (`LinearMask`), $1 - \cos^2(\frac{\pi}{2} t)$ (`CosineMask`) o $\varepsilon + (1 - \varepsilon) t$ (`LogLinear`).
  - `elbo_weight(t)`: peso exacto de importancia ELBO en tiempo continuo $1/t$ (`LinearMask`), $\operatorname{clamp}(\frac{\pi \sin(\frac{\pi}{2}t)\cos(\frac{\pi}{2}t)}{1 - \cos^2(\frac{\pi}{2}t)}, 0.1, 100.0)$ (`CosineMask`) o $\frac{1}{\varepsilon + (1-\varepsilon)t}$ (`LogLinear`).

#### 28. `RemaskPolicy` (`synop_nn::RemaskPolicy`)
- **Variantes:**
  - `LowConfidence`: buque insignia de LLaDA — desenmascara las top-$k$ posiciones con mayor probabilidad máxima.
  - `TopKMargin`: Dream/DiffusionGemma — desenmascara las top-$k$ posiciones con mayor margen top-2 $p_{(1)} - p_{(2)}$.
  - `EntropyThreshold { max_entropy, min_unmask_per_step }`: desenmascaramiento paralelo adaptativo de todos los tokens enmascarados con entropía $\le \text{max\_entropy}$ (piso garantizado `min_unmask_per_step`).
  - `Random`: desenmascaramiento aleatorio uniforme sin estado mediante `Philox4x32`.
  - `SemiArBlock { block_size }`: completa el bloque inacabado más a la izquierda de longitud `block_size` mediante `LowConfidence` antes de avanzar la caché KV a nivel de bloque.

#### 29. `UnmaskStepOutcome` (`synop_nn::UnmaskStepOutcome`)
- **Campos:** `next_tokens: Vec<Vec<u32>>`, `confidences: Vec<Vec<f32>>`, `newly_unmasked_total: usize`, `remaining_masks_total: usize`.

#### 30. `TiDarJointLossReport` (`synop_nn::TiDarJointLossReport`)
- **Campos:** `total_loss`, `ar_prefix_ce`, `diffusion_block_ce`, `masked_tokens_evaluated`.

#### 31. `TiDarDualStepOutcome` (`synop_nn::TiDarDualStepOutcome`)
- **Campos:** `accepted_count: usize`, `committed_tokens: Vec<u32>` (tokens aceptados + 1 token AR de bonificación/corrección garantizado), `next_draft_block: Vec<u32>`, `next_draft_confidences: Vec<f32>`.

#### 32. `DiscreteDiffusionScheduler` (`synop_nn::DiscreteDiffusionScheduler`)
- **Campos y preajustes:** `mask_token_id: u32`, `vocab_size: usize`, `schedule: DiscreteNoiseSchedule`, `remask_policy: RemaskPolicy`, `temperature: f32`. Preajustes: `llada_default`, `diffusion_gemma_default`, `tidar_default`.
- **Métodos e invariantes de determinismo:**
  - `get_num_transfer_tokens(n_masked, steps)`: presupuesto exacto uniforme de cociente+residuo de LLaDA (`base + (i < rem)`).
  - `forward_corrupt_tokens` / `forward_corrupt_batch`: corrupción sin estado con separación de dominio L0 `Philox4x32` (`RngDomain::DLM_CORRUPT`) que garantiza al menos 1 token de sufijo enmascarado cuando `t > 0` mediante muestreo sin sesgo de Lemire (`sample_bounded_u64`).
  - `compute_masked_diffusion_elbo_loss`: exacto $\mathcal{L} = \frac{w(t)}{|\mathcal{M}_t|}\sum_{i \in \mathcal{M}_t} -\ln p_\theta(x_0^i \mid x_t)$.
  - `compute_tidar_joint_loss`: pérdida conjunta $\lambda_{\text{ar}} \mathcal{L}_{\text{AR}}([0..P-1]) + \lambda_{\text{diff}} w(t) \mathcal{L}_{\text{diff}}([P..S])$.
  - `reverse_unmask_step`: invoca `dlm_token_confidence_fwd` de L1, muestrea mediante `sample_gumbel_max_logits` con supresión previa al softmax de `[MASK]` (`RngDomain::DLM_SAMPLE`) y aplica `remask_policy`.
  - `tidar_verify_and_draft_step`: realiza muestreo de rechazo sin pérdida de 53 bits con `Philox4x32` (`RngDomain::SPEC_VERIFY`) usando muestreo residual exacto de Leviathan (`sample_lossless_residual_f64`) sobre las posiciones de prefijo $[0..P)$ y muestrea simultáneamente el siguiente bloque de borrador paralelo de difusión desde las posiciones de sufijo $[P..S)$ en la misma pasada *forward*.

---

## 7. Capa 3: SPIs de generación de borrador especulativa y NAVER DLoop (`synop-nn::speculative_draft`)

### Fundamento de investigación y formulación matemática central
- **Speculative Decoding (`arXiv:2211.17192`, Leviathan et al., ICML 2023; `arXiv:2302.01318`, Chen et al. 2023):** Acepta el token de borrador $x_k$ con probabilidad $\min(1, p(x_k)/q(x_k))$ y remuestrea en caso de rechazo desde $\operatorname{norm}(\max(0, p - q))$, garantizando preservación bit-exacta de la distribución objetivo con número esperado de tokens aceptados $E[A(L)] = 1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} \alpha_j$.
- **Multi-Token Prediction (`arXiv:2404.19737`, Gloeckle et al., ICML 2024; `arXiv:2412.19437`, DeepSeek-V3):** DeepSeek-V3 encadena módulos MTP secuenciales $h^{(k)} = \operatorname{MTP}_k(\operatorname{RMSNorm}(h^{(k-1)}), \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k})))$ compartiendo `embed_tokens` y `lm_head` tanto para la pérdida auxiliar de entrenamiento como para la generación de borradores multitoken.
- **DFlash (`arXiv:2602.06036`, Chen, Liang & Liu, UCSD 2026):** Reemplaza la generación de borrador autorregresiva secuencial por un generador de borrador ligero de difusión por bloques no causal de 1 pasada condicionado mediante **inyección KV multicapa del modelo objetivo** (`drafter_forward_passes == 1`).
- **DSpark (`arXiv:2607.05147`, Cheng, Yu, Shao et al., PKU / DeepSeek-AI 2026):** Acopla un generador de borrador RNN compacto con compuerta semiautorregresivo con una **cabeza de confianza de aceptación calibrada** y un **planificador consciente del hardware** que elige la longitud óptima de verificación $L^\star = \arg\max_L \frac{E[A(L)]}{T_{\text{draft}}(L) + T_{\text{ver}}(L)}$.
- **NAVER AI Lab DLoop (`arXiv:2610.07659`, Gu, Heo, Jun, Kang, Lee, Yun & Han, Oct 2026):** Elimina verificaciones redundantes del modelo objetivo cuando los generadores de borrador exhiben alta aceptación **encadenando múltiples etapas consecutivas de borrador sin verificar** mediante el propio estado oculto final del generador $\tilde{h}$ siempre que la confianza de la etapa satisfaga $c_s \ge \tau$, combinado con **entrenamiento consciente del bucle** (*loop-aware training*) sin parámetros adicionales sobre despliegues autoocultos no verificados (aceleración sin pérdida del 5%–41% en EAGLE-3, DFlash, Domino, DSpark y MTP).

### Desglose objeto por objeto (`crates/synop-nn/src/speculative_draft.rs`)

| # | Objeto | Tipo | Ruta exacta del módulo |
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

#### 33. `DrafterKind` (`synop_nn::DrafterKind`)
- **Variantes:** `MtpChain`, `DFlashBlockDiffusion`, `DSparkConfidence`. Mapeadas a `SpecDraftStrategy` en L5 dentro de `FrontierSpeculativeBridge::strategy_descriptor`.

#### 34. `DraftContext` (`synop_nn::DraftContext`)
- **Campos:** `last_hidden: DenseTensor` (`[B, D]`), `anchor_tokens: Vec<u32>` (`[B]`), `target_layer_contexts: Vec<DenseTensor>` (`[L_sel][B, S_ctx, D]` para inyección de contexto multicapa en DFlash/EAGLE-3).

#### 35. `DraftProposal` (`synop_nn::DraftProposal`)
- **Campos:** `kind: DrafterKind`, `draft_tokens: Vec<Vec<u32>>`, `draft_probs: Vec<Vec<f32>>`, `step_confidences: Vec<Vec<f32>>`, `drafter_forward_passes: usize`, `draft_logits: Option<DenseTensor>` (`[B, K, V]`), y `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$, habilitando el encadenamiento de etapas de DLoop sin parámetros extra).

#### 36. `VerificationLengthScheduler` (`synop_nn::VerificationLengthScheduler`)
- **Métodos del `trait`:** `scheduler_name()`, `min_draft_len()`, `max_draft_len()`, `should_stop_drafting(step_confidences)`, `choose_verify_length(step_confidences)`. Compatibilidad con objetos en tiempo de compilación verificada mediante `const _: Option<&dyn VerificationLengthScheduler> = None`.

#### 37. `StaticVerificationScheduler` (`synop_nn::StaticVerificationScheduler`)
- **Campos y comportamiento:** `draft_len: usize` fijo; detiene la generación de borrador en `draft_len.max(1)` y verifica `step_confidences.len().min(draft_len).max(1)`.

#### 38. `HardwareAwareConfidenceScheduler` (`synop_nn::HardwareAwareConfidenceScheduler`)
- **Campos (por defecto):** `min_len = 1`, `max_len = 16`, `target_base_latency = 1.0`, `target_per_token_latency = 0.04`, `draft_per_token_latency = 0.06`, `survival_stop_threshold = 0.25`.
- **Invariante matemático:** Detiene el borrador una vez que la supervivencia acumulada satisface $\prod_j c_j < \tau_{\text{stop}}$ (`should_stop_drafting`), y elige la longitud exacta de verificación que maximiza el rendimiento:
  $$L^\star = \arg\max_{L \in [L_{\min}, L_{\max}]} \frac{1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} c_j}{t_0 + (t_{\text{ver}} + t_{\text{draft}}) L}$$

#### 39. `SpeculativeDrafter` (`synop_nn::SpeculativeDrafter`)
- **Métodos del `trait`:** `drafter_name()`, `drafter_kind()`, `vocab_size()`, `d_model()`, `max_draft_tokens()`, `propose_draft(ctx, draft_ctx, scheduler, prefix, overlay) -> ComputeResult<DraftProposal>`. Seguridad de objeto (*object-safety*) exigida en tiempo de compilación.

#### 40. `MtpDepthHead` (`synop_nn::MtpDepthHead`)
- **Campos y *forward*:** `norm_hidden: RmsNorm`, `norm_embed: RmsNorm`, `fuse_proj: Linear` (`2D -> D`), `refine_proj: Linear` (`D -> D`). `step()` calcula `cat = concat_last_dim_2d_fwd(RMSNorm(h_prev), RMSNorm(tok_emb))`, `fused = fuse_proj(cat)`, devolviendo `fused + refine_proj(SiLU(fused))`.

#### 41. `MtpModuleChain` (`synop_nn::MtpModuleChain`)
- **Campos:** `d_model`, `vocab_size`, `depth`, `loss_weight`, `shared_embed: Embedding`, `shared_lm_head: Linear`, `heads: Vec<MtpDepthHead>`.
- **Métodos:** `compute_mtp_training_loss` evalúa la entropía cruzada auxiliar de DeepSeek-V3 en todos los horizontes de predicción `depth` (ponderados por `loss_weight`), devolviendo `(weighted_mean_ce, per_depth_ce)`. Implementa `SpeculativeDrafter` con decodificación argmax en GPU mediante `dlm_token_confidence_fwd`, parada temprana vía `scheduler` y `final_hidden = Some(h_cur)`.

#### 42. `DFlashBlockDiffusionDrafter` (`synop_nn::DFlashBlockDiffusionDrafter`)
- **Campos:** `d_model`, `vocab_size`, `block_len`, `num_injected_layers`, `mask_slot_emb: DenseTensor` (`[block_len, D]`), `kv_inject_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `ffn_up`, `ffn_down`, `lm_head`, `norm`.
- **Invariante de ejecución:** Promedia hasta `num_injected_layers` tensores de `draft_ctx.target_layer_contexts` a través de `kv_inject_proj`, construye consultas enmascaradas paralelas `anchor_hidden[:, None, :] + mask_slot_emb[:K, :]`, ejecuta **una única** pasada de `block_diffusion_attn_fwd(..., BlockDiffMaskTag::Bidirectional, ...)` de Capa 1 sobre `[k_tgt; k_blk]` / `[v_tgt; v_blk]` concatenados (`drafter_forward_passes == 1`), trunca mediante `scheduler.choose_verify_length` y exporta `final_hidden` desde la última ranura conservada.

#### 43. `DSparkConfidenceDrafter` (`synop_nn::DSparkConfidenceDrafter`)
- **Campos:** `d_model`, `low_rank`, `vocab_size`, `max_steps`, `embed`, `init_proj`, `emb_down`, `gate_proj`, `cand_proj`, `out_up`, `lm_head`, `confidence_head` (`low_rank -> 1`), `confidence_bias` (por defecto `0.5`, constructor encadenado `with_confidence_bias`).
- **Recurrencia:** Mantiene un estado compacto de rango bajo $s_k \in \mathbb{R}^r$ mediante $g_k = \sigma(W_g[s_{k-1}; e_k])$, $\tilde{s}_k = \operatorname{SiLU}(W_u[s_{k-1}; e_k])$, $s_k = (1 - g_k)s_{k-1} + g_k \tilde{s}_k$; predice confianza calibrada $c_k = \sigma(w_c^\top s_k + b_c)$ y el siguiente token mediante `out_up -> lm_head`; comprueba `scheduler.should_stop_drafting` en cada paso; exporta `final_hidden = last_h_up`.

#### 44. `DLoopConfidenceMetric` (`synop_nn::DLoopConfidenceMetric`)
- **Variantes:**
  - `SumLogProb` *(por defecto)*: $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$.
  - `MeanLogProb`: $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$.
  - `ProductProb`: $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$.

#### 45. `dloop_stage_confidence` (`synop_nn::dloop_stage_confidence`)
- Evalúa `DLoopConfidenceMetric` en precisión `f64` para estabilidad numérica, rechazando segmentos vacíos, NaN/Inf o probabilidades negativas.

#### 46. `DLoopConfig` (`synop_nn::DLoopConfig`)
- **Campos (por defecto):** `max_draft_loops = 4`, `max_total_draft_tokens = 32`, `confidence_threshold = -0.5` ($\iff \prod q_i \ge e^{-0.5} \approx 0.6065$ bajo `SumLogProb`), `metric = SumLogProb`, `loop_aware_stage_weights: Vec<f32>`. Métodos: `validate()`, `effective_stage_weights(num_stages)`.

#### 47. `DLoopStageRecord` (`synop_nn::DLoopStageRecord`)
- **Campos:** `stage_index`, `tokens_proposed`, `confidence_score` (mínimo sincronizado del lote), `continued_loop: bool`.

#### 48. `DLoopLoopedProposal` (`synop_nn::DLoopLoopedProposal`)
- **Campos:** `proposal: DraftProposal`, `stages: Vec<DLoopStageRecord>`, `stages_executed: usize`, `saved_target_verifies: usize` (`stages_executed.saturating_sub(1)`), `stopped_by_confidence_gate: bool`.

#### 49. `DLoopLoopAwareLossReport` (`synop_nn::DLoopLoopAwareLossReport`)
- **Campos:** `per_stage_ce_loss: Vec<f32>`, `weighted_total_loss: f32`, `per_stage_mean_confidence: Vec<f32>`, `stages_trained: usize`.

#### 50. `compute_dloop_loop_aware_loss` (`synop_nn::compute_dloop_loop_aware_loss`)
- Calcula la entropía cruzada log-softmax acumulada en `f64` sobre logits de despliegue multietapa no verificado `[B, K_s, V]` o `[N_s, V]` y los objetivos reales `stage_targets`:
  $$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$
  con validación estricta contra entradas vacías, objetivos fuera de rango del vocabulario, logits no finitos o peso total cero.

#### 51. `DLoopSpeculativeDrafter<D: SpeculativeDrafter>` (`synop_nn::DLoopSpeculativeDrafter`)
- **Campos:** `pub inner: D`, `pub config: DLoopConfig` (cero pesos entrenables adicionales).
- **Métodos:**
  - `new(inner, config)`: valida la configuración y envuelve cualquier `SpeculativeDrafter`.
  - `propose_looped_draft`: encadena hasta `max_draft_loops` etapas acotadas por `max_total_draft_tokens`, condiciona la continuación al mínimo por lote `dloop_stage_confidence >= confidence_threshold`, y alimenta `stage_prop.final_hidden` ($\tilde{h}$) junto con los últimos tokens generados a la etapa siguiente mientras preserva los `target_layer_contexts` verificados sin realizar ninguna llamada al modelo objetivo.
  - `run_loop_aware_training_rollout`: ejecuta incondicionalmente `num_stages` etapas encadenadas sin verificar (exponiendo el generador de borrador a sus propios estados $\tilde{h}$ autogenerados) y evalúa `compute_dloop_loop_aware_loss`.
  - Implementa `SpeculativeDrafter`, haciendo que `DLoopSpeculativeDrafter<D>` sea directamente compatible con `FrontierSpeculativeBridge` en la Capa 5.

*(Nota sobre Medusa y EAGLE/EAGLE-2/EAGLE-3: en la Capa 3, `speculative_draft.rs` implementa los módulos generadores de borrador `MTP`, `DFlash`, `DSpark` y `DLoop`, mientras que la generación de borrador en árbol multicabeza de Medusa y los árboles dinámicos de borrador de EAGLE / EAGLE-2 / EAGLE-3 son descriptores de estrategia de primera clase y contratos de verificación en árbol en la Capa 5 dentro de `synop-serve::exec::spec_and_lora`, documentados en la Sección 8.3.)*

---

## 8. Capa 5: Aceleración de serving en bucle, asignación KV recurrente y puente especulativo (`synop-serve`)

### 8.1 Motor de aceleración en bucle consciente del hardware (`crates/synop-serve/src/exec/cross_loop.rs`)

- **Artículos:**
  - **Continuous Depth Batching (CDB)** (*Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching*, Schwethelm, Rueckert & Kaissis, Ago 2026, `arXiv:2608.09444`): la granularidad de planificación por paso de bucle elimina las burbujas de lote causadas por salidas tempranas ACT heterogéneas.
  - **Parallel Loop Transformer (PLT)** (Wu et al. / ByteDance Seed, Oct 2025, `arXiv:2510.24824`): el paralelismo entre bucles (*Cross-Loop Parallelism*) fusiona etapas heterogéneas de bucle en una única pasada con pesos compartidos.
  - **WaveFront Decoding (WFD)** (Ha & Kim, Sep 2026, `arXiv:2609.23033`) y **LoopFold** (Song, Zeng, Hao et al., Oct 2026, `arXiv:2610.35556`): el plegado diagonal de frente de onda planifica pares $(t, k)$ a lo largo de antidiagonales $t + k = d$, reduciendo las pasadas secuenciales de pesos HBM de $T \cdot K$ a $T + K - 1$ mientras preserva estrictamente las dependencias causales de token y bucle.
  - **LoopCache** (*LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers*, Fu, Huang, Qiu et al., Nov 2026, `arXiv:2611.24301`): la alineación cíclica de ranuras KV coejecuta tokens pendientes `Draft` y `Verify` que comparten una ranura de ciclo KV recurrente en una sola pasada HBM, evitando la explosión de tráfico KV de $R\times$.
  - **Especificación de persistencia L2 CUDA**: informa el dimensionamiento de residencia en L2 del hardware y el margen de cuota persistente ($\min(\text{max\_persisting}, 0.9 \cdot \text{L2})$).

| # | Objeto | Tipo | Ruta exacta del módulo |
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
- **Campos:** `name`, `l2_bytes`, `max_persisting_l2_bytes`, `max_window_bytes`, `hbm_bandwidth_gbps`, `l2_bandwidth_gbps`.
- **Preajustes y métodos:** Perfiles `const fn` integrados: `h100_sxm()` (50 MiB L2 / 38 MiB persistente / 3,350 GB/s HBM / 12 TB/s L2), `rtx_4090()` (72 / 54 MiB), `rtx_5090()` (96 / 72 MiB), `rtx_a6000_ada()` (96 / 72 MiB), `blackwell_b200()` (126 / 96 MiB / 8 TB/s HBM / 24 TB/s L2). También admite `custom(...)`, `from_hal_capabilities(&L2CacheCapabilities, ...)`, `validate()` y `safe_persisting_l2_budget() = min(max_persisting_l2_bytes, 90% * l2_bytes)`.

#### 53. `LoopedWorkingSetSpec`
- **Campos:** `core_layers`, `dense_params_per_core_layer`, `active_experts_per_loop`, `params_per_expert`, `bits_per_weight`, `supports_micro_loop`, `max_loops`.
- **Métodos:** `validate()`, `total_active_params() -> ServeResult<u128>` seguro contra desbordamiento, `total_working_set_bytes()` y `single_layer_bytes()` amortizado.

#### 54. `LoopedExecutionStrategy`
- **Variantes:**
  - `L2PinnedWholeBlock { working_set_bytes, pin_window_bytes, hit_ratio }`: el núcleo cuantizado completo cabe en el presupuesto seguro de L2 persistente.
  - `L2PinnedMicroLoop { chunk_layers, chunk_bytes, pin_window_bytes, hit_ratio }`: fragmentos de microbucle de 1–2 capas se fijan en L2 (`MAX_MICRO_LOOP_CHUNK_LAYERS = 2`).
  - `HbmBoundCrossLoopAndSelfSpec { working_set_bytes, l2_overflow_ratio, recommended_draft_loops, recommended_verify_tokens }`: respaldo limitado por HBM que recomienda `draft_loops = 1` y ancho de verificación `4` / `6` / `8` escalado según `l2_overflow_ratio`.

#### 55. `LoopedL2Plan`
- **Campos:** `strategy`, `total_core_working_set_bytes`, `single_layer_bytes`, `l2_fit_ratio`, `estimated_l2_hit_fraction`, `persisting_l2_request_bytes`.
- **Puente entre capas (`try_pin_buffer`):** Consulta en vivo `ctx.device().l2_cache_capabilities()`, aplica `set_persisting_l2_cache_size`, construye `L2AccessPolicyWindow::persisting` y devuelve `Option<StreamL2PinGuard<'a>>` (`None` de forma controlada en CPU o en planes limitados por HBM).

#### 56. `LoopedL2ResidencyPlanner`
- **Método:** `plan(hw, ws) -> ServeResult<LoopedL2Plan>` resuelve de manera determinista la jerarquía de estrategias de 3 niveles anterior y calcula `estimated_l2_hit_fraction = ((K - 1) / K) * hit_ratio`.

#### 57. `HaltDecision`
- **Variantes:** `Continue`, `HaltedByAct`, `HaltedByBudget`, `SkippedByEngram`.

#### 58. `CrossLoopTokenSlot`
- **Campos:** `slot_id`, `seq_id`, `token_pos`, `current_loop`, `min_loops`, `target_loops`, `cum_halt_prob`, `halted`, `engram_bypassed`.

#### 59. `CrossLoopWave`
- **Campos:** `active_slots`, `seq_ids`, `loop_indices`, `target_loops`, `distinct_loop_stages`, `hbm_weight_reads_without_cross_loop` (`= distinct_loop_stages`), `hbm_weight_reads_with_cross_loop` (`= 1`), `weight_reuse_factor`.

#### 60. `CrossLoopCompactionReport`
- **Campos:** `active_before`, `halted_by_act`, `halted_by_budget`, `skipped_by_engram`, `active_after`, `mean_effective_loops`, `hbm_read_reduction_fraction`.

#### 61. `CrossLoopSchedulerStats`
- **Campos:** Contadores acumulados para `total_enqueued`, `active_slots`, `completed_slots`, `waves_executed`, `total_naive_hbm_weight_reads`, `total_actual_hbm_weight_reads`, `cumulative_weight_reuse_factor`, totales desglosados de detención, `mean_effective_loops` y `token_loop_reduction_fraction`.

#### 62. `DynamicHaltingCompactor`
- **Campos y métodos:** `halting_threshold`, `engram_skip_threshold` (ambos validados en `(0, 1]`). `should_engram_bypass(engram_confidence)` marca aciertos de búsqueda de n-gramas Engram de alta confianza (`>= engram_skip_threshold`) para omitir bucles profundos (`target_loops = min_loops`). `evaluate_slot_step(slot, step_halt_prob)` incrementa `current_loop`, acumula `cum_halt_prob` y devuelve la `HaltDecision` exacta. `compact_active_slot_ids(slots)` devuelve los IDs contiguos de ranuras supervivientes.

#### 63. `CrossLoopBatchScheduler`
- **Métodos:** `new(halting_threshold, engram_skip_threshold)`, `enqueue_token`, `enqueue_token_at_loop` (admite admisión escalonada a mitad de bucle), `next_cross_loop_wave`, `step_wave_and_compact` (valida ausencia de ranuras duplicadas o detenidas, avanza todas las ranuras y registra lecturas HBM ingenuas frente a unificadas), `take_completed_slots`, `active_slots`, `telemetry_summary`.

#### 64. `PendingDepthToken`
- **Campos:** `seq_id`, `token_pos`, `min_loops`, `target_loops`, `engram_confidence: Option<f32>`.

#### 65. `CdbStepReport`
- **Campos:** `wave: CrossLoopWave`, `compaction: CrossLoopCompactionReport`, `newly_completed`, `refilled_slot_ids`, `active_after_refill`, `waiting_remaining`, `step_slot_utilization`, `cumulative_slot_utilization_ratio`, `refills_performed_total`, `bubbles_avoided_total`.

#### 66. `CdbStats`
- **Campos:** `max_active_slots`, `total_loop_steps`, `active_slots`, `waiting_tokens`, `completed_tokens`, `slot_utilization_ratio`, `refills_performed`, `bubbles_avoided`, `total_naive_hbm_reads`, `total_actual_hbm_reads`, `cumulative_weight_reuse_factor`.

#### 67. `ContinuousDepthBatcher`
- **Mecanismo central (`arXiv:2608.09444`):** Mantiene ranuras activas de ancho fijo (`max_active_slots`) y una cola FIFO `waiting_queue`. `submit_token` admite inmediatamente si existe capacidad (`Ok(true)`) o encola (`Ok(false)`). `step_cdb_wave(step_halt_probs)` avanza una onda GEMM con pesos compartidos, compacta los tokens detenidos y **rellena inmediatamente las ranuras liberadas desde `waiting_queue` en `current_loop = 0`** para que los tokens supervivientes en `loop + 1` se coejecuten con tokens recién admitidos en la siguiente onda sin burbujas a nivel de iteración. También expone `peek_next_wave`, `is_idle`, `active_slots` y `stats`.

#### 68. `LoopFoldEntry`
- **Campos:** `token_idx: usize`, `loop_idx: usize` — celda atómica de ejecución `(t, k)` dentro de un frente de onda diagonal.

#### 69. `LoopFoldWave`
- **Campos:** `wave_step: usize`, `pairs: Vec<LoopFoldEntry>` — pares `(t, k)` mutuamente independientes ejecutados en una única pasada GEMM con pesos compartidos.

#### 70. `LoopFoldSchedule`
- **Campos y verificación de invariantes:** `total_tokens`, `num_loops`, `naive_sequential_stages` ($T \cdot K$), `folded_stages`, `stage_reduction_factor`, `waves`. `verify_causal_ordering()` demuestra formalmente que cada `(t, k)` aparece exactamente una vez y satisface tanto la causalidad de token $\text{wave}(t-1, k) < \text{wave}(t, k)$ como la causalidad de bucle $\text{wave}(t, k-1) < \text{wave}(t, k)$.

#### 71. `LoopFoldPlanner`
- **Método:** `plan(num_tokens, num_loops, max_fold_width) -> ServeResult<LoopFoldSchedule>` particiona celdas a lo largo de antidiagonales $t + k = d \in [0, T + K - 2]$ (fragmentadas si se define `max_fold_width`), reduciendo las pasadas secuenciales de pesos de $T \cdot K$ a $T + K - 1$ incluso con tamaño de lote 1. Ejecutado en vivo en `Dory2Llm::forward_loop_folded_prefill`.

#### 72. `LoopCacheTokenRole`
- **Variantes:** `Draft { seq_id, token_pos, loop_idx }` y `Verify { seq_id, token_pos, loop_idx }`, con accesores `const fn` (`seq_id`, `token_pos`, `loop_idx`, `is_draft`, `is_verify`).

#### 73. `LoopCacheAlignedBatch`
- **Campos:** `cycle_slot`, `draft_items`, `verify_items`, `total_tokens`, `shared_hbm_reads` (`= 1`), `saved_passes` (pasadas distintas `(role, loop_idx)` fusionadas menos 1).

#### 74. `LoopCacheCycleBatcher`
- **Mecanismo central (`arXiv:2611.24301`):** Construido mediante `new(cycle_period)` o `from_recurrent_kv_mode(mode, max_loops)` (`cycle_period = 1` para `LastLoop`, `K` para `PerLoop`). `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period`. `push` / `push_all` encolan tokens pendientes `Draft` y `Verify`; `build_aligned_batches` y `drain_aligned_batches` los agrupan de forma determinista por `cycle_slot` (mediante `BTreeMap`) en ondas coejecutadas `LoopCacheAlignedBatch` que comparten una única lectura de pesos HBM y de ciclo KV.

#### 75. `LoopedRooflineInput`
- **Campos:** `hw: GpuL2HardwareProfile`, `ws: LoopedWorkingSetSpec`, `batch_size`, `mean_effective_loops`, `self_spec_draft_loops`, `self_spec_verify_len`, `self_spec_expected_accepted`, `latent_cot_token_reduction` ($\in [0, 1)$, p. ej., `0.44` para la CoT un 44% más corta de Dory 2.0).

#### 76. `LoopedRooflineReport`
- **Campos:** `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps`, `time_to_solution_speedup`, `l2_plan: LoopedL2Plan`.

#### 77. `LoopedTpsRooflineEstimator`
- **Método:** `estimate(&LoopedRooflineInput) -> ServeResult<LoopedRooflineReport>`. Modela la carga fría desde HBM del bucle 1 más los bucles repetidos $2 \dots K$ divididos según `hit_ratio` de L2, la amortización de borrador+verificación autoespeculativa ($1 + E[A]$ tokens por ciclo), la amortización de lote entre bucles (`batch_size`), el tiempo de ancho de banda HBM + L2 $t_{\text{tok}} = \frac{B_{\text{HBM}}}{\text{BW}_{\text{HBM}}} + \frac{B_{\text{L2}}}{\text{BW}_{\text{L2}}}$ y la compresión de CoT latente ($\text{TTS Speedup} = \frac{\text{Decode TPS Speedup}}{1 - r_{\text{CoT}}}$).

---

### 8.2 Asignación KV recurrente y reversión atómica (`crates/synop-serve/src/{exec/composable_kv, core/kv}/`)

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 78 | `RecurrentKvCacheMode` | `enum` | `crates/synop-serve/src/exec/composable_kv/spec.rs` |
| 79 | `ComposableKvCache::rewind_layer_sequence` | `fn` | `crates/synop-serve/src/exec/composable_kv/cache.rs` |
| 80 | `KvRewindReceipt` | `struct` (POD de 32B) | `crates/synop-serve/src/core/kv/types.rs` |
| 81 | `KvCacheManager::rewind_sequence_pages` | `fn` | `crates/synop-serve/src/core/kv/manager.rs` |

#### 78. `RecurrentKvCacheMode` (`synop_serve::RecurrentKvCacheMode`)
- **Variantes:**
  - `PerLoop` *(por defecto)*: asigna ranuras KV independientes por bucle recurrente (`effective_loop_slots(K) = K.max(1)` — VRAM $O(K)$).
  - `LastLoop`: política KV plana de Dory 2.0 — comparte una sola ranura KV por capa de atención recurrente entre las $K$ pasadas (`effective_loop_slots(K) = 1` — VRAM $O(1)$).
- **Métodos:** `from_str_name`, `as_str`, `effective_loop_slots`. Parametriza directamente `LoopCacheCycleBatcher::from_recurrent_kv_mode` y `Dory2Llm`.

#### 79. `ComposableKvCache::rewind_layer_sequence`
- **Firma:** `rewind_layer_sequence(&mut self, ctx, seq_id, layer_idx, new_len) -> ServeResult<()>`.
- **Invariante:** Rebobina **únicamente** `layer_idx` hasta `new_len` en las disposiciones Paged, Linear/Flash, AttentionSink y DuoAttention sin tocar otras capas ni `seen_len`, devolviendo limpiamente los bloques paginados recuperados a `paged_pools[layer_idx].free_blocks`. Habilita sobrescrituras de iteraciones intermedias de `LastLoop` en `Dory2Llm`.

#### 80. `KvRewindReceipt` (`synop_serve::KvRewindReceipt`)
- **Disposición:** POD exacto de 32 bytes `#[repr(C)]` (`seq_id_raw`, `reclaimed_bytes`, `previous_token_len`, `committed_token_len`, `reclaimed_immediately_pages`, `deferred_pinned_pages`). Informa la recuperación inmediata frente a la recuperación diferida por fijación DMA ante rechazos especulativos.

#### 81. `KvCacheManager::rewind_sequence_pages`
- **Firma:** `rewind_sequence_pages(&self, seq_id: SeqId, target_token_len: u32) -> ServeResult<KvRewindReceipt>`.
- **Invariante:** Trunca atómicamente las páginas de tokens especulativos rechazados respetando las fijaciones DMA activas `PageLeaseGuard` mediante `KvBlockTable::truncate_to_tokens`.

---

### 8.3 Coordinador de serving especulativo, estrategias Medusa/EAGLE y puente L3-a-L5 (`crates/synop-serve/src/{exec/spec_and_lora.rs, speculative_bridge.rs}`)

- **Artículos:** Speculative Decoding (`arXiv:2211.17192`, `arXiv:2302.01318`), Medusa (`arXiv:2401.10774`), EAGLE (`arXiv:2401.15077`), EAGLE-2 (`arXiv:2406.16858`), EAGLE-3 (`arXiv:2503.01840`), MTP (`arXiv:2404.19737`, `arXiv:2412.19437`), DFlash (`arXiv:2602.06036`), DSpark (`arXiv:2607.05147`), TiDAR (`arXiv:2511.08923`), `SelfLoopDraft` de Dory 2.0 y NAVER DLoop (`arXiv:2610.07659`).

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 82 | `SpecDraftStrategy` | `enum` (10 variantes) | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 83 | `SpecTreeCandidate` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 84 | `SpecVerifyOutcome` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 85 | `SpeculativeDecodeCoordinator` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 86 | `FrontierSpeculativeBridge` | `struct` | `crates/synop-serve/src/speculative_bridge.rs` |

#### 82. `SpecDraftStrategy` (`synop_serve::SpecDraftStrategy`)
- **Las 10 variantes validadas:**
  1. `DraftModel { draft_role, max_draft_tokens }` — modelo de borrador auxiliar de Leviathan/Chen.
  2. `MedusaHeads { num_heads, top_k_per_head, max_tree_nodes }` — atención en árbol multicabeza de Medusa (`arXiv:2401.10774`).
  3. `EagleTree { draft_role, tree_depth, top_k_branch, max_tree_nodes }` — árboles de borrador dinámicos y a nivel de características de EAGLE / EAGLE-2 / EAGLE-3 (`arXiv:2401.15077`, `2406.16858`, `2503.01840`).
  4. `PromptNgram { min_ngram, max_ngram, max_draft_tokens }` — especulación mediante búsqueda de n-gramas en el prompt.
  5. `MtpChain { depth }` — cadena MTP de DeepSeek-V3 / Gloeckle.
  6. `DFlashBlockDiffusion { block_len, injected_layers }` — difusión por bloques no causal de 1 pasada de DFlash.
  7. `DSparkConfidence { min_draft_tokens, max_draft_tokens }` — planificación de confianza calibrada de DSpark.
  8. `TiDarSelfDraft { draft_block_len }` — verificación AR + generación de borrador por difusión dual en 1 pasada de TiDAR.
  9. `SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }` — autoespeculación en bucle con un único checkpoint (`1 <= draft_loops < target_loops`).
  10. `DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }` — bucle con compuerta de confianza NAVER DLoop (`-500` milinats $= -0.5$ nats `SumLogProb`).
- **Métodos:** `validate()`, `max_candidate_nodes()`.

#### 83. `SpecTreeCandidate` (`synop_serve::SpecTreeCandidate`)
- **Campos:** `req_id`, `seq_id`, `token_ids`, `parent_indices: Vec<i16>` (topología de árbol arbitraria para Medusa/EAGLE-2 o cadena lineal `-1, 0, 1, ...`), `depths: Vec<u8>`, `draft_probs`, `kv_len_before_draft`, `state_snapshot: Option<StateSnapshotToken>` (para reversión atómica CoW de SSM/GDP). Métodos: `validate()`, `is_linear_chain()`.

#### 84. `SpecVerifyOutcome` (`synop_serve::SpecVerifyOutcome`)
- **Campos y métodos:** `req_id`, `seq_id`, `accepted_tokens`, `bonus_token`, `proposed_count`, `accepted_count`, `rejected_count`, `new_logical_kv_len`, `kv_rewind_receipt: KvRewindReceipt`, `state_rolled_back: bool`; auxiliares `total_committed_tokens()` y `acceptance_ratio()`.

#### 85. `SpeculativeDecodeCoordinator` (`synop_serve::SpeculativeDecodeCoordinator`)
- **Campos:** `strategy`, `target_role`, `model: Arc<dyn ModelExecutor>`, `kv_manager: Arc<KvCacheManager>`, `state_pool: Option<Arc<PagedStatePool>>`, `sampler: Arc<StatelessTokenSampler>`, `telemetry`, `max_batch_candidates`.
- **Métodos:** `propose_draft_chain` ejecuta pasadas *forward* reales del rol de borrador (con `AdapterId` LoRA opcional); `verify_and_commit_candidate` ejecuta un *forward* objetivo por lotes `[k+1, vocab]`, realiza muestreo de rechazo sin pérdida con `Philox4x32` de L0 (`verify_speculative_draft_batch`), rebobina atómicamente páginas KV mediante `kv_manager.rewind_sequence_pages` y revierte instantáneas recurrentes CoW de `PagedStatePool` siempre que `rejected_count > 0`.

#### 86. `FrontierSpeculativeBridge` (`synop_serve::FrontierSpeculativeBridge`)
- **Campos:** `pub drafter: Arc<dyn SpeculativeDrafter>`, `pub scheduler: Arc<dyn VerificationLengthScheduler>`.
- **Métodos:** `strategy_descriptor()` mapea `DrafterKind` de L3 a `SpecDraftStrategy` de L5; `draft_candidates` / `draft_candidates_with_overlay` ejecuta el generador de borrador de L3 (incluido `DLoopSpeculativeDrafter<D>`) con pesos LoRA `ParamOverlay` activos, trunca a `scheduler.choose_verify_length`, valida cada `SpecTreeCandidate` y devuelve `(candidates, proposal, verify_len)`.

---

## 9. Capa 6: Destilación elástica de profundidad (`synop-framework::distill`)

### Fundamento de investigación y formulación matemática central
- **Knowledge Distillation (`arXiv:1503.02531`, Hinton, Vinyals & Dean 2015):** La destilación con objetivos suaves escalados por temperatura y factor de pérdida $T^2$ preserva la magnitud del gradiente sobre los logits ($\partial (T^2 D) / \partial z_S = T \cdot \partial D / \partial u_S$).
- **Destilación de profundidad de NVIDIA Dory 2.0 (`https://research.nvidia.com/labs/nemotron/dory2.0/`):** Entrena bucles más profundos para supervisar bucles más superficiales en un único checkpoint con pesos compartidos, elevando la precisión base de 1 bucle (38.5 -> 43.3) y estrechando la alineación entre distribuciones superficiales y profundas para la decodificación autoespeculativa (`loop_draft`).
- **Identidad exacta de aceptación especulativa (`arXiv:2211.17192`):** La probabilidad teórica de aceptación autoespeculativa de 1 token de un estudiante de bucle más superficial $p_S^{(1)}$ verificado por un docente de bucle más profundo $p_T^{(1)}$ es igual al solapamiento en variación total:
  $$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

### Desglose objeto por objeto (`crates/synop-framework/src/distill/`)

| # | Objeto | Tipo | Ruta exacta del módulo |
| :-: | :--- | :--- | :--- |
| 87 | `OpdDivergenceKind` | `enum` | `crates/synop-framework/src/distill/losses.rs` |
| 88 | `DepthDistillationMode` | `enum` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 89 | `DepthDistillationConfig` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 90 | `DepthDistillationStepOutput` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 91 | `DepthDistillationBatchReport` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 92 | `depth_ladder_schedule` | `fn` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 93 | `depth_distillation_step` | `fn` | `crates/synop-framework/src/distill/depth_distillation.rs` |
| 94 | `DepthDistillationTrainer` | `struct` | `crates/synop-framework/src/distill/depth_distillation.rs` |

#### 87. `OpdDivergenceKind` (`synop_framework::distill::OpdDivergenceKind`)
- **Variantes:** `ForwardKl` (cobertura de modos $\mathrm{KL}(p_T \| p_S)$), `ReverseKl` (búsqueda de modos $\mathrm{KL}(p_S \| p_T)$), `GeneralizedJsd { beta }` ($\beta \in (0, 1)$, JSD simétrica en $\beta = 0.5$), `SkewKl { alpha }` ($\alpha \in [0, 1)$, $\mathrm{KL}(p_S \| \alpha p_S + (1-\alpha)p_T)$).

#### 88. `DepthDistillationMode` (`synop_framework::distill::DepthDistillationMode`)
- **Variantes:** `Ladder` *(por defecto)* empareja $(k, k + 1)$ para $k \in 1..K_{\max}$; `TopTeacher` empareja $(k, K_{\max})$ para todas las profundidades más superficiales.

#### 89. `DepthDistillationConfig` (`synop_framework::distill::DepthDistillationConfig`)
- **Campos (por defecto):** `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = ForwardKl`, `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`. Constructores fluidos (`with_max_loops`, `with_temperature`, `with_mode`, `with_divergence`, `with_kl_weight`, `with_ce_weight`, `with_anchor_kl_weight`) y validación estricta `validate()` que comprueba `max_loops >= 2`, `temperature > 0`, pesos no negativos y cotas de dominio de la divergencia.

#### 90. `DepthDistillationStepOutput` (`synop_framework::distill::DepthDistillationStepOutput`)
- **Campos:** `student_depth`, `teacher_depth`, `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `teacher_student_top1_match: bool`, `self_spec_accept_prob: f64`, `d_student_logits: Vec<f64>`.

#### 91. `DepthDistillationBatchReport` (`synop_framework::distill::DepthDistillationBatchReport`)
- **Campos:** `step`, `pair_outputs` (`len == max_loops - 1`), `anchor_kl_loss`, `anchor_ce_loss`, `mean_pair_loss`, `total_loss`, `per_depth_grads: Vec<Vec<f64>>` (`[max_loops][vocab_size]`, con *stop-gradient* en las profundidades docentes y gradiente de anclaje+CE en la profundidad `max_loops`), `mean_self_spec_accept_prob`, `top1_match_rate`, `metrics: MetricMap`.

#### 92. `depth_ladder_schedule` (`synop_framework::distill::depth_ladder_schedule`)
- Generador de planificación puro que devuelve `[(1, 2), ..., (K-1, K)]` para `Ladder` o `[(1, K), ..., (K-1, K)]` para `TopTeacher` (`K >= 2`).

#### 93. `depth_distillation_step` (`synop_framework::distill::depth_distillation_step`)
- Evalúa el objetivo exacto en `f64`:
  $$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 D\!\left(p_T^{(T)}, p_S^{(T)}\right) + w_{\text{ce}}\left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  junto con gradientes analíticos exactos en forma cerrada `d_student_logits` para las 4 familias de `OpdDivergenceKind` y el valor exacto `self_spec_accept_prob`.

#### 94. `DepthDistillationTrainer` (`synop_framework::distill::DepthDistillationTrainer`)
- **Entrenador con estado sin RL (módulo `distill::`, aislado de `rl::`):** Rastrea `total_steps`, medias acumuladas `per_depth_mean_kl()`, `per_depth_mean_accept_prob()`, `last_total_loss()` y *callbacks* de ciclo de vida (`with_callback`, emitiendo `TrainEvent::StepEnd`). `step_multi_depth` recibe `&[&[f64]]` logits de profundidad a lo largo de `1..=max_loops`, `anchor_top_logits` opcional y `target_token` opcional, aplicando semántica *stop-gradient* en los docentes y anclando el bucle más profundo frente a la deriva de política.

---

## 10. Motores de modelos en `SynOP-Serve` externo (aislamiento `INV-5`)

Los checkpoints específicos de modelos, los analizadores de configuración de HuggingFace y los grafos concretos de serving residen exclusivamente fuera de `SynOP/crates/` en `SynOP-Serve/src/models/`, consumiendo las Capas 0–5 estrictamente a través de contratos públicos agnósticos al modelo.

### 10.1 NVIDIA Nemotron Dory 2.0 (`SynOP-Serve/src/models/dory2.rs`)

- **Referencia:** NVIDIA Nemotron Labs Dory 2.0 (`https://research.nvidia.com/labs/nemotron/dory2.0/`) + DeltaProduct (`arXiv:2502.10297`) + LoopFold (`arXiv:2610.35556`).
- **Disposición oficial 4B:** 52 capas planas = **14 de entrada** + **24 recurrentes compartidas** ($k \in 1..4$) + **14 de salida** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`, `max_position_embeddings = 262,144`, GQA `Hq = 24 / Hkv = 8 / D = 128` NoPE por defecto, GDP `Hk = 8 / Hv = 96 / Dk = 64 / Dv = 32 / conv_k = 4 / n_h = 3 / allow_neg_eigval = true`).

| # | Objeto | Tipo | Ruta exacta del archivo |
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

- **95. `Dory2LayerKind`**: Discriminador independiente de bloque residual: `LinearAttention` (`"linear_attention"`, `'G'`), `FullAttention` (`"full_attention"`, `'*'`), `Mlp` (`"mlp"`, `'-'`).
- **96. `Dory2Config`**: Especificación completa de geometría, GDP, GQA, `cond_dim` y `recurrent_kv_cache_mode`; constructores `dory2_4b_official`, `tiny_preset`, `from_universal`, además de `gdp_{q,k,v,z,conv}_dim()` y `validate()`.
- **97. `Dory2LoopConditioner`**: MLP SiLU sinusoidal de 2 capas `(progress = (k+1)/K, budget = K/K_max)` (`fc1`, `fc2`) que emite `c_i: [1, cond_dim]`. `new_zero_grafted` establece `fc2 = 0` para que `c_i = 0` reduzca AdaLN de forma idéntica a RMSNorm simple en la inicialización del injerto.
- **98. `Dory2AdaLn`**: Mapea `c_i` -> `(scale, shift)` (`mod_proj`) e invoca `synop_compute::adaln_rmsnorm` de L1. Expone tanto `forward` como `forward_batched` (condicionamiento por fila a lo largo de frentes de onda diagonales plegados).
- **99. `Dory2LoopSeam`**: Activo para `loop_idx >= 1`; normaliza el estado de preludio `e_init` mediante `input_adaln` y lo mezcla con `h` usando la compuerta sigmoide $g = \sigma(W_s h + W_c c_i + b_c)$ (`forward` y `forward_batched`).
- **100. `Dory2StateUpdate`**: Costura de salida de bucle que invoca `synop_compute::adaptive_delta_state_update(h_prev, h_proposal, gate_proj(x_input), base_alpha_raw)` de L1.
- **101. `Dory2GatedDeltaProductLayer`**: Proyecta Q/K/V/Z/A/B, ejecuta `causal_conv1d_silu` de L1, ejecuta `gated_deltaproduct_recurrence` de L1 (estado en el sitio `[B, H_v, D_k, D_v]`), aplica `rmsnorm_gated` de L1 y proyecta `out_proj`. Admite `LinearWeight` cuantizado.
- **102. `Dory2FullAttentionLayer`**: Proyecciones GQA NoPE/RoPE (`project_qkv`) ejecutadas al 100% a través de `ComposableKvCache` de L5 (disposiciones Trifecta + códecs).
- **103. `Dory2Relu2MlpLayer`**: MLP independiente con Squared-ReLU: `down_proj(relu(up_proj(x))^2)`.
- **104. `Dory2Llm`**: Implementación completa de `LlmModel` que enlaza `Dory2SlotLayout` (`PerLoop` $O(K)$ frente a `LastLoop` $O(1)$ con `rewind_layer_sequence` + restauración de instantánea GDP previa al paso), `set_recurrent_kv_cache_mode_direct`, `working_set_spec`, `plan_l2_residency`, `try_pin_core_layer_l2` (`StreamL2PinGuard`), `estimate_roofline_tps`, `forward_loop_folded_prefill` (ejecución en vivo de frentes de onda causales mediante `LoopFoldPlanner`), `set_loop_budget`, `to_safetensors_map` y carga cuantizada (`from_weights_with_mode`).

---

### 10.2 Shanghai AI Lab Intern-S2-Mobius (`SynOP-Serve/src/models/mobius_decoupled.rs`)

- **Referencia:** *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (`arXiv:2608.14290`).

| # | Objeto | Tipo | Ruta exacta del archivo |
| :-: | :--- | :--- | :--- |
| 105 | `MobiusDecoupledLlmConfig` | `struct` | `SynOP-Serve/src/models/mobius_decoupled.rs` |
| 106 | `MobiusDecoupledLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/mobius_decoupled.rs` |

- **105. `MobiusDecoupledLlmConfig`**: Analizador de HuggingFace (`from_universal`) y preajustes (`tiny_preset` para `intern_s2_mobius` y `mobius_v0`) que capturan `num_reasoners`, `num_memory_experts`, `memory_top_k`, `num_blocks`, `min_loops`, `max_loops`, `carrier_capacity`, RoPE y los invariantes QK-Norm.
- **106. `MobiusDecoupledLlm`**: Vincula **un único `Arc<SharedMemoryFfnPool>` global** entre todos los `num_blocks` `MobiusDecoupledBlock` y todos los $M$ razonadores (contando los bytes del pool una sola vez en `LlmModelSpec::weight_bytes`). Expone `working_set_spec`, `plan_l2_residency`, `try_pin_shared_memory_l2` (fijando automáticamente el bloque compartido de conocimiento FFN durante `forward_reasoning_trace` siempre que se admita la fijación L2 CUDA en L0), `last_expert_routing_history`, `set_loop_budget` y `loop_telemetry`.

---

### 10.3 Decodificadores en bucle / de profundidad recursiva (`SynOP-Serve/src/models/looped_decoder.rs`)

- **Referencias:** Universal Transformers (`arXiv:1807.03819`), ACT (`arXiv:1603.08983`), Huginn (`arXiv:2502.05171`), Ouro (`arXiv:2510.25741`).

| # | Objeto | Tipo | Ruta exacta del archivo |
| :-: | :--- | :--- | :--- |
| 107 | `LoopInjectionKind` | `enum` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 108 | `LoopedDecoderConfig` | `struct` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 109 | `tiny_preset` | `fn` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 110 | `LoopedDecoderLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/looped_decoder.rs` |

- **107. `LoopInjectionKind`**: `Additive` (`h + e_init`, Inkling Mini / UT), `Gated` (`g * e_init + (1 - g) * h`, Ouro / Recursive Transformer), `ConcatAdapter` (`adapter(cat([h, e_init]))`, Huginn-0125 / Huginn Raven).
- **108. `LoopedDecoderConfig`**: Configura `n_prelude`, `n_core`, `n_coda`, `min_loops`, `max_loops`, `injection_kind`, `halting_threshold`, RoPE parcial, ventana deslizante y *softcap*; calcula índices KV planos indexados por bucle (`total_kv_layers`, `core_kv_layer_idx`, `coda_kv_layer_idx`).
- **109. `tiny_preset`**: Genera configuraciones compactas deterministas que cubren los 6 `model_type` de HuggingFace (`inkling_mini`, `ouro`, `huginn`, `huginn_raven`, `looped_transformer`, `recursive_transformer`).
- **110. `LoopedDecoderLlm`**: Motor `LlmModel` que ejecuta `core_layers` con pesos compartidos sobre ranuras Trifecta de `ComposableKvCache` indexadas por bucle, salidas tempranas ACT por token mediante `halting_proj` con `LoopDepthTelemetry`, armonización del orden de cabezas DuoAttention entre ranuras de bucle compartidas (`harmonize_duo_profile`) y poda por selección de tokens FastKV (`FastKvTspConfig`).

---

### 10.4 Modelos adaptativos de difusión discreta y de doble bucle (`SynOP-Serve/src/models/diffusion_adaptive.rs`)

- **Referencias:** LLaDA (`arXiv:2502.09992`), Dream 7B (`arXiv:2508.15487`), Block Diffusion / BD3-LM (`arXiv:2503.09573`), TiDAR (`arXiv:2511.08923`), LoopMDM (`arXiv:2605.26106`), Don't Restart the Loop (`arXiv:2612.24815`).

| # | Objeto | Tipo | Ruta exacta del archivo |
| :-: | :--- | :--- | :--- |
| 111 | `DiffusionAdaptiveVariant` | `enum` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 112 | `DiffusionAdaptiveConfig` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 113 | `token_confidences` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 114 | `token_confidences_ex` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 115 | `DualLoopDlmOutput` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 116 | `DiffusionAdaptiveLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/diffusion_adaptive.rs` |

- **111. `DiffusionAdaptiveVariant`**: Discrimina `LLaDA`, `LLaDAMoe`, `Dream`, `TiDAR`, `DiffusionGemma`, `HNet`, `TttLinear`, `Titans`, `LoopMdm` y `DLoopDlm`; expone `from_model_type`, `uses_kv_cache`, `uses_recurrent_pool` e `is_dual_loop_dlm`.
- **112. `DiffusionAdaptiveConfig`**: Analizador de configuración unificado (`from_universal`, `norm_kind`, `act_kind`) que abarca DLMs enmascarados bidireccionales, TiDAR (`prefix_len`, `block_size`), DiffusionGemma (`ZeroCenteredRmsNorm`, `GeGLU`, `attn_logit_softcapping = 30.0`, escalado de embeddings `sqrt(H)`), LLaDA-MoE (`num_experts`, `num_experts_per_tok`) y DLMs de doble bucle (`mask_token_id`, `num_inner_loops`).
- **113. `token_confidences`** y **114. `token_confidences_ex`**: Envoltorios directos sobre `synop_compute::dlm_token_confidence_fwd` de L1 que devuelven la confianza de probabilidad máxima por token o la tupla completa `(pred_ids, conf, margin, entropy)` para bucles de difusión inversa.
- **115. `DualLoopDlmOutput`**: Resultado estructurado de trayectoria (`final_tokens`, `final_hidden`, `outer_step_confidences`, `outer_steps`, `inner_loops`) para difusión enmascarada doblemente iterativa.
- **116. `DiffusionAdaptiveLlm`**: Motor `LlmModel` unificado que despacha LLaDA/Dream/LLaDA-MoE bidireccionales, TiDAR `HybridPrefixBidirectional`, DiffusionGemma `BlockDiffusion` (con decodificación Trifecta en `ComposableKvCache`) y arquitecturas troncales `DualLoopTransformer` (`has_dual_loop_carry`, `forward_dual_loop_step`, `run_iterative_dlm_denoise`) que arrastran `DualLoopStateCarry` de L3 horizontalmente a través de los pasos externos de eliminación de ruido $t$ y verticalmente a través de los bucles internos de profundidad $k$.

---

## 11. Matriz de composición de extremo a extremo entre capas

| Carga de trabajo objetivo | L0 (`synop-hal`) | L1 (`synop-compute`) | L3 (`synop-nn`) | L5 (`synop-serve`) | L6 (`synop-framework`) | Externo (`SynOP-Serve`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Decodificación elástica + autoespeculación Dory 2.0 4B** | `L2CacheCapabilities`, `StreamL2PinGuard` | `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update` | `DLoopSpeculativeDrafter` | `RecurrentKvCacheMode::LastLoop`, `rewind_layer_sequence`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `SpecDraftStrategy::SelfLoopDraft`, `LoopedTpsRooflineEstimator` | `DepthDistillationTrainer` (`Ladder` / `TopTeacher`) | `Dory2Llm`, `Dory2GatedDeltaProductLayer`, `Dory2LoopConditioner`, `Dory2StateUpdate` |
| **Razonamiento desacoplado Intern-S2-Mobius** | `L2AccessPolicyWindow`, `StreamL2PinGuard` | `moe_topk_permute_fwd`, `moe_unpermute_combine_fwd` | `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock` | `LoopedL2ResidencyPlanner`, `LoopedL2Plan::try_pin_buffer` | — | `MobiusDecoupledLlm`, `MobiusDecoupledLlmConfig` |
| **Serving adaptativo en profundidad Ouro / Huginn / UT** | `StreamL2PinGuard` | `sdpa`, `rmsnorm` | `LoopedTransformerBlock`, `InputInjectionMode` | `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor` | `DepthDistillationTrainer` | `LoopedDecoderLlm`, `LoopInjectionKind` |
| **LLaDA / Dream / BD3-LM / TiDAR / LoopMDM** | `Philox4x32` (en `synop-dtype`) | `BlockDiffMaskTag`, `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd` | `DiscreteDiffusionScheduler`, `DiscreteNoiseSchedule`, `RemaskPolicy`, `DualLoopStateCarry` | `SpecDraftStrategy::TiDarSelfDraft`, `ComposableKvCache` | — | `DiffusionAdaptiveLlm`, `DiffusionAdaptiveVariant`, `DualLoopDlmOutput` |
| **Looped-DiT y vídeo en bucle continuo** | `StreamL2PinGuard` | `adaln_rmsnorm`, `roll` | `LoopedDiTBlock`, `LatentCycleShiftSchedule` | `LoopedL2ResidencyPlanner` | — | Canalizaciones Looped DiT / Vídeo |
| **Serving especulativo multietapa (MTP / DFlash / DSpark / Medusa / EAGLE × DLoop)** | `Philox4x32` (verificación sin pérdida) | `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`, `concat_last_dim_2d_fwd` | `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`, `DLoopSpeculativeDrafter<D>`, `HardwareAwareConfidenceScheduler`, `compute_dloop_loop_aware_loss` | `FrontierSpeculativeBridge`, `SpecDraftStrategy` (10 variantes), `SpecTreeCandidate`, `SpeculativeDecodeCoordinator`, `KvRewindReceipt`, `KvCacheManager::rewind_sequence_pages` | — | Cualquier objetivo `LlmModel` |

---

**Conceptos relacionados**: [Arquitecturas looped y aceleración DLoop](looped-models-and-dloop-acceleration.md) · [Arquitectura multimodal, difusión looped e IA física](multimodal-looped-diffusion-and-physical-ai.md) · [Mezcla de secuencias y atención](sequence-mixing-and-attention.md) · [Caché KV paginada y caché de prefijos Radix](paged-kv-and-radix-prefix-cache.md)
