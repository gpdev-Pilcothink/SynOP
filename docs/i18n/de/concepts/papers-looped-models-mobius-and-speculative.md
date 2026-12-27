# Forschungsenzyklopädie (Band 2): Looped-Transformer, Intern-S2-Mobius, Dory 2.0, diskrete Diffusions-LMs & selbstspekulatives Serving

:::tldr
- **Umfang** | Vollständige Papier-zu-Objekt-Referenz, die **35 verifizierte Forschungspapiere und Hardware-Spezifikationen** auf **116 wortgetreue Rust-`struct`-, `enum`-, `trait`- und `fn`-Objekte** über die SynOP-Schichten 0, 1, 3, 5, 6 sowie das externe `SynOP-Serve` abbildet.
- **Vertikale Architektur** | Zeichnet nach, wie Hardware-L2-Persistenz-Pinning (**L0** `synop-hal`), Householder-Gated-DeltaProduct- / AdaLN-RMSNorm- / Adaptive-Delta- / Block-Diffusion-GPU-Kernel (**L1** `synop-compute`), gewichtsgekoppelte Looped-Transformer, entkoppelte `Intern-S2-Mobius`-Speicher-Reasoner, diskrete Diffusions-Scheduler und spekulative NAVER-`DLoop`-Drafter (**L3** `synop-nn`), hardwarebewusste CDB- / `LoopFold`- / `LoopCache`- / `LastLoop`-KV-Serving-Laufzeiten (**L5** `synop-serve`) sowie nicht-RL-basierte Elastic Depth Distillation (**L6** `synop-framework::distill`) unter `INV-5`-isolierten Modell-Engines in **`SynOP-Serve`** zusammenspielen.
- **Schichtabgrenzung** | Das Kernverzeichnis `SynOP/crates/` enthält ausschließlich modellagnostische Primitive; checkpoint-spezifische Architekturen (`Dory2Llm`, `MobiusDecoupledLlm`, `LoopedDecoderLlm`, `DiffusionAdaptiveLlm`) liegen außerhalb der Kern-Crates in `SynOP-Serve/src/models/`.
:::

---

## 1. Architektursynthese: Papierfamilien auf L0–L6 + `SynOP-Serve`

Gewichtsgekoppelte rekurrente Tiefe, entkoppelter Wissens- und Schlussfolgerungsspeicher, nicht-autoregressive diskrete Diffusion und mehrstufiges spekulatives Decoding konvergieren an einem gemeinsamen Systemengpass: **HBM-Bandbreite für Gewichtslesezugriffe, schleifenindiziertes KV-/Zustandsspeicherwachstum und Verifikationslatenz unter dynamischer Tiefe**. SynOP löst diese Einschränkungen über strikt azyklische Schichten hinweg, ohne Modellfamilienlogik in tiefere Crates durchsickern zu lassen (`INV-5`):

```mermaid
flowchart TD
    subgraph PAPERS["Forschungspapier-Familien (35 verifizierte Quellen)"]
        P_HW["Hardware-Spezifikation: CUDA L2 Persistence Access Policy Window"]
        P_LOOP["Looped Reasoning: ACT, Universal Transformers, Huginn, Ouro, Dory 2.0"]
        P_LIN["Lineare RNNs & Norm: DeltaProduct (Householder), DiT (AdaLN-Zero)"]
        P_MOB["Entkoppelte & Looped-Diffusion: Intern-S2-Mobius, Looped-DiT, LoopMDM, Dual-Loop Carry, Mobius Video"]
        P_DLM["Diskrete Diffusions-LMs: MDLM, LLaDA, Dream 7B, BD3-LM, TiDAR"]
        P_SPEC["Spekulatives Decoding: Leviathan/Chen, MTP, DeepSeek-V3, Medusa, EAGLE 1-3, DFlash, DSpark, DLoop"]
        P_SYS["Looped-Serving & Destillation: CDB, PLT, WaveFront, LoopFold, LoopCache, Hinton KD"]
    end

    subgraph L0["Schicht 0: synop-hal (Hardware-Abstraktion)"]
        O_L0["L2AccessProperty, L2CacheCapabilities, L2AccessPolicyWindow, HardwareDevice L2-API, StreamL2PinGuard"]
    end

    subgraph L1["Schicht 1: synop-compute (CPU- + CUDA-NVRTC-Kernel)"]
        O_L1A["gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update"]
        O_L1B["BlockDiffMaskTag, block_diffusion_attn_fwd, dlm_token_confidence_fwd, concat_last_dim_2d_fwd"]
    end

    subgraph L3["Schicht 3: synop-nn (Modellagnostische neuronale Primitive)"]
        O_L3A["LoopedTransformerBlock, LoopedTransformerConfig, InputInjectionMode"]
        O_L3B["LoopedDiTBlock, DualLoopStateCarry, LatentCycleShiftSchedule"]
        O_L3C["SharedMemoryFfnPool, MobiusBackwardResidual, MobiusAttentionReasoner, MobiusDecoupledBlock"]
        O_L3D["DiscreteDiffusionScheduler, DiscreteNoiseSchedule, RemaskPolicy, TiDarDualStepOutcome"]
        O_L3E["SpeculativeDrafter SPI, MtpModuleChain, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DLoopSpeculativeDrafter"]
    end

    subgraph L5["Schicht 5: synop-serve (Reine Inferenz-Laufzeit, INV-5)"]
        O_L5A["LoopedL2ResidencyPlanner, CrossLoopBatchScheduler, DynamicHaltingCompactor, ContinuousDepthBatcher"]
        O_L5B["LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator"]
        O_L5C["RecurrentKvCacheMode, ComposableKvCache::rewind_layer_sequence, KvRewindReceipt, KvCacheManager"]
        O_L5D["SpecDraftStrategy (10 Modi inkl. Medusa/EAGLE/SelfLoop/DLoop), SpeculativeDecodeCoordinator, FrontierSpeculativeBridge"]
    end

    subgraph L6["Schicht 6: synop-framework::distill (Nicht-RL-Training)"]
        O_L6["DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, OpdDivergenceKind, depth_distillation_step"]
    end

    subgraph EXT["Externes SynOP-Serve (Modellspezifische Serving-Engines)"]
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
    O_L6 -.->|"Elastische Tiefenausrichtung"| O_EXT
```

### Schichtübergreifender Ausführungslebenszyklus

1. **L0 (`synop-hal`) -> L5 (`synop-serve`)**: `HardwareDevice::l2_cache_capabilities()` fragt die Kapazitäten des persistierenden CUDA-L2-Caches ab (`CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`). `LoopedL2ResidencyPlanner` klassifiziert den Arbeitssatz eines Looped-Kerns als `L2PinnedWholeBlock`, `L2PinnedMicroLoop` oder `HbmBoundCrossLoopAndSelfSpec`, und `LoopedL2Plan::try_pin_buffer` erzeugt einen RAII-`StreamL2PinGuard`, der `L2AccessPolicyWindow` an den aktiven Ausführungsstream bindet.
2. **L1 (`synop-compute`) -> L3 (`synop-nn`) & `SynOP-Serve`**: Verschmolzene CPU-/CUDA-NVRTC-Kernel liefern exakte Householder-Rekurrenz vom Rang $n_h$ (`gated_deltaproduct_recurrence`), schleifenkonditionierte Normalisierung (`adaln_rmsnorm`), Interpolation an Schleifengrenzen (`adaptive_delta_state_update`), 5-Modi-Attention für diskrete Diffusion (`block_diffusion_attn_fwd`) sowie Argmax-/Konfidenz-/Margin-/Entropie-Reduktion in einem einzigen Kernel (`dlm_token_confidence_fwd`).
3. **L3 (`synop-nn`) -> L5 (`synop-serve`)**: `SpeculativeDrafter`-Implementierungen (`MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`) lassen sich mit dem zusatzparameterfreien `DLoopSpeculativeDrafter<D>` kombinieren und über `FrontierSpeculativeBridge` und `SpeculativeDecodeCoordinator` direkt in L5-`SpecTreeCandidate`-Verifikation und -Rollback überführen.
4. **L5 (`synop-serve`) Scheduling- & KV-Co-Design**: `RecurrentKvCacheMode::{PerLoop, LastLoop}` und `ComposableKvCache::rewind_layer_sequence` begrenzen den KV-Speicher rekurrenter Attention bezüglich der Schleifenanzahl auf $O(1)$, während `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` und `LoopCacheCycleBatcher` HBM-Gewichtslesezugriffe über heterogene Tiefen sowie Draft-/Verify-Rollen hinweg amortisieren.
5. **L6 (`synop-framework::distill`) -> Serving-Akzeptanzrate**: `DepthDistillationTrainer` richtet flachere Schleifenverteilungen $p_S$ an tieferen Teacher-Schleifen $p_T$ aus und verfolgt dabei die exakte theoretische Ein-Token-Selbstspekulations-Akzeptanzwahrscheinlichkeit für `loop_draft` gemäß $p_{\text{accept}} = \sum_v \min(p_T(v), p_S(v))$, wodurch der Kreis zwischen Training und Serving geschlossen wird, ohne Inferenz-Laufzeiten an Trainingsframeworks zu koppeln.

---

## 2. Verifizierter Katalog der Forschungspapiere & Hardware-Spezifikationen

Jede nachfolgende Zitation wurde gegen primäre arXiv-Identifikatoren oder offizielle technische Dokumentationen verifiziert. Werke, die als offizielle technische Veröffentlichungen statt als arXiv-Preprints erschienen sind, zitieren direkt ihre exakten offiziellen URLs.

| # | Kurzname | Verifizierter Titel | Autoren / Organisation | Publikationsort / Jahr | Verifizierter Identifikator / URL | Zugeordnete Schichten & Kernobjekte |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **ACT** | *Adaptive Computation Time for Recurrent Neural Networks* | Alex Graves (Google DeepMind) | arXiv 2016 | `arXiv:1603.08983` | L3 `LoopedTransformerBlock`; L5 `DynamicHaltingCompactor`, `HaltDecision`; `LoopedDecoderLlm` |
| 2 | **Universal Transformers** | *Universal Transformers* | Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (Google Brain / DeepMind / UvA) | ICLR 2019 | `arXiv:1807.03819` | L3 `LoopedTransformerBlock`, `InputInjectionMode::Additive`; `LoopedDecoderLlm` |
| 3 | **Huginn (Recurrent Depth)** | *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | Jonas Geiping, Tom Goldstein et al. (UMD / MPI / LLNL) | Feb. 2025 | `arXiv:2502.05171` | L3 `LoopedTransformerConfig::huginn_gated`, `InputInjectionMode::Gated`; `LoopInjectionKind::ConcatAdapter`, `LoopedDecoderLlm` |
| 4 | **Ouro (LoopLM)** | *Scaling Latent Reasoning via Looped Language Models* | Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, ..., Tianle Cai, Ge Zhang, Wenhao Huang, Yoshua Bengio, Jason Eshraghian (ByteDance Seed et al.) | Okt. 2025 | `arXiv:2510.25741` | L3 `LoopedTransformerBlock`; L5 `CrossLoopBatchScheduler`; `LoopedDecoderLlm` (`ouro`) |
| 5 | **Dory 2.0** | *NVIDIA Nemotron Labs Dory 2.0 (`Dory2.0-4B` — Elastic Latent Recurrence)* | NVIDIA Research / Nemotron Labs | Offizielle Forschungsveröffentlichung | `https://research.nvidia.com/labs/nemotron/dory2.0/` | L1 `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`; L5 `RecurrentKvCacheMode::LastLoop`, `SpecDraftStrategy::SelfLoopDraft`; L6 `DepthDistillationTrainer`; `Dory2Llm` |
| 6 | **DeltaProduct** | *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products* | Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi | Feb. 2025 | `arXiv:2502.10297` | L1 `gated_deltaproduct_recurrence`; `Dory2GatedDeltaProductLayer` |
| 7 | **DiT (AdaLN-Zero)** | *Scalable Diffusion Models with Transformers* | William Peebles, Saining Xie | ICCV 2023 | `arXiv:2212.09748` | L1 `adaln_rmsnorm`; L3 `LoopedDiTBlock::zero_init_adaln`; `Dory2AdaLn` |
| 8 | **Intern-S2-Mobius / Mobius-v0** | *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* | Intern-S2-Mobius Team (Kai Chen, Jifeng Ding, Ning Ding, Dahua Lin, et al., Shanghai AI Laboratory) | Aug. 2026 | `arXiv:2608.14290` | L3 `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock`; `MobiusDecoupledLlm` |
| 9 | **Looped-DiT** | *Looped Diffusion Transformer (Looped-DiT)* | Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang, Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang (SenseTime / Tsinghua / NTU) | Sep. 2026 | `arXiv:2609.40305` | L3 `LoopedDiTConfig`, `LoopedDiTBlock` (Self-Modulating Attention + tiefe Supervision) |
| 10 | **LoopMDM** | *Looped Diffusion Language Models* | Sanghyun Lee, Chunsan Hong, Seungryong Kim, Jonghyun Lee, Jongho Park, Dongmin Park | Mai 2026 | `arXiv:2605.26106` | L3 `DualLoopStateCarry`; `DiffusionAdaptiveVariant::LoopMdm`, `DiffusionAdaptiveLlm` |
| 11 | **Don't Restart the Loop** | *Don't Restart the Loop: Carrying State in Looped Diffusion Language Models* | Emmanouil Angelis, Tobias Höppe, Vincent Pauline, Kalyan Varma Nadimpalli, Stefan Bauer (Helmholtz AI / TUM / MCML) | Dez. 2026 | `arXiv:2612.24815` | L3 `DualLoopStateCarry` (horizontaler + vertikaler Zustandstransport); `DualLoopDlmOutput`, `DiffusionAdaptiveLlm::run_iterative_dlm_denoise` |
| 12 | **Mobius Video Looping** | *Mobius: Text to Seamless Looping Video Generation via Latent Shift* | Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao | SIGGRAPH / Feb. 2025 | `arXiv:2502.20307` | L3 `LatentCycleShiftSchedule` |
| 13 | **MDLM** | *Simple and Effective Masked Diffusion Language Models* | Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, Volodymyr Kuleshov (Cornell) | NeurIPS 2024 | `arXiv:2406.07524` | L3 `DiscreteNoiseSchedule::{CosineMask, LogLinear}`, `DiscreteDiffusionScheduler` |
| 14 | **LLaDA** | *LLaDA: Large Language Diffusion Models* | Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li (RUC / Ant Group) | Feb. 2025 | `arXiv:2502.09992` | L1 `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`; L3 `DiscreteDiffusionScheduler::llada_default`, `RemaskPolicy::{LowConfidence, SemiArBlock}`; `DiffusionAdaptiveVariant::{LLaDA, LLaDAMoe}` |
| 15 | **Dream 7B** | *Dream 7B: Diffusion Large Language Models* | Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, Lingpeng Kong (HKU / Huawei Noah's Ark Lab) | Aug. 2025 | `arXiv:2508.15487` | L3 `RemaskPolicy::TopKMargin`, `DiscreteDiffusionScheduler`; `DiffusionAdaptiveVariant::Dream` |
| 16 | **Block Diffusion (BD3-LM)** | *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* | Marianne Arriola et al. (Cornell / Kuleshov Group) | ICLR 2025 (Oral) | `arXiv:2503.09573` | L1 `BlockDiffMaskTag::BlockDiffusion`; L3 `DiscreteDiffusionScheduler::diffusion_gemma_default`; `DiffusionAdaptiveVariant::DiffusionGemma` |
| 17 | **TiDAR** | *TiDAR: Think in Diffusion, Talk in Autoregression* | Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Jan Kautz, Ce Zhang, Pavlo Molchanov (NVIDIA / UChicago / GaTech) | Nov. 2025 | `arXiv:2511.08923` | L1 `BlockDiffMaskTag::HybridPrefixBidirectional`; L3 `TiDarJointLossReport`, `TiDarDualStepOutcome`, `compute_tidar_joint_loss`, `tidar_verify_and_draft_step`; L5 `SpecDraftStrategy::TiDarSelfDraft`; `DiffusionAdaptiveVariant::TiDAR` |
| 18 | **Speculative Decoding** | *Fast Inference from Transformers via Speculative Decoding* | Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research) | ICML 2023 (Oral) | `arXiv:2211.17192` | L3 `DiscreteDiffusionScheduler::tidar_verify_and_draft_step`, `SpeculativeDrafter`; L5 `SpecDraftStrategy::DraftModel`, `SpeculativeDecodeCoordinator`; L6 `self_spec_accept_prob` |
| 19 | **Speculative Sampling** | *Accelerating Large Language Model Decoding with Speculative Sampling* | Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper (Google DeepMind) | Feb. 2023 | `arXiv:2302.01318` | L5 `SpeculativeDecodeCoordinator::verify_and_commit_candidate`, `KvRewindReceipt` |
| 20 | **MTP (Multi-Token Prediction)** | *Better & Faster Large Language Models via Multi-token Prediction* | Gloeckle et al. (Meta FAIR) | ICML 2024 | `arXiv:2404.19737` | L3 `MtpDepthHead`, `MtpModuleChain`; L5 `SpecDraftStrategy::MtpChain` |
| 21 | **DeepSeek-V3 (Sequential MTP)** | *DeepSeek-V3 Technical Report* | DeepSeek-AI | Dez. 2024 | `arXiv:2412.19437` | L3 `MtpDepthHead`, `MtpModuleChain::compute_mtp_training_loss` |
| 22 | **Medusa** | *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* | Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee et al. (Princeton / Together AI / UIUC / CMU) | ICML 2024 | `arXiv:2401.10774` | L5 `SpecDraftStrategy::MedusaHeads`, `SpecTreeCandidate` |
| 23 | **EAGLE** | *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (PKU / MSR / Waterloo / Vector) | ICML 2024 | `arXiv:2401.15077` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate`, `SpeculativeDecodeCoordinator` |
| 24 | **EAGLE-2** | *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | EMNLP 2024 | `arXiv:2406.16858` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate` (dynamische Baum-`parent_indices` / `depths`) |
| 25 | **EAGLE-3** | *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | März 2025 | `arXiv:2503.01840` | L3 `DraftContext::target_layer_contexts`; L5 `SpecDraftStrategy::EagleTree` |
| 26 | **DFlash** | *DFlash: Block Diffusion for Flash Speculative Decoding* | Jian Chen, Yesheng Liang, Zhijian Liu (UC San Diego) | Feb. 2026 | `arXiv:2602.06036` | L3 `DFlashBlockDiffusionDrafter`, `DrafterKind::DFlashBlockDiffusion`; L5 `SpecDraftStrategy::DFlashBlockDiffusion` |
| 27 | **DSpark** | *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation* | Xin Cheng, Xingkai Yu, Chenze Shao et al. (Peking University / DeepSeek-AI) | Juli 2026 | `arXiv:2607.05147` | L3 `DSparkConfidenceDrafter`, `VerificationLengthScheduler`, `HardwareAwareConfidenceScheduler`; L5 `SpecDraftStrategy::DSparkConfidence` |
| 28 | **NAVER DLoop** | *DLoop: Looped Speculative Decoding* | Geonmo Gu, Byeongho Heo, HeeJae Jun, Yoohoon Kang, Sangmin Lee, Sangdoo Yun, Dongyoon Han (NAVER AI Lab / NAVER AI Search Platform / Korea University) | Okt. 2026 | `arXiv:2610.07659` | L3 `DLoopConfidenceMetric`, `dloop_stage_confidence`, `DLoopConfig`, `DLoopStageRecord`, `DLoopLoopedProposal`, `DLoopLoopAwareLossReport`, `compute_dloop_loop_aware_loss`, `DLoopSpeculativeDrafter<D>`; L5 `SpecDraftStrategy::DLoopConfidenceGated` |
| 29 | **Continuous Depth Batching (CDB)** | *Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching* | Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis | Aug. 2026 | `arXiv:2608.09444` | L5 `PendingDepthToken`, `CdbStepReport`, `CdbStats`, `ContinuousDepthBatcher`, `CrossLoopBatchScheduler` |
| 30 | **Parallel Loop Transformer (PLT)** | *Parallel Loop Transformer for Efficient Test-Time Computation Scaling* | Bohong Wu et al. (ByteDance Seed) | Okt. 2025 | `arXiv:2510.24824` | L5 `CrossLoopWave`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` |
| 31 | **WaveFront Decoding (WFD)** | *WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models* | Ha & Kim | Sep. 2026 | `arXiv:2609.23033` | L5 `LoopFoldEntry`, `LoopFoldWave`, `LoopFoldSchedule`, `LoopFoldPlanner` |
| 32 | **LoopFold** | *LoopFold: Parallelizing Recurrent Depth in Looped Transformers* | Feichen Song, Boyi Zeng, Yiqin Hao, Shixiang Song, He Li, Yizhou Yang, Zitong Wang, Yifan Liu, Ziwei He, Zhouhan Lin | Okt. 2026 | `arXiv:2610.35556` | L5 `LoopFoldPlanner`, `LoopFoldSchedule`; `Dory2Llm::forward_loop_folded_prefill` |
| 33 | **LoopCache** | *LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers* | Zizhuo Fu, Haochen Huang, Shengxuan Qiu, Linye Wei, Ziyu Tang, Runsheng Wang, Meng Li | Nov. 2026 | `arXiv:2611.24301` | L5 `LoopCacheTokenRole`, `LoopCacheAlignedBatch`, `LoopCacheCycleBatcher` |
| 34 | **Knowledge Distillation** | *Distilling the Knowledge in a Neural Network* | Geoffrey Hinton, Oriol Vinyals, Jeff Dean (Google) | 2015 (NIPS 2014 Workshop) | `arXiv:1503.02531` | L6 `DepthDistillationConfig` ($T^2$-Skalierung), `depth_distillation_step`, `DepthDistillationTrainer` |
| 35 | **CUDA L2 Cache Persistence** | *CUDA C++ Programming Guide — L2 Cache Access Management (`cudaAccessPolicyWindow` / `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`)* | NVIDIA Developer Documentation | CUDA 11.0+ (SM 8.0+) | `https://docs.nvidia.com/cuda/cuda-c-programming-guide/#l2-cache-access-management` | L0 `L2AccessProperty`, `L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`; L5 `GpuL2HardwareProfile`, `LoopedL2ResidencyPlanner` |

---

## 3. Schicht 0: Hardware-L2-Cache-Persistenz-Pinning (`synop-hal`)

### Forschungs- & Hardware-Fundament
- **Spezifikation:** NVIDIA CUDA 11.0+ L2 Cache Access Management (`cudaAccessPolicyWindow`, `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`, `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`, `cuCtxResetPersistingL2Cache`) auf Ampere (SM 8.0) und neueren GPUs.
- **Kerngedanke:** Gewichtsgekoppelte Looped-Kerne und global geteilte FFN-Pools (`SharedMemoryFfnPool`, `Dory2Llm::recurrent_layers`) lesen in den Durchläufen $k = 1, 2, \dots, K$ identische Gewichtstensoren. Das Reservieren eines persistierenden L2-Cache-Anteils und das Markieren von Gewichtspuffern als `Persisting`, während gestreamte Aktivierungen `Streaming` nutzen, hält heiße Gewichte im On-Chip-L2-SRAM (5–24 TB/s), statt sie in den Durchläufen $2 \dots K$ erneut aus HBM/GDDR (1–8 TB/s) zu laden.

### Objekt-für-Objekt-Aufschlüsselung (`crates/synop-hal/src/`)

| # | Objekt | Art | Exakter Modulpfad |
| :-: | :--- | :--- | :--- |
| 1 | `L2AccessProperty` | `enum` (`#[repr(i32)]`) | `crates/synop-hal/src/core/types.rs` |
| 2 | `L2CacheCapabilities` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 3 | `L2AccessPolicyWindow` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 4 | `HardwareDevice` L2-Persistenz-API | `trait`-Methoden + `CudaDevice`-Impl | `crates/synop-hal/src/core/device.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs` |
| 5 | `StreamL2PinGuard<'a>` | `struct` (RAII) | `crates/synop-hal/src/core/device.rs` |

#### 1. `L2AccessProperty` (`synop_hal::L2AccessProperty`)
- **Definition:** `#[repr(i32)]` 4-Byte-ABI-fixiertes Enum entsprechend CUDA `CUaccessProperty`: `Normal = 0` (Standard), `Streaming = 1`, `Persisting = 2`.
- **Invarianten & schichtübergreifende Rolle:** Zur Kompilierzeit verifiziert (`size_of::<L2AccessProperty>() == 4`) und innerhalb von `accel/cuda/driver/ffi_vtable.rs` direkt auf `CU_ACCESS_PROPERTY_*` übersetzt.

#### 2. `L2CacheCapabilities` (`synop_hal::L2CacheCapabilities`)
- **Felder:** `l2_cache_bytes: usize`, `max_persisting_l2_bytes: usize`, `max_access_policy_window_bytes: usize`, `supports_l2_pinning: bool`.
- **Konstruktoren & Fähigkeitserkennung:** `L2CacheCapabilities::unsupported_with_l2(l2_bytes)` stellt einen sicheren Fallback für CPU-, Metal- oder Vor-SM80-Backends bereit. Unter CUDA fragt `CudaDevice` die Attribute `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` und `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE` ab und setzt `supports_l2_pinning = vtable.supports_l2_persistence_api() && max_persisting_l2_bytes > 0 && max_access_policy_window_bytes > 0`.
- **Schichtübergreifende Rolle:** Wird von Schicht 5 (`GpuL2HardwareProfile::from_hal_capabilities` und `LoopedL2Plan::try_pin_buffer`) konsumiert.

#### 3. `L2AccessPolicyWindow` (`synop_hal::L2AccessPolicyWindow`)
- **Felder:** `base_ptr: u64`, `num_bytes: usize`, `hit_ratio: f32`, `hit_prop: L2AccessProperty`, `miss_prop: L2AccessProperty`.
- **Methoden & Invarianten:**
  - `persisting(base_ptr, num_bytes, hit_ratio) -> HalResult<Self>`: setzt `hit_prop = Persisting`, `miss_prop = Streaming`; weist `num_bytes > 0 && base_ptr == 0` (`HalError::NullPointer`) sowie nicht-endliche oder außerhalb von `[0.0, 1.0]` liegende `hit_ratio`-Werte zurück.
  - `disabled() -> Self`: offizielles CUDA-Reset-Fenster (`num_bytes = 0`, `Normal`/`Normal`).
  - `validate() -> HalResult<()>`: untersagt gemäß CUDA-Spezifikation zusätzlich `miss_prop == Persisting`.
  - `is_disabled() -> bool`: liefert `self.num_bytes == 0`.

#### 4. `HardwareDevice` L2-Persistenz-Trait-API & `CudaDevice`-Dispatch
- **Trait-Methoden (`crates/synop-hal/src/core/device.rs`):**
  - `l2_cache_capabilities(&self) -> L2CacheCapabilities`
  - `set_persisting_l2_cache_size(&self, bytes: usize) -> HalResult<usize>`
  - `reset_persisting_l2_cache(&self) -> HalResult<()>`
  - `set_stream_l2_access_window(&self, stream: &dyn ExecutionStream, window: &L2AccessPolicyWindow) -> HalResult<()>`
  - `clear_stream_l2_access_window(&self, stream: &dyn ExecutionStream) -> HalResult<()>` (übermittelt standardmäßig `L2AccessPolicyWindow::disabled()`).
- **CUDA-Treiberbindung (`crates/synop-hal/src/accel/cuda/driver/backend.rs`):** Begrenzt `bytes` auf `max_persisting_l2_bytes` vor dem Aufruf von `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`, ruft `cuCtxResetPersistingL2Cache()` auf und validiert `window.num_bytes <= max_access_policy_window_bytes`, bevor ein 64-Byte-`CuStreamAttrValue` für `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)` gepackt wird.

#### 5. `StreamL2PinGuard<'a>` (`synop_hal::StreamL2PinGuard`)
- **Felder (privat):** `device: &'a dyn HardwareDevice`, `stream: &'a dyn ExecutionStream`, `window: L2AccessPolicyWindow`, `active: bool`.
- **Methoden & RAII-Invariante:** `StreamL2PinGuard::pin(device, stream, window)` installiert das Fenster auf `stream`; `window()` und `is_active()` prüfen den Zustand; `release(self) -> HalResult<()>` löscht das Fenster explizit und entschärft `Drop`; `Drop` garantiert, dass `clear_stream_l2_access_window` selbst bei vorzeitigen Fehlerrückgaben automatisch ausgeführt wird, damit verbleibende persistierende Cache-Zeilen nachfolgende nicht-rekurrente Kernel nicht verunreinigen.

---

## 4. Schicht 1: Hybride rekurrente, Loop-Konditionierungs- & diskrete Diffusions-Kernel (`synop-compute`)

### Forschungsfundament & Kernmathematik
- **DeltaProduct (`arXiv:2502.10297`, Siems et al. 2025):** Standard-DeltaNet führt einen Rang-1-Online-Gradientenschritt pro Token aus. DeltaProduct verallgemeinert dies auf $n_h \ge 1$ sequenzielle Rang-1-Householder-Schritte pro Token und bildet einen Diagonal-plus-Rang-$n_h$-Übergangsoperator $\prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$. Das Zulassen von $\beta_{t,j} \in (0, 2)$ (`allow_neg_eigval = true`) führt negative Eigenwerte ein (Householder-Spiegelungen für $\beta \to 2$), was exaktes Zustands-Tracking über endlichen Gruppen und stärkere Längenextrapolation ermöglicht.
- **DiT AdaLN (`arXiv:2212.09748`, Peebles & Xie 2023) & Dory 2.0 (`research.nvidia.com/labs/nemotron/dory2.0/`):** Schleifenindex-Konditionierung erfordert affine Modulation über RMSNorm (`adaln_rmsnorm`) und glatte Residual-Zustandsinterpolation über Schleifengrenzen hinweg (`adaptive_delta_state_update`).
- **Diskrete Diffusions-Attention & Konfidenz (`arXiv:2502.09992`, `arXiv:2503.09573`, `arXiv:2511.08923`):** Die Vereinheitlichung von Causal-, Bidirectional-, Sliding-Window-, Block-Diffusion- (BD3-LM) und TiDAR-Hybrid-Prefix-Causal-+-Block-Bidirectional-Masken in einem einzigen geräteresidenten Online-Softmax-Kernel eliminiert Host-Device-Synchronisationen auf heißen DLM-Inferenzpfaden.

### Objekt-für-Objekt-Aufschlüsselung (`crates/synop-compute/src/`)

| # | Objekt | Art | Exakter Modulpfad |
| :-: | :--- | :--- | :--- |
| 6 | `gated_deltaproduct_recurrence` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 7 | `adaln_rmsnorm` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 8 | `adaptive_delta_state_update` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 9 | `BlockDiffMaskTag` | `enum` (`#[repr(u32)]`) | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 10 | `block_diffusion_attn_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 11 | `dlm_token_confidence_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 12 | `concat_last_dim_2d_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |

#### 6. `gated_deltaproduct_recurrence` (`synop_compute::gated_deltaproduct_recurrence`)
- **Signatur & Tensorverträge:** Eingaben `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]` (dichtes `F32`, veränderlich, `H_v % H_k == 0`, `n_h >= 1`); liefert `[B, S, H_v, D_v]` zurück.
- **Exakte Rekurrenz:** Für jedes Token $t \in [0, S)$ und jeden Value-Kopf $h_v$, der auf Key-Kopf $h_k = \lfloor h_v / (H_v / H_k) \rfloor$ abgebildet wird:
  $$g_t = -\exp(a_{\log}[h_v]) \cdot \operatorname{softplus}(a_{t,h_v} + b_{\Delta t}[h_v]), \qquad S \leftarrow \exp(g_t)\, S$$
  Für $j = 0 \dots n_h - 1$:
  $$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + 10^{-6}}}, \quad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2 & \text{if } \texttt{allow\_neg\_eigval} \\ 1 & \text{otherwise} \end{cases}, \quad S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}(v_{t,j} - S^\top \hat{k}_{t,j})\right)^\top$$
  $$y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}\,\sqrt{D_k}}\right)$$
- **Dispatch & schichtübergreifende Rolle:** Unterstützt `NativeCuda` (`hcuda::cuda_gated_deltaproduct_recurrence`), `NativeCpu` und `HostBridged`. Treibt `Dory2GatedDeltaProductLayer` in `SynOP-Serve` an.

#### 7. `adaln_rmsnorm` (`synop_compute::adaln_rmsnorm`)
- **Signatur & Tensorverträge:** `x: [..., D]`, `weight: [D]`, broadcastbares `scale` und `shift` (`[D]` oder `[..., D]`), endliches `eps >= 0.0` (dichtes `F32`).
- **Formel:**
  $$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2, -1) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$
- **Invarianten & schichtübergreifende Rolle:** Löst zeilenweise vs. Broadcast-Modulation über `resolve_adaln_modulation` ohne redundante Allokationen auf, wenn `scale`/`shift` einzeilig sind. Wird von L3 `LoopedDiTBlock` und `SynOP-Serve` `Dory2AdaLn` genutzt.

#### 8. `adaptive_delta_state_update` (`synop_compute::adaptive_delta_state_update`)
- **Signatur & Tensorverträge:** `state: [..., D]`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]` (dichtes `F32`).
- **Formel:**
  $$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$
  wobei $\operatorname{softplus}(u)$ für $u > 20$ glatt in $u$ und für $u < -20$ in $e^u$ übergeht, um Gleitkomma-Über-/Unterlauf zu verhindern.
- **Schichtübergreifende Rolle:** Treibt Zustandsübergänge an Schleifennähten in `SynOP-Serve::Dory2StateUpdate` an.

#### 9. `BlockDiffMaskTag` (`synop_compute::BlockDiffMaskTag`)
- **Varianten (`#[repr(u32)]`):**
  - `Causal = 0`: $k_j \le q_i$
  - `Bidirectional = 1`: vollständige All-to-All-Sichtbarkeit (LLaDA / Dream / DFlash)
  - `SlidingWindow = 2`: $k_j \le q_i < k_j + \text{param0}$
  - `BlockDiffusion = 3`: $\lfloor k_j / B \rfloor \le \lfloor q_i / B \rfloor$ mit $B = \text{param0}$ (BD3-LM / DiffusionGemma)
  - `HybridPrefixBidirectional = 4`: TiDAR-Maske — kausal über $[0, P)$ ($P = \text{param0}$), während Suffix-Token $q_i \ge P$ kausal auf das saubere Präfix $[0, P)$ und block-bidirektional über Suffix-Blöcke der Länge $\text{param1}$ attendieren.

#### 10. `block_diffusion_attn_fwd` (`synop_compute::block_diffusion_attn_fwd`)
- **Signatur & Tensorverträge:** `q: [B, H_q, S_q, D_k]`, `k: [B, H_kv, S_k, D_k]`, `v: [B, H_kv, S_k, D_v]` (`H_q % H_kv == 0`), `mask: BlockDiffMaskTag`, `param0`, `param1`, `softcap: f32`; liefert `(out: [B, H_q, S_q, D_v], lse: [B, H_q, S_q])`.
- **Invarianten & schichtübergreifende Rolle:** Führt Online-Softmax mit optionalem `softcap * tanh(score / softcap)` per CUDA-NVRTC (`synop_block_diffusion_attn_fwd`) oder auf der CPU aus. Treibt L3 `DFlashBlockDiffusionDrafter` und `SynOP-Serve::DiffusionAdaptiveLlm` an.

#### 11. `dlm_token_confidence_fwd` (`synop_compute::dlm_token_confidence_fwd`)
- **Signatur & Ausgaben:** Akzeptiert `logits: [N, V]` oder `[B, S, V]` und `temperature: f32` (begrenzt auf $\ge 10^{-4}$); liefert 4 geräteresidente Tensoren: `(pred_ids: I32, conf: F32, margin: F32, entropy: F32)`, die Argmax-Token-ID, maximale Wahrscheinlichkeit $p_{(1)}$, Top-2-Margin $p_{(1)} - p_{(2)}$ und Shannon-Entropie $-\sum_v p_v \ln p_v$ in einem einzigen verschmolzenen CUDA-NVRTC-Durchlauf (`synop_dlm_token_confidence_fwd`) berechnen.
- **Schichtübergreifende Rolle:** Eliminiert `[B, S, V]`-Host-Rücklesevorgänge über L3 `DiscreteDiffusionScheduler`, L3 `MtpModuleChain` / `DFlashBlockDiffusionDrafter` / `DSparkConfidenceDrafter` und `SynOP-Serve::DiffusionAdaptiveLlm` hinweg.

#### 12. `concat_last_dim_2d_fwd` (`synop_compute::concat_last_dim_2d_fwd`)
- **Signatur & Rolle:** Geräteresidente 2D-Konkatenation entlang der letzten Dimension `a: [N, Da], b: [N, Db] -> [N, Da + Db]` (`synop_concat_last_dim_2d_fwd`), wodurch Host-Roundtrips in L3 `MtpDepthHead` und `DSparkConfidenceDrafter` entfallen.

*(Unterstützende hybride L1-Kernel in `hybrid_ops.rs`, die ebenfalls von `Dory2Llm` aufgerufen werden, umfassen `causal_conv1d_silu` für tiefenweise kausale In-Place-Faltung über `[B, C, K-1]` + SiLU sowie `rmsnorm_gated` für SiLU-gegatete RMSNorm-Ausgabeprojektion.)*

---

## 5. Schicht 3: Looped-Transformer, Looped-Diffusion & Intern-S2-Mobius (`synop-nn`)

### 5.1 Gewichtsgekoppelte Transformer mit rekurrenter Tiefe (`crates/synop-nn/src/looped_transformer.rs`)

- **Papiere:**
  - **ACT** (*Adaptive Computation Time for Recurrent Neural Networks*, Graves 2016, `arXiv:1603.08983`): skalare Haltewahrscheinlichkeit pro Schritt $p_k = \sigma(w_h^\top h_k + b_h)$, Abbruch sobald $\sum_{j \le k} p_j \ge 1 - \epsilon$, Ausgabe des konvex gewichteten Zustands $y = \sum_k w_k h_k$ mit Restgewicht $R = 1 - \sum_{j < k} p_j$.
  - **Universal Transformers** (Dehghani et al., ICLR 2019, `arXiv:1807.03819`): gewichtsgekoppelter paralleler Self-Attention-+-FFN-Block, iteriert über die Tiefe mit Schrittkoordinaten-Embeddings und ACT-Halting.
  - **Huginn-0125** (*Scaling up Test-Time Compute with Latent Reasoning*, Geiping et al. 2025, `arXiv:2502.05171`): `prelude -> K × shared core -> coda` mit Input-Re-Injection-Adapter zur Skalierung der Test-Time-Compute im kontinuierlichen Latent-Raum.
  - **Ouro** (*Scaling Latent Reasoning via Looped Language Models*, Zhu et al. / ByteDance Seed 2025, `arXiv:2510.25741`): auf 7.7T Token vortrainierte LoopLMs mit gegateter rekurrenter Tiefe und entropieregularisierter Tiefenallokation.

| # | Objekt | Art | Exakter Modulpfad |
| :-: | :--- | :--- | :--- |
| 13 | `InputInjectionMode` | `enum` | `crates/synop-nn/src/looped_transformer.rs` |
| 14 | `LoopedTransformerConfig` | `struct` | `crates/synop-nn/src/looped_transformer.rs` |
| 15 | `LoopedTransformerBlock` | `struct` (`Module`, `PortModule`) | `crates/synop-nn/src/looped_transformer.rs` |

#### 13. `InputInjectionMode` (`synop_nn::InputInjectionMode`)
- **Varianten:**
  - `None`: reines rekurrentes Residual $h_{\text{in}} = h_k$.
  - `Additive`: Universal-Transformer-/Inkling-Mini-Eingabeverankerung $h_{\text{in}} = h_k + x_0$ für $k > 0$.
  - `Gated`: konvexes Anker-Gate nach Huginn/Ouro $g = \sigma(W_g h_k)$, $h_{\text{in}} = g \odot h_k + (1 - g) \odot x_0$ für $k > 0$.

#### 14. `LoopedTransformerConfig` (`synop_nn::LoopedTransformerConfig`)
- **Felder:** `d_model`, `d_ff`, `min_loops`, `max_loops`, `input_injection: InputInjectionMode`, `use_step_embedding: bool`, `halting_threshold: Option<f32>`, `norm_eps: f32`.
- **Voreinstellungen:** `inkling_mini(d_model, d_ff, max_loops)` (`Additive`, `use_step_embedding = true`, `halting_threshold = Some(0.92)`) und `huginn_gated(d_model, d_ff, max_loops)` (`Gated`, `halting_threshold = None`).

#### 15. `LoopedTransformerBlock` (`synop_nn::LoopedTransformerBlock`)
- **Felder:** `cfg`, `prelude_proj: Linear`, `recurrent_body: Vec<HybridSequenceBlock>`, `injection_gate: Option<Linear>`, `halting_gate: Option<Linear>`, `coda_norm: RmsNorm`.
- **Ports & Methoden:** Exportiert `PORT_LOOP_STEPS = "loop_steps"`. Akzeptiert beliebige `Vec<Arc<dyn SequenceMixer>>` (Softmax GQA/MLA, LinearAttention GDN/KDA oder SSM `SsmBlock`) innerhalb von `recurrent_body` mit $O(1)$-Parameteranzahl unabhängig von `max_loops`. `forward_looped_with_overlay` wendet die Prelude-Projektion $x_0$, schrittweise Eingabeverankerung, sinusförmiges Schleifenschritt-Embedding $e_k$ (`NoiseFlowScheduler::sinusoidal_timestep_embedding` mit Basisperiode `1_000.0`), Durchlauf des geteilten `recurrent_body`, optionale ACT-Halting-Akkumulation (`mean_dim(h, 1)` -> `halting_gate` -> `Sigmoid`, Abbruch sobald `k + 1 >= min_loops && cum_halt + p_k >= thresh`) sowie `coda_norm` an. Propagiert `ParamOverlay` (LoRA/QLoRA) über jede Iteration hinweg.

---

### 5.2 Looped-Visual-Diffusion, Dual-Loop-Carry & nahtloses Video-Looping (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **Papiere:**
  - **Looped-DiT** (Chng et al., Sep. 2026, `arXiv:2609.40305`): iteriert einen gewichtsgekoppelten DiT-Block $K$-mal innerhalb jedes Denoising-Schritts und führt **Self-Modulating Attention** zur Verhinderung von Merkmalskollaps zwischen Schleifen sowie **tiefe Supervision an Zwischenschleifen** über alle $K$ Ausgaben hinweg ein.
  - **LoopMDM** (*Looped Diffusion Language Models*, Lee et al., Mai 2026, `arXiv:2605.26106`) & **Don't Restart the Loop** (Angelis et al., Dez. 2026, `arXiv:2612.24815`): erhält interne latente Zustände sowohl über externe Denoising-Zeitschritte $t$ (**horizontaler Carry**) als auch über interne Tiefeniterationen $k$ (**vertikaler Carry**), anstatt Hidden-States in jedem Denoising-Schritt zurückzusetzen.
  - **Mobius Video Looping** (*Mobius: Text to Seamless Looping Video Generation via Latent Shift*, Bi et al., SIGGRAPH / Feb. 2025, `arXiv:2502.20307`): trainingsfreies zyklisches Verschieben von Frames über Denoising-Schritte hinweg, sodass Start- und End-Frames in inneren rezeptiven Feldern liegen und zeitliche Schleifennähte eliminiert werden.

| # | Objekt | Art | Exakter Modulpfad |
| :-: | :--- | :--- | :--- |
| 16 | `LoopedDiTConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 17 | `LoopedDiTBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 18 | `DualLoopStateCarry` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 19 | `LatentCycleShiftSchedule` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 16. `LoopedDiTConfig` (`synop_nn::LoopedDiTConfig`)
- **Felder:** `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `use_swiglu: bool`, `qk_norm: bool`, `mask_mode: AttentionMaskMode`, `pos_encoding: PositionEncodingKind`, `norm_eps: f32`. `standard()` erstellt eine bidirektionale SwiGLU-Konfiguration mit QK-Norm.

#### 17. `LoopedDiTBlock` (`synop_nn::LoopedDiTBlock`)
- **Felder:** `cfg`, `norm1_weight`, `norm2_weight`, `ada_ln_proj: Linear` (`d_cond -> 6 * d_model`), `self_attn: UniversalAttention`, `self_mod_gate: Linear`, `mlp_gate: Option<Linear>`, `mlp_up: Linear`, `mlp_down: Linear`.
- **Methoden & mathematische Invarianten:**
  - `zero_init_adaln(&mut self, ctx)`: setzt Gewicht und Bias von `ada_ln_proj` auf Null für eine exakte AdaLN-Zero-Identitätsinitialisierung (`arXiv:2212.09748`).
  - `forward_single_loop_with_overlay`: projiziert `SiLU(cond_k)` in 6 Blöcke (`shift_msa`, `scale_msa`, `tanh(gate_msa)`, `shift_mlp`, `scale_mlp`, `tanh(gate_mlp)`), führt Schicht-1-`adaln_rmsnorm` aus, wendet **Self-Modulating Attention** ($\text{attn\_mod} = \text{attn\_raw} \odot \sigma(W_{\text{sm}} h_{\text{mod1}})$) mit `gated_residual` an und führt anschließend Pre-FFN-`adaln_rmsnorm` + SwiGLU-/GELU-FFN + `gated_residual` aus.
  - `forward_looped` / `forward_looped_with_overlay`: führt $K = \text{cond\_per\_loop.len()}$ gewichtsgekoppelte Iterationen aus und sammelt optional alle $K$ Zwischen-Hidden-States für tiefe Supervision (`collect_deep_supervision == true`).

#### 18. `DualLoopStateCarry` (`synop_nn::DualLoopStateCarry`)
- **Felder:** `d_model`, `norm_eps`, `cur_norm: RmsNorm`, `horiz_norm: RmsNorm`, `vert_norm: RmsNorm`, `horiz_gate_proj: Linear` (`2D -> D`), `vert_gate_proj: Linear` (`2D -> D`).
- **Methoden & mathematische Invarianten:** `carry_step` / `carry_step_with_overlay` akzeptiert 2D-`[N, D]`- oder 3D-`[B, S, D]`-`h_cur` sowie optional `h_prev_step_opt` (horizontale Achse $t$) und `h_prev_loop_opt` (vertikale Achse $k$). Jede aktive Achse führt eine konvexe Sigmoid-Interpolation aus:
  $$g = \sigma\!\left(W \left[\operatorname{RMSNorm}(h_{\text{acc}});\,\operatorname{RMSNorm}(h_{\text{prev}})\right] + b\right) \in (0, 1), \qquad h_{\text{acc}} \leftarrow h_{\text{acc}} + g \odot (h_{\text{prev}} - h_{\text{acc}})$$
  Garantiert exakte Fixpunkterhaltung ($h_{\text{prev}} = h_{\text{acc}} \implies \text{output} = h_{\text{acc}}$) und strikte Amplitudenbeschränktheit über beliebige $t \times k$-Trajektorien. Wird von `SynOP-Serve::DiffusionAdaptiveLlm` für `loop_mdm` und `dloop_dlm` genutzt.

#### 19. `LatentCycleShiftSchedule` (`synop_nn::LatentCycleShiftSchedule`)
- **Felder:** `num_frames: usize`, `stride: usize`.
- **Methoden & exakte Invertierbarkeit:**
  - `step_shift_offset(step_idx, num_frames, stride)`: überlaufsicheres `u128`-Modularprodukt `(step_idx * stride) % num_frames`.
  - `shift_frames(ctx, video_latent, shift_offset)` / `unshift_frames(ctx, shifted, shift_offset)`: wendet `roll(ctx, tensor, -k, 1)` bzw. `roll(ctx, tensor, +k, 1)` auf 4D-`[B, F, S, D]`-Video-Latent-Tensoren an, sodass `out[:, f, :, :] == x[:, (f + k) % F, :, :]` und `unshift(shift(x, k), k) == x` bitgenau gelten.
  - Instanz-Hilfsmethoden: `offset_at`, `shift_at_step`, `unshift_at_step`.

---

### 5.3 Entkopplung von Wissen & Schlussfolgern: Intern-S2-Mobius (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **Papier:** *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (Shanghai AI Laboratory, Aug. 2026, `arXiv:2608.14290`).
- **Kerngedanke:** Standard-Transformer koppeln Faktenwissen (schichtlokale FFNs) eng an kompositionelles Schlussfolgern (schichtlokale Self-Attention). Mobius-v0 / Intern-S2-Mobius trennt beide Komponenten in **(1) EINEN global geteilten, dünnbesetzt gerouteten FFN-Speicherpool**, **(2) $M$ unabhängige Self-Attention-Reasoner**, die den gemeinsamen Pool iterativ über Hidden-State-Träger abfragen, sowie **(3) ein indirektes Rückwärts-Residual (Indirect Backward Residual)**, das tieferen Stufen erlaubt, flache Repräsentationen erneut aufzugreifen und umgekehrt. Berichten zufolge erreicht die Architektur die Leistung eines dichten 7B-Transformers mit 62.6% der Trainingsdaten und erzielt auf 35B-Skala nahezu eine $4\times$-End-to-End-Beschleunigung durch dynamisches latentes Schlussfolgern.

| # | Objekt | Art | Exakter Modulpfad |
| :-: | :--- | :--- | :--- |
| 20 | `SharedMemoryFfnPool` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 21 | `MobiusBackwardResidual` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 22 | `MobiusAttentionReasoner` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 23 | `MobiusDecoupledConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 24 | `MobiusReasoningOutput` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 25 | `MobiusDecoupledBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 20. `SharedMemoryFfnPool` (`synop_nn::SharedMemoryFfnPool`)
- **Felder:** `d_model`, `d_ff`, `num_experts`, `top_k`, `norm: RmsNorm`, `router: Linear`, `expert_bank: SwiGluExpertBank`.
- **Methoden & Invarianten:** `query_memory` / `query_memory_with_overlay` normalisiert die Eingabe `[N, D]` oder `[B, S, D]`, berechnet Softmax-Routing über `num_experts`, renormiert die Top-`k`-Wahrscheinlichkeiten, führt gruppierte SwiGLU-Experten über Schicht-1-`moe_topk_permute_fwd` -> `SwiGluExpertBank::forward_grouped_with_overlay` -> `moe_unpermute_combine_fwd` aus und liefert `(memory_output, selected_expert_ids)` zurück. `expert_load_histogram` tabelliert die Routing-Auslastung. In `Arc<SharedMemoryFfnPool>` gekapselt, sodass alle Blöcke und alle $M$ Reasoner einen einzigen physischen Gewichtsbereich teilen (keine Duplikation, L2-pinnbar).

#### 21. `MobiusBackwardResidual` (`synop_nn::MobiusBackwardResidual`)
- **Felder:** `d_model`, `capacity`, `norm_eps`, `carrier_norm: RmsNorm`, `query_proj: Linear`, `carrier_proj: Linear`, `bwd_gate_proj: Linear` (`2D -> D`), private `carriers: Vec<DenseTensor>`, `ring_cursor: usize`.
- **Methoden & mathematische Invarianten:** Verwaltet einen begrenzten Träger-Ringpuffer, in dem Slot `0` bei `capacity >= 2` die flache Ankerrepräsentation fixiert, während die Slots `1..capacity` über tiefe Zustände rotieren (`push_carrier`, `clear_carriers`, `carrier_count`, `carriers`, `step_and_fuse`). `fuse_with_carriers` berechnet inhaltsadressierte Soft-Attention über gespeicherte Träger gefolgt von gegateter Residual-Injektion:
  $$\alpha_i = \operatorname{softmax}_i\!\left(\frac{\langle W_q h_{\text{cur}},\,\operatorname{RMSNorm}(c_i)\rangle}{\sqrt{D}}\right), \qquad m = \sum_i \alpha_i c_i$$
  $$h_{\text{out}} = h_{\text{cur}} + \sigma\!\left(W_g [h_{\text{cur}};\, m]\right) \odot W_p(m)$$

#### 22. `MobiusAttentionReasoner` (`synop_nn::MobiusAttentionReasoner`)
- **Felder:** `norm: RmsNorm`, `self_attn: UniversalAttention`.
- **Methoden:** `forward_with_overlay` führt Pre-RMSNorm-GQA-Self-Attention mit Residual-Addition $h \leftarrow h + \operatorname{Attn}(\operatorname{RMSNorm}(h))$ aus. Jeder Reasoner besitzt eigene Attention-Parameter und fragt gleichzeitig denselben geteilten FFN-Pool ab.

#### 23. `MobiusDecoupledConfig` (`synop_nn::MobiusDecoupledConfig`)
- **Felder:** `d_model`, `d_ff`, `n_heads`, `n_kv_heads`, `num_reasoners` ($M$), `num_memory_experts`, `memory_top_k`, `carrier_capacity`, `qk_norm`, `mask_mode`, `pos_encoding`, `norm_eps`. `standard(...)` setzt `carrier_capacity = num_reasoners.max(2) + 1`.

#### 24. `MobiusReasoningOutput` (`synop_nn::MobiusReasoningOutput`)
- **Felder:** `hidden: DenseTensor`, `loop_states: Vec<DenseTensor>` (Snapshots nach jedem äußeren Schlussfolgerungszyklus), `expert_routing_history: Vec<Vec<usize>>` (Expertenauswahl je `(loop, reasoner)`), `carrier_snapshots: Vec<DenseTensor>`.

#### 25. `MobiusDecoupledBlock` (`synop_nn::MobiusDecoupledBlock`)
- **Felder:** `cfg: MobiusDecoupledConfig`, `reasoners: Vec<MobiusAttentionReasoner>`, `shared_memory: Arc<SharedMemoryFfnPool>`, `backward_residual: MobiusBackwardResidual`.
- **Konstruktoren & Ausführung:** `new()` allokiert einen frischen geteilten Pool; `with_shared_memory()` bindet ein extern geteiltes `Arc<SharedMemoryFfnPool>` über mehrere Blöcke hinweg. `forward_reasoning` / `forward_reasoning_with_overlay` initialisiert Slot 0 einer lokalen Trägerbank mit `x` und durchläuft dann `num_loops` Zyklen; innerhalb jedes Zyklus führt jeder Reasoner $r \in 0..M$ **(1)** Self-Attention-Schlussfolgern -> **(2)** `shared_memory.query_memory_with_overlay`-Residual -> **(3)** `backward_residual.fuse_with_carriers` + Push in den Träger-Ringpuffer aus.

---

## 6. Schicht 3: Diskrete Diffusions-Sprachmodelle (`synop-nn::discrete_diffusion`)

### Forschungsfundament & Kernmathematik
- **MDLM (`arXiv:2406.07524`, Sahoo et al., NeurIPS 2024):** Leitet die vereinfachte Rao-Blackwellisierte zeitkontinuierliche ELBO für maskierte Diffusion mit absorbierendem Zustand her und gewichtet die maskierte Kreuzentropie mit $w(t) = |\alpha'_t| / (1 - \alpha_t)$.
- **LLaDA (`arXiv:2502.09992`, Nie et al. 2025):** Lineares absorbierendes Rauschen $\alpha_t = 1 - t$ mit ELBO-Gewicht $1/t$, gleichmäßiger Quotienten-+Rest-Transferplan `get_num_transfer_tokens`, Low-Confidence-Demaskierung sowie semi-autoregressives Block-Decoding.
- **Dream 7B (`arXiv:2508.15487`, Ye et al. 2025):** Offenes diskretes 7B-Diffusions-LLM, das die Top-2-Wahrscheinlichkeits-Margin (`TopKMargin`) sowie entropiebasierte Demaskierungspläne nutzt.
- **Block Diffusion / BD3-LM (`arXiv:2503.09573`, Arriola et al., ICLR 2025 Oral):** Partitioniert Sequenzen in Blöcke — kausal zwischen Blöcken (ermöglicht Generierung beliebiger Länge und KV-Caching) und bidirektional innerhalb jedes Blocks.
- **TiDAR (`arXiv:2511.08923`, Liu et al. / NVIDIA 2025):** *"Think in Diffusion, Talk in Autoregression"* — ein einziger Forward-Durchlauf unter `HybridPrefixBidirectional` verifiziert zuvor entworfene Token autoregressiv auf dem sauberen Präfix und entwirft gleichzeitig den nächsten Block parallel per maskierter Diffusion, trainiert mit einer gemeinsamen AR-+-Diffusions-Zielfunktion.

### Objekt-für-Objekt-Aufschlüsselung (`crates/synop-nn/src/discrete_diffusion.rs`)

| # | Objekt | Art | Exakter Modulpfad |
| :-: | :--- | :--- | :--- |
| 26 | `token_distribution_entropy` | `fn` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 27 | `DiscreteNoiseSchedule` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 28 | `RemaskPolicy` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 29 | `UnmaskStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 30 | `TiDarJointLossReport` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 31 | `TiDarDualStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 32 | `DiscreteDiffusionScheduler` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |

#### 26. `token_distribution_entropy` (`synop_nn::token_distribution_entropy`)
- Berechnet die exakte Shannon-Entropie in Nats ($H(p) = -\sum_v p_v \ln p_v$) in `f64` über `synop_math::probability::shannon_entropy` und wandelt in `f32` um.

#### 27. `DiscreteNoiseSchedule` (`synop_nn::DiscreteNoiseSchedule`)
- **Varianten:** `LinearMask { min_t }`, `CosineMask { min_t }`, `LogLinear { eps }`.
- **Methoden:**
  - `mask_prob(t)`: liefert $t$ (`LinearMask`), $1 - \cos^2(\frac{\pi}{2} t)$ (`CosineMask`) oder $\varepsilon + (1 - \varepsilon) t$ (`LogLinear`).
  - `elbo_weight(t)`: exaktes zeitkontinuierliches ELBO-Bedeutungsgewicht $1/t$ (`LinearMask`), $\operatorname{clamp}(\frac{\pi \sin(\frac{\pi}{2}t)\cos(\frac{\pi}{2}t)}{1 - \cos^2(\frac{\pi}{2}t)}, 0.1, 100.0)$ (`CosineMask`) oder $\frac{1}{\varepsilon + (1-\varepsilon)t}$ (`LogLinear`).

#### 28. `RemaskPolicy` (`synop_nn::RemaskPolicy`)
- **Varianten:**
  - `LowConfidence`: LLaDA-Standard — demaskiert die Top-$k$-Positionen mit der höchsten Maximalwahrscheinlichkeit.
  - `TopKMargin`: Dream/DiffusionGemma — demaskiert die Top-$k$-Positionen mit der größten Top-2-Margin $p_{(1)} - p_{(2)}$.
  - `EntropyThreshold { max_entropy, min_unmask_per_step }`: adaptives paralleles Demaskieren aller maskierten Token mit Entropie $\le \text{max\_entropy}$ (garantierte Untergrenze `min_unmask_per_step`).
  - `Random`: zustandslose gleichverteilte zufällige Demaskierung via `Philox4x32`.
  - `SemiArBlock { block_size }`: vervollständigt den am weitesten links stehenden unvollständigen Block der Länge `block_size` mittels `LowConfidence`, bevor der Block-KV-Cache weiterbewegt wird.

#### 29. `UnmaskStepOutcome` (`synop_nn::UnmaskStepOutcome`)
- **Felder:** `next_tokens: Vec<Vec<u32>>`, `confidences: Vec<Vec<f32>>`, `newly_unmasked_total: usize`, `remaining_masks_total: usize`.

#### 30. `TiDarJointLossReport` (`synop_nn::TiDarJointLossReport`)
- **Felder:** `total_loss`, `ar_prefix_ce`, `diffusion_block_ce`, `masked_tokens_evaluated`.

#### 31. `TiDarDualStepOutcome` (`synop_nn::TiDarDualStepOutcome`)
- **Felder:** `accepted_count: usize`, `committed_tokens: Vec<u32>` (akzeptierte Token + 1 garantiertes AR-Bonus-/Korrektur-Token), `next_draft_block: Vec<u32>`, `next_draft_confidences: Vec<f32>`.

#### 32. `DiscreteDiffusionScheduler` (`synop_nn::DiscreteDiffusionScheduler`)
- **Felder & Voreinstellungen:** `mask_token_id: u32`, `vocab_size: usize`, `schedule: DiscreteNoiseSchedule`, `remask_policy: RemaskPolicy`, `temperature: f32`. Voreinstellungen: `llada_default`, `diffusion_gemma_default`, `tidar_default`.
- **Methoden & Determinismus-Invarianten:**
  - `get_num_transfer_tokens(n_masked, steps)`: exaktes gleichmäßiges LLaDA-Quotienten-+Rest-Budget (`base + (i < rem)`).
  - `forward_corrupt_tokens` / `forward_corrupt_batch`: zustandslose, domänengetrennte L0-`Philox4x32`-Korruption (`RngDomain::DLM_CORRUPT`), die für `t > 0` über unverzerrtes Lemire-Sampling (`sample_bounded_u64`) mindestens 1 maskiertes Suffix-Token garantiert.
  - `compute_masked_diffusion_elbo_loss`: exaktes $\mathcal{L} = \frac{w(t)}{|\mathcal{M}_t|}\sum_{i \in \mathcal{M}_t} -\ln p_\theta(x_0^i \mid x_t)$.
  - `compute_tidar_joint_loss`: gemeinsamer Verlust $\lambda_{\text{ar}} \mathcal{L}_{\text{AR}}([0..P-1]) + \lambda_{\text{diff}} w(t) \mathcal{L}_{\text{diff}}([P..S])$.
  - `reverse_unmask_step`: ruft L1-`dlm_token_confidence_fwd` auf, zieht Stichproben über `sample_gumbel_max_logits` mit `[MASK]`-Unterdrückung vor dem Softmax (`RngDomain::DLM_SAMPLE`) und wendet `remask_policy` an.
  - `tidar_verify_and_draft_step`: führt verlustfreies 53-Bit-`Philox4x32`-Rejection-Sampling (`RngDomain::SPEC_VERIFY`) mit exaktem Leviathan-Residual-Sampling (`sample_lossless_residual_f64`) auf den Präfix-Positionen $[0..P)$ aus und zieht im selben Forward-Durchlauf parallel den nächsten Diffusions-Draft-Block aus den Suffix-Positionen $[P..S)$.

---

## 7. Schicht 3: Spekulative Drafting-SPIs & NAVER DLoop (`synop-nn::speculative_draft`)

### Forschungsfundament & Kernmathematik
- **Speculative Decoding (`arXiv:2211.17192`, Leviathan et al., ICML 2023; `arXiv:2302.01318`, Chen et al. 2023):** Akzeptiert Draft-Token $x_k$ mit Wahrscheinlichkeit $\min(1, p(x_k)/q(x_k))$ und zieht bei Ablehnung aus $\operatorname{norm}(\max(0, p - q))$ neu, was eine bitexakte Erhaltung der Zielverteilung bei erwarteter Anzahl akzeptierter Token $E[A(L)] = 1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} \alpha_j$ garantiert.
- **Multi-Token Prediction (`arXiv:2404.19737`, Gloeckle et al., ICML 2024; `arXiv:2412.19437`, DeepSeek-V3):** DeepSeek-V3 verkettet sequenzielle MTP-Module $h^{(k)} = \operatorname{MTP}_k(\operatorname{RMSNorm}(h^{(k-1)}), \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k})))$, die sich `embed_tokens` und `lm_head` sowohl für den Trainings-Hilfsverlust als auch für Multi-Token-Drafting teilen.
- **DFlash (`arXiv:2602.06036`, Chen, Liang & Liu, UCSD 2026):** Ersetzt sequenzielles autoregressives Drafting durch einen leichtgewichtigen, nicht-kausalen 1-Pass-Block-Diffusions-Drafter, der über **Target Multi-Layer KV Injection** konditioniert wird (`drafter_forward_passes == 1`).
- **DSpark (`arXiv:2607.05147`, Cheng, Yu, Shao et al., PKU / DeepSeek-AI 2026):** Koppelt einen kompakten semi-autoregressiven Gated-RNN-Drafter mit einem **kalibrierten Akzeptanz-Konfidenzkopf** sowie einem **hardwarebewussten Scheduler**, der die optimale Verifikationslänge $L^\star = \arg\max_L \frac{E[A(L)]}{T_{\text{draft}}(L) + T_{\text{ver}}(L)}$ bestimmt.
- **NAVER AI Lab DLoop (`arXiv:2610.07659`, Gu, Heo, Jun, Kang, Lee, Yun & Han, Okt. 2026):** Eliminiert redundante Zielmodell-Verifikationen bei hoher Akzeptanzrate des Draft-Modells durch das **Verketten mehrerer aufeinanderfolgender unverifizierter Drafting-Stufen** über den eigenen finalen Hidden-State $\tilde{h}$ des Drafters, sobald die Stufenkonfidenz $c_s \ge \tau$ erfüllt, gepaart mit zusatzparameterfreiem **Loop-Aware-Training** über unverifizierte Self-Hidden-Rollouts (5%–41% verlustfreie Beschleunigung über EAGLE-3, DFlash, Domino, DSpark und MTP hinweg).

### Objekt-für-Objekt-Aufschlüsselung (`crates/synop-nn/src/speculative_draft.rs`)

| # | Objekt | Art | Exakter Modulpfad |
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
- **Varianten:** `MtpChain`, `DFlashBlockDiffusion`, `DSparkConfidence`. Wird innerhalb von `FrontierSpeculativeBridge::strategy_descriptor` auf L5-`SpecDraftStrategy` abgebildet.

#### 34. `DraftContext` (`synop_nn::DraftContext`)
- **Felder:** `last_hidden: DenseTensor` (`[B, D]`), `anchor_tokens: Vec<u32>` (`[B]`), `target_layer_contexts: Vec<DenseTensor>` (`[L_sel][B, S_ctx, D]` für mehrschichtige Kontextinjektion bei DFlash/EAGLE-3).

#### 35. `DraftProposal` (`synop_nn::DraftProposal`)
- **Felder:** `kind: DrafterKind`, `draft_tokens: Vec<Vec<u32>>`, `draft_probs: Vec<Vec<f32>>`, `step_confidences: Vec<Vec<f32>>`, `drafter_forward_passes: usize`, `draft_logits: Option<DenseTensor>` (`[B, K, V]`) sowie `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$, ermöglicht parameterfreie DLoop-Stufenverkettung).

#### 36. `VerificationLengthScheduler` (`synop_nn::VerificationLengthScheduler`)
- **Trait-Methoden:** `scheduler_name()`, `min_draft_len()`, `max_draft_len()`, `should_stop_drafting(step_confidences)`, `choose_verify_length(step_confidences)`. Objektsicherheit zur Kompilierzeit geprüft über `const _: Option<&dyn VerificationLengthScheduler> = None`.

#### 37. `StaticVerificationScheduler` (`synop_nn::StaticVerificationScheduler`)
- **Felder & Verhalten:** Feste `draft_len: usize`; stoppt das Drafting bei `draft_len.max(1)` und verifiziert `step_confidences.len().min(draft_len).max(1)`.

#### 38. `HardwareAwareConfidenceScheduler` (`synop_nn::HardwareAwareConfidenceScheduler`)
- **Felder (Standard):** `min_len = 1`, `max_len = 16`, `target_base_latency = 1.0`, `target_per_token_latency = 0.04`, `draft_per_token_latency = 0.06`, `survival_stop_threshold = 0.25`.
- **Mathematische Invariante:** Beendet das Drafting, sobald die kumulative Überlebenswahrscheinlichkeit $\prod_j c_j < \tau_{\text{stop}}$ fällt (`should_stop_drafting`), und wählt exakt die durchsatzmaximierende Verifikationslänge:
  $$L^\star = \arg\max_{L \in [L_{\min}, L_{\max}]} \frac{1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} c_j}{t_0 + (t_{\text{ver}} + t_{\text{draft}}) L}$$

#### 39. `SpeculativeDrafter` (`synop_nn::SpeculativeDrafter`)
- **Trait-Methoden:** `drafter_name()`, `drafter_kind()`, `vocab_size()`, `d_model()`, `max_draft_tokens()`, `propose_draft(ctx, draft_ctx, scheduler, prefix, overlay) -> ComputeResult<DraftProposal>`. Objektsicherheit wird zur Kompilierzeit erzwungen.

#### 40. `MtpDepthHead` (`synop_nn::MtpDepthHead`)
- **Felder & Forward:** `norm_hidden: RmsNorm`, `norm_embed: RmsNorm`, `fuse_proj: Linear` (`2D -> D`), `refine_proj: Linear` (`D -> D`). `step()` berechnet `cat = concat_last_dim_2d_fwd(RMSNorm(h_prev), RMSNorm(tok_emb))`, `fused = fuse_proj(cat)` und liefert `fused + refine_proj(SiLU(fused))` zurück.

#### 41. `MtpModuleChain` (`synop_nn::MtpModuleChain`)
- **Felder:** `d_model`, `vocab_size`, `depth`, `loss_weight`, `shared_embed: Embedding`, `shared_lm_head: Linear`, `heads: Vec<MtpDepthHead>`.
- **Methoden:** `compute_mtp_training_loss` wertet die DeepSeek-V3-Hilfs-Kreuzentropie über alle `depth`-Vorhersagehorizonte aus (gewichtet mit `loss_weight`) und gibt `(weighted_mean_ce, per_depth_ce)` zurück. Implementiert `SpeculativeDrafter` mit GPU-`dlm_token_confidence_fwd`-Argmax-Decoding, vorzeitigem Abbruch über `scheduler` und `final_hidden = Some(h_cur)`.

#### 42. `DFlashBlockDiffusionDrafter` (`synop_nn::DFlashBlockDiffusionDrafter`)
- **Felder:** `d_model`, `vocab_size`, `block_len`, `num_injected_layers`, `mask_slot_emb: DenseTensor` (`[block_len, D]`), `kv_inject_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `ffn_up`, `ffn_down`, `lm_head`, `norm`.
- **Ausführungsinvariante:** Mittelt bis zu `num_injected_layers` Tensoren aus `draft_ctx.target_layer_contexts` durch `kv_inject_proj`, konstruiert parallele maskierte Queries `anchor_hidden[:, None, :] + mask_slot_emb[:K, :]` und führt **einen einzigen** Schicht-1-Durchlauf von `block_diffusion_attn_fwd(..., BlockDiffMaskTag::Bidirectional, ...)` über das konkatenierte `[k_tgt; k_blk]` / `[v_tgt; v_blk]` aus (`drafter_forward_passes == 1`), kürzt über `scheduler.choose_verify_length` und exportiert `final_hidden` aus dem letzten behaltenen Slot.

#### 43. `DSparkConfidenceDrafter` (`synop_nn::DSparkConfidenceDrafter`)
- **Felder:** `d_model`, `low_rank`, `vocab_size`, `max_steps`, `embed`, `init_proj`, `emb_down`, `gate_proj`, `cand_proj`, `out_up`, `lm_head`, `confidence_head` (`low_rank -> 1`), `confidence_bias` (Standard `0.5`, Builder `with_confidence_bias`).
- **Rekurrenz:** Pflegt einen kompakten Niedrigrang-Zustand $s_k \in \mathbb{R}^r$ über $g_k = \sigma(W_g[s_{k-1}; e_k])$, $\tilde{s}_k = \operatorname{SiLU}(W_u[s_{k-1}; e_k])$, $s_k = (1 - g_k)s_{k-1} + g_k \tilde{s}_k$; prognostiziert die kalibrierte Konfidenz $c_k = \sigma(w_c^\top s_k + b_c)$ und das nächste Token über `out_up -> lm_head`; prüft in jedem Schritt `scheduler.should_stop_drafting`; exportiert `final_hidden = last_h_up`.

#### 44. `DLoopConfidenceMetric` (`synop_nn::DLoopConfidenceMetric`)
- **Varianten:**
  - `SumLogProb` *(Standard)*: $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$.
  - `MeanLogProb`: $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$.
  - `ProductProb`: $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$.

#### 45. `dloop_stage_confidence` (`synop_nn::dloop_stage_confidence`)
- Wertet `DLoopConfidenceMetric` für numerische Stabilität in `f64`-Präzision aus und weist leere Slices, NaN/Inf sowie negative Wahrscheinlichkeiten ab.

#### 46. `DLoopConfig` (`synop_nn::DLoopConfig`)
- **Felder (Standard):** `max_draft_loops = 4`, `max_total_draft_tokens = 32`, `confidence_threshold = -0.5` ($\iff \prod q_i \ge e^{-0.5} \approx 0.6065$ unter `SumLogProb`), `metric = SumLogProb`, `loop_aware_stage_weights: Vec<f32>`. Methoden: `validate()`, `effective_stage_weights(num_stages)`.

#### 47. `DLoopStageRecord` (`synop_nn::DLoopStageRecord`)
- **Felder:** `stage_index`, `tokens_proposed`, `confidence_score` (synchronisiertes Batch-Minimum), `continued_loop: bool`.

#### 48. `DLoopLoopedProposal` (`synop_nn::DLoopLoopedProposal`)
- **Felder:** `proposal: DraftProposal`, `stages: Vec<DLoopStageRecord>`, `stages_executed: usize`, `saved_target_verifies: usize` (`stages_executed.saturating_sub(1)`), `stopped_by_confidence_gate: bool`.

#### 49. `DLoopLoopAwareLossReport` (`synop_nn::DLoopLoopAwareLossReport`)
- **Felder:** `per_stage_ce_loss: Vec<f32>`, `weighted_total_loss: f32`, `per_stage_mean_confidence: Vec<f32>`, `stages_trained: usize`.

#### 50. `compute_dloop_loop_aware_loss` (`synop_nn::compute_dloop_loop_aware_loss`)
- Berechnet `f64`-akkumulierte Log-Softmax-Kreuzentropie über unverifizierte mehrstufige Rollout-Logits `[B, K_s, V]` oder `[N_s, V]` und Ground-Truth-`stage_targets`:
  $$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$
  mit strikter Validierung gegen leere Eingaben, Ziel-IDs außerhalb des Vokabulars, nicht-endliche Logits oder ein Gesamtgewicht von Null.

#### 51. `DLoopSpeculativeDrafter<D: SpeculativeDrafter>` (`synop_nn::DLoopSpeculativeDrafter`)
- **Felder:** `pub inner: D`, `pub config: DLoopConfig` (null zusätzliche trainierbare Gewichte).
- **Methoden:**
  - `new(inner, config)`: validiert die Konfiguration und umschließt jeden beliebigen `SpeculativeDrafter`.
  - `propose_looped_draft`: verkettet bis zu `max_draft_loops` Stufen innerhalb des Limits `max_total_draft_tokens`, steuert die Fortsetzung über das Batch-Minimum `dloop_stage_confidence >= confidence_threshold` und speist `stage_prop.final_hidden` ($\tilde{h}$) samt den zuletzt entworfenen Token in die nächste Stufe ein, während die verifizierten `target_layer_contexts` ohne jeglichen Zielmodellaufruf erhalten bleiben.
  - `run_loop_aware_training_rollout`: führt bedingungslos `num_stages` verkettete unverifizierte Stufen aus (setzt den Drafter selbst erzeugten $\tilde{h}$ aus) und wertet `compute_dloop_loop_aware_loss` aus.
  - Implementiert `SpeculativeDrafter`, wodurch `DLoopSpeculativeDrafter<D>` direkt als Drop-in mit der Schicht-5-`FrontierSpeculativeBridge` kompatibel ist.

*(Hinweis zu Medusa und EAGLE/EAGLE-2/EAGLE-3: Auf Schicht 3 implementiert `speculative_draft.rs` die Drafter-Module `MTP`, `DFlash`, `DSpark` und `DLoop`, während Medusa-Multi-Head-Tree-Drafting und dynamische EAGLE-/EAGLE-2-/EAGLE-3-Draft-Bäume erstklassige Strategiedeskriptoren und Baumverifikationsverträge auf Schicht 5 in `synop-serve::exec::spec_and_lora` darstellen — dokumentiert in Abschnitt 8.3.)*

---

## 8. Schicht 5: Looped-Serving-Beschleunigung, rekurrente KV-Allokation & spekulative Brücke (`synop-serve`)

### 8.1 Hardwarebewusste Looped-Beschleunigungs-Engine (`crates/synop-serve/src/exec/cross_loop.rs`)

- **Papiere:**
  - **Continuous Depth Batching (CDB)** (*Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching*, Schwethelm, Rueckert & Kaissis, Aug. 2026, `arXiv:2608.09444`): Scheduling auf Schleifenschritt-Granularität eliminiert Batch-Blasen durch heterogene frühe ACT-Austritte.
  - **Parallel Loop Transformer (PLT)** (Wu et al. / ByteDance Seed, Okt. 2025, `arXiv:2510.24824`): Cross-Loop Parallelism führt heterogene Schleifenstufen in einem einzigen Durchlauf mit geteilten Gewichten zusammen.
  - **WaveFront Decoding (WFD)** (Ha & Kim, Sep. 2026, `arXiv:2609.23033`) & **LoopFold** (Song, Zeng, Hao et al., Okt. 2026, `arXiv:2610.35556`): Diagonales Wellenfront-Folding plant Paare $(t, k)$ entlang von Gegendiagonalen $t + k = d$ ein und reduziert sequenzielle HBM-Gewichtsdurchläufe von $T \cdot K$ auf $T + K - 1$ unter Wahrung strikter kausaler Token- und Schleifenabhängigkeiten.
  - **LoopCache** (*LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers*, Fu, Huang, Qiu et al., Nov. 2026, `arXiv:2611.24301`): Zyklische KV-Slot-Ausrichtung führt ausstehende `Draft`- und `Verify`-Token, die sich einen rekurrenten KV-Zyklus-Slot teilen, gemeinsam in einem HBM-Durchlauf aus und verhindert ein $R\times$-Anwachsen des KV-Verkehrs.
  - **CUDA-L2-Persistenz-Spezifikation**: Bestimmt die Dimensionierung der Hardware-L2-Residenz und die Sicherheitsreserve des persistierenden Bereichs ($\min(\text{max\_persisting}, 0.9 \cdot \text{L2})$).

| # | Objekt | Art | Exakter Modulpfad |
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
- **Felder:** `name`, `l2_bytes`, `max_persisting_l2_bytes`, `max_window_bytes`, `hbm_bandwidth_gbps`, `l2_bandwidth_gbps`.
- **Voreinstellungen & Methoden:** Eingebaute `const fn`-Profile: `h100_sxm()` (50 MiB L2 / 38 MiB persistierend / 3,350 GB/s HBM / 12 TB/s L2), `rtx_4090()` (72 / 54 MiB), `rtx_5090()` (96 / 72 MiB), `rtx_a6000_ada()` (96 / 72 MiB), `blackwell_b200()` (126 / 96 MiB / 8 TB/s HBM / 24 TB/s L2). Unterstützt zudem `custom(...)`, `from_hal_capabilities(&L2CacheCapabilities, ...)`, `validate()` sowie `safe_persisting_l2_budget() = min(max_persisting_l2_bytes, 90% * l2_bytes)`.

#### 53. `LoopedWorkingSetSpec`
- **Felder:** `core_layers`, `dense_params_per_core_layer`, `active_experts_per_loop`, `params_per_expert`, `bits_per_weight`, `supports_micro_loop`, `max_loops`.
- **Methoden:** `validate()`, überlaufsicheres `total_active_params() -> ServeResult<u128>`, `total_working_set_bytes()` und amortisiertes `single_layer_bytes()`.

#### 54. `LoopedExecutionStrategy`
- **Varianten:**
  - `L2PinnedWholeBlock { working_set_bytes, pin_window_bytes, hit_ratio }`: der gesamte quantisierte Kern passt in das sichere persistierende L2-Budget.
  - `L2PinnedMicroLoop { chunk_layers, chunk_bytes, pin_window_bytes, hit_ratio }`: 1–2-Schicht-Mikro-Loop-Chunks werden im L2 gepinnt (`MAX_MICRO_LOOP_CHUNK_LAYERS = 2`).
  - `HbmBoundCrossLoopAndSelfSpec { working_set_bytes, l2_overflow_ratio, recommended_draft_loops, recommended_verify_tokens }`: HBM-begrenzter Fallback mit Empfehlung `draft_loops = 1` und einer mit `l2_overflow_ratio` skalierten Verifikationsbreite `4` / `6` / `8`.

#### 55. `LoopedL2Plan`
- **Felder:** `strategy`, `total_core_working_set_bytes`, `single_layer_bytes`, `l2_fit_ratio`, `estimated_l2_hit_fraction`, `persisting_l2_request_bytes`.
- **Schichtübergreifende Brücke (`try_pin_buffer`):** Fragt live `ctx.device().l2_cache_capabilities()` ab, wendet `set_persisting_l2_cache_size` an, erstellt `L2AccessPolicyWindow::persisting` und liefert `Option<StreamL2PinGuard<'a>>` zurück (sauber `None` auf CPU oder bei HBM-begrenzten Plänen).

#### 56. `LoopedL2ResidencyPlanner`
- **Methode:** `plan(hw, ws) -> ServeResult<LoopedL2Plan>` löst die obige 3-stufige Strategiehierarchie deterministisch auf und berechnet `estimated_l2_hit_fraction = ((K - 1) / K) * hit_ratio`.

#### 57. `HaltDecision`
- **Varianten:** `Continue`, `HaltedByAct`, `HaltedByBudget`, `SkippedByEngram`.

#### 58. `CrossLoopTokenSlot`
- **Felder:** `slot_id`, `seq_id`, `token_pos`, `current_loop`, `min_loops`, `target_loops`, `cum_halt_prob`, `halted`, `engram_bypassed`.

#### 59. `CrossLoopWave`
- **Felder:** `active_slots`, `seq_ids`, `loop_indices`, `target_loops`, `distinct_loop_stages`, `hbm_weight_reads_without_cross_loop` (`= distinct_loop_stages`), `hbm_weight_reads_with_cross_loop` (`= 1`), `weight_reuse_factor`.

#### 60. `CrossLoopCompactionReport`
- **Felder:** `active_before`, `halted_by_act`, `halted_by_budget`, `skipped_by_engram`, `active_after`, `mean_effective_loops`, `hbm_read_reduction_fraction`.

#### 61. `CrossLoopSchedulerStats`
- **Felder:** Kumulative Zähler für `total_enqueued`, `active_slots`, `completed_slots`, `waves_executed`, `total_naive_hbm_weight_reads`, `total_actual_hbm_weight_reads`, `cumulative_weight_reuse_factor`, Aufschlüsselung der Haltegründe, `mean_effective_loops` sowie `token_loop_reduction_fraction`.

#### 62. `DynamicHaltingCompactor`
- **Felder & Methoden:** `halting_threshold`, `engram_skip_threshold` (beide validiert in `(0, 1]`). `should_engram_bypass(engram_confidence)` markiert hochkonfidente Engram-N-Gramm-Lookup-Treffer (`>= engram_skip_threshold`) zum Überspringen tiefer Schleifen (`target_loops = min_loops`). `evaluate_slot_step(slot, step_halt_prob)` inkrementiert `current_loop`, akkumuliert `cum_halt_prob` und liefert die exakte `HaltDecision` zurück. `compact_active_slot_ids(slots)` gibt zusammenhängende verbleibende Slot-IDs zurück.

#### 63. `CrossLoopBatchScheduler`
- **Methoden:** `new(halting_threshold, engram_skip_threshold)`, `enqueue_token`, `enqueue_token_at_loop` (unterstützt versetzte Aufnahme mitten in einer Schleife), `next_cross_loop_wave`, `step_wave_and_compact` (validiert, dass keine doppelten oder angehaltenen Slots vorkommen, führt alle Slots einen Schritt weiter und erfasst naive vs. vereinheitlichte HBM-Gewichtslesezugriffe), `take_completed_slots`, `active_slots`, `telemetry_summary`.

#### 64. `PendingDepthToken`
- **Felder:** `seq_id`, `token_pos`, `min_loops`, `target_loops`, `engram_confidence: Option<f32>`.

#### 65. `CdbStepReport`
- **Felder:** `wave: CrossLoopWave`, `compaction: CrossLoopCompactionReport`, `newly_completed`, `refilled_slot_ids`, `active_after_refill`, `waiting_remaining`, `step_slot_utilization`, `cumulative_slot_utilization_ratio`, `refills_performed_total`, `bubbles_avoided_total`.

#### 66. `CdbStats`
- **Felder:** `max_active_slots`, `total_loop_steps`, `active_slots`, `waiting_tokens`, `completed_tokens`, `slot_utilization_ratio`, `refills_performed`, `bubbles_avoided`, `total_naive_hbm_reads`, `total_actual_hbm_reads`, `cumulative_weight_reuse_factor`.

#### 67. `ContinuousDepthBatcher`
- **Kernmechanismus (`arXiv:2608.09444`):** Verwaltet aktive Slots fester Breite (`max_active_slots`) sowie eine FIFO-`waiting_queue`. `submit_token` nimmt Token bei freier Kapazität sofort auf (`Ok(true)`) oder reiht sie ein (`Ok(false)`). `step_cdb_wave(step_halt_probs)` führt eine GEMM-Welle mit geteilten Gewichten aus, verdichtet angehaltene Token heraus und **füllt freigewordene Slots sofort aus der `waiting_queue` bei `current_loop = 0` wieder auf**, sodass verbleibende Token bei `loop + 1` in der nächsten Welle gemeinsam mit frisch aufgenommenen Token ohne Blasen auf Iterationsebene ausgeführt werden. Stellt zudem `peek_next_wave`, `is_idle`, `active_slots` und `stats` bereit.

#### 68. `LoopFoldEntry`
- **Felder:** `token_idx: usize`, `loop_idx: usize` — atomare `(t, k)`-Ausführungszelle innerhalb einer diagonalen Wellenfront.

#### 69. `LoopFoldWave`
- **Felder:** `wave_step: usize`, `pairs: Vec<LoopFoldEntry>` — voneinander unabhängige `(t, k)`-Paare, die in einem einzigen GEMM-Durchlauf mit geteilten Gewichten ausgeführt werden.

#### 70. `LoopFoldSchedule`
- **Felder & Invariantenprüfung:** `total_tokens`, `num_loops`, `naive_sequential_stages` ($T \cdot K$), `folded_stages`, `stage_reduction_factor`, `waves`. `verify_causal_ordering()` beweist formal, dass jedes `(t, k)` genau einmal auftritt und sowohl Token-Kausalität $\text{wave}(t-1, k) < \text{wave}(t, k)$ als auch Schleifen-Kausalität $\text{wave}(t, k-1) < \text{wave}(t, k)$ erfüllt.

#### 71. `LoopFoldPlanner`
- **Methode:** `plan(num_tokens, num_loops, max_fold_width) -> ServeResult<LoopFoldSchedule>` partitioniert Zellen entlang von Gegendiagonalen $t + k = d \in [0, T + K - 2]$ (bei gesetztem `max_fold_width` in Chunks aufgeteilt) und reduziert sequenzielle Gewichtsdurchläufe selbst bei Batch-Größe 1 von $T \cdot K$ auf $T + K - 1$. Wird live in `Dory2Llm::forward_loop_folded_prefill` ausgeführt.

#### 72. `LoopCacheTokenRole`
- **Varianten:** `Draft { seq_id, token_pos, loop_idx }` und `Verify { seq_id, token_pos, loop_idx }` mit `const fn`-Zugriffsmethoden (`seq_id`, `token_pos`, `loop_idx`, `is_draft`, `is_verify`).

#### 73. `LoopCacheAlignedBatch`
- **Felder:** `cycle_slot`, `draft_items`, `verify_items`, `total_tokens`, `shared_hbm_reads` (`= 1`), `saved_passes` (Anzahl zusammengeführter unterschiedlicher `(role, loop_idx)`-Durchläufe minus 1).

#### 74. `LoopCacheCycleBatcher`
- **Kernmechanismus (`arXiv:2611.24301`):** Erzeugt über `new(cycle_period)` oder `from_recurrent_kv_mode(mode, max_loops)` (`cycle_period = 1` für `LastLoop`, `K` für `PerLoop`). `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period`. `push` / `push_all` reihen ausstehende `Draft`- und `Verify`-Token ein; `build_aligned_batches` und `drain_aligned_batches` gruppieren sie deterministisch nach `cycle_slot` (über `BTreeMap`) zu gemeinsam ausgeführten `LoopCacheAlignedBatch`-Wellen, die einen einzigen HBM-Gewichts- und KV-Zyklus-Lesezugriff teilen.

#### 75. `LoopedRooflineInput`
- **Felder:** `hw: GpuL2HardwareProfile`, `ws: LoopedWorkingSetSpec`, `batch_size`, `mean_effective_loops`, `self_spec_draft_loops`, `self_spec_verify_len`, `self_spec_expected_accepted`, `latent_cot_token_reduction` ($\in [0, 1)$, z. B. `0.44` für die um 44% kürzere CoT von Dory 2.0).

#### 76. `LoopedRooflineReport`
- **Felder:** `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps`, `time_to_solution_speedup`, `l2_plan: LoopedL2Plan`.

#### 77. `LoopedTpsRooflineEstimator`
- **Methode:** `estimate(&LoopedRooflineInput) -> ServeResult<LoopedRooflineReport>`. Modelliert den kalten HBM-Abruf in Schleife 1 sowie die über L2-`hit_ratio` aufgeteilten Wiederholungsschleifen $2 \dots K$, selbstspekulative Draft-+Verify-Amortisation ($1 + E[A]$ Token pro Zyklus), Cross-Loop-Batch-Amortisation (`batch_size`), HBM-+L2-Bandbreitenzeit $t_{\text{tok}} = \frac{B_{\text{HBM}}}{\text{BW}_{\text{HBM}}} + \frac{B_{\text{L2}}}{\text{BW}_{\text{L2}}}$ sowie latente CoT-Kompression ($\text{TTS Speedup} = \frac{\text{Decode TPS Speedup}}{1 - r_{\text{CoT}}}$).

---

### 8.2 Rekurrente KV-Allokation & atomarer Rollback (`crates/synop-serve/src/{exec/composable_kv, core/kv}/`)

| # | Objekt | Art | Exakter Modulpfad |
| :-: | :--- | :--- | :--- |
| 78 | `RecurrentKvCacheMode` | `enum` | `crates/synop-serve/src/exec/composable_kv/spec.rs` |
| 79 | `ComposableKvCache::rewind_layer_sequence` | `fn` | `crates/synop-serve/src/exec/composable_kv/cache.rs` |
| 80 | `KvRewindReceipt` | `struct` (32B POD) | `crates/synop-serve/src/core/kv/types.rs` |
| 81 | `KvCacheManager::rewind_sequence_pages` | `fn` | `crates/synop-serve/src/core/kv/manager.rs` |

#### 78. `RecurrentKvCacheMode` (`synop_serve::RecurrentKvCacheMode`)
- **Varianten:**
  - `PerLoop` *(Standard)*: allokiert unabhängige KV-Slots je rekurrenter Schleife (`effective_loop_slots(K) = K.max(1)` — $O(K)$ VRAM).
  - `LastLoop`: flache Dory-2.0-KV-Richtlinie — teilt einen einzigen KV-Slot pro rekurrenter Attention-Schicht über alle $K$ Durchläufe (`effective_loop_slots(K) = 1` — $O(1)$ VRAM).
- **Methoden:** `from_str_name`, `as_str`, `effective_loop_slots`. Parametrisiert direkt `LoopCacheCycleBatcher::from_recurrent_kv_mode` und `Dory2Llm`.

#### 79. `ComposableKvCache::rewind_layer_sequence`
- **Signatur:** `rewind_layer_sequence(&mut self, ctx, seq_id, layer_idx, new_len) -> ServeResult<()>`.
- **Invariante:** Spult **ausschließlich** `layer_idx` über Paged-, Linear/Flash-, AttentionSink- und DuoAttention-Layouts auf `new_len` zurück, ohne andere Schichten oder `seen_len` zu berühren, und gibt zurückgewonnene Paged-Blöcke sauber an `paged_pools[layer_idx].free_blocks` zurück. Ermöglicht das Überschreiben von Zwischeniterationen im `LastLoop`-Modus von `Dory2Llm`.

#### 80. `KvRewindReceipt` (`synop_serve::KvRewindReceipt`)
- **Layout:** Exaktes 32-Byte-`#[repr(C)]`-POD (`seq_id_raw`, `reclaimed_bytes`, `previous_token_len`, `committed_token_len`, `reclaimed_immediately_pages`, `deferred_pinned_pages`). Meldet sofortige vs. durch DMA-Pinning verzögerte Seitenfreigabe bei spekulativer Ablehnung.

#### 81. `KvCacheManager::rewind_sequence_pages`
- **Signatur:** `rewind_sequence_pages(&self, seq_id: SeqId, target_token_len: u32) -> ServeResult<KvRewindReceipt>`.
- **Invariante:** Kürzt abgelehnte spekulative Token-Seiten atomar unter Berücksichtigung aktiver `PageLeaseGuard`-DMA-Pins über `KvBlockTable::truncate_to_tokens`.

---

### 8.3 Koordinator für spekulatives Serving, Medusa-/EAGLE-Strategien & L3-zu-L5-Brücke (`crates/synop-serve/src/{exec/spec_and_lora.rs, speculative_bridge.rs}`)

- **Papiere:** Speculative Decoding (`arXiv:2211.17192`, `arXiv:2302.01318`), Medusa (`arXiv:2401.10774`), EAGLE (`arXiv:2401.15077`), EAGLE-2 (`arXiv:2406.16858`), EAGLE-3 (`arXiv:2503.01840`), MTP (`arXiv:2404.19737`, `arXiv:2412.19437`), DFlash (`arXiv:2602.06036`), DSpark (`arXiv:2607.05147`), TiDAR (`arXiv:2511.08923`), Dory 2.0 `SelfLoopDraft` und NAVER DLoop (`arXiv:2610.07659`).

| # | Objekt | Art | Exakter Modulpfad |
| :-: | :--- | :--- | :--- |
| 82 | `SpecDraftStrategy` | `enum` (10 Varianten) | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 83 | `SpecTreeCandidate` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 84 | `SpecVerifyOutcome` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 85 | `SpeculativeDecodeCoordinator` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 86 | `FrontierSpeculativeBridge` | `struct` | `crates/synop-serve/src/speculative_bridge.rs` |

#### 82. `SpecDraftStrategy` (`synop_serve::SpecDraftStrategy`)
- **Alle 10 validierten Varianten:**
  1. `DraftModel { draft_role, max_draft_tokens }` — Leviathan/Chen-Hilfs-Draft-Modell.
  2. `MedusaHeads { num_heads, top_k_per_head, max_tree_nodes }` — Medusa-Multi-Head-Tree-Attention (`arXiv:2401.10774`).
  3. `EagleTree { draft_role, tree_depth, top_k_branch, max_tree_nodes }` — EAGLE / EAGLE-2 / EAGLE-3 (`arXiv:2401.15077`, `2406.16858`, `2503.01840`) Merkmalsebenen- & dynamische Draft-Bäume.
  4. `PromptNgram { min_ngram, max_ngram, max_draft_tokens }` — Prompt-Lookup-N-Gramm-Spekulation.
  5. `MtpChain { depth }` — DeepSeek-V3- / Gloeckle-MTP-Kette.
  6. `DFlashBlockDiffusion { block_len, injected_layers }` — nicht-kausale 1-Pass-DFlash-Block-Diffusion.
  7. `DSparkConfidence { min_draft_tokens, max_draft_tokens }` — kalibriertes DSpark-Konfidenz-Scheduling.
  8. `TiDarSelfDraft { draft_block_len }` — dualer 1-Pass-TiDAR aus AR-Verifikation + Diffusions-Drafting.
  9. `SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }` — Looped-Selbstspekulation mit einem einzigen Checkpoint (`1 <= draft_loops < target_loops`).
  10. `DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }` — konfidenzgesteuertes NAVER-DLoop-Looping (`-500` Millinats $= -0.5$ Nats `SumLogProb`).
- **Methoden:** `validate()`, `max_candidate_nodes()`.

#### 83. `SpecTreeCandidate` (`synop_serve::SpecTreeCandidate`)
- **Felder:** `req_id`, `seq_id`, `token_ids`, `parent_indices: Vec<i16>` (beliebige Baumtopologie für Medusa/EAGLE-2 oder lineare Kette `-1, 0, 1, ...`), `depths: Vec<u8>`, `draft_probs`, `kv_len_before_draft`, `state_snapshot: Option<StateSnapshotToken>` (für atomaren SSM-/GDP-CoW-Rollback). Methoden: `validate()`, `is_linear_chain()`.

#### 84. `SpecVerifyOutcome` (`synop_serve::SpecVerifyOutcome`)
- **Felder & Methoden:** `req_id`, `seq_id`, `accepted_tokens`, `bonus_token`, `proposed_count`, `accepted_count`, `rejected_count`, `new_logical_kv_len`, `kv_rewind_receipt: KvRewindReceipt`, `state_rolled_back: bool`; Hilfsmethoden `total_committed_tokens()` und `acceptance_ratio()`.

#### 85. `SpeculativeDecodeCoordinator` (`synop_serve::SpeculativeDecodeCoordinator`)
- **Felder:** `strategy`, `target_role`, `model: Arc<dyn ModelExecutor>`, `kv_manager: Arc<KvCacheManager>`, `state_pool: Option<Arc<PagedStatePool>>`, `sampler: Arc<StatelessTokenSampler>`, `telemetry`, `max_batch_candidates`.
- **Methoden:** `propose_draft_chain` führt echte Forward-Läufe der Draft-Rolle aus (mit optionaler LoRA-`AdapterId`); `verify_and_commit_candidate` führt einen gebatchten Zielmodell-Forward `[k+1, vocab]` aus, wendet verlustfreies L0-`Philox4x32`-Rejection-Sampling (`verify_speculative_draft_batch`) an, spult KV-Seiten über `kv_manager.rewind_sequence_pages` atomar zurück und setzt rekurrente `PagedStatePool`-CoW-Snapshots zurück, sobald `rejected_count > 0` gilt.

#### 86. `FrontierSpeculativeBridge` (`synop_serve::FrontierSpeculativeBridge`)
- **Felder:** `pub drafter: Arc<dyn SpeculativeDrafter>`, `pub scheduler: Arc<dyn VerificationLengthScheduler>`.
- **Methoden:** `strategy_descriptor()` bildet L3-`DrafterKind` auf L5-`SpecDraftStrategy` ab; `draft_candidates` / `draft_candidates_with_overlay` führt den L3-Drafter (einschließlich `DLoopSpeculativeDrafter<D>`) mit Live-`ParamOverlay`-LoRA-Gewichten aus, kürzt auf `scheduler.choose_verify_length`, validiert jeden `SpecTreeCandidate` und liefert `(candidates, proposal, verify_len)` zurück.

---

## 9. Schicht 6: Elastische Tiefendestillation (`synop-framework::distill`)

### Forschungsfundament & Kernmathematik
- **Knowledge Distillation (`arXiv:1503.02531`, Hinton, Vinyals & Dean 2015):** Temperaturskalierte Soft-Target-Destillation mit $T^2$-Verlustskalierung erhält die Größenordnung der Logit-Gradienten ($\partial (T^2 D) / \partial z_S = T \cdot \partial D / \partial u_S$).
- **NVIDIA Dory 2.0 Depth Distillation (`https://research.nvidia.com/labs/nemotron/dory2.0/`):** Trainiert tiefere Schleifen darauf, flachere Schleifen auf einem einzigen gewichtsgekoppelten Checkpoint zu überwachen, hebt die 1-Loop-Baseline-Genauigkeit (38.5 -> 43.3) an und schärft die Verteilungsausrichtung zwischen flachen und tiefen Schleifen für selbstspekulatives Decoding (`loop_draft`).
- **Exakte spekulative Akzeptanzidentität (`arXiv:2211.17192`):** Die theoretische 1-Token-Selbstspekulations-Akzeptanzwahrscheinlichkeit eines flacheren Schleifen-Students $p_S^{(1)}$, verifiziert durch einen tieferen Schleifen-Teacher $p_T^{(1)}$, entspricht exakt der Total-Variation-Überlappung:
  $$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

### Objekt-für-Objekt-Aufschlüsselung (`crates/synop-framework/src/distill/`)

| # | Objekt | Art | Exakter Modulpfad |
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
- **Varianten:** `ForwardKl` (modenabdeckend $\mathrm{KL}(p_T \| p_S)$), `ReverseKl` (modensuchend $\mathrm{KL}(p_S \| p_T)$), `GeneralizedJsd { beta }` ($\beta \in (0, 1)$, symmetrische JSD bei $\beta = 0.5$), `SkewKl { alpha }` ($\alpha \in [0, 1)$, $\mathrm{KL}(p_S \| \alpha p_S + (1-\alpha)p_T)$).

#### 88. `DepthDistillationMode` (`synop_framework::distill::DepthDistillationMode`)
- **Varianten:** `Ladder` *(Standard)* paart $(k, k + 1)$ für $k \in 1..K_{\max}$; `TopTeacher` paart $(k, K_{\max})$ für alle flacheren Tiefen.

#### 89. `DepthDistillationConfig` (`synop_framework::distill::DepthDistillationConfig`)
- **Felder (Standard):** `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = ForwardKl`, `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`. Fluente Builder (`with_max_loops`, `with_temperature`, `with_mode`, `with_divergence`, `with_kl_weight`, `with_ce_weight`, `with_anchor_kl_weight`) und strikte `validate()`-Prüfung auf `max_loops >= 2`, `temperature > 0`, nicht-negative Gewichte sowie Definitionsbereiche der Divergenzen.

#### 90. `DepthDistillationStepOutput` (`synop_framework::distill::DepthDistillationStepOutput`)
- **Felder:** `student_depth`, `teacher_depth`, `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `teacher_student_top1_match: bool`, `self_spec_accept_prob: f64`, `d_student_logits: Vec<f64>`.

#### 91. `DepthDistillationBatchReport` (`synop_framework::distill::DepthDistillationBatchReport`)
- **Felder:** `step`, `pair_outputs` (`len == max_loops - 1`), `anchor_kl_loss`, `anchor_ce_loss`, `mean_pair_loss`, `total_loss`, `per_depth_grads: Vec<Vec<f64>>` (`[max_loops][vocab_size]`, mit Stop-Gradient auf Teacher-Tiefen und Anker-+CE-Gradient auf Tiefe `max_loops`), `mean_self_spec_accept_prob`, `top1_match_rate`, `metrics: MetricMap`.

#### 92. `depth_ladder_schedule` (`synop_framework::distill::depth_ladder_schedule`)
- Reiner Zeitplangenerator, der `[(1, 2), ..., (K-1, K)]` für `Ladder` oder `[(1, K), ..., (K-1, K)]` für `TopTeacher` (`K >= 2`) liefert.

#### 93. `depth_distillation_step` (`synop_framework::distill::depth_distillation_step`)
- Wertet die exakte `f64`-Zielfunktion aus:
  $$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 D\!\left(p_T^{(T)}, p_S^{(T)}\right) + w_{\text{ce}}\left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  zusammen mit exakten geschlossenen analytischen Gradienten `d_student_logits` für alle 4 `OpdDivergenceKind`-Familien sowie exakter `self_spec_accept_prob`.

#### 94. `DepthDistillationTrainer` (`synop_framework::distill::DepthDistillationTrainer`)
- **Zustandsbehafteter Nicht-RL-Trainer (Modul `distill::`, isoliert von `rl::`):** Verfolgt `total_steps`, laufende `per_depth_mean_kl()`, `per_depth_mean_accept_prob()`, `last_total_loss()` sowie Lebenszyklus-Callbacks (`with_callback`, emittiert `TrainEvent::StepEnd`). `step_multi_depth` akzeptiert `&[&[f64]]`-Tiefen-Logits über `1..=max_loops`, optionale `anchor_top_logits` und optionales `target_token`, wendet Stop-Gradient-Semantik auf Teacher an und verankert die tiefste Schleife gegen Policy-Drift.

---

## 10. Externe `SynOP-Serve`-Modell-Engines (`INV-5`-Isolation)

Modellspezifische Checkpoints, HuggingFace-Konfigurationsparser und konkrete Serving-Graphen liegen ausschließlich außerhalb von `SynOP/crates/` in `SynOP-Serve/src/models/` und konsumieren die Schichten 0–5 strikt über öffentliche, modellagnostische Verträge.

### 10.1 NVIDIA Nemotron Dory 2.0 (`SynOP-Serve/src/models/dory2.rs`)

- **Referenz:** NVIDIA Nemotron Labs Dory 2.0 (`https://research.nvidia.com/labs/nemotron/dory2.0/`) + DeltaProduct (`arXiv:2502.10297`) + LoopFold (`arXiv:2610.35556`).
- **Offizielles 4B-Layout:** 52 flache Schichten = **14 Eingabe** + **24 geteilte rekurrente** ($k \in 1..4$) + **14 Ausgabe** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`, `max_position_embeddings = 262,144`, GQA `Hq = 24 / Hkv = 8 / D = 128` standardmäßig NoPE, GDP `Hk = 8 / Hv = 96 / Dk = 64 / Dv = 32 / conv_k = 4 / n_h = 3 / allow_neg_eigval = true`).

| # | Objekt | Art | Exakter Dateipfad |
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

- **95. `Dory2LayerKind`**: Eigenständiger Diskriminator für Residual-Blöcke: `LinearAttention` (`"linear_attention"`, `'G'`), `FullAttention` (`"full_attention"`, `'*'`), `Mlp` (`"mlp"`, `'-'`).
- **96. `Dory2Config`**: Vollständige Spezifikation von Geometrie, GDP, GQA, `cond_dim` und `recurrent_kv_cache_mode`; Konstruktoren `dory2_4b_official`, `tiny_preset`, `from_universal` sowie `gdp_{q,k,v,z,conv}_dim()` und `validate()`.
- **97. `Dory2LoopConditioner`**: Sinusförmiges 2-Schicht-SiLU-MLP (`fc1`, `fc2`) auf `(progress = (k+1)/K, budget = K/K_max)`, das `c_i: [1, cond_dim]` ausgibt. `new_zero_grafted` setzt `fc2 = 0`, sodass `c_i = 0` AdaLN bei der Graft-Initialisierung identisch auf einfaches RMSNorm reduziert.
- **98. `Dory2AdaLn`**: Bildet `c_i` -> `(scale, shift)` (`mod_proj`) ab und ruft L1 `synop_compute::adaln_rmsnorm` auf. Bietet sowohl `forward` als auch `forward_batched` (zeilenweise Konditionierung über gefaltete diagonale Wellenfronten).
- **99. `Dory2LoopSeam`**: Aktiv für `loop_idx >= 1`; normalisiert den Prelude-Zustand `e_init` über `input_adaln` und mischt ihn mittels Sigmoid-Gate $g = \sigma(W_s h + W_c c_i + b_c)$ mit `h` (`forward` und `forward_batched`).
- **100. `Dory2StateUpdate`**: Schleifenausgangsnaht, die L1 `synop_compute::adaptive_delta_state_update(h_prev, h_proposal, gate_proj(x_input), base_alpha_raw)` aufruft.
- **101. `Dory2GatedDeltaProductLayer`**: Projiziert Q/K/V/Z/A/B, führt L1 `causal_conv1d_silu` aus, berechnet L1 `gated_deltaproduct_recurrence` (In-Place-Zustand `[B, H_v, D_k, D_v]`), wendet L1 `rmsnorm_gated` an und projiziert `out_proj`. Unterstützt quantisiertes `LinearWeight`.
- **102. `Dory2FullAttentionLayer`**: NoPE-/RoPE-GQA-Projektionen (`project_qkv`), die zu 100% über L5 `ComposableKvCache` (Trifecta-Layouts + Codecs) ausgeführt werden.
- **103. `Dory2Relu2MlpLayer`**: Eigenständiges Squared-ReLU-MLP: `down_proj(relu(up_proj(x))^2)`.
- **104. `Dory2Llm`**: Vollständige `LlmModel`-Implementierung mit `Dory2SlotLayout` (`PerLoop` $O(K)$ vs. `LastLoop` $O(1)$ samt `rewind_layer_sequence` + Wiederherstellung von Vor-Schritt-GDP-Snapshots), `set_recurrent_kv_cache_mode_direct`, `working_set_spec`, `plan_l2_residency`, `try_pin_core_layer_l2` (`StreamL2PinGuard`), `estimate_roofline_tps`, `forward_loop_folded_prefill` (Live-Ausführung kausaler Wellenfronten via `LoopFoldPlanner`), `set_loop_budget`, `to_safetensors_map` sowie quantisiertem Laden (`from_weights_with_mode`).

---

### 10.2 Shanghai AI Lab Intern-S2-Mobius (`SynOP-Serve/src/models/mobius_decoupled.rs`)

- **Referenz:** *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (`arXiv:2608.14290`).

| # | Objekt | Art | Exakter Dateipfad |
| :-: | :--- | :--- | :--- |
| 105 | `MobiusDecoupledLlmConfig` | `struct` | `SynOP-Serve/src/models/mobius_decoupled.rs` |
| 106 | `MobiusDecoupledLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/mobius_decoupled.rs` |

- **105. `MobiusDecoupledLlmConfig`**: HuggingFace-Parser (`from_universal`) und Voreinstellungen (`tiny_preset` für `intern_s2_mobius` und `mobius_v0`) für `num_reasoners`, `num_memory_experts`, `memory_top_k`, `num_blocks`, `min_loops`, `max_loops`, `carrier_capacity`, RoPE und QK-Norm-Invarianten.
- **106. `MobiusDecoupledLlm`**: Bindet **einen einzigen globalen `Arc<SharedMemoryFfnPool>`** über alle `num_blocks` `MobiusDecoupledBlock`-Instanzen und alle $M$ Reasoner hinweg (Pool-Bytes werden in `LlmModelSpec::weight_bytes` nur einmal gezählt). Bietet `working_set_spec`, `plan_l2_residency`, `try_pin_shared_memory_l2` (pinnt den geteilten FFN-Wissensbereich während `forward_reasoning_trace` automatisch, sobald L0-CUDA-L2-Pinning unterstützt wird), `last_expert_routing_history`, `set_loop_budget` und `loop_telemetry`.

---

### 10.3 Looped- / Rekursiv-Tiefen-Decoder (`SynOP-Serve/src/models/looped_decoder.rs`)

- **Referenzen:** Universal Transformers (`arXiv:1807.03819`), ACT (`arXiv:1603.08983`), Huginn (`arXiv:2502.05171`), Ouro (`arXiv:2510.25741`).

| # | Objekt | Art | Exakter Dateipfad |
| :-: | :--- | :--- | :--- |
| 107 | `LoopInjectionKind` | `enum` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 108 | `LoopedDecoderConfig` | `struct` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 109 | `tiny_preset` | `fn` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 110 | `LoopedDecoderLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/looped_decoder.rs` |

- **107. `LoopInjectionKind`**: `Additive` (`h + e_init`, Inkling Mini / UT), `Gated` (`g * e_init + (1 - g) * h`, Ouro / Recursive Transformer), `ConcatAdapter` (`adapter(cat([h, e_init]))`, Huginn-0125 / Huginn Raven).
- **108. `LoopedDecoderConfig`**: Konfiguriert `n_prelude`, `n_core`, `n_coda`, `min_loops`, `max_loops`, `injection_kind`, `halting_threshold`, partielles RoPE, Sliding Window und Softcap; berechnet flache schleifenindizierte KV-Indizes (`total_kv_layers`, `core_kv_layer_idx`, `coda_kv_layer_idx`).
- **109. `tiny_preset`**: Erzeugt kompakte deterministische Konfigurationen für alle 6 HuggingFace-`model_type`-Varianten (`inkling_mini`, `ouro`, `huginn`, `huginn_raven`, `looped_transformer`, `recursive_transformer`).
- **110. `LoopedDecoderLlm`**: `LlmModel`-Engine, die gewichtsgekoppelte `core_layers` über schleifenindizierte `ComposableKvCache`-Trifecta-Slots ausführt, frühe ACT-Austritte pro Token über `halting_proj` samt `LoopDepthTelemetry` unterstützt, DuoAttention-Kopfordnungen über gekoppelte Schleifen-Slots harmonisiert (`harmonize_duo_profile`) sowie FastKV-Token-Auswahl-Pruning (`FastKvTspConfig`) anwendet.

---

### 10.4 Diskrete & Dual-Loop-Diffusions-Adaptive Modelle (`SynOP-Serve/src/models/diffusion_adaptive.rs`)

- **Referenzen:** LLaDA (`arXiv:2502.09992`), Dream 7B (`arXiv:2508.15487`), Block Diffusion / BD3-LM (`arXiv:2503.09573`), TiDAR (`arXiv:2511.08923`), LoopMDM (`arXiv:2605.26106`), Don't Restart the Loop (`arXiv:2612.24815`).

| # | Objekt | Art | Exakter Dateipfad |
| :-: | :--- | :--- | :--- |
| 111 | `DiffusionAdaptiveVariant` | `enum` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 112 | `DiffusionAdaptiveConfig` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 113 | `token_confidences` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 114 | `token_confidences_ex` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 115 | `DualLoopDlmOutput` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 116 | `DiffusionAdaptiveLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/diffusion_adaptive.rs` |

- **111. `DiffusionAdaptiveVariant`**: Unterscheidet `LLaDA`, `LLaDAMoe`, `Dream`, `TiDAR`, `DiffusionGemma`, `HNet`, `TttLinear`, `Titans`, `LoopMdm` und `DLoopDlm`; stellt `from_model_type`, `uses_kv_cache`, `uses_recurrent_pool` und `is_dual_loop_dlm` bereit.
- **112. `DiffusionAdaptiveConfig`**: Einheitlicher Konfigurationsparser (`from_universal`, `norm_kind`, `act_kind`) für bidirektionale maskierte DLMs, TiDAR (`prefix_len`, `block_size`), DiffusionGemma (`ZeroCenteredRmsNorm`, `GeGLU`, `attn_logit_softcapping = 30.0`, `sqrt(H)`-Embedding-Skalierung), LLaDA-MoE (`num_experts`, `num_experts_per_tok`) und Dual-Loop-DLMs (`mask_token_id`, `num_inner_loops`).
- **113. `token_confidences`** & **114. `token_confidences_ex`**: Direkte Wrapper um L1 `synop_compute::dlm_token_confidence_fwd`, die entweder die Maximalwahrscheinlichkeits-Konfidenz pro Token oder das vollständige Tupel `(pred_ids, conf, margin, entropy)` für Rückwärts-Diffusionsschleifen zurückgeben.
- **115. `DualLoopDlmOutput`**: Strukturiertes Trajektorien-Ergebnis (`final_tokens`, `final_hidden`, `outer_step_confidences`, `outer_steps`, `inner_loops`) für doppelt iterative maskierte Diffusion.
- **116. `DiffusionAdaptiveLlm`**: Einheitliche `LlmModel`-Engine für bidirektionales LLaDA/Dream/LLaDA-MoE, `HybridPrefixBidirectional`-TiDAR, `BlockDiffusion`-DiffusionGemma (mit `ComposableKvCache`-Trifecta-Decode) sowie `DualLoopTransformer`-Backbones (`has_dual_loop_carry`, `forward_dual_loop_step`, `run_iterative_dlm_denoise`), die L3-`DualLoopStateCarry` horizontal über äußere Denoising-Schritte $t$ und vertikal über innere Tiefenschleifen $k$ transportieren.

---

## 11. Durchgängige schichtübergreifende Kompositionsmatrix

| Ziel-Workload | L0 (`synop-hal`) | L1 (`synop-compute`) | L3 (`synop-nn`) | L5 (`synop-serve`) | L6 (`synop-framework`) | Extern (`SynOP-Serve`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dory 2.0 4B Elastisches Decode + Self-Spec** | `L2CacheCapabilities`, `StreamL2PinGuard` | `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update` | `DLoopSpeculativeDrafter` | `RecurrentKvCacheMode::LastLoop`, `rewind_layer_sequence`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `SpecDraftStrategy::SelfLoopDraft`, `LoopedTpsRooflineEstimator` | `DepthDistillationTrainer` (`Ladder` / `TopTeacher`) | `Dory2Llm`, `Dory2GatedDeltaProductLayer`, `Dory2LoopConditioner`, `Dory2StateUpdate` |
| **Intern-S2-Mobius Entkoppeltes Reasoning** | `L2AccessPolicyWindow`, `StreamL2PinGuard` | `moe_topk_permute_fwd`, `moe_unpermute_combine_fwd` | `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock` | `LoopedL2ResidencyPlanner`, `LoopedL2Plan::try_pin_buffer` | — | `MobiusDecoupledLlm`, `MobiusDecoupledLlmConfig` |
| **Ouro / Huginn / UT Tiefenadaptives Serving** | `StreamL2PinGuard` | `sdpa`, `rmsnorm` | `LoopedTransformerBlock`, `InputInjectionMode` | `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor` | `DepthDistillationTrainer` | `LoopedDecoderLlm`, `LoopInjectionKind` |
| **LLaDA / Dream / BD3-LM / TiDAR / LoopMDM** | `Philox4x32` (in `synop-dtype`) | `BlockDiffMaskTag`, `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd` | `DiscreteDiffusionScheduler`, `DiscreteNoiseSchedule`, `RemaskPolicy`, `DualLoopStateCarry` | `SpecDraftStrategy::TiDarSelfDraft`, `ComposableKvCache` | — | `DiffusionAdaptiveLlm`, `DiffusionAdaptiveVariant`, `DualLoopDlmOutput` |
| **Looped-DiT & Nahtloses Video-Looping** | `StreamL2PinGuard` | `adaln_rmsnorm`, `roll` | `LoopedDiTBlock`, `LatentCycleShiftSchedule` | `LoopedL2ResidencyPlanner` | — | Looped-DiT- / Video-Pipelines |
| **Mehrstufiges spekulatives Serving (MTP / DFlash / DSpark / Medusa / EAGLE × DLoop)** | `Philox4x32` (verlustfreie Verifikation) | `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`, `concat_last_dim_2d_fwd` | `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`, `DLoopSpeculativeDrafter<D>`, `HardwareAwareConfidenceScheduler`, `compute_dloop_loop_aware_loss` | `FrontierSpeculativeBridge`, `SpecDraftStrategy` (10 Varianten), `SpecTreeCandidate`, `SpeculativeDecodeCoordinator`, `KvRewindReceipt`, `KvCacheManager::rewind_sequence_pages` | — | Beliebiges `LlmModel`-Ziel |

---

**Verwandte Konzepte**: [Looped-Modelle & DLoop-Beschleunigung](looped-models-and-dloop-acceleration.md) · [Multimodale, Looped-Diffusion & Physical AI](multimodal-looped-diffusion-and-physical-ai.md) · [Sequence Mixing & Attention](sequence-mixing-and-attention.md) · [Paged KV & Radix Prefix Cache](paged-kv-and-radix-prefix-cache.md)
