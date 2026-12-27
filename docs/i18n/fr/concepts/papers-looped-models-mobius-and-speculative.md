# Encyclopédie de recherche (Vol. 2) : Transformers bouclés, Intern-S2-Mobius, Dory 2.0, LM à diffusion discrète et service auto-spéculatif

:::tldr
- **Périmètre** | Référence complète article-vers-objet associant **35 articles de recherche vérifiés et spécifications matérielles** à **116 objets Rust verbatim (`struct`, `enum`, `trait` et `fn`)** à travers les Couches 0, 1, 3, 5 et 6 de SynOP ainsi que la plateforme externe `SynOP-Serve`.
- **Architecture verticale** | Retrace comment l'épinglage de persistance du cache L2 matériel (**L0** `synop-hal`), les noyaux GPU Householder Gated DeltaProduct / AdaLN-RMSNorm / Adaptive-Delta / Block-Diffusion (**L1** `synop-compute`), les transformers bouclés à poids partagés, les modules à mémoire et raisonnement découplés `Intern-S2-Mobius`, les planificateurs de diffusion discrète et les générateurs d'ébauches spéculatives NAVER `DLoop` (**L3** `synop-nn`), les moteurs d'exécution de service KV CDB / `LoopFold` / `LoopCache` / `LastLoop` conscients du matériel (**L5** `synop-serve`), et la distillation de profondeur élastique hors RL (**L6** `synop-framework::distill`) se composent sous des moteurs de modèles isolés par `INV-5` dans **`SynOP-Serve`**.
- **Discipline de frontière** | Le cœur `SynOP/crates/` contient exclusivement des primitives indépendantes du modèle ; les architectures spécifiques aux checkpoints (`Dory2Llm`, `MobiusDecoupledLlm`, `LoopedDecoderLlm`, `DiffusionAdaptiveLlm`) résident en dehors des crates cœur dans `SynOP-Serve/src/models/`.
:::

---

## 1. Synthèse architecturale : des familles d'articles aux Couches L0–L6 + `SynOP-Serve`

La profondeur récurrente à poids partagés, la mémoire découplée connaissance-raisonnement, la diffusion discrète non autorégressive et le décodage spéculatif multi-étapes convergent vers un goulot d'étranglement système commun : **la bande passante HBM de lecture des poids, la croissance mémoire KV/état indexée par les boucles et la latence de vérification sous profondeur dynamique**. SynOP résout ces contraintes à travers des couches strictement acycliques sans laisser fuiter la logique propre aux familles de modèles vers les crates inférieurs (`INV-5`) :

```mermaid
flowchart TD
    subgraph PAPERS["Familles d'articles de recherche (35 sources vérifiées)"]
        P_HW["Spécification matérielle : fenêtre de politique d'accès persistante L2 CUDA"]
        P_LOOP["Raisonnement bouclé : ACT, Universal Transformers, Huginn, Ouro, Dory 2.0"]
        P_LIN["RNN linéaire & normalisation : DeltaProduct (Householder), DiT (AdaLN-Zero)"]
        P_MOB["Diffusion découplée & bouclée : Intern-S2-Mobius, Looped-DiT, LoopMDM, Dual-Loop Carry, Mobius Video"]
        P_DLM["LM à diffusion discrète : MDLM, LLaDA, Dream 7B, BD3-LM, TiDAR"]
        P_SPEC["Décodage spéculatif : Leviathan/Chen, MTP, DeepSeek-V3, Medusa, EAGLE 1-3, DFlash, DSpark, DLoop"]
        P_SYS["Service bouclé & distillation : CDB, PLT, WaveFront, LoopFold, LoopCache, Hinton KD"]
    end

    subgraph L0["Couche 0 : synop-hal (Abstraction matérielle)"]
        O_L0["L2AccessProperty, L2CacheCapabilities, L2AccessPolicyWindow, HardwareDevice L2 API, StreamL2PinGuard"]
    end

    subgraph L1["Couche 1 : synop-compute (Noyaux CPU + CUDA NVRTC)"]
        O_L1A["gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update"]
        O_L1B["BlockDiffMaskTag, block_diffusion_attn_fwd, dlm_token_confidence_fwd, concat_last_dim_2d_fwd"]
    end

    subgraph L3["Couche 3 : synop-nn (Primitives neuronales indépendantes du modèle)"]
        O_L3A["LoopedTransformerBlock, LoopedTransformerConfig, InputInjectionMode"]
        O_L3B["LoopedDiTBlock, DualLoopStateCarry, LatentCycleShiftSchedule"]
        O_L3C["SharedMemoryFfnPool, MobiusBackwardResidual, MobiusAttentionReasoner, MobiusDecoupledBlock"]
        O_L3D["DiscreteDiffusionScheduler, DiscreteNoiseSchedule, RemaskPolicy, TiDarDualStepOutcome"]
        O_L3E["SpeculativeDrafter SPI, MtpModuleChain, DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DLoopSpeculativeDrafter"]
    end

    subgraph L5["Couche 5 : synop-serve (Moteur d'inférence pur, INV-5)"]
        O_L5A["LoopedL2ResidencyPlanner, CrossLoopBatchScheduler, DynamicHaltingCompactor, ContinuousDepthBatcher"]
        O_L5B["LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator"]
        O_L5C["RecurrentKvCacheMode, ComposableKvCache::rewind_layer_sequence, KvRewindReceipt, KvCacheManager"]
        O_L5D["SpecDraftStrategy (10 modes incl. Medusa/EAGLE/SelfLoop/DLoop), SpeculativeDecodeCoordinator, FrontierSpeculativeBridge"]
    end

    subgraph L6["Couche 6 : synop-framework::distill (Entraînement hors RL)"]
        O_L6["DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, OpdDivergenceKind, depth_distillation_step"]
    end

    subgraph EXT["Externe SynOP-Serve (Moteurs de service spécifiques aux modèles)"]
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
    O_L6 -.->|"Alignement de profondeur élastique"| O_EXT
```

### Cycle de vie d'exécution inter-couches

1. **L0 (`synop-hal`) -> L5 (`synop-serve`)** : `HardwareDevice::l2_cache_capabilities()` sonde les capacités L2 persistantes CUDA (`CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`). `LoopedL2ResidencyPlanner` classifie l'ensemble de travail d'un cœur bouclé en `L2PinnedWholeBlock`, `L2PinnedMicroLoop` ou `HbmBoundCrossLoopAndSelfSpec`, et `LoopedL2Plan::try_pin_buffer` crée un garde RAII `StreamL2PinGuard` qui lie `L2AccessPolicyWindow` au flux d'exécution actif.
2. **L1 (`synop-compute`) -> L3 (`synop-nn`) & `SynOP-Serve`** : Des noyaux CPU/CUDA NVRTC fusionnés fournissent la récurrence exacte de Householder de rang $n_h$ (`gated_deltaproduct_recurrence`), la normalisation conditionnée par boucle (`adaln_rmsnorm`), l'interpolation aux jointures de boucle (`adaptive_delta_state_update`), l'attention de diffusion discrète à 5 modes (`block_diffusion_attn_fwd`) et la réduction argmax/confiance/marge/entropie en un seul noyau (`dlm_token_confidence_fwd`).
3. **L3 (`synop-nn`) -> L5 (`synop-serve`)** : Les implémentations de `SpeculativeDrafter` (`MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`) se composent avec `DLoopSpeculativeDrafter<D>` sans paramètre supplémentaire et s'adaptent directement à la vérification et au retour arrière `SpecTreeCandidate` de la Couche 5 via `FrontierSpeculativeBridge` et `SpeculativeDecodeCoordinator`.
4. **Co-conception ordonnancement & KV de la Couche 5 (`synop-serve`)** : `RecurrentKvCacheMode::{PerLoop, LastLoop}` et `ComposableKvCache::rewind_layer_sequence` bornent la mémoire KV de l'attention récurrente à $O(1)$ par rapport au nombre de boucles, tandis que `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` et `LoopCacheCycleBatcher` amortissent les lectures de poids HBM à travers des profondeurs hétérogènes et les rôles Draft/Verify.
5. **L6 (`synop-framework::distill`) -> Taux d'acceptation en service** : `DepthDistillationTrainer` aligne les distributions des boucles moins profondes $p_S$ sur les boucles enseignantes plus profondes $p_T$ tout en suivant la probabilité théorique exacte d'acceptation auto-spéculative `loop_draft` sur un jeton $p_{\text{accept}} = \sum_v \min(p_T(v), p_S(v))$, bouclant ainsi le cycle entraînement-service sans coupler les moteurs d'inférence aux frameworks d'entraînement.

---

## 2. Catalogue vérifié des articles de recherche et spécifications matérielles

Chaque citation ci-dessous a été vérifiée par rapport aux identifiants arXiv primaires ou à la documentation technique officielle. Les travaux publiés en tant que communiqués techniques officiels plutôt que prépublications arXiv citent directement leurs URL officielles exactes.

| # | Nom court | Titre vérifié | Auteurs / Organisation | Conférence / Année | Identifiant / URL vérifié | Couches & objets cœur associés |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **ACT** | *Adaptive Computation Time for Recurrent Neural Networks* | Alex Graves (Google DeepMind) | arXiv 2016 | `arXiv:1603.08983` | L3 `LoopedTransformerBlock` ; L5 `DynamicHaltingCompactor`, `HaltDecision` ; `LoopedDecoderLlm` |
| 2 | **Universal Transformers** | *Universal Transformers* | Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser (Google Brain / DeepMind / UvA) | ICLR 2019 | `arXiv:1807.03819` | L3 `LoopedTransformerBlock`, `InputInjectionMode::Additive` ; `LoopedDecoderLlm` |
| 3 | **Huginn (Recurrent Depth)** | *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* | Jonas Geiping, Tom Goldstein et al. (UMD / MPI / LLNL) | Fév. 2025 | `arXiv:2502.05171` | L3 `LoopedTransformerConfig::huginn_gated`, `InputInjectionMode::Gated` ; `LoopInjectionKind::ConcatAdapter`, `LoopedDecoderLlm` |
| 4 | **Ouro (LoopLM)** | *Scaling Latent Reasoning via Looped Language Models* | Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, ..., Tianle Cai, Ge Zhang, Wenhao Huang, Yoshua Bengio, Jason Eshraghian (ByteDance Seed et al.) | Oct. 2025 | `arXiv:2510.25741` | L3 `LoopedTransformerBlock` ; L5 `CrossLoopBatchScheduler` ; `LoopedDecoderLlm` (`ouro`) |
| 5 | **Dory 2.0** | *NVIDIA Nemotron Labs Dory 2.0 (`Dory2.0-4B` — Elastic Latent Recurrence)* | NVIDIA Research / Nemotron Labs | Publication officielle de recherche | `https://research.nvidia.com/labs/nemotron/dory2.0/` | L1 `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update` ; L5 `RecurrentKvCacheMode::LastLoop`, `SpecDraftStrategy::SelfLoopDraft` ; L6 `DepthDistillationTrainer` ; `Dory2Llm` |
| 6 | **DeltaProduct** | *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products* | Julien Siems, Timur Carstensen, Arber Zela, Frank Hutter, Massimiliano Pontil, Riccardo Grazzi | Fév. 2025 | `arXiv:2502.10297` | L1 `gated_deltaproduct_recurrence` ; `Dory2GatedDeltaProductLayer` |
| 7 | **DiT (AdaLN-Zero)** | *Scalable Diffusion Models with Transformers* | William Peebles, Saining Xie | ICCV 2023 | `arXiv:2212.09748` | L1 `adaln_rmsnorm` ; L3 `LoopedDiTBlock::zero_init_adaln` ; `Dory2AdaLn` |
| 8 | **Intern-S2-Mobius / Mobius-v0** | *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* | Intern-S2-Mobius Team (Kai Chen, Jifeng Ding, Ning Ding, Dahua Lin, et al., Shanghai AI Laboratory) | Août 2026 | `arXiv:2608.14290` | L3 `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock` ; `MobiusDecoupledLlm` |
| 9 | **Looped-DiT** | *Looped Diffusion Transformer (Looped-DiT)* | Yong Xien Chng, Tianyi Chen, Wenwen Tong, Haiwen Diao, Zhongang Cai, Lei Yang, Ziwei Liu, Lewei Lu, Dahua Lin, Gao Huang (SenseTime / Tsinghua / NTU) | Sept. 2026 | `arXiv:2609.40305` | L3 `LoopedDiTConfig`, `LoopedDiTBlock` (Self-Modulating Attention + supervision profonde) |
| 10 | **LoopMDM** | *Looped Diffusion Language Models* | Sanghyun Lee, Chunsan Hong, Seungryong Kim, Jonghyun Lee, Jongho Park, Dongmin Park | Mai 2026 | `arXiv:2605.26106` | L3 `DualLoopStateCarry` ; `DiffusionAdaptiveVariant::LoopMdm`, `DiffusionAdaptiveLlm` |
| 11 | **Don't Restart the Loop** | *Don't Restart the Loop: Carrying State in Looped Diffusion Language Models* | Emmanouil Angelis, Tobias Höppe, Vincent Pauline, Kalyan Varma Nadimpalli, Stefan Bauer (Helmholtz AI / TUM / MCML) | Déc. 2026 | `arXiv:2612.24815` | L3 `DualLoopStateCarry` (report d'état horizontal + vertical) ; `DualLoopDlmOutput`, `DiffusionAdaptiveLlm::run_iterative_dlm_denoise` |
| 12 | **Mobius Video Looping** | *Mobius: Text to Seamless Looping Video Generation via Latent Shift* | Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao | SIGGRAPH / Fév. 2025 | `arXiv:2502.20307` | L3 `LatentCycleShiftSchedule` |
| 13 | **MDLM** | *Simple and Effective Masked Diffusion Language Models* | Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, Volodymyr Kuleshov (Cornell) | NeurIPS 2024 | `arXiv:2406.07524` | L3 `DiscreteNoiseSchedule::{CosineMask, LogLinear}`, `DiscreteDiffusionScheduler` |
| 14 | **LLaDA** | *LLaDA: Large Language Diffusion Models* | Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li (RUC / Ant Group) | Fév. 2025 | `arXiv:2502.09992` | L1 `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd` ; L3 `DiscreteDiffusionScheduler::llada_default`, `RemaskPolicy::{LowConfidence, SemiArBlock}` ; `DiffusionAdaptiveVariant::{LLaDA, LLaDAMoe}` |
| 15 | **Dream 7B** | *Dream 7B: Diffusion Large Language Models* | Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, Lingpeng Kong (HKU / Huawei Noah's Ark Lab) | Août 2025 | `arXiv:2508.15487` | L3 `RemaskPolicy::TopKMargin`, `DiscreteDiffusionScheduler` ; `DiffusionAdaptiveVariant::Dream` |
| 16 | **Block Diffusion (BD3-LM)** | *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* | Marianne Arriola et al. (Cornell / Kuleshov Group) | ICLR 2025 (Oral) | `arXiv:2503.09573` | L1 `BlockDiffMaskTag::BlockDiffusion` ; L3 `DiscreteDiffusionScheduler::diffusion_gemma_default` ; `DiffusionAdaptiveVariant::DiffusionGemma` |
| 17 | **TiDAR** | *TiDAR: Think in Diffusion, Talk in Autoregression* | Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Jan Kautz, Ce Zhang, Pavlo Molchanov (NVIDIA / UChicago / GaTech) | Nov. 2025 | `arXiv:2511.08923` | L1 `BlockDiffMaskTag::HybridPrefixBidirectional` ; L3 `TiDarJointLossReport`, `TiDarDualStepOutcome`, `compute_tidar_joint_loss`, `tidar_verify_and_draft_step` ; L5 `SpecDraftStrategy::TiDarSelfDraft` ; `DiffusionAdaptiveVariant::TiDAR` |
| 18 | **Speculative Decoding** | *Fast Inference from Transformers via Speculative Decoding* | Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research) | ICML 2023 (Oral) | `arXiv:2211.17192` | L3 `DiscreteDiffusionScheduler::tidar_verify_and_draft_step`, `SpeculativeDrafter` ; L5 `SpecDraftStrategy::DraftModel`, `SpeculativeDecodeCoordinator` ; L6 `self_spec_accept_prob` |
| 19 | **Speculative Sampling** | *Accelerating Large Language Model Decoding with Speculative Sampling* | Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper (Google DeepMind) | Fév. 2023 | `arXiv:2302.01318` | L5 `SpeculativeDecodeCoordinator::verify_and_commit_candidate`, `KvRewindReceipt` |
| 20 | **MTP (Multi-Token Prediction)** | *Better & Faster Large Language Models via Multi-token Prediction* | Gloeckle et al. (Meta FAIR) | ICML 2024 | `arXiv:2404.19737` | L3 `MtpDepthHead`, `MtpModuleChain` ; L5 `SpecDraftStrategy::MtpChain` |
| 21 | **DeepSeek-V3 (Sequential MTP)** | *DeepSeek-V3 Technical Report* | DeepSeek-AI | Déc. 2024 | `arXiv:2412.19437` | L3 `MtpDepthHead`, `MtpModuleChain::compute_mtp_training_loss` |
| 22 | **Medusa** | *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* | Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee et al. (Princeton / Together AI / UIUC / CMU) | ICML 2024 | `arXiv:2401.10774` | L5 `SpecDraftStrategy::MedusaHeads`, `SpecTreeCandidate` |
| 23 | **EAGLE** | *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang (PKU / MSR / Waterloo / Vector) | ICML 2024 | `arXiv:2401.15077` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate`, `SpeculativeDecodeCoordinator` |
| 24 | **EAGLE-2** | *EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | EMNLP 2024 | `arXiv:2406.16858` | L5 `SpecDraftStrategy::EagleTree`, `SpecTreeCandidate` (arbres dynamiques `parent_indices` / `depths`) |
| 25 | **EAGLE-3** | *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test* | Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang | Mars 2025 | `arXiv:2503.01840` | L3 `DraftContext::target_layer_contexts` ; L5 `SpecDraftStrategy::EagleTree` |
| 26 | **DFlash** | *DFlash: Block Diffusion for Flash Speculative Decoding* | Jian Chen, Yesheng Liang, Zhijian Liu (UC San Diego) | Fév. 2026 | `arXiv:2602.06036` | L3 `DFlashBlockDiffusionDrafter`, `DrafterKind::DFlashBlockDiffusion` ; L5 `SpecDraftStrategy::DFlashBlockDiffusion` |
| 27 | **DSpark** | *DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation* | Xin Cheng, Xingkai Yu, Chenze Shao et al. (Peking University / DeepSeek-AI) | Juil. 2026 | `arXiv:2607.05147` | L3 `DSparkConfidenceDrafter`, `VerificationLengthScheduler`, `HardwareAwareConfidenceScheduler` ; L5 `SpecDraftStrategy::DSparkConfidence` |
| 28 | **NAVER DLoop** | *DLoop: Looped Speculative Decoding* | Geonmo Gu, Byeongho Heo, HeeJae Jun, Yoohoon Kang, Sangmin Lee, Sangdoo Yun, Dongyoon Han (NAVER AI Lab / NAVER AI Search Platform / Korea University) | Oct. 2026 | `arXiv:2610.07659` | L3 `DLoopConfidenceMetric`, `dloop_stage_confidence`, `DLoopConfig`, `DLoopStageRecord`, `DLoopLoopedProposal`, `DLoopLoopAwareLossReport`, `compute_dloop_loop_aware_loss`, `DLoopSpeculativeDrafter<D>` ; L5 `SpecDraftStrategy::DLoopConfidenceGated` |
| 29 | **Continuous Depth Batching (CDB)** | *Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching* | Kristian Schwethelm, Daniel Rueckert, Georgios Kaissis | Août 2026 | `arXiv:2608.09444` | L5 `PendingDepthToken`, `CdbStepReport`, `CdbStats`, `ContinuousDepthBatcher`, `CrossLoopBatchScheduler` |
| 30 | **Parallel Loop Transformer (PLT)** | *Parallel Loop Transformer for Efficient Test-Time Computation Scaling* | Bohong Wu et al. (ByteDance Seed) | Oct. 2025 | `arXiv:2510.24824` | L5 `CrossLoopWave`, `CrossLoopBatchScheduler`, `LoopFoldPlanner` |
| 31 | **WaveFront Decoding (WFD)** | *WaveFront Decoding: Parallelized Self-Speculative Decoding for Looped Language Models* | Ha & Kim | Sept. 2026 | `arXiv:2609.23033` | L5 `LoopFoldEntry`, `LoopFoldWave`, `LoopFoldSchedule`, `LoopFoldPlanner` |
| 32 | **LoopFold** | *LoopFold: Parallelizing Recurrent Depth in Looped Transformers* | Feichen Song, Boyi Zeng, Yiqin Hao, Shixiang Song, He Li, Yizhou Yang, Zitong Wang, Yifan Liu, Ziwei He, Zhouhan Lin | Oct. 2026 | `arXiv:2610.35556` | L5 `LoopFoldPlanner`, `LoopFoldSchedule` ; `Dory2Llm::forward_loop_folded_prefill` |
| 33 | **LoopCache** | *LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers* | Zizhuo Fu, Haochen Huang, Shengxuan Qiu, Linye Wei, Ziyu Tang, Runsheng Wang, Meng Li | Nov. 2026 | `arXiv:2611.24301` | L5 `LoopCacheTokenRole`, `LoopCacheAlignedBatch`, `LoopCacheCycleBatcher` |
| 34 | **Knowledge Distillation** | *Distilling the Knowledge in a Neural Network* | Geoffrey Hinton, Oriol Vinyals, Jeff Dean (Google) | 2015 (Atelier NIPS 2014) | `arXiv:1503.02531` | L6 `DepthDistillationConfig` (mise à l'échelle $T^2$), `depth_distillation_step`, `DepthDistillationTrainer` |
| 35 | **CUDA L2 Cache Persistence** | *CUDA C++ Programming Guide — L2 Cache Access Management (`cudaAccessPolicyWindow` / `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`)* | NVIDIA Developer Documentation | CUDA 11.0+ (SM 8.0+) | `https://docs.nvidia.com/cuda/cuda-c-programming-guide/#l2-cache-access-management` | L0 `L2AccessProperty`, `L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard` ; L5 `GpuL2HardwareProfile`, `LoopedL2ResidencyPlanner` |

---

## 3. Couche 0 : Épinglage de persistance du cache L2 matériel (`synop-hal`)

### Ancrage de recherche et matériel
- **Spécification** : Gestion d'accès au cache L2 NVIDIA CUDA 11.0+ (`cudaAccessPolicyWindow`, `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`, `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`, `cuCtxResetPersistingL2Cache`) sur les GPU Ampere (SM 8.0) et plus récents.
- **Idée centrale** : Les cœurs bouclés à poids partagés et les pools FFN partagés globalement (`SharedMemoryFfnPool`, `Dory2Llm::recurrent_layers`) lisent des tenseurs de poids identiques aux boucles $k = 1, 2, \dots, K$. Réserver une part persistante du cache L2 et marquer les tampons de poids en `Persisting` pendant que les activations en flux utilisent `Streaming` maintient les poids chauds dans la SRAM L2 sur puce (5–24 TB/s) au lieu de les relire depuis la HBM/GDDR (1–8 TB/s) aux boucles $2 \dots K$.

### Décomposition objet par objet (`crates/synop-hal/src/`)

| # | Objet | Nature | Chemin exact du module |
| :-: | :--- | :--- | :--- |
| 1 | `L2AccessProperty` | `enum` (`#[repr(i32)]`) | `crates/synop-hal/src/core/types.rs` |
| 2 | `L2CacheCapabilities` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 3 | `L2AccessPolicyWindow` | `struct` | `crates/synop-hal/src/core/types.rs` |
| 4 | `HardwareDevice` L2 Persistence API | méthodes de `trait` + impl `CudaDevice` | `crates/synop-hal/src/core/device.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs` |
| 5 | `StreamL2PinGuard<'a>` | `struct` (RAII) | `crates/synop-hal/src/core/device.rs` |

#### 1. `L2AccessProperty` (`synop_hal::L2AccessProperty`)
- **Définition** : Énumération `#[repr(i32)]` à ABI figé sur 4 octets correspondant à `CUaccessProperty` de CUDA : `Normal = 0` (par défaut), `Streaming = 1`, `Persisting = 2`.
- **Invariants et rôle inter-couches** : Vérifiée à la compilation (`size_of::<L2AccessProperty>() == 4`) et traduite directement en `CU_ACCESS_PROPERTY_*` dans `accel/cuda/driver/ffi_vtable.rs`.

#### 2. `L2CacheCapabilities` (`synop_hal::L2CacheCapabilities`)
- **Champs** : `l2_cache_bytes: usize`, `max_persisting_l2_bytes: usize`, `max_access_policy_window_bytes: usize`, `supports_l2_pinning: bool`.
- **Constructeurs et sondage** : `L2CacheCapabilities::unsupported_with_l2(l2_bytes)` fournit un repli sûr pour CPU, Metal ou les backends pré-SM80. Sur CUDA, `CudaDevice` sonde `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` et `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE` et définit `supports_l2_pinning = vtable.supports_l2_persistence_api() && max_persisting_l2_bytes > 0 && max_access_policy_window_bytes > 0`.
- **Rôle inter-couches** : Consommée par `GpuL2HardwareProfile::from_hal_capabilities` et `LoopedL2Plan::try_pin_buffer` de la Couche 5.

#### 3. `L2AccessPolicyWindow` (`synop_hal::L2AccessPolicyWindow`)
- **Champs** : `base_ptr: u64`, `num_bytes: usize`, `hit_ratio: f32`, `hit_prop: L2AccessProperty`, `miss_prop: L2AccessProperty`.
- **Méthodes et invariants** :
  - `persisting(base_ptr, num_bytes, hit_ratio) -> HalResult<Self>` : attribue `hit_prop = Persisting`, `miss_prop = Streaming` ; rejette `num_bytes > 0 && base_ptr == 0` (`HalError::NullPointer`) ainsi que tout `hit_ratio` non fini ou hors de `[0.0, 1.0]`.
  - `disabled() -> Self` : fenêtre de réinitialisation CUDA officielle (`num_bytes = 0`, `Normal`/`Normal`).
  - `validate() -> HalResult<()>` : interdit en outre `miss_prop == Persisting` conformément à la spécification CUDA.
  - `is_disabled() -> bool` : retourne `self.num_bytes == 0`.

#### 4. API de trait de persistance L2 `HardwareDevice` et répartition `CudaDevice`
- **Méthodes du trait (`crates/synop-hal/src/core/device.rs`)** :
  - `l2_cache_capabilities(&self) -> L2CacheCapabilities`
  - `set_persisting_l2_cache_size(&self, bytes: usize) -> HalResult<usize>`
  - `reset_persisting_l2_cache(&self) -> HalResult<()>`
  - `set_stream_l2_access_window(&self, stream: &dyn ExecutionStream, window: &L2AccessPolicyWindow) -> HalResult<()>`
  - `clear_stream_l2_access_window(&self, stream: &dyn ExecutionStream) -> HalResult<()>` (soumet par défaut `L2AccessPolicyWindow::disabled()`).
- **Liaison Driver CUDA (`crates/synop-hal/src/accel/cuda/driver/backend.rs`)** : Borne `bytes` à `max_persisting_l2_bytes` avant d'appeler `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`, invoque `cuCtxResetPersistingL2Cache()`, et valide `window.num_bytes <= max_access_policy_window_bytes` avant d'empaqueter un `CuStreamAttrValue` de 64 octets pour `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`.

#### 5. `StreamL2PinGuard<'a>` (`synop_hal::StreamL2PinGuard`)
- **Champs (privés)** : `device: &'a dyn HardwareDevice`, `stream: &'a dyn ExecutionStream`, `window: L2AccessPolicyWindow`, `active: bool`.
- **Méthodes et invariant RAII** : `StreamL2PinGuard::pin(device, stream, window)` installe la fenêtre sur `stream` ; `window()` et `is_active()` inspectent l'état ; `release(self) -> HalResult<()>` efface explicitement la fenêtre et désarme `Drop` ; `Drop` garantit l'exécution automatique de `clear_stream_l2_access_window` même lors de retours anticipés sur erreur, empêchant les lignes persistantes résiduelles de polluer les noyaux non bouclés suivants.

---

## 4. Couche 1 : Noyaux hybrides récurrents, de conditionnement de boucle et de diffusion discrète (`synop-compute`)

### Ancrage de recherche et mathématiques fondamentales
- **DeltaProduct (`arXiv:2502.10297`, Siems et al. 2025)** : DeltaNet standard effectue un pas de gradient en ligne de rang 1 par jeton. DeltaProduct généralise cela à $n_h \ge 1$ étapes séquentielles de Householder de rang 1 par jeton, formant un opérateur de transition diagonal-plus-rang-$n_h$ $\prod_{j=1}^{n_h} (I - \beta_{t,j} \hat{k}_{t,j}\hat{k}_{t,j}^\top)$. Autoriser $\beta_{t,j} \in (0, 2)$ (`allow_neg_eigval = true`) introduit des valeurs propres négatives (réflexions de Householder lorsque $\beta \to 2$), permettant un suivi exact d'états de groupes finis et une meilleure extrapolation en longueur.
- **DiT AdaLN (`arXiv:2212.09748`, Peebles & Xie 2023) & Dory 2.0 (`research.nvidia.com/labs/nemotron/dory2.0/`)** : Le conditionnement par indice de boucle requiert une modulation affine sur RMSNorm (`adaln_rmsnorm`) et une interpolation lisse de l'état résiduel aux frontières de boucle (`adaptive_delta_state_update`).
- **Attention et confiance en diffusion discrète (`arXiv:2502.09992`, `arXiv:2503.09573`, `arXiv:2511.08923`)** : L'unification des masques Causal, Bidirectionnel, Fenêtre glissante, Block-Diffusion (BD3-LM) et TiDAR Hybride Préfixe-Causal + Bloc-Bidirectionnel dans un unique noyau softmax en ligne résidant sur périphérique élimine la synchronisation hôte-périphérique sur les chemins critiques d'inférence DLM.

### Décomposition objet par objet (`crates/synop-compute/src/`)

| # | Objet | Nature | Chemin exact du module |
| :-: | :--- | :--- | :--- |
| 6 | `gated_deltaproduct_recurrence` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 7 | `adaln_rmsnorm` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 8 | `adaptive_delta_state_update` | `fn` | `crates/synop-compute/src/hybrid_ops.rs` |
| 9 | `BlockDiffMaskTag` | `enum` (`#[repr(u32)]`) | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 10 | `block_diffusion_attn_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 11 | `dlm_token_confidence_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |
| 12 | `concat_last_dim_2d_fwd` | `fn` | `crates/synop-compute/src/dlm_and_device_ops.rs` |

#### 6. `gated_deltaproduct_recurrence` (`synop_compute::gated_deltaproduct_recurrence`)
- **Signature et contrats de tenseurs** : Entrées `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]` (`F32` dense, mutable, `H_v % H_k == 0`, `n_h >= 1`) ; retourne `[B, S, H_v, D_v]`.
- **Récurrence exacte** : Pour chaque jeton $t \in [0, S)$ et tête de valeur $h_v$ associée à la tête de clé $h_k = \lfloor h_v / (H_v / H_k) \rfloor$ :
  $$g_t = -\exp(a_{\log}[h_v]) \cdot \operatorname{softplus}(a_{t,h_v} + b_{\Delta t}[h_v]), \qquad S \leftarrow \exp(g_t)\, S$$
  Pour $j = 0 \dots n_h - 1$ :
  $$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + 10^{-6}}}, \quad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2 & \text{if } \texttt{allow\_neg\_eigval} \\ 1 & \text{otherwise} \end{cases}, \quad S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}(v_{t,j} - S^\top \hat{k}_{t,j})\right)^\top$$
  $$y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + 10^{-6}}\,\sqrt{D_k}}\right)$$
- **Répartition et rôle inter-couches** : Prend en charge `NativeCuda` (`hcuda::cuda_gated_deltaproduct_recurrence`), `NativeCpu` et `HostBridged`. Alimente `Dory2GatedDeltaProductLayer` dans `SynOP-Serve`.

#### 7. `adaln_rmsnorm` (`synop_compute::adaln_rmsnorm`)
- **Signature et contrats de tenseurs** : `x: [..., D]`, `weight: [D]`, `scale` et `shift` diffusables par broadcast (`[D]` ou `[..., D]`), `eps >= 0.0` fini (`F32` dense).
- **Formule** :
  $$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2, -1) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$
- **Invariants et rôle inter-couches** : Résout la modulation par ligne vs par broadcast via `resolve_adaln_modulation` sans allocations redondantes lorsque `scale`/`shift` ont une seule ligne. Consommée par `LoopedDiTBlock` de la Couche 3 et `Dory2AdaLn` de `SynOP-Serve`.

#### 8. `adaptive_delta_state_update` (`synop_compute::adaptive_delta_state_update`)
- **Signature et contrats de tenseurs** : `state: [..., D]`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]` (`F32` dense).
- **Formule** :
  $$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$
  où $\operatorname{softplus}(u)$ bascule de manière lisse vers $u$ pour $u > 20$ et vers $e^u$ pour $u < -20$ afin d'éviter tout dépassement ou soupassement flottant.
- **Rôle inter-couches** : Alimente les transitions d'état aux jointures de boucle dans `SynOP-Serve::Dory2StateUpdate`.

#### 9. `BlockDiffMaskTag` (`synop_compute::BlockDiffMaskTag`)
- **Variantes (`#[repr(u32)]`)** :
  - `Causal = 0` : $k_j \le q_i$
  - `Bidirectional = 1` : visibilité complète tous-vers-tous (LLaDA / Dream / DFlash)
  - `SlidingWindow = 2` : $k_j \le q_i < k_j + \text{param0}$
  - `BlockDiffusion = 3` : $\lfloor k_j / B \rfloor \le \lfloor q_i / B \rfloor$ avec $B = \text{param0}$ (BD3-LM / DiffusionGemma)
  - `HybridPrefixBidirectional = 4` : masque TiDAR — causal sur $[0, P)$ ($P = \text{param0}$), tandis que les jetons de suffixe $q_i \ge P$ prêtent attention de manière causale au préfixe propre $[0, P)$ et de manière bidirectionnelle par blocs sur les blocs de suffixe de longueur $\text{param1}$.

#### 10. `block_diffusion_attn_fwd` (`synop_compute::block_diffusion_attn_fwd`)
- **Signature et contrats de tenseurs** : `q: [B, H_q, S_q, D_k]`, `k: [B, H_kv, S_k, D_k]`, `v: [B, H_kv, S_k, D_v]` (`H_q % H_kv == 0`), `mask: BlockDiffMaskTag`, `param0`, `param1`, `softcap: f32` ; retourne `(out: [B, H_q, S_q, D_v], lse: [B, H_q, S_q])`.
- **Invariants et rôle inter-couches** : Exécute un softmax en ligne avec `softcap * tanh(score / softcap)` optionnel sur CUDA NVRTC (`synop_block_diffusion_attn_fwd`) ou CPU. Alimente `DFlashBlockDiffusionDrafter` de la Couche 3 et `SynOP-Serve::DiffusionAdaptiveLlm`.

#### 11. `dlm_token_confidence_fwd` (`synop_compute::dlm_token_confidence_fwd`)
- **Signature et sorties** : Prend `logits: [N, V]` ou `[B, S, V]` et `temperature: f32` (bornée $\ge 10^{-4}$) ; retourne 4 tenseurs résidant sur périphérique : `(pred_ids: I32, conf: F32, margin: F32, entropy: F32)` calculant l'identifiant du jeton argmax, la probabilité maximale $p_{(1)}$, la marge top-2 $p_{(1)} - p_{(2)}$ et l'entropie de Shannon $-\sum_v p_v \ln p_v$ en une seule passe CUDA NVRTC fusionnée (`synop_dlm_token_confidence_fwd`).
- **Rôle inter-couches** : Élimine les lectures retour hôte `[B, S, V]` à travers `DiscreteDiffusionScheduler`, `MtpModuleChain` / `DFlashBlockDiffusionDrafter` / `DSparkConfidenceDrafter` de la Couche 3 et `SynOP-Serve::DiffusionAdaptiveLlm`.

#### 12. `concat_last_dim_2d_fwd` (`synop_compute::concat_last_dim_2d_fwd`)
- **Signature et rôle** : Concaténation 2D selon la dernière dimension résidant sur périphérique `a: [N, Da], b: [N, Db] -> [N, Da + Db]` (`synop_concat_last_dim_2d_fwd`), éliminant les allers-retours hôte au sein de `MtpDepthHead` et `DSparkConfidenceDrafter` de la Couche 3.

*(Les noyaux hybrides auxiliaires de la Couche 1 dans `hybrid_ops.rs` également invoqués par `Dory2Llm` incluent `causal_conv1d_silu` pour la convolution causale en profondeur en place `[B, C, K-1]` + SiLU et `rmsnorm_gated` pour la projection de sortie RMSNorm portillonnée par SiLU.)*

---

## 5. Couche 3 : Transformers bouclés, diffusion bouclée et Intern-S2-Mobius (`synop-nn`)

### 5.1 Transformers à profondeur récurrente et poids partagés (`crates/synop-nn/src/looped_transformer.rs`)

- **Articles** :
  - **ACT** (*Adaptive Computation Time for Recurrent Neural Networks*, Graves 2016, `arXiv:1603.08983`) : probabilité d'arrêt scalaire par étape $p_k = \sigma(w_h^\top h_k + b_h)$, s'arrêtant dès que $\sum_{j \le k} p_j \ge 1 - \epsilon$ et émettant un état pondéré convexe $y = \sum_k w_k h_k$ avec poids résiduel $R = 1 - \sum_{j < k} p_j$.
  - **Universal Transformers** (Dehghani et al., ICLR 2019, `arXiv:1807.03819`) : bloc auto-attention parallèle + FFN à poids partagés itéré en profondeur avec plongements de coordonnées d'étape et arrêt ACT.
  - **Huginn-0125** (*Scaling up Test-Time Compute with Latent Reasoning*, Geiping et al. 2025, `arXiv:2502.05171`) : `prelude -> K × shared core -> coda` avec adaptateur de réinjection d'entrée faisant passer à l'échelle le calcul au moment du test dans l'espace latent continu.
  - **Ouro** (*Scaling Latent Reasoning via Looped Language Models*, Zhu et al. / ByteDance Seed 2025, `arXiv:2510.25741`) : LoopLM pré-entraînés sur 7.7T jetons avec profondeur récurrente portillonnée et allocation de profondeur régularisée par entropie.

| # | Objet | Nature | Chemin exact du module |
| :-: | :--- | :--- | :--- |
| 13 | `InputInjectionMode` | `enum` | `crates/synop-nn/src/looped_transformer.rs` |
| 14 | `LoopedTransformerConfig` | `struct` | `crates/synop-nn/src/looped_transformer.rs` |
| 15 | `LoopedTransformerBlock` | `struct` (`Module`, `PortModule`) | `crates/synop-nn/src/looped_transformer.rs` |

#### 13. `InputInjectionMode` (`synop_nn::InputInjectionMode`)
- **Variantes** :
  - `None` : résiduel récurrent pur $h_{\text{in}} = h_k$.
  - `Additive` : ancrage d'entrée Universal Transformer / Inkling Mini $h_{\text{in}} = h_k + x_0$ pour $k > 0$.
  - `Gated` : porte d'ancrage convexe Huginn/Ouro $g = \sigma(W_g h_k)$, $h_{\text{in}} = g \odot h_k + (1 - g) \odot x_0$ pour $k > 0$.

#### 14. `LoopedTransformerConfig` (`synop_nn::LoopedTransformerConfig`)
- **Champs** : `d_model`, `d_ff`, `min_loops`, `max_loops`, `input_injection: InputInjectionMode`, `use_step_embedding: bool`, `halting_threshold: Option<f32>`, `norm_eps: f32`.
- **Préréglages** : `inkling_mini(d_model, d_ff, max_loops)` (`Additive`, `use_step_embedding = true`, `halting_threshold = Some(0.92)`) et `huginn_gated(d_model, d_ff, max_loops)` (`Gated`, `halting_threshold = None`).

#### 15. `LoopedTransformerBlock` (`synop_nn::LoopedTransformerBlock`)
- **Champs** : `cfg`, `prelude_proj: Linear`, `recurrent_body: Vec<HybridSequenceBlock>`, `injection_gate: Option<Linear>`, `halting_gate: Option<Linear>`, `coda_norm: RmsNorm`.
- **Ports et méthodes** : Exporte `PORT_LOOP_STEPS = "loop_steps"`. Accepte n'importe quel `Vec<Arc<dyn SequenceMixer>>` (Softmax GQA/MLA, LinearAttention GDN/KDA ou SSM `SsmBlock`) dans `recurrent_body` avec un nombre de paramètres en $O(1)$ indépendant de `max_loops`. `forward_looped_with_overlay` applique la projection de prélude $x_0$, l'ancrage d'entrée par étape, le plongement sinusoïdal d'étape de boucle $e_k$ (`NoiseFlowScheduler::sinusoidal_timestep_embedding` avec période de base `1_000.0`), la traversée partagée de `recurrent_body`, l'accumulation d'arrêt ACT optionnelle (`mean_dim(h, 1)` -> `halting_gate` -> `Sigmoid`, s'arrêtant dès que `k + 1 >= min_loops && cum_halt + p_k >= thresh`) et `coda_norm`. Propage `ParamOverlay` (LoRA/QLoRA) à chaque itération.

---

### 5.2 Diffusion visuelle bouclée, report à double boucle et bouclage vidéo sans raccord (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **Articles** :
  - **Looped-DiT** (Chng et al., sept. 2026, `arXiv:2609.40305`) : itère un bloc DiT à poids partagés $K$ fois à l'intérieur de chaque pas de débruitage, en introduisant **Self-Modulating Attention** pour prévenir l'effondrement des caractéristiques entre boucles ainsi qu'une **supervision profonde sur les boucles intermédiaires** couvrant l'ensemble des $K$ sorties.
  - **LoopMDM** (*Looped Diffusion Language Models*, Lee et al., mai 2026, `arXiv:2605.26106`) & **Don't Restart the Loop** (Angelis et al., déc. 2026, `arXiv:2612.24815`) : préserve les états latents internes à la fois sur les pas de temps de débruitage externes $t$ (**report horizontal**) et sur les itérations de profondeur internes $k$ (**report vertical**) au lieu de réinitialiser les états cachés à chaque pas de débruitage.
  - **Mobius Video Looping** (*Mobius: Text to Seamless Looping Video Generation via Latent Shift*, Bi et al., SIGGRAPH / fév. 2025, `arXiv:2502.20307`) : décalage cyclique de trames sans entraînement au fil des pas de débruitage afin que les trames de début et de fin occupent des champs récepteurs intérieurs, éliminant les raccords temporels de boucle.

| # | Objet | Nature | Chemin exact du module |
| :-: | :--- | :--- | :--- |
| 16 | `LoopedDiTConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 17 | `LoopedDiTBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 18 | `DualLoopStateCarry` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 19 | `LatentCycleShiftSchedule` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 16. `LoopedDiTConfig` (`synop_nn::LoopedDiTConfig`)
- **Champs** : `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `use_swiglu: bool`, `qk_norm: bool`, `mask_mode: AttentionMaskMode`, `pos_encoding: PositionEncodingKind`, `norm_eps: f32`. `standard()` construit une configuration Bidirectionnelle, SwiGLU, QK-Norm.

#### 17. `LoopedDiTBlock` (`synop_nn::LoopedDiTBlock`)
- **Champs** : `cfg`, `norm1_weight`, `norm2_weight`, `ada_ln_proj: Linear` (`d_cond -> 6 * d_model`), `self_attn: UniversalAttention`, `self_mod_gate: Linear`, `mlp_gate: Option<Linear>`, `mlp_up: Linear`, `mlp_down: Linear`.
- **Méthodes et invariants mathématiques** :
  - `zero_init_adaln(&mut self, ctx)` : remet à zéro les poids et le biais de `ada_ln_proj` pour une initialisation identité exacte AdaLN-Zero (`arXiv:2212.09748`).
  - `forward_single_loop_with_overlay` : projette `SiLU(cond_k)` en 6 segments (`shift_msa`, `scale_msa`, `tanh(gate_msa)`, `shift_mlp`, `scale_mlp`, `tanh(gate_mlp)`), exécute `adaln_rmsnorm` de la Couche 1, applique **Self-Modulating Attention** ($\text{attn\_mod} = \text{attn\_raw} \odot \sigma(W_{\text{sm}} h_{\text{mod1}})$) avec `gated_residual`, puis exécute `adaln_rmsnorm` pré-FFN + FFN SwiGLU/GELU + `gated_residual`.
  - `forward_looped` / `forward_looped_with_overlay` : exécute $K = \text{cond\_per\_loop.len()}$ itérations à poids partagés et collecte optionnellement les $K$ états cachés intermédiaires pour la supervision profonde (`collect_deep_supervision == true`).

#### 18. `DualLoopStateCarry` (`synop_nn::DualLoopStateCarry`)
- **Champs** : `d_model`, `norm_eps`, `cur_norm: RmsNorm`, `horiz_norm: RmsNorm`, `vert_norm: RmsNorm`, `horiz_gate_proj: Linear` (`2D -> D`), `vert_gate_proj: Linear` (`2D -> D`).
- **Méthodes et invariants mathématiques** : `carry_step` / `carry_step_with_overlay` accepte un tenseur 2D `[N, D]` ou 3D `[B, S, D]` `h_cur` ainsi que les tenseurs optionnels `h_prev_step_opt` (axe horizontal $t$) et `h_prev_loop_opt` (axe vertical $k$). Chaque axe actif exécute une interpolation sigmoïde convexe :
  $$g = \sigma\!\left(W \left[\operatorname{RMSNorm}(h_{\text{acc}});\,\operatorname{RMSNorm}(h_{\text{prev}})\right] + b\right) \in (0, 1), \qquad h_{\text{acc}} \leftarrow h_{\text{acc}} + g \odot (h_{\text{prev}} - h_{\text{acc}})$$
  Garantit la préservation exacte des points fixes ($h_{\text{prev}} = h_{\text{acc}} \implies \text{output} = h_{\text{acc}}$) et une amplitude strictement bornée sur des trajectoires $t \times k$ arbitraires. Consommé par `SynOP-Serve::DiffusionAdaptiveLlm` pour `loop_mdm` et `dloop_dlm`.

#### 19. `LatentCycleShiftSchedule` (`synop_nn::LatentCycleShiftSchedule`)
- **Champs** : `num_frames: usize`, `stride: usize`.
- **Méthodes et inversibilité exacte** :
  - `step_shift_offset(step_idx, num_frames, stride)` : produit modulaire `u128` protégé contre le dépassement `(step_idx * stride) % num_frames`.
  - `shift_frames(ctx, video_latent, shift_offset)` / `unshift_frames(ctx, shifted, shift_offset)` : applique `roll(ctx, tensor, -k, 1)` et `roll(ctx, tensor, +k, 1)` sur des tenseurs latents vidéo 4D `[B, F, S, D]` de sorte que `out[:, f, :, :] == x[:, (f + k) % F, :, :]` et `unshift(shift(x, k), k) == x` bit à bit.
  - Utilitaires d'instance : `offset_at`, `shift_at_step`, `unshift_at_step`.

---

### 5.3 Découplage connaissance-raisonnement : Intern-S2-Mobius (`crates/synop-nn/src/looped_diffusion_mobius.rs`)

- **Article** : *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (Shanghai AI Laboratory, août 2026, `arXiv:2608.14290`).
- **Idée centrale** : Les Transformers standards couplent étroitement la mémoire factuelle (FFN par couche) et le raisonnement compositionnel (auto-attention par couche). Mobius-v0 / Intern-S2-Mobius les sépare en **(1) UN pool mémoire FFN à routage épars partagé globalement**, **(2) $M$ raisonneurs d'auto-attention indépendants** qui interrogent itérativement le pool partagé via des porteurs d'états cachés, et **(3) un résiduel arrière indirect (Indirect Backward Residual)** permettant aux étapes profondes de revisiter les représentations superficielles et inversement. Selon l'article, l'architecture égale un Transformer dense 7B avec 62.6% des données d'entraînement et atteint près de $4\times$ d'accélération de bout en bout à l'échelle 35B grâce au raisonnement latent dynamique.

| # | Objet | Nature | Chemin exact du module |
| :-: | :--- | :--- | :--- |
| 20 | `SharedMemoryFfnPool` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 21 | `MobiusBackwardResidual` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 22 | `MobiusAttentionReasoner` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 23 | `MobiusDecoupledConfig` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 24 | `MobiusReasoningOutput` | `struct` | `crates/synop-nn/src/looped_diffusion_mobius.rs` |
| 25 | `MobiusDecoupledBlock` | `struct` (`Module`) | `crates/synop-nn/src/looped_diffusion_mobius.rs` |

#### 20. `SharedMemoryFfnPool` (`synop_nn::SharedMemoryFfnPool`)
- **Champs** : `d_model`, `d_ff`, `num_experts`, `top_k`, `norm: RmsNorm`, `router: Linear`, `expert_bank: SwiGluExpertBank`.
- **Méthodes et invariants** : `query_memory` / `query_memory_with_overlay` normalise l'entrée `[N, D]` ou `[B, S, D]`, calcule le routage softmax sur `num_experts`, renormalise les probabilités top-`k`, répartit les experts SwiGLU groupés via la Couche 1 `moe_topk_permute_fwd` -> `SwiGluExpertBank::forward_grouped_with_overlay` -> `moe_unpermute_combine_fwd`, et retourne `(memory_output, selected_expert_ids)`. `expert_load_histogram` comptabilise l'équilibre du routage. Encapsulé dans `Arc<SharedMemoryFfnPool>` afin que tous les blocs et l'ensemble des $M$ raisonneurs partagent un seul bloc physique de poids (zéro duplication, épinglable en L2).

#### 21. `MobiusBackwardResidual` (`synop_nn::MobiusBackwardResidual`)
- **Champs** : `d_model`, `capacity`, `norm_eps`, `carrier_norm: RmsNorm`, `query_proj: Linear`, `carrier_proj: Linear`, `bwd_gate_proj: Linear` (`2D -> D`), champs privés `carriers: Vec<DenseTensor>`, `ring_cursor: usize`.
- **Méthodes et invariants mathématiques** : Maintient un anneau de porteurs borné où l'emplacement `0` épingle la représentation d'ancrage superficielle lorsque `capacity >= 2` tandis que les emplacements `1..capacity` tournent sur les états profonds (`push_carrier`, `clear_carriers`, `carrier_count`, `carriers`, `step_and_fuse`). `fuse_with_carriers` calcule une attention douce adressée par contenu sur les porteurs stockés, suivie d'une injection résiduelle portillonnée :
  $$\alpha_i = \operatorname{softmax}_i\!\left(\frac{\langle W_q h_{\text{cur}},\,\operatorname{RMSNorm}(c_i)\rangle}{\sqrt{D}}\right), \qquad m = \sum_i \alpha_i c_i$$
  $$h_{\text{out}} = h_{\text{cur}} + \sigma\!\left(W_g [h_{\text{cur}};\, m]\right) \odot W_p(m)$$

#### 22. `MobiusAttentionReasoner` (`synop_nn::MobiusAttentionReasoner`)
- **Champs** : `norm: RmsNorm`, `self_attn: UniversalAttention`.
- **Méthodes** : `forward_with_overlay` exécute une auto-attention GQA Pre-RMSNorm avec addition résiduelle $h \leftarrow h + \operatorname{Attn}(\operatorname{RMSNorm}(h))$. Chaque raisonneur possède des paramètres d'attention distincts tout en interrogeant le même pool FFN partagé.

#### 23. `MobiusDecoupledConfig` (`synop_nn::MobiusDecoupledConfig`)
- **Champs** : `d_model`, `d_ff`, `n_heads`, `n_kv_heads`, `num_reasoners` ($M$), `num_memory_experts`, `memory_top_k`, `carrier_capacity`, `qk_norm`, `mask_mode`, `pos_encoding`, `norm_eps`. `standard(...)` définit `carrier_capacity = num_reasoners.max(2) + 1`.

#### 24. `MobiusReasoningOutput` (`synop_nn::MobiusReasoningOutput`)
- **Champs** : `hidden: DenseTensor`, `loop_states: Vec<DenseTensor>` (instantanés après chaque cycle de raisonnement externe), `expert_routing_history: Vec<Vec<usize>>` (sélections d'experts par `(loop, reasoner)`), `carrier_snapshots: Vec<DenseTensor>`.

#### 25. `MobiusDecoupledBlock` (`synop_nn::MobiusDecoupledBlock`)
- **Champs** : `cfg: MobiusDecoupledConfig`, `reasoners: Vec<MobiusAttentionReasoner>`, `shared_memory: Arc<SharedMemoryFfnPool>`, `backward_residual: MobiusBackwardResidual`.
- **Constructeurs et exécution** : `new()` alloue un nouveau pool partagé ; `with_shared_memory()` lie un `Arc<SharedMemoryFfnPool>` partagé extérieurement entre plusieurs blocs. `forward_reasoning` / `forward_reasoning_with_overlay` initialise l'emplacement 0 d'une banque locale de porteurs avec `x`, puis exécute `num_loops` cycles ; dans chaque cycle, chaque raisonneur $r \in 0..M$ exécute **(1)** le raisonnement par auto-attention -> **(2)** le résiduel `shared_memory.query_memory_with_overlay` -> **(3)** `backward_residual.fuse_with_carriers` + insertion dans l'anneau de porteurs.

---

## 6. Couche 3 : Modèles de langage à diffusion discrète (`synop-nn::discrete_diffusion`)

### Ancrage de recherche et mathématiques fondamentales
- **MDLM (`arXiv:2406.07524`, Sahoo et al., NeurIPS 2024)** : Établit la borne ELBO simplifiée et Rao-Blackwellisée de diffusion masquée à état absorbant en temps continu, pondérant l'entropie croisée masquée par $w(t) = |\alpha'_t| / (1 - \alpha_t)$.
- **LLaDA (`arXiv:2502.09992`, Nie et al. 2025)** : Bruit absorbant linéaire $\alpha_t = 1 - t$ avec poids ELBO $1/t$, calendrier de transfert uniforme quotient+reste `get_num_transfer_tokens`, démasquage Low-Confidence et décodage par blocs semi-autorégressif.
- **Dream 7B (`arXiv:2508.15487`, Ye et al. 2025)** : LLM ouvert à diffusion discrète de 7B exploitant la marge de probabilité top-2 (`TopKMargin`) et des calendriers de démasquage basés sur l'entropie.
- **Block Diffusion / BD3-LM (`arXiv:2503.09573`, Arriola et al., ICLR 2025 Oral)** : Partitionne les séquences en blocs — causaux entre blocs (permettant une génération de longueur arbitraire et la mise en cache KV) et bidirectionnels au sein de chaque bloc.
- **TiDAR (`arXiv:2511.08923`, Liu et al. / NVIDIA 2025)** : *"Think in Diffusion, Talk in Autoregression"* — une unique passe avant sous `HybridPrefixBidirectional` vérifie simultanément de manière autorégressive les jetons ébauchés précédemment sur le préfixe propre et ébauche le bloc suivant en parallèle par diffusion masquée, avec un entraînement conjoint AR + Diffusion.

### Décomposition objet par objet (`crates/synop-nn/src/discrete_diffusion.rs`)

| # | Objet | Nature | Chemin exact du module |
| :-: | :--- | :--- | :--- |
| 26 | `token_distribution_entropy` | `fn` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 27 | `DiscreteNoiseSchedule` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 28 | `RemaskPolicy` | `enum` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 29 | `UnmaskStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 30 | `TiDarJointLossReport` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 31 | `TiDarDualStepOutcome` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |
| 32 | `DiscreteDiffusionScheduler` | `struct` | `crates/synop-nn/src/discrete_diffusion.rs` |

#### 26. `token_distribution_entropy` (`synop_nn::token_distribution_entropy`)
- Calcule l'entropie de Shannon exacte en nats ($H(p) = -\sum_v p_v \ln p_v$) en `f64` via `synop_math::probability::shannon_entropy` et la convertit en `f32`.

#### 27. `DiscreteNoiseSchedule` (`synop_nn::DiscreteNoiseSchedule`)
- **Variantes** : `LinearMask { min_t }`, `CosineMask { min_t }`, `LogLinear { eps }`.
- **Méthodes** :
  - `mask_prob(t)` : retourne $t$ (`LinearMask`), $1 - \cos^2(\frac{\pi}{2} t)$ (`CosineMask`), ou $\varepsilon + (1 - \varepsilon) t$ (`LogLinear`).
  - `elbo_weight(t)` : poids d'importance ELBO exact en temps continu $1/t$ (`LinearMask`), $\operatorname{clamp}(\frac{\pi \sin(\frac{\pi}{2}t)\cos(\frac{\pi}{2}t)}{1 - \cos^2(\frac{\pi}{2}t)}, 0.1, 100.0)$ (`CosineMask`), ou $\frac{1}{\varepsilon + (1-\varepsilon)t}$ (`LogLinear`).

#### 28. `RemaskPolicy` (`synop_nn::RemaskPolicy`)
- **Variantes** :
  - `LowConfidence` : mode phare de LLaDA — démasque les $k$ positions ayant la probabilité maximale la plus élevée.
  - `TopKMargin` : Dream/DiffusionGemma — démasque les $k$ positions ayant la plus grande marge top-2 $p_{(1)} - p_{(2)}$.
  - `EntropyThreshold { max_entropy, min_unmask_per_step }` : démasquage parallèle adaptatif de tous les jetons masqués d'entropie $\le \text{max\_entropy}$ (plancher garanti `min_unmask_per_step`).
  - `Random` : démasquage aléatoire uniforme sans état `Philox4x32`.
  - `SemiArBlock { block_size }` : achève le bloc incomplet le plus à gauche de longueur `block_size` via `LowConfidence` avant d'avancer le cache KV au niveau des blocs.

#### 29. `UnmaskStepOutcome` (`synop_nn::UnmaskStepOutcome`)
- **Champs** : `next_tokens: Vec<Vec<u32>>`, `confidences: Vec<Vec<f32>>`, `newly_unmasked_total: usize`, `remaining_masks_total: usize`.

#### 30. `TiDarJointLossReport` (`synop_nn::TiDarJointLossReport`)
- **Champs** : `total_loss`, `ar_prefix_ce`, `diffusion_block_ce`, `masked_tokens_evaluated`.

#### 31. `TiDarDualStepOutcome` (`synop_nn::TiDarDualStepOutcome`)
- **Champs** : `accepted_count: usize`, `committed_tokens: Vec<u32>` (jetons acceptés + 1 jeton AR bonus/corrigé garanti), `next_draft_block: Vec<u32>`, `next_draft_confidences: Vec<f32>`.

#### 32. `DiscreteDiffusionScheduler` (`synop_nn::DiscreteDiffusionScheduler`)
- **Champs et préréglages** : `mask_token_id: u32`, `vocab_size: usize`, `schedule: DiscreteNoiseSchedule`, `remask_policy: RemaskPolicy`, `temperature: f32`. Préréglages : `llada_default`, `diffusion_gemma_default`, `tidar_default`.
- **Méthodes et invariants de déterminisme** :
  - `get_num_transfer_tokens(n_masked, steps)` : budget exact uniforme quotient+reste de LLaDA (`base + (i < rem)`).
  - `forward_corrupt_tokens` / `forward_corrupt_batch` : corruption sans état `Philox4x32` de la Couche 0 séparée par domaine (`RngDomain::DLM_CORRUPT`) garantissant au moins 1 jeton de suffixe masqué lorsque `t > 0` via l'échantillonnage sans biais de Lemire (`sample_bounded_u64`).
  - `compute_masked_diffusion_elbo_loss` : objectif exact $\mathcal{L} = \frac{w(t)}{|\mathcal{M}_t|}\sum_{i \in \mathcal{M}_t} -\ln p_\theta(x_0^i \mid x_t)$.
  - `compute_tidar_joint_loss` : perte conjointe $\lambda_{\text{ar}} \mathcal{L}_{\text{AR}}([0..P-1]) + \lambda_{\text{diff}} w(t) \mathcal{L}_{\text{diff}}([P..S])$.
  - `reverse_unmask_step` : invoque `dlm_token_confidence_fwd` de la Couche 1, échantillonne via `sample_gumbel_max_logits` avec suppression pré-softmax de `[MASK]` (`RngDomain::DLM_SAMPLE`), et applique `remask_policy`.
  - `tidar_verify_and_draft_step` : effectue un échantillonnage par rejet sans perte `Philox4x32` 53 bits (`RngDomain::SPEC_VERIFY`) avec échantillonnage résiduel exact de Leviathan (`sample_lossless_residual_f64`) sur les positions de préfixe $[0..P)$ et échantillonne simultanément le bloc d'ébauche par diffusion parallèle suivant sur les positions de suffixe $[P..S)$ au cours de la même passe avant.

---

## 7. Couche 3 : SPI d'ébauche spéculative et NAVER DLoop (`synop-nn::speculative_draft`)

### Ancrage de recherche et mathématiques fondamentales
- **Speculative Decoding (`arXiv:2211.17192`, Leviathan et al., ICML 2023 ; `arXiv:2302.01318`, Chen et al. 2023)** : Accepte le jeton d'ébauche $x_k$ avec la probabilité $\min(1, p(x_k)/q(x_k))$ et rééchantillonne en cas de rejet selon $\operatorname{norm}(\max(0, p - q))$, garantissant une préservation exacte au bit près de la distribution cible avec une espérance de jetons acceptés $E[A(L)] = 1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} \alpha_j$.
- **Multi-Token Prediction (`arXiv:2404.19737`, Gloeckle et al., ICML 2024 ; `arXiv:2412.19437`, DeepSeek-V3)** : DeepSeek-V3 enchaîne des modules MTP séquentiels $h^{(k)} = \operatorname{MTP}_k(\operatorname{RMSNorm}(h^{(k-1)}), \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k})))$ partageant `embed_tokens` et `lm_head` à la fois pour la perte auxiliaire d'entraînement et l'ébauche multi-jetons.
- **DFlash (`arXiv:2602.06036`, Chen, Liang & Liu, UCSD 2026)** : Remplace l'ébauche autorégressive séquentielle par un générateur d'ébauches léger par diffusion par blocs non causale en 1 passe, conditionné par **injection KV multi-couches du modèle cible (Target Multi-Layer KV Injection)** (`drafter_forward_passes == 1`).
- **DSpark (`arXiv:2607.05147`, Cheng, Yu, Shao et al., PKU / DeepSeek-AI 2026)** : Couple un générateur d'ébauches RNN portillonné semi-autorégressif compact à une **tête de confiance d'acceptation calibrée** et à un **ordonnanceur conscient du matériel** choisissant la longueur de vérification optimale $L^\star = \arg\max_L \frac{E[A(L)]}{T_{\text{draft}}(L) + T_{\text{ver}}(L)}$.
- **NAVER AI Lab DLoop (`arXiv:2610.07659`, Gu, Heo, Jun, Kang, Lee, Yun & Han, oct. 2026)** : Élimine les vérifications cibles redondantes lorsque les modèles d'ébauche présentent une forte acceptation en **enchaînant plusieurs étapes d'ébauche consécutives non vérifiées** via le propre état caché final du drafter $\tilde{h}$ tant que la confiance d'étape $c_s \ge \tau$, combiné à un **entraînement sensible aux boucles** sans paramètre supplémentaire sur des déroulements auto-cachés non vérifiés (accélération sans perte de 5%–41% sur EAGLE-3, DFlash, Domino, DSpark et MTP).

### Décomposition objet par objet (`crates/synop-nn/src/speculative_draft.rs`)

| # | Objet | Nature | Chemin exact du module |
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
- **Variantes** : `MtpChain`, `DFlashBlockDiffusion`, `DSparkConfidence`. Associé à `SpecDraftStrategy` de la Couche 5 dans `FrontierSpeculativeBridge::strategy_descriptor`.

#### 34. `DraftContext` (`synop_nn::DraftContext`)
- **Champs** : `last_hidden: DenseTensor` (`[B, D]`), `anchor_tokens: Vec<u32>` (`[B]`), `target_layer_contexts: Vec<DenseTensor>` (`[L_sel][B, S_ctx, D]` pour l'injection de contexte multi-couches DFlash/EAGLE-3).

#### 35. `DraftProposal` (`synop_nn::DraftProposal`)
- **Champs** : `kind: DrafterKind`, `draft_tokens: Vec<Vec<u32>>`, `draft_probs: Vec<Vec<f32>>`, `step_confidences: Vec<Vec<f32>>`, `drafter_forward_passes: usize`, `draft_logits: Option<DenseTensor>` (`[B, K, V]`), et `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$, permettant l'enchaînement d'étapes DLoop sans paramètre supplémentaire).

#### 36. `VerificationLengthScheduler` (`synop_nn::VerificationLengthScheduler`)
- **Méthodes du trait** : `scheduler_name()`, `min_draft_len()`, `max_draft_len()`, `should_stop_drafting(step_confidences)`, `choose_verify_length(step_confidences)`. Sûreté d'objet vérifiée à la compilation via `const _: Option<&dyn VerificationLengthScheduler> = None`.

#### 37. `StaticVerificationScheduler` (`synop_nn::StaticVerificationScheduler`)
- **Champs et comportement** : `draft_len: usize` fixe ; arrête l'ébauche à `draft_len.max(1)` et vérifie `step_confidences.len().min(draft_len).max(1)`.

#### 38. `HardwareAwareConfidenceScheduler` (`synop_nn::HardwareAwareConfidenceScheduler`)
- **Champs (par défaut)** : `min_len = 1`, `max_len = 16`, `target_base_latency = 1.0`, `target_per_token_latency = 0.04`, `draft_per_token_latency = 0.06`, `survival_stop_threshold = 0.25`.
- **Invariant mathématique** : Interrompt l'ébauche dès que la survie cumulée $\prod_j c_j < \tau_{\text{stop}}$ (`should_stop_drafting`), et choisit la longueur de vérification maximisant exactement le débit :
  $$L^\star = \arg\max_{L \in [L_{\min}, L_{\max}]} \frac{1 + \sum_{k=1}^{L} \prod_{j=0}^{k-1} c_j}{t_0 + (t_{\text{ver}} + t_{\text{draft}}) L}$$

#### 39. `SpeculativeDrafter` (`synop_nn::SpeculativeDrafter`)
- **Méthodes du trait** : `drafter_name()`, `drafter_kind()`, `vocab_size()`, `d_model()`, `max_draft_tokens()`, `propose_draft(ctx, draft_ctx, scheduler, prefix, overlay) -> ComputeResult<DraftProposal>`. Sûreté d'objet garantie à la compilation.

#### 40. `MtpDepthHead` (`synop_nn::MtpDepthHead`)
- **Champs et passe avant** : `norm_hidden: RmsNorm`, `norm_embed: RmsNorm`, `fuse_proj: Linear` (`2D -> D`), `refine_proj: Linear` (`D -> D`). `step()` calcule `cat = concat_last_dim_2d_fwd(RMSNorm(h_prev), RMSNorm(tok_emb))`, `fused = fuse_proj(cat)`, et retourne `fused + refine_proj(SiLU(fused))`.

#### 41. `MtpModuleChain` (`synop_nn::MtpModuleChain`)
- **Champs** : `d_model`, `vocab_size`, `depth`, `loss_weight`, `shared_embed: Embedding`, `shared_lm_head: Linear`, `heads: Vec<MtpDepthHead>`.
- **Méthodes** : `compute_mtp_training_loss` évalue l'entropie croisée auxiliaire DeepSeek-V3 sur tous les horizons de prédiction `depth` (pondérée par `loss_weight`), en retournant `(weighted_mean_ce, per_depth_ce)`. Implémente `SpeculativeDrafter` avec décodage argmax GPU `dlm_token_confidence_fwd`, arrêt anticipé via `scheduler` et `final_hidden = Some(h_cur)`.

#### 42. `DFlashBlockDiffusionDrafter` (`synop_nn::DFlashBlockDiffusionDrafter`)
- **Champs** : `d_model`, `vocab_size`, `block_len`, `num_injected_layers`, `mask_slot_emb: DenseTensor` (`[block_len, D]`), `kv_inject_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `ffn_up`, `ffn_down`, `lm_head`, `norm`.
- **Invariant d'exécution** : Calcule la moyenne d'au plus `num_injected_layers` tenseurs issus de `draft_ctx.target_layer_contexts` à travers `kv_inject_proj`, construit des requêtes masquées parallèles `anchor_hidden[:, None, :] + mask_slot_emb[:K, :]`, et exécute **une unique passe** `block_diffusion_attn_fwd(..., BlockDiffMaskTag::Bidirectional, ...)` de la Couche 1 sur les clés/valeurs concaténées `[k_tgt; k_blk]` / `[v_tgt; v_blk]` (`drafter_forward_passes == 1`), tronque via `scheduler.choose_verify_length`, et exporte `final_hidden` depuis le dernier emplacement conservé.

#### 43. `DSparkConfidenceDrafter` (`synop_nn::DSparkConfidenceDrafter`)
- **Champs** : `d_model`, `low_rank`, `vocab_size`, `max_steps`, `embed`, `init_proj`, `emb_down`, `gate_proj`, `cand_proj`, `out_up`, `lm_head`, `confidence_head` (`low_rank -> 1`), `confidence_bias` (par défaut `0.5`, constructeur `with_confidence_bias`).
- **Récurrence** : Maintient un état compact de bas rang $s_k \in \mathbb{R}^r$ via $g_k = \sigma(W_g[s_{k-1}; e_k])$, $\tilde{s}_k = \operatorname{SiLU}(W_u[s_{k-1}; e_k])$, $s_k = (1 - g_k)s_{k-1} + g_k \tilde{s}_k$ ; prédit la confiance calibrée $c_k = \sigma(w_c^\top s_k + b_c)$ et le jeton suivant via `out_up -> lm_head` ; vérifie `scheduler.should_stop_drafting` à chaque étape ; exporte `final_hidden = last_h_up`.

#### 44. `DLoopConfidenceMetric` (`synop_nn::DLoopConfidenceMetric`)
- **Variantes** :
  - `SumLogProb` *(par défaut)* : $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$.
  - `MeanLogProb` : $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, 10^{-7})) \le 0$.
  - `ProductProb` : $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$.

#### 45. `dloop_stage_confidence` (`synop_nn::dloop_stage_confidence`)
- Évalue `DLoopConfidenceMetric` en précision `f64` pour la stabilité numérique, en rejetant les tranches vides, les NaN/Inf ou les probabilités négatives.

#### 46. `DLoopConfig` (`synop_nn::DLoopConfig`)
- **Champs (par défaut)** : `max_draft_loops = 4`, `max_total_draft_tokens = 32`, `confidence_threshold = -0.5` ($\iff \prod q_i \ge e^{-0.5} \approx 0.6065$ sous `SumLogProb`), `metric = SumLogProb`, `loop_aware_stage_weights: Vec<f32>`. Méthodes : `validate()`, `effective_stage_weights(num_stages)`.

#### 47. `DLoopStageRecord` (`synop_nn::DLoopStageRecord`)
- **Champs** : `stage_index`, `tokens_proposed`, `confidence_score` (minimum synchronisé sur le lot), `continued_loop: bool`.

#### 48. `DLoopLoopedProposal` (`synop_nn::DLoopLoopedProposal`)
- **Champs** : `proposal: DraftProposal`, `stages: Vec<DLoopStageRecord>`, `stages_executed: usize`, `saved_target_verifies: usize` (`stages_executed.saturating_sub(1)`), `stopped_by_confidence_gate: bool`.

#### 49. `DLoopLoopAwareLossReport` (`synop_nn::DLoopLoopAwareLossReport`)
- **Champs** : `per_stage_ce_loss: Vec<f32>`, `weighted_total_loss: f32`, `per_stage_mean_confidence: Vec<f32>`, `stages_trained: usize`.

#### 50. `compute_dloop_loop_aware_loss` (`synop_nn::compute_dloop_loop_aware_loss`)
- Calcule l'entropie croisée log-softmax accumulée en `f64` sur les logits de déroulement multi-étapes non vérifiés `[B, K_s, V]` ou `[N_s, V]` et les cibles de vérité terrain `stage_targets` :
  $$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$
  avec validation stricte contre les entrées vides, les cibles hors vocabulaire, les logits non finis ou un poids total nul.

#### 51. `DLoopSpeculativeDrafter<D: SpeculativeDrafter>` (`synop_nn::DLoopSpeculativeDrafter`)
- **Champs** : `pub inner: D`, `pub config: DLoopConfig` (zéro poids entraînable supplémentaire).
- **Méthodes** :
  - `new(inner, config)` : valide la configuration et enveloppe tout `SpeculativeDrafter`.
  - `propose_looped_draft` : enchaîne jusqu'à `max_draft_loops` étapes bornées par `max_total_draft_tokens`, conditionne la poursuite au minimum sur le lot `dloop_stage_confidence >= confidence_threshold`, et transmet `stage_prop.final_hidden` ($\tilde{h}$) ainsi que les derniers jetons ébauchés à l'étape suivante tout en conservant les `target_layer_contexts` vérifiés sans aucun appel au modèle cible.
  - `run_loop_aware_training_rollout` : exécute inconditionnellement `num_stages` étapes non vérifiées enchaînées (exposant le drafter à ses propres états auto-générés $\tilde{h}$) et évalue `compute_dloop_loop_aware_loss`.
  - Implémente `SpeculativeDrafter`, rendant `DLoopSpeculativeDrafter<D>` directement compatible avec `FrontierSpeculativeBridge` de la Couche 5.

*(Note sur Medusa et EAGLE/EAGLE-2/EAGLE-3 : À la Couche 3, `speculative_draft.rs` implémente les modules générateurs d'ébauches `MTP`, `DFlash`, `DSpark` et `DLoop`, tandis que l'ébauche arborescente multi-têtes Medusa et les arbres d'ébauche dynamiques EAGLE / EAGLE-2 / EAGLE-3 sont des descripteurs de stratégie de première classe et des contrats de vérification arborescente à la Couche 5 dans `synop-serve::exec::spec_and_lora` — documentés à la Section 8.3.)*

---

## 8. Couche 5 : Accélération du service bouclé, allocation KV récurrente et pont spéculatif (`synop-serve`)

### 8.1 Moteur d'accélération bouclée conscient du matériel (`crates/synop-serve/src/exec/cross_loop.rs`)

- **Articles** :
  - **Continuous Depth Batching (CDB)** (*Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching*, Schwethelm, Rueckert & Kaissis, août 2026, `arXiv:2608.09444`) : la granularité d'ordonnancement par pas de boucle élimine les bulles de lot causées par les sorties anticipées ACT hétérogènes.
  - **Parallel Loop Transformer (PLT)** (Wu et al. / ByteDance Seed, oct. 2025, `arXiv:2510.24824`) : le parallélisme inter-boucles (Cross-Loop Parallelism) fusionne des étapes de boucle hétérogènes au sein d'une unique passe à poids partagés.
  - **WaveFront Decoding (WFD)** (Ha & Kim, sept. 2026, `arXiv:2609.23033`) & **LoopFold** (Song, Zeng, Hao et al., oct. 2026, `arXiv:2610.35556`) : le pliage en front d'onde diagonal ordonnance les paires $(t, k)$ le long des anti-diagonales $t + k = d$, réduisant les passes séquentielles de lecture des poids HBM de $T \cdot K$ à $T + K - 1$ tout en préservant les dépendances causales strictes entre jetons et entre boucles.
  - **LoopCache** (*LoopCache: Accelerating Long-Context Self-Speculative Decoding for Looped Transformers*, Fu, Huang, Qiu et al., nov. 2026, `arXiv:2611.24301`) : l'alignement cyclique des emplacements KV co-exécute les jetons `Draft` et `Verify` en attente partageant un emplacement de cycle KV récurrent en une seule passe HBM, évitant une explosion $R\times$ du trafic KV.
  - **Spécification CUDA L2 Persistence** : guide le dimensionnement de la résidence matérielle L2 et de la marge réservée persistante ($\min(\text{max\_persisting}, 0.9 \cdot \text{L2})$).

| # | Objet | Nature | Chemin exact du module |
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
- **Champs** : `name`, `l2_bytes`, `max_persisting_l2_bytes`, `max_window_bytes`, `hbm_bandwidth_gbps`, `l2_bandwidth_gbps`.
- **Préréglages et méthodes** : Profils `const fn` intégrés : `h100_sxm()` (50 MiB L2 / 38 MiB persistant / 3,350 GB/s HBM / 12 TB/s L2), `rtx_4090()` (72 / 54 MiB), `rtx_5090()` (96 / 72 MiB), `rtx_a6000_ada()` (96 / 72 MiB), `blackwell_b200()` (126 / 96 MiB / 8 TB/s HBM / 24 TB/s L2). Prend également en charge `custom(...)`, `from_hal_capabilities(&L2CacheCapabilities, ...)`, `validate()`, et `safe_persisting_l2_budget() = min(max_persisting_l2_bytes, 90% * l2_bytes)`.

#### 53. `LoopedWorkingSetSpec`
- **Champs** : `core_layers`, `dense_params_per_core_layer`, `active_experts_per_loop`, `params_per_expert`, `bits_per_weight`, `supports_micro_loop`, `max_loops`.
- **Méthodes** : `validate()`, `total_active_params() -> ServeResult<u128>` protégé contre le dépassement, `total_working_set_bytes()`, et `single_layer_bytes()` amorti.

#### 54. `LoopedExecutionStrategy`
- **Variantes** :
  - `L2PinnedWholeBlock { working_set_bytes, pin_window_bytes, hit_ratio }` : l'intégralité du cœur quantifié tient dans le budget L2 persistant sûr.
  - `L2PinnedMicroLoop { chunk_layers, chunk_bytes, pin_window_bytes, hit_ratio }` : des segments micro-boucles de 1–2 couches s'épinglent en L2 (`MAX_MICRO_LOOP_CHUNK_LAYERS = 2`).
  - `HbmBoundCrossLoopAndSelfSpec { working_set_bytes, l2_overflow_ratio, recommended_draft_loops, recommended_verify_tokens }` : repli limité par la HBM recommandant `draft_loops = 1` et une largeur de vérification `4` / `6` / `8` ajustée selon `l2_overflow_ratio`.

#### 55. `LoopedL2Plan`
- **Champs** : `strategy`, `total_core_working_set_bytes`, `single_layer_bytes`, `l2_fit_ratio`, `estimated_l2_hit_fraction`, `persisting_l2_request_bytes`.
- **Pont inter-couches (`try_pin_buffer`)** : Sonde en direct `ctx.device().l2_cache_capabilities()`, applique `set_persisting_l2_cache_size`, construit `L2AccessPolicyWindow::persisting`, et retourne `Option<StreamL2PinGuard<'a>>` (retourne proprement `None` sur CPU ou pour les plans limités par la HBM).

#### 56. `LoopedL2ResidencyPlanner`
- **Méthode** : `plan(hw, ws) -> ServeResult<LoopedL2Plan>` résout de manière déterministe la hiérarchie de stratégies à 3 niveaux ci-dessus et calcule `estimated_l2_hit_fraction = ((K - 1) / K) * hit_ratio`.

#### 57. `HaltDecision`
- **Variantes** : `Continue`, `HaltedByAct`, `HaltedByBudget`, `SkippedByEngram`.

#### 58. `CrossLoopTokenSlot`
- **Champs** : `slot_id`, `seq_id`, `token_pos`, `current_loop`, `min_loops`, `target_loops`, `cum_halt_prob`, `halted`, `engram_bypassed`.

#### 59. `CrossLoopWave`
- **Champs** : `active_slots`, `seq_ids`, `loop_indices`, `target_loops`, `distinct_loop_stages`, `hbm_weight_reads_without_cross_loop` (`= distinct_loop_stages`), `hbm_weight_reads_with_cross_loop` (`= 1`), `weight_reuse_factor`.

#### 60. `CrossLoopCompactionReport`
- **Champs** : `active_before`, `halted_by_act`, `halted_by_budget`, `skipped_by_engram`, `active_after`, `mean_effective_loops`, `hbm_read_reduction_fraction`.

#### 61. `CrossLoopSchedulerStats`
- **Champs** : Compteurs cumulatifs pour `total_enqueued`, `active_slots`, `completed_slots`, `waves_executed`, `total_naive_hbm_weight_reads`, `total_actual_hbm_weight_reads`, `cumulative_weight_reuse_factor`, totaux de répartition des arrêts, `mean_effective_loops`, et `token_loop_reduction_fraction`.

#### 62. `DynamicHaltingCompactor`
- **Champs et méthodes** : `halting_threshold`, `engram_skip_threshold` (tous deux validés dans `(0, 1]`). `should_engram_bypass(engram_confidence)` marque les correspondances de table N-grammes Engram à haute confiance (`>= engram_skip_threshold`) afin de contourner les boucles profondes (`target_loops = min_loops`). `evaluate_slot_step(slot, step_halt_prob)` incrémente `current_loop`, accumule `cum_halt_prob`, et retourne la `HaltDecision` exacte. `compact_active_slot_ids(slots)` retourne les identifiants contigus des emplacements survivants.

#### 63. `CrossLoopBatchScheduler`
- **Méthodes** : `new(halting_threshold, engram_skip_threshold)`, `enqueue_token`, `enqueue_token_at_loop` (prend en charge l'admission décalée en milieu de boucle), `next_cross_loop_wave`, `step_wave_and_compact` (vérifie l'absence d'emplacements dupliqués ou arrêtés, fait avancer tous les emplacements, enregistre les lectures de poids HBM naïves vs unifiées), `take_completed_slots`, `active_slots`, `telemetry_summary`.

#### 64. `PendingDepthToken`
- **Champs** : `seq_id`, `token_pos`, `min_loops`, `target_loops`, `engram_confidence: Option<f32>`.

#### 65. `CdbStepReport`
- **Champs** : `wave: CrossLoopWave`, `compaction: CrossLoopCompactionReport`, `newly_completed`, `refilled_slot_ids`, `active_after_refill`, `waiting_remaining`, `step_slot_utilization`, `cumulative_slot_utilization_ratio`, `refills_performed_total`, `bubbles_avoided_total`.

#### 66. `CdbStats`
- **Champs** : `max_active_slots`, `total_loop_steps`, `active_slots`, `waiting_tokens`, `completed_tokens`, `slot_utilization_ratio`, `refills_performed`, `bubbles_avoided`, `total_naive_hbm_reads`, `total_actual_hbm_reads`, `cumulative_weight_reuse_factor`.

#### 67. `ContinuousDepthBatcher`
- **Mécanisme central (`arXiv:2608.09444`)** : Maintient un nombre fixe d'emplacements actifs (`max_active_slots`) et une file d'attente FIFO `waiting_queue`. `submit_token` admet immédiatement si la capacité est disponible (`Ok(true)`) ou met en file (`Ok(false)`). `step_cdb_wave(step_halt_probs)` fait avancer une vague GEMM à poids partagés, compacte les jetons arrêtés et **réalloue immédiatement les emplacements libérés depuis `waiting_queue` à `current_loop = 0`**, de sorte que les jetons survivants à `loop + 1` s'exécutent conjointement avec les jetons nouvellement admis lors de la vague suivante sans aucune bulle au niveau des itérations. Expose également `peek_next_wave`, `is_idle`, `active_slots` et `stats`.

#### 68. `LoopFoldEntry`
- **Champs** : `token_idx: usize`, `loop_idx: usize` — cellule d'exécution atomique `(t, k)` au sein d'un front d'onde diagonal.

#### 69. `LoopFoldWave`
- **Champs** : `wave_step: usize`, `pairs: Vec<LoopFoldEntry>` — paires `(t, k)` mutuellement indépendantes exécutées en une unique passe GEMM à poids partagés.

#### 70. `LoopFoldSchedule`
- **Champs et vérification des invariants** : `total_tokens`, `num_loops`, `naive_sequential_stages` ($T \cdot K$), `folded_stages`, `stage_reduction_factor`, `waves`. `verify_causal_ordering()` prouve formellement que chaque `(t, k)` apparaît exactement une fois et satisfait à la fois la causalité entre jetons $\text{wave}(t-1, k) < \text{wave}(t, k)$ et la causalité entre boucles $\text{wave}(t, k-1) < \text{wave}(t, k)$.

#### 71. `LoopFoldPlanner`
- **Méthode** : `plan(num_tokens, num_loops, max_fold_width) -> ServeResult<LoopFoldSchedule>` partitionne les cellules le long des anti-diagonales $t + k = d \in [0, T + K - 2]$ (découpées par tranches si `max_fold_width` est défini), réduisant les passes séquentielles de poids de $T \cdot K$ à $T + K - 1$ même à taille de lot 1. Exécuté en direct dans `Dory2Llm::forward_loop_folded_prefill`.

#### 72. `LoopCacheTokenRole`
- **Variantes** : `Draft { seq_id, token_pos, loop_idx }` et `Verify { seq_id, token_pos, loop_idx }`, avec des accesseurs `const fn` (`seq_id`, `token_pos`, `loop_idx`, `is_draft`, `is_verify`).

#### 73. `LoopCacheAlignedBatch`
- **Champs** : `cycle_slot`, `draft_items`, `verify_items`, `total_tokens`, `shared_hbm_reads` (`= 1`), `saved_passes` (nombre de passes distinctes `(role, loop_idx)` fusionnées moins 1).

#### 74. `LoopCacheCycleBatcher`
- **Mécanisme central (`arXiv:2611.24301`)** : Construit via `new(cycle_period)` ou `from_recurrent_kv_mode(mode, max_loops)` (`cycle_period = 1` pour `LastLoop`, `K` pour `PerLoop`). `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period`. `push` / `push_all` placent en file les jetons `Draft` et `Verify` en attente ; `build_aligned_batches` et `drain_aligned_batches` les regroupent de manière déterministe par `cycle_slot` (via `BTreeMap`) en vagues `LoopCacheAlignedBatch` co-exécutées partageant une seule lecture HBM des poids et du cycle KV.

#### 75. `LoopedRooflineInput`
- **Champs** : `hw: GpuL2HardwareProfile`, `ws: LoopedWorkingSetSpec`, `batch_size`, `mean_effective_loops`, `self_spec_draft_loops`, `self_spec_verify_len`, `self_spec_expected_accepted`, `latent_cot_token_reduction` ($\in [0, 1)$, par exemple `0.44` pour la réduction de 44% de la longueur CoT de Dory 2.0).

#### 76. `LoopedRooflineReport`
- **Champs** : `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps`, `time_to_solution_speedup`, `l2_plan: LoopedL2Plan`.

#### 77. `LoopedTpsRooflineEstimator`
- **Méthode** : `estimate(&LoopedRooflineInput) -> ServeResult<LoopedRooflineReport>`. Modélise le chargement froid HBM de la boucle 1 plus les boucles répétées $2 \dots K$ réparties selon `hit_ratio` L2, l'amortissement auto-spéculatif ébauche+vérification ($1 + E[A]$ jetons par cycle), l'amortissement par lot inter-boucles (`batch_size`), le temps de bande passante HBM + L2 $t_{\text{tok}} = \frac{B_{\text{HBM}}}{\text{BW}_{\text{HBM}}} + \frac{B_{\text{L2}}}{\text{BW}_{\text{L2}}}$, et la compression CoT latente ($\text{TTS Speedup} = \frac{\text{Decode TPS Speedup}}{1 - r_{\text{CoT}}}$).

---

### 8.2 Allocation KV récurrente et retour arrière atomique (`crates/synop-serve/src/{exec/composable_kv, core/kv}/`)

| # | Objet | Nature | Chemin exact du module |
| :-: | :--- | :--- | :--- |
| 78 | `RecurrentKvCacheMode` | `enum` | `crates/synop-serve/src/exec/composable_kv/spec.rs` |
| 79 | `ComposableKvCache::rewind_layer_sequence` | `fn` | `crates/synop-serve/src/exec/composable_kv/cache.rs` |
| 80 | `KvRewindReceipt` | `struct` (32B POD) | `crates/synop-serve/src/core/kv/types.rs` |
| 81 | `KvCacheManager::rewind_sequence_pages` | `fn` | `crates/synop-serve/src/core/kv/manager.rs` |

#### 78. `RecurrentKvCacheMode` (`synop_serve::RecurrentKvCacheMode`)
- **Variantes** :
  - `PerLoop` *(par défaut)* : alloue des emplacements KV indépendants par boucle récurrente (`effective_loop_slots(K) = K.max(1)` — VRAM en $O(K)$).
  - `LastLoop` : politique KV plate de Dory 2.0 — partage un unique emplacement KV par couche d'attention récurrente sur l'ensemble des $K$ passes (`effective_loop_slots(K) = 1` — VRAM en $O(1)$).
- **Méthodes** : `from_str_name`, `as_str`, `effective_loop_slots`. Paramètre directement `LoopCacheCycleBatcher::from_recurrent_kv_mode` et `Dory2Llm`.

#### 79. `ComposableKvCache::rewind_layer_sequence`
- **Signature** : `rewind_layer_sequence(&mut self, ctx, seq_id, layer_idx, new_len) -> ServeResult<()>`.
- **Invariant** : Rembobine **uniquement** `layer_idx` jusqu'à `new_len` sur les dispositions Paged, Linear/Flash, AttentionSink et DuoAttention sans toucher aux autres couches ni à `seen_len`, en libérant proprement les blocs paginés récupérés vers `paged_pools[layer_idx].free_blocks`. Permet les écrasements des itérations intermédiaires en mode `LastLoop` dans `Dory2Llm`.

#### 80. `KvRewindReceipt` (`synop_serve::KvRewindReceipt`)
- **Disposition** : POD `#[repr(C)]` exact sur 32 octets (`seq_id_raw`, `reclaimed_bytes`, `previous_token_len`, `committed_token_len`, `reclaimed_immediately_pages`, `deferred_pinned_pages`). Rapporte la récupération immédiate par opposition à la récupération différée des pages épinglées DMA lors d'un rejet spéculatif.

#### 81. `KvCacheManager::rewind_sequence_pages`
- **Signature** : `rewind_sequence_pages(&self, seq_id: SeqId, target_token_len: u32) -> ServeResult<KvRewindReceipt>`.
- **Invariant** : Tronque atomiquement les pages des jetons spéculatifs rejetés tout en respectant les épinglages DMA `PageLeaseGuard` actifs via `KvBlockTable::truncate_to_tokens`.

---

### 8.3 Coordinateur de service spéculatif, stratégies Medusa/EAGLE et pont L3-vers-L5 (`crates/synop-serve/src/{exec/spec_and_lora.rs, speculative_bridge.rs}`)

- **Articles** : Speculative Decoding (`arXiv:2211.17192`, `arXiv:2302.01318`), Medusa (`arXiv:2401.10774`), EAGLE (`arXiv:2401.15077`), EAGLE-2 (`arXiv:2406.16858`), EAGLE-3 (`arXiv:2503.01840`), MTP (`arXiv:2404.19737`, `arXiv:2412.19437`), DFlash (`arXiv:2602.06036`), DSpark (`arXiv:2607.05147`), TiDAR (`arXiv:2511.08923`), Dory 2.0 `SelfLoopDraft` et NAVER DLoop (`arXiv:2610.07659`).

| # | Objet | Nature | Chemin exact du module |
| :-: | :--- | :--- | :--- |
| 82 | `SpecDraftStrategy` | `enum` (10 variantes) | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 83 | `SpecTreeCandidate` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 84 | `SpecVerifyOutcome` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 85 | `SpeculativeDecodeCoordinator` | `struct` | `crates/synop-serve/src/exec/spec_and_lora.rs` |
| 86 | `FrontierSpeculativeBridge` | `struct` | `crates/synop-serve/src/speculative_bridge.rs` |

#### 82. `SpecDraftStrategy` (`synop_serve::SpecDraftStrategy`)
- **Les 10 variantes validées** :
  1. `DraftModel { draft_role, max_draft_tokens }` — modèle d'ébauche auxiliaire Leviathan/Chen.
  2. `MedusaHeads { num_heads, top_k_per_head, max_tree_nodes }` — attention arborescente multi-têtes Medusa (`arXiv:2401.10774`).
  3. `EagleTree { draft_role, tree_depth, top_k_branch, max_tree_nodes }` — arbres d'ébauche au niveau des caractéristiques et dynamiques EAGLE / EAGLE-2 / EAGLE-3 (`arXiv:2401.15077`, `2406.16858`, `2503.01840`).
  4. `PromptNgram { min_ngram, max_ngram, max_draft_tokens }` — spéculation par recherche de N-grammes dans le prompt.
  5. `MtpChain { depth }` — chaîne MTP DeepSeek-V3 / Gloeckle.
  6. `DFlashBlockDiffusion { block_len, injected_layers }` — diffusion par blocs non causale en 1 passe DFlash.
  7. `DSparkConfidence { min_draft_tokens, max_draft_tokens }` — ordonnancement par confiance calibrée DSpark.
  8. `TiDarSelfDraft { draft_block_len }` — double vérification AR + ébauche par diffusion en 1 passe TiDAR.
  9. `SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }` — auto-spéculation bouclée sur un seul checkpoint (`1 <= draft_loops < target_loops`).
  10. `DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }` — bouclage filtré par confiance NAVER DLoop (`-500` millinats $= -0.5$ nats `SumLogProb`).
- **Méthodes** : `validate()`, `max_candidate_nodes()`.

#### 83. `SpecTreeCandidate` (`synop_serve::SpecTreeCandidate`)
- **Champs** : `req_id`, `seq_id`, `token_ids`, `parent_indices: Vec<i16>` (topologie arborescente arbitraire pour Medusa/EAGLE-2 ou chaîne linéaire `-1, 0, 1, ...`), `depths: Vec<u8>`, `draft_probs`, `kv_len_before_draft`, `state_snapshot: Option<StateSnapshotToken>` (pour le retour arrière CoW atomique SSM/GDP). Méthodes : `validate()`, `is_linear_chain()`.

#### 84. `SpecVerifyOutcome` (`synop_serve::SpecVerifyOutcome`)
- **Champs et méthodes** : `req_id`, `seq_id`, `accepted_tokens`, `bonus_token`, `proposed_count`, `accepted_count`, `rejected_count`, `new_logical_kv_len`, `kv_rewind_receipt: KvRewindReceipt`, `state_rolled_back: bool` ; utilitaires `total_committed_tokens()` et `acceptance_ratio()`.

#### 85. `SpeculativeDecodeCoordinator` (`synop_serve::SpeculativeDecodeCoordinator`)
- **Champs** : `strategy`, `target_role`, `model: Arc<dyn ModelExecutor>`, `kv_manager: Arc<KvCacheManager>`, `state_pool: Option<Arc<PagedStatePool>>`, `sampler: Arc<StatelessTokenSampler>`, `telemetry`, `max_batch_candidates`.
- **Méthodes** : `propose_draft_chain` exécute de véritables passes avant du rôle d'ébauche (avec `AdapterId` LoRA optionnel) ; `verify_and_commit_candidate` exécute une passe avant cible par lots `[k+1, vocab]`, effectue l'échantillonnage par rejet sans perte `Philox4x32` de la Couche 0 (`verify_speculative_draft_batch`), rembobine atomiquement les pages KV via `kv_manager.rewind_sequence_pages`, et restaure les instantanés récurrents CoW de `PagedStatePool` dès que `rejected_count > 0`.

#### 86. `FrontierSpeculativeBridge` (`synop_serve::FrontierSpeculativeBridge`)
- **Champs** : `pub drafter: Arc<dyn SpeculativeDrafter>`, `pub scheduler: Arc<dyn VerificationLengthScheduler>`.
- **Méthodes** : `strategy_descriptor()` associe `DrafterKind` de la Couche 3 à `SpecDraftStrategy` de la Couche 5 ; `draft_candidates` / `draft_candidates_with_overlay` exécute le drafter de la Couche 3 (y compris `DLoopSpeculativeDrafter<D>`) avec des poids LoRA `ParamOverlay` actifs, tronque à `scheduler.choose_verify_length`, valide chaque `SpecTreeCandidate`, et retourne `(candidates, proposal, verify_len)`.

---

## 9. Couche 6 : Distillation de profondeur élastique (`synop-framework::distill`)

### Ancrage de recherche et mathématiques fondamentales
- **Knowledge Distillation (`arXiv:1503.02531`, Hinton, Vinyals & Dean 2015)** : La distillation par cibles douces avec température et mise à l'échelle de la perte par $T^2$ préserve l'amplitude du gradient des logits ($\partial (T^2 D) / \partial z_S = T \cdot \partial D / \partial u_S$).
- **NVIDIA Dory 2.0 Depth Distillation (`https://research.nvidia.com/labs/nemotron/dory2.0/`)** : Entraîne les boucles profondes à superviser les boucles moins profondes sur un unique checkpoint à poids partagés, faisant progresser la précision de référence à 1 boucle (38.5 -> 43.3) et resserrant l'alignement des distributions peu profondes vs profondes pour le décodage auto-spéculatif (`loop_draft`).
- **Identité exacte d'acceptation spéculative (`arXiv:2211.17192`)** : La probabilité théorique d'acceptation auto-spéculative sur 1 jeton d'un étudiant à boucle peu profonde $p_S^{(1)}$ vérifié par un enseignant à boucle profonde $p_T^{(1)}$ est égale au recouvrement en variation totale :
  $$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

### Décomposition objet par objet (`crates/synop-framework/src/distill/`)

| # | Objet | Nature | Chemin exact du module |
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
- **Variantes** : `ForwardKl` (couverture de modes $\mathrm{KL}(p_T \| p_S)$), `ReverseKl` (recherche de mode $\mathrm{KL}(p_S \| p_T)$), `GeneralizedJsd { beta }` ($\beta \in (0, 1)$, JSD symétrique à $\beta = 0.5$), `SkewKl { alpha }` ($\alpha \in [0, 1)$, $\mathrm{KL}(p_S \| \alpha p_S + (1-\alpha)p_T)$).

#### 88. `DepthDistillationMode` (`synop_framework::distill::DepthDistillationMode`)
- **Variantes** : `Ladder` *(par défaut)* apparie $(k, k + 1)$ pour $k \in 1..K_{\max}$ ; `TopTeacher` apparie $(k, K_{\max})$ pour toutes les profondeurs inférieures.

#### 89. `DepthDistillationConfig` (`synop_framework::distill::DepthDistillationConfig`)
- **Champs (par défaut)** : `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = ForwardKl`, `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`. Constructeurs fluides (`with_max_loops`, `with_temperature`, `with_mode`, `with_divergence`, `with_kl_weight`, `with_ce_weight`, `with_anchor_kl_weight`) et `validate()` strict vérifiant `max_loops >= 2`, `temperature > 0`, les poids non négatifs et les bornes de domaine de la divergence.

#### 90. `DepthDistillationStepOutput` (`synop_framework::distill::DepthDistillationStepOutput`)
- **Champs** : `student_depth`, `teacher_depth`, `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `teacher_student_top1_match: bool`, `self_spec_accept_prob: f64`, `d_student_logits: Vec<f64>`.

#### 91. `DepthDistillationBatchReport` (`synop_framework::distill::DepthDistillationBatchReport`)
- **Champs** : `step`, `pair_outputs` (`len == max_loops - 1`), `anchor_kl_loss`, `anchor_ce_loss`, `mean_pair_loss`, `total_loss`, `per_depth_grads: Vec<Vec<f64>>` (`[max_loops][vocab_size]`, avec arrêt de gradient sur les profondeurs enseignantes et gradient ancre+CE à la profondeur `max_loops`), `mean_self_spec_accept_prob`, `top1_match_rate`, `metrics: MetricMap`.

#### 92. `depth_ladder_schedule` (`synop_framework::distill::depth_ladder_schedule`)
- Générateur de calendrier pur retournant `[(1, 2), ..., (K-1, K)]` pour `Ladder` ou `[(1, K), ..., (K-1, K)]` pour `TopTeacher` (`K >= 2`).

#### 93. `depth_distillation_step` (`synop_framework::distill::depth_distillation_step`)
- Évalue l'objectif exact en `f64` :
  $$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 D\!\left(p_T^{(T)}, p_S^{(T)}\right) + w_{\text{ce}}\left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  ainsi que les gradients analytiques exacts sous forme fermée `d_student_logits` pour les 4 familles `OpdDivergenceKind` et `self_spec_accept_prob` exact.

#### 94. `DepthDistillationTrainer` (`synop_framework::distill::DepthDistillationTrainer`)
- **Entraîneur hors RL avec état (module `distill::`, isolé de `rl::`)** : Suit `total_steps`, les moyennes glissantes `per_depth_mean_kl()`, `per_depth_mean_accept_prob()`, `last_total_loss()`, et les rappels de cycle de vie (`with_callback`, émettant `TrainEvent::StepEnd`). `step_multi_depth` prend `&[&[f64]]` de logits par profondeur sur `1..=max_loops`, `anchor_top_logits` optionnel et `target_token` optionnel, en appliquant la sémantique d'arrêt de gradient sur les enseignants et en ancrant la boucle la plus profonde contre la dérive de politique.

---

## 10. Moteurs de modèles externes `SynOP-Serve` (isolation `INV-5`)

Les checkpoints spécifiques aux modèles, les analyseurs de configuration HuggingFace et les graphes de service concrets résident exclusivement en dehors de `SynOP/crates/` dans `SynOP-Serve/src/models/`, consommant les Couches 0–5 strictement à travers des contrats publics indépendants du modèle.

### 10.1 NVIDIA Nemotron Dory 2.0 (`SynOP-Serve/src/models/dory2.rs`)

- **Référence** : NVIDIA Nemotron Labs Dory 2.0 (`https://research.nvidia.com/labs/nemotron/dory2.0/`) + DeltaProduct (`arXiv:2502.10297`) + LoopFold (`arXiv:2610.35556`).
- **Architecture officielle 4B** : 52 couches plates = **14 d'entrée** + **24 récurrentes partagées** ($k \in 1..4$) + **14 de sortie** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`, `max_position_embeddings = 262,144`, GQA `Hq = 24 / Hkv = 8 / D = 128` NoPE par défaut, GDP `Hk = 8 / Hv = 96 / Dk = 64 / Dv = 32 / conv_k = 4 / n_h = 3 / allow_neg_eigval = true`).

| # | Objet | Nature | Chemin exact du fichier |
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

- **95. `Dory2LayerKind`** : Discriminant de bloc résiduel autonome : `LinearAttention` (`"linear_attention"`, `'G'`), `FullAttention` (`"full_attention"`, `'*'`), `Mlp` (`"mlp"`, `'-'`).
- **96. `Dory2Config`** : Spécification complète de géométrie, GDP, GQA, `cond_dim` et `recurrent_kv_cache_mode` ; constructeurs `dory2_4b_official`, `tiny_preset`, `from_universal`, ainsi que `gdp_{q,k,v,z,conv}_dim()` et `validate()`.
- **97. `Dory2LoopConditioner`** : MLP SiLU à 2 couches (`fc1`, `fc2`) sur encodage sinusoïdal `(progress = (k+1)/K, budget = K/K_max)` émettant `c_i: [1, cond_dim]`. `new_zero_grafted` fixe `fc2 = 0` de sorte que `c_i = 0` réduise identiquement AdaLN à un simple RMSNorm lors de l'initialisation par greffe.
- **98. `Dory2AdaLn`** : Projette `c_i` -> `(scale, shift)` (`mod_proj`) et invoque `synop_compute::adaln_rmsnorm` de la Couche 1. Expose à la fois `forward` et `forward_batched` (conditionnement par ligne sur les fronts d'onde diagonaux pliés).
- **99. `Dory2LoopSeam`** : Actif pour `loop_idx >= 1` ; normalise l'état de prélude `e_init` via `input_adaln` et le mélange avec `h` à l'aide de la porte sigmoïde $g = \sigma(W_s h + W_c c_i + b_c)$ (`forward` et `forward_batched`).
- **100. `Dory2StateUpdate`** : Jointure de sortie de boucle invoquant `synop_compute::adaptive_delta_state_update(h_prev, h_proposal, gate_proj(x_input), base_alpha_raw)` de la Couche 1.
- **101. `Dory2GatedDeltaProductLayer`** : Projette Q/K/V/Z/A/B, exécute `causal_conv1d_silu` de la Couche 1, exécute `gated_deltaproduct_recurrence` de la Couche 1 (état `[B, H_v, D_k, D_v]` en place), applique `rmsnorm_gated` de la Couche 1 et projette `out_proj`. Prend en charge `LinearWeight` quantifié.
- **102. `Dory2FullAttentionLayer`** : Projections GQA NoPE/RoPE (`project_qkv`) s'exécutant à 100% à travers `ComposableKvCache` de la Couche 5 (dispositions Trifecta + codecs).
- **103. `Dory2Relu2MlpLayer`** : MLP autonome à ReLU au carré : `down_proj(relu(up_proj(x))^2)`.
- **104. `Dory2Llm`** : Implémentation complète de `LlmModel` reliant `Dory2SlotLayout` (`PerLoop` $O(K)$ vs `LastLoop` $O(1)$ avec `rewind_layer_sequence` + restauration d'instantané GDP pré-étape), `set_recurrent_kv_cache_mode_direct`, `working_set_spec`, `plan_l2_residency`, `try_pin_core_layer_l2` (`StreamL2PinGuard`), `estimate_roofline_tps`, `forward_loop_folded_prefill` (exécution en direct par front d'onde causal `LoopFoldPlanner`), `set_loop_budget`, `to_safetensors_map`, et chargement quantifié (`from_weights_with_mode`).

---

### 10.2 Shanghai AI Lab Intern-S2-Mobius (`SynOP-Serve/src/models/mobius_decoupled.rs`)

- **Référence** : *Intern-S2-Mobius: Foundation Model with Decoupled Knowledge and Reasoning* (`arXiv:2608.14290`).

| # | Objet | Nature | Chemin exact du fichier |
| :-: | :--- | :--- | :--- |
| 105 | `MobiusDecoupledLlmConfig` | `struct` | `SynOP-Serve/src/models/mobius_decoupled.rs` |
| 106 | `MobiusDecoupledLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/mobius_decoupled.rs` |

- **105. `MobiusDecoupledLlmConfig`** : Analyseur HuggingFace (`from_universal`) et préréglages (`tiny_preset` pour `intern_s2_mobius` et `mobius_v0`) capturant `num_reasoners`, `num_memory_experts`, `memory_top_k`, `num_blocks`, `min_loops`, `max_loops`, `carrier_capacity`, ainsi que les invariants RoPE et QK-Norm.
- **106. `MobiusDecoupledLlm`** : Lie **un seul `Arc<SharedMemoryFfnPool>` global** à travers tous les `num_blocks` `MobiusDecoupledBlock` et tous les $M$ raisonneurs (en ne comptant les octets du pool qu'une seule fois dans `LlmModelSpec::weight_bytes`). Expose `working_set_spec`, `plan_l2_residency`, `try_pin_shared_memory_l2` (épinglage automatique du bloc de connaissances FFN partagé pendant `forward_reasoning_trace` dès que l'épinglage L2 CUDA de la Couche 0 est pris en charge), `last_expert_routing_history`, `set_loop_budget` et `loop_telemetry`.

---

### 10.3 Décodeurs bouclés / à profondeur récursive (`SynOP-Serve/src/models/looped_decoder.rs`)

- **Références** : Universal Transformers (`arXiv:1807.03819`), ACT (`arXiv:1603.08983`), Huginn (`arXiv:2502.05171`), Ouro (`arXiv:2510.25741`).

| # | Objet | Nature | Chemin exact du fichier |
| :-: | :--- | :--- | :--- |
| 107 | `LoopInjectionKind` | `enum` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 108 | `LoopedDecoderConfig` | `struct` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 109 | `tiny_preset` | `fn` | `SynOP-Serve/src/models/looped_decoder.rs` |
| 110 | `LoopedDecoderLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/looped_decoder.rs` |

- **107. `LoopInjectionKind`** : `Additive` (`h + e_init`, Inkling Mini / UT), `Gated` (`g * e_init + (1 - g) * h`, Ouro / Recursive Transformer), `ConcatAdapter` (`adapter(cat([h, e_init]))`, Huginn-0125 / Huginn Raven).
- **108. `LoopedDecoderConfig`** : Configure `n_prelude`, `n_core`, `n_coda`, `min_loops`, `max_loops`, `injection_kind`, `halting_threshold`, RoPE partiel, fenêtre glissante et softcap ; calcule les indices KV plats indexés par boucle (`total_kv_layers`, `core_kv_layer_idx`, `coda_kv_layer_idx`).
- **109. `tiny_preset`** : Génère des configurations compactes déterministes couvrant les 6 `model_type` HuggingFace (`inkling_mini`, `ouro`, `huginn`, `huginn_raven`, `looped_transformer`, `recursive_transformer`).
- **110. `LoopedDecoderLlm`** : Moteur `LlmModel` exécutant les `core_layers` à poids partagés sur les emplacements Trifecta `ComposableKvCache` indexés par boucle, les sorties anticipées ACT par jeton `halting_proj` avec `LoopDepthTelemetry`, l'harmonisation de l'ordre des têtes DuoAttention entre emplacements de boucle liés (`harmonize_duo_profile`), et l'élagage par sélection de jetons FastKV (`FastKvTspConfig`).

---

### 10.4 Modèles adaptatifs à diffusion discrète et à double boucle (`SynOP-Serve/src/models/diffusion_adaptive.rs`)

- **Références** : LLaDA (`arXiv:2502.09992`), Dream 7B (`arXiv:2508.15487`), Block Diffusion / BD3-LM (`arXiv:2503.09573`), TiDAR (`arXiv:2511.08923`), LoopMDM (`arXiv:2605.26106`), Don't Restart the Loop (`arXiv:2612.24815`).

| # | Objet | Nature | Chemin exact du fichier |
| :-: | :--- | :--- | :--- |
| 111 | `DiffusionAdaptiveVariant` | `enum` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 112 | `DiffusionAdaptiveConfig` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 113 | `token_confidences` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 114 | `token_confidences_ex` | `fn` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 115 | `DualLoopDlmOutput` | `struct` | `SynOP-Serve/src/models/diffusion_adaptive.rs` |
| 116 | `DiffusionAdaptiveLlm` | `struct` (`LlmModel`) | `SynOP-Serve/src/models/diffusion_adaptive.rs` |

- **111. `DiffusionAdaptiveVariant`** : Distingue `LLaDA`, `LLaDAMoe`, `Dream`, `TiDAR`, `DiffusionGemma`, `HNet`, `TttLinear`, `Titans`, `LoopMdm` et `DLoopDlm` ; expose `from_model_type`, `uses_kv_cache`, `uses_recurrent_pool` et `is_dual_loop_dlm`.
- **112. `DiffusionAdaptiveConfig`** : Analyseur de configuration unifié (`from_universal`, `norm_kind`, `act_kind`) couvrant les DLM masqués bidirectionnels, TiDAR (`prefix_len`, `block_size`), DiffusionGemma (`ZeroCenteredRmsNorm`, `GeGLU`, `attn_logit_softcapping = 30.0`, mise à l'échelle de plongement `sqrt(H)`), LLaDA-MoE (`num_experts`, `num_experts_per_tok`), et les DLM à double boucle (`mask_token_id`, `num_inner_loops`).
- **113. `token_confidences`** et **114. `token_confidences_ex`** : Enveloppes directes sur `synop_compute::dlm_token_confidence_fwd` de la Couche 1 retournant la confiance de probabilité maximale par jeton ou le tuple complet `(pred_ids, conf, margin, entropy)` pour les boucles de diffusion inverse.
- **115. `DualLoopDlmOutput`** : Résultat structuré de trajectoire (`final_tokens`, `final_hidden`, `outer_step_confidences`, `outer_steps`, `inner_loops`) pour la diffusion masquée doublement itérative.
- **116. `DiffusionAdaptiveLlm`** : Moteur `LlmModel` unifié répartissant les dorsales bidirectionnelles LLaDA/Dream/LLaDA-MoE, `HybridPrefixBidirectional` TiDAR, `BlockDiffusion` DiffusionGemma (avec décodage Trifecta `ComposableKvCache`), et `DualLoopTransformer` (`has_dual_loop_carry`, `forward_dual_loop_step`, `run_iterative_dlm_denoise`) transportant `DualLoopStateCarry` de la Couche 3 horizontalement à travers les pas de débruitage externes $t$ et verticalement à travers les boucles de profondeur internes $k$.

---

## 11. Matrice de composition inter-couches de bout en bout

| Charge de travail cible | L0 (`synop-hal`) | L1 (`synop-compute`) | L3 (`synop-nn`) | L5 (`synop-serve`) | L6 (`synop-framework`) | Externe (`SynOP-Serve`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Décodage élastique Dory 2.0 4B + Auto-Spéc.** | `L2CacheCapabilities`, `StreamL2PinGuard` | `gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update` | `DLoopSpeculativeDrafter` | `RecurrentKvCacheMode::LastLoop`, `rewind_layer_sequence`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `SpecDraftStrategy::SelfLoopDraft`, `LoopedTpsRooflineEstimator` | `DepthDistillationTrainer` (`Ladder` / `TopTeacher`) | `Dory2Llm`, `Dory2GatedDeltaProductLayer`, `Dory2LoopConditioner`, `Dory2StateUpdate` |
| **Raisonnement découplé Intern-S2-Mobius** | `L2AccessPolicyWindow`, `StreamL2PinGuard` | `moe_topk_permute_fwd`, `moe_unpermute_combine_fwd` | `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusAttentionReasoner`, `MobiusDecoupledBlock` | `LoopedL2ResidencyPlanner`, `LoopedL2Plan::try_pin_buffer` | — | `MobiusDecoupledLlm`, `MobiusDecoupledLlmConfig` |
| **Service adaptatif en profondeur Ouro / Huginn / UT** | `StreamL2PinGuard` | `sdpa`, `rmsnorm` | `LoopedTransformerBlock`, `InputInjectionMode` | `ContinuousDepthBatcher`, `CrossLoopBatchScheduler`, `DynamicHaltingCompactor` | `DepthDistillationTrainer` | `LoopedDecoderLlm`, `LoopInjectionKind` |
| **LLaDA / Dream / BD3-LM / TiDAR / LoopMDM** | `Philox4x32` (dans `synop-dtype`) | `BlockDiffMaskTag`, `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd` | `DiscreteDiffusionScheduler`, `DiscreteNoiseSchedule`, `RemaskPolicy`, `DualLoopStateCarry` | `SpecDraftStrategy::TiDarSelfDraft`, `ComposableKvCache` | — | `DiffusionAdaptiveLlm`, `DiffusionAdaptiveVariant`, `DualLoopDlmOutput` |
| **Looped-DiT et vidéo en boucle sans raccord** | `StreamL2PinGuard` | `adaln_rmsnorm`, `roll` | `LoopedDiTBlock`, `LatentCycleShiftSchedule` | `LoopedL2ResidencyPlanner` | — | Pipelines Looped DiT / Vidéo |
| **Service spéculatif multi-étapes (MTP / DFlash / DSpark / Medusa / EAGLE × DLoop)** | `Philox4x32` (vérification sans perte) | `block_diffusion_attn_fwd`, `dlm_token_confidence_fwd`, `concat_last_dim_2d_fwd` | `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`, `DLoopSpeculativeDrafter<D>`, `HardwareAwareConfidenceScheduler`, `compute_dloop_loop_aware_loss` | `FrontierSpeculativeBridge`, `SpecDraftStrategy` (10 variantes), `SpecTreeCandidate`, `SpeculativeDecodeCoordinator`, `KvRewindReceipt`, `KvCacheManager::rewind_sequence_pages` | — | Toute cible `LlmModel` |

---

**Concepts associés** : [Modèles bouclés & accélération DLoop](looped-models-and-dloop-acceleration.md) · [Architecture multimodale, diffusion bouclée & IA physique](multimodal-looped-diffusion-and-physical-ai.md) · [Mélange de séquences et attention](sequence-mixing-and-attention.md) · [Cache KV paginé et préfixe Radix](paged-kv-and-radix-prefix-cache.md)
