# Encyclopédie de référence des articles de recherche — Volume 3 : Diffusion d'images, Flow Matching, génération vidéo, vision/3D et modèles du monde interactifs

:::tldr
- **Périmètre et ancrage** | Le Volume 3 associe directement **65 articles de recherche évalués par les pairs et prépublications arXiv** couvrant la **diffusion d'images et le Flow Matching**, la **distillation de flux/cohérence en peu d'étapes et la mise en cache d'étapes**, l'**alignement de préférences pour la diffusion et le RL en ligne**, la **diffusion vidéo spatio-temporelle et l'attention éparse/quantifiée**, la **vidéo causale autorégressive et l'empaquetage de contexte**, l'**efficacité vision-langage multimodale**, les **modèles du monde interactifs**, ainsi que les **réseaux dorsaux de vision et le rendu neuronal 3D**, à leurs implémentations Rust vérifiées (`struct`, `enum`, `trait` et `fn`) à travers les Couches 1, 3, 5 et 6 de SynOP et le crate externe `SynOP-Serve`.
- **Isolation stricte des couches (`INV-5`)** | Les noyaux mathématiques résident dans la Couche 1 (`synop-compute`), les primitives architecturales différentiables dans la Couche 3 (`synop-nn`, `synop-vision`, `synop-3d`), les moteurs d'exécution d'inférence pure sans entraînement dans la Couche 5 (`synop-serve`), les entraîneurs strictement partitionnés (`distill::`, `alignment::`, `rl::`) dans la Couche 6 (`synop-framework`), et les catalogues concrets de service de modèles dans le dépôt autonome `SynOP-Serve`.
- **Précision objet par objet** | Chaque symbole implémenté est documenté avec son chemin exact de crate/module, son identifiant verbatim, ses invariants de configuration, sa formulation mathématique et son rôle dans le cycle de vie Entraînement vs Service.
:::

---

## Carte architecturale : des articles de recherche aux objets SynOP L1 / L3 / L5 / L6 / Service

```mermaid
flowchart TD
    subgraph PAPERS["Fondations de la littérature de recherche"]
        P1["Flow Matching / Rectified Flow / DDPM / DDIM / EDM / DPM-Solver++"]
        P2["MeanFlow / Shortcut / SCFM / sCM (TrigFlow) / DMD & DMD2"]
        P3["TeaCache / TaylorSeer / Radial Attn / SVG2 / SageAttention2"]
        P4["ReFL / DRaFT / Diffusion-DPO / DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard"]
        P5["DiT / SD3 MMDiT / Wan 2.1-2.2 / Mobius Shift / Diffusion Forcing / CausVid / Self-Forcing / FramePack"]
        P6["InternVL3.5 (ViR, DvD, Cascade RL) / InternVideo2.5 (HiCo)"]
        P7["V-JEPA 2-AC / DreamerV3 / Cosmos / DIAMOND / Genie / IRIS"]
        P8["ResNet / ViT / Swin / ConvNeXt / Deformable DETR / FPN / SENet / 3DGS / NeRF / Instant-NGP / PointNet++"]
    end

    subgraph L1["Couche 1 : synop-compute (Noyaux CPU + CUDA NVRTC)"]
        C1["radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn"]
        C2["roi_align_2d / grid_sample_2d / giou_loss_boxes / nms_2d / window_partition_2d"]
        C3["gaussian_3d_project_splats / gaussian_splat_rasterize_fwd / hash_grid_encode_fwd / nerf_volume_render_fwd"]
    end

    subgraph L3["Couche 3 : synop-nn / synop-vision / synop-3d (Modules différentiables)"]
        N1["NoiseFlowScheduler / TransportFormulation / FlowMapConditioner / SinusoidalTimestepEmbed / cfg_combine"]
        N2["ConditionedDiTBlock / MMDiTBlock / LoopedDiTBlock / DualLoopStateCarry / LatentCycleShiftSchedule"]
        N3["CausalConv3d / ConvTranspose3d / PatchEmbed3d / Unpatchify3d / TaylorSeerForecaster"]
        N4["VisualResolutionRouter / HierarchicalVideoCompressor / Vjepa3dPredictorBlock / ActionConditionedDynamics"]
        N5["ResidualBlock / VitVisionBlock / SwinTransformerBlock / ConvNeXtBlock / MultiScaleDeformableAttention / FeaturePyramidNetwork"]
        N6["GaussianSplat3dScene / InstantNgpNerfModel / PointNet2SetAbstraction"]
    end

    subgraph L5["Couche 5 : synop-serve (Moteur d'inférence pur, INV-5)"]
        S1["DiffusionStepCacheRuntime (TeaCache + TaylorSeer)"]
        S2["RollingVideoKvCache / FramePackContextCompressor"]
        S3["DecoupledVisionPrefillPipeline (DvD)"]
    end

    subgraph L6["Couche 6 : synop-framework (Entraîneurs de distillation, d'alignement et de RL)"]
        F1["distill:: MeanFlowTrainer / ShortcutScfmTrainer / ScmTrainer / DmdTrainer / CausVidWorldDistillTrainer / SelfForcingVideoTrainer / ReflTrainer"]
        F2["alignment:: DiffusionDpoTrainer / diffusion_dpo_loss"]
        F3["rl:: FlowGrpoTrainer (GrpoGuardConfig) / VideoGrpoTrainer / CascadeRlOrchestrator / DreamerTrainer"]
    end

    subgraph SERVE["Externe : SynOP-Serve (Catalogues de service de modèles)"]
        E1["UniversalImageGenEngine (MMDiT / DiT / UNet / LoopedDiT + DPM-Solver++ 2M)"]
        E2["UniversalVideoGenEngine (Wan 2.1-2.2 MoE / FramePack / CausVid / Self-Forcing + CausalVideoVae3d)"]
        E3["UniversalMllmEngine (ViR + HiCo + DvD + Catalogue de 20 MLLM)"]
        E4["UniversalWorldModelEngine (DiffusionForcing / AutoregressiveToken / LatentDynamics + MPC/CEM)"]
    end

    P1 --> N1
    P1 --> E1
    P2 --> F1
    P3 --> C1
    P3 --> N3
    P3 --> S1
    P4 --> F1
    P4 --> F2
    P4 --> F3
    P5 --> N2
    P5 --> N3
    P5 --> S2
    P5 --> F1
    P5 --> E2
    P6 --> N4
    P6 --> S3
    P6 --> F3
    P6 --> E3
    P7 --> N4
    P7 --> F3
    P7 --> E4
    P8 --> C2
    P8 --> C3
    P8 --> N5
    P8 --> N6
    C1 --> E2
    N1 --> E1
    N2 --> E1
    N2 --> E2
    N3 --> E2
    N4 --> E3
    N4 --> E4
    S1 --> E1
    S1 --> E2
    S2 --> E2
    S2 --> E4
    S3 --> E3
```

---

## 1. Flow Matching en temps continu, Rectified Flow et solveurs de diffusion

### 1.1 Articles de recherche fondateurs

1. **DDPM** — Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley), *"Denoising Diffusion Probabilistic Models"*, NeurIPS 2020, [`arXiv:2006.11239`](https://arxiv.org/abs/2006.11239).
   - **Idée centrale et mathématiques** : Modélise la génération de données comme l'inversion d'une chaîne de Markov gaussienne de corruption en temps discret $q(x_t \mid x_0) = \mathcal{N}\!\big(\sqrt{\bar{\alpha}_t}\,x_0, (1 - \bar{\alpha}_t) I\big)$ avec $\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$, entraînée par erreur quadratique moyenne simplifiée de prédiction de bruit $\epsilon$ $\mathbb{E}_{t, x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|_2^2\right]$ et selon les choix de variance a posteriori inverse $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$ (`FixedSmall`) ou $\beta_t$ (`FixedLarge`).
2. **Improved DDPM** — Alex Nichol, Prafulla Dhariwal (OpenAI), *"Improved Denoising Diffusion Probabilistic Models"*, ICML 2021, [`arXiv:2102.09672`](https://arxiv.org/abs/2102.09672).
   - **Idée centrale et mathématiques** : Remplace les calendriers linéaires de $\beta_t$ — qui détruisent le signal trop brutalement à l'approche de $t \to T$ — par le calendrier cosinus d'alpha cumulé :
     $$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right).$$
3. **DDIM** — Jiaming Song, Chenlin Meng, Stefano Ermon (Stanford), *"Denoising Diffusion Implicit Models"*, ICLR 2021, [`arXiv:2010.02502`](https://arxiv.org/abs/2010.02502).
   - **Idée centrale et mathématiques** : Généralise DDPM à des trajectoires d'inférence non markoviennes partageant des marginales identiques $q(x_t \mid x_0)$, permettant de sauter des étapes via des sous-séquences selon :
     $$x_{t_{\text{next}}} = \sqrt{\bar{\alpha}_{t_{\text{next}}}}\,\hat{x}_0(x_t, \epsilon_\theta) + \sqrt{1 - \bar{\alpha}_{t_{\text{next}}} - \sigma_t^2}\,\epsilon_\theta(x_t, t) + \sigma_t z, \qquad \sigma_t = \eta \sqrt{\frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t_{\text{next}}}}\right)},$$
     où $\eta = 0$ donne un échantillonneur déterministe d'EDO de flux de probabilité.
4. **Classifier-Free Diffusion Guidance (CFG)** — Jonathan Ho, Tim Salimans (Google Research), *"Classifier-Free Diffusion Guidance"*, NeurIPS 2021 Workshop / 2022, [`arXiv:2207.12598`](https://arxiv.org/abs/2207.12598).
   - **Idée centrale et mathématiques** : Entraîne conjointement des estimateurs de score/vitesse conditionnels et à conditionnement nul, puis extrapole le long de la direction du score conditionnel sans classifieur auxiliaire :
     $$\tilde{f}_\theta(x_t, c) = f_\theta(x_t, \varnothing) + w\big(f_\theta(x_t, c) - f_\theta(x_t, \varnothing)\big).$$
5. **EDM** — Tero Karras, Miika Aittala, Timo Aila, Samuli Laine (NVIDIA), *"Elucidating the Design Space of Diffusion-Based Generative Models"*, NeurIPS 2022, [`arXiv:2206.00364`](https://arxiv.org/abs/2206.00364).
   - **Idée centrale et mathématiques** : Découple le préconditionnement, les calendriers de bruit et l'intégration EDO/EDS en introduisant un brassage stochastique contrôlé (`S_churn`, `S_tmin`, `S_tmax`, `S_noise`) qui élève temporairement le niveau de bruit $\hat{\sigma}_i = \sigma_i(1 + \gamma_i)$ avec $\gamma_i = \min(S_{\text{churn}} / N, \sqrt{2} - 1)$ avant d'effectuer un pas d'intégration déterministe.
6. **DPM-Solver & DPM-Solver++** — Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu (Tsinghua), *"DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps"*, NeurIPS 2022, [`arXiv:2206.00927`](https://arxiv.org/abs/2206.00927); and *"DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models"*, 2022, [`arXiv:2211.01095`](https://arxiv.org/abs/2211.01095).
   - **Idée centrale et mathématiques** : Formule l'EDO de flux de probabilité de diffusion dans l'espace log-SNR $\lambda_t = \ln(\alpha_t / \sigma_t)$ en utilisant la prédiction de données $D_\theta(x_t, t) \approx \hat{x}_0$ afin que l'échantillonnage guidé reste numériquement stable. La mise à jour multi-pas du 2e ordre (DPM-Solver++ 2M) avec $h_i = \lambda_{t_{\text{next}}} - \lambda_{t}$ et $r_i = h_{i-1} / h_i$ s'écrit :
     $$D_{\text{eff}} = \left(1 + \frac{1}{2 r_i}\right) D_i - \frac{1}{2 r_i} D_{i-1}, \qquad x_{t_{\text{next}}} = \frac{\sigma_{t_{\text{next}}}}{\sigma_t} x_t + \alpha_{t_{\text{next}}}\big(1 - e^{-h_i}\big) D_{\text{eff}}.$$
7. **Input Perturbation** — Mang Ning, Enver Sangineto, Angelo Porrello, Simone Calderara, Rita Cucchiara (Utrecht / Modena), *"Input Perturbation Reduces Exposure Bias in Diffusion Models"*, ICML 2023, [`arXiv:2301.11706`](https://arxiv.org/abs/2301.11706).
   - **Idée centrale et mathématiques** : Atténue le biais d'exposition entre entraînement et inférence en ne corrompant que l'entrée bruitée directe $x_t$ par un bruit perturbé $\epsilon_{\text{in}} = \epsilon + \gamma \xi$ ($\xi \sim \mathcal{N}(0, I)$) tout en conservant le bruit propre non perturbé $\epsilon$ comme cible de régression.
8. **Flow Matching** — Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le (Meta FAIR / Weizmann), *"Flow Matching for Generative Modeling"*, ICLR 2023, [`arXiv:2210.02747`](https://arxiv.org/abs/2210.02747).
   - **Idée centrale et mathématiques** : Entraîne des flux normalisants continus (Continuous Normalizing Flows) sans simulation en régressant un champ de vitesses neuronal $v_\theta(x_t, t)$ sur des champs vectoriels conditionnels $u_t(x \mid x_1)$ générant des chemins de probabilité gaussiens conditionnels $p_t(x \mid x_1)$, démontrant des gradients espérés identiques à ceux du Flow Matching marginal intraitable. Sous des chemins de déplacement linéaires de transport optimal (OT), la vitesse est constante le long des rayons.
9. **Rectified Flow** — Xingchao Liu, Chengyue Gong, Qiang Liu (UT Austin), *"Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"*, ICLR 2023, [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003).
   - **Idée centrale et mathématiques** : Couple le bruit $\epsilon \sim \mathcal{N}(0, I)$ et les données $x_0$ le long de trajectoires linéaires $x_t = (1 - t) x_0 + t \epsilon$ avec une vitesse cible $v = \epsilon - x_0$ et une intégration EDO d'Euler exacte $x_{t_{\text{next}}} = x_t + (t_{\text{next}} - t) v_\theta(x_t, t)$. Le reflow récursif redresse les trajectoires avec un coût de transport convexe non croissant.

### 1.2 Objets SynOP implémentés

- **`NoiseScheduleKind`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::scheduler::NoiseScheduleKind`, réexporté sous `synop_nn::diffusion_flow::NoiseScheduleKind`)
  - **Variantes et invariants** :
    - `DdpmLinear { num_train_steps: usize, beta_start: f32, beta_end: f32 }` (`num_train_steps >= 2`, `0 < beta_start < beta_end < 1`)
    - `DdpmCosine { num_train_steps: usize, s: f32 }` (`num_train_steps >= 2`, `s >= 0.0`, borne $\bar{\alpha}_t \in [10^{-5}, 0.9999]$)
    - `Ddim { num_train_steps: usize, beta_start: f32, beta_end: f32, eta: f32 }` (`eta` borné dans `[0.0, 1.0]`)
    - `RectifiedFlow { shift: f32 }` (`shift > 0.0` ; `shift > 1.0` applique le décalage temporel dépendant de la résolution SD3/Flux/Wan $t' = \frac{s \cdot t}{1 + (s - 1) t}$)
  - **Cycle de vie** : Partagé entre le bruitage direct L3/L6 (Entraînement) et l'intégration EDO/EDS inverse L3/`SynOP-Serve` (Service).
- **`PredictionType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::PredictionType`)
  - **Variantes** : `Epsilon` (prédiction de bruit par défaut), `Sample` (prédiction directe de $x_0$ propre) et `VPrediction` ($v = \sqrt{\bar{\alpha}_t}\epsilon - \sqrt{1 - \bar{\alpha}_t} x_0$).
  - **Cycle de vie** : Contrôle la conversion entre la sortie du réseau dorsal et $(\hat{x}_0, \hat{\epsilon})$ au sein de `NoiseFlowScheduler::step_ex` et `UniversalImageGenEngine` (`SchedulerRuntime`).
- **`VarianceType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::VarianceType`)
  - **Variantes** : `FixedSmall` ($\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}(1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}})$) et `FixedLarge` ($\beta_{\text{step}} = 1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}}$).
  - **Cycle de vie** : Sélection de la variance a posteriori en Service pour les pas stochastiques DDPM/DDIM.
- **`NoiseInjectionConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseInjectionConfig`)
  - **Champs et invariants** : `noise_offset: f32` (décalage diffusé par canal `[B, C, 1, ...]` ajouté à la fois au bruit d'entrée et à la cible), `input_perturbation: f32` (perturbation de Ning et al. ajoutée exclusivement au bruit d'entrée tout en laissant le bruit cible non perturbé).
  - **Cycle de vie** : Augmentation de bruit dédiée exclusivement à l'Entraînement via `NoiseFlowScheduler::prepare_training_noise`.
- **`FlowChurnConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::FlowChurnConfig`)
  - **Champs et valeurs par défaut** : `s_churn: f32` (`0.0`), `s_tmin: f32` (`0.0`), `s_tmax: f32` (`f32::INFINITY`), `s_noise: f32` (`1.0`). Applique le brassage EDM de Karras $\gamma = \min(s_{\text{churn}} / N, \sqrt{2} - 1)$ avant l'intégration d'Euler lorsque `s_churn > 0` et $t \in [s_{\text{tmin}}, s_{\text{tmax}}]$.
  - **Cycle de vie** : Brassage stochastique en Service pour `RectifiedFlow` au sein de `NoiseFlowScheduler::step_ex`.
- **`DiffusionStepOptions`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::DiffusionStepOptions`)
  - **Champs** : `prediction_type: PredictionType`, `variance_type: VarianceType`, `clip_sample: Option<f32>`, `dynamic_thresholding_ratio: Option<f32>` (seuillage par quantile Imagen sur $\hat{x}_0$), `flow_churn: FlowChurnConfig`, `num_inference_steps: usize` (par défaut `50`).
  - **Cycle de vie** : Lot de paramètres de Service transmis à `NoiseFlowScheduler::step_ex`.
- **`NoiseFlowScheduler`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseFlowScheduler`)
  - **Champs et méthodes** : Stocke `kind: NoiseScheduleKind` et le vecteur précalculé `alpha_cumprod: Vec<f32>`. Expose la génération de bruit déterministe L0/L1 `Philox4x32` (`sample_gaussian`, `sample_gaussian_with_key` séparés par domaine sous `RngDomain::DIFFUSION_INIT` et `RngDomain::DIFFUSION_STEP`), `sample_logit_normal_timesteps` ($t = \sigma(\mu + s \cdot \mathcal{N}(0, 1))$), `timesteps(num_inference_steps)` (suite décroissante `[1.0 -> 0.0]` de longueur `N + 1`), `alpha_bar`, `add_noise`, `add_noise_batch`, `prepare_training_noise`, `get_velocity`, `step`, `step_ex` et `sinusoidal_timestep_embedding`.
  - **Cycle de vie** : Entraînement (préparation du bruit, échantillonnage logit-normal, cibles de vitesse, bruitage direct) et Service (intégration EDO/EDS inverse déterministe pour les têtes d'image, de vidéo, de modèles du monde et d'action VLA).
- **`integrate_schedule_curve`** (`fn`, `synop-nn` :: `synop_nn::diffusion_flow::integrate_schedule_curve`)
  - **Signature et invariants** : Intègre une fonction de pondération de calendrier $f(t)$ sur $[t_0, t_1]$ par quadrature composite de Gauss-Legendre à 4 points (`synop_math::calculus::QuadratureRule::GaussLegendre4`) sur `panels.max(1)` sous-intervalles.
  - **Cycle de vie** : Calibration de calendrier et analyse de pondération ELBO/SNR lors de l'Entraînement et de la configuration du planificateur.
- **`SinusoidalTimestepEmbed`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::SinusoidalTimestepEmbed`)
  - **Champs et invariants** : `freq_dim: usize` (pair `> 0`), `d_out: usize` (`> 0`), `max_period: f32` (`10_000.0`), `fc1: Linear`, `fc2: Linear`. Implémente `Module` ; projette les pas de temps scalaires `[B]` via des fréquences cosinus/sinus de Fourier à travers `Linear -> SiLU -> Linear` vers `[B, d_out]`.
  - **Cycle de vie** : Conditionnement temporel en Entraînement et en Service pour les réseaux dorsaux DiT, MMDiT et UNet.
- **`cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::cfg_combine`)
  - **Sémantique et invariants** : Guidage sans classifieur (Classifier-Free Guidance) résidant sur périphérique `out = uncond + guidance_scale * (cond - uncond)` ; vérifie l'identité du rang et de la forme entre `uncond` et `cond`.
  - **Cycle de vie** : Guidage d'inférence en Service au sein des moteurs de génération d'images et de vidéos.
- **`multi_cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::multi_cfg_combine`)
  - **Sémantique et invariants** : Généralisation multi-conditions `out = uncond + sum_k scale_k * (cond_k - uncond)` sur des tranches arbitraires `&[(&DenseTensor, f32)]` (par ex. guidage texte + image + audio) sans aller-retour hôte.
  - **Cycle de vie** : Guidage d'inférence en Service pour les pipelines de diffusion multimodaux.
- **`TransportFormulation`** (`enum`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TransportFormulation`)
  - **Variantes et invariants de validation** (`validate`, `validate_conditioning_pair`) :
    - `RectifiedFlow` : exige $t \in [0, 1]$.
    - `MeanFlow { r_t_ratio: f32 }` : exige `r_t_ratio` fini dans `[0, 1]` et, par lot, $0 \le r \le t \le 1$.
    - `ShortcutFlow { step_size_d: f32 }` : exige `step_size_d > 0` fini et, par lot, $t \in [0, 1]$, $d > 0$.
    - `DiffusionForcing { per_frame_t: Vec<f32> }` : exige `per_frame_t` non vide avec toutes ses entrées dans `[0, 1]`.
    - `FlowSdeExploration { sigma_scale: f32 }` : exige `sigma_scale >= 0` fini.
  - **Cycle de vie** : Contrat de conditionnement unifié reliant `FlowMapConditioner` en L3, les entraîneurs de distillation de flux et de RL en L6, et `ImageGenRequest::with_transport_formulation` dans `SynOP-Serve`.
- **`FlowMapConditioner`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FlowMapConditioner`)
  - **Champs et invariants** : `freq_dim: usize` (pair `> 0`), `cond_dim: usize` (`> 0`), `max_period: f32` (`10_000.0`), `fc1: Linear` (`2 * freq_dim -> cond_dim`), `fc2: Linear` (`cond_dim -> cond_dim`). Implémente `Module` et `ParamOverlay` (`forward_with_overlay`), ainsi que `derive_secondary_channel` qui projette les pas de temps primaires `t` vers les valeurs par défaut du canal secondaire selon `TransportFormulation`.
  - **Cycle de vie** : Conditionnement double scalaire `(t, r_or_d)` en Entraînement et en Service pour les réseaux dorsaux Rectified Flow, MeanFlow, Shortcut/SCFM, Diffusion Forcing et Flow-SDE.
- **`ImageGenSchedulerKind`** (`enum`, `SynOP-Serve` :: `modalities::image_gen::ImageGenSchedulerKind`)
  - **Variantes** : `RectifiedFlowEuler`, `Ddim` et `DpmSolver2` (DPM-Solver++ 2M multi-pas du 2e ordre dans l'espace log-SNR au sein de `SchedulerRuntime`, conservant `prev_d0` et `prev_lambda` d'une étape à l'autre et prenant en charge les conversions `RectifiedFlow`, `Epsilon`, `Sample` et `VPrediction` vers $D_i = \hat{x}_0$).
  - **Cycle de vie** : Sélecteur de planificateur de Service dans le dépôt externe `SynOP-Serve` pour `UniversalImageGenEngine`.
- **`shift_flow_timestep`** (`fn`, `SynOP-Serve` :: `modalities::video_gen::shift_flow_timestep`)
  - **Formule** : Déformation exacte du calendrier Rectified Flow décalé de SD3/Wan2.1/HunyuanVideo/LTX-Video $t_{\text{shifted}} = \frac{\text{shift}\cdot t}{1 + (\text{shift} - 1)t}$ pour $t \in (0, 1)$ avec bornage aux frontières dans $[0, 1]$.
  - **Cycle de vie** : Déformation du calendrier de pas de temps en Service dans `UniversalVideoGenEngine`.

---

## 2. Distillation de flux/cohérence en peu d'étapes et mise en cache d'étapes sans réentraînement

### 2.1 Articles de recherche fondateurs

10. **MeanFlow** — Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He (CMU / MIT), *"Mean Flows for One-step Generative Modeling"*, NeurIPS 2025 (Oral), [`arXiv:2505.13447`](https://arxiv.org/abs/2505.13447).
    - **Idée centrale et mathématiques** : Modélise la vitesse moyenne $u_\theta(z_t, r, t) = \frac{1}{t - r}\int_r^t v(z_\tau, \tau)\,d\tau$ sur l'intervalle $[r, t]$ plutôt que la vitesse instantanée $v_t$. La dérivation de $(t - r) u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\,d\tau$ par rapport à $t$ donne l'**identité MeanFlow** avec la tangente du produit jacobien-vecteur (JVP) $\frac{d}{dt} u_\theta$ :
      $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_\theta - u_{\text{tgt}}\|_2^2 + c)^p}\right), \qquad \mathcal{L}_{\text{MF}} = w \cdot \frac{1}{D}\|u_\theta - u_{\text{tgt}}\|_2^2.$$
      L'évaluation directe de $u_\theta(z_1, 0, 1)$ fournit un générateur à 1 NFE sans distillation multi-étapes.
11. **Shortcut Models** — Kevin Frans, Danijar Hafner, Sergey Levine, Pieter Abbeel (UC Berkeley), *"One Step Diffusion via Shortcut Models"*, ICLR 2025 (Oral), [`arXiv:2410.12557`](https://arxiv.org/abs/2410.12557).
    - **Idée centrale et mathématiques** : Conditionne le réseau de vitesse $s_\theta(x_t, t, d)$ à la fois sur le pas de temps $t$ et sur la taille de pas $d \in \{2^{-k}\}$, en minimisant conjointement le Flow Matching de base ($d = 0$) et l'auto-cohérence en deux pas :
      $$x_{t+d} = x_t + d\,s_1, \quad s_{\text{tgt}} = \operatorname{sg}\!\left(\tfrac{1}{2}\big(s_\theta(x_t, t, d) + s_\theta(x_{t+d}, t + d, d)\big)\right), \quad \mathcal{L}_{\text{sc}} = \frac{1}{D}\|s_\theta(x_t, t, 2d) - s_{\text{tgt}}\|_2^2.$$
12. **SCFM** — Xu Cai, Yang Wu, Qianli Chen, Haoran Wu, Lichuan Xiang, Hongkai Wen, *"Shortcutting Pre-trained Flow Matching Diffusion Models is Almost Free Lunch"*, NeurIPS 2025, [`arXiv:2510.17858`](https://arxiv.org/abs/2510.17858).
    - **Idée centrale et mathématiques** : Étend le raccourcissement dans l'espace des vitesses à la distillation post-entraînement de modèles de Flow Matching pré-entraînés en imposant une cohérence de déplacement cumulatif sur des moyennes de vitesses multi-sous-pas $s_{\text{cum}} = \frac{1}{M}\sum_{m=1}^M s^{(m)}$ sur l'étendue $2d$ :
      $$\mathcal{L}_{\text{cum}} = \frac{4 d^2}{D}\|s_{2d} - s_{\text{cum}}\|_2^2.$$
13. **sCM & TrigFlow** — Cheng Lu, Yang Song (OpenAI), *"Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models"*, ICLR 2025 (Oral), [`arXiv:2410.11081`](https://arxiv.org/abs/2410.11081).
    - **Idée centrale et mathématiques** : Unifie les paramétrisations de diffusion et de flux sur l'hypersphère **TrigFlow** $x_t = \cos\!\left(\frac{\pi}{2}t\right) x_0 + \sin\!\left(\frac{\pi}{2}t\right)\epsilon$ et stabilise l'entraînement par cohérence en temps continu $G_\theta(x_t, c, t) \approx \operatorname{sg}(G_\theta(x_{t - \Delta t}, c, t - \Delta t))$ à l'aide de la perte Pseudo-Huber $\sqrt{\|d\|^2 + c^2} - c$ et d'un échauffement linéaire de la tangente.
14. **DMD** — Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park (MIT / Adobe), *"One-step Diffusion with Distribution Matching Distillation"*, CVPR 2024, [`arXiv:2311.18828`](https://arxiv.org/abs/2311.18828).
    - **Idée centrale et mathématiques** : Distille un enseignant multi-pas en un générateur à 1 pas $x_{\text{fake}} = G_\theta(z, c)$ en minimisant la divergence KL approchée entre distributions factices et réelles rebruitées, dont le gradient se réduit à la différence normalisée entre un réseau de score factice en ligne et le score enseignant réel figé, stabilisée par une ancre de régression EDO :
      $$\nabla_{x_{\text{fake}}}\mathcal{L}_{\text{DMD}} = \frac{s_{\text{fake}}(x_t, c, t) - s_{\text{real}}(x_t, c, t)}{\operatorname{mean}(|x_{\text{fake}} - s_{\text{real}}|)}.$$
15. **DMD2** — Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman (MIT / Adobe), *"Improved Distribution Matching Distillation for Fast Image Synthesis"*, NeurIPS 2024 (Oral), [`arXiv:2405.14867`](https://arxiv.org/abs/2405.14867).
    - **Idée centrale et mathématiques** : Élimine le jeu de données apparié coûteux de régression EDO de DMD grâce à une **règle de mise à jour à deux échelles de temps (TTUR)** (exécutant $K$ mises à jour du critique de score factice en ligne par étape du générateur) associée à une perte de discriminateur GAN non saturante sur les latents bruités réels vs factices :
      $$\mathcal{L}_D = -\log\sigma(D(x_{\text{real},t})) - \log\sigma(-D(x_{\text{fake},t})), \qquad \mathcal{L}_G^{\text{GAN}} = -\log\sigma(D(x_{\text{fake},t})).$$
16. **TeaCache** — Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao et al. (CAS / Alibaba / Fudan / NTU), *"Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model"*, CVPR 2025, [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108).
    - **Idée centrale et mathématiques** : Exploite la forte corrélation entre les variations L1 relatives peu coûteuses des plongements temporels modulés $\delta_t$ et les variations coûteuses des sorties des blocs DiT. Un polynôme cubique ajusté $p(\delta_t) = |c_0 + c_1 \delta_t + c_2 \delta_t^2 + c_3 \delta_t^3|$ accumule la dérive $\sum p(\delta_t)$ au fil des étapes sautées, ne déclenchant un recalcul DiT complet que lorsque la dérive accumulée atteint le seuil $\tau_{\text{L1}}$.
17. **TaylorSeer** — Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang (SJTU / SDU / UESTC / HKUST-GZ), *"From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers"*, ICCV 2025, [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923).
    - **Idée centrale et mathématiques** : Remplace la réutilisation passive de caractéristiques par une extrapolation de Taylor d'ordre $k$ ($k \in \{1, 2, 3\}$) sur les instantanés exacts récents de caractéristiques $\{F(t_i)\}$ au moyen de différences divisées rétrogrades exactes de Newton (gérant les grilles de pas de temps aussi bien uniformes que non uniformes) :
      $$\hat{F}(t_{\text{target}}) = \sum_{m=0}^{n-1} F[t_K, t_{K-1}, \dots, t_{K-m}] \prod_{j=0}^{m-1} (t_{\text{target}} - t_{K-j}).$$

### 2.2 Objets SynOP implémentés

- **`MeanFlowConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowConfig`)
  - **Champs et invariants** : `adaptive_p: f64` (`>= 0.0`, par défaut `1.0` ; `0.0` = MSE non pondérée, `0.5` = mise à l'échelle de gradient Pseudo-Huber, `1.0` = mise à l'échelle log-Cauchy), `adaptive_c: f64` (`> 0.0`, par défaut `1e-3`), `jvp_clip_norm: Option<f64>` (`> 0.0` si défini). Validé via `validate()`.
  - **Cycle de vie** : Configuration d'Entraînement L6 pour la distillation MeanFlow à 1 NFE.
- **`MeanFlowStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowStepOutput`)
  - **Champs** : `r`, `t`, `interval_span` ($t - r$), `u_target`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss` (primitive lisse exacte $\Phi_p$ dont le gradient non contraint égale `d_u_pred`), `one_step_nfe_residual` ($\sqrt{\text{mse\_loss}}$), `d_u_pred` et `metrics: MetricMap`.
  - **Cycle de vie** : Charge utile de diagnostic et de gradient d'une étape d'Entraînement L6.
- **`mean_flow_step`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_step`)
  - **Invariants** : Impose des tranches finies de même longueur `(u_pred, v_t, jvp_du_dt)` et $0 \le r \le t \le 1$, applique un écrêtage L2 optionnel sur la tangente JVP en stop-gradient, et calcule à la fois `d_u_pred[i] = w * (2/D) * (u_pred[i] - u_target[i])` et le potentiel primitif lisse $\Phi_p$ (`ln_1p(sq_err_sum / c) / D` pour $p = 1$).
  - **Cycle de vie** : Noyau purement fonctionnel de perte et de gradient pour l'Entraînement L6.
- **`mean_flow_fixed_weight_surrogate`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_fixed_weight_surrogate`)
  - **Sémantique** : Évalue `fixed_weight * (1 / D) * ||u_pred - u_target||_2^2` pour une vérification explicite du stop-gradient.
  - **Cycle de vie** : Utilitaire de vérification d'Entraînement L6.
- **`MeanFlowTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowTrainer`)
  - **Champs et méthodes** : Entraîneur à état encapsulant `MeanFlowConfig`, `CallbackChain`, les compteurs courants `total_steps`, `mean_loss`, `one_step_nfe_residual`, `last_loss`, `last_one_step_nfe_residual`. `step_mean_flow` exécute `mean_flow_step`, émet `TrainEvent::StepEnd` et met à jour atomiquement la télémétrie courante.
  - **Cycle de vie** : Distillateur de flux hors RL en Entraînement L6 (`distill::`).
- **`ShortcutScfmConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmConfig`)
  - **Champs et invariants** : `sc_weight: f64` (`>= 0.0`, par défaut `1.0`), `fm_weight: f64` (`>= 0.0`, par défaut `0.25`), `cumulative_weight: f64` (`>= 0.0`, par défaut `0.1`).
  - **Cycle de vie** : Configuration d'Entraînement L6 combinant Shortcut Models et SCFM.
- **`ShortcutScfmStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmStepOutput`)
  - **Champs** : `t`, `step_size_d`, `s_target` ($\frac{1}{2}(s_1 + s_2)$), `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss`, `d_s_2d`, `d_s_base: Option<Vec<f64>>`, `metrics: MetricMap`.
  - **Cycle de vie** : Charge utile de gradient et de métriques d'Entraînement L6.
- **`shortcut_midpoint_state`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_midpoint_state`)
  - **Invariants** : Calcule le point milieu d'Euler $x_{t+d} = x_t + d\,s_1$ pour des tranches finies de même longueur et $d \in (0, 1]$.
  - **Cycle de vie** : Utilitaire d'amorçage de trajectoire en Entraînement L6.
- **`cumulative_velocity_from_steps`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::cumulative_velocity_from_steps`)
  - **Invariants** : Moyenne $M \ge 1$ vitesses de sous-pas égaux en $s_{\text{cum}} = \frac{1}{M}\sum_m s^{(m)}$ sur $[t, t + 2d]$.
  - **Cycle de vie** : Constructeur de cible cumulative SCFM en Entraînement L6.
- **`shortcut_step_sizes`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_step_sizes`)
  - **Invariants** : Émet les tailles de pas dyadiques $[2^{-\text{max\_pow2}}, \dots, 1/2]$ pour `max_pow2 in 1..=30`.
  - **Cycle de vie** : Générateur de calendrier de pas dyadiques en Entraînement L6 et en Service.
- **`shortcut_scfm_step`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_scfm_step`)
  - **Invariants** : Impose $t \in [0, 1)$, $d > 0$, $t + 2d \le 1 + 10^{-9}$ ; retourne les gradients analytiques exacts `d_s_2d` (combinant auto-cohérence et cohérence cumulative SCFM optionnelle pondérée par $4 d^2$) ainsi que `d_s_base` optionnel pour la perte d'ancrage Flow Matching.
  - **Cycle de vie** : Noyau purement fonctionnel d'Entraînement L6.
- **`ShortcutScfmTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmTrainer`)
  - **Méthodes** : `new`, `with_callback`, `step_shortcut`, `reset_telemetry` et accesseurs de moyenne courante (`mean_total_loss`, `mean_sc_loss`, `mean_fm_loss`, `mean_cumulative_loss`).
  - **Cycle de vie** : Entraîneur à état en Entraînement L6 (`distill::`).
- **`ScmBatchItem` & `ScmConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::scm::{ScmBatchItem, ScmConfig}`)
  - **Champs** : `ScmBatchItem` contient `clean_sample`, `noise`, `conditioning`, `t_high`, `t_low` ; `ScmConfig` configure `train: TrainConfig`, `huber_c: f64` (`0.05`) et `tangent_warmup_steps: usize` (`10`).
  - **Cycle de vie** : Lot et configuration d'Entraînement L6 pour la distillation sCM/TrigFlow.
- **`ScmTrainer<G: GeneratorBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::scm::ScmTrainer`)
  - **Mécanique** : Construit les états sphériques TrigFlow $x_t = \cos(\frac{\pi}{2}t) x_0 + \sin(\frac{\pi}{2}t)\epsilon$ (`trigflow_state`), impose une cible propre exacte à la frontière lorsque `t_low <= 1e-4` sinon l'auto-prédiction du générateur en stop-gradient, pondère la perte par un échauffement linéaire $\min(1, (\text{step} + 1) / \text{tangent\_warmup\_steps})$, et applique des pas de paramètres écrêtés via `GeneratorBackend`.
  - **Cycle de vie** : Distillateur de cohérence en temps continu en Entraînement L6 (`distill::`).
- **`scm_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::scm_consistency_loss`)
  - **Formule et invariants** : Calcule la perte Pseudo-Huber pondérée $\frac{w}{D}\sum_i (\sqrt{d_i^2 + c^2} - c)$ avec $c = \max(\text{huber\_c}, 10^{-5})$ et son gradient analytique exact $\frac{w}{D}\frac{d_i}{\sqrt{d_i^2 + c^2}}$.
  - **Cycle de vie** : Noyau d'Entraînement L6 invoqué par `ScmTrainer`.
- **`DmdBatchItem` & `DmdConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::dmd::{DmdBatchItem, DmdConfig}`)
  - **Champs** : `DmdBatchItem` transporte `noise`, `conditioning`, `diffusion_noise`, `timestep`, `real_sample` optionnel (pour la tête GAN DMD2) et `ode_anchor` optionnel (pour l'ancre de régression DMD). `DmdConfig` définit `train: TrainConfig`, `fake_score_lr: f64` (`1e-4`, strictement fini `> 0`), `fake_score_steps_per_gen_step: usize` (par défaut `2`, ratio du critique TTUR), `normalize_dmd_grad: bool` (`true`), `gan_weight: f64` (`0.0`), `regression_anchor_weight: f64` (`0.0`).
  - **Cycle de vie** : Lot et spécification d'hyperparamètres d'Entraînement L6 pour DMD/DMD2.
- **`DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::dmd::DmdTrainer`)
  - **Mécanique** : Exécute un `train_step` en 4 phases : (1) génération en 1 pas $x_{\text{fake}} = G_\theta(z, c, 1.0)$ et rebruitage Rectified Flow $x_t = (1 - t) x_{\text{fake}} + t\epsilon$ avec $t$ borné à $[10^{-4}, 1 - 10^{-4}]$ ; (2) mises à jour TTUR du critique de score factice en ligne sur `fake_score_steps_per_gen_step` itérations ; (3) mise à jour optionnelle du critique GAN DMD2 sur des échantillons réels vs factices rebruités ; (4) gradient normalisé d'appariement de scores DMD plus ancre de régression EDO optionnelle, pas écrêté et publication optionnelle via `WeightSyncPort`.
  - **Cycle de vie** : Entraînement L6 (`distill::`) avec transfert unidirectionnel `WeightSyncPort` vers le Service.
- **`dmd_score_matching_grad`**, **`fake_score_denoising_loss`**, **`dmd2_gan_critic_loss`**, **`dmd2_gan_generator_loss`**, **`dmd_regression_anchor_loss`** (`fn`s, `synop-framework` :: `synop_framework::distill::losses`)
  - **Formules** :
    - `dmd_score_matching_grad` : $g_i = \frac{w_t}{D\cdot\text{norm}}(s_{\text{fake},i} - s_{\text{real},i})$ avec $\text{norm} = \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4})$ lorsque `normalize == true`.
    - `fake_score_denoising_loss` : `weight * mean((pred - target)^2)`.
    - `dmd2_gan_critic_loss` : $\operatorname{mean}(-\log\sigma(r) - \log\sigma(-f))$ ; `dmd2_gan_generator_loss` : $\operatorname{mean}(-\log\sigma(f))$.
    - `dmd_regression_anchor_loss` : $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ de gradient exact $\frac{w}{D}(x_{\text{fake}} - x_{\text{anchor}})$.
  - **Cycle de vie** : Primitives analytiques de perte et de gradient en Entraînement L6 partagées par `DmdTrainer` et `SelfForcingVideoTrainer`.
- **`FeatureCacheForecaster`** (`trait`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FeatureCacheForecaster`)
  - **Contrat** : Interface L3 dyn-compatible (`Send + Sync`, vérifiée via `const _: Option<&dyn FeatureCacheForecaster> = None`) avec `name`, `order`, `len`, `is_empty`, `reset`, `observe(&mut self, t: f32, feature: DenseTensor)` et `forecast(&self, ctx: &ComputeContext, target_t: f32) -> ComputeResult<DenseTensor>`.
  - **Cycle de vie** : SPI L3 d'accélération d'inférence en Service pour les boucles de débruitage DiT et Looped-DiT.
- **`TaylorSeerForecaster`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TaylorSeerForecaster`)
  - **Champs et invariants** : `order: usize` (`1..=3`), fenêtre glissante `history: Vec<(f32, DenseTensor)>` plafonnée à `order + 1` pas de temps strictement distincts (dédupliquant les coordonnées à `1e-9` près), et garde `expected_shape`. `newton_weights(target_t)` résout la table des différences divisées de Newton en `f64` sur les vecteurs de base unitaires par évaluation de Horner, et `forecast` exécute une somme pondérée de tenseurs 100 % résidant sur périphérique sur les `DenseTensor` mis en cache.
  - **Cycle de vie** : Primitive L3 de prévision de caractéristiques en Service sans entraînement.
- **`DiffusionCachePolicy`**, **`DiffusionCacheTelemetry`**, & **`DiffusionStepCacheRuntime`** (`enum`, `struct`, `struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Variantes et invariants** :
    - `DiffusionCachePolicy::TeaCache { l1_drift_threshold: f32, rescale_poly: [f32; 4] }` : évalue $|c_0 + x(c_1 + x(c_2 + x c_3))|$ par la méthode de Horner sur $|{\text{timestep\_embed\_delta\_l1}}|$, accumule la dérive jusqu'à `>= l1_drift_threshold` et sert les dernières caractéristiques mises en cache lors des étapes sautées.
    - `DiffusionCachePolicy::TaylorSeer { order: usize, compute_interval: usize, max_extrapolation_steps: usize }` : exige `order in 1..=3` et `compute_interval >= 1` ; préchauffe `order + 1` instantanés exacts, impose la monotonie de `step_idx` et `max_extrapolation_steps`, et évalue en place les différences divisées rétrogrades exactes de Newton en `f64` dans `predict_or_get_features`.
    - `DiffusionCacheTelemetry` rapporte `total_steps`, `computed_steps`, `skipped_steps` et `speedup_factor = total_steps / computed_steps`.
  - **Cycle de vie** : Moteur d'exécution de Service pur L5 (`INV-5` : zéro import d'entraînement) consommé directement par `UniversalImageGenEngine` et `UniversalVideoGenEngine`.

---

## 3. Récompense différentiable directe, alignement de préférences et RL en ligne pour diffusion/flux

### 3.1 Articles de recherche fondateurs

18. **ImageReward & ReFL** — Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, Yuxiao Dong (Tsinghua / Zhipu), *"ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation"*, NeurIPS 2023, [`arXiv:2304.05977`](https://arxiv.org/abs/2304.05977).
    - **Idée centrale et mathématiques** : Entraîne un modèle général de récompense de préférences humaines (`ImageReward`) et introduit le **Reward Feedback Learning (ReFL)**, rétropropageant directement des gradients de récompense différentiable à travers une prédiction débruitée tardive $\hat{x}_0$ tout en régularisant contre la dérive par rapport au modèle pré-entraîné.
19. **DRaFT** — Kevin Clark, Paul Vicol, Kevin Swersky, David J. Fleet (Google DeepMind), *"Directly Fine-Tuning Diffusion Models on Differentiable Rewards"*, ICLR 2024, [`arXiv:2309.17400`](https://arxiv.org/abs/2309.17400).
    - **Idée centrale et mathématiques** : Démontre que la rétropropagation sur toute la trajectoire à travers des récompenses différentiables est prohibitive en mémoire et propose **DRaFT-$K$**, qui tronque strictement le flux de gradients aux $K$ dernières étapes de débruitage (`trunc_backprop_steps`).
20. **Diffusion-DPO** — Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, Nikhil Naik (Salesforce AI / Stanford), *"Diffusion Model Alignment Using Direct Preference Optimization"*, CVPR 2024, [`arXiv:2311.12908`](https://arxiv.org/abs/2311.12908).
    - **Idée centrale et mathématiques** : Adapte DPO aux modèles de diffusion et de flux en substituant au rapport de log-vraisemblance intraitable sur trajectoire la différence d'erreur quadratique moyenne de débruitage ELBO entre trajectoires préférées (`w`) et rejetées (`l`) par rapport à un modèle de référence figé :
      $$m = -\frac{\beta}{2}\Big[\big(\text{MSE}_\theta(w) - \text{MSE}_{\text{ref}}(w)\big) - \big(\text{MSE}_\theta(l) - \text{MSE}_{\text{ref}}(l)\big)\Big], \qquad \mathcal{L}_{\text{Diff-DPO}} = -\log\sigma(m).$$
21. **DDPO** — Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine (UC Berkeley / MIT), *"Training Diffusion Models with Reinforcement Learning"*, ICLR 2024, [`arXiv:2305.13301`](https://arxiv.org/abs/2305.13301).
    - **Idée centrale et mathématiques** : Formule le débruitage inverse multi-étapes comme un processus de décision markovien à horizon fini où chaque étape de transition stochastique fournit des log-probabilités de transition gaussiennes exactes $\log p_\theta(x_{t-1} \mid x_t, c)$, permettant des mises à jour par gradient de politique écrêtées PPO pour des récompenses boîte noire arbitraires non différentiables.
22. **Flow-GRPO** — Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, Wanli Ouyang, *"Flow-GRPO: Training Flow Matching Models via Online RL"*, 2025, [`arXiv:2505.05470`](https://arxiv.org/abs/2505.05470).
    - **Idée centrale et mathématiques** : Convertit les EDO déterministes de Rectified Flow en EDS de flux (Flow-SDE) équivalentes en marginales afin d'exposer des log-probabilités de transition stochastiques par étape, associées à des avantages Group Relative Policy Optimization (GRPO) sans critique calculés sur des déroulements regroupés par invite.
23. **DanceGRPO** — Zeyue Xue, Jie Wu, Yu Gao et al. (ByteDance Seed / HKU), *"DanceGRPO: Unleashing GRPO on Visual Generation"*, 2025, [`arXiv:2505.07818`](https://arxiv.org/abs/2505.07818).
    - **Idée centrale et mathématiques** : Unifie GRPO pour la génération visuelle par diffusion et par Rectified Flow (texte-vers-image, texte-vers-vidéo et image-vers-vidéo), en utilisant un bruit d'initialisation partagé par groupe et une agrégation pondérée de substituts par pas de temps / par segment sur des trajectoires spatio-temporelles.
24. **GRPO-Guard** — Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, Meng Wang, Pengfei Wan, Xiaodan Liang, *"GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping"*, 2025, [`arXiv:2510.22319`](https://arxiv.org/abs/2510.22319).
    - **Idée centrale et mathématiques** : Diagnostique le détournement de récompense (reward hacking) dans Flow-GRPO/DanceGRPO comme une explosion sévère de la variance inter-groupes des log-rapports $\sigma_t \gg \sigma_{\text{target}}$ aux pas de temps bruités. Normalise les log-rapports inter-groupes par pas de temps $\Delta_i = \log \pi_\theta - \log \pi_{\text{old}}$ par $s_t = \max\!\big(1, \sqrt{\operatorname{Var}(\Delta) + \epsilon} / \sigma_{\text{target}}\big)$ avant l'écrêtage asymétrique $\operatorname{clip}(\exp(\Delta_i / s_t), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})$ et met à l'échelle les gradients non écrêtés par $1 / s_t$.

### 3.2 Objets SynOP implémentés

- **`DifferentiableReward`** (`trait`, `synop-framework` :: `synop_framework::distill::refl::DifferentiableReward`)
  - **Contrat** : SPI ouverte `Send + Sync` dotée de `score_and_grad(&self, traj: &DenoisingTrajectory, pred: &[f32]) -> FrameworkResult<(f32, Vec<f32>)>` pour les évaluateurs de récompense différentiable ImageReward, HPSv2, PickScore ou VideoAlign.
  - **Cycle de vie** : SPI d'Entraînement L6 (`distill::`).
- **`ReflConfig` & `ReflTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::refl`)
  - **Champs et mécanique** : `ReflConfig` fixe `train: TrainConfig`, `reward_scale: f64` (`1.0`), `anchor_weight: f64` (`0.1`) et `trunc_backprop_steps: usize` (`1`, DRaFT-$K$). `ReflTrainer::train_step` interroge `PolicyBackend`, évalue `DifferentiableReward::score_and_grad`, combine le gradient MSE d'ancrage avec `-reward_scale * d_rew_d_pred`, vérifie la finitude et applique des pas de politique écrêtés.
  - **Cycle de vie** : Entraînement L6 (`distill::`, strictement séparé du RL en ligne `rl::` car il utilise des gradients analytiques de récompense plutôt que l'exploration par gradient de politique).
- **`refl_direct_reward_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::refl_direct_reward_loss`)
  - **Formule** : Évalue $-\text{reward\_scale}\cdot r + \text{anchor\_weight}\cdot \frac{1}{D}\|p - p_{\text{ref}}\|_2^2$ et retourne les gradients d'ancrage exacts $\frac{2\cdot\text{anchor\_weight}}{D}(p_i - p_{\text{ref},i})$.
  - **Cycle de vie** : Primitive de perte d'Entraînement L6.
- **`DiffusionDpoConfig` & `DiffusionDpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::alignment::diffusion_dpo`)
  - **Champs et mécanique** : `DiffusionDpoConfig` contient `train: TrainConfig` et `beta: f64` (par défaut `100.0`, strictement fini `> 0` ; typiquement `500..5000` pour une MSE de diffusion brute ou `1..10` pour une vitesse de flux normalisée). `DiffusionDpoTrainer::train_step` apparie `PreferencePair<DenoisingTrajectory>` en échantillons préférés/rejetés, appelle `diffusion_dpo_loss`, suit `diffusion_dpo/{loss,margin,accuracy}` et met à jour `PolicyBackend`.
  - **Cycle de vie** : Entraîneur de préférences par paires hors ligne en Entraînement L6 (`alignment::`) pour les trajectoires image (`T = 1`) comme vidéo (`T > 1`).
- **`diffusion_dpo_loss`** (`fn`, `synop-framework` :: `synop_framework::alignment::losses::diffusion_dpo_loss`)
  - **Formule** : Calcule $m = -0.5\beta\big((\text{MSE}_w - \text{MSE}_{\text{ref},w}) - (\text{MSE}_l - \text{MSE}_{\text{ref},l})\big)$, $\mathcal{L} = -\log\sigma(m)$, ainsi que les gradients analytiques exacts `grad_w` et `grad_l` par rapport aux vecteurs prédits de vitesse/bruit.
  - **Cycle de vie** : Noyau de perte de préférence en Entraînement L6.
- **`ddpo_flow_grpo_loss`** (`fn`, `synop-framework` :: `synop_framework::rl::losses::diffusion_control::ddpo_flow_grpo_loss`)
  - **Formule et invariants** : Calcule la perte de substitution PPO/GRPO écrêtée pondérée et normalisée par étape avec bornes asymétriques `[1 - clip_low, 1 + clip_high]`, gradients exacts de log-probabilité (`0.0` lorsqu'écrêté, `-wt * ratio * adv` sinon) et pénalité KL de référence optionnelle sous `KlEstimator::{K1, K2, K3}`.
  - **Cycle de vie** : Perte cœur d'Entraînement L6 (`rl::`) partagée par `FlowGrpoTrainer` et `VideoGrpoTrainer`.
- **`GrpoGuardConfig`**, **`GrpoGuardRatioOutput`**, & **`grpo_guard_regulated_ratio`** (`struct`, `struct`, `fn`, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **Champs et invariants** : `target_std: f64` (`0.2`, `> 0`), `variance_eps: f64` (`1e-8`, `> 0`), `eps_low: f64` (`0.2`, dans `(0, 1)`), `eps_high: f64` (`0.28`, `> 0`), `center_log_ratios: bool` (`false`), `always_normalize: bool` (`false` = amortir uniquement lorsque $\sigma_t > \text{target\_std}$). `grpo_guard_regulated_ratio` calcule la moyenne/l'écart-type inter-groupes, le diviseur `normalization_scale`, les log-rapports régulés bornés (`[-20, 20]`), `unclipped_ratios`, `regulated_ratios` dans `[1 - eps_low, 1 + eps_high]` et `clip_fraction`.
  - **Cycle de vie** : Garde de régulation de variance en Entraînement L6 (`rl::`) contre le détournement de récompense en diffusion/flux.
- **`FlowGrpoConfig` & `FlowGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **Champs et mécanique** : Configure `group_size` (`4`), `ppo_epochs` (`1`), `clip_low`/`clip_high` (`0.1`), `kl_beta` (`0.02`), `kl_estimator` (`K3`), `advantage_kind: GrpoAdvantageKind` (`StandardGrpo`, `DrGrpo`, `Rloo`) et `video_early_step_boost: f32` (`1.0`). L'activation optionnelle `with_grpo_guard(GrpoGuardConfig)` achemine chaque tranche `(group_id, t)` à travers `grpo_guard_regulated_ratio` et `guarded_flow_grpo_sample_loss` (en mettant à l'échelle les gradients non écrêtés par `1 / scale_t`), tout en émettant `flow_grpo/grpo_guard_mean_scale` et des instantanés `WeightSyncPort` optionnels.
  - **Cycle de vie** : Entraîneur unifié DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard en Entraînement L6 (`rl::`) sur des trajectoires 5D `[B, T, C, H, W]`.
- **`VideoGrpoConfig` & `VideoGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::video::video_grpo`)
  - **Champs et mécanique** : Opère nativement sur `SamplePayload::Video` (`VideoTrajectory`) avec `temporal_smoothness_penalty: f64` (`0.1`), `flicker_penalty: f64` (`0.2`) et `early_chunk_weight: f32` (multiplicateur `1.25` sur la première moitié des segments causaux). Soustrait `video_temporal_consistency_loss` aux récompenses brutes multi-axes avant la normalisation d'avantages par groupe (`StandardGrpo` / `DrGrpo` / `Rloo`) et `ddpo_flow_grpo_loss`.
  - **Cycle de vie** : Entraîneur RL natif vidéo en Entraînement L6 (`rl::`) avec `WeightSyncPort` optionnel.
- **`video_temporal_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::video_temporal_consistency_loss`)
  - **Formule** : Calcule $w_1 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - z_t\|_2^2 + w_2 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$ (saut de mouvement du 1er ordre + pénalité d'accélération anti-scintillement du 2e ordre) sur `frame_latents: &[Vec<f32>]`.
  - **Cycle de vie** : Régularisateur d'Entraînement L6 partagé par `VideoGrpoTrainer` et `SelfForcingVideoTrainer`.

---

## 4. Réseaux dorsaux de diffusion image et vidéo, diffusion bouclée et attention spatio-temporelle

### 4.1 Articles de recherche fondateurs

25. **DiT** — William Peebles, Saining Xie (UC Berkeley / NYU), *"Scalable Diffusion Models with Transformers"*, ICCV 2023, [`arXiv:2212.09748`](https://arxiv.org/abs/2212.09748).
    - **Idée centrale et mathématiques** : Remplace les réseaux dorsaux convolutifs U-Net par des Vision Transformers isotropes à patchs conditionnés via **AdaLN-Zero** : une projection initialisée à zéro applique $\operatorname{SiLU}(c) \mapsto (\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2) \in \mathbb{R}^{6D}$, modulant LayerNorm par $\operatorname{LN}(x) \odot (1 + \gamma) + \beta$ et les branches résiduelles par $x + \alpha \odot f(\cdot)$, garantissant une initialisation exacte à l'identité (`y == x`).
26. **Stable Diffusion 3 (MMDiT)** — Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller et al. (Stability AI), *"Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"*, ICML 2024, [`arXiv:2403.03206`](https://arxiv.org/abs/2403.03206).
    - **Idée centrale et mathématiques** : Introduit des blocs **Multimodal Diffusion Transformer (MMDiT)** à double flux maintenant des poids distincts (AdaLN-Zero, projections QKV, QK-RMSNorm, projections de sortie et FFN) pour les jetons latents visuels $A \in \mathbb{R}^{B \times S_a \times D}$ et les jetons textuels $B \in \mathbb{R}^{B \times S_b \times D}$ tout en concaténant $Q, K, V$ le long de l'axe de séquence ($S_a + S_b$) pour une attention bidirectionnelle conjointe, associée à un échantillonnage logit-normal des pas de temps Rectified Flow et à des calendriers de décalage dépendant de la résolution.
27. **Wan 2.1 / Wan 2.2 MoE-DiT** — Wan Team (Alibaba Group), *"Wan: Open and Advanced Large-Scale Video Generative Models"*, 2025, [`arXiv:2503.20314`](https://arxiv.org/abs/2503.20314).
    - **Idée centrale et mathématiques** : Associe un VAE vidéo 3D temporellement causal (rembourrage temporel strictement à gauche pour une fuite nulle vers le futur et un décodage par tuiles en flux continu) à un Flow DiT découpé en tubelets 3D utilisant un RoPE factorisé 3D $(t, h, w)$ et un Rectified Flow décalé (`shift = 5.0`). Wan 2.2 étend l'architecture à un débruitage Mixture-of-Experts à double frontière (`boundary = 0.875`) spécialisant les experts haut bruit vs bas bruit.
28. **Mobius (Latent Cycle Shift)** — Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao, *"Mobius: Text to Seamless Looping Video Generation via Latent Shift"*, 2025, [`arXiv:2502.20307`](https://arxiv.org/abs/2502.20307).
    - **Idée centrale et mathématiques** : Élimine les raccords visibles début/fin dans la diffusion vidéo sans réentraînement en appliquant un décalage cyclique sur l'axe des trames $f \mapsto (f + s_k) \bmod F$ au tenseur latent vidéo avant chaque étape de débruitage, suivi du décalage inverse exact après la prédiction de vitesse.
29. **Radial Attention** — Muyang Li, Haocheng Xi, Song Han, Yujun Lin, Xingyang Li (MIT), *"Radial Attention: $\mathcal{O}(n\log n)$ Sparse Attention with Energy Decay for Long Video Generation"*, 2025, [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852).
    - **Idée centrale et mathématiques** : Exploite la décroissance d'énergie spatio-temporelle en fonction de la distance temporelle $\Delta t = |t_q - t_k|$ en réduisant logarithmiquement la bande d'attention spatiale autorisée, $\operatorname{band}(\Delta t) = \max\!\big(1, \lfloor W_{\text{base}} / 2^{\lfloor\log_2(\Delta t + 1)\rfloor}\rfloor\big)$, abaissant la complexité de l'attention de $O(N^2)$ à $O(N \log N)$.
30. **Sparse VideoGen2 (SVG2)** — Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang et al. (UC Berkeley / MIT / Stanford / Tsinghua), *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*, 2025, [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875).
    - **Idée centrale et mathématiques** : Regroupe les jetons clés par $k$-means afin de permuter les jetons sémantiquement proches en blocs contigus, évalue les requêtes par rapport aux centroïdes des groupes pour sélectionner les top-$k$ groupes sémantiques, calcule une attention éparse par blocs densifiée et redispatch les sorties vers l'ordre initial des jetons.
31. **SageAttention2** — Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen (Tsinghua), *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*, ICML 2025, [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958).
    - **Idée centrale et mathématiques** : Exploite l'invariance par translation du softmax $\operatorname{softmax}(q (K - \bar{k})^\top) = \operatorname{softmax}(q K^\top)$ en soustrayant les moyennes par canal des clés $\bar{K}_c = \operatorname{mean}_t K_{t,c}$ avant la quantification par blocs bas-bit, éliminant ainsi les fortes erreurs de quantification dues aux valeurs aberrantes par canal dans les logits d'attention.

### 4.2 Objets SynOP implémentés

- **`ConditionedDiTConfig` & `ConditionedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::diffusion_flow::dit`)
  - **Champs et invariants** : `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `cross_attn_kv_dim: Option<usize>`, `qk_norm`, `use_swiglu`, `mask_mode`, `pos_encoding`, `norm_eps`. `ada_ln_proj` est strictement initialisé à zéro à la construction afin que le bloc démarre exactement comme l'identité (`y == x`). Implémente `Module` et `PortModule` (`PORT_HIDDEN`/`PORT_LATENT`/`PORT_INPUT` + `PORT_COND`/`PORT_TIMESTEP` + optionnellement `PORT_ENCODER_KV`/`PORT_MASK`/`PORT_POSITION_IDS`) avec propagation complète de `ParamOverlay` (LoRA/Quant).
  - **Cycle de vie** : Brique de base DiT en Entraînement et en Service L3.
- **`MMDiTConfig` & `MMDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::mmdit`)
  - **Champs et invariants** : Double flux A (`ada_a`, `qkv_a`, `q_norm_a`/`k_norm_a` optionnels par dimension de tête, `proj_a`, SwiGLU `mlp_{gate,up,down}_a`) et B (`*_b`), tous deux initialisés en AdaLN-Zero. `forward` exécute un `cat_dim` 100 % résidant sur périphérique sur $S_a + S_b$ suivi du noyau natif L1 `sdpa` et d'une séparation par `slice_dim`. Exige `d_model % n_heads == 0`.
  - **Cycle de vie** : Bloc DiT multimodal à double flux en Entraînement et en Service L3 pour SD3, FLUX, AuraFlow et les DiT audio-vidéo.
- **`CausalConv3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::CausalConv3d`)
  - **Champs et invariants** : Encapsule `Conv3d` avec `kernel_t` et `spatial_padding: [usize; 2]`. Préfixe `kernel_t - 1` trames nulles strictement du côté gauche (passé) de l'axe temporel `dim = 2` via `cat_dim` résidant sur périphérique avant `conv3d`, garantissant zéro fuite de trames futures sur des tenseurs 5D `[N, C, T, H, W]`.
  - **Cycle de vie** : Couche d'encodeur/décodeur VAE vidéo 3D causale en Entraînement et en Service L3.
- **`ConvTranspose3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::ConvTranspose3d`)
  - **Champs et invariants** : `weight: [C_in, C_out, kD, kH, kW]`, `bias` optionnel, `stride`, `padding`, `output_padding: [usize; 3]`. Calcule la convolution transposée volumétrique sur `[N, C_in, D, H, W]` avec parallélisme CPU à vol de travail.
  - **Cycle de vie** : Couche de décodeur VAE vidéo 3D et de suréchantillonnage volumétrique en Entraînement et en Service L3.
- **`PatchEmbed3d` & `Unpatchify3d`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::video3d`)
  - **Champs et invariants** : `patch_size: [pt, ph, pw]` et projection linéaire `proj`. `PatchEmbed3d::forward` exécute un `reshape` de rang 8 + `permute_nd(&[0, 2, 4, 6, 1, 3, 5, 7])` résidant sur périphérique, transformant `[B, C, T, H, W]` en `(tokens: [B, gt*gh*gw, D], coords: Vec<[usize; 3]>)` émettant les indices de grille `(t, h, w)` pour M-RoPE 3D. `Unpatchify3d::forward` effectue l'opération inverse exacte de rang 8 `permute_nd(&[0, 4, 1, 5, 2, 6, 3, 7])` vers des latents vidéo 5D.
  - **Cycle de vie** : Codec de tubelets d'entrée/sortie pour DiT vidéo en Entraînement et en Service L3.
- **`AudioVisualSyncBlock`**, **`ConvTranspose1d`**, & **`SnakeActivation`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::audio_av`)
  - **Champs et invariants** : `AudioVisualSyncBlock` synchronise la vidéo `[B, T_v, D]` et l'audio `[B, T_a, D]` via une attention croisée résiduelle bidirectionnelle biaisée par un a priori gaussien d'alignement temporel relatif $-\frac{(t_q - t_k)^2}{2\sigma^2}$ (`temporal_sigma.max(1e-3)`). `ConvTranspose1d` implémente une convolution transposée 1D résidant sur périphérique via `conv_transpose2d(H=1)` et `SnakeActivation` calcule $x + \frac{1}{\alpha}\sin^2(\alpha x)$ avec un paramètre `alpha` apprenable par canal.
  - **Cycle de vie** : Primitives de synchronisation audio-visuelle et de vocodeur neuronal en Entraînement et en Service L3 colocalisées dans `multimodal_gen`.
- **`LoopedDiTConfig` & `LoopedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **Champs et invariants** : Bloc DiT récurrent à poids partagés utilisant le noyau fusionné L1 `adaln_rmsnorm` avec portes résiduelles bornées par `tanh` (`gate_msa`, `gate_mlp`), **Self-Modulating Attention** (`sigmoid(self_mod_gate(h_mod1)) * attn_raw`) pour empêcher l'effondrement des caractéristiques entre boucles, `zero_init_adaln`, FFN SwiGLU/GELU, et `forward_looped` / `forward_looped_with_overlay` collectant l'ensemble des $K$ états cachés intermédiaires de boucle lorsque `collect_deep_supervision == true`.
  - **Cycle de vie** : Entraînement L3 (supervision profonde sur $K$ boucles à poids partagés) et Service (raffinement itératif économe en paramètres).
- **`DualLoopStateCarry`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::DualLoopStateCarry`)
  - **Champs et invariants** : Maintient `cur_norm`, `horiz_norm`, `vert_norm` (`RmsNorm`) ainsi que `horiz_gate_proj`, `vert_gate_proj` (`Linear(2D -> D)`). `carry_step` applique une interpolation sigmoïde convexe $\text{acc} + \sigma(W[\operatorname{norm}(\text{acc}); \operatorname{norm}(\text{prev})])\odot(\text{prev} - \text{acc})$ indépendamment le long de l'axe horizontal des étapes de débruitage $t$ et de l'axe vertical des boucles de profondeur $k$, garantissant la préservation exacte des points fixes et le bornage strict dans l'enveloppe convexe.
  - **Cycle de vie** : Passerelle de report d'état en Entraînement et en Service L3 pour la diffusion bouclée doublement itérative masquée et continue.
- **`LatentCycleShiftSchedule`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::LatentCycleShiftSchedule`)
  - **Champs et invariants** : `num_frames: usize` (`> 0`), `stride: usize`. `step_shift_offset` calcule `(step_idx * stride) % num_frames` en arithmétique `u128` protégée contre le dépassement ; `shift_frames` / `unshift_frames` invoquent le noyau L1 `roll(ctx, x, ±k, 1)` sur des latents 4D `[B, F, S, D]`, garantissant une inversibilité aller-retour identique au bit près `unshift(shift(x, k), k) == x`.
  - **Cycle de vie** : Service L3 (et inférence sans paramètre ni réentraînement) invoqué par `UniversalVideoGenEngine` lorsque `VideoGenRequest::cycle_shift_stride` est défini.
- **`SharedMemoryFfnPool`**, **`MobiusBackwardResidual`**, **`MobiusAttentionReasoner`**, **`MobiusDecoupledConfig`**, **`MobiusReasoningOutput`**, & **`MobiusDecoupledBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **Champs et invariants** : Architecture découplée connaissance-raisonnement colocalisée avec les primitives de diffusion bouclée. `SharedMemoryFfnPool` détient UN unique `SwiGluExpertBank` partageable par `Arc` (`num_experts`, `1 <= top_k <= num_experts`) routé via `moe_topk_permute_fwd` / `moe_unpermute_combine_fwd` sans aucune duplication de paramètres entre blocs. `MobiusBackwardResidual` maintient une banque d'ancre peu profonde + porteurs profonds rotatifs (`capacity >= 1`, épinglant l'emplacement `0` lorsque `capacity >= 2`) réalisant une attention douce adressée par contenu et une fusion résiduelle rétrograde à porte $h + \sigma(W_g[h; c_{\text{mix}}])\odot W_p(c_{\text{mix}})$. `MobiusDecoupledBlock` exécute `M = num_reasoners` étages `MobiusAttentionReasoner` indépendants interrogeant l'unique `SharedMemoryFfnPool` sur `num_loops >= 1` cycles et retourne `MobiusReasoningOutput`.
  - **Cycle de vie** : Primitives découplées raisonnement-mémoire en Entraînement et en Service L3 s'appariant avec l'épinglage L2 CUDA de la Couche 0.
- **`radial_spatiotemporal_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::radial_spatiotemporal_attn`)
  - **Signature et invariants** : Répartit l'exécution sur `NativeCuda`, `NativeCpu` et `HostBridged` sur des tenseurs denses F32 `[B, H, N, D]` `Q` et `[B, H_kv, N, D]` `K, V` (`H % H_kv == 0`, `frames * spatial_tokens == N`). Applique $\operatorname{band}(\Delta t) = \max(1, \text{base\_band\_width} \gg \lfloor\log_2(\Delta t + 1)\rfloor)$ et un masquage optionnel `causal_temporal`, en retournant `(out, active_density)`.
  - **Cycle de vie** : Noyau de calcul L1 pour l'auto-attention des DiT vidéo longs en Entraînement et en Service.
- **`svg2_semantic_block_sparse_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::svg2_semantic_block_sparse_attn`)
  - **Signature et invariants** : Valide `1 <= top_k_clusters <= num_clusters <= N` ; exécute un $k$-means de Lloyd déterministe à initialisation par pas (`kmeans_iters`), permute `K`/`V` en blocs de groupes, achemine chaque requête vers `top_k_clusters` plus son propre groupe (garantissant une masse softmax strictement positive), puis redistribue les sorties. Coïncide exactement avec la SDPA dense lorsque `top_k_clusters == num_clusters`.
  - **Cycle de vie** : Noyau de calcul L1 pour le Service et l'Entraînement à long contexte.
- **`sage_smooth_quant_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::sage_smooth_quant_attn`)
  - **Signature et invariants** : Valide `block_size >= 1` et `H % H_kv == 0` ; soustrait la moyenne par canal des clés $\bar{K}_c$, quantifie `Q` et $K_{\text{smooth}}$ par bloc `block_size` en INT8 symétrique (`[-127, 127]`), et calcule un softmax en ligne stabilisé avec accumulation des valeurs en FP32 sur CPU et CUDA NVRTC.
  - **Cycle de vie** : Noyau d'attention quantifiée L1 pour le Service à haut débit.
- **`ImageGenArchFamily`**, **`ImageGenCatalogEntry`**, **`ImageGenConfig`**, **`ImageGenRequest`**, **`ImageGenTelemetry`**, **`ImageGenOutput`**, **`ImageVae2d`**, & **`UniversalImageGenEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::image_gen`, avec les utilitaires de catalogue `supported_image_gen_models`, `normalize_image_gen_model_type`, `lookup_image_gen_model`, `rgb_tensor_to_ppm_bytes`)
  - **Couverture architecturale** : Catalogue 11 modèles répartis en 4 variantes `ImageGenArchFamily` : `MmDiTFlow` (`flux`, `sd3`, `auraflow`, `qwen_image`), `CrossAttnDiT` (`dit`, `pixart`, `lumina`, `hunyuan_dit`), `LatentUNet` (`sdxl`, `sd15`) et `LoopedDiTFlow` (`looped_dit`, câblé directement sur L3 `LoopedDiTBlock` + `FlowMapConditioner`). Inclut `ImageVae2d` compatible AutoencoderKL, la canonisation de dialectes Diffusers + FLUX BFL/ComfyUI (`from_hf_dir`, `from_hf_dir_with_lora`), `with_transport_formulation`, `with_step_cache_policy` (`DiffusionStepCacheRuntime`) et `forward_looped_deep_supervision`.
  - **Cycle de vie** : Moteur d'inférence pur externe `SynOP-Serve` (strictement hors des crates cœur conformément à `INV-5`).
- **`VideoGenArchFamily`**, **`VideoGenCatalogEntry`**, **`VideoGenConfig`**, **`VideoAttentionBackend`**, **`VideoGenRequest`**, **`I2vConditioning`**, **`VideoGenTelemetry`**, **`VideoGenOutput`**, **`CausalVideoVae3d`**, **`UniversalVideoGenEngine`**, & **`RollingVideoStreamSession`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::video_gen`, avec `supported_video_gen_models`, `normalize_video_gen_model_type`, `lookup_video_gen_model`)
  - **Couverture architecturale** : Catalogue 13 architectures vidéo réparties en 3 variantes `VideoGenArchFamily` : `SpatioTemporalFlowDiT` (`wan`, `wan2_2`, `wan2_2_moe`, `framepack`, `causvid`, `self_forcing`, `hunyuan_video`, `ltx_video`, `mochi`, `cosmos_predict`), `ExpertAdaptiveVideoDiT` (`cogvideox`, `opensora`) et `ImageToVideoUNet3D` (`svd`). Expose `VideoAttentionBackend::{DenseFlash, RadialSpatiotemporal, Svg2SemanticSparse, SageSmoothInt8}` sélectionnable, `CausalVideoVae3d` avec tuilage temporel en flux continu (`temporal_tile_frames`), TeaCache/TaylorSeer via `DiffusionStepCacheRuntime`, Mobius `cycle_shift_stride` et `RollingVideoStreamSession` adossé à L5 `RollingVideoKvCache`.
  - **Cycle de vie** : Moteur d'inférence pur externe `SynOP-Serve` (`generate_video`, `generate_i2v`, `generate_streaming_rolling_video`).

---

## 5. Génération vidéo causale autorégressive et empaquetage de contexte à long horizon

### 5.1 Articles de recherche fondateurs

32. **Diffusion Forcing** — Boyuan Chen, Diego Marti Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann (MIT), *"Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion"*, NeurIPS 2024, [`arXiv:2407.01392`](https://arxiv.org/abs/2407.01392).
    - **Idée centrale et mathématiques** : Unifie la prédiction autorégressive du jeton suivant et la diffusion sur séquence complète en attribuant un niveau de bruit continu indépendant $t_f \in [0, 1]$ à chaque trame $f$ d'une séquence $x_{1:T}$. À l'inférence, les trames de contexte passées restent épinglées à un faible niveau de bruit $t_{\text{ctx}}$ tandis que la ou les trames nouvellement générées sont débruitées de $t = 1 \to 0$, prenant en charge des déroulements à horizon variable et la stabilisation causale.
33. **CausVid** — Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang (MIT / Adobe), *"From Slow Bidirectional to Fast Autoregressive Video Diffusion Models"*, CVPR 2025, [`arXiv:2412.07772`](https://arxiv.org/abs/2412.07772).
    - **Idée centrale et mathématiques** : Distille un enseignant de diffusion vidéo bidirectionnel lent en un étudiant autorégressif causal rapide en peu d'étapes avec cache KV, en alignant les scores trame par trame de l'étudiant causal sur le score de l'enseignant bidirectionnel (et un décalage optionnel par critique de score factice DMD en ligne).
34. **Vid2World** — Siqiao Huang et al., *"Vid2World: Crafting Video Diffusion Models to Interactive World Models"*, 2025, [`arXiv:2505.14357`](https://arxiv.org/abs/2505.14357).
    - **Idée centrale et mathématiques** : Convertit des modèles de diffusion vidéo non causaux pré-entraînés en modèles du monde interactifs conditionnés par l'action grâce à la causalisation et au **guidage causal d'action** alignant le décalage de score induit par l'action chez l'étudiant $(s_{\text{student}} - s_{\text{student},\varnothing})$ sur le delta d'action mis à l'échelle de l'enseignant $\gamma_a (s_{\text{teacher}} - s_{\text{teacher},\varnothing})$.
35. **Self-Forcing** — Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman (Adobe / UT Austin), *"Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"*, NeurIPS 2025, [`arXiv:2506.08009`](https://arxiv.org/abs/2506.08009).
    - **Idée centrale et mathématiques** : Élimine le biais d'exposition entraînement-test en diffusion vidéo autorégressive en déroulant des segments causaux pendant l'entraînement conditionnés sur les **propres segments précédemment générés par l'étudiant** (plutôt que sur des trames de vérité terrain en forçage enseignant), en appliquant un appariement holistique de distributions DMD et une régularisation de continuité de raccord inter-segments sur la trajectoire auto-déroulée.
36. **FramePack** — Lvmin Zhang, Shengqu Cai, Muyang Li, Gordon Wetzstein, Maneesh Agrawala (Stanford), *"Packing Input Frame Context in Next-Frame Prediction Models for Video Generation"*, 2025, [`arXiv:2504.12626`](https://arxiv.org/abs/2504.12626).
    - **Idée centrale et mathématiques** : Borne la longueur de contexte du transformer à $O(1)$ quelle que soit la durée de la vidéo en préservant les trames d'ancrage (sink) et la fenêtre récente la plus proche à résolution $1\times$, tout en compressant les trames historiques intermédiaires progressivement plus anciennes à travers des paliers géométriques de regroupement multi-pas ($s \in [2, 4, 8, \dots]$) afin que le nombre total de jetons actifs ne dépasse jamais un budget mémoire strict.

### 5.2 Objets SynOP implémentés

- **`FramePackConfig`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackConfig`)
  - **Champs et invariants** : `num_sink_frames`, `recent_window_frames`, `compression_strides: Vec<usize>` (chaque entrée `>= 2`), `max_total_context_tokens` (`> 0`), `tokens_per_frame` (`> 0`). `validate()` vérifie la satisfaisabilité protégée contre le dépassement `max_total_context_tokens >= (num_sink_frames + recent_window_frames).max(1) * tokens_per_frame` ; `tokens_at_level(level)` calcule `tokens_per_frame.div_ceil(stride).max(1)` pour `level >= 1`.
  - **Cycle de vie** : Configuration de Service pur L5 (`INV-5`).
- **`VideoFrameSlot` & `RollingVideoContextStats`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Champs** : `VideoFrameSlot` suit `frame_idx`, le niveau de bruit par trame Diffusion Forcing `noise_level_t` ($\ge 0$), `compression_level` (`0` = 1x non compressé, `1..=L` = palier regroupé), `token_count` et les caractéristiques regroupées `features: Vec<f32>`. `RollingVideoContextStats` rapporte `total_frames_seen`, `active_frames_stored`, `active_context_tokens`, `compression_ratio` et `mean_active_noise_t`.
  - **Cycle de vie** : Emplacement KV par trame et télémétrie de contexte en Service L5.
- **`FramePackContextCompressor`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackContextCompressor`)
  - **Méthodes et mécanique** : `compress_frame` effectue un regroupement moyen déterministe accumulé en `f64` sur des lignes `[tokens_per_frame, feat_dim]` (ou des blocs contigus de caractéristiques) au pas `compression_strides[level - 1]`. `pack_middle_frames` alloue le budget de jetons intermédiaires restant des paliers de regroupement les plus fins aux plus grossiers, des trames les plus récentes aux plus anciennes, puis restaure l'ordre chronologique.
  - **Cycle de vie** : Compresseur KV vidéo hiérarchique en Service L5.
- **`RollingVideoKvCache`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::RollingVideoKvCache`)
  - **Méthodes et invariants** : Maintient `sink_history` épinglé, `non_sink_history` et les emplacements chronologiques bornés `active_slots`. `push_frame` impose des `frame_idx` strictement croissants, `noise_level_t >= 0` fini et un travail de reconstruction en $O(1)$ borné par `max_total_context_tokens` même après $10{,}000+$ trames. `update_frame_noise` met à jour en place le niveau de bruit Diffusion Forcing $t_f$ d'une trame existante au fil de son débruitage. `rewind_to_frame(frame_idx)` tronque atomiquement l'historique jusqu'à `frame_idx` pour le branchement et le retour arrière exacts des modèles du monde interactifs.
  - **Cycle de vie** : Moteur d'exécution de Service pur L5 intégré à la fois par `UniversalVideoGenEngine` (`RollingVideoStreamSession`) et `UniversalWorldModelEngine`.
- **`CausVidConfig`**, **`ActionGuidanceScores`**, **`CausVidStepOutput`**, **`causvid_world_distill_step`**, & **`CausVidWorldDistillTrainer`** (`struct`s + `fn`, `synop-framework` :: `synop_framework::distill::causvid`)
  - **Champs et formules** : `CausVidConfig` contient `score_matching_weight` (`1.0`), `dmd_weight` (`0.5`), `normalize_dmd` (`true`), `action_guidance_weight` (`0.25`), `action_guidance_scale` (`1.0`) et la décroissance géométrique `frame_weight_decay` (`1.0`, strictement `> 0`). `causvid_world_distill_step` calcule les poids normalisés par trame $w_f$, le décalage DMD optionnel $s_{\text{eff}} = s_{\text{teacher}} - \lambda_{\text{dmd}}(s_{\text{fake}} - s_{\text{teacher}}) / \text{norm}_f$, la perte optionnelle de cohérence de guidage d'action Vid2World $\frac{1}{D}\|(s_{\text{stud}} - s_{\text{stud},\varnothing}) - \gamma_a(s_{\text{teach}} - s_{\text{teach},\varnothing})\|_2^2$, et les gradients analytiques exacts `d_student_score` et `d_student_uncond_score`. `CausVidWorldDistillTrainer::step_world_distill` suit les trames cumulées et les pertes courantes avec rappels (callbacks).
  - **Cycle de vie** : Distillateur vidéo bidirectionnel-vers-causal et de modèles du monde interactifs en Entraînement L6 (`distill::`).
- **`SelfForcingVideoItem`**, **`SelfForcingConfig`**, & **`SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::self_forcing`)
  - **Champs et mécanique** : `SelfForcingVideoItem` fournit par segment `chunk_noises`, `chunk_diff_noises`, les pas de temps indépendants Diffusion Forcing `chunk_timesteps` et le conditionnement partagé `prompt_conditioning`. `SelfForcingConfig` ajoute `boundary_continuity_weight` (`0.1`) et `grad_horizon_chunks` optionnel (troncature de gradient aux $H$ derniers segments pour les horizons longs). `SelfForcingVideoTrainer::train_step` déroule de manière autorégressive le segment $k$ conditionné sur le segment précédent $k - 1$ généré par l'étudiant lui-même, met à jour le critique de score factice en ligne sur les segments auto-déroulés, calcule les gradients causaux d'appariement de scores DMD plus les gradients de continuité de raccord inter-segments $\frac{2 w_b}{D}(c_k - c_{k-1})$, masque les segments précoces hors de `grad_horizon_chunks`, met à jour `GeneratorBackend` et déclenche `WeightSyncPort` de manière optionnelle.
  - **Cycle de vie** : Distillateur vidéo autorégressif causal en Entraînement L6 (`distill::`).

---

## 6. Efficacité vision-langage multimodale : InternVL3.5 et InternVideo2.5/3

### 6.1 Articles de recherche fondateurs

37. **InternVL3.5** — Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui et al. (Shanghai AI Lab / OpenGVLab), *"InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency"*, 2025, [`arXiv:2508.18265`](https://arxiv.org/abs/2508.18265).
    - **Idée centrale et mathématiques** : Introduit trois piliers orthogonaux d'efficacité et de raisonnement :
      1. **Visual Resolution Router (ViR)** : Partitionne les grilles 2D de patchs ViT en groupes spatiaux $s \times s$ ($2 \times 2$ par défaut), évalue la complexité des patchs via une porte linéaire apprise combinée à la variance spatiale locale, conserve les top-$\rho$ (`high_res_ratio`) groupes complexes à pleine résolution $1\times$ ($s^2$ jetons) et fusionne les groupes d'arrière-plan lisses en 1 jeton par moyenne spatiale chacun.
      2. **Decoupled Vision-Language Deployment (DvD)** : Sépare l'encodage ViT asynchrone des files de pré-remplissage/décodage LLM à l'aide d'une déduplication par empreinte de contenu (`modality_hash`) et d'un empaquetage par lots à budget de jetons afin d'éviter les blocages en tête de file.
      3. **Cascade RL** : Enchaîne une **Phase 1 d'optimisation de préférences hors ligne** (DPO/MPO) vers une **Phase 2 de RL en ligne relatif au groupe** (GRPO) sous un budget KL cumulatif partagé avec transfert calibré de la pénalité KL.
38. **InternVideo2.5** — Yi Wang, Xinhao Li, Ziang Yan, Yinan He, Jiashuo Yu et al. (Shanghai AI Lab / OpenGVLab), *"InternVideo2.5: Empowering Video MLLMs with Long and Rich Context Modeling"*, 2025, [`arXiv:2501.12386`](https://arxiv.org/abs/2501.12386).
    - **Idée centrale et mathématiques** : Introduit la **Hierarchical Token Compression (HiCo)** pour les MLLM vidéo à long contexte, préservant des images clés périodiques à granularité spatiale fine (`keyframe_spatial_stride`) tout en regroupant les segments inter-images clés à la fois sur les dimensions temporelle (`temporal_stride`) et spatiale (`spatial_stride`), et en étiquetant chaque niveau par des plongements de niveau appris avant une projection résiduelle RMSNorm.

### 6.2 Objets SynOP implémentés

- **`VisualRoutingOutput` & `VisualResolutionRouter`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **Champs et invariants** : `d_model` (`> 0`), `merge_stride` (`>= 2`, par défaut `2`), `high_res_ratio` (`in [0.0, 1.0]`), `variance_weight` (`>= 0.0`, par défaut `1.0`), `router_gate: Linear(d_model -> 1)`. `forward_route` accepte des grilles de patchs 4D denses F32 `[B, H, W, D]` (en répliquant les bords non divisibles), calcule la moyenne et la variance spatiale par groupe en `f64`, attribue à chaque groupe le score `gate_logits[g] + variance_weight * group_vars[g]`, sélectionne de manière déterministe les top-`k_high` groupes (départage par indice de groupe), émet `[B, S_routed, D]` dans l'ordre spatial et rapporte `VisualRoutingOutput { tokens, group_high_res_flags, raw_token_count, routed_token_count, compression_ratio }`. Implémente `Module`.
  - **Cycle de vie** : Entraînement L3 (`router_gate` entraînable) et Service (câblé dans `UniversalMllmEngine::encode_image_with_vir`).
- **`HiCoCompressionStats` & `HierarchicalVideoCompressor`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **Champs et invariants** : `d_model`, `temporal_keyframe_stride`, `keyframe_spatial_stride` (par défaut `1`), `temporal_stride`, `spatial_stride` (tous `>= 1`), plongements apprenables `keyframe_tier_emb` et `context_tier_emb` (`[d_model]`), `out_norm: RmsNorm`, `out_proj: Linear`. `forward_compress` traite les grilles vidéo 5D `[B, T, H, W, D]` dans l'ordre chronologique à travers les segments d'images clés (`t % temporal_keyframe_stride == 0`) et de tranches contextuelles, applique un regroupement moyen spatio-temporel en `f64` + plongement de niveau + résidu `out_proj(out_norm(x))`, et retourne `(DenseTensor [B, S_compressed, D], HiCoCompressionStats)`. Implémente `Module`.
  - **Cycle de vie** : Entraînement et Service L3 (câblé dans `UniversalMllmEngine::encode_video_with_hico`).
- **`VisionEncodeTicket`**, **`DvDTelemetry`**, & **`DecoupledVisionPrefillPipeline`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Champs et invariants** : `VisionEncodeTicket` encapsule `req_id`, `modality_hash`, `raw_patch_count` (`> 0`), `routed_token_count` (`> 0`), `resolution_compression_ratio` et des `embeddings` finis non vides. `DecoupledVisionPrefillPipeline` maintient un `vision_cache` borné à éviction FIFO (`DEFAULT_CACHE_CAPACITY = 1024`) indexé par `modality_hash` ainsi qu'une file asynchrone `ready_queue`. `submit_cached_for_request` contourne entièrement l'exécution ViT en cas de succès de cache ; `submit_vision_encoded` déduplique et met en cache les encodages uniques ; `pop_ready_for_prefill(max_tokens_budget)` empaquette dans l'ordre FIFO les tickets compatibles tout en différant les tickets de tête surdimensionnés afin d'éviter les blocages en tête de file ; `telemetry()` retourne `DvDTelemetry`.
  - **Cycle de vie** : Moteur d'exécution de Service pur L5 (`INV-5`).
- **`CascadeRlStage`**, **`CascadeTransitionPolicy`**, **`CascadeRlConfig`**, **`CascadeKlHandoff`**, **`CascadeOfflineStepOutput`**, **`CascadeOnlineStepOutput`**, **`CascadeRlTelemetry`**, & **`CascadeRlOrchestrator`** (`enum`s + `struct`s, `synop-framework` :: `synop_framework::rl::trainers::llm::cascade_rl`)
  - **Champs et invariants** : `CascadeRlStage::{OfflinePreference, OnlineGrpo}` et `CascadeTransitionPolicy::{Either, Both}`. `CascadeRlConfig` impose `dpo_beta > 0`, `min_offline_steps >= 1`, `total_kl_budget > 0` (`1.0`), `offline_kl_budget_fraction in (0, 1)` (`0.4`), `0 <= online_kl_beta_initial <= online_kl_beta_max` (`0.04..0.5`), `clip_low in (0, 1)` (`0.2`), `clip_high > 0` (`0.28`), `kl_estimator: KlEstimator` (`K3`) et `use_dr_grpo`. `step_offline_preference` appelle `alignment::losses::dpo_loss`, suit la dépense KL de la Phase 1 et, dès que les critères de pas, de marge ou de plafond KL hors ligne sont atteints, émet un reçu `CascadeKlHandoff` calibrant `initial_online_kl_beta`. `step_online_grpo` exécute `rl::losses::grpo_loss_masked` avec resserrement adaptatif du bêta KL lorsque le budget restant descend sous 50 % du budget en ligne alloué.
  - **Cycle de vie** : Orchestrateur multi-phases préférence-vers-RL en Entraînement L6 (`rl::`) reliant proprement `alignment::` et `rl::`.
- **`MllmArchFamily`**, **`VisionTowerKind`**, **`MmProjectorKind`**, **`AudioTowerKind`**, **`MllmCatalogEntry`**, **`MllmConfig`**, **`VisionTower`**, **`MmProjector`**, **`AudioTower`**, **`VirEncodedVisionOutput`**, **`HiCoEncodedVideoOutput`**, **`DvdSubmissionReceipt`**, **`DvdPrefillResult`**, & **`UniversalMllmEngine`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::mllm`, avec `compute_image_modality_hash`, `merge_multimodal_embeddings`, `build_multimodal_radix_key`)
  - **Couverture architecturale** : Sert 20 architectures MLLM HuggingFace réparties entre `DynamicRotaryVlm` (`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_5`, `pixtral`, `kimi_vl`), `SigLipVlm` (`paligemma`, `gemma3_mm`, `idefics3`, `smolvlm`, `llava_next`, `minicpm_v`), `ClipVlm` (`llava`, `internvl`, `internvl3_5`, `internvideo3`, `molmo`) et `OmniMultimodal` (`phi4_multimodal`, `qwen2_5_omni`, `qwen3_omni`). Initialise automatiquement L3 `VisualResolutionRouter` et `HierarchicalVideoCompressor` pour `internvl3_5` / `internvideo3`, et câble des empreintes RFC 7693 BLAKE2b-256 `ModalityHash` dans L5 `DecoupledVisionPrefillPipeline` (`submit_image_dvd`, `submit_video_dvd`, `run_dvd_prefill_batch`) ainsi que la fusion `RadixEdgeKey` avec cache de préfixes par-dessus `UniversalLlmEngine`.
  - **Cycle de vie** : Moteur d'inférence pur externe `SynOP-Serve`.

---

## 7. Modèles du monde interactifs et dynamique dans l'espace de représentation

### 7.1 Articles de recherche fondateurs

39. **V-JEPA 2 / V-JEPA 2-AC** — Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes et al. (Meta FAIR), *"V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"*, 2025, [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985).
    - **Idée centrale et mathématiques** : Pré-entraîne une Joint-Embedding Predictive Architecture sur de la vidéo à grande échelle dans l'espace de représentation (en évitant la reconstruction dans l'espace pixel) et post-entraîne un prédicteur spatio-temporel 3D-RoPE conditionné par l'action (**V-JEPA 2-AC**) prédisant les états latents futurs $\hat{z}_{t+1:t+H} = P_\phi(z_t, a_{t:t+H-1})$. Permet une commande prédictive (MPC) zero-shot conditionnée par un objectif en évaluant des séquences d'actions candidates en boucle ouverte par énergie L1 latente terminale :
      $$E(a_{0:H-1}) = \frac{1}{N}\big\|\hat{z}_{t+H}(a_{0:H-1}) - z_{\text{goal}}\big\|_1.$$
40. **DreamerV3** — Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap (Google DeepMind / University of Toronto), *"Mastering Diverse Domains through World Models"*, Nature 2025, [`arXiv:2301.04104`](https://arxiv.org/abs/2301.04104).
    - **Idée centrale et mathématiques** : Apprend un Recurrent State-Space Model (RSSM) doté d'un état récurrent déterministe, de latents stochastiques catégoriels unimix (plancher de mélange uniforme de 1 % empêchant l'effondrement des probabilités nulles), d'une perte dynamique KL équilibrée à bits libres $\max(b_{\text{free}}, \operatorname{KL}(q \| p))$ et de prédicteurs symlog de récompense/valeur. Entraîne acteur-critique purement par imagination latente sur l'horizon $H$ à l'aide de retours $\lambda$ :
      $$R_t^\lambda = r_t + \gamma c_t \Big((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big).$$
41. **Cosmos World Foundation Model** — Niket Agarwal, Arslan Ali et al. (NVIDIA), *"Cosmos World Foundation Model Platform for Physical AI"*, 2025, [`arXiv:2501.03575`](https://arxiv.org/abs/2501.03575).
    - **Idée centrale et mathématiques** : Combine des tokéniseurs visuels 3D causaux avec des DiT spatio-temporels Diffusion-Forcing / Rectified-Flow conditionnés par les actions ego/robot et les invites pour la simulation de mondes futurs en IA physique.
42. **DIAMOND** — Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, François Fleuret (University of Geneva / Edinburgh / Microsoft), *"Diffusion for World Modeling: Visual Details Matter in Atari"*, NeurIPS 2024, [`arXiv:2405.12399`](https://arxiv.org/abs/2405.12399).
    - **Idée centrale et mathématiques** : Démontre que les modèles du monde à diffusion continue conditionnés sur les observations et actions passées préservent des détails visuels fins cruciaux pour le jeu interactif à long horizon et l'entraînement de politiques RL.
43. **Genie** — Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi et al. (Google DeepMind), *"Genie: Generative Interactive Environments"*, ICML 2024, [`arXiv:2402.15391`](https://arxiv.org/abs/2402.15391).
    - **Idée centrale et mathématiques** : Associe un tokéniseur vidéo discret spatio-temporel (VQ/FSQ), un Latent Action Model (LAM) non supervisé quantifiant les transitions trame-à-trame en actions latentes discrètes, et un transformer dynamique autorégressif générant des déroulements interactifs jouables.
44. **IRIS** — Vincent Micheli, Eloi Alonso, François Fleuret (University of Geneva), *"Transformers are Sample-Efficient World Models"*, ICLR 2023, [`arXiv:2209.00588`](https://arxiv.org/abs/2209.00588).
    - **Idée centrale et mathématiques** : Modélise les environnements interactifs comme des séquences autorégressives de jetons discrets en encodant chaque trame avec un VQ-VAE et en prédisant les jetons de trames suivants, les récompenses et les fins d'épisode via un Transformer causal.

### 7.2 Objets SynOP implémentés

- **`ActionConditionedDynamicsConfig` & `ActionConditionedDynamics`** (`struct`s, `synop-nn` :: `synop_nn::world_physical`)
  - **Champs et invariants** : `d_latent`, `d_action`, `d_cond`, `n_heads`, `d_ff` (tous `> 0`), `with_reward_head: bool`, `norm_eps`. Encode les actions continues (`[B, d_action]` ou moyennées sur l'horizon `[B, H, d_action]`) à travers `action_in -> SiLU -> action_out`, fusionne `extra_cond`/`timestep` optionnels, module des jetons latents 3D `[B, S, d_latent]` via un bloc `ConditionedDiTBlock` AdaLN-Zero, et prédit optionnellement une récompense scalaire via `reward_head` moyennée. Implémente `Module`, `PortModule` (`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, optionnellement `PORT_REWARD`) et `ParamOverlay`.
  - **Cycle de vie** : Bloc de transition latente de modèle du monde indépendant du modèle en Entraînement et en Service L3.
- **`ActionHeadMode`**, **`ActionSafetyConfig`**, & **`ContinuousActionHead`** (`enum`, `struct`, `struct`, `synop-nn` :: `synop_nn::world_physical`)
  - **Champs et invariants** : `ActionHeadMode::{DirectRegression, FlowVelocity}`. `ActionSafetyConfig` impose la précision FP32/FP64 `GATE-07` (rejetant les sorties d'actionneurs FP16/BF16/INT8), `enforce_finite` (rejet de `NaN`/`Inf`), un écrêtage optionnel de vitesse de variation par degré de liberté `max_delta_per_step` par rapport à `prev_proprio` (`PORT_PROPRIO`) et à travers les étapes d'horizon $h = 0 \dots H - 1$, ainsi qu'un bornage strict d'espace de travail `[min_bounds, max_bounds]` via `enforce_on_chunk`. `ContinuousActionHead::denoise_action_chunk` exécute une intégration Rectified Flow / Diffusion déterministe L0 `Philox4x32` via `NoiseFlowScheduler` avant le bornage final de sûreté. Implémente `Module` et `PortModule`.
  - **Cycle de vie** : Tête de contrôle continu en Entraînement et en Service L3 reliant les modèles du monde et les politiques VLA.
- **`Vjepa3dPredictorBlock`** (`struct`, `synop-vision` :: `synop_vision::multimodal_routers::Vjepa3dPredictorBlock`)
  - **Champs et invariants** : `d_model`, `action_dim`, `num_heads`, `d_ff` (`d_model % num_heads == 0`, `head_dim` pair pour 3D-RoPE), `rope_theta` (`10_000.0`, `> 0`), `causal: bool` (`true`), conditionnement diffusé `action_proj -> SiLU -> action_gate`, Pre-RMSNorm + Q/K/V/O + L1 `partial_mrope` 3D $(T, H, W)$ RoPE + `sdpa` + FFN SwiGLU. Expose `forward_predict`, `forward_predict_at_step`, `forward_predict_with_overlay`, le déroulement autorégressif multi-étapes `rollout_latent_plan` (`[B, H_plan, action_dim] -> Vec<DenseTensor>`) et `mpc_goal_l1_energy` calculant la distance latente L1 moyenne exacte vers `goal_latent`. Implémente `Module` et `PortModule`.
  - **Cycle de vie** : Prédicteur dans l'espace de représentation en Entraînement et en Service L3 intégré à `UniversalWorldModelEngine`.
- **`DreamerConfig` & `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::world::dreamer`)
  - **Champs et mécanique** : `DreamerConfig` configure `train: TrainConfig`, `world_model_lr` (`3e-4`), `batch_size` (`16`), `learning_starts` (`16`), `imagination_horizon` (`8`), `gamma` (`0.99`), `lambda` (`0.95`). `DreamerTrainer::train_step` (1) collecte des transitions réelles `Env` dans `ReplayBuffer` ; (2) met à jour les têtes de dynamique/reconstruction/récompense/continuation du modèle du monde dès que `replay.len() >= learning_starts.max(batch_size)` ; (3) imagine des trajectoires latentes via `world.imagine_rollouts` ; (4) calcule `dreamer_lambda_returns` et les avantages `r - v` ; et (5) met à jour acteur-critique purement par imagination tout en journalisant `dreamer/{total_loss,world_model_loss,dynamics_kl,actor_loss,critic_loss,real_step_reward,env_steps}`.
  - **Cycle de vie** : Entraîneur RL fondé sur un modèle du monde en Entraînement L6 (`rl::`).
- **`dreamer_lambda_returns` & `world_dynamics_kl_loss`** (`fn`s, `synop-framework` :: `synop_framework::rl::losses::multimodal_world`)
  - **Formules et invariants** : `dreamer_lambda_returns` effectue la récurrence rétrograde $R_t^\lambda = r_t + \gamma \cdot \operatorname{clamp}(c_t, 0, 1)\cdot ((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda)$ en `f64` avec validation complète de finitude. `world_dynamics_kl_loss` évalue la divergence KL catégorielle minorée par bits libres $\max(\text{free\_bits}, \sum_i e^{\ell_{\text{post},i}}(\ell_{\text{post},i} - \ell_{\text{prior},i}))$.
  - **Cycle de vie** : Primitives de perte et de retours en Entraînement L6 pour les modèles du monde DreamerV3/Dyna.
- **`WorldModelArchFamily`**, **`WorldModelCatalogEntry`**, **`WorldModelConfig`**, & **`UniversalWorldModelEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::world_model`, avec `supported_world_models`, `lookup_world_model_entry`)
  - **Couverture architecturale** : Sert 11 architectures de modèles du monde et d'action (World Action Model) réparties sur 3 variantes `WorldModelArchFamily` :
    1. `DiffusionForcingWorld` (`cosmos_world`, `diamond`, `oasis`, `gaia`, `framepack`, `causvid`, `self_forcing`) par-dessus `ComposableKvCache` + optionnellement L5 `RollingVideoKvCache`.
    2. `AutoregressiveTokenWorld` (`genie2`, `iris`) combinant les dictionnaires de codes L1 `fsq_quantize` / `rvq_quantize` avec le branchement arborescent exact `fork_sequence`.
    3. `LatentDynamicsPredictor` (`vjepa2_ac`, `dreamerv3`) adossé à `RecurrentStatePool` en $O(1)$ (`causal_conv1d_silu` + `gated_deltanet_recurrence`) et optionnellement L3 `Vjepa3dPredictorBlock`.
  - **Capacités d'exécution** : Applique L4 `ActionSafetyBounds` à chaque `step_world` ; suit `WorldLatentSlot` par session ; prend en charge `fork_world_session` en Copy-on-Write $O(1)$/D2D, `snapshot_world_session`, `restore_world_session`, `rewind_world_rolling_kv`, `vjepa3d_zero_shot_goal_mpc` ainsi que des planificateurs arborescents/MPC sans fuite (`plan_best_action_sequence`, `plan_best_flat_action_chunks`, `plan_cem_action_sequence`).
  - **Cycle de vie** : Moteur externe `SynOP-Serve` de simulation interactive et de planification.

---

## 8. Réseaux dorsaux de vision, opérations spatiales, augmentation et rendu neuronal 3D

### 8.1 Articles de recherche fondateurs

45. **ResNet** — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research), *"Deep Residual Learning for Image Recognition"*, CVPR 2016, [`arXiv:1512.03385`](https://arxiv.org/abs/1512.03385).
    - **Idée centrale et mathématiques** : Reformule les couches profondes comme l'apprentissage d'applications résiduelles $\mathcal{F}(x) = \mathcal{H}(x) - x$ avec des connexions directes identité $y = x + \mathcal{F}(x)$, éliminant la dégradation d'optimisation sur des empilements arbitrairement profonds.
46. **ViT** — Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai et al. (Google Research), *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021, [`arXiv:2010.11929`](https://arxiv.org/abs/2010.11929).
    - **Idée centrale et mathématiques** : Découpe les images $[N, C, H, W]$ en patchs $P \times P$ sans chevauchement par convolution à pas dans des séquences de jetons $[N, (H/P)(W/P), D]$ traitées par auto-attention multi-têtes Pre-Norm et MLP GELU.
47. **CaiT / LayerScale** — Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve, Hervé Jégou (Meta FAIR / Sorbonne), *"Going deeper with Image Transformers"*, ICCV 2021, [`arXiv:2103.17239`](https://arxiv.org/abs/2103.17239).
    - **Idée centrale et mathématiques** : Stabilise les Vision Transformers et ConvNets profonds en multipliant la sortie de chaque branche résiduelle par un vecteur diagonal apprenable par canal $\gamma \in \mathbb{R}^C$ initialisé à une petite constante (par ex. $10^{-6}$).
48. **Swin Transformer** — Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo (Microsoft Research Asia), *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*, ICCV 2021, [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030).
    - **Idée centrale et mathématiques** : Restreint l'auto-attention à des fenêtres locales $M \times M$ sans chevauchement (`W-MSA`) dotées d'une table apprenable de biais de position relative 2D $B \in \mathbb{R}^{(2M-1)^2 \times H}$ et alterne avec des fenêtres à décalage cyclique (`SW-MSA`) afin d'assurer l'interaction inter-fenêtres en complexité linéaire par rapport aux pixels de l'image.
49. **ConvNeXt** — Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie (FAIR / UC Berkeley), *"A ConvNet for the 2020s"*, CVPR 2022, [`arXiv:2201.03545`](https://arxiv.org/abs/2201.03545).
    - **Idée centrale et mathématiques** : Modernise les ConvNets résiduels avec une convolution depthwise à grand noyau ($7 \times 7$), `LayerNorm` canal-en-dernier, un goulot inversé $4\times$ point à point `Linear -> GELU -> Linear` et un portage résiduel `LayerScale`.
50. **Deformable DETR** — Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai (SenseTime / USTC / CUHK), *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*, ICLR 2021, [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159).
    - **Idée centrale et mathématiques** : Remplace l'attention dense quadratique par la **Multi-Scale Deformable Attention (`MSDeformAttn`)**, qui n'accorde son attention qu'à $P$ décalages d'échantillonnage appris autour d'un point de référence $p_q$ sur $L$ cartes de caractéristiques multi-échelles par interpolation bilinéaire sur grille :
      $$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}_{l=1}^L) = \sum_{m=1}^{M} W_m \left[\sum_{l=1}^{L}\sum_{k=1}^{P} A_{mlqk} \cdot W'_m x^l\!\big(\phi_l(\hat{p}_q) + \Delta p_{mlqk}\big)\right].$$
51. **FPN** — Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, Serge Belongie (FAIR / Cornell), *"Feature Pyramid Networks for Object Detection"*, CVPR 2017, [`arXiv:1612.03144`](https://arxiv.org/abs/1612.03144).
    - **Idée centrale et mathématiques** : Construit une pyramide multi-échelles sémantiquement riche $\{P_2, P_3, \dots\}$ via des projections latérales de canaux $1 \times 1$, une addition descendante par suréchantillonnage bilinéaire $2\times$ et des convolutions de lissage anti-crénelage $3 \times 3$.
52. **SENet** — Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu (Momenta / Oxford), *"Squeeze-and-Excitation Networks"*, CVPR 2018, [`arXiv:1709.01507`](https://arxiv.org/abs/1709.01507).
    - **Idée centrale et mathématiques** : Recalibre les réponses par canal via un regroupement moyen global spatial (`squeeze`) suivi d'un portage à goulot d'étranglement $\sigma(W_2\,\text{act}(W_1\,\operatorname{GAP}(x)))$ (`excitation`).
53. **EfficientNet** — Mingxing Tan, Quoc V. Le (Google Brain), *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"*, ICML 2019, [`arXiv:1905.11946`](https://arxiv.org/abs/1905.11946).
    - **Idée centrale et mathématiques** : Empile des blocs Mobile Inverted Bottleneck (`MBConv`) (`1x1 expand -> depthwise conv -> Squeeze-and-Excitation -> 1x1 project` avec saut résiduel conditionnel lorsque `stride == 1 && C_in == C_out`).
54. **Spatial Transformer Networks / Mask R-CNN / GIoU** — Max Jaderberg, Karen Simonyan, Andrew Zisserman, Koray Kavukcuoglu (DeepMind), *"Spatial Transformer Networks"*, NeurIPS 2015, [`arXiv:1506.02025`](https://arxiv.org/abs/1506.02025); Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick (FAIR), *"Mask R-CNN"*, ICCV 2017, [`arXiv:1703.06870`](https://arxiv.org/abs/1703.06870) (`RoIAlign`); Hamid Rezatofighi, Nathan Tsoi, JunYoung Gwak, Amir Sadeghian, Ian Reid, Silvio Savarese, *"Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression"*, CVPR 2019, [`arXiv:1902.09630`](https://arxiv.org/abs/1902.09630).
    - **Idée centrale et mathématiques** : Établissent l'échantillonnage spatial bilinéaire différentiable (`grid_sample_2d`), le regroupement RoI bilinéaire sans quantification (`roi_align_2d`) et la préservation du gradient pour boîtes englobantes disjointes $\mathcal{L}_{\text{GIoU}} = 1 - \left(\text{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}\right)$.
55. **Mixup / CutMix / Random Erasing** — Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz (FAIR), *"mixup: Beyond Empirical Risk Minimization"*, ICLR 2018, [`arXiv:1710.09412`](https://arxiv.org/abs/1710.09412); Sangdoo Yun, Dongyoon Han, Seong Joon Oh, Sanghyuk Chun, Junsuk Choe, Youngjoon Yoo (Clova AI), *"CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features"*, ICCV 2019, [`arXiv:1905.04899`](https://arxiv.org/abs/1905.04899); Zhun Zhong, Liang Zheng, Guoliang Kang, Shaozi Li, Yi Yang, *"Random Erasing Data Augmentation"*, AAAI 2020, [`arXiv:1708.04896`](https://arxiv.org/abs/1708.04896).
    - **Idée centrale et mathématiques** : Régularisent les classifieurs de vision par interpolation convexe image-étiquette ($\tilde{x} = \lambda x_i + (1 - \lambda) x_j$), remplacement de patch spatial rectangulaire avec mélange d'étiquettes proportionnel à la surface, et masquage aléatoire d'occlusions.
56. **3D Gaussian Splatting (3DGS)** — Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis (Inria / MPII), *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"*, SIGGRAPH 2023 (ACM TOG), [`arXiv:2308.04079`](https://arxiv.org/abs/2308.04079).
    - **Idée centrale et mathématiques** : Représente les scènes sous forme de gaussiennes 3D anisotropes $(\mu_i, \Sigma_i = R_i S_i S_i^\top R_i^\top, c_i, \alpha_i)$, projette les covariances en 2D par splatting EWA $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, trie les splats en profondeur d'avant en arrière, compose $C = \sum_i c_i \alpha'_i \prod_{j < i}(1 - \alpha'_j)$, et adapte la topologie de la scène par clonage guidé par le gradient et élagage à faible opacité.
57. **NeRF** — Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng (UC Berkeley / Google / UCSD), *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"*, ECCV 2020, [`arXiv:2003.08934`](https://arxiv.org/abs/2003.08934).
    - **Idée centrale et mathématiques** : Associe des coordonnées 3D continues à une densité volumique $\sigma \ge 0$ et une couleur $c \in [0, 1]^3$, rendant les rayons de caméra par quadrature volumétrique discrète d'émission-absorption :
      $$T_i = \exp\!\left(-\sum_{j < i} \sigma_j \delta_j\right), \qquad \alpha_i = 1 - \exp(-\sigma_i \delta_i), \qquad \hat{C} = \sum_i T_i \alpha_i c_i + T_{\text{end}} c_{\text{bg}}.$$
58. **Instant-NGP** — Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller (NVIDIA), *"Instant Neural Graphics Primitives with a Multiresolution Hash Encoding"*, SIGGRAPH 2022 (ACM TOG), [`arXiv:2201.05989`](https://arxiv.org/abs/2201.05989).
    - **Idée centrale et mathématiques** : Remplace les MLP profonds à encodage positionnel par une table de hachage spatiale multirésolution à $L$ niveaux (`[L, T, F]`) utilisant un hachage XOR par nombres premiers $h(x, y, z) = (x \oplus y\pi_2 \oplus z\pi_3) \bmod T$ et une interpolation trilinéaire sur des résolutions de grille à croissance géométrique $N_l = \lfloor N_{\min} b^l \rfloor$, alimentant un MLP compact à 2 couches de densité/RGB.
59. **PointNet & PointNet++** — Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas (Stanford), *"PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"*, CVPR 2017, [`arXiv:1612.00593`](https://arxiv.org/abs/1612.00593); Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas, *"PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space"*, NeurIPS 2017, [`arXiv:1706.02413`](https://arxiv.org/abs/1706.02413).
    - **Idée centrale et mathématiques** : Réalise un apprentissage invariant aux permutations sur nuages de points via des MLP partagés par point + max-pooling symétrique (`PointNet`), étendu hiérarchiquement (`PointNet++`) via des couches Set Abstraction combinant **Farthest Point Sampling (FPS)**, regroupement local métrique **Ball Query**, encodage de coordonnées relatives $[p_j - p_c \| f_j]$, MLP partagé et max-pooling par centroïde.

### 8.2 Objets SynOP implémentés

- **`ResidualBlock`** (`struct`, `synop-nn` :: `synop_nn::module::ResidualBlock`)
  - **Champs et mécanique** : Encapsule tout `Box<dyn UnaryModule>` (`inner`) et calcule `x + inner(x)` à travers `forward_train` (`Tape::add` en différentiation automatique), `forward_infer` et `forward_infer_with_overlay` avec transmission complète des paramètres `Module` et des domaines riemanniens.
  - **Cycle de vie** : Enveloppe générique de saut résiduel ResNet en Entraînement et en Service L3.
- **`PatchEmbed2d` & `VitVisionBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::transformer`)
  - **Champs et mécanique** : `PatchEmbed2d` exécute `Conv2d(k=P, s=P)` à pas + `permute_nd(&[0, 2, 3, 1])` résidant sur périphérique vers `[N, (H/P)(W/P), embed_dim]`. `VitVisionBlock` implémente l'attention Pre-LayerNorm ViT / DINOv2 / EVA-02 (`sdpa`, `LayerScale2d` `ls1`/`ls2`, MLP GELU) avec `Module`, `PortModule` et `ParamOverlay` actif (`forward_tokens_with_overlay`).
  - **Cycle de vie** : Primitives Vision Transformer en Entraînement et en Service L3.
- **`LayerScale2d`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::LayerScale2d`)
  - **Champs et mécanique** : Vecteur apprenable `gamma` de forme `[channels]` initialisé à `init_value` (par ex. `1e-6`), prenant en charge la mise à l'échelle diffusée aussi bien en NCHW (`forward_nchw`) qu'en jeton-en-dernier (`forward_last_dim`). Implémente `Module`.
  - **Cycle de vie** : Primitive de stabilisation résiduelle en Entraînement et en Service L3 pour ViT et ConvNeXt.
- **`SwinTransformerBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::transformer::SwinTransformerBlock`)
  - **Champs et invariants** : `dim % num_heads == 0`, `window_size`, `shift_size`, `norm1`/`norm2`, `qkv`, `proj`, table apprenable `rel_pos_bias_table: [(2*Ws - 1)^2, num_heads]` et MLP GELU (`fc1`, `fc2`). `forward_nhwc` exécute de manière 100 % résidante sur périphérique `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, l'attention à biais relatif `index_select`, `window_reverse_2d_tensor` et le décalage cyclique inverse. Implémente `Module` et `PortModule`.
  - **Cycle de vie** : Bloc Vision Transformer hiérarchique à fenêtres en Entraînement et en Service L3.
- **`SwinWindowAttention`**, **`AxialAttentionConfig`**, & **`AxialAttention`** (`struct`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **Champs et mécanique** : `SwinWindowAttention` compose `UniversalAttention` (`PositionEncodingKind::RelativeBias2D`) avec les noyaux L1 `cyclic_shift_2d_tensor` et `window_partition_2d_tensor` / `window_reverse_2d_tensor`. `AxialAttention` décompose l'attention 2D `[B, H, W, C]` en $O(HW(H + W))$ (`forward_2d`) et l'attention 3D `[B, T, H, W, C]` en $O(THW(T + H + W))$ (`forward_3d`, optionnellement `causal_time`) via `permute_nd` résidant sur périphérique sur des instances `UniversalAttention`.
  - **Cycle de vie** : Modules d'attention spatiale/spatio-temporelle en Entraînement et en Service L3.
- **`ConvNeXtBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::ConvNeXtBlock`)
  - **Champs et mécanique** : `Conv2d` depthwise (`groups = channels`, par ex. $7 \times 7$), `LayerNorm` canal-en-dernier, goulot inversé `pwconv1 -> GELU -> pwconv2` et addition résiduelle `LayerScale2d` via `permute_nd` résidant sur périphérique. Prend en charge aussi bien le format 4D NCHW (`forward_nchw_with_overlay`) que les grilles de jetons 2D redimensionnées via `PortModule` avec `ParamOverlay`.
  - **Cycle de vie** : Bloc de réseau dorsal ConvNeXt en Entraînement et en Service L3.
- **`MSDeformAttnConfig`**, **`MultiScaleDeformableAttention`**, **`ms_deform_attn_core_f32`**, & **`ms_deform_attn_core_bwd_f32`** (`struct`s + `fn`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **Champs et invariants** : `d_model % n_heads == 0`, `n_levels`, `n_points > 0` ; projections apprenables `value_proj`, `sampling_offsets` (`d_model -> H*L*P*2`), `attention_weights` (`d_model -> H*L*P`, normalisés par softmax sur `L*P`) et `output_proj`. `ms_deform_attn_core_f32` effectue un échantillonnage bilinéaire avec rembourrage par zéros (`align_corners = false` : `ix = loc_x * W - 0.5`), et `ms_deform_attn_core_bwd_f32` fournit les gradients analytiques exacts `(d_value, d_sampling_locations, d_attention_weights)`.
  - **Cycle de vie** : Attention déformable multi-échelles en Entraînement (passes avant/arrière analytiques) et en Service L3.
- **`FeaturePyramidNetwork`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::FeaturePyramidNetwork`)
  - **Champs et mécanique** : `lateral_convs` ($1 \times 1$) et `output_convs` ($3 \times 3$) par niveau de pyramide ; `forward_pyramid_with_overlay` fusionne du grossier au fin via L1 `interpolate_2d(Bilinear, false)` + `add`. Implémente `Module` et `PortModule` (`c2, c3, ... -> p2, p3, ...`).
  - **Cycle de vie** : Col multi-échelles de détection/segmentation en Entraînement et en Service L3.
- **`SqueezeExcite2d` & `MbConvBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::conv`)
  - **Champs et mécanique** : `SqueezeExcite2d` calcule le GAP `mean_dim` -> `fc_reduce -> SiLU -> fc_expand -> Sigmoid` pour le portage par canal. `MbConvBlock` exécute `conv_expand (1x1) -> SiLU -> conv_dw (groups=mid) -> SiLU -> SqueezeExcite2d -> conv_project (1x1)` avec saut résiduel lorsque `stride == 1 && in_channels == out_channels`, prenant en charge `Module`, `PortModule` et `ParamOverlay`.
  - **Cycle de vie** : Blocs EfficientNet / MobileNetV3 en Entraînement et en Service L3.
- **Opérations spatiales de vision** (`fn`s + `enum`, `synop-vision::ops` réexportant `synop_compute::domains::vision` et `synop_compute::vision_ext_ops`) :
  - `roi_align_2d` : `RoIAlign` bilinéaire exact de Mask R-CNN (décalage demi-pixel `aligned`, CPU parallèle + CUDA NVRTC `synop_roi_align_2d_f32`).
  - `grid_sample_2d` & `GridPaddingMode` : Échantillonnage bilinéaire différentiable de Spatial Transformer avec mode de rembourrage de bordure configurable.
  - `box_iou_matrix` / `box_iou_matrix_tensor`, `nms_2d`, `giou_loss_boxes` : IoU par paires pour la détection, suppression non maximale gloutonne et perte de régression Generalized IoU.
  - `window_partition_2d` / `window_partition_2d_tensor`, `window_reverse_2d` / `window_reverse_2d_tensor`, `cyclic_shift_2d` / `cyclic_shift_2d_tensor` : Noyaux de partitionnement en fenêtres Swin et de décalage cyclique 2D.
  - `interpolate_2d` / `interpolate_2d_bwd` & `pad_2d` / `pad_2d_bwd` : Rééchantillonnage spatial et rembourrage 2D enfichables `NativeCpu` / `NativeCuda` / `HostBridged` avec passes arrière analytiques.
  - **Cycle de vie** : Noyaux de calcul L1 partagés par les modèles de vision en Entraînement et en Service.
- **`PadMode`**, **`VisionTransformOp`**, **`VisionPipeline`**, & **`VisionTransforms`** (`enum`s + `struct`s, `synop-vision` :: `synop_vision::transforms`)
  - **Variantes et méthodes** : Pipeline d'augmentation composable de style `torchvision.transforms.v2` / `timm` avec sous-graines Philox déterministes (`PhiloxKey::from_seed_domain(_, RngDomain::DROPOUT)`). Expose `horizontal_flip_nchw`, `vertical_flip_nchw`, `random_horizontal_flip_nchw`, `random_vertical_flip_nchw`, `pad_nchw` (`PadMode::{Constant, Reflect, Edge}`, chemin rapide zéro-copie via L1 `pad_2d`), `center_crop_nchw`, `random_crop_nchw`, `random_resized_crop_nchw` (bilinéaire), `color_jitter_nchw` (contraste de luminance BT.601 + décalage de teinte RGB $\leftrightarrow$ HSV exact), `random_erasing_nchw`, `normalize_image_nchw` et `mixup_cutmix_batch` (retournant `(mixed_images, mixed_soft_labels, effective_lambda)`).
  - **Cycle de vie** : Augmentation de données en Entraînement et prétraitement en Service.
- **`CameraIntrinsics`**, **`ProjectedSplatSet`**, **`gaussian_3d_project_splats`**, **`gaussian_splat_rasterize_fwd`**, **`gaussian_splat_rasterize_bwd` / `gaussian_splat_rasterize_bwd_tensor`**, & **`GaussianSplat3dScene`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, gs3d}`, noyaux dans `synop_compute::domains::rendering`)
  - **Champs et invariants** : `GaussianSplat3dScene` stocke les paramètres apprenables `means3d: [N, 3]`, `log_scales: [N, 3]`, `quats_wxyz: [N, 4]`, `sh_dc: [N, 3]` et `opacity_logits: [N]`. `gaussian_3d_project_splats` calcule la projection perspective EWA $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, la couleur SH-0 `sh_dc * 0.2820948 + 0.5` et le tri en profondeur d'avant en arrière selon l'ordre total IEEE-754 (`f32::total_cmp`, éliminant `tz <= 0.1` ou `det <= 1e-8` ; la variante faillible stricte `try_gaussian_3d_project_splats` rejette `NaN`/`Inf`). `render_camera` invoque `gaussian_splat_rasterize_fwd`, `backward_raster` expose les gradients analytiques `(d_means2d, d_conics, d_colors, d_opacities)`, et `densify_and_prune` clone les splats dépassant `grad_threshold` (en réduisant `log_scales` de `-0.2`) tout en élaguant les splats tels que $\sigma(\text{opacity}) < \text{min\_opacity}$. Implémente `Module` et `PortModule` avec `ParamOverlay`.
  - **Cycle de vie** : Noyaux L1 + optimisation différentiable de scènes 3D en L3 (Entraînement) et rendu de vues en temps réel (Service).
- **`HashGridConfig`**, **`hash_grid_encode_fwd`**, **`hash_grid_encode_bwd`**, **`nerf_volume_render_fwd` / `nerf_volume_render_fwd_tensor`**, **`nerf_volume_render_bwd` / `nerf_volume_render_bwd_tensor`**, & **`InstantNgpNerfModel`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, nerf}`, noyaux dans `synop_compute::domains::rendering`)
  - **Champs et invariants** : `HashGridConfig` spécifie `num_levels` (`8`), `table_size` (`4096`), `feat_dim` (`2`), `base_resolution` (`8`), `per_level_scale` (`1.5`), avec `level_resolutions()` calculant $\lfloor N_0 s^l \rfloor$. `hash_grid_encode_fwd` et `hash_grid_encode_bwd` s'exécutent sur CUDA NVRTC (accumulation `atomicAdd`) ou sur des threads CPU par niveau sans verrou à l'aide du hachage XOR par nombres premiers (`2_654_435_761`, `805_459_861`). `InstantNgpNerfModel` couple `hash_table: [L, T, F]` avec `mlp_fc1 -> ReLU -> mlp_out` émettant la densité `softplus` $\sigma$ et le RGB `sigmoid` (`query_points_with_overlay`), la quadrature volumétrique de rayons (`render_rays`) et les points d'accroche arrière analytiques (`backward_hash_grid`, `backward_volume_render`). Implémente `Module` et `PortModule`.
  - **Cycle de vie** : Noyaux L1 + Entraînement NeRF différentiable L3 et Service de synthèse de nouvelles vues.
- **`PointNet2SetAbstraction`** (`struct`, `synop-3d` :: `synop_3d::pointnet::PointNet2SetAbstraction`) & **`ball_query_gpu` / `scatter_sum_gpu`** (`fn`s, `synop-3d::ops`)
  - **Champs et mécanique** : `num_centroids`, `radius`, `max_samples`, `coord_dim`, `in_feat_dim`, `out_dim`, `mlp_1: Linear(coord_dim + in_feat_dim -> hidden_dim)`, `mlp_2: Linear(hidden_dim -> out_dim)`. `forward_infer` exécute de façon déterministe `synop_tensor::farthest_point_sampling`, le regroupement `synop_tensor::ball_query` (rabattant les emplacements vides sur le centroïde), la soustraction de coordonnées relatives `p_j - p_c`, `mlp_1 -> ReLU -> mlp_2` et le max-pooling symétrique par centroïde retournant `(centroid_coords, pooled_features, centroid_indices)`. Implémente `Module`.
  - **Cycle de vie** : Couche d'encodeur de nuages de points 3D en Entraînement et en Service L3.

---

## Matrice maîtresse de correspondance articles-vers-objets

| Domaine | Articles vérifiés (identifiant arXiv) | Chemins principaux de crates et modules SynOP | Objets vérifiés clés |
| :--- | :--- | :--- | :--- |
| **1. Solveurs de flux et diffusion** | DDPM (`2006.11239`), iDDPM (`2102.09672`), DDIM (`2010.02502`), CFG (`2207.12598`), EDM (`2206.00364`), DPM-Solver (`2206.00927`), DPM-Solver++ (`2211.01095`), Input Perturb (`2301.11706`), Flow Matching (`2210.02747`), Rectified Flow (`2209.03003`) | `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `NoiseFlowScheduler`, `NoiseScheduleKind`, `PredictionType`, `VarianceType`, `NoiseInjectionConfig`, `FlowChurnConfig`, `DiffusionStepOptions`, `integrate_schedule_curve`, `SinusoidalTimestepEmbed`, `cfg_combine`, `multi_cfg_combine`, `TransportFormulation`, `FlowMapConditioner`, `ImageGenSchedulerKind`, `shift_flow_timestep` |
| **2. Distillation et cache d'étapes** | MeanFlow (`2505.13447`), Shortcut (`2410.12557`), SCFM (`2510.17858`), sCM (`2410.11081`), DMD (`2311.18828`), DMD2 (`2405.14867`), TeaCache (`2411.19108`), TaylorSeer (`2503.06923`) | `synop_framework::distill::{mean_flow, shortcut_scfm, scm, dmd, losses}`, `synop_nn::looped_diffusion_mobius`, `synop_serve::exec::multimodal_runtime` | `MeanFlowTrainer`, `mean_flow_step`, `ShortcutScfmTrainer`, `shortcut_scfm_step`, `ScmTrainer`, `scm_consistency_loss`, `DmdTrainer`, `dmd_score_matching_grad`, `dmd2_gan_critic_loss`, `FeatureCacheForecaster`, `TaylorSeerForecaster`, `DiffusionCachePolicy`, `DiffusionStepCacheRuntime` |
| **3. Récompense, alignement et Flow RL** | ReFL (`2304.05977`), DRaFT (`2309.17400`), Diffusion-DPO (`2311.12908`), DDPO (`2305.13301`), Flow-GRPO (`2505.05470`), DanceGRPO (`2505.07818`), GRPO-Guard (`2510.22319`) | `synop_framework::{distill::refl, alignment::diffusion_dpo, rl::trainers::{diffusion::flow_grpo, video::video_grpo}}` | `DifferentiableReward`, `ReflTrainer`, `refl_direct_reward_loss`, `DiffusionDpoTrainer`, `diffusion_dpo_loss`, `ddpo_flow_grpo_loss`, `FlowGrpoTrainer`, `GrpoGuardConfig`, `grpo_guard_regulated_ratio`, `VideoGrpoTrainer`, `video_temporal_consistency_loss` |
| **4. Réseaux dorsaux, bouclé et attention vidéo** | DiT (`2212.09748`), SD3 MMDiT (`2403.03206`), Wan 2.1/2.2 (`2503.20314`), Mobius Shift (`2502.20307`), Radial Attn (`2506.19852`), SVG2 (`2505.18875`), SageAttention2 (`2411.10958`) | `synop_compute::multimodal_frontier_ops`, `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `ConvTranspose3d`, `PatchEmbed3d`, `Unpatchify3d`, `AudioVisualSyncBlock`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `UniversalImageGenEngine`, `UniversalVideoGenEngine` |
| **5. Vidéo causale et empaquetage de contexte** | Diffusion Forcing (`2407.01392`), CausVid (`2412.07772`), Vid2World (`2505.14357`), Self-Forcing (`2506.08009`), FramePack (`2504.12626`) | `synop_serve::exec::multimodal_runtime`, `synop_framework::distill::{causvid, self_forcing}` | `FramePackConfig`, `VideoFrameSlot`, `FramePackContextCompressor`, `RollingVideoKvCache`, `CausVidWorldDistillTrainer`, `causvid_world_distill_step`, `SelfForcingVideoTrainer` |
| **6. InternVL3.5 et InternVideo** | InternVL3.5 (`2508.18265`), InternVideo2.5 (`2501.12386`) | `synop_vision::multimodal_routers`, `synop_serve::exec::multimodal_runtime`, `synop_framework::rl::trainers::llm::cascade_rl`, `SynOP-Serve::modalities::mllm` | `VisualResolutionRouter`, `HierarchicalVideoCompressor`, `VisionEncodeTicket`, `DecoupledVisionPrefillPipeline`, `CascadeRlOrchestrator`, `CascadeKlHandoff`, `UniversalMllmEngine`, `VisionTower`, `MmProjector`, `AudioTower` |
| **7. Modèles du monde interactifs** | V-JEPA 2 (`2506.09985`), DreamerV3 (`2301.04104`), Cosmos (`2501.03575`), DIAMOND (`2405.12399`), Genie (`2402.15391`), IRIS (`2209.00588`) | `synop_nn::world_physical`, `synop_vision::multimodal_routers`, `synop_framework::rl::trainers::world::dreamer`, `SynOP-Serve::modalities::world_model` | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyConfig`, `Vjepa3dPredictorBlock`, `DreamerTrainer`, `dreamer_lambda_returns`, `world_dynamics_kl_loss`, `UniversalWorldModelEngine` |
| **8. Réseaux dorsaux de vision et rendu 3D** | ResNet (`1512.03385`), ViT (`2010.11929`), CaiT (`2103.17239`), Swin (`2103.14030`), ConvNeXt (`2201.03545`), Deformable DETR (`2010.04159`), FPN (`1612.03144`), SENet (`1709.01507`), EfficientNet (`1905.11946`), STN (`1506.02025`), Mask R-CNN (`1703.06870`), GIoU (`1902.09630`), Mixup (`1710.09412`), CutMix (`1905.04899`), Random Erasing (`1708.04896`), 3DGS (`2308.04079`), NeRF (`2003.08934`), Instant-NGP (`2201.05989`), PointNet (`1612.00593`), PointNet++ (`1706.02413`) | `synop_nn::{module, spatial_attn}`, `synop_vision::{blocks, ops, transforms}`, `synop_3d::{gs3d, nerf, pointnet, ops}` | `ResidualBlock`, `PatchEmbed2d`, `VitVisionBlock`, `LayerScale2d`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `ConvNeXtBlock`, `MultiScaleDeformableAttention`, `FeaturePyramidNetwork`, `SqueezeExcite2d`, `MbConvBlock`, `roi_align_2d`, `grid_sample_2d`, `giou_loss_boxes`, `VisionPipeline`, `VisionTransforms`, `GaussianSplat3dScene`, `InstantNgpNerfModel`, `PointNet2SetAbstraction` |
