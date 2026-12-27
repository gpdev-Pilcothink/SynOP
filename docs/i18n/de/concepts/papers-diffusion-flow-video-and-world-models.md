# Forschungspapier-Referenzenzyklopädie — Band 3: Bild-Diffusion, Flow Matching, Videogenerierung, Vision/3D & interaktive Weltmodelle

:::tldr
- **Umfang & Verankerung** | Band 3 bildet **65 begutachtete und arXiv-Forschungspapiere** aus den Bereichen **Bild-Diffusion & Flow Matching**, **Few-Step-Flow-/Konsistenz-Destillation & Step-Caching**, **Diffusions-Präferenz-Alignment & Online-RL**, **raumzeitliche Videodiffusion & dünnbesetzte/quantisierte Attention**, **autoregressive kausale Videogenerierung & Context-Packing**, **multimodale Vision-Language-Effizienz**, **interaktive Weltmodelle** sowie **Vision-Backbones & neuronales 3D-Rendering** direkt auf ihre verifizierten Rust-`struct`-, `enum`-, `trait`- und `fn`-Implementierungen über die SynOP-Schichten 1, 3, 5, 6 sowie das externe `SynOP-Serve` ab.
- **Strikte Schichtisolation (`INV-5`)** | Mathematische Kernel liegen in Schicht 1 (`synop-compute`), differenzierbare Architekturprimitive in Schicht 3 (`synop-nn`, `synop-vision`, `synop-3d`), reine trainingsfreie Inferenz-Laufzeiten in Schicht 5 (`synop-serve`), strikt partitionierte Trainer (`distill::`, `alignment::`, `rl::`) in Schicht 6 (`synop-framework`) und konkrete Model-Serving-Kataloge im eigenständigen `SynOP-Serve`.
- **Objektgenaue Präzision** | Jedes implementierte Symbol ist mit seinem exakten Crate-/Modulpfad, wortgetreuen Bezeichner, Konfigurationsinvarianten, der mathematischen Formulierung sowie seiner Lebenszyklusrolle zwischen Training und Serving dokumentiert.
:::

---

## Architekturkarte: Forschungspapiere auf SynOP L1 / L3 / L5 / L6 / Serving-Objekte

```mermaid
flowchart TD
    subgraph PAPERS["Grundlagen der Forschungsliteratur"]
        P1["Flow Matching / Rectified Flow / DDPM / DDIM / EDM / DPM-Solver++"]
        P2["MeanFlow / Shortcut / SCFM / sCM (TrigFlow) / DMD & DMD2"]
        P3["TeaCache / TaylorSeer / Radial Attn / SVG2 / SageAttention2"]
        P4["ReFL / DRaFT / Diffusion-DPO / DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard"]
        P5["DiT / SD3 MMDiT / Wan 2.1-2.2 / Mobius Shift / Diffusion Forcing / CausVid / Self-Forcing / FramePack"]
        P6["InternVL3.5 (ViR, DvD, Cascade RL) / InternVideo2.5 (HiCo)"]
        P7["V-JEPA 2-AC / DreamerV3 / Cosmos / DIAMOND / Genie / IRIS"]
        P8["ResNet / ViT / Swin / ConvNeXt / Deformable DETR / FPN / SENet / 3DGS / NeRF / Instant-NGP / PointNet++"]
    end

    subgraph L1["Schicht 1: synop-compute (CPU- + CUDA-NVRTC-Kernel)"]
        C1["radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn"]
        C2["roi_align_2d / grid_sample_2d / giou_loss_boxes / nms_2d / window_partition_2d"]
        C3["gaussian_3d_project_splats / gaussian_splat_rasterize_fwd / hash_grid_encode_fwd / nerf_volume_render_fwd"]
    end

    subgraph L3["Schicht 3: synop-nn / synop-vision / synop-3d (Differenzierbare Module)"]
        N1["NoiseFlowScheduler / TransportFormulation / FlowMapConditioner / SinusoidalTimestepEmbed / cfg_combine"]
        N2["ConditionedDiTBlock / MMDiTBlock / LoopedDiTBlock / DualLoopStateCarry / LatentCycleShiftSchedule"]
        N3["CausalConv3d / ConvTranspose3d / PatchEmbed3d / Unpatchify3d / TaylorSeerForecaster"]
        N4["VisualResolutionRouter / HierarchicalVideoCompressor / Vjepa3dPredictorBlock / ActionConditionedDynamics"]
        N5["ResidualBlock / VitVisionBlock / SwinTransformerBlock / ConvNeXtBlock / MultiScaleDeformableAttention / FeaturePyramidNetwork"]
        N6["GaussianSplat3dScene / InstantNgpNerfModel / PointNet2SetAbstraction"]
    end

    subgraph L5["Schicht 5: synop-serve (Reine Inferenz-Laufzeit, INV-5)"]
        S1["DiffusionStepCacheRuntime (TeaCache + TaylorSeer)"]
        S2["RollingVideoKvCache / FramePackContextCompressor"]
        S3["DecoupledVisionPrefillPipeline (DvD)"]
    end

    subgraph L6["Schicht 6: synop-framework (Destillations-, Alignment- & RL-Trainer)"]
        F1["distill:: MeanFlowTrainer / ShortcutScfmTrainer / ScmTrainer / DmdTrainer / CausVidWorldDistillTrainer / SelfForcingVideoTrainer / ReflTrainer"]
        F2["alignment:: DiffusionDpoTrainer / diffusion_dpo_loss"]
        F3["rl:: FlowGrpoTrainer (GrpoGuardConfig) / VideoGrpoTrainer / CascadeRlOrchestrator / DreamerTrainer"]
    end

    subgraph SERVE["Extern: SynOP-Serve (Model-Serving-Kataloge)"]
        E1["UniversalImageGenEngine (MMDiT / DiT / UNet / LoopedDiT + DPM-Solver++ 2M)"]
        E2["UniversalVideoGenEngine (Wan 2.1-2.2 MoE / FramePack / CausVid / Self-Forcing + CausalVideoVae3d)"]
        E3["UniversalMllmEngine (ViR + HiCo + DvD + 20 MLLM Catalog)"]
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

## 1. Zeitkontinuierliches Flow Matching, Rectified Flow & Diffusions-Solver

### 1.1 Grundlagenpapiere

1. **DDPM** — Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley), *"Denoising Diffusion Probabilistic Models"*, NeurIPS 2020, [`arXiv:2006.11239`](https://arxiv.org/abs/2006.11239).
   - **Kernidee & Mathematik**: Modelliert die Datengenerierung als Umkehrung einer zeitdiskreten gaußschen Markov-Korruptionskette $q(x_t \mid x_0) = \mathcal{N}\!\big(\sqrt{\bar{\alpha}_t}\,x_0, (1 - \bar{\alpha}_t) I\big)$ mit $\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$, trainiert über vereinfachten $\epsilon$-Vorhersage-MSE $\mathbb{E}_{t, x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|_2^2\right]$ und die rückwärtigen Posterior-Varianzoptionen $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$ (`FixedSmall`) oder $\beta_t$ (`FixedLarge`).
2. **Improved DDPM** — Alex Nichol, Prafulla Dhariwal (OpenAI), *"Improved Denoising Diffusion Probabilistic Models"*, ICML 2021, [`arXiv:2102.09672`](https://arxiv.org/abs/2102.09672).
   - **Kernidee & Mathematik**: Ersetzt lineare $\beta_t$-Zeitpläne — die das Signal nahe $t \to T$ zu abrupt zerstören — durch den kumulativen Kosinus-Alpha-Zeitplan:
     $$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right).$$
3. **DDIM** — Jiaming Song, Chenlin Meng, Stefano Ermon (Stanford), *"Denoising Diffusion Implicit Models"*, ICLR 2021, [`arXiv:2010.02502`](https://arxiv.org/abs/2010.02502).
   - **Kernidee & Mathematik**: Verallgemeinert DDPM auf nicht-markovsche Inferenztrajektorien mit identischen Randverteilungen $q(x_t \mid x_0)$ und ermöglicht das Überspringen von Teilschritten über:
     $$x_{t_{\text{next}}} = \sqrt{\bar{\alpha}_{t_{\text{next}}}}\,\hat{x}_0(x_t, \epsilon_\theta) + \sqrt{1 - \bar{\alpha}_{t_{\text{next}}} - \sigma_t^2}\,\epsilon_\theta(x_t, t) + \sigma_t z, \qquad \sigma_t = \eta \sqrt{\frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t_{\text{next}}}}\right)},$$
     wobei $\eta = 0$ einen deterministischen Probability-Flow-ODE-Sampler ergibt.
4. **Classifier-Free Diffusion Guidance (CFG)** — Jonathan Ho, Tim Salimans (Google Research), *"Classifier-Free Diffusion Guidance"*, NeurIPS 2021 Workshop / 2022, [`arXiv:2207.12598`](https://arxiv.org/abs/2207.12598).
   - **Kernidee & Mathematik**: Trainiert bedingte und unbedingte Score-/Geschwindigkeitsschätzer gemeinsam und extrapoliert ohne Hilfsklassifikator entlang der bedingten Score-Richtung:
     $$\tilde{f}_\theta(x_t, c) = f_\theta(x_t, \varnothing) + w\big(f_\theta(x_t, c) - f_\theta(x_t, \varnothing)\big).$$
5. **EDM** — Tero Karras, Miika Aittala, Timo Aila, Samuli Laine (NVIDIA), *"Elucidating the Design Space of Diffusion-Based Generative Models"*, NeurIPS 2022, [`arXiv:2206.00364`](https://arxiv.org/abs/2206.00364).
   - **Kernidee & Mathematik**: Entkoppelt Vorkonditionierung, Rauschzeitpläne und ODE-/SDE-Integration und führt kontrollierten stochastischen Churn (`S_churn`, `S_tmin`, `S_tmax`, `S_noise`) ein, der das Rauschniveau vor einem deterministischen Integrationsschritt temporär auf $\hat{\sigma}_i = \sigma_i(1 + \gamma_i)$ mit $\gamma_i = \min(S_{\text{churn}} / N, \sqrt{2} - 1)$ anhebt.
6. **DPM-Solver & DPM-Solver++** — Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu (Tsinghua), *"DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps"*, NeurIPS 2022, [`arXiv:2206.00927`](https://arxiv.org/abs/2206.00927); sowie *"DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models"*, 2022, [`arXiv:2211.01095`](https://arxiv.org/abs/2211.01095).
   - **Kernidee & Mathematik**: Formuliert die Diffusions-Probability-Flow-ODE im Log-SNR-Raum $\lambda_t = \ln(\alpha_t / \sigma_t)$ mittels Datenvorhersage $D_\theta(x_t, t) \approx \hat{x}_0$, sodass geführtes Sampling numerisch stabil bleibt. Der Mehrschritt-Update 2. Ordnung (DPM-Solver++ 2M) mit $h_i = \lambda_{t_{\text{next}}} - \lambda_{t}$ und $r_i = h_{i-1} / h_i$ lautet:
     $$D_{\text{eff}} = \left(1 + \frac{1}{2 r_i}\right) D_i - \frac{1}{2 r_i} D_{i-1}, \qquad x_{t_{\text{next}}} = \frac{\sigma_{t_{\text{next}}}}{\sigma_t} x_t + \alpha_{t_{\text{next}}}\big(1 - e^{-h_i}\big) D_{\text{eff}}.$$
7. **Input Perturbation** — Mang Ning, Enver Sangineto, Angelo Porrello, Simone Calderara, Rita Cucchiara (Utrecht / Modena), *"Input Perturbation Reduces Exposure Bias in Diffusion Models"*, ICML 2023, [`arXiv:2301.11706`](https://arxiv.org/abs/2301.11706).
   - **Kernidee & Mathematik**: Mindert den Exposure Bias zwischen Training und Inferenz, indem ausschließlich die vorwärts verrauschte Eingabe $x_t$ mit gestörtem Rauschen $\epsilon_{\text{in}} = \epsilon + \gamma \xi$ ($\xi \sim \mathcal{N}(0, I)$) korrumpiert wird, während das unveränderte $\epsilon$ als Regressionsziel erhalten bleibt.
8. **Flow Matching** — Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le (Meta FAIR / Weizmann), *"Flow Matching for Generative Modeling"*, ICLR 2023, [`arXiv:2210.02747`](https://arxiv.org/abs/2210.02747).
   - **Kernidee & Mathematik**: Trainiert Continuous Normalizing Flows simulationsfrei durch Regression eines neuronalen Geschwindigkeitsfelds $v_\theta(x_t, t)$ auf bedingte Vektorfelder $u_t(x \mid x_1)$, die bedingte gaußsche Wahrscheinlichkeitspfade $p_t(x \mid x_1)$ erzeugen, und beweist identische erwartete Gradienten zum unhandhabbaren marginalen Flow Matching. Unter linearen Optimal-Transport-(OT-)Verschiebungspfaden ist die Geschwindigkeit entlang von Strahlen konstant.
9. **Rectified Flow** — Xingchao Liu, Chengyue Gong, Qiang Liu (UT Austin), *"Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"*, ICLR 2023, [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003).
   - **Kernidee & Mathematik**: Koppelt Rauschen $\epsilon \sim \mathcal{N}(0, I)$ und Daten $x_0$ entlang linearer Trajektorien $x_t = (1 - t) x_0 + t \epsilon$ mit Zielgeschwindigkeit $v = \epsilon - x_0$ und exakter Euler-ODE-Integration $x_{t_{\text{next}}} = x_t + (t_{\text{next}} - t) v_\theta(x_t, t)$. Rekursives Reflow begradigt Trajektorien bei nicht steigenden konvexen Transportkosten.

### 1.2 In SynOP implementierte Objekte

- **`NoiseScheduleKind`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::scheduler::NoiseScheduleKind`, re-exportiert unter `synop_nn::diffusion_flow::NoiseScheduleKind`)
  - **Varianten & Invarianten**:
    - `DdpmLinear { num_train_steps: usize, beta_start: f32, beta_end: f32 }` (`num_train_steps >= 2`, `0 < beta_start < beta_end < 1`)
    - `DdpmCosine { num_train_steps: usize, s: f32 }` (`num_train_steps >= 2`, `s >= 0.0`, begrenzt $\bar{\alpha}_t \in [10^{-5}, 0.9999]$)
    - `Ddim { num_train_steps: usize, beta_start: f32, beta_end: f32, eta: f32 }` (`eta` begrenzt auf `[0.0, 1.0]`)
    - `RectifiedFlow { shift: f32 }` (`shift > 0.0`; `shift > 1.0` wendet SD3-/Flux-/Wan-Auflösungs-Zeitverschiebung $t' = \frac{s \cdot t}{1 + (s - 1) t}$ an)
  - **Lebenszyklus**: Gemeinsam genutzt über L3-/L6-Vorwärtsverrauschung (Training) und L3-/`SynOP-Serve`-Rückwärts-ODE-/SDE-Integration (Serving).
- **`PredictionType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::PredictionType`)
  - **Varianten**: `Epsilon` (Standard-Rauschvorhersage), `Sample` (direkte Vorhersage des sauberen $x_0$) und `VPrediction` ($v = \sqrt{\bar{\alpha}_t}\epsilon - \sqrt{1 - \bar{\alpha}_t} x_0$).
  - **Lebenszyklus**: Steuert die Umrechnung zwischen Backbone-Ausgabe und $(\hat{x}_0, \hat{\epsilon})$ in `NoiseFlowScheduler::step_ex` sowie `UniversalImageGenEngine` (`SchedulerRuntime`).
- **`VarianceType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::VarianceType`)
  - **Varianten**: `FixedSmall` ($\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}(1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}})$) und `FixedLarge` ($\beta_{\text{step}} = 1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}}$).
  - **Lebenszyklus**: Auswahl der Posterior-Varianz im Serving für stochastische DDPM-/DDIM-Schritte.
- **`NoiseInjectionConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseInjectionConfig`)
  - **Felder & Invarianten**: `noise_offset: f32` (kanalweise gebroadcasteter `[B, C, 1, ...]`-Offset, der sowohl dem Eingaberauschen als auch dem Ziel hinzugefügt wird), `input_perturbation: f32` (Störung nach Ning et al., die ausschließlich dem Eingaberauschen hinzugefügt wird, während das Zielrauschen ungestört bleibt).
  - **Lebenszyklus**: Reine Trainings-Rauschaugmentierung über `NoiseFlowScheduler::prepare_training_noise`.
- **`FlowChurnConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::FlowChurnConfig`)
  - **Felder & Standardwerte**: `s_churn: f32` (`0.0`), `s_tmin: f32` (`0.0`), `s_tmax: f32` (`f32::INFINITY`), `s_noise: f32` (`1.0`). Wendet Karras-EDM-Churn $\gamma = \min(s_{\text{churn}} / N, \sqrt{2} - 1)$ vor der Euler-Integration an, wenn `s_churn > 0` und $t \in [s_{\text{tmin}}, s_{\text{tmax}}]$.
  - **Lebenszyklus**: Stochastischer Serving-Churn für `RectifiedFlow` innerhalb von `NoiseFlowScheduler::step_ex`.
- **`DiffusionStepOptions`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::DiffusionStepOptions`)
  - **Felder**: `prediction_type: PredictionType`, `variance_type: VarianceType`, `clip_sample: Option<f32>`, `dynamic_thresholding_ratio: Option<f32>` (Imagen-Quantil-Thresholding auf $\hat{x}_0$), `flow_churn: FlowChurnConfig`, `num_inference_steps: usize` (Standard `50`).
  - **Lebenszyklus**: Serving-Parameterpaket für `NoiseFlowScheduler::step_ex`.
- **`NoiseFlowScheduler`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseFlowScheduler`)
  - **Felder & Methoden**: Speichert `kind: NoiseScheduleKind` und das vorberechnete `alpha_cumprod: Vec<f32>`. Stellt deterministische L0-/L1-`Philox4x32`-Rauschgenerierung (`sample_gaussian`, `sample_gaussian_with_key`, domänengetrennt unter `RngDomain::DIFFUSION_INIT` und `RngDomain::DIFFUSION_STEP`), `sample_logit_normal_timesteps` ($t = \sigma(\mu + s \cdot \mathcal{N}(0, 1))$), `timesteps(num_inference_steps)` (absteigend `[1.0 -> 0.0]` der Länge `N + 1`), `alpha_bar`, `add_noise`, `add_noise_batch`, `prepare_training_noise`, `get_velocity`, `step`, `step_ex` und `sinusoidal_timestep_embedding` bereit.
  - **Lebenszyklus**: Training (Rauschvorbereitung, Logit-Normal-Sampling, Geschwindigkeitsziele, Vorwärtsverrauschung) und Serving (deterministische Rückwärts-ODE-/SDE-Schritte für Bild-, Video-, Weltmodell- und VLA-Aktionsköpfe).
- **`integrate_schedule_curve`** (`fn`, `synop-nn` :: `synop_nn::diffusion_flow::integrate_schedule_curve`)
  - **Signatur & Invarianten**: Integriert eine Zeitplan-Gewichtungsfunktion $f(t)$ über $[t_0, t_1]$ mittels zusammengesetzter 4-Punkt-Gauß-Legendre-Quadratur (`synop_math::calculus::QuadratureRule::GaussLegendre4`) über `panels.max(1)` Teilintervalle.
  - **Lebenszyklus**: Zeitplankalibrierung und ELBO-/SNR-Gewichtungsanalyse im Training und bei der Scheduler-Initialisierung.
- **`SinusoidalTimestepEmbed`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::SinusoidalTimestepEmbed`)
  - **Felder & Invarianten**: `freq_dim: usize` (gerade `> 0`), `d_out: usize` (`> 0`), `max_period: f32` (`10_000.0`), `fc1: Linear`, `fc2: Linear`. Implementiert `Module`; bildet skalare `[B]`-Zeitschritte über Fourier-Kosinus-/Sinusfrequenzen durch `Linear -> SiLU -> Linear` auf `[B, d_out]` ab.
  - **Lebenszyklus**: Training & Serving zur Zeitschritt-Konditionierung in DiT-, MMDiT- und UNet-Backbones.
- **`cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::cfg_combine`)
  - **Semantik & Invarianten**: Geräte-residente Classifier-Free Guidance `out = uncond + guidance_scale * (cond - uncond)`; validiert identischen Rang und identische Form zwischen `uncond` und `cond`.
  - **Lebenszyklus**: Serving-Inferenzführung innerhalb von Bild- und Videogenerierungs-Engines.
- **`multi_cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::multi_cfg_combine`)
  - **Semantik & Invarianten**: Mehrbedingungs-Verallgemeinerung `out = uncond + sum_k scale_k * (cond_k - uncond)` über beliebige Slices `&[(&DenseTensor, f32)]` (z. B. Text- + Bild- + Audio-Guidance) ohne Host-Roundtrips.
  - **Lebenszyklus**: Serving-Inferenzführung für multimodale Diffusionspipelines.
- **`TransportFormulation`** (`enum`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TransportFormulation`)
  - **Varianten & Validierungsinvarianten** (`validate`, `validate_conditioning_pair`):
    - `RectifiedFlow`: erfordert $t \in [0, 1]$.
    - `MeanFlow { r_t_ratio: f32 }`: erfordert endliches `r_t_ratio` in `[0, 1]` und pro Batch $0 \le r \le t \le 1$.
    - `ShortcutFlow { step_size_d: f32 }`: erfordert endliches `step_size_d > 0` und pro Batch $t \in [0, 1]$, $d > 0$.
    - `DiffusionForcing { per_frame_t: Vec<f32> }`: erfordert nicht-leeres `per_frame_t` mit allen Einträgen in `[0, 1]`.
    - `FlowSdeExploration { sigma_scale: f32 }`: erfordert endliches `sigma_scale >= 0`.
  - **Lebenszyklus**: Einheitlicher Konditionierungsvertrag als Brücke zwischen L3 `FlowMapConditioner`, L6-Flow-Destillations-/RL-Trainern und `SynOP-Serve` `ImageGenRequest::with_transport_formulation`.
- **`FlowMapConditioner`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FlowMapConditioner`)
  - **Felder & Invarianten**: `freq_dim: usize` (gerade `> 0`), `cond_dim: usize` (`> 0`), `max_period: f32` (`10_000.0`), `fc1: Linear` (`2 * freq_dim -> cond_dim`), `fc2: Linear` (`cond_dim -> cond_dim`). Implementiert `Module` und `ParamOverlay` (`forward_with_overlay`) sowie `derive_secondary_channel`, das primäre Zeitschritte `t` je `TransportFormulation` auf Standardwerte des Sekundärkanals abbildet.
  - **Lebenszyklus**: Training & Serving für dual-skalare `(t, r_or_d)`-Konditionierung von Rectified-Flow-, MeanFlow-, Shortcut-/SCFM-, Diffusion-Forcing- und Flow-SDE-Backbones.
- **`ImageGenSchedulerKind`** (`enum`, `SynOP-Serve` :: `modalities::image_gen::ImageGenSchedulerKind`)
  - **Varianten**: `RectifiedFlowEuler`, `Ddim` und `DpmSolver2` (Mehrschritt-DPM-Solver++ 2M 2. Ordnung im Log-SNR-Raum in `SchedulerRuntime`, der `prev_d0` und `prev_lambda` über Schritte hinweg speichert und Konvertierungen von `RectifiedFlow`, `Epsilon`, `Sample` und `VPrediction` nach $D_i = \hat{x}_0$ unterstützt).
  - **Lebenszyklus**: Externer `SynOP-Serve`-Serving-Scheduler-Selektor für `UniversalImageGenEngine`.
- **`shift_flow_timestep`** (`fn`, `SynOP-Serve` :: `modalities::video_gen::shift_flow_timestep`)
  - **Formel**: Exakte SD3-/Wan2.1-/HunyuanVideo-/LTX-Video-Verzerrung für verschobenen Rectified Flow $t_{\text{shifted}} = \frac{\text{shift}\cdot t}{1 + (\text{shift} - 1)t}$ für $t \in (0, 1)$ mit Randbegrenzung auf $[0, 1]$.
  - **Lebenszyklus**: Serving-Zeitschritt-Verzerrung in `UniversalVideoGenEngine`.

---

## 2. Few-Step-Flow-/Konsistenz-Destillation & trainingsfreies Step-Caching

### 2.1 Grundlagenpapiere

10. **MeanFlow** — Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He (CMU / MIT), *"Mean Flows for One-step Generative Modeling"*, NeurIPS 2025 (Oral), [`arXiv:2505.13447`](https://arxiv.org/abs/2505.13447).
    - **Kernidee & Mathematik**: Modelliert die mittlere Geschwindigkeit $u_\theta(z_t, r, t) = \frac{1}{t - r}\int_r^t v(z_\tau, \tau)\,d\tau$ über das Intervall $[r, t]$ statt der Momentangeschwindigkeit $v_t$. Differenzieren von $(t - r) u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\,d\tau$ nach $t$ liefert die **MeanFlow-Identität** mit der Jacobian-Vector-Product-(JVP-)Tangente $\frac{d}{dt} u_\theta$:
      $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_\theta - u_{\text{tgt}}\|_2^2 + c)^p}\right), \qquad \mathcal{L}_{\text{MF}} = w \cdot \frac{1}{D}\|u_\theta - u_{\text{tgt}}\|_2^2.$$
      Die Auswertung von $u_\theta(z_1, 0, 1)$ ergibt direkt einen 1-NFE-Generator ohne mehrstufige Destillation.
11. **Shortcut Models** — Kevin Frans, Danijar Hafner, Sergey Levine, Pieter Abbeel (UC Berkeley), *"One Step Diffusion via Shortcut Models"*, ICLR 2025 (Oral), [`arXiv:2410.12557`](https://arxiv.org/abs/2410.12557).
    - **Kernidee & Mathematik**: Konditioniert das Geschwindigkeitsnetz $s_\theta(x_t, t, d)$ sowohl auf den Zeitschritt $t$ als auch auf die Schrittweite $d \in \{2^{-k}\}$ und minimiert gemeinsam das Basis-Flow-Matching ($d = 0$) sowie die Zwei-Schritt-Selbstkonsistenz:
      $$x_{t+d} = x_t + d\,s_1, \quad s_{\text{tgt}} = \operatorname{sg}\!\left(\tfrac{1}{2}\big(s_\theta(x_t, t, d) + s_\theta(x_{t+d}, t + d, d)\big)\right), \quad \mathcal{L}_{\text{sc}} = \frac{1}{D}\|s_\theta(x_t, t, 2d) - s_{\text{tgt}}\|_2^2.$$
12. **SCFM** — Xu Cai, Yang Wu, Qianli Chen, Haoran Wu, Lichuan Xiang, Hongkai Wen, *"Shortcutting Pre-trained Flow Matching Diffusion Models is Almost Free Lunch"*, NeurIPS 2025, [`arXiv:2510.17858`](https://arxiv.org/abs/2510.17858).
    - **Kernidee & Mathematik**: Erweitert Shortcutting im Geschwindigkeitsraum auf die Post-Training-Destillation vortrainierter Flow-Matching-Modelle, indem kumulative Verschiebungskonsistenz über mehrteilige Teilschritt-Geschwindigkeitsmittelwerte $s_{\text{cum}} = \frac{1}{M}\sum_{m=1}^M s^{(m)}$ über die Spanne $2d$ erzwungen wird:
      $$\mathcal{L}_{\text{cum}} = \frac{4 d^2}{D}\|s_{2d} - s_{\text{cum}}\|_2^2.$$
13. **sCM & TrigFlow** — Cheng Lu, Yang Song (OpenAI), *"Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models"*, ICLR 2025 (Oral), [`arXiv:2410.11081`](https://arxiv.org/abs/2410.11081).
    - **Kernidee & Mathematik**: Vereinheitlicht Diffusions- und Flow-Parametrisierungen auf der **TrigFlow**-Hypersphäre $x_t = \cos\!\left(\frac{\pi}{2}t\right) x_0 + \sin\!\left(\frac{\pi}{2}t\right)\epsilon$ und stabilisiert zeitkontinuierliches Konsistenztraining $G_\theta(x_t, c, t) \approx \operatorname{sg}(G_\theta(x_{t - \Delta t}, c, t - \Delta t))$ mittels Pseudo-Huber-Verlust $\sqrt{\|d\|^2 + c^2} - c$ sowie linearem Tangenten-Warmup.
14. **DMD** — Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park (MIT / Adobe), *"One-step Diffusion with Distribution Matching Distillation"*, CVPR 2024, [`arXiv:2311.18828`](https://arxiv.org/abs/2311.18828).
    - **Kernidee & Mathematik**: Destilliert einen Mehrschritt-Teacher in einen 1-Schritt-Generator $x_{\text{fake}} = G_\theta(z, c)$ durch Minimierung der approximativen KL-Divergenz zwischen erneut verrauschten generierten und realen Verteilungen, deren Gradient sich auf die normierte Differenz zwischen einem Online-Fake-Score-Netz und dem eingefrorenen echten Teacher-Score reduziert, stabilisiert durch einen ODE-Regressionsanker:
      $$\nabla_{x_{\text{fake}}}\mathcal{L}_{\text{DMD}} = \frac{s_{\text{fake}}(x_t, c, t) - s_{\text{real}}(x_t, c, t)}{\operatorname{mean}(|x_{\text{fake}} - s_{\text{real}}|)}.$$
15. **DMD2** — Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman (MIT / Adobe), *"Improved Distribution Matching Distillation for Fast Image Synthesis"*, NeurIPS 2024 (Oral), [`arXiv:2405.14867`](https://arxiv.org/abs/2405.14867).
    - **Kernidee & Mathematik**: Eliminiert den kostspieligen gepaarten ODE-Regressionsdatensatz von DMD über eine **Two Time-Scale Update Rule (TTUR)** ($K$ Online-Fake-Score-Kritiker-Updates pro Generatorschritt) kombiniert mit einem nicht-sättigenden GAN-Diskriminatorverlust auf realen vs. generierten verrauschten Latenten:
      $$\mathcal{L}_D = -\log\sigma(D(x_{\text{real},t})) - \log\sigma(-D(x_{\text{fake},t})), \qquad \mathcal{L}_G^{\text{GAN}} = -\log\sigma(D(x_{\text{fake},t})).$$
16. **TeaCache** — Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao et al. (CAS / Alibaba / Fudan / NTU), *"Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model"*, CVPR 2025, [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108).
    - **Kernidee & Mathematik**: Nutzt die starke Korrelation zwischen günstigen relativen L1-Änderungen $\delta_t$ modulierter Zeitschritt-Embeddings und teuren DiT-Block-Ausgabeänderungen. Ein angepasstes kubisches Polynom $p(\delta_t) = |c_0 + c_1 \delta_t + c_2 \delta_t^2 + c_3 \delta_t^3|$ akkumuliert die Drift $\sum p(\delta_t)$ über übersprungene Schritte hinweg und löst eine vollständige DiT-Neuberechnung erst dann aus, wenn die akkumulierte Drift den Schwellenwert $\tau_{\text{L1}}$ erreicht.
17. **TaylorSeer** — Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang (SJTU / SDU / UESTC / HKUST-GZ), *"From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers"*, ICCV 2025, [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923).
    - **Kernidee & Mathematik**: Ersetzt passive Merkmalswiederverwendung durch Taylor-Extrapolation $k$-ter Ordnung ($k \in \{1, 2, 3\}$) über jüngste exakte Merkmalsschnappschüsse $\{F(t_i)\}$ mittels exakter rückwärtiger Newton-dividierter Differenzen (sowohl für äquidistante als auch nicht-äquidistante Zeitschrittgitter):
      $$\hat{F}(t_{\text{target}}) = \sum_{m=0}^{n-1} F[t_K, t_{K-1}, \dots, t_{K-m}] \prod_{j=0}^{m-1} (t_{\text{target}} - t_{K-j}).$$

### 2.2 In SynOP implementierte Objekte

- **`MeanFlowConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowConfig`)
  - **Felder & Invarianten**: `adaptive_p: f64` (`>= 0.0`, Standard `1.0`; `0.0` = ungewichteter MSE, `0.5` = Pseudo-Huber-Gradientenskalierung, `1.0` = Log-Cauchy-Skalierung), `adaptive_c: f64` (`> 0.0`, Standard `1e-3`), `jvp_clip_norm: Option<f64>` (`> 0.0`, falls gesetzt). Validiert über `validate()`.
  - **Lebenszyklus**: L6-Trainingskonfiguration für 1-NFE-MeanFlow-Destillation.
- **`MeanFlowStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowStepOutput`)
  - **Felder**: `r`, `t`, `interval_span` ($t - r$), `u_target`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss` (exakte glatte Stammfunktion $\Phi_p$, deren unbeschränkter Gradient gleich `d_u_pred` ist), `one_step_nfe_residual` ($\sqrt{\text{mse\_loss}}$), `d_u_pred` sowie `metrics: MetricMap`.
  - **Lebenszyklus**: L6-Trainingsschritt-Diagnose- und Gradienten-Payload.
- **`mean_flow_step`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_step`)
  - **Invarianten**: Erzwingt endliche, gleich lange Slices `(u_pred, v_t, jvp_du_dt)` sowie $0 \le r \le t \le 1$, wendet optionales L2-Clipping auf die Stop-Gradient-JVP-Tangente an und berechnet sowohl `d_u_pred[i] = w * (2/D) * (u_pred[i] - u_target[i])` als auch das glatte Stammfunktionspotenzial $\Phi_p$ (`ln_1p(sq_err_sum / c) / D` bei $p = 1$).
  - **Lebenszyklus**: Rein funktionaler L6-Trainings-Verlust-/Gradientenkernel.
- **`mean_flow_fixed_weight_surrogate`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_fixed_weight_surrogate`)
  - **Semantik**: Wertet `fixed_weight * (1 / D) * ||u_pred - u_target||_2^2` zur expliziten Stop-Gradient-Verifikation aus.
  - **Lebenszyklus**: L6-Trainings-Verifikationshilfsfunktion.
- **`MeanFlowTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowTrainer`)
  - **Felder & Methoden**: Zustandsbehafteter Trainer mit `MeanFlowConfig`, `CallbackChain`, laufendem `total_steps`, `mean_loss`, `one_step_nfe_residual`, `last_loss` und `last_one_step_nfe_residual`. `step_mean_flow` führt `mean_flow_step` aus, sendet `TrainEvent::StepEnd` und aktualisiert die laufende Telemetrie atomar.
  - **Lebenszyklus**: L6-Training (`distill::`) — Nicht-RL-Flow-Destillierer.
- **`ShortcutScfmConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmConfig`)
  - **Felder & Invarianten**: `sc_weight: f64` (`>= 0.0`, Standard `1.0`), `fm_weight: f64` (`>= 0.0`, Standard `0.25`), `cumulative_weight: f64` (`>= 0.0`, Standard `0.1`).
  - **Lebenszyklus**: L6-Trainingskonfiguration, die Shortcut Models und SCFM vereint.
- **`ShortcutScfmStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmStepOutput`)
  - **Felder**: `t`, `step_size_d`, `s_target` ($\frac{1}{2}(s_1 + s_2)$), `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss`, `d_s_2d`, `d_s_base: Option<Vec<f64>>`, `metrics: MetricMap`.
  - **Lebenszyklus**: L6-Trainings-Gradienten- und Metrik-Payload.
- **`shortcut_midpoint_state`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_midpoint_state`)
  - **Invarianten**: Berechnet den Euler-Mittelpunkt $x_{t+d} = x_t + d\,s_1$ für endliche, gleich lange Slices und $d \in (0, 1]$.
  - **Lebenszyklus**: L6-Trainings-Hilfsfunktion zum Trajektorien-Bootstrapping.
- **`cumulative_velocity_from_steps`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::cumulative_velocity_from_steps`)
  - **Invarianten**: Mittelt $M \ge 1$ gleich große Teilschritt-Geschwindigkeiten zu $s_{\text{cum}} = \frac{1}{M}\sum_m s^{(m)}$ über $[t, t + 2d]$.
  - **Lebenszyklus**: L6-Trainings-Builder für kumulative SCFM-Zielwerte.
- **`shortcut_step_sizes`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_step_sizes`)
  - **Invarianten**: Erzeugt dyadische Schrittweiten $[2^{-\text{max\_pow2}}, \dots, 1/2]$ für `max_pow2 in 1..=30`.
  - **Lebenszyklus**: L6-Trainings- & Serving-Generator für dyadische Schrittweitenpläne.
- **`shortcut_scfm_step`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_scfm_step`)
  - **Invarianten**: Erzwingt $t \in [0, 1)$, $d > 0$, $t + 2d \le 1 + 10^{-9}$; liefert exakte analytische Gradienten `d_s_2d` (Kombination aus Selbstkonsistenz und optionaler $4 d^2$-skalierter kumulativer SCFM-Konsistenz) sowie optional `d_s_base` für den Flow-Matching-Ankerverlust.
  - **Lebenszyklus**: Rein funktionaler L6-Trainingskernel.
- **`ShortcutScfmTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmTrainer`)
  - **Methoden**: `new`, `with_callback`, `step_shortcut`, `reset_telemetry` sowie laufende Mittelwert-Zugriffe (`mean_total_loss`, `mean_sc_loss`, `mean_fm_loss`, `mean_cumulative_loss`).
  - **Lebenszyklus**: Zustandsbehafteter L6-Training-Trainer (`distill::`).
- **`ScmBatchItem` & `ScmConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::scm::{ScmBatchItem, ScmConfig}`)
  - **Felder**: `ScmBatchItem` speichert `clean_sample`, `noise`, `conditioning`, `t_high`, `t_low`; `ScmConfig` konfiguriert `train: TrainConfig`, `huber_c: f64` (`0.05`) und `tangent_warmup_steps: usize` (`10`).
  - **Lebenszyklus**: L6-Trainings-Batch und -Konfiguration für sCM-/TrigFlow-Destillation.
- **`ScmTrainer<G: GeneratorBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::scm::ScmTrainer`)
  - **Mechanik**: Konstruiert sphärische TrigFlow-Zustände $x_t = \cos(\frac{\pi}{2}t) x_0 + \sin(\frac{\pi}{2}t)\epsilon$ (`trigflow_state`), erzwingt das exakte saubere Randziel bei `t_low <= 1e-4` bzw. andernfalls die Stop-Gradient-Selbstvorhersage des Generators, skaliert den Verlust per linearem Warmup $\min(1, (\text{step} + 1) / \text{tangent\_warmup\_steps})$ und wendet geclippte Parameterschritte über `GeneratorBackend` an.
  - **Lebenszyklus**: L6-Training (`distill::`) — zeitkontinuierlicher Konsistenz-Destillierer.
- **`scm_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::scm_consistency_loss`)
  - **Formel & Invarianten**: Berechnet den gewichteten Pseudo-Huber-Verlust $\frac{w}{D}\sum_i (\sqrt{d_i^2 + c^2} - c)$ mit $c = \max(\text{huber\_c}, 10^{-5})$ und den exakten analytischen Gradienten $\frac{w}{D}\frac{d_i}{\sqrt{d_i^2 + c^2}}$.
  - **Lebenszyklus**: L6-Trainingskernel, aufgerufen von `ScmTrainer`.
- **`DmdBatchItem` & `DmdConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::dmd::{DmdBatchItem, DmdConfig}`)
  - **Felder**: `DmdBatchItem` enthält `noise`, `conditioning`, `diffusion_noise`, `timestep`, optional `real_sample` (für den DMD2-GAN-Kopf) und optional `ode_anchor` (für den DMD-Regressionsanker). `DmdConfig` definiert `train: TrainConfig`, `fake_score_lr: f64` (`1e-4`, strikt endlich `> 0`), `fake_score_steps_per_gen_step: usize` (Standard `2`, TTUR-Kritikerverhältnis), `normalize_dmd_grad: bool` (`true`), `gan_weight: f64` (`0.0`) und `regression_anchor_weight: f64` (`0.0`).
  - **Lebenszyklus**: L6-Trainings-Batch- und Hyperparameterspezifikation für DMD/DMD2.
- **`DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::dmd::DmdTrainer`)
  - **Mechanik**: Führt einen vierstufigen `train_step` aus: (1) 1-Schritt-Generierung $x_{\text{fake}} = G_\theta(z, c, 1.0)$ und Rectified-Flow-Neuverrauschung $x_t = (1 - t) x_{\text{fake}} + t\epsilon$ mit Begrenzung von $t$ auf $[10^{-4}, 1 - 10^{-4}]$; (2) TTUR-Online-Updates des Fake-Score-Kritikers über `fake_score_steps_per_gen_step` Iterationen; (3) optionales DMD2-GAN-Kritiker-Update auf neu verrauschten realen vs. generierten Samples; (4) normierter DMD-Score-Matching-Generatorgradient zuzüglich optionalem ODE-Regressionsanker, geclippter Schritt und optionale Veröffentlichung über `WeightSyncPort`.
  - **Lebenszyklus**: L6-Training (`distill::`) mit unidirektionaler `WeightSyncPort`-Übergabe ans Serving.
- **`dmd_score_matching_grad`**, **`fake_score_denoising_loss`**, **`dmd2_gan_critic_loss`**, **`dmd2_gan_generator_loss`**, **`dmd_regression_anchor_loss`** (`fn`s, `synop-framework` :: `synop_framework::distill::losses`)
  - **Formeln**:
    - `dmd_score_matching_grad`: $g_i = \frac{w_t}{D\cdot\text{norm}}(s_{\text{fake},i} - s_{\text{real},i})$ mit $\text{norm} = \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4})$ bei `normalize == true`.
    - `fake_score_denoising_loss`: `weight * mean((pred - target)^2)`.
    - `dmd2_gan_critic_loss`: $\operatorname{mean}(-\log\sigma(r) - \log\sigma(-f))$; `dmd2_gan_generator_loss`: $\operatorname{mean}(-\log\sigma(f))$.
    - `dmd_regression_anchor_loss`: $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ mit exaktem Gradienten $\frac{w}{D}(x_{\text{fake}} - x_{\text{anchor}})$.
  - **Lebenszyklus**: Analytische L6-Trainings-Verlust-/Gradientenprimitive, gemeinsam genutzt von `DmdTrainer` und `SelfForcingVideoTrainer`.
- **`FeatureCacheForecaster`** (`trait`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FeatureCacheForecaster`)
  - **Vertrag**: Dyn-kompatible (`Send + Sync`, verifiziert über `const _: Option<&dyn FeatureCacheForecaster> = None`) L3-Schnittstelle mit `name`, `order`, `len`, `is_empty`, `reset`, `observe(&mut self, t: f32, feature: DenseTensor)` und `forecast(&self, ctx: &ComputeContext, target_t: f32) -> ComputeResult<DenseTensor>`.
  - **Lebenszyklus**: L3-Serving-Inferenzbeschleunigungs-SPI für DiT- und Looped-DiT-Denoising-Schleifen.
- **`TaylorSeerForecaster`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TaylorSeerForecaster`)
  - **Felder & Invarianten**: `order: usize` (`1..=3`), gleitende Historie `history: Vec<(f32, DenseTensor)>` begrenzt auf `order + 1` strikt verschiedene Zeitschritte (Deduplizierung von Koordinaten innerhalb von `1e-9`) und `expected_shape`-Prüfung. `newton_weights(target_t)` löst die `f64`-Tabelle der Newton-dividierten Differenzen auf Einheitsbasisvektoren per Horner-Auswertung, und `forecast` führt eine zu 100 % geräte-residente gewichtete Tensorsumme über gecachte `DenseTensor` aus.
  - **Lebenszyklus**: Trainingsfreies L3-Serving-Primitiv zur Merkmalsvorhersage.
- **`DiffusionCachePolicy`**, **`DiffusionCacheTelemetry`** & **`DiffusionStepCacheRuntime`** (`enum`, `struct`, `struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Varianten & Invarianten**:
    - `DiffusionCachePolicy::TeaCache { l1_drift_threshold: f32, rescale_poly: [f32; 4] }`: wertet $|c_0 + x(c_1 + x(c_2 + x c_3))|$ mittels Horner-Schema auf $|{\text{timestep\_embed\_delta\_l1}}|$ aus, akkumuliert die Drift bis `>= l1_drift_threshold` und liefert bei übersprungenen Schritten die zuletzt gecachten Merkmale aus.
    - `DiffusionCachePolicy::TaylorSeer { order: usize, compute_interval: usize, max_extrapolation_steps: usize }`: erfordert `order in 1..=3` und `compute_interval >= 1`; sammelt zunächst `order + 1` exakte Schnappschüsse zum Warmup, erzwingt monotone `step_idx` sowie `max_extrapolation_steps` und wertet exakte In-Place-`f64`-Newton-rückwärts-dividierte Differenzen innerhalb von `predict_or_get_features` aus.
    - `DiffusionCacheTelemetry` meldet `total_steps`, `computed_steps`, `skipped_steps` und `speedup_factor = total_steps / computed_steps`.
  - **Lebenszyklus**: Reine L5-Serving-Laufzeit (`INV-5`: keinerlei Trainingsimporte), direkt genutzt von `UniversalImageGenEngine` und `UniversalVideoGenEngine`.

---

## 3. Direkt differenzierbare Belohnung, Präferenz-Alignment & Online-Diffusions-/Flow-RL

### 3.1 Grundlagenpapiere

18. **ImageReward & ReFL** — Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, Yuxiao Dong (Tsinghua / Zhipu), *"ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation"*, NeurIPS 2023, [`arXiv:2304.05977`](https://arxiv.org/abs/2304.05977).
    - **Kernidee & Mathematik**: Trainiert ein allgemeines menschliches Präferenz-Belohnungsmodell (`ImageReward`) und führt **Reward Feedback Learning (ReFL)** ein, das differenzierbare Belohnungsgradienten direkt durch eine spätstufige entrauschte Vorhersage $\hat{x}_0$ rückpropagiert und gleichzeitig gegen Drift vom vortrainierten Modell regularisiert.
19. **DRaFT** — Kevin Clark, Paul Vicol, Kevin Swersky, David J. Fleet (Google DeepMind), *"Directly Fine-Tuning Diffusion Models on Differentiable Rewards"*, ICLR 2024, [`arXiv:2309.17400`](https://arxiv.org/abs/2309.17400).
    - **Kernidee & Mathematik**: Zeigt, dass vollständige Trajektorien-Rückpropagation durch differenzierbare Belohnungen speicherprohibitiv ist, und schlägt **DRaFT-$K$** vor, das den Gradientenfluss strikt auf die letzten $K$ Denoising-Schritte (`trunc_backprop_steps`) begrenzt.
20. **Diffusion-DPO** — Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, Nikhil Naik (Salesforce AI / Stanford), *"Diffusion Model Alignment Using Direct Preference Optimization"*, CVPR 2024, [`arXiv:2311.12908`](https://arxiv.org/abs/2311.12908).
    - **Kernidee & Mathematik**: Überträgt DPO auf Diffusions-/Flow-Modelle, indem das unhandhabbare Trajektorien-Log-Likelihood-Verhältnis durch die ELBO-Denoising-MSE-Differenz zwischen bevorzugten (`w`) und abgelehnten (`l`) Trajektorien relativ zu einem eingefrorenen Referenzmodell ersetzt wird:
      $$m = -\frac{\beta}{2}\Big[\big(\text{MSE}_\theta(w) - \text{MSE}_{\text{ref}}(w)\big) - \big(\text{MSE}_\theta(l) - \text{MSE}_{\text{ref}}(l)\big)\Big], \qquad \mathcal{L}_{\text{Diff-DPO}} = -\log\sigma(m).$$
21. **DDPO** — Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine (UC Berkeley / MIT), *"Training Diffusion Models with Reinforcement Learning"*, ICLR 2024, [`arXiv:2305.13301`](https://arxiv.org/abs/2305.13301).
    - **Kernidee & Mathematik**: Formuliert mehrstufiges Rückwärts-Denoising als Markov-Entscheidungsprozess mit endlichem Horizont, bei dem jeder stochastische Übergangsschritt exakte gaußsche Übergangs-Log-Wahrscheinlichkeiten $\log p_\theta(x_{t-1} \mid x_t, c)$ liefert und damit PPO-geclippte Policy-Gradient-Updates für beliebige nicht-differenzierbare Black-Box-Belohnungen ermöglicht.
22. **Flow-GRPO** — Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, Wanli Ouyang, *"Flow-GRPO: Training Flow Matching Models via Online RL"*, 2025, [`arXiv:2505.05470`](https://arxiv.org/abs/2505.05470).
    - **Kernidee & Mathematik**: Überführt deterministische Rectified-Flow-ODEs in randverteilungsäquivalente Flow-SDEs, um stochastische Übergangs-Log-Wahrscheinlichkeiten pro Schritt freizulegen, und kombiniert diese mit kritikerfreien Group-Relative-Policy-Optimization-(GRPO-)Advantages über prompt-gruppierte Rollouts hinweg.
23. **DanceGRPO** — Zeyue Xue, Jie Wu, Yu Gao et al. (ByteDance Seed / HKU), *"DanceGRPO: Unleashing GRPO on Visual Generation"*, 2025, [`arXiv:2505.07818`](https://arxiv.org/abs/2505.07818).
    - **Kernidee & Mathematik**: Vereinheitlicht GRPO sowohl für Diffusions- als auch für Rectified-Flow-Bild-/Videogenerierung (Text-to-Image, Text-to-Video und Image-to-Video) mittels geteilten Initialisierungsrauschens je Gruppe sowie gewichteter Surrogat-Aggregation pro Zeitschritt bzw. pro Chunk über raumzeitliche Trajektorien.
24. **GRPO-Guard** — Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, Meng Wang, Pengfei Wan, Xiaodan Liang, *"GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping"*, 2025, [`arXiv:2510.22319`](https://arxiv.org/abs/2510.22319).
    - **Kernidee & Mathematik**: Diagnostiziert Reward Hacking in Flow-GRPO/DanceGRPO als starke gruppenübergreifende Varianzexplosion der Log-Verhältnisse $\sigma_t \gg \sigma_{\text{target}}$ bei stark verrauschten Zeitschritten. Normiert gruppenübergreifende Log-Verhältnisse pro Zeitschritt $\Delta_i = \log \pi_\theta - \log \pi_{\text{old}}$ durch $s_t = \max\!\big(1, \sqrt{\operatorname{Var}(\Delta) + \epsilon} / \sigma_{\text{target}}\big)$ vor dem asymmetrischen Clipping $\operatorname{clip}(\exp(\Delta_i / s_t), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})$ und skaliert ungeclippte Gradienten mit $1 / s_t$.

### 3.2 In SynOP implementierte Objekte

- **`DifferentiableReward`** (`trait`, `synop-framework` :: `synop_framework::distill::refl::DifferentiableReward`)
  - **Vertrag**: Offenes `Send + Sync`-SPI mit `score_and_grad(&self, traj: &DenoisingTrajectory, pred: &[f32]) -> FrameworkResult<(f32, Vec<f32>)>` für differenzierbare Belohnungsbewerter wie ImageReward, HPSv2, PickScore oder VideoAlign.
  - **Lebenszyklus**: L6-Trainings-SPI (`distill::`).
- **`ReflConfig` & `ReflTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::refl`)
  - **Felder & Mechanik**: `ReflConfig` setzt `train: TrainConfig`, `reward_scale: f64` (`1.0`), `anchor_weight: f64` (`0.1`) und `trunc_backprop_steps: usize` (`1`, DRaFT-$K$). `ReflTrainer::train_step` fragt `PolicyBackend` ab, wertet `DifferentiableReward::score_and_grad` aus, kombiniert den Anker-MSE-Gradienten mit `-reward_scale * d_rew_d_pred`, prüft die Endlichkeit und wendet geclippte Policy-Schritte an.
  - **Lebenszyklus**: L6-Training (`distill::`, strikt vom Online-`rl::` getrennt, da analytische Belohnungsgradienten statt Policy-Gradient-Exploration verwendet werden).
- **`refl_direct_reward_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::refl_direct_reward_loss`)
  - **Formel**: Wertet $-\text{reward\_scale}\cdot r + \text{anchor\_weight}\cdot \frac{1}{D}\|p - p_{\text{ref}}\|_2^2$ aus und liefert die exakten Ankergradienten $\frac{2\cdot\text{anchor\_weight}}{D}(p_i - p_{\text{ref},i})$.
  - **Lebenszyklus**: L6-Trainings-Verlustprimitiv.
- **`DiffusionDpoConfig` & `DiffusionDpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::alignment::diffusion_dpo`)
  - **Felder & Mechanik**: `DiffusionDpoConfig` speichert `train: TrainConfig` und `beta: f64` (Standard `100.0`, strikt endlich `> 0`; typischerweise `500..5000` für rohen Diffusions-MSE oder `1..10` für normierte Flow-Geschwindigkeit). `DiffusionDpoTrainer::train_step` paart `PreferencePair<DenoisingTrajectory>` in bevorzugte/abgelehnte Samples, ruft `diffusion_dpo_loss` auf, protokolliert `diffusion_dpo/{loss,margin,accuracy}` und aktualisiert `PolicyBackend`.
  - **Lebenszyklus**: L6-Training (`alignment::`) — paarweiser Offline-Präferenztrainer für Bild- (`T = 1`) und Video-Trajektorien (`T > 1`).
- **`diffusion_dpo_loss`** (`fn`, `synop-framework` :: `synop_framework::alignment::losses::diffusion_dpo_loss`)
  - **Formel**: Berechnet $m = -0.5\beta\big((\text{MSE}_w - \text{MSE}_{\text{ref},w}) - (\text{MSE}_l - \text{MSE}_{\text{ref},l})\big)$, $\mathcal{L} = -\log\sigma(m)$ sowie die exakten analytischen Gradienten `grad_w` und `grad_l` bezüglich der vorhergesagten Geschwindigkeits-/Rauschvektoren.
  - **Lebenszyklus**: L6-Trainings-Präferenzverlustkernel.
- **`ddpo_flow_grpo_loss`** (`fn`, `synop-framework` :: `synop_framework::rl::losses::diffusion_control::ddpo_flow_grpo_loss`)
  - **Formel & Invarianten**: Berechnet den normierten, schrittweise gewichteten geclippten PPO-/GRPO-Surrogatverlust mit asymmetrischen Grenzen `[1 - clip_low, 1 + clip_high]`, exakten Log-Wahrscheinlichkeits-Gradienten (`0.0` bei Clipping, sonst `-wt * ratio * adv`) und optionaler Referenz-KL-Strafe unter `KlEstimator::{K1, K2, K3}`.
  - **Lebenszyklus**: L6-Trainings-Kernverlust (`rl::`), gemeinsam genutzt von `FlowGrpoTrainer` und `VideoGrpoTrainer`.
- **`GrpoGuardConfig`**, **`GrpoGuardRatioOutput`** & **`grpo_guard_regulated_ratio`** (`struct`, `struct`, `fn`, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **Felder & Invarianten**: `target_std: f64` (`0.2`, `> 0`), `variance_eps: f64` (`1e-8`, `> 0`), `eps_low: f64` (`0.2`, in `(0, 1)`), `eps_high: f64` (`0.28`, `> 0`), `center_log_ratios: bool` (`false`), `always_normalize: bool` (`false` = nur dämpfen, wenn $\sigma_t > \text{target\_std}$). `grpo_guard_regulated_ratio` berechnet gruppenübergreifenden Mittelwert/Standardabweichung, den Divisor `normalization_scale`, begrenzte regulierte Log-Verhältnisse (`[-20, 20]`), `unclipped_ratios`, `regulated_ratios` in `[1 - eps_low, 1 + eps_high]` sowie `clip_fraction`.
  - **Lebenszyklus**: L6-Training (`rl::`) — Varianzregulations-Schutzmechanismus gegen Diffusions-/Flow-Reward-Hacking.
- **`FlowGrpoConfig` & `FlowGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **Felder & Mechanik**: Konfiguriert `group_size` (`4`), `ppo_epochs` (`1`), `clip_low`/`clip_high` (`0.1`), `kl_beta` (`0.02`), `kl_estimator` (`K3`), `advantage_kind: GrpoAdvantageKind` (`StandardGrpo`, `DrGrpo`, `Rloo`) und `video_early_step_boost: f32` (`1.0`). Das zuschaltbare `with_grpo_guard(GrpoGuardConfig)` leitet jedes `(group_id, t)`-Slice über `grpo_guard_regulated_ratio` und `guarded_flow_grpo_sample_loss` (Skalierung ungeclippter Gradienten mit `1 / scale_t`) und emittiert dabei `flow_grpo/grpo_guard_mean_scale` sowie optionale `WeightSyncPort`-Schnappschüsse.
  - **Lebenszyklus**: L6-Training (`rl::`) — vereinheitlichter DDPO-/Flow-GRPO-/DanceGRPO-/GRPO-Guard-Trainer über 5D-`[B, T, C, H, W]`-Trajektorien.
- **`VideoGrpoConfig` & `VideoGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::video::video_grpo`)
  - **Felder & Mechanik**: Arbeitet nativ auf `SamplePayload::Video` (`VideoTrajectory`) mit `temporal_smoothness_penalty: f64` (`0.1`), `flicker_penalty: f64` (`0.2`) und `early_chunk_weight: f32` (`1.25`-Multiplikator für die erste Hälfte kausaler Chunks). Subtrahiert `video_temporal_consistency_loss` vor der Gruppen-Advantage-Normierung (`StandardGrpo` / `DrGrpo` / `Rloo`) und `ddpo_flow_grpo_loss` von den rohen mehrachsigen Belohnungen.
  - **Lebenszyklus**: L6-Training (`rl::`) — videonativer RL-Trainer mit optionalem `WeightSyncPort`.
- **`video_temporal_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::video_temporal_consistency_loss`)
  - **Formel**: Berechnet $w_1 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - z_t\|_2^2 + w_2 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$ (Bewegungssprung-Strafe 1. Ordnung + Anti-Flimmer-Beschleunigungsstrafe 2. Ordnung) über `frame_latents: &[Vec<f32>]`.
  - **Lebenszyklus**: L6-Trainings-Regularisierer, gemeinsam genutzt von `VideoGrpoTrainer` und `SelfForcingVideoTrainer`.

---

## 4. Bild- & Video-Diffusions-Backbones, Looped-Diffusion & raumzeitliche Attention

### 4.1 Grundlagenpapiere

25. **DiT** — William Peebles, Saining Xie (UC Berkeley / NYU), *"Scalable Diffusion Models with Transformers"*, ICCV 2023, [`arXiv:2212.09748`](https://arxiv.org/abs/2212.09748).
    - **Kernidee & Mathematik**: Ersetzt konvolutionelle U-Net-Backbones durch isotrope gepatchte Vision Transformer mit Konditionierung über **AdaLN-Zero**: Eine nullinitialisierte Projektion bildet $\operatorname{SiLU}(c) \mapsto (\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2) \in \mathbb{R}^{6D}$ ab, moduliert LayerNorm als $\operatorname{LN}(x) \odot (1 + \gamma) + \beta$ und Residualzweige als $x + \alpha \odot f(\cdot)$ und garantiert so exakte Identitätsinitialisierung (`y == x`).
26. **Stable Diffusion 3 (MMDiT)** — Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller et al. (Stability AI), *"Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"*, ICML 2024, [`arXiv:2403.03206`](https://arxiv.org/abs/2403.03206).
    - **Kernidee & Mathematik**: Führt **Multimodal Diffusion Transformer (MMDiT)**-Zweistromblöcke ein, die getrennte Gewichte (AdaLN-Zero, QKV-Projektionen, QK-RMSNorm, Ausgabeprojektionen und FFNs) für visuelle Latent-Tokens $A \in \mathbb{R}^{B \times S_a \times D}$ und Text-Tokens $B \in \mathbb{R}^{B \times S_b \times D}$ pflegen, während $Q, K, V$ entlang der Sequenzachse ($S_a + S_b$) für gemeinsame bidirektionale Attention konkateniert werden — gepaart mit Logit-Normal-Zeitschritt-Sampling für Rectified Flow und auflösungsabhängigen Shift-Zeitplänen.
27. **Wan 2.1 / Wan 2.2 MoE-DiT** — Wan Team (Alibaba Group), *"Wan: Open and Advanced Large-Scale Video Generative Models"*, 2025, [`arXiv:2503.20314`](https://arxiv.org/abs/2503.20314).
    - **Kernidee & Mathematik**: Koppelt einen zeitlich kausalen 3D-Video-VAE (strikte linksseitige zeitliche Auffüllung für null Zukunftsleckage und gekacheltes Streaming-Decoding) mit einem 3D-Tubelet-gepatchten Flow-DiT mit faktorisierter 3D-$(t, h, w)$-RoPE und verschobenem Rectified Flow (`shift = 5.0`). Wan 2.2 erweitert die Architektur um Mixture-of-Experts-Denoising mit Zweibereichsgrenze (`boundary = 0.875`), das Experten für hohes vs. niedriges Rauschen spezialisiert.
28. **Mobius (Latent Cycle Shift)** — Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao, *"Mobius: Text to Seamless Looping Video Generation via Latent Shift"*, 2025, [`arXiv:2502.20307`](https://arxiv.org/abs/2502.20307).
    - **Kernidee & Mathematik**: Beseitigt Start-/End-Schleifennähte in der Videodiffusion ohne Nachtraining, indem vor jedem Denoising-Schritt eine zyklische Verschiebung entlang der Frame-Achse $f \mapsto (f + s_k) \bmod F$ auf den Video-Latent-Tensor angewendet und nach der Geschwindigkeitsvorhersage exakt rückverschoben wird.
29. **Radial Attention** — Muyang Li, Haocheng Xi, Song Han, Yujun Lin, Xingyang Li (MIT), *"Radial Attention: $\mathcal{O}(n\log n)$ Sparse Attention with Energy Decay for Long Video Generation"*, 2025, [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852).
    - **Kernidee & Mathematik**: Nutzt den raumzeitlichen Energieabfall über die zeitliche Distanz $\Delta t = |t_q - t_k|$, indem das zulässige räumliche Attention-Band logarithmisch abklingt, $\operatorname{band}(\Delta t) = \max\!\big(1, \lfloor W_{\text{base}} / 2^{\lfloor\log_2(\Delta t + 1)\rfloor}\rfloor\big)$, was die Attention-Komplexität von $O(N^2)$ auf $O(N \log N)$ reduziert.
30. **Sparse VideoGen2 (SVG2)** — Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang et al. (UC Berkeley / MIT / Stanford / Tsinghua), *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*, 2025, [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875).
    - **Kernidee & Mathematik**: Clustert Key-Tokens per $k$-Means, um semantisch verwandte Tokens in zusammenhängende Blöcke zu permutieren, bewertet Queries gegen Cluster-Zentroide zur Auswahl der Top-$k$ semantischen Cluster, berechnet verdichtete block-dünnbesetzte Attention und streut die Ausgaben zurück in die ursprüngliche Token-Reihenfolge.
31. **SageAttention2** — Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen (Tsinghua), *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*, ICML 2025, [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958).
    - **Kernidee & Mathematik**: Nutzt die Softmax-Verschiebungsinvarianz $\operatorname{softmax}(q (K - \bar{k})^\top) = \operatorname{softmax}(q K^\top)$, indem kanalweise Key-Mittelwerte $\bar{K}_c = \operatorname{mean}_t K_{t,c}$ vor der Low-Bit-Blockquantisierung subtrahiert werden, was gravierende Kanal-Ausreißer-Quantisierungsfehler in den Attention-Logits eliminiert.

### 4.2 In SynOP implementierte Objekte

- **`ConditionedDiTConfig` & `ConditionedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::diffusion_flow::dit`)
  - **Felder & Invarianten**: `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `cross_attn_kv_dim: Option<usize>`, `qk_norm`, `use_swiglu`, `mask_mode`, `pos_encoding`, `norm_eps`. `ada_ln_proj` ist bei der Konstruktion strikt nullinitialisiert, sodass der Block als exakte Identität (`y == x`) startet. Implementiert `Module` und `PortModule` (`PORT_HIDDEN`/`PORT_LATENT`/`PORT_INPUT` + `PORT_COND`/`PORT_TIMESTEP` + optional `PORT_ENCODER_KV`/`PORT_MASK`/`PORT_POSITION_IDS`) mit vollständiger `ParamOverlay`-(LoRA-/Quant-)Propagierung.
  - **Lebenszyklus**: Kern-DiT-Baustein für L3-Training & Serving.
- **`MMDiTConfig` & `MMDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::mmdit`)
  - **Felder & Invarianten**: Duale Ströme A (`ada_a`, `qkv_a`, optional `q_norm_a`/`k_norm_a` je Head-Dimension, `proj_a`, SwiGLU `mlp_{gate,up,down}_a`) und B (`*_b`), beide AdaLN-Zero-initialisiert. `forward` führt ein zu 100 % geräte-residentes `cat_dim` über $S_a + S_b$ gefolgt von nativer L1-`sdpa` und `slice_dim`-Rückteilung aus. Erfordert `d_model % n_heads == 0`.
  - **Lebenszyklus**: L3-Training & Serving — multimodaler Zweistrom-DiT-Block für SD3, FLUX, AuraFlow und Audio-Video-DiTs.
- **`CausalConv3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::CausalConv3d`)
  - **Felder & Invarianten**: Kapselt `Conv3d` mit `kernel_t` und `spatial_padding: [usize; 2]`. Stellt `kernel_t - 1` Null-Frames strikt auf der linken (Vergangenheits-)Seite der Zeitachse `dim = 2` via geräte-residentem `cat_dim` vor `conv3d` voran und garantiert so null Zukunftsframe-Leckage auf 5D-`[N, C, T, H, W]`-Tensoren.
  - **Lebenszyklus**: L3-Training & Serving — kausale 3D-Video-VAE-Encoder-/-Decoder-Schicht.
- **`ConvTranspose3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::ConvTranspose3d`)
  - **Felder & Invarianten**: `weight: [C_in, C_out, kD, kH, kW]`, optional `bias`, `stride`, `padding`, `output_padding: [usize; 3]`. Berechnet volumetrische transponierte Faltung auf `[N, C_in, D, H, W]` mit Work-Stealing-CPU-Parallelität.
  - **Lebenszyklus**: L3-Training & Serving — 3D-Video-VAE-Decoder und volumetrische Upsampling-Schicht.
- **`PatchEmbed3d` & `Unpatchify3d`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::video3d`)
  - **Felder & Invarianten**: `patch_size: [pt, ph, pw]` und lineares `proj`. `PatchEmbed3d::forward` führt ein geräte-residentes Rang-8-`reshape` + `permute_nd(&[0, 2, 4, 6, 1, 3, 5, 7])` aus, das `[B, C, T, H, W]` auf `(tokens: [B, gt*gh*gw, D], coords: Vec<[usize; 3]>)` abbildet und `(t, h, w)`-Gitterindizes für 3D-M-RoPE ausgibt. `Unpatchify3d::forward` führt die exakte inverse Rang-8-Permutation `permute_nd(&[0, 4, 1, 5, 2, 6, 3, 7])` zurück in 5D-Video-Latente aus.
  - **Lebenszyklus**: L3-Training & Serving — Ein-/Ausgabe-Tubelet-Codec für Video-DiTs.
- **`AudioVisualSyncBlock`**, **`ConvTranspose1d`** & **`SnakeActivation`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::audio_av`)
  - **Felder & Invarianten**: `AudioVisualSyncBlock` synchronisiert Video `[B, T_v, D]` und Audio `[B, T_a, D]` über bidirektionale Residual-Cross-Attention, die durch einen gaußschen Relativzeit-Ausrichtungsprior $-\frac{(t_q - t_k)^2}{2\sigma^2}$ (`temporal_sigma.max(1e-3)`) verzerrt wird. `ConvTranspose1d` implementiert geräte-residente transponierte 1D-Faltung über `conv_transpose2d(H=1)`, und `SnakeActivation` berechnet $x + \frac{1}{\alpha}\sin^2(\alpha x)$ mit kanalweise lernbarem `alpha`.
  - **Lebenszyklus**: L3-Training & Serving — Primitive für audiovisuelle Synchronisation und neuronale Vocoder im Modul `multimodal_gen`.
- **`LoopedDiTConfig` & `LoopedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **Felder & Invarianten**: Gewichtsgeteilter rekurrenter DiT-Block mit fusionierter L1-`adaln_rmsnorm` und `tanh`-begrenzten Residual-Gates (`gate_msa`, `gate_mlp`), **Self-Modulating Attention** (`sigmoid(self_mod_gate(h_mod1)) * attn_raw`) zur Vermeidung von Merkmalskollaps über Schleifen hinweg, `zero_init_adaln`, SwiGLU-/GELU-FFN sowie `forward_looped` / `forward_looped_with_overlay`, das alle $K$ Zwischenschleifen-Hidden-States einsammelt, sobald `collect_deep_supervision == true`.
  - **Lebenszyklus**: L3-Training (tiefe Supervision über $K$ gewichtsgekoppelte Schleifen) und Serving (parametereffiziente iterative Verfeinerung).
- **`DualLoopStateCarry`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::DualLoopStateCarry`)
  - **Felder & Invarianten**: Verwaltet `cur_norm`, `horiz_norm`, `vert_norm` (`RmsNorm`) sowie `horiz_gate_proj`, `vert_gate_proj` (`Linear(2D -> D)`). `carry_step` wendet konvexe Sigmoid-Interpolation $\text{acc} + \sigma(W[\operatorname{norm}(\text{acc}); \operatorname{norm}(\text{prev})])\odot(\text{prev} - \text{acc})$ unabhängig entlang der horizontalen Denoising-Schrittachse $t$ und der vertikalen Tiefenschleifenachse $k$ an und garantiert exakte Fixpunkterhaltung sowie strikte Beschränktheit auf die konvexe Hülle.
  - **Lebenszyklus**: L3-Training & Serving — Zustandstransport-Brücke für doppelt iterative maskierte und kontinuierliche Looped-Diffusion.
- **`LatentCycleShiftSchedule`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::LatentCycleShiftSchedule`)
  - **Felder & Invarianten**: `num_frames: usize` (`> 0`), `stride: usize`. `step_shift_offset` berechnet `(step_idx * stride) % num_frames` mit überlaufsicherer `u128`-Arithmetik; `shift_frames` / `unshift_frames` rufen L1-`roll(ctx, x, ±k, 1)` auf 4D-`[B, F, S, D]`-Latenten auf und garantieren bitidentische Roundtrip-Invertierbarkeit `unshift(shift(x, k), k) == x`.
  - **Lebenszyklus**: L3-Serving (und parameterfreie trainingsfreie Inferenz), aufgerufen von `UniversalVideoGenEngine`, wenn `VideoGenRequest::cycle_shift_stride` gesetzt ist.
- **`SharedMemoryFfnPool`**, **`MobiusBackwardResidual`**, **`MobiusAttentionReasoner`**, **`MobiusDecoupledConfig`**, **`MobiusReasoningOutput`** & **`MobiusDecoupledBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **Felder & Invarianten**: Entkoppelte Wissens-und-Schlussfolgerungs-Architektur, gemeinsam mit den Looped-Diffusionsprimitiven verortet. `SharedMemoryFfnPool` hält GENAU EINE `Arc`-teilbare `SwiGluExpertBank` (`num_experts`, `1 <= top_k <= num_experts`), geroutet über `moe_topk_permute_fwd` / `moe_unpermute_combine_fwd` ohne Parameterduplikation über Blöcke hinweg. `MobiusBackwardResidual` pflegt eine Bank aus flachem Anker und rotierendem Tiefenträger (`capacity >= 1`, fixiert Slot `0` ab `capacity >= 2`) mit inhaltsadressierter Soft-Attention und gegateter Rückwärts-Residualfusion $h + \sigma(W_g[h; c_{\text{mix}}])\odot W_p(c_{\text{mix}})$. `MobiusDecoupledBlock` führt `M = num_reasoners` unabhängige `MobiusAttentionReasoner`-Stufen aus, die denselben `SharedMemoryFfnPool` über `num_loops >= 1` Zyklen abfragen, und gibt `MobiusReasoningOutput` zurück.
  - **Lebenszyklus**: L3-Training & Serving — entkoppelte Reasoning-Speicher-Primitive im Verbund mit L0-CUDA-L2-Pinning.
- **`radial_spatiotemporal_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::radial_spatiotemporal_attn`)
  - **Signatur & Invarianten**: Dispatched über `NativeCuda`, `NativeCpu` und `HostBridged` auf dichten F32-Tensoren `Q` (`[B, H, N, D]`) und `K, V` (`[B, H_kv, N, D]`, `H % H_kv == 0`, `frames * spatial_tokens == N`). Wendet $\operatorname{band}(\Delta t) = \max(1, \text{base\_band\_width} \gg \lfloor\log_2(\Delta t + 1)\rfloor)$ sowie optionale `causal_temporal`-Maskierung an und liefert `(out, active_density)` zurück.
  - **Lebenszyklus**: L1-Compute-Kernel für Training und Serving von Langvideo-DiT-Self-Attention.
- **`svg2_semantic_block_sparse_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::svg2_semantic_block_sparse_attn`)
  - **Signatur & Invarianten**: Validiert `1 <= top_k_clusters <= num_clusters <= N`; führt deterministisches Lloyd-$k$-Means mit Stride-Initialisierung (`kmeans_iters`) aus, permutiert `K`/`V` in Cluster-Blöcke, routet jede Query zu `top_k_clusters` plus ihrem eigenen Cluster (garantiert strikt positive Softmax-Masse) und streut die Ausgaben zurück. Entspricht exakter dichter SDPA, wenn `top_k_clusters == num_clusters`.
  - **Lebenszyklus**: L1-Compute-Kernel für Serving und Langkontext-Training.
- **`sage_smooth_quant_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::sage_smooth_quant_attn`)
  - **Signatur & Invarianten**: Validiert `block_size >= 1` und `H % H_kv == 0`; subtrahiert den kanalweisen Key-Mittelwert $\bar{K}_c$, quantisiert `Q` und $K_{\text{smooth}}$ je `block_size`-Block auf symmetrisches INT8 (`[-127, 127]`) und berechnet stabilisiertes Online-Softmax mit FP32-Value-Akkumulation auf CPU und CUDA NVRTC.
  - **Lebenszyklus**: Quantisierter L1-Attention-Kernel für Hochdurchsatz-Serving.
- **`ImageGenArchFamily`**, **`ImageGenCatalogEntry`**, **`ImageGenConfig`**, **`ImageGenRequest`**, **`ImageGenTelemetry`**, **`ImageGenOutput`**, **`ImageVae2d`** & **`UniversalImageGenEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::image_gen`, mit den Katalog-Hilfsfunktionen `supported_image_gen_models`, `normalize_image_gen_model_type`, `lookup_image_gen_model`, `rgb_tensor_to_ppm_bytes`)
  - **Architekturabdeckung**: Katalogisiert 11 Modelle über 4 `ImageGenArchFamily`-Varianten: `MmDiTFlow` (`flux`, `sd3`, `auraflow`, `qwen_image`), `CrossAttnDiT` (`dit`, `pixart`, `lumina`, `hunyuan_dit`), `LatentUNet` (`sdxl`, `sd15`) und `LoopedDiTFlow` (`looped_dit`, direkt verdrahtet mit L3 `LoopedDiTBlock` + `FlowMapConditioner`). Enthält AutoencoderKL-kompatibles `ImageVae2d`, Dialekt-Kanonisierung für Diffusers sowie FLUX BFL/ComfyUI (`from_hf_dir`, `from_hf_dir_with_lora`), `with_transport_formulation`, `with_step_cache_policy` (`DiffusionStepCacheRuntime`) und `forward_looped_deep_supervision`.
  - **Lebenszyklus**: Externe reine Inferenz-Engine in `SynOP-Serve` (gemäß `INV-5` strikt außerhalb der Kern-Crates).
- **`VideoGenArchFamily`**, **`VideoGenCatalogEntry`**, **`VideoGenConfig`**, **`VideoAttentionBackend`**, **`VideoGenRequest`**, **`I2vConditioning`**, **`VideoGenTelemetry`**, **`VideoGenOutput`**, **`CausalVideoVae3d`**, **`UniversalVideoGenEngine`** & **`RollingVideoStreamSession`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::video_gen`, mit `supported_video_gen_models`, `normalize_video_gen_model_type`, `lookup_video_gen_model`)
  - **Architekturabdeckung**: Katalogisiert 13 Videoarchitekturen über 3 `VideoGenArchFamily`-Varianten: `SpatioTemporalFlowDiT` (`wan`, `wan2_2`, `wan2_2_moe`, `framepack`, `causvid`, `self_forcing`, `hunyuan_video`, `ltx_video`, `mochi`, `cosmos_predict`), `ExpertAdaptiveVideoDiT` (`cogvideox`, `opensora`) und `ImageToVideoUNet3D` (`svd`). Stellt wählbares `VideoAttentionBackend::{DenseFlash, RadialSpatiotemporal, Svg2SemanticSparse, SageSmoothInt8}`, `CausalVideoVae3d` mit zeitlichem Streaming-Tiling (`temporal_tile_frames`), TeaCache/TaylorSeer über `DiffusionStepCacheRuntime`, Mobius `cycle_shift_stride` sowie `RollingVideoStreamSession` gestützt auf L5 `RollingVideoKvCache` bereit.
  - **Lebenszyklus**: Externe reine Inferenz-Engine in `SynOP-Serve` (`generate_video`, `generate_i2v`, `generate_streaming_rolling_video`).

---

## 5. Autoregressive kausale Videogenerierung & Langhorizont-Context-Packing

### 5.1 Grundlagenpapiere

32. **Diffusion Forcing** — Boyuan Chen, Diego Marti Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann (MIT), *"Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion"*, NeurIPS 2024, [`arXiv:2407.01392`](https://arxiv.org/abs/2407.01392).
    - **Kernidee & Mathematik**: Vereint autoregressive Next-Token-Vorhersage und Vollsequenz-Diffusion, indem jedem Frame $f$ in einer Sequenz $x_{1:T}$ ein unabhängiges kontinuierliches Rauschniveau $t_f \in [0, 1]$ zugewiesen wird. Bei der Inferenz bleiben vergangene Kontext-Frames auf niedrigem Rauschen $t_{\text{ctx}}$ fixiert, während neu generierte Frames von $t = 1 \to 0$ entrauschen — was Rollouts mit variablem Horizont und kausale Stabilisierung unterstützt.
33. **CausVid** — Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang (MIT / Adobe), *"From Slow Bidirectional to Fast Autoregressive Video Diffusion Models"*, CVPR 2025, [`arXiv:2412.07772`](https://arxiv.org/abs/2412.07772).
    - **Kernidee & Mathematik**: Destilliert einen langsamen bidirektionalen Videodiffusions-Teacher in einen schnellen kausalen autoregressiven Few-Step-Student mit KV-Caching, indem frameweise kausale Student-Scores an den bidirektionalen Teacher-Score (sowie eine optionale Online-DMD-Fake-Score-Kritikerverschiebung) angepasst werden.
34. **Vid2World** — Siqiao Huang et al., *"Vid2World: Crafting Video Diffusion Models to Interactive World Models"*, 2025, [`arXiv:2505.14357`](https://arxiv.org/abs/2505.14357).
    - **Kernidee & Mathematik**: Transformiert vortrainierte nicht-kausale Videodiffusionsmodelle durch Kausalisierung und **kausale Aktionsführung** in aktionskonditionierte interaktive Weltmodelle, indem die aktionsinduzierte Score-Verschiebung des Students $(s_{\text{student}} - s_{\text{student},\varnothing})$ an das skalierte Aktionsdelta des Teachers $\gamma_a (s_{\text{teacher}} - s_{\text{teacher},\varnothing})$ angepasst wird.
35. **Self-Forcing** — Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman (Adobe / UT Austin), *"Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"*, NeurIPS 2025, [`arXiv:2506.08009`](https://arxiv.org/abs/2506.08009).
    - **Kernidee & Mathematik**: Beseitigt den Train-Test-Exposure-Bias in autoregressiver Videodiffusion, indem kausale Chunks während des Trainings konditioniert auf die **vom Student selbst zuvor generierten Chunks** (statt Ground-Truth-Teacher-Forced-Frames) ausgerollt werden, kombiniert mit ganzheitlichem DMD-Distribution-Matching und Nahtkontinuitäts-Regularisierung über Chunk-Grenzen hinweg auf der selbst ausgerollten Trajektorie.
36. **FramePack** — Lvmin Zhang, Shengqu Cai, Muyang Li, Gordon Wetzstein, Maneesh Agrawala (Stanford), *"Packing Input Frame Context in Next-Frame Prediction Models for Video Generation"*, 2025, [`arXiv:2504.12626`](https://arxiv.org/abs/2504.12626).
    - **Kernidee & Mathematik**: Begrenzt die Transformer-Kontextlänge unabhängig von der Videodauer auf $O(1)$, indem Anker-Sink-Frames und das jüngste Fenster in $1\times$-Auflösung bewahrt werden, während zunehmend ältere mittlere Verlaufsframes über geometrische Multi-Stride-Pooling-Stufen ($s \in [2, 4, 8, \dots]$) komprimiert werden, sodass die Gesamtanzahl aktiver Tokens nie ein hartes Speicherbudget überschreitet.

### 5.2 In SynOP implementierte Objekte

- **`FramePackConfig`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackConfig`)
  - **Felder & Invarianten**: `num_sink_frames`, `recent_window_frames`, `compression_strides: Vec<usize>` (jeder Eintrag `>= 2`), `max_total_context_tokens` (`> 0`), `tokens_per_frame` (`> 0`). `validate()` erzwingt überlaufgeprüfte Erfüllbarkeit `max_total_context_tokens >= (num_sink_frames + recent_window_frames).max(1) * tokens_per_frame`; `tokens_at_level(level)` berechnet `tokens_per_frame.div_ceil(stride).max(1)` für `level >= 1`.
  - **Lebenszyklus**: Reine L5-Serving-Konfiguration (`INV-5`).
- **`VideoFrameSlot` & `RollingVideoContextStats`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Felder**: `VideoFrameSlot` verwaltet `frame_idx`, das Diffusion-Forcing-Rauschniveau je Frame `noise_level_t` ($\ge 0$), `compression_level` (`0` = 1x unkomprimiert, `1..=L` = gepoolte Stufe), `token_count` und gepoolte `features: Vec<f32>`. `RollingVideoContextStats` meldet `total_frames_seen`, `active_frames_stored`, `active_context_tokens`, `compression_ratio` und `mean_active_noise_t`.
  - **Lebenszyklus**: L5-Serving-KV-Slot pro Frame und Kontext-Telemetrie.
- **`FramePackContextCompressor`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackContextCompressor`)
  - **Methoden & Mechanik**: `compress_frame` führt deterministisches, in `f64` akkumuliertes Average-Pooling über `[tokens_per_frame, feat_dim]`-Zeilen (oder zusammenhängende Merkmalsblöcke) mit Schrittweite `compression_strides[level - 1]` aus. `pack_middle_frames` verteilt das verbleibende mittlere Token-Budget von neu nach alt über feinere bis gröbere Pooling-Stufen und stellt anschließend die chronologische Reihenfolge wieder her.
  - **Lebenszyklus**: Hierarchischer L5-Serving-Video-KV-Kompressor.
- **`RollingVideoKvCache`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::RollingVideoKvCache`)
  - **Methoden & Invarianten**: Pflegt fixierte `sink_history`, `non_sink_history` sowie beschränkte chronologische `active_slots`. `push_frame` erzwingt streng monoton steigende `frame_idx`, endliches `noise_level_t >= 0` und durch `max_total_context_tokens` beschränkten $O(1)$-Neuaufbau selbst nach $10{,}000+$ Frames. `update_frame_noise` aktualisiert das Diffusion-Forcing-Rauschniveau $t_f$ eines bestehenden Frames in place während des Denoisings. `rewind_to_frame(frame_idx)` kürzt die Historie atomar auf `frame_idx` zurück für exaktes Verzweigen und Rollback in interaktiven Weltmodellen.
  - **Lebenszyklus**: Reine L5-Serving-Laufzeit, eingebettet sowohl in `UniversalVideoGenEngine` (`RollingVideoStreamSession`) als auch in `UniversalWorldModelEngine`.
- **`CausVidConfig`**, **`ActionGuidanceScores`**, **`CausVidStepOutput`**, **`causvid_world_distill_step`** & **`CausVidWorldDistillTrainer`** (`struct`s + `fn`, `synop-framework` :: `synop_framework::distill::causvid`)
  - **Felder & Formeln**: `CausVidConfig` speichert `score_matching_weight` (`1.0`), `dmd_weight` (`0.5`), `normalize_dmd` (`true`), `action_guidance_weight` (`0.25`), `action_guidance_scale` (`1.0`) und geometrisches `frame_weight_decay` (`1.0`, strikt `> 0`). `causvid_world_distill_step` berechnet frameweise normierte Gewichte $w_f$, optionale DMD-Verschiebung $s_{\text{eff}} = s_{\text{teacher}} - \lambda_{\text{dmd}}(s_{\text{fake}} - s_{\text{teacher}}) / \text{norm}_f$, optionalen Vid2World-Aktionsführungs-Konsistenzverlust $\frac{1}{D}\|(s_{\text{stud}} - s_{\text{stud},\varnothing}) - \gamma_a(s_{\text{teach}} - s_{\text{teach},\varnothing})\|_2^2$ sowie exakte analytische Gradienten `d_student_score` und `d_student_uncond_score`. `CausVidWorldDistillTrainer::step_world_distill` erfasst kumulative Frames und laufende Verluste mit Callbacks.
  - **Lebenszyklus**: L6-Training (`distill::`) — Destillierer von bidirektionaler zu kausaler Videogenerierung und interaktiven Weltmodellen.
- **`SelfForcingVideoItem`**, **`SelfForcingConfig`** & **`SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::self_forcing`)
  - **Felder & Mechanik**: `SelfForcingVideoItem` liefert chunkweise `chunk_noises`, `chunk_diff_noises`, unabhängige Diffusion-Forcing-`chunk_timesteps` und geteiltes `prompt_conditioning`. `SelfForcingConfig` ergänzt `boundary_continuity_weight` (`0.1`) und optional `grad_horizon_chunks` (Gradientenbegrenzung auf die letzten $H$ Chunks für lange Horizonte). `SelfForcingVideoTrainer::train_step` rollt Chunk $k$ autoregressiv konditioniert auf den vom Student selbst erzeugten Vorgänger-Chunk $k - 1$ aus, aktualisiert den Online-Fake-Score-Kritiker auf den selbst ausgerollten Chunks, berechnet kausale DMD-Score-Matching-Gradienten plus Nahtkontinuitäts-Gradienten über Chunk-Grenzen $\frac{2 w_b}{D}(c_k - c_{k-1})$, maskiert frühe Chunks außerhalb von `grad_horizon_chunks`, aktualisiert `GeneratorBackend` und löst optional `WeightSyncPort` aus.
  - **Lebenszyklus**: L6-Training (`distill::`) — kausaler autoregressiver Videodestillierer.

---

## 6. Multimodale Vision-Language-Effizienz: InternVL3.5 & InternVideo2.5/3

### 6.1 Grundlagenpapiere

37. **InternVL3.5** — Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui et al. (Shanghai AI Lab / OpenGVLab), *"InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency"*, 2025, [`arXiv:2508.18265`](https://arxiv.org/abs/2508.18265).
    - **Kernidee & Mathematik**: Führt drei orthogonale Säulen für Effizienz und Schlussfolgern ein:
      1. **Visual Resolution Router (ViR)**: Partitioniert 2D-ViT-Patch-Gitter in räumliche $s \times s$-Gruppen (Standard $2 \times 2$), bewertet die Patch-Komplexität über ein gelerntes lineares Gate kombiniert mit lokaler räumlicher Varianz, erhält die komplexesten Top-$\rho$-Gruppen (`high_res_ratio`) in voller $1\times$-Auflösung ($s^2$ Tokens) und fasst glatte Hintergrundgruppen jeweils zu 1 mittelwertgepoolten Token zusammen.
      2. **Decoupled Vision-Language Deployment (DvD)**: Trennt asynchrones ViT-Encoding von LLM-Prefill-/-Decode-Warteschlangen mittels Inhalts-Hash-Deduplizierung (`modality_hash`) und Token-Budget-Batch-Packing, um Head-of-Line-Blockierungen zu vermeiden.
      3. **Cascade RL**: Verkettet **Stufe 1 Offline-Präferenzoptimierung** (DPO/MPO) mit **Stufe 2 Online-Group-Relative-RL** (GRPO) unter einem gemeinsamen kumulativen KL-Budget mit kalibrierter Übergabe der KL-Strafe.
38. **InternVideo2.5** — Yi Wang, Xinhao Li, Ziang Yan, Yinan He, Jiashuo Yu et al. (Shanghai AI Lab / OpenGVLab), *"InternVideo2.5: Empowering Video MLLMs with Long and Rich Context Modeling"*, 2025, [`arXiv:2501.12386`](https://arxiv.org/abs/2501.12386).
    - **Kernidee & Mathematik**: Führt **Hierarchical Token Compression (HiCo)** für Langkontext-Video-MLLMs ein: Periodische Keyframes bleiben mit feiner räumlicher Granularität (`keyframe_spatial_stride`) erhalten, während Zwischen-Keyframe-Segmente sowohl entlang der Zeit- (`temporal_stride`) als auch der Raumdimension (`spatial_stride`) gepoolt und jede Stufe vor der RMSNorm-Residualprojektion mit gelernten Stufen-Embeddings markiert wird.

### 6.2 In SynOP implementierte Objekte

- **`VisualRoutingOutput` & `VisualResolutionRouter`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **Felder & Invarianten**: `d_model` (`> 0`), `merge_stride` (`>= 2`, Standard `2`), `high_res_ratio` (`in [0.0, 1.0]`), `variance_weight` (`>= 0.0`, Standard `1.0`), `router_gate: Linear(d_model -> 1)`. `forward_route` akzeptiert dichte F32-4D-`[B, H, W, D]`-Patch-Gitter (Randreplikation bei nicht teilbaren Rändern), berechnet je Gruppe Mittelwert und räumliche Varianz in `f64`, bewertet jede Gruppe mit `gate_logits[g] + variance_weight * group_vars[g]`, wählt die Top-`k_high`-Gruppen deterministisch aus (Tie-Breaking nach Gruppenindex), liefert `[B, S_routed, D]` in räumlicher Reihenfolge und meldet `VisualRoutingOutput { tokens, group_high_res_flags, raw_token_count, routed_token_count, compression_ratio }`. Implementiert `Module`.
  - **Lebenszyklus**: L3-Training (trainierbares `router_gate`) und Serving (verdrahtet in `UniversalMllmEngine::encode_image_with_vir`).
- **`HiCoCompressionStats` & `HierarchicalVideoCompressor`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **Felder & Invarianten**: `d_model`, `temporal_keyframe_stride`, `keyframe_spatial_stride` (Standard `1`), `temporal_stride`, `spatial_stride` (alle `>= 1`), lernbare `keyframe_tier_emb` & `context_tier_emb` (`[d_model]`), `out_norm: RmsNorm`, `out_proj: Linear`. `forward_compress` verarbeitet 5D-`[B, T, H, W, D]`-Videogitter chronologisch über Keyframe- (`t % temporal_keyframe_stride == 0`) und Kontext-Bin-Segmente, wendet raumzeitliches `f64`-Mittelwert-Pooling + Stufen-Embedding + Residual `out_proj(out_norm(x))` an und liefert `(DenseTensor [B, S_compressed, D], HiCoCompressionStats)`. Implementiert `Module`.
  - **Lebenszyklus**: L3-Training & Serving (verdrahtet in `UniversalMllmEngine::encode_video_with_hico`).
- **`VisionEncodeTicket`**, **`DvDTelemetry`** & **`DecoupledVisionPrefillPipeline`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Felder & Invarianten**: `VisionEncodeTicket` kapselt `req_id`, `modality_hash`, `raw_patch_count` (`> 0`), `routed_token_count` (`> 0`), `resolution_compression_ratio` und endliche nicht-leere `embeddings`. `DecoupledVisionPrefillPipeline` unterhält einen begrenzten FIFO-verdrängenden `vision_cache` (`DEFAULT_CACHE_CAPACITY = 1024`) mit Schlüssel `modality_hash` sowie eine asynchrone `ready_queue`. `submit_cached_for_request` umgeht die ViT-Ausführung bei Cache-Treffer vollständig; `submit_vision_encoded` dedupliziert und cached eindeutige Encodings; `pop_ready_for_prefill(max_tokens_budget)` packt passende Tickets in FIFO-Reihenfolge und stellt übergroße Kopf-Tickets zurück, um Head-of-Line-Blockierungen zu verhindern; `telemetry()` liefert `DvDTelemetry`.
  - **Lebenszyklus**: Reine L5-Serving-Laufzeit (`INV-5`).
- **`CascadeRlStage`**, **`CascadeTransitionPolicy`**, **`CascadeRlConfig`**, **`CascadeKlHandoff`**, **`CascadeOfflineStepOutput`**, **`CascadeOnlineStepOutput`**, **`CascadeRlTelemetry`** & **`CascadeRlOrchestrator`** (`enum`s + `struct`s, `synop-framework` :: `synop_framework::rl::trainers::llm::cascade_rl`)
  - **Felder & Invarianten**: `CascadeRlStage::{OfflinePreference, OnlineGrpo}` und `CascadeTransitionPolicy::{Either, Both}`. `CascadeRlConfig` erzwingt `dpo_beta > 0`, `min_offline_steps >= 1`, `total_kl_budget > 0` (`1.0`), `offline_kl_budget_fraction in (0, 1)` (`0.4`), `0 <= online_kl_beta_initial <= online_kl_beta_max` (`0.04..0.5`), `clip_low in (0, 1)` (`0.2`), `clip_high > 0` (`0.28`), `kl_estimator: KlEstimator` (`K3`) und `use_dr_grpo`. `step_offline_preference` ruft `alignment::losses::dpo_loss` auf, verfolgt den KL-Verbrauch der Stufe 1 und gibt beim Erreichen der Schritt-, Margin- oder Offline-KL-Obergrenzen-Kriterien eine `CascadeKlHandoff`-Quittung zur Kalibrierung von `initial_online_kl_beta` aus. `step_online_grpo` führt `rl::losses::grpo_loss_masked` mit adaptiver Verschärfung des KL-Beta aus, sobald das verbleibende Budget unter 50 % des zugewiesenen Online-Budgets fällt.
  - **Lebenszyklus**: L6-Training (`rl::`) — mehrstufiger Präferenz-zu-RL-Orchestrator als saubere Brücke zwischen `alignment::` und `rl::`.
- **`MllmArchFamily`**, **`VisionTowerKind`**, **`MmProjectorKind`**, **`AudioTowerKind`**, **`MllmCatalogEntry`**, **`MllmConfig`**, **`VisionTower`**, **`MmProjector`**, **`AudioTower`**, **`VirEncodedVisionOutput`**, **`HiCoEncodedVideoOutput`**, **`DvdSubmissionReceipt`**, **`DvdPrefillResult`** & **`UniversalMllmEngine`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::mllm`, mit `compute_image_modality_hash`, `merge_multimodal_embeddings`, `build_multimodal_radix_key`)
  - **Architekturabdeckung**: Bedient 20 HuggingFace-MLLM-Architekturen über `DynamicRotaryVlm` (`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_5`, `pixtral`, `kimi_vl`), `SigLipVlm` (`paligemma`, `gemma3_mm`, `idefics3`, `smolvlm`, `llava_next`, `minicpm_v`), `ClipVlm` (`llava`, `internvl`, `internvl3_5`, `internvideo3`, `molmo`) und `OmniMultimodal` (`phi4_multimodal`, `qwen2_5_omni`, `qwen3_omni`). Initialisiert automatisch L3 `VisualResolutionRouter` und `HierarchicalVideoCompressor` für `internvl3_5` / `internvideo3` und verdrahtet RFC-7693-BLAKE2b-256-`ModalityHash`-Digests in L5 `DecoupledVisionPrefillPipeline` (`submit_image_dvd`, `submit_video_dvd`, `run_dvd_prefill_batch`) sowie präfixgecachetes `RadixEdgeKey`-Merging auf Basis von `UniversalLlmEngine`.
  - **Lebenszyklus**: Externe reine Inferenz-Engine in `SynOP-Serve`.

---

## 7. Interaktive Weltmodelle & Dynamik im Repräsentationsraum

### 7.1 Grundlagenpapiere

39. **V-JEPA 2 / V-JEPA 2-AC** — Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes et al. (Meta FAIR), *"V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"*, 2025, [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985).
    - **Kernidee & Mathematik**: Trainiert eine Joint-Embedding Predictive Architecture auf großskaligen Videos im Repräsentationsraum vor (ohne Pixelraum-Rekonstruktion) und trainiert anschließend einen aktionskonditionierten raumzeitlichen 3D-RoPE-Prädiktor (**V-JEPA 2-AC**) nach, der zukünftige Latent-Zustände $\hat{z}_{t+1:t+H} = P_\phi(z_t, a_{t:t+H-1})$ vorhersagt. Ermöglicht Zero-Shot-zielkonditionierte Model Predictive Control (MPC) durch Bewertung offener Aktionssequenz-Kandidaten über die terminale latente L1-Energie:
      $$E(a_{0:H-1}) = \frac{1}{N}\big\|\hat{z}_{t+H}(a_{0:H-1}) - z_{\text{goal}}\big\|_1.$$
40. **DreamerV3** — Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap (Google DeepMind / University of Toronto), *"Mastering Diverse Domains through World Models"*, Nature 2025, [`arXiv:2301.04104`](https://arxiv.org/abs/2301.04104).
    - **Kernidee & Mathematik**: Lernt ein Recurrent State-Space Model (RSSM) mit deterministischem rekurrentem Zustand, kategorialen stochastischen Unimix-Latenten (1 % Gleichverteilungs-Untergrenze gegen Nullwahrscheinlichkeits-Kollaps), Free-Bits-balanciertem KL-Dynamikverlust $\max(b_{\text{free}}, \operatorname{KL}(q \| p))$ sowie Symlog-Belohnungs-/Wertprädiktoren. Trainiert Actor-Critic rein in latenter Imagination über den Horizont $H$ mittels $\lambda$-Returns:
      $$R_t^\lambda = r_t + \gamma c_t \Big((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big).$$
41. **Cosmos World Foundation Model** — Niket Agarwal, Arslan Ali et al. (NVIDIA), *"Cosmos World Foundation Model Platform for Physical AI"*, 2025, [`arXiv:2501.03575`](https://arxiv.org/abs/2501.03575).
    - **Kernidee & Mathematik**: Kombiniert kausale visuelle 3D-Tokenizer mit raumzeitlichen Diffusion-Forcing-/Rectified-Flow-DiTs, die auf Ego-/Roboteraktionen und Prompts konditioniert sind, für die Zukunftssimulation von Physical-AI-Welten.
42. **DIAMOND** — Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, François Fleuret (University of Geneva / Edinburgh / Microsoft), *"Diffusion for World Modeling: Visual Details Matter in Atari"*, NeurIPS 2024, [`arXiv:2405.12399`](https://arxiv.org/abs/2405.12399).
    - **Kernidee & Mathematik**: Zeigt, dass kontinuierliche Diffusions-Weltmodelle, die auf vergangenen Beobachtungen und Aktionen konditioniert sind, feingranulare visuelle Details bewahren, die für interaktives Langhorizont-Gameplay und RL-Policy-Training entscheidend sind.
43. **Genie** — Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi et al. (Google DeepMind), *"Genie: Generative Interactive Environments"*, ICML 2024, [`arXiv:2402.15391`](https://arxiv.org/abs/2402.15391).
    - **Kernidee & Mathematik**: Koppelt einen raumzeitlichen diskreten Video-Tokenizer (VQ/FSQ), ein unüberwachtes Latent Action Model (LAM), das Frame-zu-Frame-Übergänge in diskrete latente Aktionen quantisiert, sowie einen autoregressiven Dynamik-Transformer zur Erzeugung interaktiv spielbarer Rollouts.
44. **IRIS** — Vincent Micheli, Eloi Alonso, François Fleuret (University of Geneva), *"Transformers are Sample-Efficient World Models"*, ICLR 2023, [`arXiv:2209.00588`](https://arxiv.org/abs/2209.00588).
    - **Kernidee & Mathematik**: Modelliert interaktive Umgebungen als autoregressive diskrete Token-Sequenzen, indem jeder Frame per VQ-VAE kodiert wird und nachfolgende Frame-Tokens, Belohnungen sowie Episodenabschlüsse über einen kausalen Transformer vorhergesagt werden.

### 7.2 In SynOP implementierte Objekte

- **`ActionConditionedDynamicsConfig` & `ActionConditionedDynamics`** (`struct`s, `synop-nn` :: `synop_nn::world_physical`)
  - **Felder & Invarianten**: `d_latent`, `d_action`, `d_cond`, `n_heads`, `d_ff` (alle `> 0`), `with_reward_head: bool`, `norm_eps`. Kodiert kontinuierliche Aktionen (`[B, d_action]` oder horizontgepoolt `[B, H, d_action]`) über `action_in -> SiLU -> action_out`, fusioniert optional `extra_cond`/`timestep`, moduliert 3D-`[B, S, d_latent]`-Latent-Tokens über einen AdaLN-Zero-`ConditionedDiTBlock` und sagt optional eine skalare Belohnung über ein mittelwertgepooltes `reward_head` vorher. Implementiert `Module`, `PortModule` (`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, optional `PORT_REWARD`) und `ParamOverlay`.
  - **Lebenszyklus**: Modellagnostischer latenter Weltübergangsblock für L3-Training & Serving.
- **`ActionHeadMode`**, **`ActionSafetyConfig`** & **`ContinuousActionHead`** (`enum`, `struct`, `struct`, `synop-nn` :: `synop_nn::world_physical`)
  - **Felder & Invarianten**: `ActionHeadMode::{DirectRegression, FlowVelocity}`. `ActionSafetyConfig` erzwingt `GATE-07`-FP32-/FP64-Präzision (weist FP16-/BF16-/INT8-Aktorausgaben zurück), `enforce_finite` (`NaN`-/`Inf`-Ablehnung), optionales Slew-Rate-Clipping `max_delta_per_step` je Freiheitsgrad relativ zu `prev_proprio` (`PORT_PROPRIO`) sowie über Horizontschritte $h = 0 \dots H - 1$ hinweg und harte Arbeitsraumbegrenzung `[min_bounds, max_bounds]` via `enforce_on_chunk`. `ContinuousActionHead::denoise_action_chunk` führt vor dem abschließenden Sicherheits-Clamping eine deterministische L0-`Philox4x32`-Rectified-Flow-/Diffusionsintegration über `NoiseFlowScheduler` aus. Implementiert `Module` und `PortModule`.
  - **Lebenszyklus**: Kontinuierlicher Steuerkopf für L3-Training & Serving als Brücke zwischen Weltmodellen und VLA-Policies.
- **`Vjepa3dPredictorBlock`** (`struct`, `synop-vision` :: `synop_vision::multimodal_routers::Vjepa3dPredictorBlock`)
  - **Felder & Invarianten**: `d_model`, `action_dim`, `num_heads`, `d_ff` (`d_model % num_heads == 0`, gerade `head_dim` für 3D-RoPE), `rope_theta` (`10_000.0`, `> 0`), `causal: bool` (`true`), Broadcast-Konditionierung `action_proj -> SiLU -> action_gate`, Pre-RMSNorm + Q/K/V/O + L1-`partial_mrope`-3D-$(T, H, W)$-RoPE + `sdpa` + SwiGLU-FFN. Stellt `forward_predict`, `forward_predict_at_step`, `forward_predict_with_overlay`, mehrstufiges autoregressives `rollout_latent_plan` (`[B, H_plan, action_dim] -> Vec<DenseTensor>`) sowie `mpc_goal_l1_energy` zur exakten mittleren L1-Latentdistanz zu `goal_latent` bereit. Implementiert `Module` und `PortModule`.
  - **Lebenszyklus**: Repräsentationsraum-Prädiktor für L3-Training & Serving, eingebettet in `UniversalWorldModelEngine`.
- **`DreamerConfig` & `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::world::dreamer`)
  - **Felder & Mechanik**: `DreamerConfig` konfiguriert `train: TrainConfig`, `world_model_lr` (`3e-4`), `batch_size` (`16`), `learning_starts` (`16`), `imagination_horizon` (`8`), `gamma` (`0.99`), `lambda` (`0.95`). `DreamerTrainer::train_step` (1) sammelt reale `Env`-Übergänge in `ReplayBuffer`; (2) aktualisiert Dynamik-, Rekonstruktions-, Belohnungs- und Continue-Köpfe des Weltmodells, sobald `replay.len() >= learning_starts.max(batch_size)`; (3) imaginiert latente Trajektorien über `world.imagine_rollouts`; (4) berechnet `dreamer_lambda_returns` und Advantages `r - v`; und (5) aktualisiert Actor-Critic rein in der Imagination unter Protokollierung von `dreamer/{total_loss,world_model_loss,dynamics_kl,actor_loss,critic_loss,real_step_reward,env_steps}`.
  - **Lebenszyklus**: Modellbasierter L6-Weltmodell-RL-Trainer (`rl::`).
- **`dreamer_lambda_returns` & `world_dynamics_kl_loss`** (`fn`s, `synop-framework` :: `synop_framework::rl::losses::multimodal_world`)
  - **Formeln & Invarianten**: `dreamer_lambda_returns` führt die Rückwärtsrekursion $R_t^\lambda = r_t + \gamma \cdot \operatorname{clamp}(c_t, 0, 1)\cdot ((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda)$ in `f64` mit vollständiger Endlichkeitsprüfung aus. `world_dynamics_kl_loss` wertet die nach unten durch Free-Bits begrenzte kategoriale KL-Divergenz $\max(\text{free\_bits}, \sum_i e^{\ell_{\text{post},i}}(\ell_{\text{post},i} - \ell_{\text{prior},i}))$ aus.
  - **Lebenszyklus**: L6-Trainings-Verlust-/Return-Primitive für DreamerV3-/Dyna-Weltmodelle.
- **`WorldModelArchFamily`**, **`WorldModelCatalogEntry`**, **`WorldModelConfig`** & **`UniversalWorldModelEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::world_model`, mit `supported_world_models`, `lookup_world_model_entry`)
  - **Architekturabdeckung**: Bedient 11 World-Action-Model-Architekturen über 3 `WorldModelArchFamily`-Varianten:
    1. `DiffusionForcingWorld` (`cosmos_world`, `diamond`, `oasis`, `gaia`, `framepack`, `causvid`, `self_forcing`) auf Basis von `ComposableKvCache` + optionalem L5 `RollingVideoKvCache`.
    2. `AutoregressiveTokenWorld` (`genie2`, `iris`), das L1-`fsq_quantize`-/`rvq_quantize`-Codebücher mit exaktem `fork_sequence`-Baum-Branching verbindet.
    3. `LatentDynamicsPredictor` (`vjepa2_ac`, `dreamerv3`), gestützt auf $O(1)$-`RecurrentStatePool` (`causal_conv1d_silu` + `gated_deltanet_recurrence`) und optionales L3 `Vjepa3dPredictorBlock`.
  - **Laufzeitfähigkeiten**: Erzwingt L4 `ActionSafetyBounds` bei jedem `step_world`; verwaltet je Sitzung einen `WorldLatentSlot`; unterstützt $O(1)$-/D2D-Copy-on-Write `fork_world_session`, `snapshot_world_session`, `restore_world_session`, `rewind_world_rolling_kv`, `vjepa3d_zero_shot_goal_mpc` sowie leckagefreie Baum-/MPC-Planer (`plan_best_action_sequence`, `plan_best_flat_action_chunks`, `plan_cem_action_sequence`).
  - **Lebenszyklus**: Externe interaktive Simulations- und Planungs-Engine in `SynOP-Serve`.

---

## 8. Vision-Backbones, räumliche Ops, Augmentierung & neuronales 3D-Rendering

### 8.1 Grundlagenpapiere

45. **ResNet** — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research), *"Deep Residual Learning for Image Recognition"*, CVPR 2016, [`arXiv:1512.03385`](https://arxiv.org/abs/1512.03385).
    - **Kernidee & Mathematik**: Formuliert tiefe Schichten als das Lernen von Residualabbildungen $\mathcal{F}(x) = \mathcal{H}(x) - x$ mit Identitäts-Skip-Verbindungen $y = x + \mathcal{F}(x)$ und beseitigt so Optimierungsdegradation über beliebig tiefe Stapel hinweg.
46. **ViT** — Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai et al. (Google Research), *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021, [`arXiv:2010.11929`](https://arxiv.org/abs/2010.11929).
    - **Kernidee & Mathematik**: Zerlegt Bilder $[N, C, H, W]$ per Stride-Faltung in nicht überlappende $P \times P$-Patches als Token-Sequenzen $[N, (H/P)(W/P), D]$, die von Pre-Norm Multi-Head Self-Attention und GELU-MLPs verarbeitet werden.
47. **CaiT / LayerScale** — Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve, Hervé Jégou (Meta FAIR / Sorbonne), *"Going deeper with Image Transformers"*, ICCV 2021, [`arXiv:2103.17239`](https://arxiv.org/abs/2103.17239).
    - **Kernidee & Mathematik**: Stabilisiert tiefe Vision Transformer und ConvNets, indem jede Residualzweig-Ausgabe mit einem lernbaren kanalweisen Diagonalvektor $\gamma \in \mathbb{R}^C$ multipliziert wird, der auf eine kleine Konstante (z. B. $10^{-6}$) initialisiert ist.
48. **Swin Transformer** — Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo (Microsoft Research Asia), *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*, ICCV 2021, [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030).
    - **Kernidee & Mathematik**: Beschränkt Self-Attention auf lokale, nicht überlappende $M \times M$-Fenster (`W-MSA`) mit lernbarer 2D-Relativpositions-Bias-Tabelle $B \in \mathbb{R}^{(2M-1)^2 \times H}$ und wechselt mit zyklisch verschobenen Fenstern (`SW-MSA`) ab, um fensterübergreifende Interaktion mit linearer Komplexität in der Bildpixelzahl zu erreichen.
49. **ConvNeXt** — Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie (FAIR / UC Berkeley), *"A ConvNet for the 2020s"*, CVPR 2022, [`arXiv:2201.03545`](https://arxiv.org/abs/2201.03545).
    - **Kernidee & Mathematik**: Modernisiert Residual-ConvNets mit großkerniger ($7 \times 7$) Depthwise-Faltung, Channel-Last-`LayerNorm`, punktweisem $4\times$-Inverted-Bottleneck `Linear -> GELU -> Linear` sowie `LayerScale`-Residual-Gating.
50. **Deformable DETR** — Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai (SenseTime / USTC / CUHK), *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*, ICLR 2021, [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159).
    - **Kernidee & Mathematik**: Ersetzt quadratische dichte Attention durch **Multi-Scale Deformable Attention (`MSDeformAttn`)**, die lediglich $P$ gelernte Abtast-Offsets um einen Referenzpunkt $p_q$ über $L$ mehrskalige Merkmalskarten mittels bilinearer Gitterinterpolation beachtet:
      $$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}_{l=1}^L) = \sum_{m=1}^{M} W_m \left[\sum_{l=1}^{L}\sum_{k=1}^{P} A_{mlqk} \cdot W'_m x^l\!\big(\phi_l(\hat{p}_q) + \Delta p_{mlqk}\big)\right].$$
51. **FPN** — Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, Serge Belongie (FAIR / Cornell), *"Feature Pyramid Networks for Object Detection"*, CVPR 2017, [`arXiv:1612.03144`](https://arxiv.org/abs/1612.03144).
    - **Kernidee & Mathematik**: Erzeugt eine semantisch starke mehrskalige Pyramide $\{P_2, P_3, \dots\}$ durch laterale $1 \times 1$-Kanalprojektionen, Top-Down-Addition mit bilinearem $2\times$-Upsampling sowie $3 \times 3$-Anti-Aliasing-Glättungsfaltungen.
52. **SENet** — Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu (Momenta / Oxford), *"Squeeze-and-Excitation Networks"*, CVPR 2018, [`arXiv:1709.01507`](https://arxiv.org/abs/1709.01507).
    - **Kernidee & Mathematik**: Rekalibriert Kanalantworten über räumliches Global Average Pooling (`squeeze`) gefolgt von Bottleneck-Gating $\sigma(W_2\,\text{act}(W_1\,\operatorname{GAP}(x)))$ (`excitation`).
53. **EfficientNet** — Mingxing Tan, Quoc V. Le (Google Brain), *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"*, ICML 2019, [`arXiv:1905.11946`](https://arxiv.org/abs/1905.11946).
    - **Kernidee & Mathematik**: Stapelt Mobile-Inverted-Bottleneck-(`MBConv`-)Blöcke (`1x1 expand -> depthwise conv -> Squeeze-and-Excitation -> 1x1 project` mit bedingtem Residual-Skip bei `stride == 1 && C_in == C_out`).
54. **Spatial Transformer Networks / Mask R-CNN / GIoU** — Max Jaderberg, Karen Simonyan, Andrew Zisserman, Koray Kavukcuoglu (DeepMind), *"Spatial Transformer Networks"*, NeurIPS 2015, [`arXiv:1506.02025`](https://arxiv.org/abs/1506.02025); Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick (FAIR), *"Mask R-CNN"*, ICCV 2017, [`arXiv:1703.06870`](https://arxiv.org/abs/1703.06870) (`RoIAlign`); Hamid Rezatofighi, Nathan Tsoi, JunYoung Gwak, Amir Sadeghian, Ian Reid, Silvio Savarese, *"Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression"*, CVPR 2019, [`arXiv:1902.09630`](https://arxiv.org/abs/1902.09630).
    - **Kernidee & Mathematik**: Begründen differenzierbares bilineares räumliches Sampling (`grid_sample_2d`), quantisierungsfreies bilineares RoI-Pooling (`roi_align_2d`) und den Gradientenerhalt bei nicht überlappenden Bounding Boxes $\mathcal{L}_{\text{GIoU}} = 1 - \left(\text{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}\right)$.
55. **Mixup / CutMix / Random Erasing** — Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz (FAIR), *"mixup: Beyond Empirical Risk Minimization"*, ICLR 2018, [`arXiv:1710.09412`](https://arxiv.org/abs/1710.09412); Sangdoo Yun, Dongyoon Han, Seong Joon Oh, Sanghyuk Chun, Junsuk Choe, Youngjoon Yoo (Clova AI), *"CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features"*, ICCV 2019, [`arXiv:1905.04899`](https://arxiv.org/abs/1905.04899); Zhun Zhong, Liang Zheng, Guoliang Kang, Shaozi Li, Yi Yang, *"Random Erasing Data Augmentation"*, AAAI 2020, [`arXiv:1708.04896`](https://arxiv.org/abs/1708.04896).
    - **Kernidee & Mathematik**: Regularisieren Vision-Klassifikatoren durch konvexe Bild-Label-Interpolation ($\tilde{x} = \lambda x_i + (1 - \lambda) x_j$), rechteckigen räumlichen Patch-Austausch mit flächenproportionaler Label-Mischung sowie zufällige Verdeckungsmaskierung.
56. **3D Gaussian Splatting (3DGS)** — Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis (Inria / MPII), *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"*, SIGGRAPH 2023 (ACM TOG), [`arXiv:2308.04079`](https://arxiv.org/abs/2308.04079).
    - **Kernidee & Mathematik**: Repräsentiert Szenen als anisotrope 3D-Gaußverteilungen $(\mu_i, \Sigma_i = R_i S_i S_i^\top R_i^\top, c_i, \alpha_i)$, projiziert Kovarianzen per EWA-Splatting nach 2D $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, sortiert Splats von vorn nach hinten nach Tiefe, setzt Farben zusammen $C = \sum_i c_i \alpha'_i \prod_{j < i}(1 - \alpha'_j)$ und passt die Szenentopologie durch gradientenbasiertes Klonen und Pruning geringer Opazität an.
57. **NeRF** — Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng (UC Berkeley / Google / UCSD), *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"*, ECCV 2020, [`arXiv:2003.08934`](https://arxiv.org/abs/2003.08934).
    - **Kernidee & Mathematik**: Bildet kontinuierliche 3D-Koordinaten auf Volumendichte $\sigma \ge 0$ und Farbe $c \in [0, 1]^3$ ab und rendert Kamerastrahlen über diskrete volumetrische Emissions-Absorptions-Quadratur:
      $$T_i = \exp\!\left(-\sum_{j < i} \sigma_j \delta_j\right), \qquad \alpha_i = 1 - \exp(-\sigma_i \delta_i), \qquad \hat{C} = \sum_i T_i \alpha_i c_i + T_{\text{end}} c_{\text{bg}}.$$
58. **Instant-NGP** — Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller (NVIDIA), *"Instant Neural Graphics Primitives with a Multiresolution Hash Encoding"*, SIGGRAPH 2022 (ACM TOG), [`arXiv:2201.05989`](https://arxiv.org/abs/2201.05989).
    - **Kernidee & Mathematik**: Ersetzt tiefe MLPs zur Positionskodierung durch eine $L$-stufige Multiresolution-Spatial-Hash-Tabelle (`[L, T, F]`) mit Primzahl-XOR-Hashing $h(x, y, z) = (x \oplus y\pi_2 \oplus z\pi_3) \bmod T$ und trilinearer Interpolation über geometrisch wachsende Gitterauflösungen $N_l = \lfloor N_{\min} b^l \rfloor$, die ein kompaktes 2-schichtiges Dichte-/RGB-MLP speist.
59. **PointNet & PointNet++** — Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas (Stanford), *"PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"*, CVPR 2017, [`arXiv:1612.00593`](https://arxiv.org/abs/1612.00593); Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas, *"PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space"*, NeurIPS 2017, [`arXiv:1706.02413`](https://arxiv.org/abs/1706.02413).
    - **Kernidee & Mathematik**: Erzielt permutationsinvariantes Lernen auf Punktmengen durch geteilte Punkt-MLPs + symmetrisches Max-Pooling (`PointNet`), hierarchisch erweitert (`PointNet++`) durch Set-Abstraction-Schichten aus **Farthest Point Sampling (FPS)**, metrischer lokaler **Ball-Query**-Gruppierung, Relativkoordinaten-Kodierung $[p_j - p_c \| f_j]$, geteiltem MLP und Max-Pooling je Zentroid.

### 8.2 In SynOP implementierte Objekte

- **`ResidualBlock`** (`struct`, `synop-nn` :: `synop_nn::module::ResidualBlock`)
  - **Felder & Mechanik**: Kapselt ein beliebiges geboxtes `Box<dyn UnaryModule>` (`inner`) und berechnet `x + inner(x)` über `forward_train` (Autodiff-`Tape::add`), `forward_infer` und `forward_infer_with_overlay` mit vollständiger Weiterleitung von `Module`-Parametern und riemannschen Domänen.
  - **Lebenszyklus**: Allgemeiner ResNet-Skip-Wrapper für L3-Training & Serving.
- **`PatchEmbed2d` & `VitVisionBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::transformer`)
  - **Felder & Mechanik**: `PatchEmbed2d` führt Stride-`Conv2d(k=P, s=P)` + geräte-residentes `permute_nd(&[0, 2, 3, 1])` nach `[N, (H/P)(W/P), embed_dim]` aus. `VitVisionBlock` implementiert Pre-LayerNorm-ViT-/DINOv2-/EVA-02-Attention (`sdpa`, `LayerScale2d` `ls1`/`ls2`, GELU-MLP) mit `Module`, `PortModule` und Live-`ParamOverlay` (`forward_tokens_with_overlay`).
  - **Lebenszyklus**: Vision-Transformer-Primitive für L3-Training & Serving.
- **`LayerScale2d`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::LayerScale2d`)
  - **Felder & Mechanik**: Lernbares `[channels]`-`gamma`, initialisiert mit `init_value` (z. B. `1e-6`), das Broadcast-Skalierung sowohl für NCHW (`forward_nchw`) als auch für Token-Last (`forward_last_dim`) unterstützt. Implementiert `Module`.
  - **Lebenszyklus**: Residual-Stabilisierungsprimitiv für ViT und ConvNeXt in L3-Training & Serving.
- **`SwinTransformerBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::transformer::SwinTransformerBlock`)
  - **Felder & Invarianten**: `dim % num_heads == 0`, `window_size`, `shift_size`, `norm1`/`norm2`, `qkv`, `proj`, lernbare `rel_pos_bias_table: [(2*Ws - 1)^2, num_heads]` und GELU-MLP (`fc1`, `fc2`). `forward_nhwc` führt zu 100 % geräte-resident `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, `index_select`-Relativ-Bias-Attention, `window_reverse_2d_tensor` und inversen zyklischen Shift aus. Implementiert `Module` und `PortModule`.
  - **Lebenszyklus**: Hierarchischer fensterbasierter Vision-Transformer-Block für L3-Training & Serving.
- **`SwinWindowAttention`**, **`AxialAttentionConfig`** & **`AxialAttention`** (`struct`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **Felder & Mechanik**: `SwinWindowAttention` kombiniert `UniversalAttention` (`PositionEncodingKind::RelativeBias2D`) mit L1-`cyclic_shift_2d_tensor` und `window_partition_2d_tensor` / `window_reverse_2d_tensor`. `AxialAttention` zerlegt 2D-`[B, H, W, C]`-Attention in $O(HW(H + W))$ (`forward_2d`) und 3D-`[B, T, H, W, C]`-Attention in $O(THW(T + H + W))$ (`forward_3d`, optionales `causal_time`) mittels geräte-residentem `permute_nd` über `UniversalAttention`-Instanzen.
  - **Lebenszyklus**: Räumliche/raumzeitliche Attention-Module für L3-Training & Serving.
- **`ConvNeXtBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::ConvNeXtBlock`)
  - **Felder & Mechanik**: Depthwise-`Conv2d` (`groups = channels`, z. B. $7 \times 7$), Channel-Last-`LayerNorm`, Inverted-Bottleneck `pwconv1 -> GELU -> pwconv2` und `LayerScale2d`-Residualaddition über geräte-residentes `permute_nd`. Unterstützt sowohl 4D-NCHW (`forward_nchw_with_overlay`) als auch umgeformte 2D-Token-Gitter über `PortModule` mit `ParamOverlay`.
  - **Lebenszyklus**: ConvNeXt-Backbone-Block für L3-Training & Serving.
- **`MSDeformAttnConfig`**, **`MultiScaleDeformableAttention`**, **`ms_deform_attn_core_f32`** & **`ms_deform_attn_core_bwd_f32`** (`struct`s + `fn`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **Felder & Invarianten**: `d_model % n_heads == 0`, `n_levels`, `n_points > 0`; lernbare `value_proj`, `sampling_offsets` (`d_model -> H*L*P*2`), `attention_weights` (`d_model -> H*L*P`, Softmax-normiert über `L*P`) und `output_proj`. `ms_deform_attn_core_f32` führt nullgepolstertes bilineares Sampling aus (`align_corners = false`: `ix = loc_x * W - 0.5`), und `ms_deform_attn_core_bwd_f32` liefert exakte analytische Gradienten `(d_value, d_sampling_locations, d_attention_weights)`.
  - **Lebenszyklus**: Mehrskalige deformierbare Attention für L3-Training (analytischer Forward/Backward) & Serving.
- **`FeaturePyramidNetwork`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::FeaturePyramidNetwork`)
  - **Felder & Mechanik**: `lateral_convs` ($1 \times 1$) und `output_convs` ($3 \times 3$) je Pyramidenebene; `forward_pyramid_with_overlay` fusioniert von grob nach fein über L1-`interpolate_2d(Bilinear, false)` + `add`. Implementiert `Module` und `PortModule` (`c2, c3, ... -> p2, p3, ...`).
  - **Lebenszyklus**: Mehrskaliger Detektions-/Segmentierungs-Neck für L3-Training & Serving.
- **`SqueezeExcite2d` & `MbConvBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::conv`)
  - **Felder & Mechanik**: `SqueezeExcite2d` berechnet `mean_dim`-GAP -> `fc_reduce -> SiLU -> fc_expand -> Sigmoid`-Kanal-Gating. `MbConvBlock` führt `conv_expand (1x1) -> SiLU -> conv_dw (groups=mid) -> SiLU -> SqueezeExcite2d -> conv_project (1x1)` mit Residual-Skip bei `stride == 1 && in_channels == out_channels` aus und unterstützt `Module`, `PortModule` sowie `ParamOverlay`.
  - **Lebenszyklus**: EfficientNet-/MobileNetV3-Blöcke für L3-Training & Serving.
- **Räumliche Vision-Ops** (`fn`s + `enum`, `synop-vision::ops`, re-exportiert `synop_compute::domains::vision` & `synop_compute::vision_ext_ops`):
  - `roi_align_2d`: Exaktes bilineares Mask-R-CNN-`RoIAlign` (`aligned`-Halbpixel-Versatz, parallele CPU + CUDA NVRTC `synop_roi_align_2d_f32`).
  - `grid_sample_2d` & `GridPaddingMode`: Differenzierbares bilineares Spatial-Transformer-Sampling mit konfigurierbarem Rand-Padding.
  - `box_iou_matrix` / `box_iou_matrix_tensor`, `nms_2d`, `giou_loss_boxes`: Paarweises Detektions-IoU, gierige Non-Maximum Suppression und Generalized-IoU-Regressionsverlust.
  - `window_partition_2d` / `window_partition_2d_tensor`, `window_reverse_2d` / `window_reverse_2d_tensor`, `cyclic_shift_2d` / `cyclic_shift_2d_tensor`: Swin-Fensterpartitionierung und zyklische 2D-Roll-Kernel.
  - `interpolate_2d` / `interpolate_2d_bwd` & `pad_2d` / `pad_2d_bwd`: Austauschbares räumliches 2D-Resampling und -Padding (`NativeCpu` / `NativeCuda` / `HostBridged`) mit analytischen Rückwärtsdurchläufen.
  - **Lebenszyklus**: L1-Compute-Kernel, gemeinsam genutzt von Vision-Modellen im Training und Serving.
- **`PadMode`**, **`VisionTransformOp`**, **`VisionPipeline`** & **`VisionTransforms`** (`enum`s + `struct`s, `synop-vision` :: `synop_vision::transforms`)
  - **Varianten & Methoden**: Komponierbare `torchvision.transforms.v2`-/`timm`-Augmentierungspipeline mit deterministischen Philox-Sub-Seeds (`PhiloxKey::from_seed_domain(_, RngDomain::DROPOUT)`). Stellt `horizontal_flip_nchw`, `vertical_flip_nchw`, `random_horizontal_flip_nchw`, `random_vertical_flip_nchw`, `pad_nchw` (`PadMode::{Constant, Reflect, Edge}`, Zero-Copy-Fast-Path über L1-`pad_2d`), `center_crop_nchw`, `random_crop_nchw`, `random_resized_crop_nchw` (bilinear), `color_jitter_nchw` (BT.601-Luma-Kontrast + exakte RGB $\leftrightarrow$ HSV-Farbtonverschiebung), `random_erasing_nchw`, `normalize_image_nchw` sowie `mixup_cutmix_batch` (Rückgabe `(mixed_images, mixed_soft_labels, effective_lambda)`) bereit.
  - **Lebenszyklus**: Datenaugmentierung im Training und Vorverarbeitung im Serving.
- **`CameraIntrinsics`**, **`ProjectedSplatSet`**, **`gaussian_3d_project_splats`**, **`gaussian_splat_rasterize_fwd`**, **`gaussian_splat_rasterize_bwd` / `gaussian_splat_rasterize_bwd_tensor`** & **`GaussianSplat3dScene`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, gs3d}`, Kernel in `synop_compute::domains::rendering`)
  - **Felder & Invarianten**: `GaussianSplat3dScene` speichert lernbare `means3d: [N, 3]`, `log_scales: [N, 3]`, `quats_wxyz: [N, 4]`, `sh_dc: [N, 3]` und `opacity_logits: [N]`. `gaussian_3d_project_splats` berechnet die EWA-Perspektivprojektion $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, SH-0-Farbe `sh_dc * 0.2820948 + 0.5` und eine totale IEEE-754-Tiefensortierung von vorn nach hinten (`f32::total_cmp`, Culling bei `tz <= 0.1` oder `det <= 1e-8`; die fehlbare strikte Variante `try_gaussian_3d_project_splats` lehnt `NaN`/`Inf` ab). `render_camera` ruft `gaussian_splat_rasterize_fwd` auf, `backward_raster` liefert analytische Gradienten `(d_means2d, d_conics, d_colors, d_opacities)`, und `densify_and_prune` klont Splats oberhalb von `grad_threshold` (Verkleinerung von `log_scales` um `-0.2`), während Splats mit $\sigma(\text{opacity}) < \text{min\_opacity}$ entfernt werden. Implementiert `Module` und `PortModule` mit `ParamOverlay`.
  - **Lebenszyklus**: L1-Kernel + differenzierbare L3-3D-Szenenoptimierung (Training) und Echtzeit-Ansichtsrendering (Serving).
- **`HashGridConfig`**, **`hash_grid_encode_fwd`**, **`hash_grid_encode_bwd`**, **`nerf_volume_render_fwd` / `nerf_volume_render_fwd_tensor`**, **`nerf_volume_render_bwd` / `nerf_volume_render_bwd_tensor`** & **`InstantNgpNerfModel`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, nerf}`, Kernel in `synop_compute::domains::rendering`)
  - **Felder & Invarianten**: `HashGridConfig` spezifiziert `num_levels` (`8`), `table_size` (`4096`), `feat_dim` (`2`), `base_resolution` (`8`), `per_level_scale` (`1.5`), wobei `level_resolutions()` $\lfloor N_0 s^l \rfloor$ berechnet. `hash_grid_encode_fwd` und `hash_grid_encode_bwd` laufen auf CUDA NVRTC (`atomicAdd`-Scatter-Add) oder lock-freien CPU-Threads je Ebene mit Primzahl-XOR-Hashing (`2_654_435_761`, `805_459_861`). `InstantNgpNerfModel` koppelt `hash_table: [L, T, F]` mit `mlp_fc1 -> ReLU -> mlp_out` für `softplus`-Dichte $\sigma$ und `sigmoid`-RGB (`query_points_with_overlay`), volumetrische Strahlquadratur (`render_rays`) sowie analytische Backward-Hooks (`backward_hash_grid`, `backward_volume_render`). Implementiert `Module` und `PortModule`.
  - **Lebenszyklus**: L1-Kernel + differenzierbares L3-NeRF-Training und Novel-View-Serving.
- **`PointNet2SetAbstraction`** (`struct`, `synop-3d` :: `synop_3d::pointnet::PointNet2SetAbstraction`) & **`ball_query_gpu` / `scatter_sum_gpu`** (`fn`s, `synop-3d::ops`)
  - **Felder & Mechanik**: `num_centroids`, `radius`, `max_samples`, `coord_dim`, `in_feat_dim`, `out_dim`, `mlp_1: Linear(coord_dim + in_feat_dim -> hidden_dim)`, `mlp_2: Linear(hidden_dim -> out_dim)`. `forward_infer` führt deterministisches `synop_tensor::farthest_point_sampling`, `synop_tensor::ball_query`-Gruppierung (leere Slots fallen auf den Zentroid zurück), Relativkoordinaten-Subtraktion `p_j - p_c`, `mlp_1 -> ReLU -> mlp_2` und symmetrisches Max-Pooling je Zentroid aus und liefert `(centroid_coords, pooled_features, centroid_indices)`. Implementiert `Module`.
  - **Lebenszyklus**: 3D-Punktwolken-Encoderschicht für L3-Training & Serving.

---

## Gesamt-Querverweismatrix: Papier zu Objekt

| Domäne | Verifizierte Papiere (arXiv-ID) | Primäre SynOP-Crate- & Modulpfade | Zentrale verifizierte Objekte |
| :--- | :--- | :--- | :--- |
| **1. Flow- & Diffusions-Solver** | DDPM (`2006.11239`), iDDPM (`2102.09672`), DDIM (`2010.02502`), CFG (`2207.12598`), EDM (`2206.00364`), DPM-Solver (`2206.00927`), DPM-Solver++ (`2211.01095`), Input Perturb (`2301.11706`), Flow Matching (`2210.02747`), Rectified Flow (`2209.03003`) | `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `NoiseFlowScheduler`, `NoiseScheduleKind`, `PredictionType`, `VarianceType`, `NoiseInjectionConfig`, `FlowChurnConfig`, `DiffusionStepOptions`, `integrate_schedule_curve`, `SinusoidalTimestepEmbed`, `cfg_combine`, `multi_cfg_combine`, `TransportFormulation`, `FlowMapConditioner`, `ImageGenSchedulerKind`, `shift_flow_timestep` |
| **2. Destillation & Step-Caching** | MeanFlow (`2505.13447`), Shortcut (`2410.12557`), SCFM (`2510.17858`), sCM (`2410.11081`), DMD (`2311.18828`), DMD2 (`2405.14867`), TeaCache (`2411.19108`), TaylorSeer (`2503.06923`) | `synop_framework::distill::{mean_flow, shortcut_scfm, scm, dmd, losses}`, `synop_nn::looped_diffusion_mobius`, `synop_serve::exec::multimodal_runtime` | `MeanFlowTrainer`, `mean_flow_step`, `ShortcutScfmTrainer`, `shortcut_scfm_step`, `ScmTrainer`, `scm_consistency_loss`, `DmdTrainer`, `dmd_score_matching_grad`, `dmd2_gan_critic_loss`, `FeatureCacheForecaster`, `TaylorSeerForecaster`, `DiffusionCachePolicy`, `DiffusionStepCacheRuntime` |
| **3. Belohnung, Alignment & Flow-RL** | ReFL (`2304.05977`), DRaFT (`2309.17400`), Diffusion-DPO (`2311.12908`), DDPO (`2305.13301`), Flow-GRPO (`2505.05470`), DanceGRPO (`2505.07818`), GRPO-Guard (`2510.22319`) | `synop_framework::{distill::refl, alignment::diffusion_dpo, rl::trainers::{diffusion::flow_grpo, video::video_grpo}}` | `DifferentiableReward`, `ReflTrainer`, `refl_direct_reward_loss`, `DiffusionDpoTrainer`, `diffusion_dpo_loss`, `ddpo_flow_grpo_loss`, `FlowGrpoTrainer`, `GrpoGuardConfig`, `grpo_guard_regulated_ratio`, `VideoGrpoTrainer`, `video_temporal_consistency_loss` |
| **4. Backbones, Looped- & Video-Attn** | DiT (`2212.09748`), SD3 MMDiT (`2403.03206`), Wan 2.1/2.2 (`2503.20314`), Mobius Shift (`2502.20307`), Radial Attn (`2506.19852`), SVG2 (`2505.18875`), SageAttention2 (`2411.10958`) | `synop_compute::multimodal_frontier_ops`, `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `ConvTranspose3d`, `PatchEmbed3d`, `Unpatchify3d`, `AudioVisualSyncBlock`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `UniversalImageGenEngine`, `UniversalVideoGenEngine` |
| **5. Kausales Video & Context-Packing** | Diffusion Forcing (`2407.01392`), CausVid (`2412.07772`), Vid2World (`2505.14357`), Self-Forcing (`2506.08009`), FramePack (`2504.12626`) | `synop_serve::exec::multimodal_runtime`, `synop_framework::distill::{causvid, self_forcing}` | `FramePackConfig`, `VideoFrameSlot`, `FramePackContextCompressor`, `RollingVideoKvCache`, `CausVidWorldDistillTrainer`, `causvid_world_distill_step`, `SelfForcingVideoTrainer` |
| **6. InternVL3.5 & InternVideo** | InternVL3.5 (`2508.18265`), InternVideo2.5 (`2501.12386`) | `synop_vision::multimodal_routers`, `synop_serve::exec::multimodal_runtime`, `synop_framework::rl::trainers::llm::cascade_rl`, `SynOP-Serve::modalities::mllm` | `VisualResolutionRouter`, `HierarchicalVideoCompressor`, `VisionEncodeTicket`, `DecoupledVisionPrefillPipeline`, `CascadeRlOrchestrator`, `CascadeKlHandoff`, `UniversalMllmEngine`, `VisionTower`, `MmProjector`, `AudioTower` |
| **7. Interaktive Weltmodelle** | V-JEPA 2 (`2506.09985`), DreamerV3 (`2301.04104`), Cosmos (`2501.03575`), DIAMOND (`2405.12399`), Genie (`2402.15391`), IRIS (`2209.00588`) | `synop_nn::world_physical`, `synop_vision::multimodal_routers`, `synop_framework::rl::trainers::world::dreamer`, `SynOP-Serve::modalities::world_model` | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyConfig`, `Vjepa3dPredictorBlock`, `DreamerTrainer`, `dreamer_lambda_returns`, `world_dynamics_kl_loss`, `UniversalWorldModelEngine` |
| **8. Vision-Backbones & 3D-Rendering** | ResNet (`1512.03385`), ViT (`2010.11929`), CaiT (`2103.17239`), Swin (`2103.14030`), ConvNeXt (`2201.03545`), Deformable DETR (`2010.04159`), FPN (`1612.03144`), SENet (`1709.01507`), EfficientNet (`1905.11946`), STN (`1506.02025`), Mask R-CNN (`1703.06870`), GIoU (`1902.09630`), Mixup (`1710.09412`), CutMix (`1905.04899`), Random Erasing (`1708.04896`), 3DGS (`2308.04079`), NeRF (`2003.08934`), Instant-NGP (`2201.05989`), PointNet (`1612.00593`), PointNet++ (`1706.02413`) | `synop_nn::{module, spatial_attn}`, `synop_vision::{blocks, ops, transforms}`, `synop_3d::{gs3d, nerf, pointnet, ops}` | `ResidualBlock`, `PatchEmbed2d`, `VitVisionBlock`, `LayerScale2d`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `ConvNeXtBlock`, `MultiScaleDeformableAttention`, `FeaturePyramidNetwork`, `SqueezeExcite2d`, `MbConvBlock`, `roi_align_2d`, `grid_sample_2d`, `giou_loss_boxes`, `VisionPipeline`, `VisionTransforms`, `GaussianSplat3dScene`, `InstantNgpNerfModel`, `PointNet2SetAbstraction` |
