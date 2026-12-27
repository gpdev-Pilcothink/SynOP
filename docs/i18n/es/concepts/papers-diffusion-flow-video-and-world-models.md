# Enciclopedia de referencia de artículos de investigación — Volumen 3: Difusión de imágenes, Flow Matching, generación de vídeo, visión/3D y modelos de mundo interactivos

:::tldr
- **Alcance y fundamentación** | El Volumen 3 mapea **65 artículos de investigación revisados por pares y de arXiv** en **Difusión de imágenes y Flow Matching**, **Destilación de flujo/consistencia en pocos pasos y caché de pasos**, **Alineación por preferencias en difusión y RL en línea**, **Difusión de vídeo espaciotemporal y atención dispersa/cuantizada**, **Vídeo causal autorregresivo y empaquetado de contexto**, **Eficiencia multimodal visión-lenguaje**, **Modelos de mundo interactivos** y **Backbones de visión y renderizado neuronal 3D** directamente sobre sus implementaciones verificadas en Rust (`struct`, `enum`, `trait` y `fn`) a través de las Capas 1, 3, 5 y 6 de SynOP y el paquete externo `SynOP-Serve`.
- **Aislamiento estricto de capas (`INV-5`)** | Los kernels matemáticos residen en la Capa 1 (`synop-compute`), las primitivas arquitectónicas diferenciables en la Capa 3 (`synop-nn`, `synop-vision`, `synop-3d`), los runtimes de inferencia pura sin entrenamiento en la Capa 5 (`synop-serve`), los entrenadores estrictamente particionados (`distill::`, `alignment::`, `rl::`) en la Capa 6 (`synop-framework`), y los catálogos concretos de serving de modelos en el paquete independiente `SynOP-Serve`.
- **Precisión objeto por objeto** | Cada símbolo implementado está documentado con su ruta exacta de crate/módulo, identificador literal, invariantes de configuración, formulación matemática y rol en el ciclo de vida entre entrenamiento y serving.
:::

---

## Mapa de arquitectura: de los artículos de investigación a los objetos de L1 / L3 / L5 / L6 / Serving de SynOP

```mermaid
flowchart TD
    subgraph PAPERS["Fundamentos de la literatura de investigación"]
        P1["Flow Matching / Rectified Flow / DDPM / DDIM / EDM / DPM-Solver++"]
        P2["MeanFlow / Shortcut / SCFM / sCM (TrigFlow) / DMD & DMD2"]
        P3["TeaCache / TaylorSeer / Radial Attn / SVG2 / SageAttention2"]
        P4["ReFL / DRaFT / Diffusion-DPO / DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard"]
        P5["DiT / SD3 MMDiT / Wan 2.1-2.2 / Mobius Shift / Diffusion Forcing / CausVid / Self-Forcing / FramePack"]
        P6["InternVL3.5 (ViR, DvD, Cascade RL) / InternVideo2.5 (HiCo)"]
        P7["V-JEPA 2-AC / DreamerV3 / Cosmos / DIAMOND / Genie / IRIS"]
        P8["ResNet / ViT / Swin / ConvNeXt / Deformable DETR / FPN / SENet / 3DGS / NeRF / Instant-NGP / PointNet++"]
    end

    subgraph L1["Capa 1: synop-compute (CPU + kernels CUDA NVRTC)"]
        C1["radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn"]
        C2["roi_align_2d / grid_sample_2d / giou_loss_boxes / nms_2d / window_partition_2d"]
        C3["gaussian_3d_project_splats / gaussian_splat_rasterize_fwd / hash_grid_encode_fwd / nerf_volume_render_fwd"]
    end

    subgraph L3["Capa 3: synop-nn / synop-vision / synop-3d (Módulos diferenciables)"]
        N1["NoiseFlowScheduler / TransportFormulation / FlowMapConditioner / SinusoidalTimestepEmbed / cfg_combine"]
        N2["ConditionedDiTBlock / MMDiTBlock / LoopedDiTBlock / DualLoopStateCarry / LatentCycleShiftSchedule"]
        N3["CausalConv3d / ConvTranspose3d / PatchEmbed3d / Unpatchify3d / TaylorSeerForecaster"]
        N4["VisualResolutionRouter / HierarchicalVideoCompressor / Vjepa3dPredictorBlock / ActionConditionedDynamics"]
        N5["ResidualBlock / VitVisionBlock / SwinTransformerBlock / ConvNeXtBlock / MultiScaleDeformableAttention / FeaturePyramidNetwork"]
        N6["GaussianSplat3dScene / InstantNgpNerfModel / PointNet2SetAbstraction"]
    end

    subgraph L5["Capa 5: synop-serve (Runtime de inferencia pura, INV-5)"]
        S1["DiffusionStepCacheRuntime (TeaCache + TaylorSeer)"]
        S2["RollingVideoKvCache / FramePackContextCompressor"]
        S3["DecoupledVisionPrefillPipeline (DvD)"]
    end

    subgraph L6["Capa 6: synop-framework (Entrenadores de destilación, alineación y RL)"]
        F1["distill:: MeanFlowTrainer / ShortcutScfmTrainer / ScmTrainer / DmdTrainer / CausVidWorldDistillTrainer / SelfForcingVideoTrainer / ReflTrainer"]
        F2["alignment:: DiffusionDpoTrainer / diffusion_dpo_loss"]
        F3["rl:: FlowGrpoTrainer (GrpoGuardConfig) / VideoGrpoTrainer / CascadeRlOrchestrator / DreamerTrainer"]
    end

    subgraph SERVE["Externo: SynOP-Serve (Catálogos de serving de modelos)"]
        E1["UniversalImageGenEngine (MMDiT / DiT / UNet / LoopedDiT + DPM-Solver++ 2M)"]
        E2["UniversalVideoGenEngine (Wan 2.1-2.2 MoE / FramePack / CausVid / Self-Forcing + CausalVideoVae3d)"]
        E3["UniversalMllmEngine (ViR + HiCo + DvD + Catálogo de 20 MLLM)"]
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

## 1. Flow Matching en tiempo continuo, Rectified Flow y solucionadores de difusión

### 1.1 Artículos de investigación fundamentales

1. **DDPM** — Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley), *"Denoising Diffusion Probabilistic Models"*, NeurIPS 2020, [`arXiv:2006.11239`](https://arxiv.org/abs/2006.11239).
   - **Idea clave y matemáticas**: Modela la generación de datos como la inversión de una cadena de Markov gaussiana de corrupción en tiempo discreto $q(x_t \mid x_0) = \mathcal{N}\!\big(\sqrt{\bar{\alpha}_t}\,x_0, (1 - \bar{\alpha}_t) I\big)$ con $\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$, entrenada mediante el MSE simplificado de predicción de $\epsilon$, $\mathbb{E}_{t, x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|_2^2\right]$, y elecciones de varianza posterior inversa $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$ (`FixedSmall`) o $\beta_t$ (`FixedLarge`).
2. **Improved DDPM** — Alex Nichol, Prafulla Dhariwal (OpenAI), *"Improved Denoising Diffusion Probabilistic Models"*, ICML 2021, [`arXiv:2102.09672`](https://arxiv.org/abs/2102.09672).
   - **Idea clave y matemáticas**: Reemplaza los planificadores lineales de $\beta_t$ —que destruyen la señal de forma demasiado abrupta cerca de $t \to T$— por el planificador coseno de alfa acumulado:
     $$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right).$$
3. **DDIM** — Jiaming Song, Chenlin Meng, Stefano Ermon (Stanford), *"Denoising Diffusion Implicit Models"*, ICLR 2021, [`arXiv:2010.02502`](https://arxiv.org/abs/2010.02502).
   - **Idea clave y matemáticas**: Generaliza DDPM a trayectorias de inferencia no markovianas que comparten idénticas distribuciones marginales $q(x_t \mid x_0)$, permitiendo el salto de subsecuencias de pasos mediante:
     $$x_{t_{\text{next}}} = \sqrt{\bar{\alpha}_{t_{\text{next}}}}\,\hat{x}_0(x_t, \epsilon_\theta) + \sqrt{1 - \bar{\alpha}_{t_{\text{next}}} - \sigma_t^2}\,\epsilon_\theta(x_t, t) + \sigma_t z, \qquad \sigma_t = \eta \sqrt{\frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t_{\text{next}}}}\right)},$$
     donde $\eta = 0$ produce un muestreador determinista de la EDO de flujo de probabilidad.
4. **Classifier-Free Diffusion Guidance (CFG)** — Jonathan Ho, Tim Salimans (Google Research), *"Classifier-Free Diffusion Guidance"*, NeurIPS 2021 Workshop / 2022, [`arXiv:2207.12598`](https://arxiv.org/abs/2207.12598).
   - **Idea clave y matemáticas**: Entrena conjuntamente estimadores de score/velocidad condicionales y de condicionamiento nulo y extrapola a lo largo de la dirección del score condicional sin necesidad de un clasificador auxiliar:
     $$\tilde{f}_\theta(x_t, c) = f_\theta(x_t, \varnothing) + w\big(f_\theta(x_t, c) - f_\theta(x_t, \varnothing)\big).$$
5. **EDM** — Tero Karras, Miika Aittala, Timo Aila, Samuli Laine (NVIDIA), *"Elucidating the Design Space of Diffusion-Based Generative Models"*, NeurIPS 2022, [`arXiv:2206.00364`](https://arxiv.org/abs/2206.00364).
   - **Idea clave y matemáticas**: Desacopla el preacondicionamiento, los planificadores de ruido y la integración de EDO/EDE, introduciendo agitación estocástica (*churn*) controlada (`S_churn`, `S_tmin`, `S_tmax`, `S_noise`) que eleva temporalmente el nivel de ruido $\hat{\sigma}_i = \sigma_i(1 + \gamma_i)$ con $\gamma_i = \min(S_{\text{churn}} / N, \sqrt{2} - 1)$ antes de dar un paso de integración determinista.
6. **DPM-Solver & DPM-Solver++** — Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu (Tsinghua), *"DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps"*, NeurIPS 2022, [`arXiv:2206.00927`](https://arxiv.org/abs/2206.00927); y *"DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models"*, 2022, [`arXiv:2211.01095`](https://arxiv.org/abs/2211.01095).
   - **Idea clave y matemáticas**: Formula la EDO de flujo de probabilidad de difusión en el espacio log-SNR $\lambda_t = \ln(\alpha_t / \sigma_t)$ usando predicción de datos $D_\theta(x_t, t) \approx \hat{x}_0$ para que el muestreo guiado permanezca numéricamente estable. La actualización multipaso de segundo orden (DPM-Solver++ 2M) con $h_i = \lambda_{t_{\text{next}}} - \lambda_{t}$ y $r_i = h_{i-1} / h_i$ forma:
     $$D_{\text{eff}} = \left(1 + \frac{1}{2 r_i}\right) D_i - \frac{1}{2 r_i} D_{i-1}, \qquad x_{t_{\text{next}}} = \frac{\sigma_{t_{\text{next}}}}{\sigma_t} x_t + \alpha_{t_{\text{next}}}\big(1 - e^{-h_i}\big) D_{\text{eff}}.$$
7. **Input Perturbation** — Mang Ning, Enver Sangineto, Angelo Porrello, Simone Calderara, Rita Cucchiara (Utrecht / Modena), *"Input Perturbation Reduces Exposure Bias in Diffusion Models"*, ICML 2023, [`arXiv:2301.11706`](https://arxiv.org/abs/2301.11706).
   - **Idea clave y matemáticas**: Mitiga el sesgo de exposición entre entrenamiento e inferencia corrompiendo únicamente la entrada ruidosa directa $x_t$ con ruido perturbado $\epsilon_{\text{in}} = \epsilon + \gamma \xi$ ($\xi \sim \mathcal{N}(0, I)$) mientras conserva el $\epsilon$ limpio y sin perturbar como objetivo de regresión.
8. **Flow Matching** — Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le (Meta FAIR / Weizmann), *"Flow Matching for Generative Modeling"*, ICLR 2023, [`arXiv:2210.02747`](https://arxiv.org/abs/2210.02747).
   - **Idea clave y matemáticas**: Entrena flujos normalizadores continuos sin simulación ajustando mediante regresión un campo de velocidad neuronal $v_\theta(x_t, t)$ sobre campos vectoriales condicionales $u_t(x \mid x_1)$ que generan trayectorias de probabilidad gaussianas condicionales $p_t(x \mid x_1)$, demostrando gradientes esperados idénticos al flow matching marginal intratable. Bajo trayectorias de desplazamiento lineal de Transporte Óptimo (OT), la velocidad es constante a lo largo de los rayos.
9. **Rectified Flow** — Xingchao Liu, Chengyue Gong, Qiang Liu (UT Austin), *"Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"*, ICLR 2023, [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003).
   - **Idea clave y matemáticas**: Acopla el ruido $\epsilon \sim \mathcal{N}(0, I)$ y los datos $x_0$ a lo largo de trayectorias lineales $x_t = (1 - t) x_0 + t \epsilon$ con velocidad objetivo $v = \epsilon - x_0$ y avance exacto por EDO de Euler $x_{t_{\text{next}}} = x_t + (t_{\text{next}} - t) v_\theta(x_t, t)$. El reflujo recursivo (*reflow*) endereza las trayectorias con un coste convexo de transporte no creciente.

### 1.2 Objetos implementados de SynOP

- **`NoiseScheduleKind`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::scheduler::NoiseScheduleKind`, reexportado en `synop_nn::diffusion_flow::NoiseScheduleKind`)
  - **Variantes e invariantes**:
    - `DdpmLinear { num_train_steps: usize, beta_start: f32, beta_end: f32 }` (`num_train_steps >= 2`, `0 < beta_start < beta_end < 1`)
    - `DdpmCosine { num_train_steps: usize, s: f32 }` (`num_train_steps >= 2`, `s >= 0.0`, acota $\bar{\alpha}_t \in [10^{-5}, 0.9999]$)
    - `Ddim { num_train_steps: usize, beta_start: f32, beta_end: f32, eta: f32 }` (`eta` acotado a `[0.0, 1.0]`)
    - `RectifiedFlow { shift: f32 }` (`shift > 0.0`; `shift > 1.0` aplica el desplazamiento temporal dependiente de resolución de SD3/Flux/Wan $t' = \frac{s \cdot t}{1 + (s - 1) t}$)
  - **Ciclo de vida**: Compartido entre la adición de ruido directa en L3/L6 (Entrenamiento) y la integración inversa de EDO/EDE en L3/`SynOP-Serve` (Serving).
- **`PredictionType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::PredictionType`)
  - **Variantes**: `Epsilon` (predicción de ruido por defecto), `Sample` (predicción directa de $x_0$ limpio) y `VPrediction` ($v = \sqrt{\bar{\alpha}_t}\epsilon - \sqrt{1 - \bar{\alpha}_t} x_0$).
  - **Ciclo de vida**: Controla la conversión entre la salida del backbone y $(\hat{x}_0, \hat{\epsilon})$ dentro de `NoiseFlowScheduler::step_ex` y `UniversalImageGenEngine` (`SchedulerRuntime`).
- **`VarianceType`** (`enum`, `synop-nn` :: `synop_nn::diffusion_flow::VarianceType`)
  - **Variantes**: `FixedSmall` ($\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}(1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}})$) y `FixedLarge` ($\beta_{\text{step}} = 1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}}$).
  - **Ciclo de vida**: Selección de varianza posterior en serving para pasos estocásticos DDPM/DDIM.
- **`NoiseInjectionConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseInjectionConfig`)
  - **Campos e invariantes**: `noise_offset: f32` (desplazamiento difundido por canal `[B, C, 1, ...]` sumado tanto al ruido de entrada como al objetivo), `input_perturbation: f32` (perturbación de Ning et al. sumada exclusivamente al ruido de entrada dejando el ruido objetivo sin perturbar).
  - **Ciclo de vida**: Aumento de ruido exclusivo de entrenamiento mediante `NoiseFlowScheduler::prepare_training_noise`.
- **`FlowChurnConfig`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::FlowChurnConfig`)
  - **Campos y valores por defecto**: `s_churn: f32` (`0.0`), `s_tmin: f32` (`0.0`), `s_tmax: f32` (`f32::INFINITY`), `s_noise: f32` (`1.0`). Aplica el churn EDM de Karras $\gamma = \min(s_{\text{churn}} / N, \sqrt{2} - 1)$ antes de la integración de Euler cuando `s_churn > 0` y $t \in [s_{\text{tmin}}, s_{\text{tmax}}]$.
  - **Ciclo de vida**: Churn estocástico en serving para `RectifiedFlow` dentro de `NoiseFlowScheduler::step_ex`.
- **`DiffusionStepOptions`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::DiffusionStepOptions`)
  - **Campos**: `prediction_type: PredictionType`, `variance_type: VarianceType`, `clip_sample: Option<f32>`, `dynamic_thresholding_ratio: Option<f32>` (umbralización por cuantiles de Imagen sobre $\hat{x}_0$), `flow_churn: FlowChurnConfig`, `num_inference_steps: usize` (por defecto `50`).
  - **Ciclo de vida**: Paquete de parámetros de serving pasado a `NoiseFlowScheduler::step_ex`.
- **`NoiseFlowScheduler`** (`struct`, `synop-nn` :: `synop_nn::diffusion_flow::NoiseFlowScheduler`)
  - **Campos y métodos**: Almacena `kind: NoiseScheduleKind` y `alpha_cumprod: Vec<f32>` precalculado. Expone generación determinista de ruido `Philox4x32` en L0/L1 (`sample_gaussian`, `sample_gaussian_with_key` con separación de dominios bajo `RngDomain::DIFFUSION_INIT` y `RngDomain::DIFFUSION_STEP`), `sample_logit_normal_timesteps` ($t = \sigma(\mu + s \cdot \mathcal{N}(0, 1))$), `timesteps(num_inference_steps)` (descendente `[1.0 -> 0.0]` de longitud `N + 1`), `alpha_bar`, `add_noise`, `add_noise_batch`, `prepare_training_noise`, `get_velocity`, `step`, `step_ex` y `sinusoidal_timestep_embedding`.
  - **Ciclo de vida**: Entrenamiento (preparación de ruido, muestreo logit-normal, objetivos de velocidad, adición de ruido directa) y Serving (avance determinista inverso de EDO/EDE en generación de imágenes, vídeo, modelos de mundo y cabezales de acción VLA).
- **`integrate_schedule_curve`** (`fn`, `synop-nn` :: `synop_nn::diffusion_flow::integrate_schedule_curve`)
  - **Firma e invariantes**: Integra una función de ponderación del planificador $f(t)$ sobre $[t_0, t_1]$ utilizando cuadratura compuesta de Gauss-Legendre de 4 puntos (`synop_math::calculus::QuadratureRule::GaussLegendre4`) sobre `panels.max(1)` intervalos.
  - **Ciclo de vida**: Calibración de planificadores y análisis de ponderación ELBO/SNR en entrenamiento y configuración del planificador.
- **`SinusoidalTimestepEmbed`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::SinusoidalTimestepEmbed`)
  - **Campos e invariantes**: `freq_dim: usize` (par `> 0`), `d_out: usize` (`> 0`), `max_period: f32` (`10_000.0`), `fc1: Linear`, `fc2: Linear`. Implementa `Module`; proyecta pasos temporales escalares `[B]` mediante frecuencias coseno/seno de Fourier a través de `Linear -> SiLU -> Linear` hacia `[B, d_out]`.
  - **Ciclo de vida**: Condicionamiento temporal en entrenamiento y serving para backbones DiT, MMDiT y UNet.
- **`cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::cfg_combine`)
  - **Semántica e invariantes**: Classifier-Free Guidance residente en dispositivo `out = uncond + guidance_scale * (cond - uncond)`; valida rango y forma idénticos entre `uncond` y `cond`.
  - **Ciclo de vida**: Guía de inferencia en serving dentro de motores de generación de imágenes y vídeo.
- **`multi_cfg_combine`** (`fn`, `synop-nn` :: `synop_nn::multimodal_gen::multi_cfg_combine`)
  - **Semántica e invariantes**: Generalización multicondición `out = uncond + sum_k scale_k * (cond_k - uncond)` sobre porciones arbitrarias `&[(&DenseTensor, f32)]` (p. ej., guía de texto + imagen + audio) sin viajes de ida y vuelta al host.
  - **Ciclo de vida**: Guía de inferencia en serving para pipelines de difusión multimodal.
- **`TransportFormulation`** (`enum`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TransportFormulation`)
  - **Variantes e invariantes de validación** (`validate`, `validate_conditioning_pair`):
    - `RectifiedFlow`: requiere $t \in [0, 1]$.
    - `MeanFlow { r_t_ratio: f32 }`: requiere `r_t_ratio` finito en `[0, 1]` y por lote $0 \le r \le t \le 1$.
    - `ShortcutFlow { step_size_d: f32 }`: requiere `step_size_d > 0` finito y por lote $t \in [0, 1]$, $d > 0$.
    - `DiffusionForcing { per_frame_t: Vec<f32> }`: requiere `per_frame_t` no vacío con todas las entradas en `[0, 1]`.
    - `FlowSdeExploration { sigma_scale: f32 }`: requiere `sigma_scale >= 0` finito.
  - **Ciclo de vida**: Contrato unificado de condicionamiento que conecta `FlowMapConditioner` en L3, entrenadores de destilación de flujo/RL en L6 e `ImageGenRequest::with_transport_formulation` en `SynOP-Serve`.
- **`FlowMapConditioner`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FlowMapConditioner`)
  - **Campos e invariantes**: `freq_dim: usize` (par `> 0`), `cond_dim: usize` (`> 0`), `max_period: f32` (`10_000.0`), `fc1: Linear` (`2 * freq_dim -> cond_dim`), `fc2: Linear` (`cond_dim -> cond_dim`). Implementa `Module` y `ParamOverlay` (`forward_with_overlay`), además de `derive_secondary_channel`, que mapea los pasos temporales primarios `t` a valores predeterminados del canal secundario según `TransportFormulation`.
  - **Ciclo de vida**: Condicionamiento escalar dual `(t, r_or_d)` en entrenamiento y serving para backbones Rectified Flow, MeanFlow, Shortcut/SCFM, Diffusion Forcing y Flow-SDE.
- **`ImageGenSchedulerKind`** (`enum`, `SynOP-Serve` :: `modalities::image_gen::ImageGenSchedulerKind`)
  - **Variantes**: `RectifiedFlowEuler`, `Ddim` y `DpmSolver2` (DPM-Solver++ 2M multipaso de segundo orden en el espacio log-SNR dentro de `SchedulerRuntime`, almacenando `prev_d0` y `prev_lambda` entre pasos y soportando conversiones `RectifiedFlow`, `Epsilon`, `Sample` y `VPrediction` hacia $D_i = \hat{x}_0$).
  - **Ciclo de vida**: Selector de planificador de serving en el paquete externo `SynOP-Serve` para `UniversalImageGenEngine`.
- **`shift_flow_timestep`** (`fn`, `SynOP-Serve` :: `modalities::video_gen::shift_flow_timestep`)
  - **Fórmula**: Deformación exacta de rectified flow desplazado de SD3/Wan2.1/HunyuanVideo/LTX-Video $t_{\text{shifted}} = \frac{\text{shift}\cdot t}{1 + (\text{shift} - 1)t}$ para $t \in (0, 1)$ con acotación en los extremos a $[0, 1]$.
  - **Ciclo de vida**: Deformación del planificador de pasos temporales en serving dentro de `UniversalVideoGenEngine`.

---

## 2. Destilación de flujo/consistencia en pocos pasos y caché de pasos sin entrenamiento

### 2.1 Artículos de investigación fundamentales

10. **MeanFlow** — Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He (CMU / MIT), *"Mean Flows for One-step Generative Modeling"*, NeurIPS 2025 (Oral), [`arXiv:2505.13447`](https://arxiv.org/abs/2505.13447).
    - **Idea clave y matemáticas**: Modela la velocidad promedio $u_\theta(z_t, r, t) = \frac{1}{t - r}\int_r^t v(z_\tau, \tau)\,d\tau$ sobre el intervalo $[r, t]$ en lugar de la velocidad instantánea $v_t$. Diferenciar $(t - r) u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\,d\tau$ respecto a $t$ produce la **Identidad MeanFlow** con la tangente del producto Jacobiano-vector (JVP) $\frac{d}{dt} u_\theta$:
      $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_\theta - u_{\text{tgt}}\|_2^2 + c)^p}\right), \qquad \mathcal{L}_{\text{MF}} = w \cdot \frac{1}{D}\|u_\theta - u_{\text{tgt}}\|_2^2.$$
      Evaluar $u_\theta(z_1, 0, 1)$ directamente produce un generador de 1-NFE sin destilación multietapa.
11. **Shortcut Models** — Kevin Frans, Danijar Hafner, Sergey Levine, Pieter Abbeel (UC Berkeley), *"One Step Diffusion via Shortcut Models"*, ICLR 2025 (Oral), [`arXiv:2410.12557`](https://arxiv.org/abs/2410.12557).
    - **Idea clave y matemáticas**: Condiciona la red de velocidad $s_\theta(x_t, t, d)$ tanto en el paso temporal $t$ como en el tamaño de paso $d \in \{2^{-k}\}$, minimizando conjuntamente el flow matching base ($d = 0$) y la autoconsistencia en dos pasos:
      $$x_{t+d} = x_t + d\,s_1, \quad s_{\text{tgt}} = \operatorname{sg}\!\left(\tfrac{1}{2}\big(s_\theta(x_t, t, d) + s_\theta(x_{t+d}, t + d, d)\big)\right), \quad \mathcal{L}_{\text{sc}} = \frac{1}{D}\|s_\theta(x_t, t, 2d) - s_{\text{tgt}}\|_2^2.$$
12. **SCFM** — Xu Cai, Yang Wu, Qianli Chen, Haoran Wu, Lichuan Xiang, Hongkai Wen, *"Shortcutting Pre-trained Flow Matching Diffusion Models is Almost Free Lunch"*, NeurIPS 2025, [`arXiv:2510.17858`](https://arxiv.org/abs/2510.17858).
    - **Idea clave y matemáticas**: Extiende el atajo en espacio de velocidades a la destilación de postentrenamiento de modelos de flow matching preentrenados imponiendo consistencia de desplazamiento acumulado sobre promedios de velocidad en múltiples subpasos $s_{\text{cum}} = \frac{1}{M}\sum_{m=1}^M s^{(m)}$ a lo largo del lapso $2d$:
      $$\mathcal{L}_{\text{cum}} = \frac{4 d^2}{D}\|s_{2d} - s_{\text{cum}}\|_2^2.$$
13. **sCM & TrigFlow** — Cheng Lu, Yang Song (OpenAI), *"Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models"*, ICLR 2025 (Oral), [`arXiv:2410.11081`](https://arxiv.org/abs/2410.11081).
    - **Idea clave y matemáticas**: Unifica las parametrizaciones de difusión y flujo en la hiperesfera **TrigFlow** $x_t = \cos\!\left(\frac{\pi}{2}t\right) x_0 + \sin\!\left(\frac{\pi}{2}t\right)\epsilon$ y estabiliza el entrenamiento de consistencia en tiempo continuo $G_\theta(x_t, c, t) \approx \operatorname{sg}(G_\theta(x_{t - \Delta t}, c, t - \Delta t))$ mediante la pérdida Pseudo-Huber $\sqrt{\|d\|^2 + c^2} - c$ y el calentamiento lineal de tangentes (*tangent warmup*).
14. **DMD** — Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park (MIT / Adobe), *"One-step Diffusion with Distribution Matching Distillation"*, CVPR 2024, [`arXiv:2311.18828`](https://arxiv.org/abs/2311.18828).
    - **Idea clave y matemáticas**: Destila un docente multipaso en un generador de 1 paso $x_{\text{fake}} = G_\theta(z, c)$ minimizando la divergencia KL aproximada entre las distribuciones falsas y reales re-ruidosas, cuyo gradiente se reduce a la diferencia normalizada entre una red de score falso en línea y el score docente real congelado, estabilizada con un ancla de regresión EDO:
      $$\nabla_{x_{\text{fake}}}\mathcal{L}_{\text{DMD}} = \frac{s_{\text{fake}}(x_t, c, t) - s_{\text{real}}(x_t, c, t)}{\operatorname{mean}(|x_{\text{fake}} - s_{\text{real}}|)}.$$
15. **DMD2** — Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman (MIT / Adobe), *"Improved Distribution Matching Distillation for Fast Image Synthesis"*, NeurIPS 2024 (Oral), [`arXiv:2405.14867`](https://arxiv.org/abs/2405.14867).
    - **Idea clave y matemáticas**: Elimina el costoso conjunto de datos de regresión EDO emparejado de DMD mediante una **Regla de Actualización en Dos Escalas Temporales (TTUR)** (ejecutando $K$ actualizaciones en línea del crítico de score falso por cada paso del generador) combinada con una pérdida de discriminador GAN no saturante sobre latentes ruidosos reales frente a falsos:
      $$\mathcal{L}_D = -\log\sigma(D(x_{\text{real},t})) - \log\sigma(-D(x_{\text{fake},t})), \qquad \mathcal{L}_G^{\text{GAN}} = -\log\sigma(D(x_{\text{fake},t})).$$
16. **TeaCache** — Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao et al. (CAS / Alibaba / Fudan / NTU), *"Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model"*, CVPR 2025, [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108).
    - **Idea clave y matemáticas**: Aprovecha la fuerte correlación entre los cambios relativos L1 económicos del embedding de paso temporal modulado $\delta_t$ y los costosos cambios de salida de bloques DiT. Un polinomio cúbico ajustado $p(\delta_t) = |c_0 + c_1 \delta_t + c_2 \delta_t^2 + c_3 \delta_t^3|$ acumula la deriva $\sum p(\delta_t)$ a lo largo de los pasos omitidos, disparando el recálculo completo de DiT únicamente cuando la deriva acumulada alcanza el umbral $\tau_{\text{L1}}$.
17. **TaylorSeer** — Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang (SJTU / SDU / UESTC / HKUST-GZ), *"From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers"*, ICCV 2025, [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923).
    - **Idea clave y matemáticas**: Reemplaza la reutilización pasiva de características por una extrapolación de Taylor de orden $k$ ($k \in \{1, 2, 3\}$) sobre instantáneas exactas recientes de características $\{F(t_i)\}$ mediante diferencias divididas regresivas exactas de Newton (manejando tanto mallas temporales uniformes como no uniformes):
      $$\hat{F}(t_{\text{target}}) = \sum_{m=0}^{n-1} F[t_K, t_{K-1}, \dots, t_{K-m}] \prod_{j=0}^{m-1} (t_{\text{target}} - t_{K-j}).$$

### 2.2 Objetos implementados de SynOP

- **`MeanFlowConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowConfig`)
  - **Campos e invariantes**: `adaptive_p: f64` (`>= 0.0`, por defecto `1.0`; `0.0` = MSE sin ponderar, `0.5` = escalado de gradiente Pseudo-Huber, `1.0` = escalado log-Cauchy), `adaptive_c: f64` (`> 0.0`, por defecto `1e-3`), `jvp_clip_norm: Option<f64>` (`> 0.0` si se establece). Validado mediante `validate()`.
  - **Ciclo de vida**: Configuración de entrenamiento en L6 para destilación MeanFlow de 1-NFE.
- **`MeanFlowStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowStepOutput`)
  - **Campos**: `r`, `t`, `interval_span` ($t - r$), `u_target`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss` (antiderivada suave exacta $\Phi_p$ cuyo gradiente sin restricciones es igual a `d_u_pred`), `one_step_nfe_residual` ($\sqrt{\text{mse\_loss}}$), `d_u_pred` y `metrics: MetricMap`.
  - **Ciclo de vida**: Diagnóstico de paso y carga de gradientes de entrenamiento en L6.
- **`mean_flow_step`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_step`)
  - **Invariantes**: Impone porciones finitas de igual longitud `(u_pred, v_t, jvp_du_dt)` y $0 \le r \le t \le 1$, aplica recorte L2 opcional sobre la tangente JVP con parada de gradiente (*stop-gradient*), y calcula tanto `d_u_pred[i] = w * (2/D) * (u_pred[i] - u_target[i])` como el potencial antiderivado suave $\Phi_p$ (`ln_1p(sq_err_sum / c) / D` en $p = 1$).
  - **Ciclo de vida**: Kernel funcional puro de pérdida y gradiente de entrenamiento en L6.
- **`mean_flow_fixed_weight_surrogate`** (`fn`, `synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_fixed_weight_surrogate`)
  - **Semántica**: Evalúa `fixed_weight * (1 / D) * ||u_pred - u_target||_2^2` para la verificación explícita de parada de gradiente (*stop-gradient*).
  - **Ciclo de vida**: Utilidad de verificación de entrenamiento en L6.
- **`MeanFlowTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowTrainer`)
  - **Campos y métodos**: Entrenador con estado que envuelve `MeanFlowConfig`, `CallbackChain` y acumula `total_steps`, `mean_loss`, `one_step_nfe_residual`, `last_loss`, `last_one_step_nfe_residual`. `step_mean_flow` ejecuta `mean_flow_step`, emite `TrainEvent::StepEnd` y actualiza la telemetría acumulada de forma atómica.
  - **Ciclo de vida**: Destilador de flujo sin RL de entrenamiento en L6 (`distill::`).
- **`ShortcutScfmConfig`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmConfig`)
  - **Campos e invariantes**: `sc_weight: f64` (`>= 0.0`, por defecto `1.0`), `fm_weight: f64` (`>= 0.0`, por defecto `0.25`), `cumulative_weight: f64` (`>= 0.0`, por defecto `0.1`).
  - **Ciclo de vida**: Configuración de entrenamiento en L6 que combina Shortcut Models y SCFM.
- **`ShortcutScfmStepOutput`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmStepOutput`)
  - **Campos**: `t`, `step_size_d`, `s_target` ($\frac{1}{2}(s_1 + s_2)$), `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss`, `d_s_2d`, `d_s_base: Option<Vec<f64>>`, `metrics: MetricMap`.
  - **Ciclo de vida**: Carga de gradientes y métricas de entrenamiento en L6.
- **`shortcut_midpoint_state`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_midpoint_state`)
  - **Invariantes**: Calcula el punto medio de Euler $x_{t+d} = x_t + d\,s_1$ para porciones finitas de igual longitud y $d \in (0, 1]$.
  - **Ciclo de vida**: Auxiliar de inicialización (*bootstrapping*) de trayectorias de entrenamiento en L6.
- **`cumulative_velocity_from_steps`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::cumulative_velocity_from_steps`)
  - **Invariantes**: Promedia $M \ge 1$ velocidades de subpasos iguales en $s_{\text{cum}} = \frac{1}{M}\sum_m s^{(m)}$ sobre $[t, t + 2d]$.
  - **Ciclo de vida**: Constructor de objetivo acumulado SCFM de entrenamiento en L6.
- **`shortcut_step_sizes`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_step_sizes`)
  - **Invariantes**: Emite tamaños de paso diádicos $[2^{-\text{max\_pow2}}, \dots, 1/2]$ para `max_pow2 in 1..=30`.
  - **Ciclo de vida**: Generador de planificadores de pasos diádicos en entrenamiento y serving de L6.
- **`shortcut_scfm_step`** (`fn`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_scfm_step`)
  - **Invariantes**: Impone $t \in [0, 1)$, $d > 0$, $t + 2d \le 1 + 10^{-9}$; devuelve gradientes analíticos exactos `d_s_2d` (combinando autoconsistencia y consistencia acumulada SCFM opcional escalada por $4 d^2$) y `d_s_base` opcional para la pérdida ancla de flow matching.
  - **Ciclo de vida**: Kernel funcional puro de entrenamiento en L6.
- **`ShortcutScfmTrainer`** (`struct`, `synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmTrainer`)
  - **Métodos**: `new`, `with_callback`, `step_shortcut`, `reset_telemetry` y descriptores de medias acumuladas (`mean_total_loss`, `mean_sc_loss`, `mean_fm_loss`, `mean_cumulative_loss`).
  - **Ciclo de vida**: Entrenador con estado de entrenamiento en L6 (`distill::`).
- **`ScmBatchItem` y `ScmConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::scm::{ScmBatchItem, ScmConfig}`)
  - **Campos**: `ScmBatchItem` contiene `clean_sample`, `noise`, `conditioning`, `t_high`, `t_low`; `ScmConfig` configura `train: TrainConfig`, `huber_c: f64` (`0.05`) y `tangent_warmup_steps: usize` (`10`).
  - **Ciclo de vida**: Lote y configuración de entrenamiento en L6 para destilación sCM/TrigFlow.
- **`ScmTrainer<G: GeneratorBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::scm::ScmTrainer`)
  - **Mecánica**: Construye estados esféricos TrigFlow $x_t = \cos(\frac{\pi}{2}t) x_0 + \sin(\frac{\pi}{2}t)\epsilon$ (`trigflow_state`), impone un objetivo exacto de frontera limpia cuando `t_low <= 1e-4` o bien una autopredicción del generador con parada de gradiente en caso contrario, escala la pérdida por calentamiento lineal $\min(1, (\text{step} + 1) / \text{tangent\_warmup\_steps})$ y aplica pasos de parámetros recortados mediante `GeneratorBackend`.
  - **Ciclo de vida**: Destilador de consistencia en tiempo continuo de entrenamiento en L6 (`distill::`).
- **`scm_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::scm_consistency_loss`)
  - **Fórmula e invariantes**: Calcula la pérdida Pseudo-Huber ponderada $\frac{w}{D}\sum_i (\sqrt{d_i^2 + c^2} - c)$ con $c = \max(\text{huber\_c}, 10^{-5})$ y gradiente analítico exacto $\frac{w}{D}\frac{d_i}{\sqrt{d_i^2 + c^2}}$.
  - **Ciclo de vida**: Kernel de entrenamiento en L6 invocado por `ScmTrainer`.
- **`DmdBatchItem` y `DmdConfig`** (`struct`s, `synop-framework` :: `synop_framework::distill::dmd::{DmdBatchItem, DmdConfig}`)
  - **Campos**: `DmdBatchItem` transporta `noise`, `conditioning`, `diffusion_noise`, `timestep`, `real_sample` opcional (para el cabezal GAN de DMD2) y `ode_anchor` opcional (para el ancla de regresión de DMD). `DmdConfig` define `train: TrainConfig`, `fake_score_lr: f64` (`1e-4`, estrictamente finito `> 0`), `fake_score_steps_per_gen_step: usize` (por defecto `2`, razón del crítico TTUR), `normalize_dmd_grad: bool` (`true`), `gan_weight: f64` (`0.0`), `regression_anchor_weight: f64` (`0.0`).
  - **Ciclo de vida**: Especificación de lotes e hiperparámetros de entrenamiento en L6 para DMD/DMD2.
- **`DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`, `synop-framework` :: `synop_framework::distill::dmd::DmdTrainer`)
  - **Mecánica**: Ejecuta un `train_step` de 4 etapas: (1) generación de 1 paso $x_{\text{fake}} = G_\theta(z, c, 1.0)$ y re-ruido Rectified-Flow $x_t = (1 - t) x_{\text{fake}} + t\epsilon$ con $t$ acotado a $[10^{-4}, 1 - 10^{-4}]$; (2) actualizaciones en línea TTUR del crítico de score falso durante `fake_score_steps_per_gen_step` iteraciones; (3) actualización opcional del crítico GAN de DMD2 sobre muestras reales frente a falsas re-ruidosas; (4) gradiente normalizado de score-matching DMD del generador más ancla opcional de regresión EDO, paso recortado y publicación opcional vía `WeightSyncPort`.
  - **Ciclo de vida**: Entrenamiento en L6 (`distill::`) con traspaso unidireccional `WeightSyncPort` hacia Serving.
- **`dmd_score_matching_grad`**, **`fake_score_denoising_loss`**, **`dmd2_gan_critic_loss`**, **`dmd2_gan_generator_loss`**, **`dmd_regression_anchor_loss`** (`fn`s, `synop-framework` :: `synop_framework::distill::losses`)
  - **Fórmulas**:
    - `dmd_score_matching_grad`: $g_i = \frac{w_t}{D\cdot\text{norm}}(s_{\text{fake},i} - s_{\text{real},i})$ con $\text{norm} = \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4})$ cuando `normalize == true`.
    - `fake_score_denoising_loss`: `weight * mean((pred - target)^2)`.
    - `dmd2_gan_critic_loss`: $\operatorname{mean}(-\log\sigma(r) - \log\sigma(-f))$; `dmd2_gan_generator_loss`: $\operatorname{mean}(-\log\sigma(f))$.
    - `dmd_regression_anchor_loss`: $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ con gradiente exacto $\frac{w}{D}(x_{\text{fake}} - x_{\text{anchor}})$.
  - **Ciclo de vida**: Primitivas analíticas de pérdida/gradiente de entrenamiento en L6 compartidas por `DmdTrainer` y `SelfForcingVideoTrainer`.
- **`FeatureCacheForecaster`** (`trait`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::FeatureCacheForecaster`)
  - **Contrato**: Interfaz L3 compatible con despacho dinámico (`Send + Sync`, verificada mediante `const _: Option<&dyn FeatureCacheForecaster> = None`) con `name`, `order`, `len`, `is_empty`, `reset`, `observe(&mut self, t: f32, feature: DenseTensor)` y `forecast(&self, ctx: &ComputeContext, target_t: f32) -> ComputeResult<DenseTensor>`.
  - **Ciclo de vida**: SPI de aceleración de inferencia en serving en L3 para bucles de eliminación de ruido DiT y Looped-DiT.
- **`TaylorSeerForecaster`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::TaylorSeerForecaster`)
  - **Campos e invariantes**: `order: usize` (`1..=3`), historial deslizante `history: Vec<(f32, DenseTensor)>` limitado a `order + 1` pasos temporales estrictamente distintos (deduplicando coordenadas dentro de `1e-9`) y guarda `expected_shape`. `newton_weights(target_t)` resuelve la tabla de diferencias divididas de Newton en `f64` sobre vectores base unitarios mediante evaluación de Horner, y `forecast` ejecuta una suma ponderada de tensores 100% residente en dispositivo sobre los `DenseTensor` en caché.
  - **Ciclo de vida**: Primitiva de pronóstico de características sin entrenamiento en serving de L3.
- **`DiffusionCachePolicy`**, **`DiffusionCacheTelemetry`** y **`DiffusionStepCacheRuntime`** (`enum`, `struct`, `struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Variantes e invariantes**:
    - `DiffusionCachePolicy::TeaCache { l1_drift_threshold: f32, rescale_poly: [f32; 4] }`: evalúa $|c_0 + x(c_1 + x(c_2 + x c_3))|$ mediante el método de Horner sobre $|{\text{timestep\_embed\_delta\_l1}}|$, acumula deriva hasta `>= l1_drift_threshold` y sirve las últimas características en caché en los pasos omitidos.
    - `DiffusionCachePolicy::TaylorSeer { order: usize, compute_interval: usize, max_extrapolation_steps: usize }`: requiere `order in 1..=3` y `compute_interval >= 1`; calienta `order + 1` instantáneas exactas, impone `step_idx` monótono y `max_extrapolation_steps`, y evalúa diferencias divididas regresivas de Newton exactas in situ en `f64` dentro de `predict_or_get_features`.
    - `DiffusionCacheTelemetry` reporta `total_steps`, `computed_steps`, `skipped_steps` y `speedup_factor = total_steps / computed_steps`.
  - **Ciclo de vida**: Runtime puro de serving en L5 (`INV-5`: cero importaciones de entrenamiento) consumido directamente por `UniversalImageGenEngine` y `UniversalVideoGenEngine`.

---

## 3. Recompensa diferenciable directa, alineación por preferencias y RL en línea de difusión/flujo

### 3.1 Artículos de investigación fundamentales

18. **ImageReward & ReFL** — Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, Yuxiao Dong (Tsinghua / Zhipu), *"ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation"*, NeurIPS 2023, [`arXiv:2304.05977`](https://arxiv.org/abs/2304.05977).
    - **Idea clave y matemáticas**: Entrena un modelo de recompensa de preferencias humanas de propósito general (`ImageReward`) e introduce **Reward Feedback Learning (ReFL)**, retropropagando gradientes de recompensa diferenciables directamente a través de una predicción limpia tardía $\hat{x}_0$ mientras regulariza contra la deriva respecto al modelo preentrenado.
19. **DRaFT** — Kevin Clark, Paul Vicol, Kevin Swersky, David J. Fleet (Google DeepMind), *"Directly Fine-Tuning Diffusion Models on Differentiable Rewards"*, ICLR 2024, [`arXiv:2309.17400`](https://arxiv.org/abs/2309.17400).
    - **Idea clave y matemáticas**: Demuestra que la retropropagación de trayectoria completa a través de recompensas diferenciables resulta prohibitiva en memoria y propone **DRaFT-$K$**, truncando el flujo de gradientes estrictamente a los últimos $K$ pasos de eliminación de ruido (`trunc_backprop_steps`).
20. **Diffusion-DPO** — Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, Nikhil Naik (Salesforce AI / Stanford), *"Diffusion Model Alignment Using Direct Preference Optimization"*, CVPR 2024, [`arXiv:2311.12908`](https://arxiv.org/abs/2311.12908).
    - **Idea clave y matemáticas**: Adapta DPO a modelos de difusión/flujo sustituyendo la razón intratable de log-verosimilitud de trayectoria por la diferencia de MSE de eliminación de ruido ELBO entre trayectorias preferidas (`w`) y rechazadas (`l`) respecto a un modelo de referencia congelado:
      $$m = -\frac{\beta}{2}\Big[\big(\text{MSE}_\theta(w) - \text{MSE}_{\text{ref}}(w)\big) - \big(\text{MSE}_\theta(l) - \text{MSE}_{\text{ref}}(l)\big)\Big], \qquad \mathcal{L}_{\text{Diff-DPO}} = -\log\sigma(m).$$
21. **DDPO** — Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine (UC Berkeley / MIT), *"Training Diffusion Models with Reinforcement Learning"*, ICLR 2024, [`arXiv:2305.13301`](https://arxiv.org/abs/2305.13301).
    - **Idea clave y matemáticas**: Plantea la eliminación de ruido inversa multipaso como un Proceso de Decisión de Markov de horizonte finito donde cada paso de transición estocástico proporciona log-probabilidades gaussianas de transición exactas $\log p_\theta(x_{t-1} \mid x_t, c)$, habilitando actualizaciones de gradiente de política recortadas estilo PPO para recompensas arbitrarias de caja negra no diferenciables.
22. **Flow-GRPO** — Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, Wanli Ouyang, *"Flow-GRPO: Training Flow Matching Models via Online RL"*, 2025, [`arXiv:2505.05470`](https://arxiv.org/abs/2505.05470).
    - **Idea clave y matemáticas**: Convierte las EDO deterministas de Rectified Flow en EDE de flujo (Flow-SDE) con marginales equivalentes para exponer log-probabilidades estocásticas de transición por paso, emparejándolas con ventajas de Group Relative Policy Optimization (GRPO) sin crítico calculadas sobre rollouts agrupados por prompt.
23. **DanceGRPO** — Zeyue Xue, Jie Wu, Yu Gao et al. (ByteDance Seed / HKU), *"DanceGRPO: Unleashing GRPO on Visual Generation"*, 2025, [`arXiv:2505.07818`](https://arxiv.org/abs/2505.07818).
    - **Idea clave y matemáticas**: Unifica GRPO tanto para generación visual por difusión como por rectified flow (texto a imagen, texto a vídeo e imagen a vídeo), empleando ruido de inicialización compartido por grupo y agregación ponderada de objetivos sustitutos por paso temporal y por bloque (*chunk*) sobre trayectorias espaciotemporales.
24. **GRPO-Guard** — Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, Meng Wang, Pengfei Wan, Xiaodan Liang, *"GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping"*, 2025, [`arXiv:2510.22319`](https://arxiv.org/abs/2510.22319).
    - **Idea clave y matemáticas**: Diagnostica el *reward hacking* en Flow-GRPO/DanceGRPO como una explosión severa de la varianza de la log-razón entre grupos $\sigma_t \gg \sigma_{\text{target}}$ en pasos temporales ruidosos. Normaliza las log-razones entre grupos por paso temporal $\Delta_i = \log \pi_\theta - \log \pi_{\text{old}}$ mediante $s_t = \max\!\big(1, \sqrt{\operatorname{Var}(\Delta) + \epsilon} / \sigma_{\text{target}}\big)$ antes del recorte asimétrico $\operatorname{clip}(\exp(\Delta_i / s_t), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})$ y escala los gradientes no recortados por $1 / s_t$.

### 3.2 Objetos implementados de SynOP

- **`DifferentiableReward`** (`trait`, `synop-framework` :: `synop_framework::distill::refl::DifferentiableReward`)
  - **Contrato**: SPI abierto `Send + Sync` con `score_and_grad(&self, traj: &DenoisingTrajectory, pred: &[f32]) -> FrameworkResult<(f32, Vec<f32>)>` para evaluadores de recompensa diferenciables como ImageReward, HPSv2, PickScore o VideoAlign.
  - **Ciclo de vida**: SPI de entrenamiento en L6 (`distill::`).
- **`ReflConfig` y `ReflTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::refl`)
  - **Campos y mecánica**: `ReflConfig` establece `train: TrainConfig`, `reward_scale: f64` (`1.0`), `anchor_weight: f64` (`0.1`) y `trunc_backprop_steps: usize` (`1`, DRaFT-$K$). `ReflTrainer::train_step` consulta `PolicyBackend`, evalúa `DifferentiableReward::score_and_grad`, combina el gradiente MSE del ancla con `-reward_scale * d_rew_d_pred`, valida finitud y aplica pasos de política recortados.
  - **Ciclo de vida**: Entrenamiento en L6 (`distill::`, estrictamente separado de `rl::` en línea porque utiliza gradientes de recompensa analíticos en lugar de exploración por gradiente de política).
- **`refl_direct_reward_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::refl_direct_reward_loss`)
  - **Fórmula**: Evalúa $-\text{reward\_scale}\cdot r + \text{anchor\_weight}\cdot \frac{1}{D}\|p - p_{\text{ref}}\|_2^2$ y devuelve los gradientes analíticos exactos del ancla $\frac{2\cdot\text{anchor\_weight}}{D}(p_i - p_{\text{ref},i})$.
  - **Ciclo de vida**: Primitiva de pérdida de entrenamiento en L6.
- **`DiffusionDpoConfig` y `DiffusionDpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::alignment::diffusion_dpo`)
  - **Campos y mecánica**: `DiffusionDpoConfig` almacena `train: TrainConfig` y `beta: f64` (por defecto `100.0`, estrictamente finito `> 0`; típicamente `500..5000` para MSE de difusión bruto o `1..10` para velocidad de flujo normalizada). `DiffusionDpoTrainer::train_step` empareja `PreferencePair<DenoisingTrajectory>` en muestras elegidas/rechazadas, invoca `diffusion_dpo_loss`, rastrea `diffusion_dpo/{loss,margin,accuracy}` y actualiza `PolicyBackend`.
  - **Ciclo de vida**: Entrenador offline de preferencias por pares en L6 (`alignment::`) tanto para trayectorias de imagen (`T = 1`) como de vídeo (`T > 1`).
- **`diffusion_dpo_loss`** (`fn`, `synop-framework` :: `synop_framework::alignment::losses::diffusion_dpo_loss`)
  - **Fórmula**: Calcula $m = -0.5\beta\big((\text{MSE}_w - \text{MSE}_{\text{ref},w}) - (\text{MSE}_l - \text{MSE}_{\text{ref},l})\big)$, $\mathcal{L} = -\log\sigma(m)$ y gradientes analíticos exactos `grad_w` y `grad_l` respecto a los vectores predichos de velocidad/ruido.
  - **Ciclo de vida**: Kernel de pérdida por preferencias de entrenamiento en L6.
- **`ddpo_flow_grpo_loss`** (`fn`, `synop-framework` :: `synop_framework::rl::losses::diffusion_control::ddpo_flow_grpo_loss`)
  - **Fórmula e invariantes**: Calcula la pérdida sustituta PPO/GRPO recortada ponderada por paso y normalizada con límites asimétricos `[1 - clip_low, 1 + clip_high]`, gradientes exactos de log-probabilidad (`0.0` cuando está recortado, `-wt * ratio * adv` en caso contrario) y penalización KL de referencia opcional bajo `KlEstimator::{K1, K2, K3}`.
  - **Ciclo de vida**: Pérdida central de entrenamiento en L6 (`rl::`) compartida por `FlowGrpoTrainer` y `VideoGrpoTrainer`.
- **`GrpoGuardConfig`**, **`GrpoGuardRatioOutput`** y **`grpo_guard_regulated_ratio`** (`struct`, `struct`, `fn`, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **Campos e invariantes**: `target_std: f64` (`0.2`, `> 0`), `variance_eps: f64` (`1e-8`, `> 0`), `eps_low: f64` (`0.2`, en `(0, 1)`), `eps_high: f64` (`0.28`, `> 0`), `center_log_ratios: bool` (`false`), `always_normalize: bool` (`false` = amortigua únicamente cuando $\sigma_t > \text{target\_std}$). `grpo_guard_regulated_ratio` calcula la media/desviación estándar entre grupos, el divisor `normalization_scale`, log-razones reguladas acotadas (`[-20, 20]`), `unclipped_ratios`, `regulated_ratios` en `[1 - eps_low, 1 + eps_high]` y `clip_fraction`.
  - **Ciclo de vida**: Guarda de regulación de varianza de entrenamiento en L6 (`rl::`) contra el *reward hacking* en difusión/flujo.
- **`FlowGrpoConfig` y `FlowGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`)
  - **Campos y mecánica**: Configura `group_size` (`4`), `ppo_epochs` (`1`), `clip_low`/`clip_high` (`0.1`), `kl_beta` (`0.02`), `kl_estimator` (`K3`), `advantage_kind: GrpoAdvantageKind` (`StandardGrpo`, `DrGrpo`, `Rloo`) y `video_early_step_boost: f32` (`1.0`). El modo optativo `with_grpo_guard(GrpoGuardConfig)` enruta cada corte `(group_id, t)` a través de `grpo_guard_regulated_ratio` y `guarded_flow_grpo_sample_loss` (escalando los gradientes no recortados por `1 / scale_t`), a la vez que emite `flow_grpo/grpo_guard_mean_scale` e instantáneas opcionales vía `WeightSyncPort`.
  - **Ciclo de vida**: Entrenador unificado DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard en L6 (`rl::`) sobre trayectorias 5D `[B, T, C, H, W]`.
- **`VideoGrpoConfig` y `VideoGrpoTrainer<P: PolicyBackend>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::video::video_grpo`)
  - **Campos y mecánica**: Opera nativamente sobre `SamplePayload::Video` (`VideoTrajectory`) con `temporal_smoothness_penalty: f64` (`0.1`), `flicker_penalty: f64` (`0.2`) y `early_chunk_weight: f32` (multiplicador `1.25` sobre la primera mitad de los bloques causales). Resta `video_temporal_consistency_loss` de las recompensas multieje brutas antes de la normalización de ventajas por grupo (`StandardGrpo` / `DrGrpo` / `Rloo`) y `ddpo_flow_grpo_loss`.
  - **Ciclo de vida**: Entrenador RL nativo de vídeo en L6 (`rl::`) con `WeightSyncPort` opcional.
- **`video_temporal_consistency_loss`** (`fn`, `synop-framework` :: `synop_framework::distill::losses::video_temporal_consistency_loss`)
  - **Fórmula**: Calcula $w_1 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - z_t\|_2^2 + w_2 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$ (penalización de salto de movimiento de primer orden + aceleración antiparpadeo de segundo orden) sobre `frame_latents: &[Vec<f32>]`.
  - **Ciclo de vida**: Regularizador de entrenamiento en L6 compartido por `VideoGrpoTrainer` y `SelfForcingVideoTrainer`.

---

## 4. Backbones de difusión de imagen y vídeo, difusión en bucle y atención espaciotemporal

### 4.1 Artículos de investigación fundamentales

25. **DiT** — William Peebles, Saining Xie (UC Berkeley / NYU), *"Scalable Diffusion Models with Transformers"*, ICCV 2023, [`arXiv:2212.09748`](https://arxiv.org/abs/2212.09748).
    - **Idea clave y matemáticas**: Sustituye los backbones convolucionales U-Net por Vision Transformers isotrópicos divididos en parches condicionados mediante **AdaLN-Zero**: una proyección inicializada a cero mapea $\operatorname{SiLU}(c) \mapsto (\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2) \in \mathbb{R}^{6D}$ modulando LayerNorm como $\operatorname{LN}(x) \odot (1 + \gamma) + \beta$ y las ramas residuales como $x + \alpha \odot f(\cdot)$, garantizando una inicialización exacta a la identidad (`y == x`).
26. **Stable Diffusion 3 (MMDiT)** — Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller et al. (Stability AI), *"Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"*, ICML 2024, [`arXiv:2403.03206`](https://arxiv.org/abs/2403.03206).
    - **Idea clave y matemáticas**: Introduce bloques de doble flujo **Multimodal Diffusion Transformer (MMDiT)** que mantienen pesos separados (AdaLN-Zero, proyecciones QKV, QK-RMSNorm, proyecciones de salida y FFN) para tokens latentes visuales $A \in \mathbb{R}^{B \times S_a \times D}$ y tokens de texto $B \in \mathbb{R}^{B \times S_b \times D}$ mientras concatenan $Q, K, V$ a lo largo del eje de secuencia ($S_a + S_b$) para atención bidireccional conjunta, emparejado con muestreo logit-normal de pasos temporales de Rectified Flow y planificadores con desplazamiento dependiente de la resolución.
27. **Wan 2.1 / Wan 2.2 MoE-DiT** — Wan Team (Alibaba Group), *"Wan: Open and Advanced Large-Scale Video Generative Models"*, 2025, [`arXiv:2503.20314`](https://arxiv.org/abs/2503.20314).
    - **Idea clave y matemáticas**: Empareja un VAE de vídeo 3D causal en el tiempo (relleno temporal estricto a la izquierda para cero fugas del futuro y decodificación por mosaicos en streaming) con un Flow DiT dividido en parches tipo *tubelet* 3D que utiliza RoPE factorizado 3D $(t, h, w)$ y Rectified Flow desplazado (`shift = 5.0`). Wan 2.2 extiende la arquitectura a eliminación de ruido Mixture-of-Experts de doble frontera (`boundary = 0.875`) especializando expertos de alto ruido frente a bajo ruido.
28. **Mobius (Latent Cycle Shift)** — Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao, *"Mobius: Text to Seamless Looping Video Generation via Latent Shift"*, 2025, [`arXiv:2502.20307`](https://arxiv.org/abs/2502.20307).
    - **Idea clave y matemáticas**: Elimina las costuras entre el inicio y el final en vídeos en bucle sin reentrenamiento aplicando un desplazamiento cíclico en el eje de fotogramas $f \mapsto (f + s_k) \bmod F$ al tensor latente de vídeo antes de cada paso de eliminación de ruido y el desplazamiento inverso exacto tras la predicción de velocidad.
29. **Radial Attention** — Muyang Li, Haocheng Xi, Song Han, Yujun Lin, Xingyang Li (MIT), *"Radial Attention: $\mathcal{O}(n\log n)$ Sparse Attention with Energy Decay for Long Video Generation"*, 2025, [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852).
    - **Idea clave y matemáticas**: Aprovecha el decaimiento espaciotemporal de la energía a través de la distancia temporal $\Delta t = |t_q - t_k|$ reduciendo logarítmicamente la banda de atención espacial permitida, $\operatorname{band}(\Delta t) = \max\!\big(1, \lfloor W_{\text{base}} / 2^{\lfloor\log_2(\Delta t + 1)\rfloor}\rfloor\big)$, bajando la complejidad de atención de $O(N^2)$ a $O(N \log N)$.
30. **Sparse VideoGen2 (SVG2)** — Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang et al. (UC Berkeley / MIT / Stanford / Tsinghua), *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*, 2025, [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875).
    - **Idea clave y matemáticas**: Agrupa los tokens clave mediante $k$-means para permutar tokens relacionados semánticamente en bloques contiguos, puntúa las consultas frente a los centroides de los clústeres para seleccionar los top-$k$ clústeres semánticos, calcula atención dispersa por bloques densificada y dispersa las salidas de vuelta al orden original de tokens.
31. **SageAttention2** — Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen (Tsinghua), *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*, ICML 2025, [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958).
    - **Idea clave y matemáticas**: Explota la invarianza por desplazamiento de softmax $\operatorname{softmax}(q (K - \bar{k})^\top) = \operatorname{softmax}(q K^\top)$ restando las medias de clave por canal $\bar{K}_c = \operatorname{mean}_t K_{t,c}$ antes de la cuantización por bloques de bajos bits, eliminando el grave error de cuantización por valores atípicos de canal en los logits de atención.

### 4.2 Objetos implementados de SynOP

- **`ConditionedDiTConfig` y `ConditionedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::diffusion_flow::dit`)
  - **Campos e invariantes**: `d_model`, `d_cond`, `n_heads`, `n_kv_heads`, `d_ff`, `cross_attn_kv_dim: Option<usize>`, `qk_norm`, `use_swiglu`, `mask_mode`, `pos_encoding`, `norm_eps`. `ada_ln_proj` se inicializa estrictamente a cero en la construcción para que el bloque comience como identidad exacta (`y == x`). Implementa `Module` y `PortModule` (`PORT_HIDDEN`/`PORT_LATENT`/`PORT_INPUT` + `PORT_COND`/`PORT_TIMESTEP` + `PORT_ENCODER_KV`/`PORT_MASK`/`PORT_POSITION_IDS` opcionales) con propagación completa de `ParamOverlay` (LoRA/Quant).
  - **Ciclo de vida**: Bloque fundamental DiT de entrenamiento y serving en L3.
- **`MMDiTConfig` y `MMDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::mmdit`)
  - **Campos e invariantes**: Flujos duales A (`ada_a`, `qkv_a`, `q_norm_a`/`k_norm_a` opcionales por dimensión de cabeza, `proj_a`, SwiGLU `mlp_{gate,up,down}_a`) y B (`*_b`), ambos inicializados con AdaLN-Zero. `forward` ejecuta `cat_dim` 100% residente en dispositivo sobre $S_a + S_b$ seguido de `sdpa` nativo en L1 y división inversa `slice_dim`. Requiere `d_model % n_heads == 0`.
  - **Ciclo de vida**: Bloque DiT multimodal de doble flujo en entrenamiento y serving de L3 para SD3, FLUX, AuraFlow y DiTs de audio y vídeo.
- **`CausalConv3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::CausalConv3d`)
  - **Campos e invariantes**: Envuelve `Conv3d` con `kernel_t` y `spatial_padding: [usize; 2]`. Antepone `kernel_t - 1` fotogramas cero estrictamente en el lado izquierdo (pasado) del eje temporal `dim = 2` mediante `cat_dim` residente en dispositivo antes de `conv3d`, garantizando cero fugas de fotogramas futuros en tensores 5D `[N, C, T, H, W]`.
  - **Ciclo de vida**: Capa codificadora/decodificadora de VAE de vídeo 3D causal en entrenamiento y serving de L3.
- **`ConvTranspose3d`** (`struct`, `synop-nn` :: `synop_nn::multimodal_gen::video3d::ConvTranspose3d`)
  - **Campos e invariantes**: `weight: [C_in, C_out, kD, kH, kW]`, `bias` opcional, `stride`, `padding`, `output_padding: [usize; 3]`. Calcula convolución transpuesta volumétrica sobre `[N, C_in, D, H, W]` con paralelismo de CPU por robo de trabajo (*work-stealing*).
  - **Ciclo de vida**: Capa decodificadora de VAE de vídeo 3D y sobremuestreo volumétrico en entrenamiento y serving de L3.
- **`PatchEmbed3d` y `Unpatchify3d`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::video3d`)
  - **Campos e invariantes**: `patch_size: [pt, ph, pw]` y proyección lineal `proj`. `PatchEmbed3d::forward` ejecuta `reshape` de rango 8 residente en dispositivo + `permute_nd(&[0, 2, 4, 6, 1, 3, 5, 7])` mapeando `[B, C, T, H, W]` en `(tokens: [B, gt*gh*gw, D], coords: Vec<[usize; 3]>)` emitiendo índices de malla `(t, h, w)` para M-RoPE 3D. `Unpatchify3d::forward` realiza la permutación inversa exacta de rango 8 `permute_nd(&[0, 4, 1, 5, 2, 6, 3, 7])` de vuelta a latentes de vídeo 5D.
  - **Ciclo de vida**: Códec *tubelet* de entrada/salida para DiT de vídeo en entrenamiento y serving de L3.
- **`AudioVisualSyncBlock`**, **`ConvTranspose1d`** y **`SnakeActivation`** (`struct`s, `synop-nn` :: `synop_nn::multimodal_gen::audio_av`)
  - **Campos e invariantes**: `AudioVisualSyncBlock` sincroniza vídeo `[B, T_v, D]` y audio `[B, T_a, D]` mediante atención cruzada residual bidireccional sesgada por un prior gaussiano de alineación temporal relativa $-\frac{(t_q - t_k)^2}{2\sigma^2}$ (`temporal_sigma.max(1e-3)`). `ConvTranspose1d` implementa convolución transpuesta 1D residente en dispositivo mediante `conv_transpose2d(H=1)` y `SnakeActivation` calcula $x + \frac{1}{\alpha}\sin^2(\alpha x)$ con `alpha` entrenable por canal.
  - **Ciclo de vida**: Primitivas de sincronización audiovisual y vocoder neuronal en entrenamiento y serving de L3 ubicadas en `multimodal_gen`.
- **`LoopedDiTConfig` y `LoopedDiTBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **Campos e invariantes**: Bloque DiT recurrente de pesos compartidos que usa `adaln_rmsnorm` fusionado de L1 con compuertas residuales acotadas por `tanh` (`gate_msa`, `gate_mlp`), **Self-Modulating Attention** (`sigmoid(self_mod_gate(h_mod1)) * attn_raw`) para evitar el colapso de características entre bucles, `zero_init_adaln`, FFN SwiGLU/GELU y `forward_looped` / `forward_looped_with_overlay` recopilando todos los $K$ estados ocultos intermedios de bucle cuando `collect_deep_supervision == true`.
  - **Ciclo de vida**: Entrenamiento en L3 (supervisión profunda a lo largo de $K$ bucles con pesos compartidos) y Serving (refinamiento iterativo eficiente en parámetros).
- **`DualLoopStateCarry`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::DualLoopStateCarry`)
  - **Campos e invariantes**: Mantiene `cur_norm`, `horiz_norm`, `vert_norm` (`RmsNorm`) y `horiz_gate_proj`, `vert_gate_proj` (`Linear(2D -> D)`). `carry_step` aplica interpolación sigmoide convexa $\text{acc} + \sigma(W[\operatorname{norm}(\text{acc}); \operatorname{norm}(\text{prev})])\odot(\text{prev} - \text{acc})$ de forma independiente a lo largo del eje horizontal de pasos de eliminación de ruido $t$ y del eje vertical de bucles de profundidad $k$, garantizando preservación exacta de puntos fijos y acotación estricta en la envolvente convexa.
  - **Ciclo de vida**: Puente de arrastre de estado en entrenamiento y serving de L3 para difusión en bucle doblemente iterativa enmascarada y continua.
- **`LatentCycleShiftSchedule`** (`struct`, `synop-nn` :: `synop_nn::looped_diffusion_mobius::LatentCycleShiftSchedule`)
  - **Campos e invariantes**: `num_frames: usize` (`> 0`), `stride: usize`. `step_shift_offset` calcula `(step_idx * stride) % num_frames` usando aritmética `u128` segura contra desbordamientos; `shift_frames` / `unshift_frames` invocan `roll(ctx, x, ±k, 1)` de L1 sobre latentes 4D `[B, F, S, D]` garantizando invertibilidad de ida y vuelta idéntica bit a bit `unshift(shift(x, k), k) == x`.
  - **Ciclo de vida**: Serving en L3 (e inferencia sin entrenamiento ni parámetros) invocado por `UniversalVideoGenEngine` cuando se configura `VideoGenRequest::cycle_shift_stride`.
- **`SharedMemoryFfnPool`**, **`MobiusBackwardResidual`**, **`MobiusAttentionReasoner`**, **`MobiusDecoupledConfig`**, **`MobiusReasoningOutput`** y **`MobiusDecoupledBlock`** (`struct`s, `synop-nn` :: `synop_nn::looped_diffusion_mobius`)
  - **Campos e invariantes**: Arquitectura desacoplada de conocimiento y razonamiento ubicada junto a las primitivas de difusión en bucle. `SharedMemoryFfnPool` mantiene UN ÚNICO `SwiGluExpertBank` compartible mediante `Arc` (`num_experts`, `1 <= top_k <= num_experts`) enrutado vía `moe_topk_permute_fwd` / `moe_unpermute_combine_fwd` con cero duplicación de parámetros entre bloques. `MobiusBackwardResidual` mantiene un banco portador rotativo profundo más ancla superficial (`capacity >= 1`, fijando la ranura `0` cuando `capacity >= 2`) ejecutando atención suave direccionada por contenido y fusión residual regresiva con compuerta $h + \sigma(W_g[h; c_{\text{mix}}])\odot W_p(c_{\text{mix}})$. `MobiusDecoupledBlock` ejecuta `M = num_reasoners` etapas independientes `MobiusAttentionReasoner` consultando el único `SharedMemoryFfnPool` a lo largo de `num_loops >= 1` ciclos y devuelve `MobiusReasoningOutput`.
  - **Ciclo de vida**: Primitivas desacopladas de razonamiento y memoria en entrenamiento y serving de L3 emparejadas con la fijación CUDA L2 en L0.
- **`radial_spatiotemporal_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::radial_spatiotemporal_attn`)
  - **Firma e invariantes**: Despacha sobre `NativeCuda`, `NativeCpu` y `HostBridged` en `Q` denso F32 `[B, H, N, D]` y `K, V` `[B, H_kv, N, D]` (`H % H_kv == 0`, `frames * spatial_tokens == N`). Aplica $\operatorname{band}(\Delta t) = \max(1, \text{base\_band\_width} \gg \lfloor\log_2(\Delta t + 1)\rfloor)$ y enmascaramiento opcional `causal_temporal`, devolviendo `(out, active_density)`.
  - **Ciclo de vida**: Kernel de cómputo en L1 para entrenamiento y serving de autoatención en DiT de vídeo largo.
- **`svg2_semantic_block_sparse_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::svg2_semantic_block_sparse_attn`)
  - **Firma e invariantes**: Valida `1 <= top_k_clusters <= num_clusters <= N`; ejecuta $k$-means de Lloyd con inicialización determinista por pasos (`kmeans_iters`), permuta `K`/`V` en bloques de clústeres, enruta cada consulta a `top_k_clusters` más su propio clúster (garantizando masa softmax estrictamente positiva) y dispersa las salidas de vuelta. Coincide exactamente con SDPA denso cuando `top_k_clusters == num_clusters`.
  - **Ciclo de vida**: Kernel de cómputo en L1 para serving y entrenamiento de contexto largo.
- **`sage_smooth_quant_attn`** (`fn`, `synop-compute` :: `synop_compute::multimodal_frontier_ops::sage_smooth_quant_attn`)
  - **Firma e invariantes**: Valida `block_size >= 1` y `H % H_kv == 0`; resta la media de clave por canal $\bar{K}_c$, cuantiza `Q` y $K_{\text{smooth}}$ por bloques de `block_size` a INT8 simétrico (`[-127, 127]`) y calcula softmax en línea estabilizado con acumulación de valores en FP32 sobre CPU y CUDA NVRTC.
  - **Ciclo de vida**: Kernel de atención cuantizada en L1 para serving de alto rendimiento.
- **`ImageGenArchFamily`**, **`ImageGenCatalogEntry`**, **`ImageGenConfig`**, **`ImageGenRequest`**, **`ImageGenTelemetry`**, **`ImageGenOutput`**, **`ImageVae2d`** y **`UniversalImageGenEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::image_gen`, con auxiliares de catálogo `supported_image_gen_models`, `normalize_image_gen_model_type`, `lookup_image_gen_model`, `rgb_tensor_to_ppm_bytes`)
  - **Cobertura arquitectónica**: Cataloga 11 modelos distribuidos en 4 variantes de `ImageGenArchFamily`: `MmDiTFlow` (`flux`, `sd3`, `auraflow`, `qwen_image`), `CrossAttnDiT` (`dit`, `pixart`, `lumina`, `hunyuan_dit`), `LatentUNet` (`sdxl`, `sd15`) y `LoopedDiTFlow` (`looped_dit`, conectado directamente a `LoopedDiTBlock` + `FlowMapConditioner` en L3). Incluye `ImageVae2d` compatible con AutoencoderKL, canonicalización de dialectos Diffusers + FLUX BFL/ComfyUI (`from_hf_dir`, `from_hf_dir_with_lora`), `with_transport_formulation`, `with_step_cache_policy` (`DiffusionStepCacheRuntime`) y `forward_looped_deep_supervision`.
  - **Ciclo de vida**: Motor de inferencia pura en el paquete externo `SynOP-Serve` (estrictamente fuera de los crates del núcleo según `INV-5`).
- **`VideoGenArchFamily`**, **`VideoGenCatalogEntry`**, **`VideoGenConfig`**, **`VideoAttentionBackend`**, **`VideoGenRequest`**, **`I2vConditioning`**, **`VideoGenTelemetry`**, **`VideoGenOutput`**, **`CausalVideoVae3d`**, **`UniversalVideoGenEngine`** y **`RollingVideoStreamSession`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::video_gen`, con `supported_video_gen_models`, `normalize_video_gen_model_type`, `lookup_video_gen_model`)
  - **Cobertura arquitectónica**: Cataloga 13 arquitecturas de vídeo en 3 variantes de `VideoGenArchFamily`: `SpatioTemporalFlowDiT` (`wan`, `wan2_2`, `wan2_2_moe`, `framepack`, `causvid`, `self_forcing`, `hunyuan_video`, `ltx_video`, `mochi`, `cosmos_predict`), `ExpertAdaptiveVideoDiT` (`cogvideox`, `opensora`) e `ImageToVideoUNet3D` (`svd`). Expone backends seleccionables `VideoAttentionBackend::{DenseFlash, RadialSpatiotemporal, Svg2SemanticSparse, SageSmoothInt8}`, `CausalVideoVae3d` con mosaicos temporales en streaming (`temporal_tile_frames`), TeaCache/TaylorSeer mediante `DiffusionStepCacheRuntime`, `cycle_shift_stride` de Mobius y `RollingVideoStreamSession` respaldado por `RollingVideoKvCache` en L5.
  - **Ciclo de vida**: Motor de inferencia pura en el paquete externo `SynOP-Serve` (`generate_video`, `generate_i2v`, `generate_streaming_rolling_video`).

---

## 5. Generación causal autorregresiva de vídeo y empaquetado de contexto de largo horizonte

### 5.1 Artículos de investigación fundamentales

32. **Diffusion Forcing** — Boyuan Chen, Diego Marti Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann (MIT), *"Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion"*, NeurIPS 2024, [`arXiv:2407.01392`](https://arxiv.org/abs/2407.01392).
    - **Idea clave y matemáticas**: Unifica la predicción autorregresiva del siguiente token y la difusión de secuencia completa asignando un nivel de ruido continuo independiente $t_f \in [0, 1]$ a cada fotograma $f$ de una secuencia $x_{1:T}$. En inferencia, los fotogramas de contexto pasados permanecen fijados en un nivel bajo de ruido $t_{\text{ctx}}$ mientras el o los fotogramas recién generados se limpian de $t = 1 \to 0$, permitiendo despliegues de horizonte variable y estabilización causal.
33. **CausVid** — Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang (MIT / Adobe), *"From Slow Bidirectional to Fast Autoregressive Video Diffusion Models"*, CVPR 2025, [`arXiv:2412.07772`](https://arxiv.org/abs/2412.07772).
    - **Idea clave y matemáticas**: Destila un docente lento de difusión de vídeo bidireccional en un estudiante autorregresivo causal rápido de pocos pasos con caché KV haciendo coincidir los scores causales por fotograma del estudiante con el score del docente bidireccional (y desplazamiento opcional en línea del crítico de score falso DMD).
34. **Vid2World** — Siqiao Huang et al., *"Vid2World: Crafting Video Diffusion Models to Interactive World Models"*, 2025, [`arXiv:2505.14357`](https://arxiv.org/abs/2505.14357).
    - **Idea clave y matemáticas**: Convierte modelos de difusión de vídeo no causales preentrenados en modelos de mundo interactivos condicionados por acciones mediante causalización y **guía causal de acciones** que empareja el desplazamiento de score inducido por la acción en el estudiante $(s_{\text{student}} - s_{\text{student},\varnothing})$ con el delta de acción escalado del docente $\gamma_a (s_{\text{teacher}} - s_{\text{teacher},\varnothing})$.
35. **Self-Forcing** — Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman (Adobe / UT Austin), *"Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"*, NeurIPS 2025, [`arXiv:2506.08009`](https://arxiv.org/abs/2506.08009).
    - **Idea clave y matemáticas**: Elimina el sesgo de exposición entre entrenamiento y prueba en la difusión de vídeo autorregresiva desplegando bloques causales durante el entrenamiento condicionados en los **propios bloques generados previamente por el estudiante** (en lugar de fotogramas reales con *teacher forcing*), aplicando ajuste holístico de distribuciones DMD y regularización de continuidad de costuras entre bloques sobre la trayectoria autodesplegada.
36. **FramePack** — Lvmin Zhang, Shengqu Cai, Muyang Li, Gordon Wetzstein, Maneesh Agrawala (Stanford), *"Packing Input Frame Context in Next-Frame Prediction Models for Video Generation"*, 2025, [`arXiv:2504.12626`](https://arxiv.org/abs/2504.12626).
    - **Idea clave y matemáticas**: Acota la longitud de contexto del transformer a $O(1)$ independientemente de la duración del vídeo preservando los fotogramas ancla (*sink*) y la ventana reciente más nueva a resolución $1\times$, mientras comprime progresivamente los fotogramas intermedios más antiguos del historial mediante niveles geométricos de pooling multipaso ($s \in [2, 4, 8, \dots]$) de modo que el total de tokens activos nunca supere un presupuesto estricto de memoria.

### 5.2 Objetos implementados de SynOP

- **`FramePackConfig`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackConfig`)
  - **Campos e invariantes**: `num_sink_frames`, `recent_window_frames`, `compression_strides: Vec<usize>` (cada entrada `>= 2`), `max_total_context_tokens` (`> 0`), `tokens_per_frame` (`> 0`). `validate()` impone satisfacibilidad comprobada contra desbordamientos `max_total_context_tokens >= (num_sink_frames + recent_window_frames).max(1) * tokens_per_frame`; `tokens_at_level(level)` calcula `tokens_per_frame.div_ceil(stride).max(1)` para `level >= 1`.
  - **Ciclo de vida**: Configuración de serving pura en L5 (`INV-5`).
- **`VideoFrameSlot` y `RollingVideoContextStats`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Campos**: `VideoFrameSlot` rastrea `frame_idx`, el nivel de ruido `noise_level_t` ($\ge 0$) por fotograma de Diffusion Forcing, `compression_level` (`0` = 1x sin comprimir, `1..=L` = nivel agrupado), `token_count` y `features: Vec<f32>` agrupadas. `RollingVideoContextStats` reporta `total_frames_seen`, `active_frames_stored`, `active_context_tokens`, `compression_ratio` y `mean_active_noise_t`.
  - **Ciclo de vida**: Ranura KV por fotograma y telemetría de contexto en serving de L5.
- **`FramePackContextCompressor`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackContextCompressor`)
  - **Métodos y mecánica**: `compress_frame` ejecuta pooling promedio determinista acumulado en `f64` sobre filas `[tokens_per_frame, feat_dim]` (o bloques contiguos de características) con paso `compression_strides[level - 1]`. `pack_middle_frames` asigna el presupuesto restante de tokens intermedios a través de niveles de pooling de más fino a más grueso desde los más recientes hasta los más antiguos, y luego restaura el orden cronológico.
  - **Ciclo de vida**: Compresor jerárquico de KV de vídeo en serving de L5.
- **`RollingVideoKvCache`** (`struct`, `synop-serve` :: `synop_serve::exec::multimodal_runtime::RollingVideoKvCache`)
  - **Métodos e invariantes**: Mantiene `sink_history` fijado, `non_sink_history` y `active_slots` cronológicos acotados. `push_frame` impone `frame_idx` estrictamente creciente, `noise_level_t >= 0` finito y trabajo de reconstrucción $O(1)$ acotado por `max_total_context_tokens` incluso tras $10{,}000+$ fotogramas. `update_frame_noise` actualiza in situ el nivel de ruido de Diffusion Forcing $t_f$ de un fotograma existente a medida que se elimina su ruido. `rewind_to_frame(frame_idx)` trunca atómicamente el historial de vuelta a `frame_idx` para ramificación y reversión exactas en modelos de mundo interactivos.
  - **Ciclo de vida**: Runtime de serving puro en L5 incrustado tanto en `UniversalVideoGenEngine` (`RollingVideoStreamSession`) como en `UniversalWorldModelEngine`.
- **`CausVidConfig`**, **`ActionGuidanceScores`**, **`CausVidStepOutput`**, **`causvid_world_distill_step`** y **`CausVidWorldDistillTrainer`** (`struct`s + `fn`, `synop-framework` :: `synop_framework::distill::causvid`)
  - **Campos y fórmulas**: `CausVidConfig` contiene `score_matching_weight` (`1.0`), `dmd_weight` (`0.5`), `normalize_dmd` (`true`), `action_guidance_weight` (`0.25`), `action_guidance_scale` (`1.0`) y el decaimiento geométrico `frame_weight_decay` (`1.0`, estrictamente `> 0`). `causvid_world_distill_step` calcula pesos normalizados por fotograma $w_f$, desplazamiento opcional DMD $s_{\text{eff}} = s_{\text{teacher}} - \lambda_{\text{dmd}}(s_{\text{fake}} - s_{\text{teacher}}) / \text{norm}_f$, pérdida opcional de consistencia de guía de acciones de Vid2World $\frac{1}{D}\|(s_{\text{stud}} - s_{\text{stud},\varnothing}) - \gamma_a(s_{\text{teach}} - s_{\text{teach},\varnothing})\|_2^2$ y gradientes analíticos exactos `d_student_score` y `d_student_uncond_score`. `CausVidWorldDistillTrainer::step_world_distill` rastrea fotogramas acumulados y pérdidas acumuladas con callbacks.
  - **Ciclo de vida**: Destilador de bidireccional a causal para vídeo y modelos de mundo interactivos de entrenamiento en L6 (`distill::`).
- **`SelfForcingVideoItem`**, **`SelfForcingConfig`** y **`SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`** (`struct`s, `synop-framework` :: `synop_framework::distill::self_forcing`)
  - **Campos y mecánica**: `SelfForcingVideoItem` suministra `chunk_noises`, `chunk_diff_noises`, `chunk_timesteps` independientes de Diffusion Forcing por bloque y `prompt_conditioning` compartido. `SelfForcingConfig` añade `boundary_continuity_weight` (`0.1`) y `grad_horizon_chunks` opcional (truncamiento de gradientes a los últimos $H$ bloques para horizontes largos). `SelfForcingVideoTrainer::train_step` despliega autorregresivamente el bloque $k$ condicionado en el bloque anterior $k - 1$ generado por el propio estudiante, actualiza el crítico en línea de score falso sobre los bloques autodesplegados, calcula los gradientes causales de score-matching DMD más los gradientes de continuidad de costura entre bloques $\frac{2 w_b}{D}(c_k - c_{k-1})$, enmascara los bloques iniciales fuera de `grad_horizon_chunks`, actualiza `GeneratorBackend` y dispara opcionalmente `WeightSyncPort`.
  - **Ciclo de vida**: Destilador causal autorregresivo de vídeo de entrenamiento en L6 (`distill::`).

---

## 6. Eficiencia multimodal visión-lenguaje: InternVL3.5 e InternVideo2.5/3

### 6.1 Artículos de investigación fundamentales

37. **InternVL3.5** — Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui et al. (Shanghai AI Lab / OpenGVLab), *"InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency"*, 2025, [`arXiv:2508.18265`](https://arxiv.org/abs/2508.18265).
    - **Idea clave y matemáticas**: Introduce tres pilares ortogonales de eficiencia y razonamiento:
      1. **Visual Resolution Router (ViR)**: Divide las mallas de parches ViT 2D en grupos espaciales $s \times s$ ($2 \times 2$ por defecto), puntúa la complejidad de los parches mediante una compuerta lineal entrenada combinada con la varianza espacial local, preserva la fracción superior $\rho$ (`high_res_ratio`) de grupos complejos a resolución completa $1\times$ ($s^2$ tokens) y fusiona los grupos de fondo suaves en 1 token promediado cada uno.
      2. **Decoupled Vision-Language Deployment (DvD)**: Separa la codificación ViT asíncrona de las colas de prefill/decode del LLM mediante deduplicación por hash de contenido (`modality_hash`) y empaquetado de lotes por presupuesto de tokens para evitar bloqueos de cabecera (*head-of-line stalls*).
      3. **Cascade RL**: Encadena la **Etapa 1 de optimización offline de preferencias** (DPO/MPO) con la **Etapa 2 de RL en línea relativo a grupo** (GRPO) bajo un presupuesto KL acumulado compartido con traspaso calibrado de penalización KL.
38. **InternVideo2.5** — Yi Wang, Xinhao Li, Ziang Yan, Yinan He, Jiashuo Yu et al. (Shanghai AI Lab / OpenGVLab), *"InternVideo2.5: Empowering Video MLLMs with Long and Rich Context Modeling"*, 2025, [`arXiv:2501.12386`](https://arxiv.org/abs/2501.12386).
    - **Idea clave y matemáticas**: Introduce **Hierarchical Token Compression (HiCo)** para MLLMs de vídeo de contexto largo, preservando fotogramas clave periódicos a granularidad espacial fina (`keyframe_spatial_stride`) mientras agrupa segmentos entre fotogramas clave a lo largo de las dimensiones temporal (`temporal_stride`) y espacial (`spatial_stride`), etiquetando cada nivel con embeddings de nivel entrenables antes de una proyección residual con RMSNorm.

### 6.2 Objetos implementados de SynOP

- **`VisualRoutingOutput` y `VisualResolutionRouter`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **Campos e invariantes**: `d_model` (`> 0`), `merge_stride` (`>= 2`, por defecto `2`), `high_res_ratio` (`in [0.0, 1.0]`), `variance_weight` (`>= 0.0`, por defecto `1.0`), `router_gate: Linear(d_model -> 1)`. `forward_route` acepta mallas densas de parches F32 4D `[B, H, W, D]` (replicando bordes no divisibles), calcula media y varianza espacial en `f64` por grupo, puntúa cada grupo como `gate_logits[g] + variance_weight * group_vars[g]`, selecciona los top-`k_high` grupos de forma determinista (desempatando por índice de grupo), emite `[B, S_routed, D]` en orden espacial y reporta `VisualRoutingOutput { tokens, group_high_res_flags, raw_token_count, routed_token_count, compression_ratio }`. Implementa `Module`.
  - **Ciclo de vida**: Entrenamiento en L3 (`router_gate` entrenable) y Serving (conectado en `UniversalMllmEngine::encode_image_with_vir`).
- **`HiCoCompressionStats` y `HierarchicalVideoCompressor`** (`struct`s, `synop-vision` :: `synop_vision::multimodal_routers`)
  - **Campos e invariantes**: `d_model`, `temporal_keyframe_stride`, `keyframe_spatial_stride` (por defecto `1`), `temporal_stride`, `spatial_stride` (todos `>= 1`), `keyframe_tier_emb` y `context_tier_emb` entrenables (`[d_model]`), `out_norm: RmsNorm`, `out_proj: Linear`. `forward_compress` procesa mallas de vídeo 5D `[B, T, H, W, D]` cronológicamente a través de fotogramas clave (`t % temporal_keyframe_stride == 0`) y segmentos de intervalos de contexto, aplica pooling promedio espaciotemporal en `f64` + embedding de nivel + residual `out_proj(out_norm(x))` y devuelve `(DenseTensor [B, S_compressed, D], HiCoCompressionStats)`. Implementa `Module`.
  - **Ciclo de vida**: Entrenamiento y serving en L3 (conectado en `UniversalMllmEngine::encode_video_with_hico`).
- **`VisionEncodeTicket`**, **`DvDTelemetry`** y **`DecoupledVisionPrefillPipeline`** (`struct`s, `synop-serve` :: `synop_serve::exec::multimodal_runtime`)
  - **Campos e invariantes**: `VisionEncodeTicket` encapsula `req_id`, `modality_hash`, `raw_patch_count` (`> 0`), `routed_token_count` (`> 0`), `resolution_compression_ratio` y `embeddings` finitos no vacíos. `DecoupledVisionPrefillPipeline` mantiene una `vision_cache` acotada con desalojo FIFO (`DEFAULT_CACHE_CAPACITY = 1024`) indexada por `modality_hash` y una `ready_queue` asíncrona. `submit_cached_for_request` omite completamente la ejecución de ViT en acierto de caché; `submit_vision_encoded` deduplica y almacena en caché codificaciones únicas; `pop_ready_for_prefill(max_tokens_budget)` empaqueta tickets compatibles en orden FIFO mientras difiere los tickets de cabecera sobredimensionados para evitar bloqueo de cabecera (*head-of-line blocking*); `telemetry()` devuelve `DvDTelemetry`.
  - **Ciclo de vida**: Runtime puro de serving en L5 (`INV-5`).
- **`CascadeRlStage`**, **`CascadeTransitionPolicy`**, **`CascadeRlConfig`**, **`CascadeKlHandoff`**, **`CascadeOfflineStepOutput`**, **`CascadeOnlineStepOutput`**, **`CascadeRlTelemetry`** y **`CascadeRlOrchestrator`** (`enum`s + `struct`s, `synop-framework` :: `synop_framework::rl::trainers::llm::cascade_rl`)
  - **Campos e invariantes**: `CascadeRlStage::{OfflinePreference, OnlineGrpo}` y `CascadeTransitionPolicy::{Either, Both}`. `CascadeRlConfig` impone `dpo_beta > 0`, `min_offline_steps >= 1`, `total_kl_budget > 0` (`1.0`), `offline_kl_budget_fraction in (0, 1)` (`0.4`), `0 <= online_kl_beta_initial <= online_kl_beta_max` (`0.04..0.5`), `clip_low in (0, 1)` (`0.2`), `clip_high > 0` (`0.28`), `kl_estimator: KlEstimator` (`K3`) y `use_dr_grpo`. `step_offline_preference` invoca `alignment::losses::dpo_loss`, rastrea el gasto KL de la Etapa 1 y, al cumplirse los criterios de pasos, margen o tope KL offline, emite un recibo `CascadeKlHandoff` que calibra `initial_online_kl_beta`. `step_online_grpo` ejecuta `rl::losses::grpo_loss_masked` con ajuste adaptativo más estricto de KL beta cuando el presupuesto restante cae por debajo del 50% del presupuesto en línea asignado.
  - **Ciclo de vida**: Orquestador multietapa de preferencias a RL en entrenamiento de L6 (`rl::`) que enlaza limpiamente `alignment::` y `rl::`.
- **`MllmArchFamily`**, **`VisionTowerKind`**, **`MmProjectorKind`**, **`AudioTowerKind`**, **`MllmCatalogEntry`**, **`MllmConfig`**, **`VisionTower`**, **`MmProjector`**, **`AudioTower`**, **`VirEncodedVisionOutput`**, **`HiCoEncodedVideoOutput`**, **`DvdSubmissionReceipt`**, **`DvdPrefillResult`** y **`UniversalMllmEngine`** (`enum`s + `struct`s, `SynOP-Serve` :: `modalities::mllm`, con `compute_image_modality_hash`, `merge_multimodal_embeddings`, `build_multimodal_radix_key`)
  - **Cobertura arquitectónica**: Sirve 20 arquitecturas MLLM de HuggingFace en `DynamicRotaryVlm` (`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `qwen3_5`, `pixtral`, `kimi_vl`), `SigLipVlm` (`paligemma`, `gemma3_mm`, `idefics3`, `smolvlm`, `llava_next`, `minicpm_v`), `ClipVlm` (`llava`, `internvl`, `internvl3_5`, `internvideo3`, `molmo`) y `OmniMultimodal` (`phi4_multimodal`, `qwen2_5_omni`, `qwen3_omni`). Inicializa automáticamente `VisualResolutionRouter` y `HierarchicalVideoCompressor` de L3 para `internvl3_5` / `internvideo3` y conecta resúmenes `ModalityHash` BLAKE2b-256 RFC 7693 con `DecoupledVisionPrefillPipeline` de L5 (`submit_image_dvd`, `submit_video_dvd`, `run_dvd_prefill_batch`) y fusión `RadixEdgeKey` con caché de prefijos sobre `UniversalLlmEngine`.
  - **Ciclo de vida**: Motor de inferencia pura en el paquete externo `SynOP-Serve`.

---

## 7. Modelos de mundo interactivos y dinámica en el espacio de representaciones

### 7.1 Artículos de investigación fundamentales

39. **V-JEPA 2 / V-JEPA 2-AC** — Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes et al. (Meta FAIR), *"V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"*, 2025, [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985).
    - **Idea clave y matemáticas**: Preentrena una arquitectura predictiva de embeddings conjuntos (*Joint-Embedding Predictive Architecture*) sobre vídeo a gran escala en el espacio de representaciones (evitando la reconstrucción en espacio de píxeles) y postentrena un predictor espaciotemporal con 3D-RoPE condicionado por acciones (**V-JEPA 2-AC**) que predice estados latentes futuros $\hat{z}_{t+1:t+H} = P_\phi(z_t, a_{t:t+H-1})$. Habilita Control Predictivo por Modelo (MPC) condicionado por objetivo *zero-shot* puntuando secuencias candidatas de acciones en lazo abierto mediante la energía L1 latente terminal:
      $$E(a_{0:H-1}) = \frac{1}{N}\big\|\hat{z}_{t+H}(a_{0:H-1}) - z_{\text{goal}}\big\|_1.$$
40. **DreamerV3** — Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap (Google DeepMind / University of Toronto), *"Mastering Diverse Domains through World Models"*, Nature 2025, [`arXiv:2301.04104`](https://arxiv.org/abs/2301.04104).
    - **Idea clave y matemáticas**: Aprende un Modelo Recurrente de Espacio de Estados (RSSM) con estado recurrente determinista, latentes estocásticos categóricos *unimix* (piso de mezcla uniforme del 1% que evita el colapso de probabilidad cero), pérdida de dinámica KL balanceada con *free-bits* $\max(b_{\text{free}}, \operatorname{KL}(q \| p))$ y predictores symlog de recompensa/valor. Entrena actor-crítico puramente en imaginación latente sobre el horizonte $H$ usando retornos $\lambda$:
      $$R_t^\lambda = r_t + \gamma c_t \Big((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big).$$
41. **Cosmos World Foundation Model** — Niket Agarwal, Arslan Ali et al. (NVIDIA), *"Cosmos World Foundation Model Platform for Physical AI"*, 2025, [`arXiv:2501.03575`](https://arxiv.org/abs/2501.03575).
    - **Idea clave y matemáticas**: Combina tokenizadores visuales 3D causales con DiTs espaciotemporales Diffusion-Forcing / Rectified-Flow condicionados en acciones de ego/robot y prompts para la simulación futura de mundos de IA física.
42. **DIAMOND** — Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, François Fleuret (University of Geneva / Edinburgh / Microsoft), *"Diffusion for World Modeling: Visual Details Matter in Atari"*, NeurIPS 2024, [`arXiv:2405.12399`](https://arxiv.org/abs/2405.12399).
    - **Idea clave y matemáticas**: Demuestra que los modelos de mundo de difusión continua condicionados en observaciones pasadas y acciones preservan detalles visuales finos cruciales para la interacción de largo horizonte y el entrenamiento de políticas de RL.
43. **Genie** — Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi et al. (Google DeepMind), *"Genie: Generative Interactive Environments"*, ICML 2024, [`arXiv:2402.15391`](https://arxiv.org/abs/2402.15391).
    - **Idea clave y matemáticas**: Empareja un tokenizador de vídeo discreto espaciotemporal (VQ/FSQ), un Modelo de Acciones Latentes (LAM) no supervisado que cuantiza las transiciones entre fotogramas en acciones latentes discretas y un transformer de dinámica autorregresivo que genera despliegues interactivos jugables.
44. **IRIS** — Vincent Micheli, Eloi Alonso, François Fleuret (University of Geneva), *"Transformers are Sample-Efficient World Models"*, ICLR 2023, [`arXiv:2209.00588`](https://arxiv.org/abs/2209.00588).
    - **Idea clave y matemáticas**: Modela entornos interactivos como secuencias autorregresivas de tokens discretos codificando cada fotograma con un VQ-VAE y prediciendo los tokens de fotogramas subsiguientes, las recompensas y las terminaciones de episodio mediante un Transformer causal.

### 7.2 Objetos implementados de SynOP

- **`ActionConditionedDynamicsConfig` y `ActionConditionedDynamics`** (`struct`s, `synop-nn` :: `synop_nn::world_physical`)
  - **Campos e invariantes**: `d_latent`, `d_action`, `d_cond`, `n_heads`, `d_ff` (todos `> 0`), `with_reward_head: bool`, `norm_eps`. Codifica acciones continuas (`[B, d_action]` o `[B, H, d_action]` promediadas sobre horizonte) a través de `action_in -> SiLU -> action_out`, fusiona `extra_cond`/`timestep` opcionales, modula tokens latentes 3D `[B, S, d_latent]` mediante un `ConditionedDiTBlock` AdaLN-Zero y predice opcionalmente una recompensa escalar mediante `reward_head` sobre el promedio agrupado. Implementa `Module`, `PortModule` (`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, `PORT_REWARD` opcional) y `ParamOverlay`.
  - **Ciclo de vida**: Bloque de transición latente de mundo agnóstico al modelo en entrenamiento y serving de L3.
- **`ActionHeadMode`**, **`ActionSafetyConfig`** y **`ContinuousActionHead`** (`enum`, `struct`, `struct`, `synop-nn` :: `synop_nn::world_physical`)
  - **Campos e invariantes**: `ActionHeadMode::{DirectRegression, FlowVelocity}`. `ActionSafetyConfig` impone precisión FP32/FP64 de `GATE-07` (rechazando salidas de actuador en FP16/BF16/INT8), `enforce_finite` (rechazo de `NaN`/`Inf`), recorte opcional de velocidad de cambio (*slew-rate*) por grado de libertad `max_delta_per_step` relativo a `prev_proprio` (`PORT_PROPRIO`) y a lo largo de los pasos de horizonte $h = 0 \dots H - 1$, y acotación estricta del espacio de trabajo `[min_bounds, max_bounds]` mediante `enforce_on_chunk`. `ContinuousActionHead::denoise_action_chunk` ejecuta integración determinista Rectified Flow / Diffusion con `Philox4x32` de L0 mediante `NoiseFlowScheduler` antes de la acotación final de seguridad. Implementa `Module` y `PortModule`.
  - **Ciclo de vida**: Cabezal de control continuo en entrenamiento y serving de L3 que conecta modelos de mundo y políticas VLA.
- **`Vjepa3dPredictorBlock`** (`struct`, `synop-vision` :: `synop_vision::multimodal_routers::Vjepa3dPredictorBlock`)
  - **Campos e invariantes**: `d_model`, `action_dim`, `num_heads`, `d_ff` (`d_model % num_heads == 0`, `head_dim` par para 3D-RoPE), `rope_theta` (`10_000.0`, `> 0`), `causal: bool` (`true`), condicionamiento difundido `action_proj -> SiLU -> action_gate`, Pre-RMSNorm + Q/K/V/O + `partial_mrope` 3D $(T, H, W)$ RoPE de L1 + `sdpa` + FFN SwiGLU. Expone `forward_predict`, `forward_predict_at_step`, `forward_predict_with_overlay`, `rollout_latent_plan` autorregresivo multipaso (`[B, H_plan, action_dim] -> Vec<DenseTensor>`) y `mpc_goal_l1_energy` que calcula la distancia L1 latente media exacta hacia `goal_latent`. Implementa `Module` y `PortModule`.
  - **Ciclo de vida**: Predictor en espacio de representaciones de entrenamiento y serving en L3 incrustado en `UniversalWorldModelEngine`.
- **`DreamerConfig` y `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`** (`struct`s, `synop-framework` :: `synop_framework::rl::trainers::world::dreamer`)
  - **Campos y mecánica**: `DreamerConfig` configura `train: TrainConfig`, `world_model_lr` (`3e-4`), `batch_size` (`16`), `learning_starts` (`16`), `imagination_horizon` (`8`), `gamma` (`0.99`), `lambda` (`0.95`). `DreamerTrainer::train_step` (1) recopila transiciones reales de `Env` en `ReplayBuffer`; (2) actualiza los cabezales de dinámica/reconstrucción/recompensa/continuación del modelo de mundo una vez que `replay.len() >= learning_starts.max(batch_size)`; (3) imagina trayectorias latentes mediante `world.imagine_rollouts`; (4) calcula `dreamer_lambda_returns` y ventajas `r - v`; y (5) actualiza actor-crítico puramente en imaginación mientras registra `dreamer/{total_loss,world_model_loss,dynamics_kl,actor_loss,critic_loss,real_step_reward,env_steps}`.
  - **Ciclo de vida**: Entrenador de RL basado en modelos de mundo en L6 (`rl::`).
- **`dreamer_lambda_returns` y `world_dynamics_kl_loss`** (`fn`s, `synop-framework` :: `synop_framework::rl::losses::multimodal_world`)
  - **Fórmulas e invariantes**: `dreamer_lambda_returns` realiza recursión regresiva $R_t^\lambda = r_t + \gamma \cdot \operatorname{clamp}(c_t, 0, 1)\cdot ((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda)$ en `f64` con validación completa de finitud. `world_dynamics_kl_loss` evalúa la KL categórica acotada inferiormente por *free-bits* $\max(\text{free\_bits}, \sum_i e^{\ell_{\text{post},i}}(\ell_{\text{post},i} - \ell_{\text{prior},i}))$.
  - **Ciclo de vida**: Primitivas de pérdida y retorno de entrenamiento en L6 para modelos de mundo DreamerV3/Dyna.
- **`WorldModelArchFamily`**, **`WorldModelCatalogEntry`**, **`WorldModelConfig`** y **`UniversalWorldModelEngine`** (`enum` + `struct`s, `SynOP-Serve` :: `modalities::world_model`, con `supported_world_models`, `lookup_world_model_entry`)
  - **Cobertura arquitectónica**: Sirve 11 arquitecturas de Modelos de Mundo y Acción (*World Action Models*) en 3 variantes de `WorldModelArchFamily`:
    1. `DiffusionForcingWorld` (`cosmos_world`, `diamond`, `oasis`, `gaia`, `framepack`, `causvid`, `self_forcing`) sobre `ComposableKvCache` + `RollingVideoKvCache` opcional de L5.
    2. `AutoregressiveTokenWorld` (`genie2`, `iris`) combinando libros de códigos `fsq_quantize` / `rvq_quantize` de L1 con ramificación exacta en árbol mediante `fork_sequence`.
    3. `LatentDynamicsPredictor` (`vjepa2_ac`, `dreamerv3`) respaldado por `RecurrentStatePool` $O(1)$ (`causal_conv1d_silu` + `gated_deltanet_recurrence`) y `Vjepa3dPredictorBlock` opcional de L3.
  - **Capacidades de runtime**: Impone `ActionSafetyBounds` de L4 en cada `step_world`; rastrea `WorldLatentSlot` por sesión; soporta `fork_world_session` Copy-on-Write en $O(1)$/D2D, `snapshot_world_session`, `restore_world_session`, `rewind_world_rolling_kv`, `vjepa3d_zero_shot_goal_mpc` y planificadores de árbol/MPC sin fugas (`plan_best_action_sequence`, `plan_best_flat_action_chunks`, `plan_cem_action_sequence`).
  - **Ciclo de vida**: Motor interactivo de simulación y planificación en el paquete externo `SynOP-Serve`.

---

## 8. Backbones de visión, operaciones espaciales, aumento de datos y renderizado neuronal 3D

### 8.1 Artículos de investigación fundamentales

45. **ResNet** — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research), *"Deep Residual Learning for Image Recognition"*, CVPR 2016, [`arXiv:1512.03385`](https://arxiv.org/abs/1512.03385).
    - **Idea clave y matemáticas**: Reformula las capas profundas como el aprendizaje de mapeos residuales $\mathcal{F}(x) = \mathcal{H}(x) - x$ con conexiones de salto de identidad $y = x + \mathcal{F}(x)$, eliminando la degradación de optimización a lo largo de pilas arbitrariamente profundas.
46. **ViT** — Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai et al. (Google Research), *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021, [`arXiv:2010.11929`](https://arxiv.org/abs/2010.11929).
    - **Idea clave y matemáticas**: Divide imágenes $[N, C, H, W]$ en parches $P \times P$ no superpuestos mediante convolución con paso hacia secuencias de tokens $[N, (H/P)(W/P), D]$ procesadas por autoatención multicabeza Pre-Norm y MLPs GELU.
47. **CaiT / LayerScale** — Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve, Hervé Jégou (Meta FAIR / Sorbonne), *"Going deeper with Image Transformers"*, ICCV 2021, [`arXiv:2103.17239`](https://arxiv.org/abs/2103.17239).
    - **Idea clave y matemáticas**: Estabiliza Vision Transformers y ConvNets profundos multiplicando la salida de cada rama residual por un vector diagonal entrenable por canal $\gamma \in \mathbb{R}^C$ inicializado a una constante pequeña (p. ej., $10^{-6}$).
48. **Swin Transformer** — Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo (Microsoft Research Asia), *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*, ICCV 2021, [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030).
    - **Idea clave y matemáticas**: Restringe la autoatención a ventanas locales $M \times M$ no superpuestas (`W-MSA`) con una tabla entrenable de sesgos de posición relativa 2D $B \in \mathbb{R}^{(2M-1)^2 \times H}$ y alterna con ventanas desplazadas cíclicamente (`SW-MSA`) para lograr interacción entre ventanas con complejidad lineal en el número de píxeles de la imagen.
49. **ConvNeXt** — Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie (FAIR / UC Berkeley), *"A ConvNet for the 2020s"*, CVPR 2022, [`arXiv:2201.03545`](https://arxiv.org/abs/2201.03545).
    - **Idea clave y matemáticas**: Moderniza las ConvNets residuales con convolución *depthwise* de kernel grande ($7 \times 7$), `LayerNorm` con canal al final (*channel-last*), cuello de botella invertido $4\times$ puntual `Linear -> GELU -> Linear` y compuerta residual `LayerScale`.
50. **Deformable DETR** — Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai (SenseTime / USTC / CUHK), *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*, ICLR 2021, [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159).
    - **Idea clave y matemáticas**: Sustituye la atención densa cuadrática por **Multi-Scale Deformable Attention (`MSDeformAttn`)**, atendiendo únicamente a $P$ desplazamientos de muestreo aprendidos alrededor del punto de referencia $p_q$ a través de $L$ mapas de características multiescala mediante interpolación bilineal sobre malla:
      $$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}_{l=1}^L) = \sum_{m=1}^{M} W_m \left[\sum_{l=1}^{L}\sum_{k=1}^{P} A_{mlqk} \cdot W'_m x^l\!\big(\phi_l(\hat{p}_q) + \Delta p_{mlqk}\big)\right].$$
51. **FPN** — Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, Serge Belongie (FAIR / Cornell), *"Feature Pyramid Networks for Object Detection"*, CVPR 2017, [`arXiv:1612.03144`](https://arxiv.org/abs/1612.03144).
    - **Idea clave y matemáticas**: Construye una pirámide multiescala semánticamente rica $\{P_2, P_3, \dots\}$ mediante proyecciones laterales de canales $1 \times 1$, suma descendente (*top-down*) con sobremuestreo bilineal $2\times$ y convoluciones de suavizado antialiasing $3 \times 3$.
52. **SENet** — Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu (Momenta / Oxford), *"Squeeze-and-Excitation Networks"*, CVPR 2018, [`arXiv:1709.01507`](https://arxiv.org/abs/1709.01507).
    - **Idea clave y matemáticas**: Recalibra las respuestas por canal mediante pooling promedio global espacial (`squeeze`) seguido de una compuerta de cuello de botella $\sigma(W_2\,\text{act}(W_1\,\operatorname{GAP}(x)))$ (`excitation`).
53. **EfficientNet** — Mingxing Tan, Quoc V. Le (Google Brain), *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"*, ICML 2019, [`arXiv:1905.11946`](https://arxiv.org/abs/1905.11946).
    - **Idea clave y matemáticas**: Apila bloques Mobile Inverted Bottleneck (`MBConv`) (`1x1 expand -> depthwise conv -> Squeeze-and-Excitation -> 1x1 project` con salto residual condicional cuando `stride == 1 && C_in == C_out`).
54. **Spatial Transformer Networks / Mask R-CNN / GIoU** — Max Jaderberg, Karen Simonyan, Andrew Zisserman, Koray Kavukcuoglu (DeepMind), *"Spatial Transformer Networks"*, NeurIPS 2015, [`arXiv:1506.02025`](https://arxiv.org/abs/1506.02025); Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick (FAIR), *"Mask R-CNN"*, ICCV 2017, [`arXiv:1703.06870`](https://arxiv.org/abs/1703.06870) (`RoIAlign`); Hamid Rezatofighi, Nathan Tsoi, JunYoung Gwak, Amir Sadeghian, Ian Reid, Silvio Savarese, *"Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression"*, CVPR 2019, [`arXiv:1902.09630`](https://arxiv.org/abs/1902.09630).
    - **Idea clave y matemáticas**: Establecen el muestreo espacial bilineal diferenciable (`grid_sample_2d`), el pooling RoI bilineal sin cuantización (`roi_align_2d`) y la preservación de gradientes para cajas delimitadoras no superpuestas $\mathcal{L}_{\text{GIoU}} = 1 - \left(\text{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}\right)$.
55. **Mixup / CutMix / Random Erasing** — Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz (FAIR), *"mixup: Beyond Empirical Risk Minimization"*, ICLR 2018, [`arXiv:1710.09412`](https://arxiv.org/abs/1710.09412); Sangdoo Yun, Dongyoon Han, Seong Joon Oh, Sanghyuk Chun, Junsuk Choe, Youngjoon Yoo (Clova AI), *"CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features"*, ICCV 2019, [`arXiv:1905.04899`](https://arxiv.org/abs/1905.04899); Zhun Zhong, Liang Zheng, Guoliang Kang, Shaozi Li, Yi Yang, *"Random Erasing Data Augmentation"*, AAAI 2020, [`arXiv:1708.04896`](https://arxiv.org/abs/1708.04896).
    - **Idea clave y matemáticas**: Regularizan clasificadores de visión mediante interpolación convexa imagen-etiqueta ($\tilde{x} = \lambda x_i + (1 - \lambda) x_j$), reemplazo de parches espaciales rectangulares con mezcla de etiquetas proporcional al área y enmascaramiento por oclusión aleatoria.
56. **3D Gaussian Splatting (3DGS)** — Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis (Inria / MPII), *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"*, SIGGRAPH 2023 (ACM TOG), [`arXiv:2308.04079`](https://arxiv.org/abs/2308.04079).
    - **Idea clave y matemáticas**: Representa escenas como gaussianas 3D anisotrópicas $(\mu_i, \Sigma_i = R_i S_i S_i^\top R_i^\top, c_i, \alpha_i)$, proyecta las covarianzas a 2D mediante *EWA splatting* $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, ordena los *splats* por profundidad de delante hacia atrás, compone $C = \sum_i c_i \alpha'_i \prod_{j < i}(1 - \alpha'_j)$ y adapta la topología de la escena mediante clonación guiada por gradiente y poda de baja opacidad.
57. **NeRF** — Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng (UC Berkeley / Google / UCSD), *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"*, ECCV 2020, [`arXiv:2003.08934`](https://arxiv.org/abs/2003.08934).
    - **Idea clave y matemáticas**: Mapea coordenadas 3D continuas a densidad volumétrica $\sigma \ge 0$ y color $c \in [0, 1]^3$, renderizando rayos de cámara mediante cuadratura volumétrica discreta de emisión-absorción:
      $$T_i = \exp\!\left(-\sum_{j < i} \sigma_j \delta_j\right), \qquad \alpha_i = 1 - \exp(-\sigma_i \delta_i), \qquad \hat{C} = \sum_i T_i \alpha_i c_i + T_{\text{end}} c_{\text{bg}}.$$
58. **Instant-NGP** — Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller (NVIDIA), *"Instant Neural Graphics Primitives with a Multiresolution Hash Encoding"*, SIGGRAPH 2022 (ACM TOG), [`arXiv:2201.05989`](https://arxiv.org/abs/2201.05989).
    - **Idea clave y matemáticas**: Sustituye MLPs profundos de codificación posicional por una tabla hash espacial multirresolución de $L$ niveles (`[L, T, F]`) usando hashing XOR primo $h(x, y, z) = (x \oplus y\pi_2 \oplus z\pi_3) \bmod T$ e interpolación trilineal a través de resoluciones de malla con crecimiento geométrico $N_l = \lfloor N_{\min} b^l \rfloor$, alimentando un MLP compacto de densidad/RGB de 2 capas.
59. **PointNet & PointNet++** — Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas (Stanford), *"PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"*, CVPR 2017, [`arXiv:1612.00593`](https://arxiv.org/abs/1612.00593); Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas, *"PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space"*, NeurIPS 2017, [`arXiv:1706.02413`](https://arxiv.org/abs/1706.02413).
    - **Idea clave y matemáticas**: Logra aprendizaje invariante a permutaciones sobre conjuntos de puntos mediante MLPs compartidos por punto + max-pooling simétrico (`PointNet`), extendido jerárquicamente (`PointNet++`) mediante capas *Set Abstraction* que combinan **Farthest Point Sampling (FPS)**, agrupamiento local métrico **Ball Query**, codificación de coordenadas relativas $[p_j - p_c \| f_j]$, MLP compartido y max-pooling por centroide.

### 8.2 Objetos implementados de SynOP

- **`ResidualBlock`** (`struct`, `synop-nn` :: `synop_nn::module::ResidualBlock`)
  - **Campos y mecánica**: Envuelve cualquier `Box<dyn UnaryModule>` (`inner`) y calcula `x + inner(x)` a través de `forward_train` (autodiff `Tape::add`), `forward_infer` y `forward_infer_with_overlay` con propagación completa de parámetros `Module` y dominios riemannianos.
  - **Ciclo de vida**: Envoltorio general de salto ResNet en entrenamiento y serving de L3.
- **`PatchEmbed2d` y `VitVisionBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::transformer`)
  - **Campos y mecánica**: `PatchEmbed2d` ejecuta `Conv2d(k=P, s=P)` con paso + `permute_nd(&[0, 2, 3, 1])` residente en dispositivo hacia `[N, (H/P)(W/P), embed_dim]`. `VitVisionBlock` implementa atención Pre-LayerNorm ViT / DINOv2 / EVA-02 (`sdpa`, `LayerScale2d` `ls1`/`ls2`, MLP GELU) con `Module`, `PortModule` y `ParamOverlay` en vivo (`forward_tokens_with_overlay`).
  - **Ciclo de vida**: Primitivas de Vision Transformer en entrenamiento y serving de L3.
- **`LayerScale2d`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::LayerScale2d`)
  - **Campos y mecánica**: `gamma` entrenable `[channels]` inicializado a `init_value` (p. ej., `1e-6`), soportando escalado difundido tanto en formato NCHW (`forward_nchw`) como con token al final (`forward_last_dim`). Implementa `Module`.
  - **Ciclo de vida**: Primitiva de estabilización residual en entrenamiento y serving de L3 para ViT y ConvNeXt.
- **`SwinTransformerBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::transformer::SwinTransformerBlock`)
  - **Campos e invariantes**: `dim % num_heads == 0`, `window_size`, `shift_size`, `norm1`/`norm2`, `qkv`, `proj`, tabla entrenable `rel_pos_bias_table: [(2*Ws - 1)^2, num_heads]` y MLP GELU (`fc1`, `fc2`). `forward_nhwc` ejecuta 100% en dispositivo `cyclic_shift_2d_tensor`, `window_partition_2d_tensor`, atención con sesgo relativo `index_select`, `window_reverse_2d_tensor` y desplazamiento cíclico inverso. Implementa `Module` y `PortModule`.
  - **Ciclo de vida**: Bloque jerárquico Vision Transformer con ventanas en entrenamiento y serving de L3.
- **`SwinWindowAttention`**, **`AxialAttentionConfig`** y **`AxialAttention`** (`struct`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **Campos y mecánica**: `SwinWindowAttention` compone `UniversalAttention` (`PositionEncodingKind::RelativeBias2D`) con `cyclic_shift_2d_tensor` y `window_partition_2d_tensor` / `window_reverse_2d_tensor` de L1. `AxialAttention` descompone la atención 2D `[B, H, W, C]` en $O(HW(H + W))$ (`forward_2d`) y la atención 3D `[B, T, H, W, C]` en $O(THW(T + H + W))$ (`forward_3d`, `causal_time` opcional) mediante `permute_nd` residente en dispositivo sobre instancias de `UniversalAttention`.
  - **Ciclo de vida**: Módulos de atención espacial/espaciotemporal en entrenamiento y serving de L3.
- **`ConvNeXtBlock`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::ConvNeXtBlock`)
  - **Campos y mecánica**: `Conv2d` *depthwise* (`groups = channels`, p. ej., $7 \times 7$), `LayerNorm` con canal al final, cuello de botella invertido `pwconv1 -> GELU -> pwconv2` y suma residual `LayerScale2d` mediante `permute_nd` residente en dispositivo. Soporta tanto NCHW 4D (`forward_nchw_with_overlay`) como mallas de tokens 2D remodeladas mediante `PortModule` con `ParamOverlay`.
  - **Ciclo de vida**: Bloque backbone ConvNeXt en entrenamiento y serving de L3.
- **`MSDeformAttnConfig`**, **`MultiScaleDeformableAttention`**, **`ms_deform_attn_core_f32`** y **`ms_deform_attn_core_bwd_f32`** (`struct`s + `fn`s, `synop-nn` :: `synop_nn::spatial_attn`)
  - **Campos e invariantes**: `d_model % n_heads == 0`, `n_levels`, `n_points > 0`; `value_proj`, `sampling_offsets` (`d_model -> H*L*P*2`), `attention_weights` (`d_model -> H*L*P`, normalizados con softmax sobre `L*P`) y `output_proj` entrenables. `ms_deform_attn_core_f32` realiza muestreo bilineal con relleno de ceros (`align_corners = false`: `ix = loc_x * W - 0.5`), y `ms_deform_attn_core_bwd_f32` proporciona gradientes analíticos exactos `(d_value, d_sampling_locations, d_attention_weights)`.
  - **Ciclo de vida**: Atención deformable multiescala en entrenamiento (paso directo/inverso analítico) y serving de L3.
- **`FeaturePyramidNetwork`** (`struct`, `synop-vision` :: `synop_vision::blocks::conv::FeaturePyramidNetwork`)
  - **Campos y mecánica**: `lateral_convs` ($1 \times 1$) y `output_convs` ($3 \times 3$) por nivel piramidal; `forward_pyramid_with_overlay` fusiona de grueso a fino mediante `interpolate_2d(Bilinear, false)` de L1 + `add`. Implementa `Module` y `PortModule` (`c2, c3, ... -> p2, p3, ...`).
  - **Ciclo de vida**: Cuello (*neck*) multiescala de detección/segmentación en entrenamiento y serving de L3.
- **`SqueezeExcite2d` y `MbConvBlock`** (`struct`s, `synop-vision` :: `synop_vision::blocks::conv`)
  - **Campos y mecánica**: `SqueezeExcite2d` calcula GAP `mean_dim` -> `fc_reduce -> SiLU -> fc_expand -> Sigmoid` para modulación por canal. `MbConvBlock` ejecuta `conv_expand (1x1) -> SiLU -> conv_dw (groups=mid) -> SiLU -> SqueezeExcite2d -> conv_project (1x1)` con salto residual cuando `stride == 1 && in_channels == out_channels`, soportando `Module`, `PortModule` y `ParamOverlay`.
  - **Ciclo de vida**: Bloques EfficientNet / MobileNetV3 en entrenamiento y serving de L3.
- **Operaciones espaciales de visión** (`fn`s + `enum`, `synop-vision::ops` reexportando `synop_compute::domains::vision` y `synop_compute::vision_ext_ops`):
  - `roi_align_2d`: `RoIAlign` bilineal exacto de Mask R-CNN (desplazamiento de medio píxel `aligned`, CPU paralelo + CUDA NVRTC `synop_roi_align_2d_f32`).
  - `grid_sample_2d` y `GridPaddingMode`: Muestreo bilineal diferenciable de Spatial Transformer con relleno de bordes configurable.
  - `box_iou_matrix` / `box_iou_matrix_tensor`, `nms_2d`, `giou_loss_boxes`: IoU por pares para detección, supresión de no máximos voraz (*greedy NMS*) y pérdida de regresión Generalized IoU.
  - `window_partition_2d` / `window_partition_2d_tensor`, `window_reverse_2d` / `window_reverse_2d_tensor`, `cyclic_shift_2d` / `cyclic_shift_2d_tensor`: Kernels de particionado por ventanas y rotación cíclica 2D de Swin.
  - `interpolate_2d` / `interpolate_2d_bwd` y `pad_2d` / `pad_2d_bwd`: Remuestreo espacial 2D y relleno conectables en `NativeCpu` / `NativeCuda` / `HostBridged` con pasos inversos analíticos.
  - **Ciclo de vida**: Kernels de cómputo en L1 compartidos por modelos de visión en entrenamiento y serving.
- **`PadMode`**, **`VisionTransformOp`**, **`VisionPipeline`** y **`VisionTransforms`** (`enum`s + `struct`s, `synop-vision` :: `synop_vision::transforms`)
  - **Variantes y métodos**: Pipeline componible de aumento de datos equivalente a `torchvision.transforms.v2` / `timm` con subsemillas deterministas Philox (`PhiloxKey::from_seed_domain(_, RngDomain::DROPOUT)`). Expone `horizontal_flip_nchw`, `vertical_flip_nchw`, `random_horizontal_flip_nchw`, `random_vertical_flip_nchw`, `pad_nchw` (`PadMode::{Constant, Reflect, Edge}`, ruta rápida de copia cero vía `pad_2d` de L1), `center_crop_nchw`, `random_crop_nchw`, `random_resized_crop_nchw` (bilineal), `color_jitter_nchw` (contraste de luminancia BT.601 + desplazamiento de tono exacto RGB $\leftrightarrow$ HSV), `random_erasing_nchw`, `normalize_image_nchw` y `mixup_cutmix_batch` (devolviendo `(mixed_images, mixed_soft_labels, effective_lambda)`).
  - **Ciclo de vida**: Aumento de datos en entrenamiento y preprocesamiento en serving.
- **`CameraIntrinsics`**, **`ProjectedSplatSet`**, **`gaussian_3d_project_splats`**, **`gaussian_splat_rasterize_fwd`**, **`gaussian_splat_rasterize_bwd` / `gaussian_splat_rasterize_bwd_tensor`** y **`GaussianSplat3dScene`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, gs3d}`, kernels en `synop_compute::domains::rendering`)
  - **Campos e invariantes**: `GaussianSplat3dScene` almacena `means3d: [N, 3]`, `log_scales: [N, 3]`, `quats_wxyz: [N, 4]`, `sh_dc: [N, 3]` y `opacity_logits: [N]` entrenables. `gaussian_3d_project_splats` calcula la proyección perspectiva EWA $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$, color SH-0 `sh_dc * 0.2820948 + 0.5` y ordenamiento de profundidad de delante hacia atrás con orden total IEEE-754 (`f32::total_cmp`, descartando `tz <= 0.1` o `det <= 1e-8`; la variante estricta falible `try_gaussian_3d_project_splats` rechaza `NaN`/`Inf`). `render_camera` invoca `gaussian_splat_rasterize_fwd`, `backward_raster` expone gradientes analíticos `(d_means2d, d_conics, d_colors, d_opacities)` y `densify_and_prune` clona *splats* que superan `grad_threshold` (reduciendo `log_scales` en `-0.2`) mientras poda los *splats* con $\sigma(\text{opacity}) < \text{min\_opacity}$. Implementa `Module` y `PortModule` con `ParamOverlay`.
  - **Ciclo de vida**: Kernels en L1 + optimización diferenciable de escenas 3D en L3 (Entrenamiento) y renderizado de vistas en tiempo real (Serving).
- **`HashGridConfig`**, **`hash_grid_encode_fwd`**, **`hash_grid_encode_bwd`**, **`nerf_volume_render_fwd` / `nerf_volume_render_fwd_tensor`**, **`nerf_volume_render_bwd` / `nerf_volume_render_bwd_tensor`** e **`InstantNgpNerfModel`** (`struct`s + `fn`s, `synop-3d` :: `synop_3d::{ops, nerf}`, kernels en `synop_compute::domains::rendering`)
  - **Campos e invariantes**: `HashGridConfig` especifica `num_levels` (`8`), `table_size` (`4096`), `feat_dim` (`2`), `base_resolution` (`8`), `per_level_scale` (`1.5`), con `level_resolutions()` calculando $\lfloor N_0 s^l \rfloor$. `hash_grid_encode_fwd` y `hash_grid_encode_bwd` se ejecutan en CUDA NVRTC (`atomicAdd` scatter-add) o hilos de CPU sin bloqueos por nivel mediante hashing XOR primo (`2_654_435_761`, `805_459_861`). `InstantNgpNerfModel` acopla `hash_table: [L, T, F]` con `mlp_fc1 -> ReLU -> mlp_out` emitiendo densidad `softplus` $\sigma$ y RGB `sigmoid` (`query_points_with_overlay`), cuadratura volumétrica de rayos (`render_rays`) y ganchos analíticos de paso inverso (`backward_hash_grid`, `backward_volume_render`). Implementa `Module` y `PortModule`.
  - **Ciclo de vida**: Kernels en L1 + entrenamiento diferenciable NeRF en L3 y serving de vistas novedosas.
- **`PointNet2SetAbstraction`** (`struct`, `synop-3d` :: `synop_3d::pointnet::PointNet2SetAbstraction`) y **`ball_query_gpu` / `scatter_sum_gpu`** (`fn`s, `synop-3d::ops`)
  - **Campos y mecánica**: `num_centroids`, `radius`, `max_samples`, `coord_dim`, `in_feat_dim`, `out_dim`, `mlp_1: Linear(coord_dim + in_feat_dim -> hidden_dim)`, `mlp_2: Linear(hidden_dim -> out_dim)`. `forward_infer` ejecuta `synop_tensor::farthest_point_sampling` determinista, agrupamiento `synop_tensor::ball_query` (asignando por defecto las ranuras vacías al centroide), resta de coordenadas relativas `p_j - p_c`, `mlp_1 -> ReLU -> mlp_2` y max-pooling simétrico por centroide devolviendo `(centroid_coords, pooled_features, centroid_indices)`. Implementa `Module`.
  - **Ciclo de vida**: Capa codificadora de nubes de puntos 3D en entrenamiento y serving de L3.

---

## Matriz maestra de referencias cruzadas de artículos a objetos

| Dominio | Artículos verificados (ID de arXiv) | Rutas principales de crates y módulos de SynOP | Objetos verificados clave |
| :--- | :--- | :--- | :--- |
| **1. Flow y solucionadores de difusión** | DDPM (`2006.11239`), iDDPM (`2102.09672`), DDIM (`2010.02502`), CFG (`2207.12598`), EDM (`2206.00364`), DPM-Solver (`2206.00927`), DPM-Solver++ (`2211.01095`), Input Perturb (`2301.11706`), Flow Matching (`2210.02747`), Rectified Flow (`2209.03003`) | `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `NoiseFlowScheduler`, `NoiseScheduleKind`, `PredictionType`, `VarianceType`, `NoiseInjectionConfig`, `FlowChurnConfig`, `DiffusionStepOptions`, `integrate_schedule_curve`, `SinusoidalTimestepEmbed`, `cfg_combine`, `multi_cfg_combine`, `TransportFormulation`, `FlowMapConditioner`, `ImageGenSchedulerKind`, `shift_flow_timestep` |
| **2. Destilación y caché de pasos** | MeanFlow (`2505.13447`), Shortcut (`2410.12557`), SCFM (`2510.17858`), sCM (`2410.11081`), DMD (`2311.18828`), DMD2 (`2405.14867`), TeaCache (`2411.19108`), TaylorSeer (`2503.06923`) | `synop_framework::distill::{mean_flow, shortcut_scfm, scm, dmd, losses}`, `synop_nn::looped_diffusion_mobius`, `synop_serve::exec::multimodal_runtime` | `MeanFlowTrainer`, `mean_flow_step`, `ShortcutScfmTrainer`, `shortcut_scfm_step`, `ScmTrainer`, `scm_consistency_loss`, `DmdTrainer`, `dmd_score_matching_grad`, `dmd2_gan_critic_loss`, `FeatureCacheForecaster`, `TaylorSeerForecaster`, `DiffusionCachePolicy`, `DiffusionStepCacheRuntime` |
| **3. Recompensa, alineación y Flow RL** | ReFL (`2304.05977`), DRaFT (`2309.17400`), Diffusion-DPO (`2311.12908`), DDPO (`2305.13301`), Flow-GRPO (`2505.05470`), DanceGRPO (`2505.07818`), GRPO-Guard (`2510.22319`) | `synop_framework::{distill::refl, alignment::diffusion_dpo, rl::trainers::{diffusion::flow_grpo, video::video_grpo}}` | `DifferentiableReward`, `ReflTrainer`, `refl_direct_reward_loss`, `DiffusionDpoTrainer`, `diffusion_dpo_loss`, `ddpo_flow_grpo_loss`, `FlowGrpoTrainer`, `GrpoGuardConfig`, `grpo_guard_regulated_ratio`, `VideoGrpoTrainer`, `video_temporal_consistency_loss` |
| **4. Backbones, difusión en bucle y atención de vídeo** | DiT (`2212.09748`), SD3 MMDiT (`2403.03206`), Wan 2.1/2.2 (`2503.20314`), Mobius Shift (`2502.20307`), Radial Attn (`2506.19852`), SVG2 (`2505.18875`), SageAttention2 (`2411.10958`) | `synop_compute::multimodal_frontier_ops`, `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `ConvTranspose3d`, `PatchEmbed3d`, `Unpatchify3d`, `AudioVisualSyncBlock`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `UniversalImageGenEngine`, `UniversalVideoGenEngine` |
| **5. Vídeo causal y empaquetado de contexto** | Diffusion Forcing (`2407.01392`), CausVid (`2412.07772`), Vid2World (`2505.14357`), Self-Forcing (`2506.08009`), FramePack (`2504.12626`) | `synop_serve::exec::multimodal_runtime`, `synop_framework::distill::{causvid, self_forcing}` | `FramePackConfig`, `VideoFrameSlot`, `FramePackContextCompressor`, `RollingVideoKvCache`, `CausVidWorldDistillTrainer`, `causvid_world_distill_step`, `SelfForcingVideoTrainer` |
| **6. InternVL3.5 e InternVideo** | InternVL3.5 (`2508.18265`), InternVideo2.5 (`2501.12386`) | `synop_vision::multimodal_routers`, `synop_serve::exec::multimodal_runtime`, `synop_framework::rl::trainers::llm::cascade_rl`, `SynOP-Serve::modalities::mllm` | `VisualResolutionRouter`, `HierarchicalVideoCompressor`, `VisionEncodeTicket`, `DecoupledVisionPrefillPipeline`, `CascadeRlOrchestrator`, `CascadeKlHandoff`, `UniversalMllmEngine`, `VisionTower`, `MmProjector`, `AudioTower` |
| **7. Modelos de mundo interactivos** | V-JEPA 2 (`2506.09985`), DreamerV3 (`2301.04104`), Cosmos (`2501.03575`), DIAMOND (`2405.12399`), Genie (`2402.15391`), IRIS (`2209.00588`) | `synop_nn::world_physical`, `synop_vision::multimodal_routers`, `synop_framework::rl::trainers::world::dreamer`, `SynOP-Serve::modalities::world_model` | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyConfig`, `Vjepa3dPredictorBlock`, `DreamerTrainer`, `dreamer_lambda_returns`, `world_dynamics_kl_loss`, `UniversalWorldModelEngine` |
| **8. Backbones de visión y renderizado 3D** | ResNet (`1512.03385`), ViT (`2010.11929`), CaiT (`2103.17239`), Swin (`2103.14030`), ConvNeXt (`2201.03545`), Deformable DETR (`2010.04159`), FPN (`1612.03144`), SENet (`1709.01507`), EfficientNet (`1905.11946`), STN (`1506.02025`), Mask R-CNN (`1703.06870`), GIoU (`1902.09630`), Mixup (`1710.09412`), CutMix (`1905.04899`), Random Erasing (`1708.04896`), 3DGS (`2308.04079`), NeRF (`2003.08934`), Instant-NGP (`2201.05989`), PointNet (`1612.00593`), PointNet++ (`1706.02413`) | `synop_nn::{module, spatial_attn}`, `synop_vision::{blocks, ops, transforms}`, `synop_3d::{gs3d, nerf, pointnet, ops}` | `ResidualBlock`, `PatchEmbed2d`, `VitVisionBlock`, `LayerScale2d`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `ConvNeXtBlock`, `MultiScaleDeformableAttention`, `FeaturePyramidNetwork`, `SqueezeExcite2d`, `MbConvBlock`, `roi_align_2d`, `grid_sample_2d`, `giou_loss_boxes`, `VisionPipeline`, `VisionTransforms`, `GaussianSplat3dScene`, `InstantNgpNerfModel`, `PointNet2SetAbstraction` |
