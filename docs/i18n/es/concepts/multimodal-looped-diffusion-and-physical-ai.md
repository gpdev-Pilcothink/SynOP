# Arquitectura multimodal, difusión looped, Intern-S2-Mobius, ASR en streaming, vídeo/mundo e IA física

:::tldr
- **Arquitectura unificada de 6 dominios** | SynOP unifica **difusión de imágenes y Flow Matching**, **difusión looped**, la **serie Intern de Shanghai AI Lab e `Intern-S2-Mobius`**, **ASR en streaming y voz dúplex completa**, **generación de vídeo y modelos de mundo**, e **IA física / VLA y WAM para robótica** sobre un único sustrato estricto en capas y agnóstico al modelo (`L0 HAL` -> `L1 synop-compute` -> `L3 synop-nn / synop-vision / synop-audio` -> `L5 synop-serve` -> `L6 synop-framework` -> `SynOP-Serve` externo).
- **Taxonomía y aislamiento estrictos** | Los runtimes de inferencia pura en la Capa 5 preservan `INV-5` (cero bucles de entrenamiento, cero optimizadores, cero bifurcaciones por familia de modelos); la Capa 6 separa estrictamente `distill::` (11 entrenadores de destilación/recompensa directa sin RL), `rl::` (15 entrenadores de RL online/offline), `alignment::` (4 entrenadores de preferencias offline) y `supervised::` (1 entrenador SFT) para un total de **31 entrenadores activos**.
- **Paridad políglota en 7 lenguajes** | **15 nuevos símbolos FFI C99** (`1,857` en total) y **8 PODs de disposición fija** (`193` en total) exponen primitivas sin dependencias de cómputo, difusión looped, inpainting RTC, destilación y RL para robótica en **Rust, Python (sin NumPy), TypeScript (Node-API v9), C99/C++20, C#/.NET 8, Java 23 (Panama FFM) y Go 1.22+ (cgo)**.
:::

---

## 1. Mapa estricto de propiedad en 6 capas para los 6 dominios

En lugar de duplicar canalizaciones específicas por modalidad, SynOP descompone los seis dominios de frontera en primitivas ortogonales y agnósticas al modelo, asignadas con exactitud a su capa arquitectónica acíclica correspondiente. Los checkpoints concretos de modelos y los catálogos de serving (por ejemplo, `intern_s2_mobius`, `internvl3_5`, `internvideo3`, `internvla_n1`, `looped_dit`, `loop_mdm`, `parakeet_tdt`, `moonshine_v2`, `wan2_2_moe`, `pi0_5_fast_rtc`, `helix`) permanecen estrictamente fuera de los crates principales en **`SynOP-Serve`** independiente bajo `INV-5`.

```mermaid
flowchart TD
    subgraph L0["Capa 0: synop-hal (ZERO_EXT)"]
        H0["StreamL2PinGuard &amp; L2AccessPolicyWindow<br/>Fijado persistente en L2 CUDA para FFN compartido / núcleo looped"]:::copper
    end

    subgraph L1["Capa 1: synop-compute (CPU + CUDA NVRTC, ZERO_EXT)"]
        C1["radial_spatiotemporal_attn &amp;<br/>svg2_semantic_block_sparse_attn"]:::teal
        C2["sage_smooth_quant_attn<br/>Atención INT8 suavizada por canal"]:::teal
        C3["tdt_transducer_forward_loss &amp;<br/>tdt_greedy_decode (Token + Duración)"]:::teal
        C4["fast_dct_action_encode &amp;<br/>fast_dct_action_decode (FAST DCT-II)"]:::teal
    end

    subgraph L3["Capa 3: synop-nn / synop-vision / synop-audio"]
        N1["Núcleo de difusión y looped (synop-nn)<br/>FlowMapConditioner · LoopedDiTBlock · DualLoopStateCarry<br/>TaylorSeerForecaster · LatentCycleShiftSchedule"]:::teal
        N2["Intern-S2-Mobius y enrutadores (synop-nn / synop-vision)<br/>SharedMemoryFfnPool · MobiusBackwardResidual · MobiusDecoupledBlock<br/>VisualResolutionRouter (ViR) · HierarchicalVideoCompressor (HiCo)"]:::teal
        N3["Voz en streaming e IA física (synop-audio / synop-nn / synop-vision)<br/>TdtTransducerHead · ErgodicSlidingWindowEncoder · DelayedStreamsCodecAdapter<br/>RtcChunkStitcher · Vjepa3dPredictorBlock"]:::teal
    end

    subgraph L5["Capa 5: synop-serve (Inferencia pura, INV-5: 0 Framework)"]
        S1["Runtimes de difusión y visión<br/>DiffusionStepCacheRuntime (TeaCache + TaylorSeer)<br/>DecoupledVisionPrefillPipeline (DvD)"]:::copper
        S2["Runtimes de vídeo y audio en streaming<br/>RollingVideoKvCache · FramePackContextCompressor<br/>UnifiedAsrStreamController · AsrStreamSession"]:::copper
        S3["Runtime de control de IA física<br/>AsyncDualSystemCoordinator (VLM S2 + RTC S1 a 200 Hz)<br/>ActionSafetySpec y límites CoW"]:::copper
    end

    subgraph L6["Capa 6: synop-framework (31 entrenadores activos, taxonomía estricta)"]
        F1["distill:: (11 sin RL)<br/>MeanFlowTrainer · ShortcutScfmTrainer · CausVidWorldDistillTrainer<br/>OfflineStreamingConsistencyTrainer · DepthDistillation · SelfForcing"]:::slate
        F2["rl:: (15 de RL puro)<br/>FlowGrpoTrainer (+ GrpoGuardConfig) · AudioLmGrpo (+ -WER)<br/>CascadeRlOrchestrator · ReinFlowTrainer · FlowQlearningTrainer (FQL)"]:::slate
        F3["alignment:: (4) y supervised:: (1)<br/>DpoTrainer · DiffusionDpo · AudioLmDpo · RewardTrainer · SftTrainer"]:::slate
    end

    subgraph EXT["Externo: SynOP-Serve (Catálogo de modelos, aislado por INV-5)"]
        E1["Imagen / Looped / VideoGen<br/>FLUX · Looped-DiT · LoopMDM · Wan2.2 · FramePack"]:::warn
        E2["Catálogo Intern y voz / VLA<br/>Intern-S2-Mobius · InternVL3.5 · Parakeet-TDT · Moonshine v2<br/>pi0.5-FAST-RTC · GR00T N1 · Helix · InternVLA-N1 · V-JEPA 2-AC"]:::warn
    end

    H0 --> C1
    H0 --> N2
    C1 --> N1
    C2 --> N1
    C3 --> N3
    C4 --> N3
    N1 --> S1
    N2 --> S1
    N3 --> S2
    N3 --> S3
    N1 --> F1
    N2 --> F2
    N3 --> F2
    F3 --> F2
    S1 --> E1
    S2 --> E2
    S3 --> E2
    F1 -.->|"WeightHotSwap (1 sentido)"| E1
    F2 -.->|"WeightHotSwap (1 sentido)"| E2
```

---

## 2. Arquitectura técnica dominio por dominio

### 2.1 Dominio 1 — Difusión de imágenes y Flow Matching

SynOP separa el condicionamiento de mapas de flujo (*flow-map*), la predicción de características en inferencia, la atención cuantizada, la destilación de flujo en pocos pasos (`distill::`) y el RL online con varianza regulada (`rl::`) a lo largo de las Capas 1, 3, 5 y 6:

- **Atención cuantizada suavizada por canal (L1 `synop-compute::sage_smooth_quant_attn`)**: Resta las medias por canal de las claves $\bar{K}_c$ antes de la cuantización INT8 por bloques (`block_size`, por defecto `16`) y reescala limpiamente los productos escalares $Q K^\top$, preservando la invarianza frente a desplazamientos de softmax incluso ante valores atípicos de canal de $\pm 500$ mientras mantiene rutas idénticas en CPU y CUDA NVRTC.
- **Condicionamiento y predicción unificados de mapas de flujo (L3 `synop-nn`)**:
  - `TransportFormulation` unifica `RectifiedFlow`, `MeanFlow { r_t_ratio }`, `ShortcutFlow { step_size_d }`, `DiffusionForcing { per_frame_t }` y `FlowSdeExploration { sigma_scale }`.
  - `FlowMapConditioner` codifica el paso temporal primario $t$ emparejado con el extremo de intervalo secundario $r$ (MeanFlow) o el tamaño de paso $d$ (Shortcut/SCFM) mediante incrustaciones sinusoidales de Fourier y canales de condicionamiento validados.
  - `TaylorSeerForecaster` implementa `FeatureCacheForecaster`, extrapolando las activaciones ocultas de los pasos de eliminación de ruido mediante polinomios de Taylor de orden $k$ por diferencias finitas entre evaluaciones completas de DiT.
- **Runtime de caché con salto de pasos (L5 `synop-serve::DiffusionStepCacheRuntime`)**: Combina `DiffusionCachePolicy` (compuerta por deriva L1 relativa de incrustaciones de TeaCache + predicción por diferencias finitas de TaylorSeer) con telemetría sin bloqueos `DiffusionCacheTelemetry` bajo `INV-5`.
- **Destilación de velocidad en 1 paso y pocos pasos (L6 `synop-framework::distill`)**:
  - **`MeanFlowTrainer` (`mean_flow_step`, `MeanFlowConfig`)**: Aprende la velocidad media $u_\theta(z_t, r, t)$ sobre $[r, t]$ mediante la identidad JVP de MeanFlow:
    $$u_{\text{target}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad \mathcal{L}_{\text{MF}} = \frac{\|u_\theta - u_{\text{target}}\|_2^2}{\big(\|u_\theta - u_{\text{target}}\|_2^2 + c\big)^{p}}$$
    con estabilización opcional `jvp_clip_norm` y gradiente analítico exacto `d_u_pred`.
  - **`ShortcutScfmTrainer` (`shortcut_scfm_step`, `ShortcutScfmConfig`)**: Impone autoconsistencia en dos pasos $s_{\text{target}} = \frac{1}{2}(s_1 + s_2)$ para un tamaño de paso doble $2d$ (`sc_weight = 1.0`), anclada opcionalmente mediante Flow Matching base (`fm_weight = 0.25`) y consistencia de trayectoria acumulada (`cumulative_weight = 0.1`).
- **RL de flujo con varianza regulada (L6 `synop-framework::rl::GrpoGuardConfig`)**: Extiende `FlowGrpoTrainer` mediante `grpo_guard_regulated_ratio`, normalizando la varianza entre grupos del log-cociente por paso temporal hacia `target_std` (`0.2`) antes del recorte asimétrico (`eps_low = 0.2`, `eps_high = 0.28`), evitando el *reward hacking* causado por la dispersión de cocientes en pasos temporales de alto ruido.

### 2.2 Dominio 2 — Difusión looped (`Looped-DiT` · `LoopMDM` · `dLoop` · Latent Cycle Shift)

La difusión *looped* itera un núcleo compartido a lo largo de dos ejes ortogonales: los pasos temporales externos de eliminación de ruido $t$ y los bucles internos de profundidad $k$. SynOP los integra directamente con el fijado en L2 de la Capa 0 y con los runtimes `CrossLoop` / `CDB` / `LoopFold` de la Capa 5:

- **`LoopedDiTBlock` (`synop-nn`)**: Ejecuta un núcleo DiT con pesos compartidos $K$ veces por paso de eliminación de ruido con `zero_init_adaln`, condicionamiento AdaLN indexado por bucle (`adaln_rmsnorm`), atención automodulada para evitar el colapso de características entre bucles y ganchos de supervisión profunda en bucles intermedios (`forward_looped`, `forward_looped_with_overlay`).
- **`DualLoopStateCarry` (`synop-nn`)**: Implementa persistencia de estado recurrente en doble eje para difusión *looped* enmascarada y continua (`LoopMDM`, `dLoop`, *Don't Restart the Loop*), preservando tanto el **arrastre horizontal** a través de los pasos externos de eliminación de ruido $t \to t - 1$ como el **arrastre vertical** a través de las iteraciones internas de profundidad $k \to k + 1$ sin reiniciar el estado latente en las transiciones de bucle.
- **`LatentCycleShiftSchedule` y `latent_cycle_shift_frames` (`synop-nn`)**: Aplica desplazamientos temporales circulares deterministas (`shift_offset = step_idx * stride % num_frames`) y sus desplazamientos inversos exactos sobre tensores 4D `[B, F, S, D]` de tokens latentes de vídeo a lo largo de los pasos de eliminación de ruido, generando vídeos en bucle continuo sin parámetros de entrenamiento adicionales.
- **Especulación causal looped intrabloque**: Compone `DFlashBlockDiffusionDrafter` con `DLoopSpeculativeDrafter<D>` para una generación paralela de borradores en múltiples etapas regulada por confianza (véase [Modelos looped y aceleración DLoop](looped-models-and-dloop-acceleration.md)).

### 2.3 Dominio 3 — Serie Intern de Shanghai AI Lab e `Intern-S2-Mobius`

SynOP implementa los bloques constructivos agnósticos al modelo del ecosistema Intern —incluyendo el desacoplamiento entre conocimiento y razonamiento de `Intern-S2-Mobius` (`Mobius-v0`), el enrutamiento visual dinámico, el despliegue desacoplado y el Cascade RL de `InternVL3.5`, y la compresión jerárquica de vídeo de `InternVideo`— a través de las Capas 0, 3, 5 y 6:

- **Conocimiento y razonamiento desacoplados (`Intern-S2-Mobius` / `Mobius-v0`, L3 `synop-nn` + fijado L2 en L0/L5)**:
  - **`SharedMemoryFfnPool`**: Banco central de memoria FFN compartido globalmente y consultado a lo largo de los pasos recurrentes de razonamiento en lugar de duplicar FFNs estáticos por capa. Se combina directamente con `StreamL2PinGuard` en la Capa 0 y `LoopedL2ResidencyPlanner` en la Capa 5 para fijar los bloques activos de pesos FFN compartidos en la caché L2 de la GPU.
  - **`MobiusBackwardResidual`**: Conexión residual inversa indirecta que permite a las pasadas de razonamiento más profundas atender a representaciones de capas superficiales mientras las capas superficiales acceden al contexto global compartido.
  - **`MobiusDecoupledBlock` y `MobiusAttentionReasoner`**: Coordina múltiples razonadores ligeros de autoatención que transportan estados ocultos a través de consultas repetidas sobre `SharedMemoryFfnPool`, devolviendo una salida estructurada `MobiusReasoningOutput`.
- **Enrutamiento dinámico de tokens visuales y compresión de vídeo (L3 `synop-vision`)**:
  - **`VisualResolutionRouter` (ViR, `InternVL3.5`)**: Puntúa la complejidad visual por parche para enrutar los parches sencillos hacia presupuestos comprimidos de tokens y los parches complejos hacia flujos de alta resolución (`VisualRoutingOutput`).
  - **`HierarchicalVideoCompressor` (HiCo, `InternVideo 2.5 / 3`)**: Comprime jerárquicamente secuencias largas de características de vídeo a través de fotogramas clave temporales (`new_with_keyframe_stride`) e informa estadísticas mediante `HiCoCompressionStats`.
- **Despliegue desacoplado de visión y lenguaje (L5 `synop-serve::DecoupledVisionPrefillPipeline`, DvD)**: Desacopla la codificación visual asíncrona (`VisionEncodeTicket`) de las colas de prefill/decode de texto del LLM con telemetría sin bloqueos `DvDTelemetry`, extendiendo limpiamente el modelo de serving desagregado de SynOP a entradas multimodales.
- **Cascade RL (`InternVL3.5`, L6 `synop-framework::rl::CascadeRlOrchestrator`)**: Orquesta de forma secuencial la **Etapa 1 de alineación de preferencias offline (`alignment::` MPO/DPO)** hacia la **Etapa 2 de RL online (`rl::` GRPO)** bajo un presupuesto KL unificado `CascadeKlHandoff` (`total_kl_budget = 1.0`, `offline_kl_budget_fraction = 0.4`, `CascadeTransitionPolicy::{MinSteps, TargetMargin, Either, Both}`), conectando limpiamente `alignment::` y `rl::` sin difuminar las fronteras entre módulos.

### 2.4 Dominio 4 — Reconocimiento de voz (ASR) y audio en streaming dúplex completo

SynOP unifica transductores sensibles a la duración, codificadores en streaming de memoria acotada, flujos de códec retardados en dúplex completo, destilación de consistencia offline-streaming y RL de voz basado en WER:

- **Transductor de tokens y duración (L1 `synop-compute` + L3 `synop-audio`)**:
  - `tdt_transducer_forward_loss`: Pérdida exacta *forward-backward* sobre retículo en log-semianillo que puntúa conjuntamente los logits de tokens `[B, T, U+1, V]` y los logits de salto de duración `[B, T, U+1, D]` sobre conjuntos arbitrarios de saltos enteros de fotogramas (por ejemplo, `durations = [0, 1, 2, 4]`), omitiendo fotogramas acústicos redundantes de forma nativa en CPU y CUDA NVRTC.
  - `tdt_greedy_decode`: Decodificador voraz determinista con salto de fotogramas que devuelve `(tokens, timestamps, frames_skipped)` con protección acotada para emisiones de duración cero (`max_symbols_per_step`).
  - `TdtTransducerHead` (`synop-audio`): Cabeza conjunta con estado de codificador, predictor y duración compatible con locuciones en streaming (`greedy_decode_with_pred_state`).
- **Streaming de memoria acotada y códecs dúplex completos (L3 `synop-audio` + L5 `synop-serve`)**:
  - `ErgodicSlidingWindowEncoder` (patrón `Moonshine v2`): Sustituye la atención $O(T^2)$ del codificador sobre toda la locución por autoatención 1D-RoPE de ventana deslizante y un estado acotado `ErgodicEncoderState` para bloques en streaming con memoria constante (`forward_streaming_chunk`).
  - `DelayedStreamsCodecAdapter` (patrón `Moshi` / `Kyutai STT`): Alinea fotogramas acústicos de múltiples libros de códigos con tokens de texto desplazados mediante `text_delay_frames` y `acoustic_delay` configurables (`AlignedDuplexStreams`, `pack_joint_frame_tokens`).
  - `UnifiedAsrStreamController` y `AsrStreamSession` (`synop-serve`): Alterna limpiamente un único checkpoint entre los modos `AsrExecutionMode` offline y por bloques en streaming, gestionando `AsrVadState`, emisiones en streaming `TdtEmittedToken` y reversión CoW ante interrupciones (*barge-in*).
- **Destilación en streaming y RL de voz (L6 `synop-framework`)**:
  - `distill::OfflineStreamingConsistencyTrainer` (`AsrConsistencyConfig`, por defecto `streaming_chunk_ms = 160.0`, `temperature = 2.0`, `ForwardKl`): Destila distribuciones acústico-textuales offline de contexto completo en bloques causales de streaming de baja latencia (`asr_consistency_frame_step`, `asr_consistency_sequence_step`).
  - `rl::negative_wer_reward`: Distancia de edición de palabras de Levenshtein exacta por programación dinámica que devuelve $-\text{WER} \in (-\infty, 0.0]$ para `AudioLmGrpoTrainer`.

### 2.5 Dominio 5 — Generación de vídeo y modelos de mundo interactivos

La generación de vídeo de horizonte largo y la simulación interactiva de mundos exigen atención espaciotemporal subcuadrática, compresión de contexto rodante con presupuesto constante y destilación causal libre de sesgo de exposición:

- **Atención espaciotemporal subcuadrática (L1 `synop-compute`)**:
  - `radial_spatiotemporal_attn` (patrón `Radial Attention`): Aplica una máscara estática jerárquica de banda con decaimiento energético espaciotemporal en $O(n \log n)$ sobre `(frames, spatial_tokens, base_band_width)` con aplicación opcional de `causal_temporal` (fuga estrictamente nula desde fotogramas futuros) y devuelve `(output, active_density)`.
  - `svg2_semantic_block_sparse_attn` (patrón `Sparse VideoGen 2`): Ejecuta agrupamiento $k$-means determinista (`num_clusters`, `kmeans_iters`) para permutar y atender estrictamente sobre los top-$K$ clústeres de claves/valores semánticamente relevantes (`top_k_clusters`), devolviendo `(output, active_density)` y reduciéndose de forma idéntica a SDPA densa cuando `top_k_clusters == num_clusters`.
- **KV rodante de vídeo con presupuesto constante y empaquetado de fotogramas (L5 `synop-serve`)**:
  - `FramePackContextCompressor` (`FramePackConfig`): Comprime los fotogramas históricos de vídeo a lo largo de una pirámide geométrica de importancia (`tokens_at_level`) de modo que el total de tokens de contexto permanezca $O(1)$ con independencia de la duración del vídeo (`pack_middle_frames`).
  - `RollingVideoKvCache`: Registra niveles de ruido por fotograma (`Diffusion Forcing` mediante `update_frame_noise`), gestiona ventanas de `VideoFrameSlot`, soporta `rewind_to_frame(frame_idx)` atómico para retrocesos interactivos y expone `RollingVideoContextStats`.
- **Destilación causal de modelos de mundo (L6 `synop-framework::distill::CausVidWorldDistillTrainer`)**: Combina *score-matching* (`score_matching_weight = 1.0`), emparejamiento de distribuciones DMD (`dmd_weight = 0.5`, `normalize_dmd = true`) y `ActionGuidanceScores` (`action_guidance_weight = 0.25`) con decaimiento temporal `frame_weight_decay` para destilar DiTs de vídeo bidireccionales en modelos de mundo causales condicionados por acciones (`causvid_world_distill_step`).

### 2.6 Dominio 6 — IA física, VLA de robótica y modelos de mundo y acción (WAM)

El control robótico en tiempo real tiende un puente entre la planificación semántica multimodal lenta (VLM del Sistema 2 a 7–9 Hz) y la ejecución motora continua de alta frecuencia (política de flujo/difusión del Sistema 1 a 50–200 Hz), aplicando al mismo tiempo límites deterministas de seguridad de acciones:

- **Códec de acciones continuas de alta frecuencia (L1 `synop-compute::fast_dct_action_encode` / `decode`)**: Implementa el tokenizador de acciones DCT-II ortonormal $\pi_0$-FAST, transformando bloques motores continuos `[..., horizon, action_dim]` en tokens espectrales `I32` escalados y cuantizados (`fast_dct_action_encode(actions, scale)`) y reconstruyendo trayectorias motoras continuas suaves mediante DCT-III inversa (`fast_dct_action_decode(tokens, scale)`).
- **Inpainting de prefijo con Real-Time Chunking (RTC) (L3 `synop-nn::RtcChunkStitcher` y `rtc_blend_prefix_inpaint`)**: Congela el prefijo de acciones ya comprometido de longitud `committed_prefix_len` durante el retardo de inferencia `delay_steps` y mezcla suavemente el nuevo bloque propuesto a lo largo del horizonte restante mediante una máscara suave exponencial (`soft_mask_decay`), eliminando discontinuidades bruscas (*jerk*) en las fronteras entre bloques.
- **Predictor de mundo latente con 3D-RoPE (L3 `synop-vision::Vjepa3dPredictorBlock`)**: Predice representaciones latentes espaciotemporales 3D futuras condicionadas por acciones continuas (`forward_predict`, `rollout_latent_plan`) y puntúa trayectorias MPC hacia objetivos de imagen (`mpc_goal_l1_energy`).
- **Runtime de control asíncrono de doble sistema (L5 `synop-serve::AsyncDualSystemCoordinator`)**: Coordina la publicación lenta de planes latentes del Sistema 2 (`System2LatentPlan`, comprobaciones de caducidad) con el inpainting de prefijo RTC de alta frecuencia del Sistema 1 (`RtcChunkConfig`) y los límites de seguridad CoW `F32` de `GATE-07` (`ActionSafetySpec`: límites articulares + acotación de la tasa de variación consecutiva + parada de emergencia ante NaN), unificando `GR00T N1`, `Helix`, `SmolVLA`, `InternVLA-N1 (DualVLN)` y `pi0.5 + RTC` sobre un único runtime `INV-5`.
- **RL online y offline de políticas de flujo (L6 `synop-framework::rl`)**:
  - **`ReinFlowTrainer` (`reinflow_step_loss`, `ReinFlowConfig`)**: Inyecta ruido gaussiano de exploración acotado y aprendible ($\log\sigma \in [\text{min\_log\_sigma}, \text{max\_log\_sigma}]$) a lo largo de las trayectorias de eliminación de ruido del flujo y calcula la pérdida sustituta recortada PPO/GRPO, la bonificación de entropía, la regularización KL K3 y los gradientes analíticos exactos `(d_mu, d_log_sigma)`.
  - **`FlowQlearningTrainer` (FQL, `fql_step`, `FlowQlearningConfig`)**: Elimina la inestable retropropagación a través del tiempo (BPTT) sobre EDOs de flujo multipaso mediante una actualización de 3 términos:
    $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2, \quad \mathcal{L}_Q = \big(Q_\phi - (r + \gamma(1-d)Q_{\text{targ}})\big)^2, \quad \mathcal{L}_{\pi_1} = -Q(s, a_{1\text{step}}) + \frac{\alpha}{D}\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2$$
    devolviendo `d_v_pred`, `d_q_pred` y `d_a_1step` exactos sin desenrollado de la EDO.

---

## 3. Protocolo de ejecución asíncrono de doble sistema VLM S2 <-> RTC S1 a 200 Hz

El siguiente diagrama muestra cómo `AsyncDualSystemCoordinator` en la Capa 5, `RtcChunkStitcher` en la Capa 3, `fast_dct_action_decode` en la Capa 1 y `ActionSafetySpec` coordinan la planificación latente no bloqueante de un VLM a 7–9 Hz con ciclos motores deterministas a 200 Hz:

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Sensor y estado
    participant S2 as VLM Sistema 2 (7-9 Hz)
    participant Coord as AsyncDualSystemCoordinator
    participant S1 as Política Sistema 1 (200 Hz)
    participant RTC as RtcChunkStitcher + Límites
    participant Motor as Actuadores del robot

    Cam->>S2: Fotograma RGB-D + prompt de tarea
    S2-->>Coord: Publicar System2LatentPlan (época e, presupuesto de vigencia)
    Note over Coord,S1: S1 se ejecuta de forma asíncrona a 200 Hz sin esperar a S2
    Cam->>S1: Estado propioceptivo en el tick t
    Coord->>S1: Leer el último System2LatentPlan vigente (instantánea CoW)
    S1-->>RTC: Bloque de acciones propuesto (o fast_dct_action_decode)
    RTC->>RTC: Congelar prefijo comprometido (retardo d) + mezcla inpainting con máscara suave
    RTC->>RTC: Acotación ActionSafetySpec (límites articulares + delta máx. de variación + guarda finita)
    RTC-->>Motor: Comando motor seguro de 5 ms + DualSystemTelemetry
    Note over Coord,Motor: Si el plan S2 excede max_stale_ms o aparece NaN, activar retención acotada o parada de emergencia
```

---

## 4. Referencia completa de la API políglota de 15 símbolos y 8 PODs C99 de disposición fija

Cada nueva primitiva multidominio se exporta a través de `crates/synop-ffi` (`libsynop_ffi`, **1,857** símbolos C99 y **193** PODs de tamaño bloqueado) con cero dependencias externas en tiempo de ejecución en los 7 lenguajes anfitriones.

### 4.1 15 símbolos políglotas exportados (los 7 lenguajes anfitriones)

| # | Dominio / Capa | Rust y Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | ABI C99 (`synop_c_*.h`) y C++20 | C# / .NET 8 (`SynOP.*`) | Java 23 Panama FFM (`rs.synop.*`) | Go 1.22+ cgo (`synop.*`) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Vídeo / L1 | `radial_spatiotemporal_attn` | `compute.radialSpatiotemporalAttn` | `synop_radial_spatiotemporal_attn` | `SynopCompute.RadialSpatiotemporalAttn` | `Compute.radialSpatiotemporalAttn` | `synop.RadialSpatiotemporalAttn` |
| 2 | Vídeo / L1 | `svg2_semantic_block_sparse_attn` | `compute.svg2SemanticBlockSparseAttn` | `synop_svg2_semantic_block_sparse_attn` | `SynopCompute.Svg2SemanticBlockSparseAttn` | `Compute.svg2SemanticBlockSparseAttn` | `synop.Svg2SemanticBlockSparseAttn` |
| 3 | Difusión / L1 | `sage_smooth_quant_attn` | `compute.sageSmoothQuantAttn` | `synop_sage_smooth_quant_attn` | `SynopCompute.SageSmoothQuantAttn` | `Compute.sageSmoothQuantAttn` | `synop.SageSmoothQuantAttn` |
| 4 | ASR / L1 | `tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `synop_tdt_transducer_forward_loss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| 5 | ASR / L1 | `tdt_greedy_decode` | `compute.tdtGreedyDecode` | `synop_tdt_greedy_decode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| 6 | Robótica / L1 | `fast_dct_action_encode` | `compute.fastDctActionEncode` | `synop_fast_dct_action_encode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| 7 | Robótica / L1 | `fast_dct_action_decode` | `compute.fastDctActionDecode` | `synop_fast_dct_action_decode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| 8 | Robótica / L3 | `rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `synop_rtc_blend_prefix_inpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| 9 | Vídeo looped / L3 | `latent_cycle_shift_frames` | `nn.latentCycleShiftFrames` | `synop_latent_cycle_shift_frames` | `NnUtils.LatentCycleShiftFrames` | `Nn.latentCycleShiftFrames` | `synop.LatentCycleShiftFrames` |
| 10 | Destilación / L6 | `mean_flow_step` | `framework.meanFlowStep` | `synop_mean_flow_step` | `RlOps.MeanFlowStep` | `Rl.meanFlowStep` | `synop.MeanFlowStep` |
| 11 | Destilación / L6 | `shortcut_scfm_step` | `framework.shortcutScfmStep` | `synop_shortcut_scfm_step` | `RlOps.ShortcutScfmStep` | `Rl.shortcutScfmStep` | `synop.ShortcutScfmStep` |
| 12 | RL de difusión / L6 | `grpo_guard_regulated_ratio` | `rl.grpoGuardRegulatedRatio` | `synop_grpo_guard_regulated_ratio` | `RlOps.GrpoGuardRegulatedRatio` | `Rl.grpoGuardRegulatedRatio` | `synop.GrpoGuardRegulatedRatio` |
| 13 | RL de audio / L6 | `negative_wer_reward` | `rl.negativeWerReward` | `synop_negative_wer_reward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| 14 | RL de robótica / L6 | `reinflow_step_loss` | `rl.reinflowStepLoss` | `synop_reinflow_step_loss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| 15 | RL de robótica / L6 | `fql_step` | `rl.fqlStep` | `synop_fql_step` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 4.2 8 nuevos PODs ABI C99 de disposición fija (`synop_c_rl.h`)

| Estructura POD | Tamaño bloqueado | Campos clave |
| :--- | :---: | :--- |
| `SynopMeanFlowResult` | `64 B` | `r`, `t`, `interval_span`, `adaptive_weight`, `mse_loss`, `loss`, `effective_potential_loss`, `one_step_nfe_residual` |
| `SynopShortcutScfmResult` | `48 B` | `t`, `step_size_d`, `sc_loss`, `fm_loss`, `cumulative_loss`, `total_loss` |
| `SynopGrpoGuardConfig` | `40 B` | `target_std`, `variance_eps`, `eps_low`, `eps_high`, `center_log_ratios`, `always_normalize`, `_pad0[6]` |
| `SynopGrpoGuardResult` | `32 B` | `raw_mean`, `raw_std`, `normalization_scale`, `clip_fraction` |
| `SynopReinFlowConfig` | `56 B` | `clip_low`, `clip_high`, `entropy_coef`, `kl_beta`, `min_log_sigma`, `max_log_sigma`, `kl_kind`, `use_dr_grpo`, `_pad0[3]` |
| `SynopReinFlowResult` | `64 B` | `total_log_prob`, `importance_ratio`, `policy_loss`, `entropy`, `kl_loss`, `approx_kl`, `total_loss`, `clipped`, `_pad0[7]` |
| `SynopFqlConfig` | `40 B` | `gamma`, `alpha_distill`, `bc_weight`, `critic_weight`, `actor_weight` |
| `SynopFqlResult` | `64 B` | `bc_loss`, `td_target`, `td_error`, `critic_loss`, `distill_mse`, `actor_loss`, `total_loss`, `d_q_pred` |

---

## 5. Uso multilenguaje en los 7 lenguajes anfitriones

:::tabs group=lang
@tab [rs] Rust
```rust
use synop_compute::{
    fast_dct_action_decode, fast_dct_action_encode, radial_spatiotemporal_attn,
    sage_smooth_quant_attn, svg2_semantic_block_sparse_attn, tdt_greedy_decode,
    tdt_transducer_forward_loss, ComputeContext, DenseTensor,
};
use synop_framework::{
    fql_step, grpo_guard_regulated_ratio, mean_flow_step, negative_wer_reward,
    reinflow_step_loss, shortcut_scfm_step, FlowQlearningConfig, FqlStepInput,
    GrpoGuardConfig, MeanFlowConfig, ReinFlowConfig, ReinFlowTrajectoryInput,
    ShortcutScfmConfig,
};
use synop_nn::{LatentCycleShiftSchedule, RtcChunkStitcher};

let ctx = ComputeContext::cpu(4)?;
// Video sparse attention + Sage smooth-quant attention
let (rad_out, rad_density) = radial_spatiotemporal_attn(&ctx, &q, &k, &v, 4, 8, 4, true)?;
let (svg_out, svg_density) = svg2_semantic_block_sparse_attn(&ctx, &q, &k, &v, 4, 2, 4, false)?;
let _sage_out = sage_smooth_quant_attn(&ctx, &q, &k, &v, 8, false)?;

// ASR TDT loss + greedy decode + -WER reward
let _tdt_loss = tdt_transducer_forward_loss(&ctx, &tok_logits, &dur_logits, &[&[1, 2]], &[4], &[0, 1, 2], 0)?;
let (_toks, _ts, _skipped) = tdt_greedy_decode(&ctx, &frame_tok, &frame_dur, &[0, 1, 2], 0, 4)?;
let _wer_r = negative_wer_reward(&["pick", "red", "cube"], &["pick", "blue", "cube"]);

// FAST DCT action codec + RTC prefix inpainting + Latent Cycle Shift
let (toks_i32, _coeffs) = fast_dct_action_encode(&ctx, &actions, 10.0)?;
let _recon = fast_dct_action_decode(&ctx, &toks_i32, 10.0)?;
let _blended = RtcChunkStitcher::new(4, 2, 1, 1, 2.0)?.blend_prefix_inpaint(&prev_chunk, &prop_chunk)?;
let _shifted = LatentCycleShiftSchedule::new(4, 1)?.shift_frames(&ctx, &vid_latent, 1)?;

// L6 Distill (MeanFlow, Shortcut/SCFM) & RL (GRPO-Guard, ReinFlow, FQL)
let _mf = mean_flow_step(&[0.5, -0.2], &[0.6, -0.1], &[0.1, 0.05], 0.2, 0.8, &MeanFlowConfig::default())?;
let _sc = shortcut_scfm_step(&[0.4, 0.2], &[0.5, 0.1], &[0.3, 0.3], 0.25, 0.25, None, None, &ShortcutScfmConfig::default())?;
let _gg = grpo_guard_regulated_ratio(&[-0.6, -0.1, 0.2, 0.7], &GrpoGuardConfig::default())?;
let _rf = reinflow_step_loss(&ReinFlowTrajectoryInput { mu: &[&[0.1, -0.2]], log_sigma: &[&[-1.0, -1.0]], next_actions: &[&[0.12, -0.18]], old_log_prob: -0.5, advantage: 1.0, ref_log_prob: Some(-0.55) }, &ReinFlowConfig::default())?;
let _fq = fql_step(&FqlStepInput { v_pred: &[0.4, -0.3], a0_noise: &[0.1, 0.2], a1_data: &[0.5, -0.1], q_pred: 1.1, reward: 0.8, done: false, next_target_q: 0.9, a_1step: &[0.45, -0.12], a_flow_sg: &[0.48, -0.1], q_1step: 1.25, d_q_da: &[0.2, -0.1] }, &FlowQlearningConfig::default())?;
let _ = (rad_out, rad_density, svg_out, svg_density);
```

@tab [py] Python (sin NumPy)
```python
import synop
from synop import compute, distill, nn, rl

# Video sparse & Sage smooth-quant attention (0 NumPy)
rad_out, rad_density = compute.radial_spatiotemporal_attn(q, k, v, frames=4, spatial_tokens=8, base_band_width=4, causal_temporal=True)
svg_out, svg_density = compute.svg2_semantic_block_sparse_attn(q, k, v, num_clusters=4, top_k_clusters=2, kmeans_iters=4, causal=False)
sage_out = compute.sage_smooth_quant_attn(q, k, v, block_size=8, causal=False)

# Streaming ASR TDT loss + greedy decode + -WER reward
tdt_loss = compute.tdt_transducer_forward_loss(tok_logits, dur_logits, targets=[[1, 2]], input_lengths=[4], durations=[0, 1, 2], blank_id=0)
tokens, timestamps, skipped = compute.tdt_greedy_decode(frame_tok, frame_dur, durations=[0, 1, 2], blank_id=0, max_symbols_per_step=4)
wer_r = rl.negative_wer_reward("pick red cube", "pick blue cube")

# FAST DCT action codec, RTC prefix inpainting & Looped Video Latent Cycle Shift
tok_i32, coeffs_f32 = compute.fast_dct_action_encode(actions, scale=10.0)
recon_actions = compute.fast_dct_action_decode(tok_i32, scale=10.0)
blended = nn.rtc_blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon=4, action_dim=2, committed_prefix_len=1, delay_steps=1, soft_mask_decay=2.0)
shifted = nn.latent_cycle_shift_frames(video_latent, shift_offset=1, inverse=False)

# L6 Distillation (distill::) & Online/Offline RL (rl::)
mf = distill.mean_flow_step([0.5, -0.2], [0.6, -0.1], [0.1, 0.05], r=0.2, t=0.8)
sc = distill.shortcut_scfm_step([0.4, 0.2], [0.5, 0.1], [0.3, 0.3], t=0.25, step_size_d=0.25)
gg = rl.grpo_guard_regulated_ratio([-0.6, -0.1, 0.2, 0.7])
rf = rl.reinflow_step_loss([[0.1, -0.2]], [[-1.0, -1.0]], [[0.12, -0.18]], old_log_prob=-0.5, advantage=1.0, ref_log_prob=-0.55)
fq = rl.fql_step([0.4, -0.3], [0.1, 0.2], [0.5, -0.1], 1.1, 0.8, False, 0.9, [0.45, -0.12], [0.48, -0.1], 1.25, [0.2, -0.1])
```

Script completo ejecutable sin NumPy: [`examples/python/multimodal_6domains_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/multimodal_6domains_quickstart.py).

@tab [ts] TypeScript (Node-API v9)
```ts
import { Tensor, compute, framework, nn, rl } from "@synop-rs/synop";

// Video sparse attention + Sage smooth-quant attention + FAST DCT codec
const rad = compute.radialSpatiotemporalAttn(q, k, v, 4, 8, 4, true);
const svg = compute.svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false);
using sageOut = compute.sageSmoothQuantAttn(q, k, v, 8, false);
const tdtLoss = compute.tdtTransducerForwardLoss(tokLogits, durLogits, [[1, 2]], [4], [0, 1, 2], 0);
const tdtDec = compute.tdtGreedyDecode(frameTok, frameDur, [0, 1, 2], 0, 4);
const dct = compute.fastDctActionEncode(actions, 10.0);
using recon = compute.fastDctActionDecode(dct.tokens, 10.0);

// Looped video cycle shift + RTC prefix inpainting
using shifted = nn.latentCycleShiftFrames(videoLatent, 1, false);
const blended = nn.rtcBlendPrefixInpaint(prevChunk, proposedChunk, 4, 2, 1, 1, 2.0);

// L6 Distill & RL
const mf = framework.meanFlowStep([0.5, -0.2], [0.6, -0.1], [0.1, 0.05], 0.2, 0.8);
const sc = framework.shortcutScfmStep([0.4, 0.2], [0.5, 0.1], [0.3, 0.3], 0.25, 0.25);
const gg = rl.grpoGuardRegulatedRatio([-0.6, -0.1, 0.2, 0.7]);
const werR = rl.negativeWerReward(["pick", "red", "cube"], ["pick", "blue", "cube"]);
const rf = rl.reinflowStepLoss([[0.1, -0.2]], [[-1.0, -1.0]], [[0.12, -0.18]], -0.5, 1.0, { refLogProb: -0.55 });
const fq = rl.fqlStep({ vPred: [0.4, -0.3], a0Noise: [0.1, 0.2], a1Data: [0.5, -0.1], qPred: 1.1, reward: 0.8, done: false, nextTargetQ: 0.9, a1Step: [0.45, -0.12], aFlowSg: [0.48, -0.1], q1Step: 1.25, dQDa: [0.2, -0.1] });
rad.out[Symbol.dispose](); svg.out[Symbol.dispose](); dct.tokens[Symbol.dispose](); dct.coeffs[Symbol.dispose]();
```

@tab [cpp] C99 / C++20
```cpp
#include "synop/synop.hpp"

// L1 Compute: Radial, SVG2, Sage, TDT, FAST DCT (-fno-exceptions -fno-rtti)
auto rad = synop::compute::radial_spatiotemporal_attn(q, k, v, 4, 8, 4, true);
auto svg = synop::compute::svg2_semantic_block_sparse_attn(q, k, v, 4, 2, 4, false);
auto sage = synop::compute::sage_smooth_quant_attn(q, k, v, 8, false);
auto tdt_l = synop::compute::tdt_transducer_forward_loss(tok_l, dur_l, targets_flat, tgt_lens, in_lens, durs, 0);
auto tdt_d = synop::compute::tdt_greedy_decode(frame_tok, frame_dur, durs, 0, 4);
auto enc = synop::compute::fast_dct_action_encode(actions, 10.0f);
auto dec = synop::compute::fast_dct_action_decode(enc.value().tokens_i32, 10.0f);

// L3 NN: RTC prefix inpainting + Latent Cycle Shift
auto blended = synop::nn::rtc_blend_prefix_inpaint(prev_chunk, prop_chunk, 4, 2, 1, 1, 2.0f);
auto shifted = synop::nn::latent_cycle_shift_frames(video_latent, 1, false);

// L6 Distill & RL: MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL
auto mf = synop::rl::mean_flow_step(u_pred, v_t, jvp, 0.2, 0.8);
auto sc = synop::rl::shortcut_scfm_step(s_2d, s_1, s_2, 0.25, 0.25);
auto gg = synop::rl::grpo_guard_regulated_ratio(group_log_ratios);
auto wer = synop::rl::negative_wer_reward(ref_words, hyp_words);
auto rf = synop::rl::reinflow_step_loss(mu_flat, log_sig_flat, next_act_flat, 1, 2, -0.5, 1.0, -0.55);
auto fq = synop::rl::fql_step(v_pred, a0, a1, a_1step, a_flow_sg, d_q_da, 1.1, 0.8, false, 0.9, 1.25);
```

@tab [cs] C# / .NET 8
```csharp
using SynOP.Compute;
using SynOP.Nn;
using SynOP.Rl;

// L1 Compute: Radial, SVG2, Sage, TDT, FAST DCT (0 NuGet runtime deps)
using var rad = SynopCompute.RadialSpatiotemporalAttn(q, k, v, 4, 8, 4, causalTemporal: true).Unwrap();
using var svg = SynopCompute.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, causal: false).Unwrap();
using var sage = SynopCompute.SageSmoothQuantAttn(q, k, v, 8, causal: false).Unwrap();
float tdtLoss = SynopCompute.TdtTransducerForwardLoss(tokLogits, durLogits, targetsFlat, tgtLens, inLens, durations, 0).Unwrap();
var tdtDec = SynopCompute.TdtGreedyDecode(frameTok, frameDur, durations, 0, 4).Unwrap();
using var dct = SynopCompute.FastDctActionEncode(actions, scale: 10.0f).Unwrap();
using var recon = SynopCompute.FastDctActionDecode(dct.TokensI32, scale: 10.0f).Unwrap();

// L3 NN: RTC prefix inpainting + Looped Video Latent Cycle Shift
float[] blended = NnUtils.RtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0f).Unwrap();
using var shifted = NnUtils.LatentCycleShiftFrames(videoLatent, shiftOffset: 1, inverse: false).Unwrap();

// L6 Distill & RL: MeanFlow, Shortcut/SCFM, GRPO-Guard, -WER, ReinFlow, FQL
var mf = RlOps.MeanFlowStep(uPred, vT, jvp, r: 0.2, t: 0.8).Unwrap();
var sc = RlOps.ShortcutScfmStep(s2d, s1, s2, t: 0.25, stepSizeD: 0.25).Unwrap();
var gg = RlOps.GrpoGuardRegulatedRatio(groupLogRatios).Unwrap();
double wer = RlOps.NegativeWerReward(new[] { "pick", "red", "cube" }, new[] { "pick", "blue", "cube" }).Unwrap();
var rf = RlOps.ReinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, refLogProb: -0.55).Unwrap();
var fq = RlOps.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25).Unwrap();
```

@tab [java] Java 23 (Panama FFM)
```java
import java.util.List;
import rs.synop.compute.Compute;
import rs.synop.nn.Nn;
import rs.synop.rl.Rl;

// L1 Compute + L3 NN (0 runtime JARs, AutoCloseable RAII)
try (var rad = Compute.radialSpatiotemporalAttn(q, k, v, 4, 8, 4, true).unwrap();
     var svg = Compute.svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false).unwrap();
     var sage = Compute.sageSmoothQuantAttn(q, k, v, 8, false).unwrap();
     var dct = Compute.fastDctActionEncode(actions, 10.0f, true).unwrap();
     var recon = Compute.fastDctActionDecode(dct.tokens(), 10.0f).unwrap();
     var shifted = Nn.latentCycleShiftFrames(videoLatent, 1, false).unwrap()) {
    float tdtLoss = Compute.tdtTransducerForwardLoss(tokLogits, durLogits, targetsFlat, tgtLens, inLens, durations, 0).unwrap();
    var tdtDec = Compute.tdtGreedyDecode(frameTok, frameDur, durations, 0, 4).unwrap();
    float[] blended = Nn.rtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0f).unwrap();

    // L6 Distill & RL
    var mf = Rl.meanFlowStep(uPred, vT, jvp, 0.2, 0.8, 1.0, 1e-3, null, true).unwrap();
    var sc = Rl.shortcutScfmStep(s2d, s1, s2, 0.25, 0.25, null, null, null, 1.0, 0.25, 0.1, true).unwrap();
    var gg = Rl.grpoGuardRegulatedRatio(groupLogRatios, null, true).unwrap();
    double wer = Rl.negativeWerReward(List.of("pick", "red", "cube"), List.of("pick", "blue", "cube")).unwrap();
    var rf = Rl.reinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, -0.55, null, true).unwrap();
    var fq = Rl.fqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25, null, true).unwrap();
}
```

@tab [go] Go 1.22+ (cgo)
```go
import "github.com/synop-rs/SynOP/go/synop"

// L1 Compute + L3 NN (0 external Go modules, io.Closer RAII + LockOSThread TLS)
radOut, radDensity, err := synop.RadialSpatiotemporalAttn(q, k, v, 4, 8, 4, true)
defer radOut.Close()
svgOut, svgDensity, err := synop.Svg2SemanticBlockSparseAttn(q, k, v, 4, 2, 4, false)
defer svgOut.Close()
sageOut, err := synop.SageSmoothQuantAttn(q, k, v, 8, false)
defer sageOut.Close()
tdtLoss, err := synop.TdtTransducerForwardLoss(tokLogits, durLogits, targets, inLens, durations, 0)
tdtDec, err := synop.TdtGreedyDecode(frameTok, frameDur, durations, 0, 4)
tokI32, coeffsF32, err := synop.FastDctActionEncode(actions, 10.0, true)
defer tokI32.Close(); defer coeffsF32.Close()
recon, err := synop.FastDctActionDecode(tokI32, 10.0)
defer recon.Close()
blended, err := synop.RtcBlendPrefixInpaint(prevChunk, propChunk, 4, 2, 1, 1, 2.0)
shifted, err := synop.LatentCycleShiftFrames(videoLatent, 1, false)
defer shifted.Close()

// L6 Distill & RL
mf, err := synop.MeanFlowStep(uPred, vT, jvp, 0.2, 0.8, 1.0, 1e-3, nil)
sc, err := synop.ShortcutScfmStep(s2d, s1, s2, 0.25, 0.25, nil, nil, nil, 1.0, 0.25, 0.1)
gg, err := synop.GrpoGuardRegulatedRatio(groupLogRatios, nil)
wer, err := synop.NegativeWerReward([]string{"pick", "red", "cube"}, []string{"pick", "blue", "cube"})
refLp := -0.55
rf, err := synop.ReinFlowStepLoss(muFlat, logSigFlat, nextActFlat, 1, 2, -0.5, 1.0, &refLp, nil)
fq, err := synop.FqlStep(vPred, a0, a1, a1Step, aFlowSg, dQDa, 1.1, 0.8, false, 0.9, 1.25, nil)
```
:::

---

**Guías relacionadas**: [04 — Modelos y serving de alto rendimiento](../guides/04-models-and-serving.md) · [05 — RL universal y postentrenamiento](../guides/05-universal-rl-and-post-training.md) · [08 — Interoperabilidad políglota y motores de juegos/móviles](../guides/08-polyglot-interop-and-engines.md) · [Modelos looped y aceleración DLoop](looped-models-and-dloop-acceleration.md) · [Decisiones calibradas del Sistema 1 y RLCD](calibrated-decisions-and-rlcd.md)
