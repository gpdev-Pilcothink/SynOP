# Volumen 4: Reconocimiento del habla (ASR), audio dúplex en streaming e IA física / VLA y WAM para robótica

:::tldr
- **Alcance (Volumen 4 de la Enciclopedia de referencia de artículos a objetos de SynOP)** | Mapea **59 artículos de investigación y publicaciones técnicas verificados** en **Reconocimiento del habla (ASR)**, **Códecs de audio neuronales y audio en streaming full-duplex**, e **IA física / VLA para robótica, Real-Time Chunking (RTC), Modelos de Acción del Mundo (WAM) y RL de políticas de flujo** directamente sobre cada `struct`, `enum`, `trait` y `fn` implementado en Rust a través de las Capas 1, 3, 5, 6 y el `SynOP-Serve` externo.
- **Separación arquitectónica** | El DSP agnóstico al modelo, los retículos de alineación y los códecs espectrales de acciones residen en la Capa 1 (`synop-compute`); los módulos neuronales de voz, códecs y control físico residen en la Capa 3 (`synop-audio`, `synop-nn`); los coordinadores de ASR en streaming y robótica de doble sistema de inferencia pura residen en la Capa 5 (`synop-serve`, sin entrenamiento bajo `INV-5`); los entrenadores de destilación, alineación por preferencias y RL residen en la Capa 6 (`synop-framework`); los catálogos concretos de modelos de HuggingFace/LeRobot residen exclusivamente en el `SynOP-Serve` externo.
- **Garantías de tiempo real y seguridad** | Garantiza memoria acotada $O(W)$ de ventana deslizante ergódica, reversión Copy-on-Write (CoW) sin recálculo ante interrupciones (*barge-in*), precisión FP32/FP64 para actuadores bajo `GATE-07`, paradas de emergencia ante valores no finitos, acotación por grado de libertad (DoF) de espacio de trabajo/velocidad/sacudida (*jerk*) y exposición políglota sin dependencias mediante `libsynop_ffi`.
:::

---

## 1. Arquitectura de extremo a extremo: ASR unificado en streaming y control robótico de doble sistema a 200 Hz

SynOP unifica pipelines de voz full-duplex de baja latencia y control robótico en lazo cerrado de alta frecuencia sobre el mismo sustrato en capas. Ambos dominios comparten restricciones estrictas de tiempo real: memoria de estado acotada sobre flujos ilimitados, respaldo determinista exacto ante discontinuidades (interrupciones *barge-in* o planes obsoletos) y una separación limpia entre bucles internos de alta frecuencia y contexto global de baja frecuencia o postentrenamiento.

```mermaid
flowchart LR
    subgraph ASR["Pipeline unificado de ASR en streaming y audio full-duplex"]
        PCM["Flujo de audio PCM (16-24 kHz)"] --> RING["AudioChunkRingBuffer y StreamingVad (RMS, ZCR, planitud)"]
        RING --> FRONT["LogMelFrontend / STFT (synop-audio)"]
        FRONT --> ERG["ErgodicSlidingWindowEncoder (Anillo RoPE acotado O(W))"]
        ERG --> TDT["TdtTransducerHead (salto de fotogramas tdt_greedy_decode)"]
        TDT --> CTRL["UnifiedAsrStreamController (cambio AsrExecutionMode + Barge-In CoW)"]
        CTRL --> DSM["DelayedStreamsCodecAdapter (Moshi / Kyutai RVQ + retardo de texto)"]
        DSM --> VOC["OverlapAddSynthesizer / Vocoder (Hann COLA PCM)"]
    end

    subgraph VLA["Bucle robótico asíncrono de doble sistema: VLM S2 a RTC S1 a 200 Hz"]
        CAM["RGB multicámara + Prompt"] --> S2["VLM Sistema 2 (Plan latente 7-9 Hz)"]
        S2 --> COORD["AsyncDualSystemCoordinator (Watchdog de obsolescencia + bloqueo de época)"]
        PROP["Estado de propiocepción (50-200 Hz)"] --> S1["Sistema 1 FlowActionExpert / ContinuousActionHead"]
        COORD --> S1
        S1 --> DCT["fast_dct_action_decode (IDCT-III ortonormal FAST)"]
        DCT --> RTC["RtcChunkStitcher (Prefijo confirmado + máscara suave exp.)"]
        RTC --> SAFE["ActionSafetySpec y acotación GATE-07 (Límites + tasa de cambio + E-Stop)"]
        SAFE --> ACT["Actuadores del robot (Salida cada 5 ms + telemetría)"]
    end

    subgraph POST["Postentrenamiento en Capa 6 y sustrato FFI de 7 lenguajes"]
        L6A["Destilación / Alineación / RL de audio (OfflineStreamingConsistency, AudioLmOpd, AudioLmDpo, AudioLmGrpo + -WER)"]
        L6R["RL de robótica (ReinFlow SDE, FlowQlearning FQL, RoboticsChunkPpo + WAM)"]
        ABI["ABI C99 libsynop_ffi (Rust, Python, TS, C/C++, C#, Java 23, Go)"]
    end

    CTRL -.-> L6A
    SAFE -.-> L6R
    TDT --> ABI
    RTC --> ABI
    L6A --> ABI
    L6R --> ABI
```

---

## 2. Índice maestro de artículos de investigación (59 publicaciones verificadas)

Cada cita que figura a continuación ha sido verificada contra los registros de publicación primarios. Cuando un sistema industrial no cuenta con un preprint en arXiv (como Helix de Figure AI), se marca explícitamente como publicación técnica en lugar de asignarle un identificador especulativo.

### 2.1 Reconocimiento del habla (ASR), DSP acústico y modelos unificados en streaming

| # | Nombre corto | Título exacto del artículo | Autores / Laboratorio | Publicación / Año | Referencia |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **GLA** | *Signal Estimation from Modified Short-Time Fourier Transform* | D. W. Griffin, J. S. Lim (MIT) | IEEE Trans. ASSP 1984 | IEEE ASSP-32(2), pp. 236–243 |
| 2 | **FGLA** | *A Fast Griffin-Lim Algorithm* | N. Perraudin, P. Balazs, P. L. Søndergaard | IEEE WASPAA 2013 | WASPAA 2013 |
| 3 | **CTC** | *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks* | A. Graves, S. Fernández, F. Gomez, J. Schmidhuber (IDSIA) | ICML 2006 | ICML 2006, pp. 369–376 |
| 4 | **RNN-T** | *Sequence Transduction with Recurrent Neural Networks* | A. Graves (Univ. of Toronto) | ICML 2012 Workshop | [arXiv:1211.3711](https://arxiv.org/abs/1211.3711) |
| 5 | **SpecAugment** | *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition* | D. S. Park et al. (Google Brain) | Interspeech 2019 | [arXiv:1904.08779](https://arxiv.org/abs/1904.08779) |
| 6 | **Conformer** | *Conformer: Convolution-augmented Transformer for Speech Recognition* | A. Gulati et al. (Google) | Interspeech 2020 | [arXiv:2005.08100](https://arxiv.org/abs/2005.08100) |
| 7 | **Whisper** | *Robust Speech Recognition via Large-Scale Weak Supervision* | A. Radford et al. (OpenAI) | ICML 2023 | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) |
| 8 | **TDT / Parakeet-TDT** | *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* | H. Xu, F. Jia, S. Majumdar, H. Huang, S. Watanabe, B. Ginsburg (NVIDIA & CMU) | ICML 2023 | [arXiv:2304.06795](https://arxiv.org/abs/2304.06795) |
| 9 | **Whisper-Streaming** | *Turning Whisper into Real-Time Transcription System* | D. Macháček, R. Dabre, O. Bojar (Charles Univ. & NICT) | IJCNLP-AACL 2023 Demo | [arXiv:2307.14743](https://arxiv.org/abs/2307.14743) |
| 10 | **Cache-Aware FastConformer** | *Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition* | NVIDIA | Preprint 2023–2024 | [arXiv:2312.17279](https://arxiv.org/abs/2312.17279) |
| 11 | **Moonshine** | *Moonshine: Speech Recognition for Live Transcription and Voice Commands* | N. Jeffries, E. King, M. Kudlur, G. Nicholson, J. Wang, P. Warden (Useful Sensors) | Preprint 2024 | [arXiv:2410.15608](https://arxiv.org/abs/2410.15608) |
| 12 | **FireRedASR** | *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration* | Xiaohongshu Inc. | Preprint ene. 2025 | [arXiv:2501.14350](https://arxiv.org/abs/2501.14350) |
| 13 | **Qwen3-ASR** | *Qwen3-ASR Technical Report* | Qwen Team (Alibaba) | Informe técnico ene. 2026 | [arXiv:2601.21337](https://arxiv.org/abs/2601.21337) |
| 14 | **Moonshine v2** | *Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications* | Useful Sensors / Moonshine AI | Preprint feb. 2026 | [arXiv:2602.12241](https://arxiv.org/abs/2602.12241) |
| 15 | **FireRedASR2S** | *FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System* | Xiaohongshu Inc. | Preprint mar. 2026 | [arXiv:2603.10420](https://arxiv.org/abs/2603.10420) |
| 16 | **Uni-ASR** | *Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition* | Alibaba (Qwen & Tongyi AI Lab) | Preprint mar. 2026 | [arXiv:2603.11123](https://arxiv.org/abs/2603.11123) |
| 17 | **MCR-RNNT** | *Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization* | NVIDIA | Preprint abr. 2026 | [arXiv:2604.19079](https://arxiv.org/abs/2604.19079) |

### 2.2 Códecs de audio neuronales, voz full-duplex, generación de audio y postentrenamiento

| # | Nombre corto | Título exacto del artículo | Autores / Laboratorio | Publicación / Año | Referencia |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 18 | **HiFi-GAN** | *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis* | J. Kong, J. Kim, J. Bae | NeurIPS 2020 | [arXiv:2010.05646](https://arxiv.org/abs/2010.05646) |
| 19 | **SoundStream** | *SoundStream: An End-to-End Neural Audio Codec* | N. Zeghidour et al. (Google Research) | IEEE/ACM TASLP 2021 | [arXiv:2107.03312](https://arxiv.org/abs/2107.03312) |
| 20 | **EnCodec** | *High Fidelity Neural Audio Compression* | A. Défossez et al. (Meta AI) | TMLR 2023 | [arXiv:2210.13438](https://arxiv.org/abs/2210.13438) |
| 21 | **VALL-E** | *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* | C. Wang et al. (Microsoft) | Preprint 2023 | [arXiv:2301.02111](https://arxiv.org/abs/2301.02111) |
| 22 | **Vocos** | *Vocos: Closing the gap between time-domain and Fourier-based neural vocoders for high-quality audio synthesis* | H. Siuzdak | ICLR 2024 | [arXiv:2306.00814](https://arxiv.org/abs/2306.00814) |
| 23 | **MusicGen** | *Simple and Controllable Music Generation* | J. Copet et al. (Meta AI) | NeurIPS 2023 | [arXiv:2306.05284](https://arxiv.org/abs/2306.05284) |
| 24 | **AudioLDM 2** | *AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining* | H. Liu et al. | IEEE/ACM TASLP 2024 | [arXiv:2308.05734](https://arxiv.org/abs/2308.05734) |
| 25 | **FSQ** | *Finite Scalar Quantization: VQ-VAE Made Simple* | F. Mentzer et al. (Google DeepMind) | ICLR 2024 | [arXiv:2309.15505](https://arxiv.org/abs/2309.15505) |
| 26 | **Stable Audio Open** | *Stable Audio Open* | Z. Evans et al. (Stability AI) | ICASSP 2025 | [arXiv:2407.14358](https://arxiv.org/abs/2407.14358) |
| 27 | **Moshi** | *Moshi: a speech-text foundation model for real-time dialogue* | A. Défossez et al. (Kyutai Labs) | Informe técnico oct. 2024 | [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) |
| 28 | **F5-TTS** | *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* | Y. Chen et al. | Preprint oct. 2024 | [arXiv:2410.06885](https://arxiv.org/abs/2410.06885) |
| 29 | **Qwen2.5-Omni** | *Qwen2.5-Omni Technical Report* | Qwen Team (Alibaba) | Informe técnico mar. 2025 | [arXiv:2503.20215](https://arxiv.org/abs/2503.20215) |
| 30 | **DSM (Kyutai STT/TTS)** | *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* | Kyutai Labs | Preprint sep. 2025 | [arXiv:2509.08753](https://arxiv.org/abs/2509.08753) |
| 31 | **Qwen3-Omni** | *Qwen3-Omni Technical Report* | Qwen Team (Alibaba) | Informe técnico sep. 2025 | [arXiv:2509.17765](https://arxiv.org/abs/2509.17765) |
| 32 | **GKD / OPD** | *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* | R. Agarwal, N. Vieillard et al. (Google DeepMind) | ICLR 2024 | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) |
| 33 | **DPO** | *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* | R. Rafailov et al. (Stanford) | NeurIPS 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| 34 | **IPO** | *A General Theoretical Paradigm to Understand Learning from Human Preferences* | M. G. Azar et al. (Google DeepMind) | AISTATS 2024 | [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) |
| 35 | **SimPO** | *Simple Preference Optimization with a Reference-Free Reward* | Y. Meng et al. | NeurIPS 2024 | [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) |
| 36 | **GRPO (DeepSeekMath)** | *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* | Z. Shao et al. (DeepSeek) | Preprint feb. 2024 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |
| 37 | **RLOO** | *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs* | A. Ahmadian et al. (Cohere / Cohere For AI) | ACL 2024 | [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) |
| 38 | **Dr.GRPO** | *Understanding R1-Zero-Like Training: A Critical Perspective* | Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, M. Lin (Sea AI Lab / NUS / SMU) | Preprint mar. 2025 | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) |

### 2.3 IA física, VLA para robótica, Modelos de Acción del Mundo y RL de políticas de flujo

| # | Nombre corto | Título exacto del artículo | Autores / Laboratorio | Publicación / Año | Referencia |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 39 | **PPO** | *Proximal Policy Optimization Algorithms* | J. Schulman et al. (OpenAI) | Preprint 2017 | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |
| 40 | **DreamerV3** | *Mastering Diverse Domains through World Models* | D. Hafner et al. | Nature / Preprint 2023 | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) |
| 41 | **ACT (ALOHA)** | *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* | T. Z. Zhao, V. Kumar, S. Levine, C. Finn (Stanford / UW / UC Berkeley) | RSS 2023 | [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) |
| 42 | **RT-2** | *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* | A. Brohan et al. (Google DeepMind) | CoRL 2023 | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) |
| 43 | **Octo** | *Octo: An Open-Source Generalist Robot Policy* | Octo Model Team (UC Berkeley / Stanford / CMU / DeepMind) | RSS 2024 | [arXiv:2405.12213](https://arxiv.org/abs/2405.12213) |
| 44 | **OpenVLA** | *OpenVLA: An Open-Source Vision-Language-Action Model* | M. J. Kim, K. Pertsch, S. Karamcheti et al. (Stanford / UC Berkeley / TRI) | CoRL 2024 | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| 45 | **RDT-1B** | *RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation* | S. Liu, L. Wu, B. Li et al. (Tsinghua Univ.) | ICLR 2025 | [arXiv:2410.07864](https://arxiv.org/abs/2410.07864) |
| 46 | **$\pi_0$** | *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* | Physical Intelligence | RSS 2025 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 47 | **CogACT** | *CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation* | Q. Li, Y. Liang, Z. Wang et al. (MSRA & Tsinghua) | Preprint nov. 2024 | [arXiv:2411.19650](https://arxiv.org/abs/2411.19650) |
| 48 | **FAST** | *FAST: Efficient Action Tokenization for Vision-Language-Action Models* | K. Pertsch, K. Stachowicz, B. Ichter, D. Driess, S. Nair, Q. Vuong, O. Mees, C. Finn, S. Levine (Physical Intelligence / UC Berkeley / Stanford) | RSS 2025 | [arXiv:2501.09747](https://arxiv.org/abs/2501.09747) |
| 49 | **FQL** | *Flow Q-Learning* | S. Park, Q. Li, S. Levine (UC Berkeley) | ICML 2025 | [arXiv:2502.02538](https://arxiv.org/abs/2502.02538) |
| 50 | **OpenVLA-OFT** | *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success* | M. J. Kim, C. Finn, P. Liang (Stanford) | RSS 2025 | [arXiv:2502.19645](https://arxiv.org/abs/2502.19645) |
| 51 | **Helix** | *Helix: A Vision-Language-Action Model for Generalist Humanoid Control* | Figure AI | Publicación técnica feb. 2025 | Lanzamiento oficial de Figure AI (sin ID de arXiv) |
| 52 | **GR00T N1** | *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots* | NVIDIA Research (L. Fan, Y. Zhu et al.) | Preprint mar. 2025 | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) |
| 53 | **$\pi_{0.5}$** | *$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization* | Physical Intelligence | CoRL 2025 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) |
| 54 | **ReinFlow** | *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* | T. Zhang, C. Yu, S. Su, Y. Wang (CMU / Tsinghua / UT Austin) | NeurIPS 2025 | [arXiv:2505.22094](https://arxiv.org/abs/2505.22094) |
| 55 | **SmolVLA** | *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* | M. Shukor, R. Cadene, T. Wolf et al. (Hugging Face & Sorbonne Univ.) | Preprint jun. 2025 | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) |
| 56 | **RTC** | *Real-Time Execution of Action Chunking Flow Policies* | Physical Intelligence | NeurIPS 2025 | [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) |
| 57 | **V-JEPA 2** | *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* | M. Assran et al. (Meta FAIR) | Preprint jun. 2025 | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |
| 58 | **InternVLA-M1** | *InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy* | Shanghai AI Laboratory (InternRobotics) | Preprint oct. 2025 | [arXiv:2510.13778](https://arxiv.org/abs/2510.13778) |
| 59 | **InternVLA-N1** | *Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation* | Shanghai AI Laboratory (InternRobotics) | Preprint dic. 2025 | [arXiv:2512.08186](https://arxiv.org/abs/2512.08186) |

---

## 3. Parte I — Reconocimiento del habla (ASR), DSP espectral y transductores en streaming

### 3.1 Token-and-Duration Transducer (TDT / NVIDIA Parakeet-TDT)

- **Cita del artículo**: Hainan Xu, Fei Jia, Somshubra Majumdar, He Huang, Shinji Watanabe, Boris Ginsburg (NVIDIA & CMU), *"Efficient Sequence Transduction by Jointly Predicting Tokens and Durations"*, ICML 2023, [arXiv:2304.06795](https://arxiv.org/abs/2304.06795).
- **Idea clave y matemáticas**: El RNN-T estándar avanza el índice de fotograma del codificador acústico estrictamente mediante $t \leftarrow t + 1$ al emitir un blanco y $t \leftarrow t$ al emitir una etiqueta, obligando a cada fotograma de silencio o vocal estacionaria a ejecutar una evaluación de la red conjunta. TDT desacopla la red conjunta en dos cabezales condicionalmente independientes sobre tokens $v \in \mathcal{V} \cup \{\varnothing\}$ y duraciones candidatas $d \in \mathcal{D} \subset \mathbb{Z}_{\ge 0}$:
  $$P(v, d \mid t, u) = P_{\text{tok}}(v \mid t, u)\, P_{\text{dur}}(d \mid t, u)$$
  La recursión directa exacta en espacio logarítmico sobre el retículo $(T+1) \times (U+1)$ suma sobre saltos de blanco multifotograma ($d > 0$) y emisiones de etiqueta ($d \ge 0$):
  $$\alpha(t', u) = \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{>0}}} \big[\alpha(t, u) + \log P_{\text{tok}}(\varnothing \mid t, u) + \log P_{\text{dur}}(d \mid t, u)\big] \;\oplus\; \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{\ge 0}}} \big[\alpha(t, u-1) + \log P_{\text{tok}}(y_u \mid t, u-1) + \log P_{\text{dur}}(d \mid t, u-1)\big]$$
  donde $\oplus$ denota `log_add_exp`. En inferencia, emitir el token $v$ con una duración predicha $d > 0$ salta directamente $d - 1$ fotogramas intermedios, logrando una aceleración de decodificación ASR de hasta $2.82\times$.

#### Objeto 1: `tdt_transducer_forward_loss` (`synop-compute`)
- **Ubicación**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (kernel en `crates/synop-compute/src/kernels/multimodal_frontier_cpu.rs::cpu_tdt_transducer_forward_loss_slice`).
- **Firma**: `pub fn tdt_transducer_forward_loss(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, targets: &[Vec<u32>], input_lengths: &[usize], durations: &[usize], blank_id: u32) -> ComputeResult<f32>`.
- **Formas de tensores e invariantes**:
  - `token_logits: [B, T, U+1, V]` (`F32`, contiguo, estrictamente finito) y `duration_logits: [B, T, U+1, D_dur]` (`F32`, coincidiendo en `[B, T, U+1]`).
  - `durations` debe ser no vacío, coincidir con `D_dur` y contener al menos un $d > 0$ para que las transiciones de blanco garanticen el avance.
  - Rechaza `blank_id >= V`, `input_lengths[b] == 0 || > T`, etiquetas objetivo `>= V` o iguales a `blank_id`, logits no finitos y estados terminales inalcanzables `(T_b, U_b)`.
  - Acumula la tabla de programación dinámica $\alpha$ en espacio logarítmico `f64` mediante `log_softmax_into_f64` y `log_add_exp_f64` estabilizados, devolviendo la NLL media del lote acotada a $\ge 0.0$.
- **Exposición FFI (los 7 lenguajes)**: `synop_tdt_transducer_forward_loss` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.tdt_transducer_forward_loss`, TypeScript `compute.tdtTransducerForwardLoss`, C99/C++20 `synop::compute::tdt_transducer_forward_loss`, C# `SynopCompute.TdtTransducerForwardLoss`, Java 23 `Compute.tdtTransducerForwardLoss`, Go `synop.TdtTransducerForwardLoss`.

#### Objeto 2: `tdt_greedy_decode` (`synop-compute`)
- **Ubicación**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (kernel `cpu_tdt_greedy_decode_slice`).
- **Firma**: `pub fn tdt_greedy_decode(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, durations: &[usize], blank_id: u32, max_symbols_per_step: usize) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)>`.
- **Invariantes y seguridad de latencia**:
  - Recibe logits de una sola locución `[T, V]` y `[T, D_dur]` y devuelve `(emitted_tokens, frame_timestamps, frames_skipped)`.
  - **Garantía de avance en blanco**: si `argmax(token_logits[t]) == blank_id` y `argmax(duration_logits[t])` selecciona $d = 0$, el decodificador elige automáticamente la duración positiva $d > 0$ con mayor puntuación, evitando bucles de decodificación infinitos.
  - **Cota de emisiones de duración cero**: las emisiones consecutivas no blancas con $d = 0$ en un mismo fotograma $t$ se limitan a `max_symbols_per_step >= 1`, tras lo cual se fuerza `t += 1`.
  - Registra exactamente `frames_skipped += next_t - t - 1` cada vez que un paso salta fotogramas.
- **Exposición FFI (los 7 lenguajes)**: `synop_tdt_greedy_decode` -> Rust, Python `synop.compute.tdt_greedy_decode`, TypeScript `compute.tdtGreedyDecode`, C99/C++20 `synop::compute::tdt_greedy_decode`, C# `SynopCompute.TdtGreedyDecode`, Java 23 `Compute.tdtGreedyDecode`, Go `synop.TdtGreedyDecode`.

#### Objeto 3: `TdtTransducerHead` (`synop-audio`)
- **Ubicación**: `crates/synop-audio/src/streaming_tdt.rs`.
- **Campos**: `enc_dim`, `pred_dim`, `joint_dim`, `vocab_size`, `num_durations: usize`; `enc_proj`, `pred_proj`, `token_proj`, `duration_proj: Linear`; `init_pred_state: DenseTensor` (estado inicial BOS/blanco `[1, 1, D_pred]`).
- **Métodos y traits**:
  - `new(ctx, enc_dim, pred_dim, joint_dim, vocab_size, num_durations, rng)` — inicialización determinista con `SplitMix64`, rechaza dimensiones nulas.
  - `forward_joint(ctx, enc_out, pred_out)` — calcula `tanh(enc_proj(enc_out)[:, :, None, :] + pred_proj(pred_out)[:, None, :, :])` mediante `binary_broadcast(Add)` + `activation(Tanh)` de L1, proyectando hacia `(token_logits [B, T, U+1, V], duration_logits [B, T, U+1, D_dur])`.
  - `compute_loss(...)` — ejecuta `forward_joint` y delega directamente en `tdt_transducer_forward_loss` de L1.
  - `greedy_decode_utterance(...)` y `greedy_decode_with_pred_state(...)` — aceptan `[T, D_enc]` o `[1, T, D_enc]`, ejecutan `forward_joint` frente a `init_pred_state` o a un estado explícito `[1, 1, D_pred]`, y delegan directamente en `tdt_greedy_decode`.
  - Implementa `synop_nn::Module` (`param_refs`, `param_muts`, `named_parameters`).
- **Exposición FFI**: Módulo L3 nativo en Rust (consumido por `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel`); sus kernels subyacentes de L1 `tdt_transducer_forward_loss` y `tdt_greedy_decode` están expuestos en los 7 lenguajes.

---

### 3.2 CTC y RNN-Transducer (Graves 2006 / Graves 2012)

- **Citas de artículos**:
  - Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber, *"Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks"*, ICML 2006.
  - Alex Graves, *"Sequence Transduction with Recurrent Neural Networks"*, ICML 2012 Workshop, [arXiv:1211.3711](https://arxiv.org/abs/1211.3711).
- **Idea clave y matemáticas**: CTC elimina la presegmentación a nivel de fotograma mediante una aplicación de colapso aumentada con blancos $\mathcal{B}$ y marginalización directa-inversa sobre distribuciones de fotogramas `[T, B, V]` bajo independencia condicional. RNN-T elimina el supuesto de independencia condicional de CTC emparejando un codificador de transcripción acústica $f_t$ con una red autorregresiva de predicción de etiquetas $g_u$ dentro de un retículo conjunto $J(t, u) \in \mathbb{R}^{V}$ y calculando probabilidades exactas hacia adelante ($\alpha$) y hacia atrás ($\beta$) para alineación en streaming:
  $$\frac{\partial (-\log P(\mathbf{y}|\mathbf{x}))}{\partial \text{logit}_{t,u,v}} = \frac{e^{\alpha(t,u)+\beta(t,u)}}{P(\mathbf{y}|\mathbf{x})}\, p(v|t,u) - \mathbb{1}[v=\varnothing]\,\gamma_\varnothing(t,u) - \mathbb{1}[v=y_{u+1}]\,\gamma_y(t,u)$$

#### Objeto 4: `ctc_loss_fwd_bwd` (`synop-compute`)
- **Ubicación**: `crates/synop-compute/src/specialized_ops.rs`.
- **Firma**: `pub fn ctc_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[Vec<u32>], blank: u32) -> ComputeResult<(f32, DenseTensor)>`.
- **Invariantes**: Espera logits 3D `[T, B, V]`; ejecuta programación dinámica exacta directa-inversa en espacio logarítmico `f64`, aplica `assert_finite_if_strict` sobre la pérdida escalar y el tensor de gradiente `dlogits`, y se conecta limpiamente con el autograd de `synop-math` (`Tape::ctc_loss`).
- **Exposición FFI**: `synop_compute_ctc_loss_fwd_bwd` (`crates/synop-ffi/src/compute/extra_ops.rs`) -> Rust, Python, TypeScript (`compute_ctc_loss_fwd_bwd`), C99/C++20, C# (`SynopCompute.CtcLossFwdBwd`), Java 23 Panama FFM (invocable mediante cabecera C99 en Go).

#### Objeto 5: `rnnt_loss_fwd_bwd` (`synop-compute::domains::audio`, reexportado en `synop-audio::dsp`)
- **Ubicación**: `crates/synop-compute/src/domains/audio.rs`.
- **Firma**: `pub fn rnnt_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[i32], logit_lens: &[i32], target_lens: &[i32], blank_id: i32) -> ComputeResult<(f32, DenseTensor)>`.
- **Invariantes y ejecución**: Valida `[B, T, U, V]` 4D, `targets.len() == B * (U - 1)` y `0 <= blank_id < V`. Se ejecuta nativamente en CUDA mediante el kernel NVRTC compilado `synop_rnnt_fwd_bwd_f32` (con tablas de programación dinámica `d_alpha`/`d_beta` en dispositivo `F64`) y ruta de referencia exacta en CPU `f64`, devolviendo `(batch_mean_loss, grad_logits)`.
- **Exposición FFI**: `synop_audio_rnnt_loss_fwd_bwd` (`crates/synop-ffi/src/audio/dsp.rs`) -> Rust, Python, TypeScript, C99/C++20, C#, Java 23.

#### Objeto 6: `RnntTransducerModel` (`synop-audio::models`)
- **Ubicación**: `crates/synop-audio/src/models.rs`.
- **Campos**: `d_model`, `joint_dim`, `vocab_size`, `blank_id: usize`; `enc_proj: Linear`, `pred_embed: Embedding`, `pred_proj: Linear`, `joint_out: Linear`.
- **Métodos y traits**:
  - `forward_joint(ctx, enc_frames, pred_tokens, batch, u_len)` — `binary_broadcast(Add)` + `activation(Tanh)` + `joint_out` 100% residente en dispositivo produciendo `[B, T, U, V]` con cero copias D2H.
  - `compute_rnnt_loss(...)` — antepone el token BOS `blank_id` para construir las entradas de predicción `[B, U]` e invoca `rnnt_loss_fwd_bwd`.
  - `greedy_decode(ctx, enc_frames, max_symbols_per_step)` — decodificación voraz en streaming síncrona por fotograma con rechazo estricto de logits no finitos y número acotado de emisiones por fotograma (`max_symbols_per_step.max(1)`).
  - Implementa `Module` y `PortModule` (con inyección LoRA/cuantización `ParamOverlay`).
- **Exposición FFI**: `synop_audio_rnnt_model_{new,free,forward_joint,greedy_decode}` (`crates/synop-ffi/src/audio/models_catalog.rs`, manejador opaco `SynopAudioRnntModelHandle`) -> Rust, Python (`synop.audio.RnntTransducerModel`), TypeScript (`audio.RnntTransducerModel`), C99/C++20, C#, Java 23.

---

### 3.3 Conformer, frontends DSP espectrales, SpecAugment y Fast Griffin-Lim

- **Citas de artículos**:
  - Anmol Gulati et al. (Google), *"Conformer: Convolution-augmented Transformer for Speech Recognition"*, Interspeech 2020, [arXiv:2005.08100](https://arxiv.org/abs/2005.08100).
  - Daniel S. Park et al. (Google Brain), *"SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition"*, Interspeech 2019, [arXiv:1904.08779](https://arxiv.org/abs/1904.08779).
  - Daniel W. Griffin & Jae S. Lim, *"Signal Estimation from Modified Short-Time Fourier Transform"*, IEEE Trans. ASSP 1984; Nathanaël Perraudin, Peter Balazs, Peter L. Søndergaard, *"A Fast Griffin-Lim Algorithm"*, IEEE WASPAA 2013.
  - Alec Radford et al. (OpenAI), *"Robust Speech Recognition via Large-Scale Weak Supervision"* (Whisper), ICML 2023, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356).
- **Idea clave y matemáticas**:
  - **Bloque Macaron de Conformer**: Encapsula la autoatención multicabezal global (MHSA) y la convolución local en profundidad con compuertas entre dos redes feed-forward de medio paso:
    $$\tilde{x} = x + \tfrac{1}{2}\operatorname{FFN}_1(x), \quad x' = \tilde{x} + \operatorname{MHSA}(\tilde{x}), \quad x'' = x' + \operatorname{Conv}(x'), \quad y = \operatorname{Norm}\!\left(x'' + \tfrac{1}{2}\operatorname{FFN}_2(x'')\right)$$
  - **Recuperación de fase con momento Fast Griffin-Lim**: Acelera la proyección alternante de magnitud STFT/iSTFT mediante extrapolación inercial $\tilde{c}_k = \mathcal{S}(x_k) - \frac{\mu}{1+\mu} c_{k-1}$ seguida de normalización de fase unitaria $c_{k+1} = M \odot \tilde{c}_k / \|\tilde{c}_k\|$.

#### Objeto 7: `ConformerBlock` (`synop-audio::models`)
- **Ubicación**: `crates/synop-audio/src/models.rs`.
- **Campos**: `d_model`, `num_heads`, `conv_kernel: usize`; `ffn1_up`, `ffn1_down`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `conv_pw1` (`D -> 2D` para GLU), `conv_dw: DenseTensor` (`[D, K]`), `conv_pw2`, `ffn2_up`, `ffn2_down: Linear`; `norm_ffn1`, `norm_attn`, `norm_conv`, `norm_ffn2`, `norm_final: RmsNorm`.
- **Invariantes y ejecución**: Exige `d_model % num_heads == 0` y `conv_kernel` impar (relleno simétrico `K / 2`). Todo el paso hacia adelante (`forward_infer` / `forward_infer_with_overlay`) es 100% residente en dispositivo usando `sdpa`, `scale_inplace_f32(0.5)`, `conv1d(..., groups = d_model)`, `activation(Sigmoid/Silu)` de L1 y soporte LoRA mediante `ParamOverlay`. Implementa `Module` y `PortModule`.
- **Exposición FFI**: `synop_audio_conformer_block_{new,free,forward}` (`SynopAudioConformerBlockHandle`) -> Rust, Python (`synop.audio.ConformerBlock`), TypeScript (`audio.ConformerBlock`), C99/C++20, C# (`SynOP.Domains.ConformerBlock`), Java 23.

#### Objeto 8: Conjunto de kernels DSP de audio de Capa 1 (`synop-compute::domains::audio` + `special_domain_ops::spectral` + `synop-audio::dsp`)
- **Ubicación**: `crates/synop-compute/src/domains/audio.rs`, `crates/synop-compute/src/special_domain_ops/spectral.rs`, reexportado en `crates/synop-audio/src/dsp.rs`.
- **Primitivas y tipos implementados**:
  - **STFT / iSTFT**: `stft`, `istft` (normalización COLA de ventana al cuadrado), `StftPadMode` (`Reflect`, `ConstantZero`), `StftConfig` (`n_fft`, `hop_length`, `window`, `center`, `pad_mode`, `normalized`), `stft_ex`, `istft_ex` (recorte exacto de relleno centrado a `orig_len`), `stft_batch`, `istft_batch` (paralelo en CPU multinúcleo sobre el lote).
  - **Mel y cepstral**: `MelScaleKind` (`Htk`, `Slaney`), `mel_filterbank_matrix`, `mel_filterbank_ex` (con normalización opcional de área de Slaney $2 / (f_r - f_l)$), `log_mel_spectrogram`, `DbScaleKind` (`Power` $10\log_{10}$, `Magnitude` $20\log_{10}$), `amplitude_to_db` (con piso `amin` y recorte `top_db`), `dct_ii_matrix` (DCT-II ortonormal), `mfcc`, `compute_deltas` (regresión lineal $\Delta / \Delta\Delta$), `cmvn_normalize` (normalización de media y varianza por locución en `f64`).
  - **Vocoding, remuestreo y compansión**: `griffin_lim` (momento Fast Griffin-Lim $\mu \in [0, 0.99]$ con fase inicial aleatoria determinista mediante `PhiloxSampler`), `resample_sinc` (remuestreador sinc antialiasing con ventana Kaiser-Bessel $I_0$), `preemphasis` ($y_n = x_n - \alpha x_{n-1}$), `mu_law_encode` / `mu_law_decode` (compansión ITU-T G.711).
  - **Aumento de datos y Phase Vocoder**: `spec_augment` (`FrequencyMasking` + `TimeMasking` con semilla Philox), `spec_augment_batch` (añade `TimeWarping` lineal a trozos por elemento del lote), `time_stretch_complex` (Phase Vocoder preservando el tono), `pitch_shift_waveform` (estiramiento Phase Vocoder + remuestreo sinc).
- **Exposición FFI**: Los 24 kernels DSP se exportan como `synop_audio_*` en `crates/synop-ffi/src/audio/dsp.rs` con `SynopAudioStftConfig` (`20 B`, `align(4)`) y `SynopAudioCatalog` (`72 B`, `align(4)`) de tamaño bloqueado.

#### Objeto 9: Objetos de frontend acústico y vocoder de Capa 3 (`synop-audio::frontend`)
- **Ubicación**: `crates/synop-audio/src/frontend.rs`.
- **Structs**:
  - `LogMelFrontend` (`whisper_default()` configura `16_000 Hz`, `n_fft = 400`, `hop_length = 160`, `n_mels = 80`, `eps = 1e-6`; `extract(ctx, pcm) -> [T, n_mels]`).
  - `MfccFrontend` (`speech_16k()` configura `16_000 Hz`, `n_mels = 40`, `n_mfcc = 13`, `preemphasis_coeff = 0.97`, `include_deltas = true` -> `out_dim() = 39`; `extract`).
  - `SpectrogramController` (`stft: StftConfig`, `power: f32`; `spectrogram_batch`).
  - `SpecAugmentTransform`, `GriffinLimVocoder`, `SincResampler`, `MuLawCodec`, `TimeStretchTransform`, `PitchShiftTransform`, `CmvnTransform`.
- **Exposición FFI**: Los 10 structs de frontend/vocoder se exponen como manejadores opacos (`SynopAudioLogMelFrontendHandle`, ..., `SynopAudioTimeStretchTransformHandle`) en `crates/synop-ffi/src/audio/frontends.rs` para Rust, Python, TypeScript, C99/C++20, C# y Java 23.

---

### 3.4 Moonshine y Moonshine v2 — ASR en streaming con ventana deslizante ergódica

- **Citas de artículos**:
  - Nat Jeffries, Evan King, Manjunath Kudlur, Guy Nicholson, James Wang, Pete Warden (Useful Sensors), *"Moonshine: Speech Recognition for Live Transcription and Voice Commands"*, 2024, [arXiv:2410.15608](https://arxiv.org/abs/2410.15608).
  - Useful Sensors / Moonshine AI, *"Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications"*, feb. 2026, [arXiv:2602.12241](https://arxiv.org/abs/2602.12241).
- **Idea clave y matemáticas**: Whisper rellena todas las entradas a ventanas fijas de 30 segundos con incrustaciones posicionales absolutas; Moonshine v1 sustituyó las posiciones absolutas por RoPE 1D para audio de longitud variable, y Moonshine v2 reemplazó la autoatención completa cuadrática $O(T^2)$ por una **atención causal de ventana deslizante ergódica** de ancho fijo $W$:
  $$\text{Attn}(q_t) = \sum_{j = \max(0, t - W + 1)}^{t} \operatorname{softmax}_j\!\left(\frac{\langle \operatorname{RoPE}(q_t, t),\, \operatorname{RoPE}(k_j, j)\rangle}{\sqrt{d_h}}\right) v_j$$
  Dado que cada consulta depende estrictamente de los últimos $W$ fotogramas de clave/valor rotados, el codificador se vuelve invariante a traslaciones ("ergódico") con memoria constante $O(W \cdot d_{\text{model}})$ y un TTFT independiente de la longitud de la locución, manteniéndose además consistente a nivel de bit entre fragmentaciones arbitrarias en streaming y pasadas offline causales completas.

#### Objeto 10: `ErgodicEncoderState` y `ErgodicSlidingWindowEncoder` (`synop-audio::streaming_tdt`)
- **Ubicación**: `crates/synop-audio/src/streaming_tdt.rs`.
- **Campos y métodos de `ErgodicEncoderState`**: `k_ring: Vec<f32>`, `v_ring: Vec<f32>`, `frames_seen: usize`; `new()`, `cached_frames(d_model) -> usize`.
- **Campos de `ErgodicSlidingWindowEncoder`**: `d_model`, `num_heads`, `d_ff`, `window_size: usize`, `rope_theta: f32`; `norm1`, `norm2: RmsNorm`; `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj: Linear`.
- **Métodos e invariantes**:
  - `new(...)` (`rope_theta = 10_000.0`) y `new_with_rope_theta(...)` — requieren `d_model % num_heads == 0`, `head_dim` par para RoPE 1D, `rope_theta > 0` finito y `window_size > 0`.
  - `forward_streaming_chunk(ctx, chunk: [1, C, D], state)` — valida `state.k_ring.len() == min(frames_seen, window_size) * D`, aplica Pre-RMSNorm, rota `Q`/`K` en el desplazamiento absoluto de flujo `prev_seen` mediante `synop_compute::rope` de L1, concatena la cola histórica del anillo + el nuevo fragmento, ejecuta atención de ventana deslizante exacta con acumulación `f64` sobre `[max(0, p_q + 1 - W), p_q]`, recorta y aplica `shrink_to(window_size * d)` a ambos anillos KV, y aplica la FFN residual SwiGLU (`synop_compute::swiglu`).
  - `forward_full_causal(ctx, full: [B, T, D])` — pasada causal de ventana deslizante offline con idéntico `window_size`. Verificado unitariamente para coincidir con particiones arbitrarias regulares e irregulares de fragmentos en streaming (`C = 4`, `C = 3+5+8`) con una diferencia absoluta máxima `< 1e-4` y fuga estrictamente nula del fotograma `0` al fotograma `>= window_size`.
  - Implementa `Module`.
- **Garantía de latencia y memoria en streaming**: Acota estrictamente `k_ring.len() <= window_size * d_model` y `v_ring.len() <= window_size * d_model` a lo largo de flujos de audio arbitrariamente largos (`shrink_to` evita la deriva del pico de memoria del asignador).
- **Exposición FFI**: Módulo L3 nativo en Rust; conectado directamente dentro de `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`).

---

### 3.5 ASR unificado offline-streaming: destilación de consistencia, cambio con un único checkpoint y RL de WER negativo

- **Citas de artículos**:
  - NVIDIA, *"Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition"*, 2023–2024, [arXiv:2312.17279](https://arxiv.org/abs/2312.17279).
  - NVIDIA, *"Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization"* (MCR-RNNT), abr. 2026, [arXiv:2604.19079](https://arxiv.org/abs/2604.19079).
  - Alibaba (Qwen & Tongyi AI Lab), *"Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition"*, mar. 2026, [arXiv:2603.11123](https://arxiv.org/abs/2603.11123).
  - Qwen Team (Alibaba), *"Qwen3-ASR Technical Report"*, ene. 2026, [arXiv:2601.21337](https://arxiv.org/abs/2601.21337).
  - Xiaohongshu Inc., *"FireRedASR"* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350)) y *"FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System"* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)).
- **Idea clave y matemáticas**: Servir un único checkpoint unificado tanto para transcripción offline de contexto completo y alta precisión como para streaming de baja latencia exige cerrar la brecha de precisión offline frente a streaming durante el entrenamiento y gestionar cambios de modo en vivo + detección de fin de locución VAD (*endpointing*) + interrupciones (*barge-in*) en tiempo de serving. La destilación de consistencia minimiza la divergencia escalada por temperatura entre los logits por fotograma del estudiante en streaming $z_s$ y los logits del maestro offline congelado de contexto completo $z_t$, opcionalmente anclados mediante objetivos CE/CTC alineados por fotograma $y_f$:
  $$\mathcal{L}_{\text{cons}} = w_{\text{distill}} \cdot \frac{T^2}{|\mathcal{M}|} \sum_{f \in \mathcal{M}} D\!\left(p_s^{(T)}(f) \,\|\, p_t^{(T)}(f)\right) + w_{\text{ce}} \cdot \frac{1}{|\mathcal{M}_y|} \sum_{f \in \mathcal{M}_y} \big(-\log p_s^{(1)}(y_f \mid f)\big)$$
  donde $D$ abarca Forward KL, Reverse KL, JSD generalizada ($\beta$) o Skew KL ($\alpha$). Para el postentrenamiento ASR con RLVR (al estilo Qwen3-ASR / FireRedASR2S), la tasa de error de palabras negativa verificable ($-\text{WER}$) proporciona supervisión exacta a nivel de secuencia sin un modelo de recompensa aprendido.

#### Objeto 11: `UnifiedAsrStreamController`, `AsrStreamSession` y `AsrExecutionMode` (`synop-serve`)
- **Ubicación**: `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **Verificación de nomenclatura**: En el runtime de Capa 5 de SynOP, el enum del modo de ejecución se denomina **`AsrExecutionMode`** (en lugar de `AsrDecodeMode`), con las variantes:
  - `AsrExecutionMode::OfflineFullContext` — contexto acústico completo sin desalojo de ventana deslizante.
  - `AsrExecutionMode::StreamingLowLatency { chunk_ms: u32, right_lookahead_frames: usize, ergodic_window_frames: usize }` — valida `chunk_ms > 0`, `ergodic_window_frames > 0` y `right_lookahead_frames <= ergodic_window_frames`.
- **Structs y enums de soporte**:
  - `AsrVadState` (`Silence`, `SpeechActive`, `EndpointDetected`)
  - `AcousticFrame` (`frame_idx`, `features: Vec<f32>`, `rms_energy`, `is_speech`)
  - `TdtEmittedToken` (`token_id`, `start_frame`, `duration_skip`)
  - `AsrFramePushReport` (`frames_pushed`, `buffered_frames`, `total_frames_ingested`, `speech_frames_in_batch`, `endpoint_triggered`, `vad_state`, `latest_rms_energy`)
  - `AsrControllerTelemetry` (`active_sessions`, `total_buffered_frames`, `total_emitted_tokens`, `total_barge_in_rollbacks`, `total_endpoint_events`)
- **Métodos y garantías**:
  - `AsrStreamSession::set_mode(new_mode)` — cambio en vivo con un único checkpoint; la transición hacia `StreamingLowLatency` desaloja inmediatamente fotogramas antiguos de modo que `buffered_frame_count() <= ergodic_window_frames`.
  - `push_acoustic_frames(frames)` — valida fotogramas finitos no vacíos, calcula la energía RMS por fotograma, actualiza el detector de fin de locución VAD con retención (*hangover*, `DEFAULT_VAD_HANGOVER_FRAMES = 3`, configurable mediante `with_vad_hangover_frames`) y aplica el límite de ventana deslizante ergódica en modo streaming.
  - `commit_tdt_step(token_id, duration_skip)` y `commit_tdt_blank(duration_skip >= 1)` — avanzan `frame_cursor` con aritmética comprobada, rechazando avances más allá de `total_frames_ingested`, y registran `mean_tdt_duration_skip()`.
  - `snapshot_cursor() -> u64` y `rollback_barge_in(snapshot_id)` — instantánea y reversión atómica Copy-on-Write (`Arc<Vec<AcousticFrame>>`) del modo, cursor, tokens emitidos, estado VAD, contador de retención, contadores TDT y búfer acústico ante interrupciones (*barge-in*) del usuario; los ID de instantánea inválidos devuelven `ServeError::SnapshotNotFound`.
  - `UnifiedAsrStreamController` gestiona ciclos de vida multisesión (`open_session`, `open_session_with_mode`, `close_session`, `set_mode`, `push_acoustic_frames`, `commit_tdt_step`, `snapshot_cursor`, `rollback_barge_in`, `telemetry`) bajo `INV-5` estricto (cero importaciones de Capa 6).
- **Exposición FFI**: Controlador de inferencia pura en Capa 5 nativo en Rust; integrado dentro de `SynOP-Serve::modalities::audio_stream::AudioStreamEngine`.

#### Objeto 12: `OfflineStreamingConsistencyTrainer`, `AsrConsistencyConfig` y `asr_consistency_sequence_step` (`synop-framework::distill`)
- **Ubicación**: `crates/synop-framework/src/distill/asr_consistency.rs`.
- **Campos de `AsrConsistencyConfig`**: `temperature: f64` (`2.0`), `divergence: OpdDivergenceKind` (`ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`), `distill_weight: f64` (`1.0`), `ce_weight: f64` (`0.5`), `streaming_chunk_ms: f64` (`160.0`), `blank_token_id: Option<usize>`.
- **Funciones y entrenador**:
  - `asr_consistency_sequence_step(streaming_logits, offline_logits, target_tokens, frame_mask, cfg) -> FrameworkResult<AsrConsistencyStepOutput>` y el envoltorio de fotograma único `asr_consistency_frame_step`.
  - Calcula la pérdida de divergencia escalada por $T^2$ de Hinton, pérdida CE/CTC por fotograma opcional sin escalar, gradientes analíticos exactos `d_student_logits[frame][vocab]` (factorizando la regla de la cadena de temperatura $T = T^2 \cdot \frac{1}{T}$), `top1_agreement` global y `non_blank_top1_agreement` cuando `blank_token_id` está configurado.
  - `OfflineStreamingConsistencyTrainer` envuelve telemetría multipaso con estado (`total_steps`, `total_active_frames`, `mean_loss`, `mean_distill_loss`, `mean_ce_loss`, `mean_top1_agreement`, `last_total_loss`, `reset_telemetry`) y emite `TrainEvent::StepEnd` mediante `CallbackChain`.
- **Invariantes**: Destilación pura sin RL (`crate::distill`); rechaza lotes vacíos, entradas no finitas, `temperature <= 0`, pesos negativos, `blank_token_id` o `target_token` fuera de rango y parámetros JSD/Skew inválidos.
- **Exposición FFI**: Entrenador de destilación de Capa 6 nativo en Rust.

#### Objeto 13: `negative_wer_reward` (`synop-framework::rl`)
- **Ubicación**: `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **Firma**: `pub fn negative_wer_reward(reference_words: &[&str], hypothesis_words: &[&str]) -> f64`.
- **Matemáticas y casos límite**: Distancia de edición de palabras de Levenshtein exacta en tiempo $O(|R| \cdot |H|)$ y espacio $O(|H|)$ que devuelve $-\text{WER} = -\frac{S + D + I}{\max(|R|, 1)} \in (-\infty, 0.0]$:
  - Ambas vacías o coincidencia exacta $\rightarrow 0.0$.
  - Referencia vacía, hipótesis no vacía $\rightarrow -|H|$.
  - Referencia no vacía, hipótesis vacía $\rightarrow -1.0$.
  - El exceso de inserciones puede producir recompensas estrictamente inferiores a $-1.0$, penalizando fielmente las transcripciones alucinadas en los rollouts de GRPO.
- **Exposición FFI (los 7 lenguajes)**: `synop_negative_wer_reward` (`crates/synop-ffi/src/rl/multimodal_training.rs`) -> Rust, Python `synop.rl.negative_wer_reward`, TypeScript `rl.negativeWerReward`, C99/C++20 `synop::rl::negative_wer_reward`, C# `RlOps.NegativeWerReward`, Java 23 `Rl.negativeWerReward`, Go `synop.NegativeWerReward`.

---

## 4. Parte II — Códecs de audio neuronales, voz full-duplex y generación / postentrenamiento de audio

### 4.1 Cuantización vectorial residual y cuantización escalar finita (SoundStream / EnCodec / FSQ)

- **Citas de artículos**:
  - Neil Zeghidour et al. (Google Research), *"SoundStream: An End-to-End Neural Audio Codec"*, IEEE/ACM TASLP 2021, [arXiv:2107.03312](https://arxiv.org/abs/2107.03312).
  - Alexandre Défossez et al. (Meta AI), *"High Fidelity Neural Audio Compression"* (EnCodec), TMLR 2023, [arXiv:2210.13438](https://arxiv.org/abs/2210.13438).
  - Fabian Mentzer et al. (Google DeepMind), *"Finite Scalar Quantization: VQ-VAE Made Simple"*, ICLR 2024, [arXiv:2309.15505](https://arxiv.org/abs/2309.15505).
- **Idea clave y matemáticas**:
  - **RVQ**: Cuantiza iterativamente los vectores residuales a lo largo de $Q$ etapas ($r_0 = z$, $k_q = \arg\min_k \|r_q - e_{q,k}\|_2^2$, $r_{q+1} = r_q - e_{q,k_q}$, $\hat{z} = \sum_{q=0}^{Q-1} e_{q,k_q}$) con actualizaciones EMA del libro de códigos y MSE medio de compromiso $\mathcal{L}_{\text{commit}}$.
  - **FSQ**: Elimina por completo el colapso del libro de códigos y las pérdidas de compromiso comprimiendo cada coordenada $j$ en $\operatorname{round}\!\big(\tanh(z_j) \cdot \frac{L_j - 1}{2}\big)$ y codificando el hipercubo biyectivamente como $c = \sum_j i_j \prod_{m < j} L_m$.

#### Objeto 14: `ResidualVectorQuantizer` (`synop-audio::models`)
- **Ubicación**: `crates/synop-audio/src/models.rs`.
- **Campos**: `num_quantizers`, `codebook_size`, `dim: usize`, `ema_decay: f32`, `codebooks: Vec<Vec<f32>>`, `ema_counts: Vec<Vec<f32>>`.
- **Métodos**: `new(...)`, `quantize(&mut self, ctx, x: [N, dim], update_ema: bool) -> ComputeResult<(DenseTensor, Vec<Vec<usize>>, f32)>` (búsqueda del vecino más cercano en paralelo mediante pool de hilos de CPU por etapa + actualización EMA opcional del libro de códigos + pérdida media de compromiso), `decode_codes(ctx, codes) -> ComputeResult<DenseTensor>`.
- **Exposición FFI**: `synop_audio_rvq_{new,free,num_quantizers,quantize,decode_codes}` (`SynopAudioRvqHandle`) -> Rust, Python (`synop.audio.ResidualVectorQuantizer`), TypeScript (`audio.ResidualVectorQuantizer`), C99/C++20, C#, Java 23.

#### Objeto 15: `FsqQuantizer` (`synop-audio::models`)
- **Ubicación**: `crates/synop-audio/src/models.rs`.
- **Campos**: `levels: Vec<usize>` (todos $\ge 2$), `basis: Vec<usize>`, `codebook_size: usize`.
- **Métodos y traits**: `new(levels)`, `quantize(ctx, z: [N, D]) -> (quantized, flat_codes)` (`tanh` + redondeo + índice de base mixta en paralelo en CPU multinúcleo), `decode_codes(ctx, codes) -> [N, D]`; implementa `Module` sin parámetros.
- **Exposición FFI**: `synop_audio_fsq_{new,free,codebook_size,quantize,decode_codes}` (`SynopAudioFsqHandle`) -> Rust, Python (`synop.audio.FsqQuantizer`), TypeScript (`audio.FsqQuantizer`), C99/C++20, C#, Java 23.

---

### 4.2 Moshi y Delayed Streams Modeling (DSM) de Kyutai

- **Citas de artículos**:
  - Alexandre Défossez et al. (Kyutai Labs), *"Moshi: a speech-text foundation model for real-time dialogue"*, oct. 2024, [arXiv:2410.00037](https://arxiv.org/abs/2410.00037).
  - Kyutai Labs, *"Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling"*, sep. 2025, [arXiv:2509.08753](https://arxiv.org/abs/2509.08753).
- **Idea clave y matemáticas**: En lugar de encadenar en cascada VAD $\to$ ASR $\to$ LLM $\to$ TTS offline, Moshi y DSM alinean flujos paralelos sobre un único reloj síncrono por fotograma (por ejemplo, fotogramas del códec Mimi a 12.5 Hz / 80 ms) utilizando desplazamientos deterministas fijos:
  - Los tokens de texto se desplazan a la derecha en $\tau_{\text{text}}$ fotogramas (`text_delay_frames`) respecto al audio semántico ($k = 0$), rellenando el prefijo `0..tau_text` con `text_pad_id`.
  - Los libros de códigos acústicos RVQ ($k \in \{1, \dots, K-1\}$) se retrasan opcionalmente en $\tau_{\text{ac}}$ fotogramas (`acoustic_delay_frames`, retardo dividido de Moshi) respecto al libro de códigos semántico $k = 0$, permitiendo que el transformer temporal/de profundidad prediga la semántica antes que los detalles acústicos finos.
  - La longitud total alineada es $T_{\text{aligned}} = T + \max(\tau_{\text{text}}, \tau_{\text{ac}}\,\mathbb{1}[K > 1])$, garantizando la recuperación biyectiva exacta de los flujos originales sin relleno.

#### Objeto 16: `DelayedStreamsCodecAdapter` y `AlignedDuplexStreams` (`synop-audio::streaming_tdt`)
- **Ubicación**: `crates/synop-audio/src/streaming_tdt.rs`.
- **Campos de `AlignedDuplexStreams`**: `audio_tokens: Vec<u32>` (`[aligned_frames, num_codebooks]`), `text_tokens: Vec<u32>` (`[aligned_frames]`), `original_frames`, `aligned_frames`, `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`.
- **Campos de `DelayedStreamsCodecAdapter`**: `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`, `text_pad_id`, `audio_pad_id: u32`.
- **Métodos e invariantes**:
  - `new(num_codebooks, text_delay_frames, text_pad_id, audio_pad_id)` y `new_with_acoustic_delay(...)` — exigen `num_codebooks >= 1`.
  - `max_delay() -> usize`, `align_streams(audio_tokens, text_tokens) -> ComputeResult<AlignedDuplexStreams>`.
  - `extract_streams(aligned)` y `extract_from_slices(aligned_audio, aligned_text)` — inversa exacta sin pérdidas en ida y vuelta, incluido el caso límite $T = 0$.
  - `align_tensors(ctx, audio_tokens, text_tokens)` y `extract_tensors(ctx, aligned_audio, aligned_text)` — envoltorios de `DenseTensor` `U32`.
  - `pack_joint_frame_tokens(aligned)` y `unpack_joint_frame_tokens(packed)` — empaquetan/desempaquetan tablas multiflujo de una sola pasada de Moshi `[T_aligned, 1 + num_codebooks]` con formato `[text_tok, cb_0, ..., cb_{K-1}]`.
- **Exposición FFI**: Adaptador L3 nativo en Rust; expuesto operativamente mediante `AudioStreamEngine::{align_delayed_duplex_streams, extract_delayed_duplex_streams, pack_delayed_joint_tokens, unpack_delayed_joint_tokens}` en `SynOP-Serve`.

---

### 4.3 Postentrenamiento de LM de audio: GRPO multilibro de códigos, destilación en política (OPD) y DPO

- **Citas de artículos**:
  - Zhihong Shao et al., *"DeepSeekMath"* (GRPO, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); *"Understanding R1-Zero-Like Training"* (Dr.GRPO, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Arash Ahmadian et al., *"Back to Basics: Revisiting REINFORCE-Style Optimization..."* (RLOO, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)).
  - Rishabh Agarwal, Nino Vieillard et al. (Google DeepMind), *"On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"* (GKD/OPD), ICLR 2024, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649).
  - Rafael Rafailov et al., *"Direct Preference Optimization"* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Mohammad Gheshlaghi Azar et al., *"IPO"* ([arXiv:2310.12036](https://arxiv.org/abs/2310.12036)); Yu Meng et al., *"SimPO"* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)).
- **Idea clave y matemáticas**: Los LM de voz/audio generan tokens de texto acoplados con $Q$ flujos jerárquicos de libros de códigos RVQ. El RL plano ingenuo por token o bien ignora la naturalidad acústica, o permite que los libros de códigos acústicos finos dominen las actualizaciones semánticas. SynOP descompone las probabilidades logarítmicas en `(text, cb_0, ..., cb_{Q-1})`, pondera explícitamente los canales ($w_{\text{text}}, w_0, \dots, w_{Q-1}$, por defecto `[1.0, 0.5, 0.25, 0.25]`), penaliza velocidades de habla anómalas entre audio y texto mediante límites cuadráticos de intervalo `audio_text_alignment_loss` y admite OPD transmodal donde un maestro LLM únicamente de texto supervisa los tokens semánticos mientras una referencia acústica congelada ancla los libros de códigos RVQ $1\dots Q-1$ mediante Reverse KL.

#### Objeto 17: `AudioLmGrpoTrainer` y `AudioLmGrpoConfig` (`synop-framework::rl`)
- **Ubicación**: `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **Campos de `AudioLmGrpoConfig`**: `train: TrainConfig`, `group_size` (`4`), `ppo_epochs` (`1`), `clip_low` (`0.2`), `clip_high` (`0.2`), `kl_beta` (`0.04`), `kl_estimator: KlEstimator` (`K3`), `advantage_kind: GrpoAdvantageKind` (`StandardGrpo`, `DrGrpo`, `Rloo`), `text_weight` (`1.0`), `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]`), `alignment_penalty_weight` (`0.05`), `min_frames_per_tok` (`1.0`), `max_frames_per_tok` (`8.0`).
- **Flujo de ejecución (`train_step`)**: Genera `group_size` muestras `AudioLmRollout` por prompt, evalúa recompensas mediante `RewardFn` (por ejemplo, `negative_wer_reward`, UTMOS, similitud del hablante), resta `alignment_penalty_weight * audio_text_alignment_loss(spans, min, max)`, normaliza las ventajas de grupo (`GrpoGroupNormalizer` o `RlooEstimator`), desaplana y divide las log-probabilidades mediante `unflatten_audio_log_probs`, optimiza `rvq_multi_codebook_grpo_loss` a lo largo de `ppo_epochs`, aplica el paso de política recortado, publica opcionalmente los pesos mediante `WeightSyncPort` y valida que las métricas sean finitas.
- **Exposición FFI**: `synop_rl_audio_lm_grpo_trainer_{new,free,step}`, `synop_rl_audio_text_alignment_loss`, `SynopRlAudioLmGrpoConfig` (`176 B`, `align(8)`), `SynopAudioLmGrpoTrainerHandle` -> Rust, Python (`synop.rl.AudioLmGrpoTrainer` + `AudioLmGrpoStepRunner`), TypeScript (`AudioLmGrpoTrainer`), C99/C++20, C# (`SynOP.Rl.AudioLmGrpoTrainer`), Java 23.

#### Objeto 18: `AudioLmOpdTrainer`, `AudioLmOpdConfig` y `AudioLmOpdMode` (`synop-framework::distill`)
- **Ubicación**: `crates/synop-framework/src/distill/audio_opd.rs`.
- **Variantes de `AudioLmOpdMode`**:
  - `SpeechToSpeech` — maestro LM de audio completo que supervisa tanto el texto como las log-probabilidades RVQ multilibro de códigos mediante `opd_divergence_loss` ponderada (`ReverseKl` por defecto).
  - `TextTeacherToAudioStudent` — OPD transmodal donde un maestro LLM únicamente de texto puntúa `text_ids` mientras los libros de códigos acústicos se anclan mediante `ReverseKl` (`acoustic_anchor_weight = 0.2`) a `acoustic_ref: Option<Arc<dyn ReferencePolicy>>` (con respaldo a las log-probabilidades de referencia en caché o anteriores) para preservar la identidad del hablante y la naturalidad de la voz.
- **Exposición FFI**: `synop_rl_audio_lm_opd_trainer_{new,free,step}`, `SynopRlAudioLmOpdConfig` (`144 B`, `align(8)`), `SynopAudioLmOpdTrainerHandle` -> Rust, Python (`synop.distill.AudioLmOpdTrainer`), TypeScript (`AudioLmOpdTrainer`), C99/C++20, C#, Java 23.

#### Objeto 19: `AudioLmDpoTrainer` y `AudioLmDpoConfig` (`synop-framework::alignment`)
- **Ubicación**: `crates/synop-framework/src/alignment/audio_dpo.rs`.
- **Campos de `AudioLmDpoConfig`**: `train: TrainConfig`, `beta` (`0.1`, finito `> 0`), `loss_kind: DpoLossKind` (`Sigmoid`/DPO, IPO, cDPO, SimPO), `text_weight` (`1.0`), `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]`), `length_normalize` (`true`).
- **Flujo de ejecución (`train_step`)**: Consume `PreferencePair<AudioLmRollout>`, calcula log-probabilidades escalares ponderadas por canal y normalizadas por longitud junto con factores exactos de retropropagación por token (`weighted_scalar_and_factors`), evalúa `dpo_loss`, distribuye los gradientes a través de los canales de texto y RVQ, y aplica el paso registrando `audio_lm_dpo/{loss,accuracy,margin}`.
- **Exposición FFI**: `synop_rl_audio_lm_dpo_trainer_{new,free,step}`, `SynopRlAudioLmDpoConfig` (`128 B`, `align(8)`), `SynopAudioLmDpoTrainerHandle` -> Rust, Python (`synop.alignment.AudioLmDpoTrainer`), TypeScript (`AudioLmDpoTrainer`), C99/C++20, C#, Java 23.

---

### 4.4 Motores de generación de audio y streaming dúplex en tiempo real de `SynOP-Serve`

- **Citas de artículos**: MusicGen ([arXiv:2306.05284](https://arxiv.org/abs/2306.05284)), VALL-E ([arXiv:2301.02111](https://arxiv.org/abs/2301.02111)), F5-TTS ([arXiv:2410.06885](https://arxiv.org/abs/2410.06885)), Stable Audio Open ([arXiv:2407.14358](https://arxiv.org/abs/2407.14358)), AudioLDM 2 ([arXiv:2308.05734](https://arxiv.org/abs/2308.05734)), Vocos ([arXiv:2306.00814](https://arxiv.org/abs/2306.00814)), HiFi-GAN ([arXiv:2010.05646](https://arxiv.org/abs/2010.05646)), Whisper-Streaming LocalAgreement-n ([arXiv:2307.14743](https://arxiv.org/abs/2307.14743)), Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)), Qwen3-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)).

#### Objeto 20: `UniversalAudioGenEngine` y primitivas de generación de audio (`SynOP-Serve/src/modalities/audio_gen.rs`)
- **Familias de arquitectura (`AudioGenArchFamily`) y catálogo de 13 modelos (`AudioGenCatalogEntry`)**:
  - `ArMultiCodebookLm` (8 modelos: `musicgen`, `musicgen_melody`, `bark`, `parler_tts`, `orpheus_tts`, `cosyvoice`, `valle`, `kokoro_ar`) — ejecuta la atención causal exclusivamente a través de `synop_serve::ComposableKvCache` (habilitando Flash/Paged/AttentionSink/TurboQuant + CFG en lote `B=2`).
  - `FlowAudioDiT` (5 modelos: `stable_audio`, `audioldm2`, `f5_tts`, `kokoro`, `kokoro_flow`) — RoPE 1D + QK-RMSNorm + DiT AdaLN-Zero + máscara opcional de prefijo de referencia para clonación de voz *zero-shot*.
- **Funciones y tipos clave**:
  - `apply_delay_pattern(codes, pad_token_id)` y `deinterleave_delay_pattern(delayed, num_frames, pad_token_id)` — escalonamiento diagonal exacto de $K$ libros de códigos de MusicGen/Parler-TTS ($T \leftrightarrow T + K - 1$).
  - `sway_time_schedule(num_steps, sway_coef)` — planificador ODE de muestreo Sway exacto de F5-TTS $t(u) = \operatorname{clamp}(u + s(\cos(\frac{\pi}{2}u) - 1 + u), 0, 1)$ para $s \in [-1, 1]$ con extremos exactos $t_0 = 0, t_N = 1$.
  - `AudioVocoderKind` (`Conv1dNeuralCodec` con convolución transpuesta HiFi-GAN/EnCodec, `IstftComplexHead` Vocos/ISTFTNet mediante `istft_ex`, `MelGriffinLim` mediante `mel_filterbank_ex` + `griffin_lim`).
  - `AudioGenConfig`, `AudioGenRequest`, `AudioGenOutput` (`to_wav_bytes`), `AudioGenTelemetry`, `encode_wav_pcm16`, `pcm_to_wav_bytes`, `interleave_channels`, `extract_log_mel_frames`.
- **Exposición FFI**: Motor de serving Rust externo `SynOP-Serve` (aislado de los crates centrales bajo `INV-5`).

#### Objeto 21: `AudioStreamEngine` y primitivas dúplex en tiempo real (`SynOP-Serve/src/modalities/audio_stream.rs`)
- **Familias de arquitectura (`AudioStreamArchFamily`) y catálogo de 11 modelos (`AudioStreamCatalogEntry`)**:
  - `FullDuplexAudioLm` (`moshi`, `moshi_delayed`, `qwen2_5_omni`, `qwen3_omni`) — Transformer temporal + de profundidad sobre `PagedAttentionSink` (`ComposableKvCache`) + `RecurrentStatePool` (`causal_conv1d_silu` + `gated_deltanet_recurrence`).
  - `StreamingConformerRnnt` (`conformer_rnnt`) — Conformer causal + `ComposableKvCache` de contexto izquierdo + Predictor/Joiner RNN-T en streaming.
  - `ChunkedWhisperAsr` (`whisper_streaming`) — ventana deslizante PCM + `log_mel_spectrogram` + codificador-decodificador Whisper + `LocalAgreement-2` exacto.
  - `StreamingTtsVocoder` (`kyutai_tts`) — códec incremental de texto a RVQ con flujos retardados + vocoder espectral causal + OLA COLA.
  - `UnifiedStreamingTdtAsr` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`) — compone `ErgodicSlidingWindowEncoder` de L3 + `TdtTransducerHead` + `UnifiedAsrStreamController` de L5.
- **Primitivas de tiempo real**:
  - `AudioChunkRingBuffer` — búfer circular PCM `f32` con seguimiento de desbordamientos y `history_window` deslizante acotada.
  - `OverlapAddSynthesizer` — partición exacta de la unidad Hann Constant-Overlap-Add (COLA) (`fade_in[i] + fade_out[i] == 1.0`), rampa de inicio y `fade_out_reset()` libre de clics ante interrupción (*barge-in*).
  - `StreamingVad` y `StreamingVadConfig` (`VadState::{Silence, SpeechStart, Speaking, EndpointDetected}`, `VadFrameMetrics`) — suelo de ruido de fondo adaptativo (`-42 dBFS`, margen SNR de `8 dB`), tasa de cruces por cero `[0.003, 0.45]`, planitud espectral STFT de Wiener (`<= 0.62`), relación de banda de voz `[80 Hz, 4000 Hz]` (`>= 0.30`) y detección de fin de locución con retención (*hangover*).
  - `LocalAgreementBuffer` — estabilizador exacto del prefijo común más largo LocalAgreement-$n$ de Macháček et al. (`insert_hypothesis`, `flush`, `rollback_to`).
  - `checkpoint_session` e `interrupt_and_rollback -> BargeInRollbackReceipt` — interrupción (*barge-in*) atómica CoW ordenada en el flujo que rebobina simultáneamente `ComposableKvCache`, `RecurrentStatePool`, `UnifiedAsrStreamController`, `ErgodicEncoderState` y `LocalAgreementBuffer` mientras atenúa gradualmente la cola PCM residual con cero recálculo de la conversación.
- **Exposición FFI**: Motor de serving Rust externo `SynOP-Serve` (aislado por `INV-5`).

---

## 5. Parte III — IA física, VLA para robótica, Real-Time Chunking, WAM y RL de políticas de flujo

### 5.1 FAST — Tokenización de secuencias de acciones en el espacio frecuencial (DCT-II)

- **Cita del artículo**: Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, Sergey Levine (Physical Intelligence / UC Berkeley / Stanford), *"FAST: Efficient Action Tokenization for Vision-Language-Action Models"*, RSS 2025, [arXiv:2501.09747](https://arxiv.org/abs/2501.09747).
- **Idea clave y matemáticas**: La discretización ingenua paso a paso de trayectorias robóticas de alta frecuencia (50–200 Hz) produce secuencias de tokens altamente correlacionadas cuya información marginal tiende a cero al aumentar la frecuencia de control, perjudicando el entrenamiento autorregresivo de VLA. FAST transforma cada fragmento de horizonte de acciones $a_{0:H-1, d}$ al dominio frecuencial mediante la **Transformada Discreta del Coseno ortonormal de Tipo II (DCT-II)**, concentrando la energía del movimiento suave en coeficientes de baja frecuencia, y luego cuantiza mediante la escala $s > 0$:
  $$c_k = \alpha_k \sum_{n=0}^{H-1} a_n \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right), \quad \alpha_0 = \sqrt{\frac{1}{H}}, \quad \alpha_{k>0} = \sqrt{\frac{2}{H}}, \quad q_k = \operatorname{round}(s \cdot c_k) \in \mathbb{Z}$$
  La decodificación descuantiza $\hat{c}_k = q_k / s$ y aplica la **DCT Inversa ortonormal de Tipo III (IDCT-III)** $\hat{a}_n = \sum_{k=0}^{H-1} \alpha_k \hat{c}_k \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right)$, obteniendo inversión exacta ($\|\hat{a} - a\|_\infty < 10^{-5}$) sobre coeficientes sin cuantizar.

#### Objeto 22: `fast_dct_action_encode` (`synop-compute`)
- **Ubicación**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_encode`, CUDA `cuda_fast_dct_action_encode` / `synop_fast_dct_ii`).
- **Firma**: `pub fn fast_dct_action_encode(ctx: &ComputeContext, actions: &DenseTensor, scale: f32) -> ComputeResult<(DenseTensor, DenseTensor)>`.
- **Invariantes y ejecución**: Valida `[B, H, A]` denso en `F32` con dimensiones no vacías y `scale > 0` finito. Se ejecuta nativamente en CPU multinúcleo (acumulación de base en `f64`) y CUDA NVRTC (`synop_fast_dct_ii`), devolviendo `(quantized_tokens_i32: [B, H, A] I32, exact_coeffs_f32: [B, H, A] F32)` con redondeo `i32` acotado.
- **Exposición FFI (los 7 lenguajes)**: `synop_fast_dct_action_encode` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.fast_dct_action_encode`, TypeScript `compute.fastDctActionEncode`, C99/C++20, C# `SynopCompute.FastDctActionEncode`, Java 23 `Compute.fastDctActionEncode`, Go `synop.FastDctActionEncode`.

#### Objeto 23: `fast_dct_action_decode` (`synop-compute`)
- **Ubicación**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_decode`, CUDA `cuda_fast_dct_action_decode` / `synop_fast_idct_iii`).
- **Firma**: `pub fn fast_dct_action_decode(ctx: &ComputeContext, tokens: &DenseTensor, scale: f32) -> ComputeResult<DenseTensor>`.
- **Invariantes y ejecución**: Acepta `[B, H, A]` denso en `ScalarDType::I32` (intervalos espectrales cuantizados) o `ScalarDType::F32` (coeficientes continuos; `scale = 1.0` recupera una ida y vuelta exacta), devolviendo las trayectorias continuas reconstruidas `[B, H, A]` (`F32`) en CPU o CUDA.
- **Exposición FFI (los 7 lenguajes)**: `synop_fast_dct_action_decode` -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go.

---

### 5.2 Relleno de prefijos de Real-Time Chunking (RTC)

- **Cita del artículo**: Physical Intelligence, *"Real-Time Execution of Action Chunking Flow Policies"* (RTC), NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).
- **Idea clave y matemáticas**: La ejecución asíncrona por fragmentos de acción solapa la inferencia de política del fragmento $k+1$ con la ejecución física del fragmento $k$. Como transcurren $d$ pasos temporales durante la inferencia, sustituir ingenuamente el fragmento introduce discontinuidades bruscas de aceleración (picos de sacudida o *jerk*) en las uniones entre fragmentos. RTC congela de forma idéntica a nivel de bit el prefijo ya confirmado $0 \le t < L_{\text{pre}}$ y realiza una transición suave a lo largo de la ventana de retardo de inferencia $L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H)$ mediante una máscara suave exponencial normalizada estrictamente decreciente:
  $$w_{\text{prev}}(t) = \begin{cases} 1, & 0 \le t < L_{\text{pre}}, \\ \dfrac{e^{-\lambda u_t} - e^{-\lambda}}{1 - e^{-\lambda}}, & u_t = \dfrac{t - L_{\text{pre}} + 1}{W_{\text{trans}} + 1}, \; L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H), \\ 0, & \text{otherwise}, \end{cases}$$
  produciendo $a_{\text{out}}[t] = w_{\text{prev}}(t)\, a_{\text{prev}}[t] + (1 - w_{\text{prev}}(t))\, a_{\text{prop}}[t]$.

#### Objeto 24: `RtcChunkStitcher` (`synop-nn::looped_diffusion_mobius`)
- **Ubicación**: `crates/synop-nn/src/looped_diffusion_mobius.rs`.
- **Métodos e invariantes**:
  - `soft_mask_weights(horizon, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — valida `horizon > 0`, `committed_prefix_len <= horizon`, `soft_mask_decay > 0` finito; recurre suavemente a la interpolación lineal `1.0 - u` cuando `1 - exp(-decay) <= 1e-6`.
  - `blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon, action_dim, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — valida longitudes exactas de slice `horizon * action_dim`, rechaza cualquier valor no finito (`NaN`/`Inf`) en cualquiera de los dos fragmentos, copia `0..committed_prefix_len` **de forma idéntica a nivel de bit** desde `prev_chunk`, mezcla la zona de transición y copia los pasos restantes del sufijo **de forma idéntica a nivel de bit** desde `proposed_chunk`.
  - `build_rtc_training_prefix_mask(horizon, simulated_delay) -> Vec<f32>` — construye máscaras binarias de condicionamiento RTC en tiempo de entrenamiento (`1.0` en el prefijo congelado `0..simulated_delay.min(horizon)`, `0.0` en el sufijo predicho).
- **Exposición FFI (los 7 lenguajes)**: `synop_rtc_blend_prefix_inpaint` (`crates/synop-ffi/src/nn/looped_diffusion.rs`) -> Rust, Python `synop.nn.rtc_blend_prefix_inpaint`, TypeScript `nn.rtcBlendPrefixInpaint`, C99/C++20 `synop::nn::rtc_blend_prefix_inpaint`, C# `NnUtils.RtcBlendPrefixInpaint`, Java 23 `Nn.rtcBlendPrefixInpaint`, Go `synop.RtcBlendPrefixInpaint`.

---

### 5.3 Modelos de mundo latentes condicionados a acciones y cabezales de control continuo

- **Citas de artículos**:
  - Danijar Hafner et al., *"Mastering Diverse Domains through World Models"* (DreamerV3, [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)); Mahmoud Assran et al., *"V-JEPA 2"* ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)).
  - Physical Intelligence, *$\pi_0$* ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)) y *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)); Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Moo Jin Kim et al., *OpenVLA* ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)) y *OpenVLA-OFT* ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)).
- **Idea clave y matemáticas**: Los Modelos de Acción del Mundo latentes despliegan $z_{t+1} = f_\theta(z_t, a_t, c)$ en un espacio latente compacto (evitando la acumulación de errores en el espacio de píxeles), mientras que los cabezales VLA continuos unifican la regresión directa L1/MSE de fragmentos de acciones (ACT / OpenVLA-OFT) y los campos de velocidad de Rectified Flow $v_\theta(a_\tau, \tau, c)$ integrados desde ruido gaussiano $a_1 \sim \mathcal{N}(0, I)$ hasta acciones limpias $a_0$ ($\pi_0$ / GR00T N1).

#### Objeto 25: `ActionConditionedDynamics` y `ActionConditionedDynamicsConfig` (`synop-nn::world_physical`)
- **Ubicación**: `crates/synop-nn/src/world_physical.rs`.
- **Campos**: `d_latent`, `d_action`, `d_cond: usize`; `action_in`, `action_out: Linear` (codificador de acciones `Linear -> SiLU -> Linear`); `dit_block: ConditionedDiTBlock` (transición DiT AdaLN-Zero); `reward_head: Option<Linear>` (predictor escalar agrupado de recompensa/continuación en `PORT_REWARD = "reward"`).
- **Métodos y traits**: `new(ctx, cfg, rng)`, `step_dynamics_with_overlay(ctx, latent: [B, S, D_latent], action: [B, D_action] | [B, H, D_action], extra_cond, encoder_kv, position_ids, prefix, overlay) -> (z_next, Option<reward>)` (promedia automáticamente fragmentos de acciones 3D a lo largo del horizonte `H`). Implementa `Module` y `PortModule` (`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, opcional `"reward"`).
- **Exposición FFI**: `synop_nn_action_dynamics_{new,free,step}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionDynamicsHandle`) -> Rust, Python (`synop.nn.ActionConditionedDynamics`), TypeScript, C99/C++20, C# (`ActionConditionedDynamics`), Java 23.

#### Objeto 26: `ContinuousActionHead`, `ActionHeadMode` y `ActionSafetyConfig` (`synop-nn::world_physical`)
- **Ubicación**: `crates/synop-nn/src/world_physical.rs`.
- **Enums y configuración de seguridad**:
  - `ActionHeadMode::{DirectRegression, FlowVelocity}`.
  - `ActionSafetyConfig`: `min_bounds: Vec<f32>`, `max_bounds: Vec<f32>`, `max_delta_per_step: Option<Vec<f32>>`, `enforce_finite: bool`; `symmetric(action_dim, limit, max_delta)`, `validate(action_dim)`, `enforce_on_chunk(ctx, raw_chunk, prev_proprio)` — aplica **verificación obligatoria `GATE-07` de tipo de dato `F32`/`F64`** (rechazando salidas de actuadores en BF16/FP16/INT8), rechazo inmediato de `NaN`/`Inf`, acotación secuencial de tasa de cambio (*slew-rate*) anclada a `prev_proprio` y límites estrictos de espacio de trabajo por grado de libertad (DoF).
- **Métodos y traits**:
  - `forward_action_with_overlay(...)` — en modo `DirectRegression` produce `[B, H, D_action]` con seguridad aplicada; en modo `FlowVelocity` predice la velocidad bruta $v_\theta(x_t, t, c)$.
  - `denoise_action_chunk(ctx, scheduler, cond, prev_proprio, num_steps, seed, counter, prefix, overlay)` — ejecuta la integración completa de `num_steps` pasos de Rectified Flow / Difusión desde ruido gaussiano determinista `Philox4x32` de Capa 0 y aplica `ActionSafetyConfig` sobre el fragmento final.
  - Implementa `Module` y `PortModule` (soporte completo de LoRA `ParamOverlay`).
- **Exposición FFI**: `synop_nn_action_head_{new,free,forward}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionHeadHandle`) y en Capa 4 `synop_model_action_safety_bounds_{new,free,clamp}` (`crates/synop-ffi/src/model/multimodal.rs`) -> Rust, Python (`synop.nn.ContinuousActionHead`), TypeScript, C99/C++20, C#, Java 23.

---

### 5.4 Runtime de control asíncrono de doble sistema VLM S2 <-> alta frecuencia S1

- **Citas de artículos**:
  - NVIDIA Research, *"GR00T N1: An Open Foundation Model for Generalist Humanoid Robots"*, mar. 2025, [arXiv:2503.14734](https://arxiv.org/abs/2503.14734).
  - Figure AI, *"Helix: A Vision-Language-Action Model for Generalist Humanoid Control"*, Publicación técnica, feb. 2025.
  - Mustafa Shukor et al. (Hugging Face & Sorbonne Univ.), *"SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics"*, jun. 2025, [arXiv:2506.01844](https://arxiv.org/abs/2506.01844).
  - Shanghai AI Laboratory, *"Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation"* (`InternVLA-N1` / DualVLN, [arXiv:2512.08186](https://arxiv.org/abs/2512.08186)) y *"InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy"* ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)).
  - Physical Intelligence, *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)) + *RTC* ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)).
- **Idea clave y matemáticas**: La manipulación móvil ágil y humanoide desacopla el razonamiento semántico (**Sistema 2**: VLM/VLN a 2–9 Hz que publica objetivos latentes y etiquetas de subtarea) de la ejecución visuomotora reactiva (**Sistema 1**: política de Flujo/Difusión a 50–200 Hz que corre en ticks de 5–20 ms sin esperar al Sistema 2). La seguridad exige épocas de plan estrictamente monótonas, ensamblado de fragmentos RTC en tiempo real, amortiguación por watchdog ante planes obsoletos ($a_t = \gamma_{\text{damp}} a_{t-1}$ cuando `now_ms - issued_at_ms > max_stale_ms`), amortiguación ante agotamiento de fragmentos, acotación estricta de magnitud/tasa de cambio por tick y parada de emergencia instantánea de par cero/velocidad cero.

#### Objeto 27: `AsyncDualSystemCoordinator`, `ActionSafetySpec`, `RtcChunkConfig` y `System2LatentPlan` (`synop-serve`)
- **Ubicación**: `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **Structs**:
  - `ActionSafetySpec` (`action_dim: usize`, `max_abs_action: f32`, `max_delta_per_tick: f32`, `emergency_stop: bool`; `validate()`).
  - `RtcChunkConfig` (`chunk_horizon`, `committed_prefix_len`, `inference_delay_steps: usize`, `soft_mask_decay: f32`; `validate()`).
  - `System2LatentPlan` (`epoch: u64`, `issued_at_ms: f64`, `latent_goal: Vec<f32>`, `subtask_tag: String`).
  - `DualSystemTickOutput` (`action: Vec<f32>`, `active_plan_epoch`, `plan_age_ms`, `stale_plan_fallback`, `emergency_stopped`, `clamped_by_safety`, `chunk_step_idx`, `tick_jitter_ms`).
  - `DualSystemTelemetry` (`total_ticks`, `system2_plans_published`, `system1_chunks_stitched`, `rtc_prefix_steps_preserved`, `rtc_transition_steps_blended`, `stale_plan_ticks`, `safety_clamp_events`, `emergency_stop_ticks`, `max_tick_jitter_ms`, `mean_tick_jitter_ms`).
- **Métodos y garantías de tiempo real**:
  - `new(safety, rtc_config, nominal_tick_ms, max_stale_ms)` y `with_stale_damping(factor)` (`DEFAULT_STALE_DAMPING = 0.85`).
  - `publish_system2_plan(plan)` — exige `epoch` estrictamente creciente, `issued_at_ms` monótonamente no decreciente y `latent_goal` finito no vacío.
  - `submit_system1_chunk(plan_epoch, raw_chunk, now_ms)` — ensambla el nuevo fragmento sobre la cola no ejecutada de `active_chunk`: preserva `0..committed_prefix_len` de forma idéntica, mezcla `committed_prefix_len..committed_prefix_len + inference_delay_steps` con $w_{\text{old}} = \exp(-\lambda k)$ y acota cada paso secuencialmente frente a `ActionSafetySpec`.
  - `control_tick(now_ms) -> ServeResult<DualSystemTickOutput>` — rechaza marcas de tiempo no monótonas, mide el jitter del tick `|dt - nominal_tick_ms|` y aplica la jerarquía prioritaria de seguridad: (1) vector cero inmediato en `emergency_stop`, (2) amortiguación multiplicativa de velocidad (`stale_damping_factor`) cuando no existe plan o `plan_age_ms > max_stale_ms`, (3) amortiguación por agotamiento de fragmento si se agota el fragmento de S1, y (4) `clamp_action_step` final que garantiza `|a_t - a_{t-1}| <= max_delta_per_tick` y `|a_t| <= max_abs_action`.
- **Exposición FFI**: Coordinador de inferencia pura de Capa 5 nativo en Rust (`INV-5`); conectado por sesión dentro de `SynOP-Serve::modalities::vla::UniversalVlaEngine`.

---

### 5.5 Aprendizaje por refuerzo para robótica y políticas de flujo: ReinFlow, Flow Q-Learning (FQL) y PPO por fragmentos de acción

#### 5.5.1 ReinFlow — RL en línea para políticas de Flow Matching
- **Cita del artículo**: Tonghe Zhang, Chao Yu, Sichang Su, Yu Wang (CMU / Tsinghua / UT Austin), *"ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning"*, NeurIPS 2025, [arXiv:2505.22094](https://arxiv.org/abs/2505.22094).
- **Idea clave y matemáticas**: Las trayectorias ODE de flujo deterministas carecen de verosimilitudes de acción tratables y sufren colapso de exploración en RL en línea. ReinFlow inyecta ruido de exploración acotado aprendible por paso $\sigma_{k,d} = \exp(\log \sigma_{k,d})$ en cada una de las $K$ transiciones de eliminación de ruido, convirtiendo la trayectoria de flujo en una cadena de Markov gaussiana en tiempo discreto con log-verosimilitud exacta de trayectoria en forma cerrada y entropía diferencial conjunta:
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \sum_{d=0}^{D-1} -\frac{1}{2}\!\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right), \quad H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1}\!\left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right)$$
  Optimizar el sustituto recortado PPO/GRPO $\mathcal{L} = -\min(r A, \operatorname{clip}(r) A) - c_H H(\pi_\theta) + \beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ produce gradientes analíticos exactos respecto tanto a las medias de flujo $\mu_{k,d}$ como a las escalas de ruido $\log\sigma_{k,d}$:
  $$\frac{\partial \log \pi_\theta}{\partial \mu_{k,d}} = \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \log \pi_\theta}{\partial \log\sigma_{k,d}} = \frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1$$

##### Objeto 28: `ReinFlowTrainer`, `ReinFlowConfig`, `reinflow_gaussian_log_prob` y `reinflow_step_loss` (`synop-framework::rl`)
- **Ubicación**: `crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`.
- **Tipos**: `ReinFlowConfig` (`clip_low = 0.2`, `clip_high = 0.2`, `entropy_coef = 0.01`, `kl_beta = 0.02`, `kl_estimator = KlEstimator::K3`, `min_log_sigma = -10.0`, `max_log_sigma = 2.0`, `use_dr_grpo = false`), `ReinFlowTrajectoryInput<'a>`, `ReinFlowStepOutput`, `ReinFlowGroupReport`, `ReinFlowTrainer`.
- **Funciones y métodos**:
  - `reinflow_gaussian_log_prob(mu, log_sigma, next_actions) -> (total_lp, per_step_lps)`.
  - `reinflow_step_loss(mu, log_sigma, next_actions, old_log_prob, advantage, ref_log_prob, cfg) -> ReinFlowStepOutput` — acota `log_ratio` a `[-20, 20]` para evitar desbordamiento, calcula los gradientes analíticos exactos `d_mu` y `d_log_sigma` (restando `entropy_coef` de `d_log_sigma`) y admite KL de referencia `K1`/`K2`/`K3` de Schulman.
  - `ReinFlowTrainer::{new, with_callback, step_trajectory, step_group, reset_telemetry}` — `step_group` realiza normalización relativa por grupo GRPO o Dr.GRPO entre trayectorias que comparten `group_id` y escala los gradientes de cada elemento por $1 / B$.
- **Invariantes**: Rechaza `log_sigma` fuera de `[min_log_sigma, max_log_sigma]` (acotado globalmente a `[-20.0, 10.0]`), evita singularidades $\sigma \to 0$ o desbordamiento y valida que todos los gradientes y métricas sean finitos.
- **Exposición FFI (los 7 lenguajes)**: `synop_reinflow_step_loss` (`crates/synop-ffi/src/rl/multimodal_training.rs`) con PODs de tamaño bloqueado `SynopReinFlowConfig` (`56 B`, `align(8)`) y `SynopReinFlowResult` (`64 B`, `align(8)`) -> Rust, Python `synop.rl.reinflow_step_loss`, TypeScript `rl.reinflowStepLoss`, C99/C++20 `synop::rl::reinflow_step_loss`, C# `RlOps.ReinFlowStepLoss`, Java 23 `Rl.reinFlowStepLoss`, Go `synop.ReinFlowStepLoss`.

#### 5.5.2 Flow Q-Learning (FQL) — RL de flujo offline y en línea sin BPTT
- **Cita del artículo**: Seohong Park, Qiyang Li, Sergey Levine (UC Berkeley), *"Flow Q-Learning"*, ICML 2025, [arXiv:2502.02538](https://arxiv.org/abs/2502.02538).
- **Idea clave y matemáticas**: Retropropagar gradientes de la función Q a través de solucionadores ODE de flujo iterativos de $K$ pasos provoca explosión o desvanecimiento severo del gradiente (inestabilidad BPTT). FQL desacopla la expresividad multipaso de la optimización RL de un solo paso mediante tres pérdidas acopladas con **cero retropropagación a través de la ODE**:
  $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\big\|v_\theta(a_t, s, t) - (a_1 - a_0)\big\|_2^2, \qquad \mathcal{L}_Q = \Big(Q_\psi(s, a) - \big(r + \gamma(1 - d) Q_{\bar{\psi}}(s', a')\big)\Big)^2$$
  $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{1\text{step}}) + \frac{\alpha_{\text{distill}}}{D}\big\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\big\|_2^2$$
  produciendo los gradientes exactos en forma cerrada `d_v_pred`, `d_q_pred` y `d_a_1step = actor_weight * (-d_q_da + alpha_distill * (2 / D) * (a_1step - a_flow_sg))`.

##### Objeto 29: `FlowQlearningTrainer`, `FlowQlearningConfig`, `flow_bc_interpolant` y `fql_step` (`synop-framework::rl`)
- **Ubicación**: `crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`.
- **Tipos**: `FlowQlearningConfig` (`gamma = 0.99`, `alpha_distill = 10.0`, `bc_weight = 1.0`, `critic_weight = 1.0`, `actor_weight = 1.0`), `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `FlowQlearningTrainer`.
- **Funciones y métodos**:
  - `flow_bc_interpolant(a0_noise, a1_data, t) -> FrameworkResult<Vec<f64>>` — valida `t in [0, 1]` y calcula el interpolante lineal de Rectified Flow $(1 - t) a_0 + t a_1$.
  - `fql_step(input, cfg) -> FrameworkResult<FqlStepOutput>` — evalúa los 3 términos y devuelve los gradientes analíticos exactos `(d_v_pred, d_q_pred, d_a_1step)` más `td_target`, `td_error`, `distill_mse` y métricas estructuradas `fql/*`.
  - `FlowQlearningTrainer::{new, with_callback, step_fql, step_fql_batch, reset_telemetry}` — registra las medias acumuladas de BC, crítico, actor, MSE de destilación y valores Q entre lotes.
- **Exposición FFI (los 7 lenguajes)**: `synop_fql_step` (`crates/synop-ffi/src/rl/multimodal_training.rs`) con PODs de tamaño bloqueado `SynopFqlConfig` (`40 B`, `align(8)`) y `SynopFqlResult` (`64 B`, `align(8)`) -> Rust, Python `synop.rl.fql_step`, TypeScript `rl.fqlStep`, C99/C++20 `synop::rl::fql_step`, C# `RlOps.FqlStep`, Java 23 `Rl.fqlStep`, Go `synop.FqlStep`.

#### 5.5.3 PPO por fragmentos de acción con acotación de seguridad e imaginación Dyna/WAM
- **Citas de artículos**: John Schulman et al., *"Proximal Policy Optimization Algorithms"* ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)); Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Danijar Hafner et al., *DreamerV3* ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)).

##### Objeto 30: `RoboticsChunkPpoTrainer`, `RoboticsChunkPpoConfig` y `clamp_action_chunk_safe` (`synop-framework::rl`)
- **Ubicación**: `crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`.
- **`clamp_action_chunk_safe(raw_chunk, horizon, action_dim, low, high, max_delta) -> FrameworkResult<(Vec<f32>, u32)>`**: Rechaza cualquier entrada no finita, aplica los límites de posición articular `[low[d], high[d]]`, aplica el límite consecutivo de tasa de cambio `|a[t,d] - a[t-1,d]| <= max_delta` y cuenta el número exacto de infracciones para el moldeado de recompensas.
- **Campos de `RoboticsChunkPpoConfig`**: `train: TrainConfig`, `rollout_chunks` (`16`), `ppo_epochs` (`4`), `gamma` (`0.99`), `gae_lambda` (`0.95`), `clip_range` (`0.2`), `vf_coef` (`0.5`), `entropy_coef` (`0.005`), `kl_beta` (`0.05`, ancla preentrenada VLA/BC), `kl_estimator` (`K3`), `safety_penalty_coef` (`0.1`), `enforce_safety_bounds` (`true`), `imagination_horizon` (`0`), `imagined_loss_weight` (`0.5`).
- **`RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`**: Recopila fragmentos de acción de horizonte deslizante, reevalúa log-probabilidades exactas cuando la acotación de seguridad modifica las acciones brutas, moldea las recompensas (`raw_rew - safety_penalty_coef * violations`), calcula GAE sobre fragmentos reales más GAE segmentado sobre rollouts sintéticos opcionales de Dyna/WAM (`ChunkWorldImaginer`), mezcla gradientes de política reales e imaginados con ponderación normalizada $1 / (1 + w_{\text{imag}})$, ancla a las log-probabilidades de referencia preentrenadas BC/VLA y sincroniza pesos mediante `WeightSyncPort`.
- **Exposición FFI**: Entrenador genérico de Capa 6 nativo en Rust (traits SPI `ActionChunkPolicy`, `ActionChunkEnv`, `ChunkWorldImaginer`).

---

### 5.6 Motor universal de serving VLA para robótica de `SynOP-Serve`

- **Citas de artículos**: $\pi_0$ ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)), $\pi_{0.5}$ ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)), FAST ([arXiv:2501.09747](https://arxiv.org/abs/2501.09747)), RTC ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)), GR00T N1 ([arXiv:2503.14734](https://arxiv.org/abs/2503.14734)), Helix (Figure AI 2025), SmolVLA ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)), InternVLA-N1 ([arXiv:2512.08186](https://arxiv.org/abs/2512.08186)), InternVLA-M1 ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)), RDT-1B ([arXiv:2410.07864](https://arxiv.org/abs/2410.07864)), CogACT ([arXiv:2411.19650](https://arxiv.org/abs/2411.19650)), OpenVLA ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)), OpenVLA-OFT ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)), RT-2 ([arXiv:2307.15818](https://arxiv.org/abs/2307.15818)), Octo ([arXiv:2405.12213](https://arxiv.org/abs/2405.12213)), ACT ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)).

#### Objeto 31: `UniversalVlaEngine` y componentes VLA para robótica (`SynOP-Serve/src/modalities/vla.rs`)
- **Familias de arquitectura (`VlaArchFamily`) y catálogo de 14 modelos (`VlaCatalogEntry`)**:
  - `FlowMatchingExpert` (11 modelos: `pi0`, `pi0_5`, `pi0_5_fast_rtc`, `gr00t_n1`, `groot_n1_async`, `helix`, `internvla_n1`, `internvla_m1`, `smolvla`, `rdt_1b`, `cogact`) — codificador de parches multicámara SigLIP/ViT (`SiglipVisionEncoder`) + `ProprioEncoder` + backbone VLM compartido con caché KV `UniversalLlmEngine` + `FlowActionExpert` (Transformer de atención cruzada AdaLN-Zero + ODE de Euler de Rectified Flow desde `NoiseFlowScheduler`).
  - `DiscreteActionToken` (3 modelos: `openvla`, `rt2`, `octo`) — VLM restringido por `GrammarBitmaskFsm` de 1 bit (`synop_serve::compile_action_chunk_fsm`) que fuerza matemáticamente la emisión de tokens de acción discretos válidos de 256 intervalos durante `horizon * action_dim` pasos seguidos de EOS, y luego descuantizados mediante `ActionNormStats` (`quantize_bin`, `dequantize_bin`, `dequantize_tokens`, `normalize_continuous_dim`, `unnormalize_chunk`).
- **Subsistemas en lazo cerrado en tiempo real**:
  - `TemporalEnsembler` — ensamblado temporal exponencial exacto de ACT/OpenVLA/$\pi_0$ $w(\text{age}) = e^{-k \cdot \text{age}} / \sum_j e^{-k \cdot \text{age}_j}$ sobre fragmentos de acción solapados, respaldado por `ControlWindowSlot` de Capa 4.
  - `enforce_action_safety` — barrera de seguridad en 4 etapas: (1) respaldo inmediato de parada de emergencia ante NaN/Inf manteniendo el último comando seguro conocido, (2) `ActionSafetyBounds` de Capa 4 mediante `ActionConstraintMode::ContinuousSafetyBounds`, (3) limitación opcional de sacudida/aceleración de segundo orden (`max_accel_per_step`) y (4) limitación de velocidad por grado de libertad (`max_delta_per_step`).
  - **Hooks de frontera integrados**: `encode_action_chunk_fast_dct`, `decode_action_chunk_fast_dct`, `stitch_rtc_action_chunk`, `build_rtc_training_prefix_mask`, `init_dual_system_coordinator`, `init_default_dual_system_coordinator` (configura automáticamente `5.0 ms` / 200 Hz para `helix`, `8.33 ms` / 120 Hz para `groot_n1_async`, `20.0 ms` / 50 Hz para `pi0_5_fast_rtc` e `internvla_n1`), `publish_system2_vlm_plan`, `submit_system1_rtc_chunk`, `step_system1_control_tick`, `set_dual_system_emergency_stop`, `dual_system_telemetry`.
  - **Hooks de WAM / MPC y RL en vivo**: `propose_action_candidates` (bifurcación KV CoW sin recálculo mediante `UniversalLlmEngine::fork_sequence` para evaluación de modelos de mundo Best-of-N / MPC) y métodos de actualización de política en línea `LiveActionChunkAdapter` (`predict_action_chunk_with_logprob`, `evaluate_action_chunk_logprob`, `update_live_action_adapter`, `apply_action_chunk_grad_step`).
- **Exposición FFI**: Motor de serving Rust externo `SynOP-Serve` (aislado por `INV-5`).

---

## 6. Matriz completa de verificación FFI multilenguaje y POD

SynOP expone sus primitivas de voz/audio y robótica de las Capas 1, 3, 4 y 6 a través de `crates/synop-ffi` (`libsynop_ffi`, protegido por el cortafuegos de pánicos `ffi_guard`, `ErrorSlot` TLS de `1032 B` `!needs_drop` y aserciones de tamaño POD en 4 niveles).

### 6.1 Primitivas de frontera directas en 7 lenguajes (Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go 1.22+)

| Capa | Objeto central de Rust | Símbolo ABI C99 (`libsynop_ffi`) | Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | C# / .NET 8 (`SynOP.*`) | Java 23 Panama (`rs.synop.*`) | Go 1.22+ (`synop.*`) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| L1 | `tdt_transducer_forward_loss` | `synop_tdt_transducer_forward_loss` | `compute.tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| L1 | `tdt_greedy_decode` | `synop_tdt_greedy_decode` | `compute.tdt_greedy_decode` | `compute.tdtGreedyDecode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| L1 | `fast_dct_action_encode` | `synop_fast_dct_action_encode` | `compute.fast_dct_action_encode` | `compute.fastDctActionEncode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| L1 | `fast_dct_action_decode` | `synop_fast_dct_action_decode` | `compute.fast_dct_action_decode` | `compute.fastDctActionDecode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| L3 | `RtcChunkStitcher::blend_prefix_inpaint` | `synop_rtc_blend_prefix_inpaint` | `nn.rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| L6 | `negative_wer_reward` | `synop_negative_wer_reward` | `rl.negative_wer_reward` | `rl.negativeWerReward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| L6 | `reinflow_step_loss` | `synop_reinflow_step_loss` | `rl.reinflow_step_loss` | `rl.reinflowStepLoss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| L6 | `fql_step` | `synop_fql_step` | `rl.fql_step` | `rl.fqlStep` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 6.2 Manejadores FFI centrales de audio, NN de mundo/física y entrenadores + PODs de tamaño bloqueado

| Categoría | Objeto(s) central(es) de Rust | Exportación(es) ABI C99 | Tamaño de POD / Manejador | Cobertura de lenguajes |
| :--- | :--- | :--- | :---: | :--- |
| L1 CTC / RNN-T | `ctc_loss_fwd_bwd`, `rnnt_loss_fwd_bwd` | `synop_compute_ctc_loss_fwd_bwd`, `synop_audio_rnnt_loss_fwd_bwd` | Manejador de tensor | Rust, Py, TS, C/C++, C#, Java 23 (Go vía ABI C99) |
| L1 DSP de audio | 24 kernels espectrales/DSP (`stft_ex`, `griffin_lim`, `mfcc`, `spec_augment_batch`, ...) | `synop_audio_*` (`synop_c_audio.h`) | `SynopAudioStftConfig` (`20 B`), `SynopAudioCatalog` (`72 B`) | Rust, Py, TS, C/C++, C#, Java 23 (Go vía ABI C99) |
| L3 Modelos y frontends de audio | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer`, `FsqQuantizer`, 10 frontends | `synop_audio_{conformer_block,rnnt_model,rvq,fsq,...}_*` | Manejadores opacos de 8B | Rust, Py, TS, C/C++, C#, Java 23 (Go vía ABI C99) |
| L3/L4 Control físico | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyBounds` | `synop_nn_action_dynamics_*`, `synop_nn_action_head_*`, `synop_model_action_safety_bounds_*` | Manejadores opacos de 8B | Rust, Py, TS, C/C++, C#, Java 23 (Go vía ABI C99) |
| L6 Entrenadores de audio | `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`, `audio_text_alignment_loss` | `synop_rl_audio_lm_{grpo,dpo,opd}_trainer_*`, `synop_rl_audio_text_alignment_loss` | PODs de `176 B` / `128 B` / `144 B` / `32 B` | Rust, Py, TS, C/C++, C#, Java 23 (Go vía ABI C99) |
| L6 PODs de RL para robótica | `ReinFlowConfig`/`Result`, `FlowQlearningConfig`/`Result` | `synop_reinflow_step_loss`, `synop_fql_step` | PODs de `56 B` / `64 B` / `40 B` / `64 B` | Los 7 lenguajes |
| Orquestadores nativos en Rust | `TdtTransducerHead`, `ErgodicSlidingWindowEncoder`, `DelayedStreamsCodecAdapter`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator`, `OfflineStreamingConsistencyTrainer`, `RoboticsChunkPpoTrainer`, motores de `SynOP-Serve` | APIs de crates Rust (`synop_audio`, `synop_serve`, `synop_framework`, `synop_llm_serve`) | Rust nativo sin sobrecarga | Rust (y capa de binario/servicio `SynOP-Serve`) |

---

:::details Lista de verificación e invariantes arquitectónicos
- **Aislamiento de capas (`INV-5`)**: `crates/synop-serve/src/exec/multimodal_runtime.rs` importa cero símbolos de la Capa 6 (`synop-framework`) y contiene cero bucles de entrenamiento ni optimizadores.
- **Precisión numérica de actuadores (`GATE-07`)**: Tanto `ContinuousActionHead::ActionSafetyConfig::enforce_on_chunk` (`synop-nn`) como `UniversalVlaEngine::enforce_action_safety` (`SynOP-Serve`) exigen precisión `F32`/`F64` y rechazan o activan la parada de emergencia ante cualquier comando de actuador no finito (`NaN`/`Inf`).
- **Memoria de streaming acotada**: `ErgodicSlidingWindowEncoder` recorta y reduce `k_ring`/`v_ring` a `<= window_size * d_model`; `AsrStreamSession` limita `frame_buffer` a `<= ergodic_window_frames` en modo `StreamingLowLatency`; `AudioStreamEngine` combina el desalojo de `PagedAttentionSink` con la reversión atómica CoW ante interrupciones (*barge-in*).
- **Reproducibilidad determinista**: `griffin_lim`, `spec_augment`, `spec_augment_batch`, `ContinuousActionHead::denoise_action_chunk` y `FlowActionExpert::denoise_action_chunk` derivan su estocasticidad exclusivamente de flujos PRNG deterministas `Philox4x32` o `SplitMix64`.
:::
