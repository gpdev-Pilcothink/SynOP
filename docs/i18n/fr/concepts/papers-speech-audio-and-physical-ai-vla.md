# Volume 4 : Reconnaissance vocale (ASR), audio duplex en flux continu et IA physique / robotique VLA & WAM

:::tldr
- **Périmètre (Volume 4 de l'Encyclopédie de référence articles-vers-objets SynOP)** | Associe **59 articles de recherche et publications techniques vérifiés** couvrant la **reconnaissance vocale (ASR)**, les **codecs audio neuronaux et l'audio en flux continu duplex intégral**, ainsi que l'**IA physique / robotique VLA, le découpage temps réel (RTC), les modèles du monde d'action (WAM) et le RL de politiques de flux**, directement à chaque `struct`, `enum`, `trait` et `fn` Rust implémenté à travers les Couches 1, 3, 5, 6 et le crate externe `SynOP-Serve`.
- **Séparation architecturale** | Le traitement numérique du signal (DSP) indépendant du modèle, les treillis d'alignement et les codecs spectraux d'actions résident dans la Couche 1 (`synop-compute`) ; les modules neuronaux de parole, de codec et de contrôle physique dans la Couche 3 (`synop-audio`, `synop-nn`) ; les coordinateurs d'ASR en flux continu et de robotique double système en inférence pure dans la Couche 5 (`synop-serve`, zéro entraînement `INV-5`) ; les entraîneurs de distillation, d'alignement de préférences et de RL dans la Couche 6 (`synop-framework`) ; et les catalogues concrets de modèles HuggingFace/LeRobot exclusivement dans le dépôt externe `SynOP-Serve`.
- **Garanties temps réel et de sûreté** | Impose une mémoire de fenêtre glissante ergodique bornée en $O(W)$, un retour arrière d'interruption (barge-in) en copie sur écriture (CoW) sans recalcul, une précision d'actionneur FP32/FP64 `GATE-07`, des arrêts d'urgence sur valeurs non finies, un écrêtage par degré de liberté (DoF) de l'espace de travail, de la vitesse et de l'à-coup (jerk), ainsi qu'une exposition polyglotte sans dépendance via `libsynop_ffi`.
:::

---

## 1. Architecture de bout en bout : ASR unifié en flux continu et contrôle robotique double système à 200 Hz

SynOP unifie les pipelines vocaux duplex intégral à faible latence et le contrôle robotique en boucle fermée à haute fréquence sur le même substrat en couches. Les deux domaines partagent des contraintes temps réel strictes : une mémoire d'état bornée sur des flux non bornés, un repli déterministe exact lors d'une discontinuité (interruption vocale ou plan périmé) et une séparation nette entre boucles internes haute fréquence et contexte global basse fréquence ou post-entraînement.

```mermaid
flowchart LR
    subgraph ASR["Pipeline unifié d'ASR en flux continu et audio duplex intégral"]
        PCM["Flux audio PCM (16-24 kHz)"] --> RING["AudioChunkRingBuffer et StreamingVad (RMS, ZCR, Flatness)"]
        RING --> FRONT["LogMelFrontend / STFT (synop-audio)"]
        FRONT --> ERG["ErgodicSlidingWindowEncoder (anneau RoPE borné O(W))"]
        ERG --> TDT["TdtTransducerHead (saut de trames tdt_greedy_decode)"]
        TDT --> CTRL["UnifiedAsrStreamController (bascule AsrExecutionMode + CoW Barge-In)"]
        CTRL --> DSM["DelayedStreamsCodecAdapter (Moshi / Kyutai RVQ + délai texte)"]
        DSM --> VOC["OverlapAddSynthesizer / Vocodeur (Hann COLA PCM)"]
    end

    subgraph VLA["Boucle robotique asynchrone double système S2 VLM vers S1 RTC à 200 Hz"]
        CAM["RGB multi-caméras + invite"] --> S2["Système 2 VLM (plan latent 7-9 Hz)"]
        S2 --> COORD["AsyncDualSystemCoordinator (chien de garde + verrou d'époque)"]
        PROP["État proprioceptif (50-200 Hz)"] --> S1["Système 1 FlowActionExpert / ContinuousActionHead"]
        COORD --> S1
        S1 --> DCT["fast_dct_action_decode (IDCT-III orthonormée FAST)"]
        DCT --> RTC["RtcChunkStitcher (préfixe engagé + masque doux exp.)"]
        RTC --> SAFE["ActionSafetySpec et écrêtage GATE-07 (bornes + vitesse + E-Stop)"]
        SAFE --> ACT["Actionneurs du robot (sortie par tick 5 ms + télémétrie)"]
    end

    subgraph POST["Post-entraînement Couche 6 et substrat FFI 7 langages"]
        L6A["Distillation / alignement / RL audio (OfflineStreamingConsistency, AudioLmOpd, AudioLmDpo, AudioLmGrpo + -WER)"]
        L6R["RL robotique (ReinFlow SDE, FlowQlearning FQL, RoboticsChunkPpo + WAM)"]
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

## 2. Index maître des articles de recherche (59 publications vérifiées)

Chaque citation ci-dessous a été vérifiée auprès des registres de publication primaires. Lorsqu'un système industriel ne dispose pas de prépublication arXiv (tel que Helix de Figure AI), il est explicitement signalé comme publication technique plutôt que de se voir attribuer un identifiant spéculatif.

### 2.1 Reconnaissance vocale (ASR), DSP acoustique et modèles unifiés en flux continu

| # | Nom court | Titre exact de l'article | Auteurs / Laboratoire | Conférence / Année | Référence |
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
| 10 | **Cache-Aware FastConformer** | *Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition* | NVIDIA | Prépublication 2023–2024 | [arXiv:2312.17279](https://arxiv.org/abs/2312.17279) |
| 11 | **Moonshine** | *Moonshine: Speech Recognition for Live Transcription and Voice Commands* | N. Jeffries, E. King, M. Kudlur, G. Nicholson, J. Wang, P. Warden (Useful Sensors) | Prépublication 2024 | [arXiv:2410.15608](https://arxiv.org/abs/2410.15608) |
| 12 | **FireRedASR** | *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration* | Xiaohongshu Inc. | Prépublication Janv. 2025 | [arXiv:2501.14350](https://arxiv.org/abs/2501.14350) |
| 13 | **Qwen3-ASR** | *Qwen3-ASR Technical Report* | Qwen Team (Alibaba) | Rapport technique Janv. 2026 | [arXiv:2601.21337](https://arxiv.org/abs/2601.21337) |
| 14 | **Moonshine v2** | *Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications* | Useful Sensors / Moonshine AI | Prépublication Févr. 2026 | [arXiv:2602.12241](https://arxiv.org/abs/2602.12241) |
| 15 | **FireRedASR2S** | *FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System* | Xiaohongshu Inc. | Prépublication Mars 2026 | [arXiv:2603.10420](https://arxiv.org/abs/2603.10420) |
| 16 | **Uni-ASR** | *Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition* | Alibaba (Qwen & Tongyi AI Lab) | Prépublication Mars 2026 | [arXiv:2603.11123](https://arxiv.org/abs/2603.11123) |
| 17 | **MCR-RNNT** | *Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization* | NVIDIA | Prépublication Avr. 2026 | [arXiv:2604.19079](https://arxiv.org/abs/2604.19079) |

### 2.2 Codecs audio neuronaux, parole duplex intégral, génération audio et post-entraînement

| # | Nom court | Titre exact de l'article | Auteurs / Laboratoire | Conférence / Année | Référence |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 18 | **HiFi-GAN** | *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis* | J. Kong, J. Kim, J. Bae | NeurIPS 2020 | [arXiv:2010.05646](https://arxiv.org/abs/2010.05646) |
| 19 | **SoundStream** | *SoundStream: An End-to-End Neural Audio Codec* | N. Zeghidour et al. (Google Research) | IEEE/ACM TASLP 2021 | [arXiv:2107.03312](https://arxiv.org/abs/2107.03312) |
| 20 | **EnCodec** | *High Fidelity Neural Audio Compression* | A. Défossez et al. (Meta AI) | TMLR 2023 | [arXiv:2210.13438](https://arxiv.org/abs/2210.13438) |
| 21 | **VALL-E** | *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* | C. Wang et al. (Microsoft) | Prépublication 2023 | [arXiv:2301.02111](https://arxiv.org/abs/2301.02111) |
| 22 | **Vocos** | *Vocos: Closing the gap between time-domain and Fourier-based neural vocoders for high-quality audio synthesis* | H. Siuzdak | ICLR 2024 | [arXiv:2306.00814](https://arxiv.org/abs/2306.00814) |
| 23 | **MusicGen** | *Simple and Controllable Music Generation* | J. Copet et al. (Meta AI) | NeurIPS 2023 | [arXiv:2306.05284](https://arxiv.org/abs/2306.05284) |
| 24 | **AudioLDM 2** | *AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining* | H. Liu et al. | IEEE/ACM TASLP 2024 | [arXiv:2308.05734](https://arxiv.org/abs/2308.05734) |
| 25 | **FSQ** | *Finite Scalar Quantization: VQ-VAE Made Simple* | F. Mentzer et al. (Google DeepMind) | ICLR 2024 | [arXiv:2309.15505](https://arxiv.org/abs/2309.15505) |
| 26 | **Stable Audio Open** | *Stable Audio Open* | Z. Evans et al. (Stability AI) | ICASSP 2025 | [arXiv:2407.14358](https://arxiv.org/abs/2407.14358) |
| 27 | **Moshi** | *Moshi: a speech-text foundation model for real-time dialogue* | A. Défossez et al. (Kyutai Labs) | Rapport technique Oct. 2024 | [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) |
| 28 | **F5-TTS** | *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* | Y. Chen et al. | Prépublication Oct. 2024 | [arXiv:2410.06885](https://arxiv.org/abs/2410.06885) |
| 29 | **Qwen2.5-Omni** | *Qwen2.5-Omni Technical Report* | Qwen Team (Alibaba) | Rapport technique Mars 2025 | [arXiv:2503.20215](https://arxiv.org/abs/2503.20215) |
| 30 | **DSM (Kyutai STT/TTS)** | *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* | Kyutai Labs | Prépublication Sept. 2025 | [arXiv:2509.08753](https://arxiv.org/abs/2509.08753) |
| 31 | **Qwen3-Omni** | *Qwen3-Omni Technical Report* | Qwen Team (Alibaba) | Rapport technique Sept. 2025 | [arXiv:2509.17765](https://arxiv.org/abs/2509.17765) |
| 32 | **GKD / OPD** | *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* | R. Agarwal, N. Vieillard et al. (Google DeepMind) | ICLR 2024 | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) |
| 33 | **DPO** | *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* | R. Rafailov et al. (Stanford) | NeurIPS 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| 34 | **IPO** | *A General Theoretical Paradigm to Understand Learning from Human Preferences* | M. G. Azar et al. (Google DeepMind) | AISTATS 2024 | [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) |
| 35 | **SimPO** | *Simple Preference Optimization with a Reference-Free Reward* | Y. Meng et al. | NeurIPS 2024 | [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) |
| 36 | **GRPO (DeepSeekMath)** | *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* | Z. Shao et al. (DeepSeek) | Prépublication Févr. 2024 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |
| 37 | **RLOO** | *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs* | A. Ahmadian et al. (Cohere / Cohere For AI) | ACL 2024 | [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) |
| 38 | **Dr.GRPO** | *Understanding R1-Zero-Like Training: A Critical Perspective* | Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, M. Lin (Sea AI Lab / NUS / SMU) | Prépublication Mars 2025 | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) |

### 2.3 IA physique, robotique VLA, modèles du monde d'action et RL de politiques de flux

| # | Nom court | Titre exact de l'article | Auteurs / Laboratoire | Conférence / Année | Référence |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 39 | **PPO** | *Proximal Policy Optimization Algorithms* | J. Schulman et al. (OpenAI) | Prépublication 2017 | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |
| 40 | **DreamerV3** | *Mastering Diverse Domains through World Models* | D. Hafner et al. | Nature / Prépublication 2023 | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) |
| 41 | **ACT (ALOHA)** | *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* | T. Z. Zhao, V. Kumar, S. Levine, C. Finn (Stanford / UW / UC Berkeley) | RSS 2023 | [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) |
| 42 | **RT-2** | *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* | A. Brohan et al. (Google DeepMind) | CoRL 2023 | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) |
| 43 | **Octo** | *Octo: An Open-Source Generalist Robot Policy* | Octo Model Team (UC Berkeley / Stanford / CMU / DeepMind) | RSS 2024 | [arXiv:2405.12213](https://arxiv.org/abs/2405.12213) |
| 44 | **OpenVLA** | *OpenVLA: An Open-Source Vision-Language-Action Model* | M. J. Kim, K. Pertsch, S. Karamcheti et al. (Stanford / UC Berkeley / TRI) | CoRL 2024 | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| 45 | **RDT-1B** | *RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation* | S. Liu, L. Wu, B. Li et al. (Tsinghua Univ.) | ICLR 2025 | [arXiv:2410.07864](https://arxiv.org/abs/2410.07864) |
| 46 | **$\pi_0$** | *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* | Physical Intelligence | RSS 2025 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 47 | **CogACT** | *CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation* | Q. Li, Y. Liang, Z. Wang et al. (MSRA & Tsinghua) | Prépublication Nov. 2024 | [arXiv:2411.19650](https://arxiv.org/abs/2411.19650) |
| 48 | **FAST** | *FAST: Efficient Action Tokenization for Vision-Language-Action Models* | K. Pertsch, K. Stachowicz, B. Ichter, D. Driess, S. Nair, Q. Vuong, O. Mees, C. Finn, S. Levine (Physical Intelligence / UC Berkeley / Stanford) | RSS 2025 | [arXiv:2501.09747](https://arxiv.org/abs/2501.09747) |
| 49 | **FQL** | *Flow Q-Learning* | S. Park, Q. Li, S. Levine (UC Berkeley) | ICML 2025 | [arXiv:2502.02538](https://arxiv.org/abs/2502.02538) |
| 50 | **OpenVLA-OFT** | *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success* | M. J. Kim, C. Finn, P. Liang (Stanford) | RSS 2025 | [arXiv:2502.19645](https://arxiv.org/abs/2502.19645) |
| 51 | **Helix** | *Helix: A Vision-Language-Action Model for Generalist Humanoid Control* | Figure AI | Publication technique Févr. 2025 | Publication officielle Figure AI (sans identifiant arXiv) |
| 52 | **GR00T N1** | *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots* | NVIDIA Research (L. Fan, Y. Zhu et al.) | Prépublication Mars 2025 | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) |
| 53 | **$\pi_{0.5}$** | *$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization* | Physical Intelligence | CoRL 2025 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) |
| 54 | **ReinFlow** | *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* | T. Zhang, C. Yu, S. Su, Y. Wang (CMU / Tsinghua / UT Austin) | NeurIPS 2025 | [arXiv:2505.22094](https://arxiv.org/abs/2505.22094) |
| 55 | **SmolVLA** | *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* | M. Shukor, R. Cadene, T. Wolf et al. (Hugging Face & Sorbonne Univ.) | Prépublication Juin 2025 | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) |
| 56 | **RTC** | *Real-Time Execution of Action Chunking Flow Policies* | Physical Intelligence | NeurIPS 2025 | [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) |
| 57 | **V-JEPA 2** | *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* | M. Assran et al. (Meta FAIR) | Prépublication Juin 2025 | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |
| 58 | **InternVLA-M1** | *InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy* | Shanghai AI Laboratory (InternRobotics) | Prépublication Oct. 2025 | [arXiv:2510.13778](https://arxiv.org/abs/2510.13778) |
| 59 | **InternVLA-N1** | *Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation* | Shanghai AI Laboratory (InternRobotics) | Prépublication Déc. 2025 | [arXiv:2512.08186](https://arxiv.org/abs/2512.08186) |

---

## 3. Partie I — Reconnaissance vocale (ASR), DSP spectral et transducteurs en flux continu

### 3.1 Token-and-Duration Transducer (TDT / NVIDIA Parakeet-TDT)

- **Référence de l'article** : Hainan Xu, Fei Jia, Somshubra Majumdar, He Huang, Shinji Watanabe, Boris Ginsburg (NVIDIA & CMU), *"Efficient Sequence Transduction by Jointly Predicting Tokens and Durations"*, ICML 2023, [arXiv:2304.06795](https://arxiv.org/abs/2304.06795).
- **Idée centrale et mathématiques** : Le RNN-T standard fait avancer l'indice de trame de l'encodeur acoustique strictement de $t \leftarrow t + 1$ lors d'émissions de symbole vide (blank) et de $t \leftarrow t$ lors d'émissions d'étiquettes, forçant chaque trame de silence et de voyelle stationnaire à exécuter une évaluation du réseau conjoint. TDT découple le réseau conjoint en deux têtes conditionnellement indépendantes sur les jetons $v \in \mathcal{V} \cup \{\varnothing\}$ et les durées candidates $d \in \mathcal{D} \subset \mathbb{Z}_{\ge 0}$ :
  $$P(v, d \mid t, u) = P_{\text{tok}}(v \mid t, u)\, P_{\text{dur}}(d \mid t, u)$$
  La récurrence directe exacte dans l'espace logarithmique sur le treillis $(T+1) \times (U+1)$ somme les sauts de symbole vide multi-trames ($d > 0$) et les émissions d'étiquettes ($d \ge 0$) :
  $$\alpha(t', u) = \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{>0}}} \big[\alpha(t, u) + \log P_{\text{tok}}(\varnothing \mid t, u) + \log P_{\text{dur}}(d \mid t, u)\big] \;\oplus\; \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{\ge 0}}} \big[\alpha(t, u-1) + \log P_{\text{tok}}(y_u \mid t, u-1) + \log P_{\text{dur}}(d \mid t, u-1)\big]$$
  où $\oplus$ désigne `log_add_exp`. À l'inférence, l'émission du jeton $v$ avec une durée prédite $d > 0$ saute directement $d - 1$ trames intermédiaires, atteignant jusqu'à $2.82\times$ d'accélération au décodage ASR.

#### Objet 1 : `tdt_transducer_forward_loss` (`synop-compute`)
- **Emplacement** : `crates/synop-compute/src/multimodal_frontier_ops.rs` (noyau dans `crates/synop-compute/src/kernels/multimodal_frontier_cpu.rs::cpu_tdt_transducer_forward_loss_slice`).
- **Signature** : `pub fn tdt_transducer_forward_loss(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, targets: &[Vec<u32>], input_lengths: &[usize], durations: &[usize], blank_id: u32) -> ComputeResult<f32>`.
- **Formes des tenseurs et invariants** :
  - `token_logits: [B, T, U+1, V]` (`F32`, contigu, strictement fini) et `duration_logits: [B, T, U+1, D_dur]` (`F32`, concordant avec `[B, T, U+1]`).
  - `durations` doit être non vide, correspondre à `D_dur` et contenir au moins une durée $d > 0$ afin que les transitions de symbole vide garantissent la progression temporelle.
  - Rejette `blank_id >= V`, `input_lengths[b] == 0 || > T`, les étiquettes cibles `>= V` ou égales à `blank_id`, les logits non finis et les états terminaux inatteignables `(T_b, U_b)`.
  - Accumule la table de programmation dynamique $\alpha$ dans l'espace logarithmique `f64` avec `log_softmax_into_f64` et `log_add_exp_f64` stabilisés, en retournant la log-vraisemblance négative (NLL) moyenne sur le lot bornée à $\ge 0.0$.
- **Exposition FFI (tous les 7 langages)** : `synop_tdt_transducer_forward_loss` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.tdt_transducer_forward_loss`, TypeScript `compute.tdtTransducerForwardLoss`, C99/C++20 `synop::compute::tdt_transducer_forward_loss`, C# `SynopCompute.TdtTransducerForwardLoss`, Java 23 `Compute.tdtTransducerForwardLoss`, Go `synop.TdtTransducerForwardLoss`.

#### Objet 2 : `tdt_greedy_decode` (`synop-compute`)
- **Emplacement** : `crates/synop-compute/src/multimodal_frontier_ops.rs` (noyau `cpu_tdt_greedy_decode_slice`).
- **Signature** : `pub fn tdt_greedy_decode(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, durations: &[usize], blank_id: u32, max_symbols_per_step: usize) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)>`.
- **Invariants et sûreté de latence** :
  - Reçoit les logits `[T, V]` et `[T, D_dur]` d'un énoncé unique et retourne `(emitted_tokens, frame_timestamps, frames_skipped)`.
  - **Garantie de progression sur symbole vide** : si `argmax(token_logits[t]) == blank_id` et que `argmax(duration_logits[t])` sélectionne $d = 0$, le décodeur choisit automatiquement la durée positive $d > 0$ au score le plus élevé, empêchant toute boucle infinie de décodage.
  - **Borne d'émission à durée nulle** : les émissions consécutives non vides avec $d = 0$ sur une même trame $t$ sont plafonnées à `max_symbols_per_step >= 1`, après quoi `t += 1` est forcé.
  - Suit exactement `frames_skipped += next_t - t - 1` dès qu'une étape saute des trames.
- **Exposition FFI (tous les 7 langages)** : `synop_tdt_greedy_decode` -> Rust, Python `synop.compute.tdt_greedy_decode`, TypeScript `compute.tdtGreedyDecode`, C99/C++20 `synop::compute::tdt_greedy_decode`, C# `SynopCompute.TdtGreedyDecode`, Java 23 `Compute.tdtGreedyDecode`, Go `synop.TdtGreedyDecode`.

#### Objet 3 : `TdtTransducerHead` (`synop-audio`)
- **Emplacement** : `crates/synop-audio/src/streaming_tdt.rs`.
- **Champs** : `enc_dim`, `pred_dim`, `joint_dim`, `vocab_size`, `num_durations: usize` ; `enc_proj`, `pred_proj`, `token_proj`, `duration_proj: Linear` ; `init_pred_state: DenseTensor` (état initial BOS/blank `[1, 1, D_pred]`).
- **Méthodes et traits** :
  - `new(ctx, enc_dim, pred_dim, joint_dim, vocab_size, num_durations, rng)` — initialisation déterministe `SplitMix64`, rejette toute dimension nulle.
  - `forward_joint(ctx, enc_out, pred_out)` — calcule `tanh(enc_proj(enc_out)[:, :, None, :] + pred_proj(pred_out)[:, None, :, :])` via L1 `binary_broadcast(Add)` + `activation(Tanh)`, puis projette vers `(token_logits [B, T, U+1, V], duration_logits [B, T, U+1, D_dur])`.
  - `compute_loss(...)` — exécute `forward_joint` et délègue directement au noyau L1 `tdt_transducer_forward_loss`.
  - `greedy_decode_utterance(...)` & `greedy_decode_with_pred_state(...)` — accepte `[T, D_enc]` ou `[1, T, D_enc]`, exécute `forward_joint` contre `init_pred_state` ou un état explicite `[1, 1, D_pred]`, et délègue directement à `tdt_greedy_decode`.
  - Implémente `synop_nn::Module` (`param_refs`, `param_muts`, `named_parameters`).
- **Exposition FFI** : Module L3 natif Rust (consommé par `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel`) ; ses noyaux L1 sous-jacents `tdt_transducer_forward_loss` et `tdt_greedy_decode` sont exposés dans tous les 7 langages.

---

### 3.2 CTC et RNN-Transducer (Graves 2006 / Graves 2012)

- **Références des articles** :
  - Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber, *"Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks"*, ICML 2006.
  - Alex Graves, *"Sequence Transduction with Recurrent Neural Networks"*, ICML 2012 Workshop, [arXiv:1211.3711](https://arxiv.org/abs/1211.3711).
- **Idée centrale et mathématiques** : CTC élimine la pré-segmentation au niveau des trames grâce à une application de réduction augmentée d'un symbole vide $\mathcal{B}$ et une marginalisation avant-arrière sur des distributions de trames `[T, B, V]` sous indépendance conditionnelle. RNN-T lève l'hypothèse d'indépendance conditionnelle de CTC en associant un encodeur acoustique de transcription $f_t$ à un réseau de prédiction d'étiquettes autorégressif $g_u$ dans un treillis conjoint $J(t, u) \in \mathbb{R}^{V}$ et en calculant les probabilités exactes avant ($\alpha$) et arrière ($\beta$) pour l'alignement en flux continu :
  $$\frac{\partial (-\log P(\mathbf{y}|\mathbf{x}))}{\partial \text{logit}_{t,u,v}} = \frac{e^{\alpha(t,u)+\beta(t,u)}}{P(\mathbf{y}|\mathbf{x})}\, p(v|t,u) - \mathbb{1}[v=\varnothing]\,\gamma_\varnothing(t,u) - \mathbb{1}[v=y_{u+1}]\,\gamma_y(t,u)$$

#### Objet 4 : `ctc_loss_fwd_bwd` (`synop-compute`)
- **Emplacement** : `crates/synop-compute/src/specialized_ops.rs`.
- **Signature** : `pub fn ctc_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[Vec<u32>], blank: u32) -> ComputeResult<(f32, DenseTensor)>`.
- **Invariants** : Attend des logits 3D `[T, B, V]` ; exécute la programmation dynamique avant-arrière exacte dans l'espace logarithmique `f64`, applique `assert_finite_if_strict` sur la perte scalaire et le tenseur de gradient `dlogits`, et se connecte proprement à l'autograd `synop-math` (`Tape::ctc_loss`).
- **Exposition FFI** : `synop_compute_ctc_loss_fwd_bwd` (`crates/synop-ffi/src/compute/extra_ops.rs`) -> Rust, Python, TypeScript (`compute_ctc_loss_fwd_bwd`), C99/C++20, C# (`SynopCompute.CtcLossFwdBwd`), Java 23 Panama FFM (appelable via l'en-tête C99 en Go).

#### Objet 5 : `rnnt_loss_fwd_bwd` (`synop-compute::domains::audio`, réexporté dans `synop-audio::dsp`)
- **Emplacement** : `crates/synop-compute/src/domains/audio.rs`.
- **Signature** : `pub fn rnnt_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[i32], logit_lens: &[i32], target_lens: &[i32], blank_id: i32) -> ComputeResult<(f32, DenseTensor)>`.
- **Invariants et exécution** : Valide la forme 4D `[B, T, U, V]`, `targets.len() == B * (U - 1)` et `0 <= blank_id < V`. S'exécute nativement sur CUDA via le noyau NVRTC compilé `synop_rnnt_fwd_bwd_f32` (avec tables DP périphérique `d_alpha`/`d_beta` en `F64`) ainsi que sur un chemin de référence CPU exact en `f64`, en retournant `(batch_mean_loss, grad_logits)`.
- **Exposition FFI** : `synop_audio_rnnt_loss_fwd_bwd` (`crates/synop-ffi/src/audio/dsp.rs`) -> Rust, Python, TypeScript, C99/C++20, C#, Java 23.

#### Objet 6 : `RnntTransducerModel` (`synop-audio::models`)
- **Emplacement** : `crates/synop-audio/src/models.rs`.
- **Champs** : `d_model`, `joint_dim`, `vocab_size`, `blank_id: usize` ; `enc_proj: Linear`, `pred_embed: Embedding`, `pred_proj: Linear`, `joint_out: Linear`.
- **Méthodes et traits** :
  - `forward_joint(ctx, enc_frames, pred_tokens, batch, u_len)` — `binary_broadcast(Add)` + `activation(Tanh)` + `joint_out` 100 % résidant sur périphérique produisant `[B, T, U, V]` sans aucune copie D2H.
  - `compute_rnnt_loss(...)` — préfixe le jeton BOS `blank_id` pour construire les entrées de prédiction `[B, U]` et appelle `rnnt_loss_fwd_bwd`.
  - `greedy_decode(ctx, enc_frames, max_symbols_per_step)` — décodage glouton en flux continu synchrone par trame avec rejet strict des logits non finis et nombre borné d'émissions par trame (`max_symbols_per_step.max(1)`).
  - Implémente `Module` et `PortModule` (avec injection LoRA/quantification via `ParamOverlay`).
- **Exposition FFI** : `synop_audio_rnnt_model_{new,free,forward_joint,greedy_decode}` (`crates/synop-ffi/src/audio/models_catalog.rs`, poignée opaque `SynopAudioRnntModelHandle`) -> Rust, Python (`synop.audio.RnntTransducerModel`), TypeScript (`audio.RnntTransducerModel`), C99/C++20, C#, Java 23.

---

### 3.3 Conformer, frontaux DSP spectraux, SpecAugment et Fast Griffin-Lim

- **Références des articles** :
  - Anmol Gulati et al. (Google), *"Conformer: Convolution-augmented Transformer for Speech Recognition"*, Interspeech 2020, [arXiv:2005.08100](https://arxiv.org/abs/2005.08100).
  - Daniel S. Park et al. (Google Brain), *"SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition"*, Interspeech 2019, [arXiv:1904.08779](https://arxiv.org/abs/1904.08779).
  - Daniel W. Griffin & Jae S. Lim, *"Signal Estimation from Modified Short-Time Fourier Transform"*, IEEE Trans. ASSP 1984 ; Nathanaël Perraudin, Peter Balazs, Peter L. Søndergaard, *"A Fast Griffin-Lim Algorithm"*, IEEE WASPAA 2013.
  - Alec Radford et al. (OpenAI), *"Robust Speech Recognition via Large-Scale Weak Supervision"* (Whisper), ICML 2023, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356).
- **Idée centrale et mathématiques** :
  - **Bloc Macaron Conformer** : Encadre l'auto-attention multi-têtes globale (MHSA) et la convolution depthwise à porte locale entre deux réseaux feed-forward à demi-pas :
    $$\tilde{x} = x + \tfrac{1}{2}\operatorname{FFN}_1(x), \quad x' = \tilde{x} + \operatorname{MHSA}(\tilde{x}), \quad x'' = x' + \operatorname{Conv}(x'), \quad y = \operatorname{Norm}\!\left(x'' + \tfrac{1}{2}\operatorname{FFN}_2(x'')\right)$$
  - **Récupération de phase par moment Fast Griffin-Lim** : Accélère la projection alternée d'amplitude STFT/iSTFT via une extrapolation inertielle $\tilde{c}_k = \mathcal{S}(x_k) - \frac{\mu}{1+\mu} c_{k-1}$ suivie d'une normalisation de phase unitaire $c_{k+1} = M \odot \tilde{c}_k / \|\tilde{c}_k\|$.

#### Objet 7 : `ConformerBlock` (`synop-audio::models`)
- **Emplacement** : `crates/synop-audio/src/models.rs`.
- **Champs** : `d_model`, `num_heads`, `conv_kernel: usize` ; `ffn1_up`, `ffn1_down`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `conv_pw1` (`D -> 2D` pour GLU), `conv_dw: DenseTensor` (`[D, K]`), `conv_pw2`, `ffn2_up`, `ffn2_down: Linear` ; `norm_ffn1`, `norm_attn`, `norm_conv`, `norm_ffn2`, `norm_final: RmsNorm`.
- **Invariants et exécution** : Impose `d_model % num_heads == 0` et `conv_kernel` impair (rembourrage symétrique `K / 2`). L'intégralité de la passe avant (`forward_infer` / `forward_infer_with_overlay`) est 100 % résidante sur périphérique à l'aide des primitives L1 `sdpa`, `scale_inplace_f32(0.5)`, `conv1d(..., groups = d_model)`, `activation(Sigmoid/Silu)` et de la prise en charge LoRA via `ParamOverlay`. Implémente `Module` et `PortModule`.
- **Exposition FFI** : `synop_audio_conformer_block_{new,free,forward}` (`SynopAudioConformerBlockHandle`) -> Rust, Python (`synop.audio.ConformerBlock`), TypeScript (`audio.ConformerBlock`), C99/C++20, C# (`SynOP.Domains.ConformerBlock`), Java 23.

#### Objet 8 : Suite de noyaux DSP audio Couche 1 (`synop-compute::domains::audio` + `special_domain_ops::spectral` + `synop-audio::dsp`)
- **Emplacement** : `crates/synop-compute/src/domains/audio.rs`, `crates/synop-compute/src/special_domain_ops/spectral.rs`, réexporté dans `crates/synop-audio/src/dsp.rs`.
- **Primitives et types implémentés** :
  - **STFT / iSTFT** : `stft`, `istft` (normalisation par fenêtre au carré COLA), `StftPadMode` (`Reflect`, `ConstantZero`), `StftConfig` (`n_fft`, `hop_length`, `window`, `center`, `pad_mode`, `normalized`), `stft_ex`, `istft_ex` (troncature exacte du rembourrage centré à `orig_len`), `stft_batch`, `istft_batch` (parallèle CPU multi-cœurs sur le lot).
  - **Mel et cepstral** : `MelScaleKind` (`Htk`, `Slaney`), `mel_filterbank_matrix`, `mel_filterbank_ex` (avec normalisation d'aire Slaney optionnelle $2 / (f_r - f_l)$), `log_mel_spectrogram`, `DbScaleKind` (`Power` $10\log_{10}$, `Magnitude` $20\log_{10}$), `amplitude_to_db` (avec plancher `amin` et écrêtage `top_db`), `dct_ii_matrix` (DCT-II orthonormée), `mfcc`, `compute_deltas` (régression linéaire $\Delta / \Delta\Delta$), `cmvn_normalize` (normalisation moyenne-variance `f64` par énoncé).
  - **Vocodage, rééchantillonnage et compression-expansion** : `griffin_lim` (moment Fast Griffin-Lim $\mu \in [0, 0.99]$ avec phase initiale aléatoire déterministe `PhiloxSampler`), `resample_sinc` (rééchantillonneur sinc anti-repliement fenêtré Kaiser-Bessel $I_0$), `preemphasis` ($y_n = x_n - \alpha x_{n-1}$), `mu_law_encode` / `mu_law_decode` (compression-expansion ITU-T G.711).
  - **Augmentation et vocodeur de phase** : `spec_augment` (`FrequencyMasking` + `TimeMasking` initialisés par Philox), `spec_augment_batch` (ajoute `TimeWarping` linéaire par morceaux par élément du lot), `time_stretch_complex` (vocodeur de phase préservant la hauteur tonale), `pitch_shift_waveform` (étirement par vocodeur de phase + rééchantillonnage sinc).
- **Exposition FFI** : Les 24 noyaux DSP sont exportés en tant que `synop_audio_*` dans `crates/synop-ffi/src/audio/dsp.rs` avec les POD à taille fixe `SynopAudioStftConfig` (`20 B`, `align(4)`) et `SynopAudioCatalog` (`72 B`, `align(4)`).

#### Objet 9 : Objets frontaux acoustiques et vocodeurs Couche 3 (`synop-audio::frontend`)
- **Emplacement** : `crates/synop-audio/src/frontend.rs`.
- **Structures** :
  - `LogMelFrontend` (`whisper_default()` règle `16_000 Hz`, `n_fft = 400`, `hop_length = 160`, `n_mels = 80`, `eps = 1e-6` ; `extract(ctx, pcm) -> [T, n_mels]`).
  - `MfccFrontend` (`speech_16k()` règle `16_000 Hz`, `n_mels = 40`, `n_mfcc = 13`, `preemphasis_coeff = 0.97`, `include_deltas = true` -> `out_dim() = 39` ; `extract`).
  - `SpectrogramController` (`stft: StftConfig`, `power: f32` ; `spectrogram_batch`).
  - `SpecAugmentTransform`, `GriffinLimVocoder`, `SincResampler`, `MuLawCodec`, `TimeStretchTransform`, `PitchShiftTransform`, `CmvnTransform`.
- **Exposition FFI** : Les 10 structures de frontaux/vocodeurs sont exposées sous forme de poignées opaques (`SynopAudioLogMelFrontendHandle`, ..., `SynopAudioTimeStretchTransformHandle`) dans `crates/synop-ffi/src/audio/frontends.rs` pour Rust, Python, TypeScript, C99/C++20, C# et Java 23.

---

### 3.4 Moonshine et Moonshine v2 — ASR en flux continu à fenêtre glissante ergodique

- **Références des articles** :
  - Nat Jeffries, Evan King, Manjunath Kudlur, Guy Nicholson, James Wang, Pete Warden (Useful Sensors), *"Moonshine: Speech Recognition for Live Transcription and Voice Commands"*, 2024, [arXiv:2410.15608](https://arxiv.org/abs/2410.15608).
  - Useful Sensors / Moonshine AI, *"Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications"*, Févr. 2026, [arXiv:2602.12241](https://arxiv.org/abs/2602.12241).
- **Idée centrale et mathématiques** : Whisper rembourre toutes les entrées sur des fenêtres fixes de 30 secondes avec des plongements positionnels absolus ; Moonshine v1 a remplacé les positions absolues par un RoPE 1D pour l'audio de longueur variable, et Moonshine v2 a remplacé l'auto-attention complète quadratique $O(T^2)$ par une **attention causale à fenêtre glissante ergodique** de largeur fixe $W$ :
  $$\text{Attn}(q_t) = \sum_{j = \max(0, t - W + 1)}^{t} \operatorname{softmax}_j\!\left(\frac{\langle \operatorname{RoPE}(q_t, t),\, \operatorname{RoPE}(k_j, j)\rangle}{\sqrt{d_h}}\right) v_j$$
  Parce que chaque requête dépend strictement des $W$ dernières trames clé/valeur ayant subi une rotation, l'encodeur devient invariant par translation (« ergodique ») avec une mémoire constante en $O(W \cdot d_{\text{model}})$ et un TTFT indépendant de la longueur de l'énoncé, tout en restant cohérent au bit près entre un découpage arbitraire en flux continu et des passes causales complètes hors ligne.

#### Objet 10 : `ErgodicEncoderState` et `ErgodicSlidingWindowEncoder` (`synop-audio::streaming_tdt`)
- **Emplacement** : `crates/synop-audio/src/streaming_tdt.rs`.
- **Champs et méthodes de `ErgodicEncoderState`** : `k_ring: Vec<f32>`, `v_ring: Vec<f32>`, `frames_seen: usize` ; `new()`, `cached_frames(d_model) -> usize`.
- **Champs de `ErgodicSlidingWindowEncoder`** : `d_model`, `num_heads`, `d_ff`, `window_size: usize`, `rope_theta: f32` ; `norm1`, `norm2: RmsNorm` ; `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj: Linear`.
- **Méthodes et invariants** :
  - `new(...)` (`rope_theta = 10_000.0`) & `new_with_rope_theta(...)` — exige `d_model % num_heads == 0`, une dimension de tête `head_dim` paire pour le RoPE 1D, un `rope_theta > 0` fini et `window_size > 0`.
  - `forward_streaming_chunk(ctx, chunk: [1, C, D], state)` — valide `state.k_ring.len() == min(frames_seen, window_size) * D`, applique Pre-RMSNorm, fait tourner `Q`/`K` au décalage de flux absolu `prev_seen` via L1 `synop_compute::rope`, concatène la queue d'anneau historique et le nouveau segment, exécute l'attention à fenêtre glissante accumulée exactement en `f64` sur `[max(0, p_q + 1 - W), p_q]`, rogne et appelle `shrink_to(window_size * d)` sur les deux anneaux KV, puis applique le FFN résiduel SwiGLU (`synop_compute::swiglu`).
  - `forward_full_causal(ctx, full: [B, T, D])` — passe causale hors ligne à fenêtre glissante avec `window_size` identique. Vérifié par tests unitaires pour concorder avec des partitions arbitraires régulières et irrégulières en flux continu (`C = 4`, `C = 3+5+8`) à une différence absolue maximale `< 1e-4` et une fuite strictement nulle de la trame `0` vers toute trame `>= window_size`.
  - Implémente `Module`.
- **Garantie de latence en flux continu et de mémoire** : Maintient strictement `k_ring.len() <= window_size * d_model` et `v_ring.len() <= window_size * d_model` sur des flux audio arbitrairement longs (`shrink_to` empêche la dérive du pic d'allocation).
- **Exposition FFI** : Module L3 natif Rust ; câblé directement dans `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`).

---

### 3.5 ASR unifié hors ligne–flux continu : distillation de cohérence, bascule mono-point de contrôle et RL à WER négatif

- **Références des articles** :
  - NVIDIA, *"Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition"*, 2023–2024, [arXiv:2312.17279](https://arxiv.org/abs/2312.17279).
  - NVIDIA, *"Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization"* (MCR-RNNT), Avr. 2026, [arXiv:2604.19079](https://arxiv.org/abs/2604.19079).
  - Alibaba (Qwen & Tongyi AI Lab), *"Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition"*, Mars 2026, [arXiv:2603.11123](https://arxiv.org/abs/2603.11123).
  - Qwen Team (Alibaba), *"Qwen3-ASR Technical Report"*, Janv. 2026, [arXiv:2601.21337](https://arxiv.org/abs/2601.21337).
  - Xiaohongshu Inc., *"FireRedASR"* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350)) & *"FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System"* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)).
- **Idée centrale et mathématiques** : Servir un point de contrôle unifié unique à la fois pour la transcription hors ligne à contexte complet haute précision et pour le flux continu à faible latence exige de réduire l'écart de précision hors ligne vs flux continu durant l'entraînement et de gérer les bascules de mode en direct + détection de fin de parole VAD + interruption (barge-in) en service. La distillation de cohérence minimise la divergence mise à l'échelle par la température entre les logits de trame de l'étudiant en flux continu $z_s$ et les logits figés de l'enseignant hors ligne à contexte complet $z_t$, optionnellement ancrée par des cibles CE/CTC alignées par trame $y_f$ :
  $$\mathcal{L}_{\text{cons}} = w_{\text{distill}} \cdot \frac{T^2}{|\mathcal{M}|} \sum_{f \in \mathcal{M}} D\!\left(p_s^{(T)}(f) \,\|\, p_t^{(T)}(f)\right) + w_{\text{ce}} \cdot \frac{1}{|\mathcal{M}_y|} \sum_{f \in \mathcal{M}_y} \big(-\log p_s^{(1)}(y_f \mid f)\big)$$
  où $D$ couvre la KL directe (Forward KL), la KL inverse (Reverse KL), la JSD généralisée ($\beta$) ou la Skew KL ($\alpha$). Pour le post-entraînement ASR RLVR (de style Qwen3-ASR / FireRedASR2S), l'opposé vérifiable du taux d'erreur sur les mots ($-\text{WER}$) fournit une supervision exacte au niveau de la séquence sans modèle de récompense appris.

#### Objet 11 : `UnifiedAsrStreamController`, `AsrStreamSession` et `AsrExecutionMode` (`synop-serve`)
- **Emplacement** : `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **Vérification du nommage** : Dans le moteur d'exécution Couche 5 de SynOP, l'énumération de mode d'exécution se nomme **`AsrExecutionMode`** (plutôt que `AsrDecodeMode`), avec les variantes :
  - `AsrExecutionMode::OfflineFullContext` — contexte acoustique complet sans éviction par fenêtre glissante.
  - `AsrExecutionMode::StreamingLowLatency { chunk_ms: u32, right_lookahead_frames: usize, ergodic_window_frames: usize }` — valide `chunk_ms > 0`, `ergodic_window_frames > 0` et `right_lookahead_frames <= ergodic_window_frames`.
- **Structures et énumérations auxiliaires** :
  - `AsrVadState` (`Silence`, `SpeechActive`, `EndpointDetected`)
  - `AcousticFrame` (`frame_idx`, `features: Vec<f32>`, `rms_energy`, `is_speech`)
  - `TdtEmittedToken` (`token_id`, `start_frame`, `duration_skip`)
  - `AsrFramePushReport` (`frames_pushed`, `buffered_frames`, `total_frames_ingested`, `speech_frames_in_batch`, `endpoint_triggered`, `vad_state`, `latest_rms_energy`)
  - `AsrControllerTelemetry` (`active_sessions`, `total_buffered_frames`, `total_emitted_tokens`, `total_barge_in_rollbacks`, `total_endpoint_events`)
- **Méthodes et garanties** :
  - `AsrStreamSession::set_mode(new_mode)` — bascule en direct sur point de contrôle unique ; le passage en `StreamingLowLatency` évince immédiatement les trames plus anciennes afin que `buffered_frame_count() <= ergodic_window_frames`.
  - `push_acoustic_frames(frames)` — valide les trames finies non vides, calcule l'énergie RMS par trame, met à jour le détecteur de fin de parole VAD à temporisation (`DEFAULT_VAD_HANGOVER_FRAMES = 3`, configurable via `with_vad_hangover_frames`), et impose le plafond de fenêtre glissante ergodique en mode flux continu.
  - `commit_tdt_step(token_id, duration_skip)` & `commit_tdt_blank(duration_skip >= 1)` — fait avancer `frame_cursor` par arithmétique vérifiée, rejette tout dépassement au-delà de `total_frames_ingested` et suit `mean_tdt_duration_skip()`.
  - `snapshot_cursor() -> u64` & `rollback_barge_in(snapshot_id)` — instantané atomique en copie sur écriture (`Arc<Vec<AcousticFrame>>`) et retour arrière du mode, du curseur, des jetons émis, de l'état VAD, du compteur de temporisation, des compteurs TDT et du tampon acoustique en cas d'interruption utilisateur ; les identifiants d'instantané invalides retournent `ServeError::SnapshotNotFound`.
  - `UnifiedAsrStreamController` gère les cycles de vie multi-sessions (`open_session`, `open_session_with_mode`, `close_session`, `set_mode`, `push_acoustic_frames`, `commit_tdt_step`, `snapshot_cursor`, `rollback_barge_in`, `telemetry`) sous la règle stricte `INV-5` (zéro import de la Couche 6).
- **Exposition FFI** : Contrôleur Couche 5 natif Rust en inférence pure ; embarqué dans `SynOP-Serve::modalities::audio_stream::AudioStreamEngine`.

#### Objet 12 : `OfflineStreamingConsistencyTrainer`, `AsrConsistencyConfig` et `asr_consistency_sequence_step` (`synop-framework::distill`)
- **Emplacement** : `crates/synop-framework/src/distill/asr_consistency.rs`.
- **Champs de `AsrConsistencyConfig`** : `temperature: f64` (`2.0`), `divergence: OpdDivergenceKind` (`ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`), `distill_weight: f64` (`1.0`), `ce_weight: f64` (`0.5`), `streaming_chunk_ms: f64` (`160.0`), `blank_token_id: Option<usize>`.
- **Fonctions et entraîneur** :
  - `asr_consistency_sequence_step(streaming_logits, offline_logits, target_tokens, frame_mask, cfg) -> FrameworkResult<AsrConsistencyStepOutput>` & enveloppe mono-trame `asr_consistency_frame_step`.
  - Calcule la perte de divergence mise à l'échelle en $T^2$ de Hinton, la perte CE/CTC de trame non mise à l'échelle optionnelle, les gradients analytiques exacts `d_student_logits[frame][vocab]` (factorisant la règle de la chaîne de température $T = T^2 \cdot \frac{1}{T}$), l'accord global `top1_agreement` ainsi que `non_blank_top1_agreement` lorsque `blank_token_id` est configuré.
  - `OfflineStreamingConsistencyTrainer` encapsule la télémétrie multi-étapes à état (`total_steps`, `total_active_frames`, `mean_loss`, `mean_distill_loss`, `mean_ce_loss`, `mean_top1_agreement`, `last_total_loss`, `reset_telemetry`) et émet `TrainEvent::StepEnd` via `CallbackChain`.
- **Invariants** : Distillation pure hors RL (`crate::distill`) ; rejette les lots vides, les entrées non finies, `temperature <= 0`, les poids négatifs, `blank_token_id` ou `target_token` hors bornes et les paramètres JSD/Skew invalides.
- **Exposition FFI** : Entraîneur de distillation Couche 6 natif Rust.

#### Objet 13 : `negative_wer_reward` (`synop-framework::rl`)
- **Emplacement** : `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **Signature** : `pub fn negative_wer_reward(reference_words: &[&str], hypothesis_words: &[&str]) -> f64`.
- **Mathématiques et cas limites** : Distance d'édition de Levenshtein exacte au niveau des mots en temps $O(|R| \cdot |H|)$ et espace $O(|H|)$, retournant $-\text{WER} = -\frac{S + D + I}{\max(|R|, 1)} \in (-\infty, 0.0]$ :
  - Tous deux vides ou correspondance exacte $\rightarrow 0.0$.
  - Référence vide, hypothèse non vide $\rightarrow -|H|$.
  - Référence non vide, hypothèse vide $\rightarrow -1.0$.
  - Les insertions excédentaires peuvent produire des récompenses strictement inférieures à $-1.0$, pénalisant fidèlement les transcriptions hallucinées dans les rollouts GRPO.
- **Exposition FFI (tous les 7 langages)** : `synop_negative_wer_reward` (`crates/synop-ffi/src/rl/multimodal_training.rs`) -> Rust, Python `synop.rl.negative_wer_reward`, TypeScript `rl.negativeWerReward`, C99/C++20 `synop::rl::negative_wer_reward`, C# `RlOps.NegativeWerReward`, Java 23 `Rl.negativeWerReward`, Go `synop.NegativeWerReward`.

---

## 4. Partie II — Codecs audio neuronaux, parole duplex intégral et génération / post-entraînement audio

### 4.1 Quantification vectorielle résiduelle et quantification scalaire finie (SoundStream / EnCodec / FSQ)

- **Références des articles** :
  - Neil Zeghidour et al. (Google Research), *"SoundStream: An End-to-End Neural Audio Codec"*, IEEE/ACM TASLP 2021, [arXiv:2107.03312](https://arxiv.org/abs/2107.03312).
  - Alexandre Défossez et al. (Meta AI), *"High Fidelity Neural Audio Compression"* (EnCodec), TMLR 2023, [arXiv:2210.13438](https://arxiv.org/abs/2210.13438).
  - Fabian Mentzer et al. (Google DeepMind), *"Finite Scalar Quantization: VQ-VAE Made Simple"*, ICLR 2024, [arXiv:2309.15505](https://arxiv.org/abs/2309.15505).
- **Idée centrale et mathématiques** :
  - **RVQ** : Quantifie itérativement les vecteurs résiduels à travers $Q$ étages ($r_0 = z$, $k_q = \arg\min_k \|r_q - e_{q,k}\|_2^2$, $r_{q+1} = r_q - e_{q,k_q}$, $\hat{z} = \sum_{q=0}^{Q-1} e_{q,k_q}$) avec mises à jour EMA des dictionnaires et erreur quadratique moyenne d'engagement $\mathcal{L}_{\text{commit}}$.
  - **FSQ** : Élimine totalement l'effondrement du dictionnaire et les pertes d'engagement en comprimant chaque coordonnée $j$ dans $\operatorname{round}\!\big(\tanh(z_j) \cdot \frac{L_j - 1}{2}\big)$ et en encodant l'hypercube de manière bijective sous la forme $c = \sum_j i_j \prod_{m < j} L_m$.

#### Objet 14 : `ResidualVectorQuantizer` (`synop-audio::models`)
- **Emplacement** : `crates/synop-audio/src/models.rs`.
- **Champs** : `num_quantizers`, `codebook_size`, `dim: usize`, `ema_decay: f32`, `codebooks: Vec<Vec<f32>>`, `ema_counts: Vec<Vec<f32>>`.
- **Méthodes** : `new(...)`, `quantize(&mut self, ctx, x: [N, dim], update_ema: bool) -> ComputeResult<(DenseTensor, Vec<Vec<usize>>, f32)>` (recherche du plus proche voisin parallèle par pool de threads CPU à chaque étage + mise à jour EMA optionnelle du dictionnaire + perte moyenne d'engagement), `decode_codes(ctx, codes) -> ComputeResult<DenseTensor>`.
- **Exposition FFI** : `synop_audio_rvq_{new,free,num_quantizers,quantize,decode_codes}` (`SynopAudioRvqHandle`) -> Rust, Python (`synop.audio.ResidualVectorQuantizer`), TypeScript (`audio.ResidualVectorQuantizer`), C99/C++20, C#, Java 23.

#### Objet 15 : `FsqQuantizer` (`synop-audio::models`)
- **Emplacement** : `crates/synop-audio/src/models.rs`.
- **Champs** : `levels: Vec<usize>` (tous $\ge 2$), `basis: Vec<usize>`, `codebook_size: usize`.
- **Méthodes et traits** : `new(levels)`, `quantize(ctx, z: [N, D]) -> (quantized, flat_codes)` (`tanh` + arrondi + indexation en base mixte parallèle CPU multi-cœurs), `decode_codes(ctx, codes) -> [N, D]` ; implémente `Module` sans paramètres.
- **Exposition FFI** : `synop_audio_fsq_{new,free,codebook_size,quantize,decode_codes}` (`SynopAudioFsqHandle`) -> Rust, Python (`synop.audio.FsqQuantizer`), TypeScript (`audio.FsqQuantizer`), C99/C++20, C#, Java 23.

---

### 4.2 Moshi et modélisation à flux différés de Kyutai (DSM)

- **Références des articles** :
  - Alexandre Défossez et al. (Kyutai Labs), *"Moshi: a speech-text foundation model for real-time dialogue"*, Oct. 2024, [arXiv:2410.00037](https://arxiv.org/abs/2410.00037).
  - Kyutai Labs, *"Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling"*, Sept. 2025, [arXiv:2509.08753](https://arxiv.org/abs/2509.08753).
- **Idée centrale et mathématiques** : Plutôt que de chaîner en cascade hors ligne VAD $\to$ ASR $\to$ LLM $\to$ TTS, Moshi et DSM alignent des flux parallèles sur une unique horloge synchrone par trame (par ex. trames de codec Mimi à 12.5 Hz / 80 ms) à l'aide de décalages déterministes fixes :
  - Les jetons texte sont décalés vers la droite de $\tau_{\text{text}}$ trames (`text_delay_frames`) par rapport à l'audio sémantique ($k = 0$), avec les trames initiales `0..tau_text` rembourrées par `text_pad_id`.
  - Les dictionnaires RVQ acoustiques ($k \in \{1, \dots, K-1\}$) sont optionnellement différés de $\tau_{\text{ac}}$ trames (`acoustic_delay_frames`, délai séparé de Moshi) par rapport au dictionnaire sémantique $k = 0$, permettant au Transformer temporel/en profondeur de prédire la sémantique avant l'acoustique fine.
  - La longueur totale alignée est $T_{\text{aligned}} = T + \max(\tau_{\text{text}}, \tau_{\text{ac}}\,\mathbb{1}[K > 1])$, garantissant une récupération bijective exacte des flux originaux non rembourrés.

#### Objet 16 : `DelayedStreamsCodecAdapter` et `AlignedDuplexStreams` (`synop-audio::streaming_tdt`)
- **Emplacement** : `crates/synop-audio/src/streaming_tdt.rs`.
- **Champs de `AlignedDuplexStreams`** : `audio_tokens: Vec<u32>` (`[aligned_frames, num_codebooks]`), `text_tokens: Vec<u32>` (`[aligned_frames]`), `original_frames`, `aligned_frames`, `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`.
- **Champs de `DelayedStreamsCodecAdapter`** : `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`, `text_pad_id`, `audio_pad_id: u32`.
- **Méthodes et invariants** :
  - `new(num_codebooks, text_delay_frames, text_pad_id, audio_pad_id)` & `new_with_acoustic_delay(...)` — exige `num_codebooks >= 1`.
  - `max_delay() -> usize`, `align_streams(audio_tokens, text_tokens) -> ComputeResult<AlignedDuplexStreams>`.
  - `extract_streams(aligned)` & `extract_from_slices(aligned_audio, aligned_text)` — inverse exact sans perte en aller-retour, y compris pour le cas limite $T = 0$.
  - `align_tensors(ctx, audio_tokens, text_tokens)` & `extract_tensors(ctx, aligned_audio, aligned_text)` — enveloppes `DenseTensor` `U32`.
  - `pack_joint_frame_tokens(aligned)` & `unpack_joint_frame_tokens(packed)` — empaquette/dépaquette les tables multi-flux Moshi en une seule passe `[T_aligned, 1 + num_codebooks]` sous la forme `[text_tok, cb_0, ..., cb_{K-1}]`.
- **Exposition FFI** : Adaptateur L3 natif Rust ; exposé opérationnellement via `AudioStreamEngine::{align_delayed_duplex_streams, extract_delayed_duplex_streams, pack_delayed_joint_tokens, unpack_delayed_joint_tokens}` dans `SynOP-Serve`.

---

### 4.3 Post-entraînement des Audio LM : GRPO multi-dictionnaires, distillation sur politique (OPD) et DPO

- **Références des articles** :
  - Zhihong Shao et al., *"DeepSeekMath"* (GRPO, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) ; *"Understanding R1-Zero-Like Training"* (Dr.GRPO, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)) ; Arash Ahmadian et al., *"Back to Basics: Revisiting REINFORCE-Style Optimization..."* (RLOO, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)).
  - Rishabh Agarwal, Nino Vieillard et al. (Google DeepMind), *"On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"* (GKD/OPD), ICLR 2024, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649).
  - Rafael Rafailov et al., *"Direct Preference Optimization"* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)) ; Mohammad Gheshlaghi Azar et al., *"IPO"* ([arXiv:2310.12036](https://arxiv.org/abs/2310.12036)) ; Yu Meng et al., *"SimPO"* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)).
- **Idée centrale et mathématiques** : Les modèles de langage parole/audio génèrent des jetons texte couplés à $Q$ flux de dictionnaires RVQ hiérarchiques. Un RL naïf à jetons plats ignore soit le naturel acoustique, soit laisse les dictionnaires acoustiques fins submerger les mises à jour sémantiques. SynOP décompose les log-probabilités en `(text, cb_0, ..., cb_{Q-1})`, pondère explicitement les canaux ($w_{\text{text}}, w_0, \dots, w_{Q-1}$, par défaut `[1.0, 0.5, 0.25, 0.25]`), pénalise les débits d'élocution audio-vers-texte anormaux par bornes quadratiques d'étendue `audio_text_alignment_loss`, et prend en charge l'OPD intermodal où un enseignant LLM purement textuel supervise les jetons sémantiques tandis qu'une référence acoustique figée ancre les dictionnaires RVQ $1\dots Q-1$ via la KL inverse (Reverse KL).

#### Objet 17 : `AudioLmGrpoTrainer` et `AudioLmGrpoConfig` (`synop-framework::rl`)
- **Emplacement** : `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **Champs de `AudioLmGrpoConfig`** : `train: TrainConfig`, `group_size` (`4`), `ppo_epochs` (`1`), `clip_low` (`0.2`), `clip_high` (`0.2`), `kl_beta` (`0.04`), `kl_estimator: KlEstimator` (`K3`), `advantage_kind: GrpoAdvantageKind` (`StandardGrpo`, `DrGrpo`, `Rloo`), `text_weight` (`1.0`), `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]`), `alignment_penalty_weight` (`0.05`), `min_frames_per_tok` (`1.0`), `max_frames_per_tok` (`8.0`).
- **Flux d'exécution (`train_step`)** : Génère `group_size` échantillons `AudioLmRollout` par invite, évalue les récompenses via `RewardFn` (par ex. `negative_wer_reward`, UTMOS, similarité de locuteur), soustrait `alignment_penalty_weight * audio_text_alignment_loss(spans, min, max)`, normalise les avantages de groupe (`GrpoGroupNormalizer` ou `RlooEstimator`), déplie et sépare les log-probabilités via `unflatten_audio_log_probs`, optimise `rvq_multi_codebook_grpo_loss` sur `ppo_epochs`, applique le pas de politique écrêté, publie optionnellement les poids via `WeightSyncPort` et vérifie la finitude des métriques.
- **Exposition FFI** : `synop_rl_audio_lm_grpo_trainer_{new,free,step}`, `synop_rl_audio_text_alignment_loss`, `SynopRlAudioLmGrpoConfig` (`176 B`, `align(8)`), `SynopAudioLmGrpoTrainerHandle` -> Rust, Python (`synop.rl.AudioLmGrpoTrainer` + `AudioLmGrpoStepRunner`), TypeScript (`AudioLmGrpoTrainer`), C99/C++20, C# (`SynOP.Rl.AudioLmGrpoTrainer`), Java 23.

#### Objet 18 : `AudioLmOpdTrainer`, `AudioLmOpdConfig` et `AudioLmOpdMode` (`synop-framework::distill`)
- **Emplacement** : `crates/synop-framework/src/distill/audio_opd.rs`.
- **Variantes de `AudioLmOpdMode`** :
  - `SpeechToSpeech` — enseignant Audio LM complet supervisant à la fois les log-probabilités texte et RVQ multi-dictionnaires via `opd_divergence_loss` pondérée (`ReverseKl` par défaut).
  - `TextTeacherToAudioStudent` — OPD intermodal où un enseignant LLM purement textuel note `text_ids` tandis que les dictionnaires acoustiques sont ancrés via `ReverseKl` (`acoustic_anchor_weight = 0.2`) à `acoustic_ref: Option<Arc<dyn ReferencePolicy>>` (avec repli sur la référence en cache ou les anciennes log-probabilités) afin de préserver l'identité du locuteur et le naturel vocal.
- **Exposition FFI** : `synop_rl_audio_lm_opd_trainer_{new,free,step}`, `SynopRlAudioLmOpdConfig` (`144 B`, `align(8)`), `SynopAudioLmOpdTrainerHandle` -> Rust, Python (`synop.distill.AudioLmOpdTrainer`), TypeScript (`AudioLmOpdTrainer`), C99/C++20, C#, Java 23.

#### Objet 19 : `AudioLmDpoTrainer` et `AudioLmDpoConfig` (`synop-framework::alignment`)
- **Emplacement** : `crates/synop-framework/src/alignment/audio_dpo.rs`.
- **Champs de `AudioLmDpoConfig`** : `train: TrainConfig`, `beta` (`0.1`, fini `> 0`), `loss_kind: DpoLossKind` (`Sigmoid`/DPO, IPO, cDPO, SimPO), `text_weight` (`1.0`), `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]`), `length_normalize` (`true`).
- **Flux d'exécution (`train_step`)** : Consomme `PreferencePair<AudioLmRollout>`, calcule les log-probabilités scalaires pondérées par canal et normalisées en longueur ainsi que les facteurs exacts de rétropropagation par jeton (`weighted_scalar_and_factors`), évalue `dpo_loss`, distribue les gradients à travers les canaux texte et RVQ, et applique l'étape tout en journalisant `audio_lm_dpo/{loss,accuracy,margin}`.
- **Exposition FFI** : `synop_rl_audio_lm_dpo_trainer_{new,free,step}`, `SynopRlAudioLmDpoConfig` (`128 B`, `align(8)`), `SynopAudioLmDpoTrainerHandle` -> Rust, Python (`synop.alignment.AudioLmDpoTrainer`), TypeScript (`AudioLmDpoTrainer`), C99/C++20, C#, Java 23.

---

### 4.4 Moteurs `SynOP-Serve` de génération audio et de flux continu duplex temps réel

- **Références des articles** : MusicGen ([arXiv:2306.05284](https://arxiv.org/abs/2306.05284)), VALL-E ([arXiv:2301.02111](https://arxiv.org/abs/2301.02111)), F5-TTS ([arXiv:2410.06885](https://arxiv.org/abs/2410.06885)), Stable Audio Open ([arXiv:2407.14358](https://arxiv.org/abs/2407.14358)), AudioLDM 2 ([arXiv:2308.05734](https://arxiv.org/abs/2308.05734)), Vocos ([arXiv:2306.00814](https://arxiv.org/abs/2306.00814)), HiFi-GAN ([arXiv:2010.05646](https://arxiv.org/abs/2010.05646)), Whisper-Streaming LocalAgreement-n ([arXiv:2307.14743](https://arxiv.org/abs/2307.14743)), Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)), Qwen3-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)).

#### Objet 20 : `UniversalAudioGenEngine` et primitives de génération audio (`SynOP-Serve/src/modalities/audio_gen.rs`)
- **Familles d'architectures (`AudioGenArchFamily`) et catalogue de 13 modèles (`AudioGenCatalogEntry`)** :
  - `ArMultiCodebookLm` (8 modèles : `musicgen`, `musicgen_melody`, `bark`, `parler_tts`, `orpheus_tts`, `cosyvoice`, `valle`, `kokoro_ar`) — exécute l'attention causale exclusivement à travers `synop_serve::ComposableKvCache` (débloquant Flash/Paged/AttentionSink/TurboQuant + CFG par lot `B=2`).
  - `FlowAudioDiT` (5 modèles : `stable_audio`, `audioldm2`, `f5_tts`, `kokoro`, `kokoro_flow`) — RoPE 1D + QK-RMSNorm + DiT AdaLN-Zero + masque de préfixe de référence optionnel pour le clonage vocal zero-shot.
- **Fonctions et types clés** :
  - `apply_delay_pattern(codes, pad_token_id)` & `deinterleave_delay_pattern(delayed, num_frames, pad_token_id)` — décalage diagonal exact à $K$ dictionnaires de MusicGen/Parler-TTS ($T \leftrightarrow T + K - 1$).
  - `sway_time_schedule(num_steps, sway_coef)` — calendrier EDO Sway Sampling exact de F5-TTS $t(u) = \operatorname{clamp}(u + s(\cos(\frac{\pi}{2}u) - 1 + u), 0, 1)$ pour $s \in [-1, 1]$ avec extrémités exactes $t_0 = 0, t_N = 1$.
  - `AudioVocoderKind` (`Conv1dNeuralCodec` convolution transposée HiFi-GAN/EnCodec, `IstftComplexHead` Vocos/ISTFTNet via `istft_ex`, `MelGriffinLim` via `mel_filterbank_ex` + `griffin_lim`).
  - `AudioGenConfig`, `AudioGenRequest`, `AudioGenOutput` (`to_wav_bytes`), `AudioGenTelemetry`, `encode_wav_pcm16`, `pcm_to_wav_bytes`, `interleave_channels`, `extract_log_mel_frames`.
- **Exposition FFI** : Moteur de service Rust externe `SynOP-Serve` (isolé des crates cœur selon `INV-5`).

#### Objet 21 : `AudioStreamEngine` et primitives duplex temps réel (`SynOP-Serve/src/modalities/audio_stream.rs`)
- **Familles d'architectures (`AudioStreamArchFamily`) et catalogue de 11 modèles (`AudioStreamCatalogEntry`)** :
  - `FullDuplexAudioLm` (`moshi`, `moshi_delayed`, `qwen2_5_omni`, `qwen3_omni`) — Transformer temporel + en profondeur au-dessus de `PagedAttentionSink` (`ComposableKvCache`) + `RecurrentStatePool` (`causal_conv1d_silu` + `gated_deltanet_recurrence`).
  - `StreamingConformerRnnt` (`conformer_rnnt`) — Conformer causal + `ComposableKvCache` à contexte gauche + prédicteur/joncteur RNN-T en flux continu.
  - `ChunkedWhisperAsr` (`whisper_streaming`) — fenêtre PCM glissante + `log_mel_spectrogram` + encodeur-décodeur Whisper + `LocalAgreement-2` exact.
  - `StreamingTtsVocoder` (`kyutai_tts`) — codec incrémental texte-vers-RVQ à flux différés + vocodeur spectral causal + COLA OLA.
  - `UnifiedStreamingTdtAsr` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`) — compose L3 `ErgodicSlidingWindowEncoder` + `TdtTransducerHead` + L5 `UnifiedAsrStreamController`.
- **Primitives temps réel** :
  - `AudioChunkRingBuffer` — tampon circulaire PCM `f32` avec suivi de débordement et `history_window` glissante bornée.
  - `OverlapAddSynthesizer` — partition exacte de l'unité par fenêtre de Hann Constant-Overlap-Add (COLA) (`fade_in[i] + fade_out[i] == 1.0`), rampe d'attaque et `fade_out_reset()` sans clic lors d'une interruption.
  - `StreamingVad` & `StreamingVadConfig` (`VadState::{Silence, SpeechStart, Speaking, EndpointDetected}`, `VadFrameMetrics`) — plancher de bruit de fond adaptatif (`-42 dBFS`, marge SNR `8 dB`), taux de passages par zéro `[0.003, 0.45]`, planéité spectrale de Wiener STFT (`<= 0.62`), ratio de bande vocale `[80 Hz, 4000 Hz]` (`>= 0.30`) et détection de fin de parole à temporisation.
  - `LocalAgreementBuffer` — stabilisateur exact du plus long préfixe commun LocalAgreement-$n$ de Macháček et al. (`insert_hypothesis`, `flush`, `rollback_to`).
  - `checkpoint_session` & `interrupt_and_rollback -> BargeInRollbackReceipt` — interruption CoW atomique ordonnée par flux rembobinant simultanément `ComposableKvCache`, `RecurrentStatePool`, `UnifiedAsrStreamController`, `ErgodicEncoderState` et `LocalAgreementBuffer` tout en atténuant la queue PCM résiduelle sans aucun recalcul de la conversation.
- **Exposition FFI** : Moteur de service Rust externe `SynOP-Serve` (isolé par `INV-5`).

---

## 5. Partie III — IA physique, robotique VLA, Real-Time Chunking, WAM et RL de politiques de flux

### 5.1 FAST — Tokenisation de séquences d'actions dans l'espace fréquentiel (DCT-II)

- **Référence de l'article** : Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, Sergey Levine (Physical Intelligence / UC Berkeley / Stanford), *"FAST: Efficient Action Tokenization for Vision-Language-Action Models"*, RSS 2025, [arXiv:2501.09747](https://arxiv.org/abs/2501.09747).
- **Idée centrale et mathématiques** : La discrétisation naïve pas par pas de trajectoires robotiques haute fréquence (50–200 Hz) produit des séquences de jetons fortement corrélées dont l'information marginale tend vers zéro à mesure que la fréquence de contrôle augmente, nuisant à l'entraînement autorégressif des VLA. FAST transforme chaque segment d'horizon d'action $a_{0:H-1, d}$ dans le domaine fréquentiel via la **transformée en cosinus discrète de type II orthonormée (DCT-II)**, concentrant l'énergie des mouvements lisses dans les coefficients basse fréquence, puis quantifie via une échelle $s > 0$ :
  $$c_k = \alpha_k \sum_{n=0}^{H-1} a_n \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right), \quad \alpha_0 = \sqrt{\frac{1}{H}}, \quad \alpha_{k>0} = \sqrt{\frac{2}{H}}, \quad q_k = \operatorname{round}(s \cdot c_k) \in \mathbb{Z}$$
  Le décodage déquantifie $\hat{c}_k = q_k / s$ et applique la **DCT inverse de type III orthonormée (IDCT-III)** $\hat{a}_n = \sum_{k=0}^{H-1} \alpha_k \hat{c}_k \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right)$, offrant une inversion exacte ($\|\hat{a} - a\|_\infty < 10^{-5}$) sur les coefficients non quantifiés.

#### Objet 22 : `fast_dct_action_encode` (`synop-compute`)
- **Emplacement** : `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_encode`, CUDA `cuda_fast_dct_action_encode` / `synop_fast_dct_ii`).
- **Signature** : `pub fn fast_dct_action_encode(ctx: &ComputeContext, actions: &DenseTensor, scale: f32) -> ComputeResult<(DenseTensor, DenseTensor)>`.
- **Invariants et exécution** : Valide un tenseur dense `F32` `[B, H, A]` de dimensions non vides et un facteur `scale > 0` fini. S'exécute nativement sur CPU multi-cœurs (accumulation de base en `f64`) et CUDA NVRTC (`synop_fast_dct_ii`), en retournant `(quantized_tokens_i32: [B, H, A] I32, exact_coeffs_f32: [B, H, A] F32)` avec arrondi `i32` écrêté.
- **Exposition FFI (tous les 7 langages)** : `synop_fast_dct_action_encode` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.fast_dct_action_encode`, TypeScript `compute.fastDctActionEncode`, C99/C++20, C# `SynopCompute.FastDctActionEncode`, Java 23 `Compute.fastDctActionEncode`, Go `synop.FastDctActionEncode`.

#### Objet 23 : `fast_dct_action_decode` (`synop-compute`)
- **Emplacement** : `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_decode`, CUDA `cuda_fast_dct_action_decode` / `synop_fast_idct_iii`).
- **Signature** : `pub fn fast_dct_action_decode(ctx: &ComputeContext, tokens: &DenseTensor, scale: f32) -> ComputeResult<DenseTensor>`.
- **Invariants et exécution** : Accepte un tenseur dense `[B, H, A]` en `ScalarDType::I32` (classes spectrales quantifiées) ou `ScalarDType::F32` (coefficients continus ; `scale = 1.0` restitue l'aller-retour exact), et retourne les trajectoires continues reconstruites `[B, H, A]` (`F32`) sur CPU ou CUDA.
- **Exposition FFI (tous les 7 langages)** : `synop_fast_dct_action_decode` -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go.

---

### 5.2 Real-Time Chunking (RTC) par comblement de préfixe

- **Référence de l'article** : Physical Intelligence, *"Real-Time Execution of Action Chunking Flow Policies"* (RTC), NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).
- **Idée centrale et mathématiques** : L'exécution asynchrone par segments d'actions fait se chevaucher l'inférence de la politique du segment $k+1$ avec l'exécution physique du segment $k$. Comme $d$ pas de temps s'écoulent durant l'inférence, un remplacement naïf de segment introduit des discontinuités brutales d'accélération (pics d'à-coup / jerk) aux jonctions de segments. RTC fige le préfixe déjà engagé $0 \le t < L_{\text{pre}}$ au bit près et assure une transition lisse sur la fenêtre de délai d'inférence $L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H)$ à l'aide d'un masque doux exponentiel normalisé strictement décroissant :
  $$w_{\text{prev}}(t) = \begin{cases} 1, & 0 \le t < L_{\text{pre}}, \\ \dfrac{e^{-\lambda u_t} - e^{-\lambda}}{1 - e^{-\lambda}}, & u_t = \dfrac{t - L_{\text{pre}} + 1}{W_{\text{trans}} + 1}, \; L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H), \\ 0, & \text{otherwise}, \end{cases}$$
  produisant $a_{\text{out}}[t] = w_{\text{prev}}(t)\, a_{\text{prev}}[t] + (1 - w_{\text{prev}}(t))\, a_{\text{prop}}[t]$.

#### Objet 24 : `RtcChunkStitcher` (`synop-nn::looped_diffusion_mobius`)
- **Emplacement** : `crates/synop-nn/src/looped_diffusion_mobius.rs`.
- **Méthodes et invariants** :
  - `soft_mask_weights(horizon, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — valide `horizon > 0`, `committed_prefix_len <= horizon`, `soft_mask_decay > 0` fini ; bascule proprement vers une décroissance linéaire `1.0 - u` lorsque `1 - exp(-decay) <= 1e-6`.
  - `blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon, action_dim, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — valide les longueurs exactes de tranche `horizon * action_dim`, rejette toute valeur non finie (`NaN`/`Inf`) dans l'un ou l'autre segment, copie `0..committed_prefix_len` **au bit près** depuis `prev_chunk`, mélange la zone de transition et copie les pas de suffixe restants **au bit près** depuis `proposed_chunk`.
  - `build_rtc_training_prefix_mask(horizon, simulated_delay) -> Vec<f32>` — construit les masques binaires de conditionnement RTC au temps d'entraînement (`1.0` sur le préfixe figé `0..simulated_delay.min(horizon)`, `0.0` sur le suffixe prédit).
- **Exposition FFI (tous les 7 langages)** : `synop_rtc_blend_prefix_inpaint` (`crates/synop-ffi/src/nn/looped_diffusion.rs`) -> Rust, Python `synop.nn.rtc_blend_prefix_inpaint`, TypeScript `nn.rtcBlendPrefixInpaint`, C99/C++20 `synop::nn::rtc_blend_prefix_inpaint`, C# `NnUtils.RtcBlendPrefixInpaint`, Java 23 `Nn.rtcBlendPrefixInpaint`, Go `synop.RtcBlendPrefixInpaint`.

---

### 5.3 Modèles du monde latents conditionnés par l'action et têtes de contrôle continu

- **Références des articles** :
  - Danijar Hafner et al., *"Mastering Diverse Domains through World Models"* (DreamerV3, [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)) ; Mahmoud Assran et al., *"V-JEPA 2"* ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)).
  - Physical Intelligence, *$\pi_0$* ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)) & *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)) ; Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)) ; Moo Jin Kim et al., *OpenVLA* ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)) & *OpenVLA-OFT* ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)).
- **Idée centrale et mathématiques** : Les modèles du monde d'action latents déroulent $z_{t+1} = f_\theta(z_t, a_t, c)$ dans un espace latent compact (évitant l'accumulation d'erreurs dans l'espace pixel), tandis que les têtes VLA continues unifient la régression directe L1/MSE de segments d'actions (ACT / OpenVLA-OFT) et les champs de vitesses Rectified Flow $v_\theta(a_\tau, \tau, c)$ intégrés depuis un bruit gaussien $a_1 \sim \mathcal{N}(0, I)$ jusqu'aux actions propres $a_0$ ($\pi_0$ / GR00T N1).

#### Objet 25 : `ActionConditionedDynamics` et `ActionConditionedDynamicsConfig` (`synop-nn::world_physical`)
- **Emplacement** : `crates/synop-nn/src/world_physical.rs`.
- **Champs** : `d_latent`, `d_action`, `d_cond: usize` ; `action_in`, `action_out: Linear` (encodeur d'action `Linear -> SiLU -> Linear`) ; `dit_block: ConditionedDiTBlock` (transition DiT AdaLN-Zero) ; `reward_head: Option<Linear>` (prédicteur scalaire de récompense/continuation moyenné sur `PORT_REWARD = "reward"`).
- **Méthodes et traits** : `new(ctx, cfg, rng)`, `step_dynamics_with_overlay(ctx, latent: [B, S, D_latent], action: [B, D_action] | [B, H, D_action], extra_cond, encoder_kv, position_ids, prefix, overlay) -> (z_next, Option<reward>)` (moyenne automatiquement les segments d'actions 3D sur l'horizon `H`). Implémente `Module` et `PortModule` (`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, `"reward"` optionnel).
- **Exposition FFI** : `synop_nn_action_dynamics_{new,free,step}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionDynamicsHandle`) -> Rust, Python (`synop.nn.ActionConditionedDynamics`), TypeScript, C99/C++20, C# (`ActionConditionedDynamics`), Java 23.

#### Objet 26 : `ContinuousActionHead`, `ActionHeadMode` et `ActionSafetyConfig` (`synop-nn::world_physical`)
- **Emplacement** : `crates/synop-nn/src/world_physical.rs`.
- **Énumérations et configuration de sûreté** :
  - `ActionHeadMode::{DirectRegression, FlowVelocity}`.
  - `ActionSafetyConfig` : `min_bounds: Vec<f32>`, `max_bounds: Vec<f32>`, `max_delta_per_step: Option<Vec<f32>>`, `enforce_finite: bool` ; `symmetric(action_dim, limit, max_delta)`, `validate(action_dim)`, `enforce_on_chunk(ctx, raw_chunk, prev_proprio)` — impose la **vérification obligatoire `GATE-07` de dtype `F32`/`F64`** (rejetant les sorties d'actionneur BF16/FP16/INT8), le rejet immédiat de `NaN`/`Inf`, l'écrêtage séquentiel de vitesse de variation ancré sur `prev_proprio` et les bornes strictes de l'espace de travail par DoF.
- **Méthodes et traits** :
  - `forward_action_with_overlay(...)` — en mode `DirectRegression`, émet `[B, H, D_action]` sécurisé ; en mode `FlowVelocity`, prédit la vitesse brute $v_\theta(x_t, t, c)$.
  - `denoise_action_chunk(ctx, scheduler, cond, prev_proprio, num_steps, seed, counter, prefix, overlay)` — exécute une intégration complète Rectified Flow / Diffusion en `num_steps` pas à partir d'un bruit gaussien déterministe Couche 0 `Philox4x32` et applique `ActionSafetyConfig` sur le segment final.
  - Implémente `Module` et `PortModule` (prise en charge complète LoRA via `ParamOverlay`).
- **Exposition FFI** : `synop_nn_action_head_{new,free,forward}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionHeadHandle`) et Couche 4 `synop_model_action_safety_bounds_{new,free,clamp}` (`crates/synop-ffi/src/model/multimodal.rs`) -> Rust, Python (`synop.nn.ContinuousActionHead`), TypeScript, C99/C++20, C#, Java 23.

---

### 5.4 Moteur d'exécution asynchrone double système S2 VLM <-> S1 de contrôle haute fréquence

- **Références des articles** :
  - NVIDIA Research, *"GR00T N1: An Open Foundation Model for Generalist Humanoid Robots"*, Mars 2025, [arXiv:2503.14734](https://arxiv.org/abs/2503.14734).
  - Figure AI, *"Helix: A Vision-Language-Action Model for Generalist Humanoid Control"*, Publication technique, Févr. 2025.
  - Mustafa Shukor et al. (Hugging Face & Sorbonne Univ.), *"SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics"*, Juin 2025, [arXiv:2506.01844](https://arxiv.org/abs/2506.01844).
  - Shanghai AI Laboratory, *"Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation"* (`InternVLA-N1` / DualVLN, [arXiv:2512.08186](https://arxiv.org/abs/2512.08186)) & *"InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy"* ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)).
  - Physical Intelligence, *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)) + *RTC* ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)).
- **Idée centrale et mathématiques** : La manipulation humanoïde et mobile agile découple le raisonnement sémantique (**Système 2** : VLM/VLN à 2–9 Hz publiant des objectifs latents et des étiquettes de sous-tâches) de l'exécution visuomotrice réactive (**Système 1** : politique Flow/Diffusion à 50–200 Hz s'exécutant par ticks de 5–20 ms sans attendre le Système 2). La sûreté exige des époques de plan strictement monotones, un raccordement de segments RTC en temps réel, un amortissement par chien de garde sur plan périmé ($a_t = \gamma_{\text{damp}} a_{t-1}$ lorsque `now_ms - issued_at_ms > max_stale_ms`), un amortissement en cas d'épuisement de segment, un écrêtage strict par tick de l'amplitude et de la vitesse de variation, ainsi qu'un arrêt d'urgence instantané à couple nul / vitesse nulle.

#### Objet 27 : `AsyncDualSystemCoordinator`, `ActionSafetySpec`, `RtcChunkConfig` et `System2LatentPlan` (`synop-serve`)
- **Emplacement** : `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **Structures** :
  - `ActionSafetySpec` (`action_dim: usize`, `max_abs_action: f32`, `max_delta_per_tick: f32`, `emergency_stop: bool` ; `validate()`).
  - `RtcChunkConfig` (`chunk_horizon`, `committed_prefix_len`, `inference_delay_steps: usize`, `soft_mask_decay: f32` ; `validate()`).
  - `System2LatentPlan` (`epoch: u64`, `issued_at_ms: f64`, `latent_goal: Vec<f32>`, `subtask_tag: String`).
  - `DualSystemTickOutput` (`action: Vec<f32>`, `active_plan_epoch`, `plan_age_ms`, `stale_plan_fallback`, `emergency_stopped`, `clamped_by_safety`, `chunk_step_idx`, `tick_jitter_ms`).
  - `DualSystemTelemetry` (`total_ticks`, `system2_plans_published`, `system1_chunks_stitched`, `rtc_prefix_steps_preserved`, `rtc_transition_steps_blended`, `stale_plan_ticks`, `safety_clamp_events`, `emergency_stop_ticks`, `max_tick_jitter_ms`, `mean_tick_jitter_ms`).
- **Méthodes et garanties temps réel** :
  - `new(safety, rtc_config, nominal_tick_ms, max_stale_ms)` & `with_stale_damping(factor)` (`DEFAULT_STALE_DAMPING = 0.85`).
  - `publish_system2_plan(plan)` — impose une époque `epoch` strictement croissante, un horodatage `issued_at_ms` monotone non décroissant et un `latent_goal` fini non vide.
  - `submit_system1_chunk(plan_epoch, raw_chunk, now_ms)` — raccorde le nouveau segment à la queue non exécutée de `active_chunk` : préserve `0..committed_prefix_len` à l'identique, mélange `committed_prefix_len..committed_prefix_len + inference_delay_steps` avec $w_{\text{old}} = \exp(-\lambda k)$ et écrête chaque pas séquentiellement selon `ActionSafetySpec`.
  - `control_tick(now_ms) -> ServeResult<DualSystemTickOutput>` — rejette les horodatages non monotones, mesure la gigue de tick `|dt - nominal_tick_ms|`, applique une hiérarchie de sûreté prioritaire : (1) vecteur nul immédiat en cas d'`emergency_stop`, (2) amortissement multiplicatif de vitesse (`stale_damping_factor`) lorsqu'aucun plan n'existe ou que `plan_age_ms > max_stale_ms`, (3) amortissement de sous-alimentation lorsque le segment S1 est épuisé, et (4) `clamp_action_step` final imposant `|a_t - a_{t-1}| <= max_delta_per_tick` et `|a_t| <= max_abs_action`.
- **Exposition FFI** : Coordinateur Couche 5 natif Rust en inférence pure (`INV-5`) ; câblé par session dans `SynOP-Serve::modalities::vla::UniversalVlaEngine`.

---

### 5.5 RL robotique et de politiques de flux : ReinFlow, Flow Q-Learning (FQL) et PPO par segments d'actions

#### 5.5.1 ReinFlow — RL en ligne pour les politiques Flow Matching
- **Référence de l'article** : Tonghe Zhang, Chao Yu, Sichang Su, Yu Wang (CMU / Tsinghua / UT Austin), *"ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning"*, NeurIPS 2025, [arXiv:2505.22094](https://arxiv.org/abs/2505.22094).
- **Idée centrale et mathématiques** : Les trajectoires de flux EDO déterministes sont dépourvues de vraisemblances d'action calculables et souffrent d'effondrement de l'exploration en RL en ligne. ReinFlow injecte un bruit d'exploration apprenable et borné par étape $\sigma_{k,d} = \exp(\log \sigma_{k,d})$ dans chacune des $K$ transitions de débruitage, transformant le chemin de flux en une chaîne de Markov gaussienne à temps discret dotée d'une log-vraisemblance de trajectoire et d'une entropie différentielle conjointe exactes en forme fermée :
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \sum_{d=0}^{D-1} -\frac{1}{2}\!\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right), \quad H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1}\!\left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right)$$
  L'optimisation du substitut écrêté PPO/GRPO $\mathcal{L} = -\min(r A, \operatorname{clip}(r) A) - c_H H(\pi_\theta) + \beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ donne des gradients analytiques exacts par rapport aux moyennes de flux $\mu_{k,d}$ et aux échelles de bruit $\log\sigma_{k,d}$ :
  $$\frac{\partial \log \pi_\theta}{\partial \mu_{k,d}} = \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \log \pi_\theta}{\partial \log\sigma_{k,d}} = \frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1$$

##### Objet 28 : `ReinFlowTrainer`, `ReinFlowConfig`, `reinflow_gaussian_log_prob` et `reinflow_step_loss` (`synop-framework::rl`)
- **Emplacement** : `crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`.
- **Types** : `ReinFlowConfig` (`clip_low = 0.2`, `clip_high = 0.2`, `entropy_coef = 0.01`, `kl_beta = 0.02`, `kl_estimator = KlEstimator::K3`, `min_log_sigma = -10.0`, `max_log_sigma = 2.0`, `use_dr_grpo = false`), `ReinFlowTrajectoryInput<'a>`, `ReinFlowStepOutput`, `ReinFlowGroupReport`, `ReinFlowTrainer`.
- **Fonctions et méthodes** :
  - `reinflow_gaussian_log_prob(mu, log_sigma, next_actions) -> (total_lp, per_step_lps)`.
  - `reinflow_step_loss(mu, log_sigma, next_actions, old_log_prob, advantage, ref_log_prob, cfg) -> ReinFlowStepOutput` — borne `log_ratio` dans `[-20, 20]` pour prévenir tout débordement, calcule les gradients analytiques exacts `d_mu` et `d_log_sigma` (en soustrayant `entropy_coef` de `d_log_sigma`) et prend en charge les estimateurs KL de référence `K1`/`K2`/`K3` de Schulman.
  - `ReinFlowTrainer::{new, with_callback, step_trajectory, step_group, reset_telemetry}` — `step_group` effectue la normalisation relative par groupe GRPO ou Dr.GRPO sur les trajectoires partageant `group_id` et met à l'échelle les gradients par élément d'un facteur $1 / B$.
- **Invariants** : Rejette tout `log_sigma` en dehors de `[min_log_sigma, max_log_sigma]` (globalement borné à `[-20.0, 10.0]`), évite la singularité $\sigma \to 0$ ou le débordement, et vérifie la finitude de tous les gradients et métriques.
- **Exposition FFI (tous les 7 langages)** : `synop_reinflow_step_loss` (`crates/synop-ffi/src/rl/multimodal_training.rs`) avec les POD à taille fixe `SynopReinFlowConfig` (`56 B`, `align(8)`) et `SynopReinFlowResult` (`64 B`, `align(8)`) -> Rust, Python `synop.rl.reinflow_step_loss`, TypeScript `rl.reinflowStepLoss`, C99/C++20 `synop::rl::reinflow_step_loss`, C# `RlOps.ReinFlowStepLoss`, Java 23 `Rl.reinFlowStepLoss`, Go `synop.ReinFlowStepLoss`.

#### 5.5.2 Flow Q-Learning (FQL) — RL de flux hors ligne et en ligne sans BPTT
- **Référence de l'article** : Seohong Park, Qiyang Li, Sergey Levine (UC Berkeley), *"Flow Q-Learning"*, ICML 2025, [arXiv:2502.02538](https://arxiv.org/abs/2502.02538).
- **Idée centrale et mathématiques** : Rétropropager les gradients de fonction Q à travers des solveurs EDO de flux itératifs en $K$ étapes provoque une forte explosion ou disparition des gradients (instabilité BPTT). FQL découple l'expressivité multi-étapes de l'optimisation RL en une étape via trois pertes couplées avec **zéro rétropropagation à travers l'EDO** :
  $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\big\|v_\theta(a_t, s, t) - (a_1 - a_0)\big\|_2^2, \qquad \mathcal{L}_Q = \Big(Q_\psi(s, a) - \big(r + \gamma(1 - d) Q_{\bar{\psi}}(s', a')\big)\Big)^2$$
  $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{1\text{step}}) + \frac{\alpha_{\text{distill}}}{D}\big\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\big\|_2^2$$
  donnant les gradients exacts en forme fermée `d_v_pred`, `d_q_pred` et `d_a_1step = actor_weight * (-d_q_da + alpha_distill * (2 / D) * (a_1step - a_flow_sg))`.

##### Objet 29 : `FlowQlearningTrainer`, `FlowQlearningConfig`, `flow_bc_interpolant` et `fql_step` (`synop-framework::rl`)
- **Emplacement** : `crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`.
- **Types** : `FlowQlearningConfig` (`gamma = 0.99`, `alpha_distill = 10.0`, `bc_weight = 1.0`, `critic_weight = 1.0`, `actor_weight = 1.0`), `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `FlowQlearningTrainer`.
- **Fonctions et méthodes** :
  - `flow_bc_interpolant(a0_noise, a1_data, t) -> FrameworkResult<Vec<f64>>` — valide `t in [0, 1]` et calcule l'interpolant linéaire Rectified Flow $(1 - t) a_0 + t a_1$.
  - `fql_step(input, cfg) -> FrameworkResult<FqlStepOutput>` — évalue les 3 termes et retourne les gradients analytiques exacts `(d_v_pred, d_q_pred, d_a_1step)` ainsi que `td_target`, `td_error`, `distill_mse` et les métriques structurées `fql/*`.
  - `FlowQlearningTrainer::{new, with_callback, step_fql, step_fql_batch, reset_telemetry}` — suit les moyennes courantes BC, critique, acteur, MSE de distillation et valeurs Q au fil des lots.
- **Exposition FFI (tous les 7 langages)** : `synop_fql_step` (`crates/synop-ffi/src/rl/multimodal_training.rs`) avec les POD à taille fixe `SynopFqlConfig` (`40 B`, `align(8)`) et `SynopFqlResult` (`64 B`, `align(8)`) -> Rust, Python `synop.rl.fql_step`, TypeScript `rl.fqlStep`, C99/C++20 `synop::rl::fql_step`, C# `RlOps.FqlStep`, Java 23 `Rl.fqlStep`, Go `synop.FqlStep`.

#### 5.5.3 PPO par segments d'actions avec écrêtage de sûreté et imagination Dyna/WAM
- **Références des articles** : John Schulman et al., *"Proximal Policy Optimization Algorithms"* ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)) ; Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)) ; Danijar Hafner et al., *DreamerV3* ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)).

##### Objet 30 : `RoboticsChunkPpoTrainer`, `RoboticsChunkPpoConfig` et `clamp_action_chunk_safe` (`synop-framework::rl`)
- **Emplacement** : `crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`.
- **`clamp_action_chunk_safe(raw_chunk, horizon, action_dim, low, high, max_delta) -> FrameworkResult<(Vec<f32>, u32)>`** : Rejette toute entrée non finie, impose les bornes de position articulaire `[low[d], high[d]]`, impose la limite de vitesse de variation consécutive `|a[t,d] - a[t-1,d]| <= max_delta` et compte le nombre exact de violations pour le façonnage de récompense.
- **Champs de `RoboticsChunkPpoConfig`** : `train: TrainConfig`, `rollout_chunks` (`16`), `ppo_epochs` (`4`), `gamma` (`0.99`), `gae_lambda` (`0.95`), `clip_range` (`0.2`), `vf_coef` (`0.5`), `entropy_coef` (`0.005`), `kl_beta` (`0.05`, ancre VLA/BC pré-entraînée), `kl_estimator` (`K3`), `safety_penalty_coef` (`0.1`), `enforce_safety_bounds` (`true`), `imagination_horizon` (`0`), `imagined_loss_weight` (`0.5`).
- **`RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`** : Collecte des segments d'actions à horizon fuyant, réévalue les log-probabilités exactes lorsque l'écrêtage de sûreté modifie les actions brutes, façonne les récompenses (`raw_rew - safety_penalty_coef * violations`), calcule le GAE sur les segments réels ainsi qu'un GAE segmenté sur d'éventuels rollouts synthétiques Dyna/WAM (`ChunkWorldImaginer`), combine les gradients de politique réels et imaginés avec une pondération normalisée $1 / (1 + w_{\text{imag}})$, s'ancre aux log-probabilités de référence BC/VLA pré-entraînées et synchronise les poids via `WeightSyncPort`.
- **Exposition FFI** : Entraîneur Couche 6 générique natif Rust (traits SPI `ActionChunkPolicy`, `ActionChunkEnv`, `ChunkWorldImaginer`).

---

### 5.6 Moteur de service universel de robotique VLA `SynOP-Serve`

- **Références des articles** : $\pi_0$ ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)), $\pi_{0.5}$ ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)), FAST ([arXiv:2501.09747](https://arxiv.org/abs/2501.09747)), RTC ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)), GR00T N1 ([arXiv:2503.14734](https://arxiv.org/abs/2503.14734)), Helix (Figure AI 2025), SmolVLA ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)), InternVLA-N1 ([arXiv:2512.08186](https://arxiv.org/abs/2512.08186)), InternVLA-M1 ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)), RDT-1B ([arXiv:2410.07864](https://arxiv.org/abs/2410.07864)), CogACT ([arXiv:2411.19650](https://arxiv.org/abs/2411.19650)), OpenVLA ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)), OpenVLA-OFT ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)), RT-2 ([arXiv:2307.15818](https://arxiv.org/abs/2307.15818)), Octo ([arXiv:2405.12213](https://arxiv.org/abs/2405.12213)), ACT ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)).

#### Objet 31 : `UniversalVlaEngine` et composants VLA robotiques (`SynOP-Serve/src/modalities/vla.rs`)
- **Familles d'architectures (`VlaArchFamily`) et catalogue de 14 modèles (`VlaCatalogEntry`)** :
  - `FlowMatchingExpert` (11 modèles : `pi0`, `pi0_5`, `pi0_5_fast_rtc`, `gr00t_n1`, `groot_n1_async`, `helix`, `internvla_n1`, `internvla_m1`, `smolvla`, `rdt_1b`, `cogact`) — encodeur de patchs multi-caméras SigLIP/ViT (`SiglipVisionEncoder`) + `ProprioEncoder` + réseau dorsal VLM partagé à cache KV `UniversalLlmEngine` + `FlowActionExpert` (Transformer à attention croisée AdaLN-Zero + EDO d'Euler Rectified Flow issu de `NoiseFlowScheduler`).
  - `DiscreteActionToken` (3 modèles : `openvla`, `rt2`, `octo`) — VLM contraint par une `GrammarBitmaskFsm` 1 bit (`synop_serve::compile_action_chunk_fsm`) imposant mathématiquement l'émission de jetons d'action discrets valides sur 256 classes pendant `horizon * action_dim` étapes suivies d'un EOS, puis déquantifié via `ActionNormStats` (`quantize_bin`, `dequantize_bin`, `dequantize_tokens`, `normalize_continuous_dim`, `unnormalize_chunk`).
- **Sous-systèmes temps réel en boucle fermée** :
  - `TemporalEnsembler` — assemblage temporel exponentiel exact ACT/OpenVLA/$\pi_0$ $w(\text{age}) = e^{-k \cdot \text{age}} / \sum_j e^{-k \cdot \text{age}_j}$ sur les segments d'actions qui se chevauchent, adossé au `ControlWindowSlot` de la Couche 4.
  - `enforce_action_safety` — barrière de sûreté à 4 étages : (1) repli d'arrêt d'urgence immédiat sur NaN/Inf maintenant la dernière commande sûre connue, (2) `ActionSafetyBounds` Couche 4 via `ActionConstraintMode::ContinuousSafetyBounds`, (3) limitation optionnelle d'à-coup/accélération du 2e ordre (`max_accel_per_step`), et (4) limitation de vitesse par DoF (`max_delta_per_step`).
  - **Points d'intégration de pointe** : `encode_action_chunk_fast_dct`, `decode_action_chunk_fast_dct`, `stitch_rtc_action_chunk`, `build_rtc_training_prefix_mask`, `init_dual_system_coordinator`, `init_default_dual_system_coordinator` (auto-configure `5.0 ms` / 200 Hz pour `helix`, `8.33 ms` / 120 Hz pour `groot_n1_async`, `20.0 ms` / 50 Hz pour `pi0_5_fast_rtc` & `internvla_n1`), `publish_system2_vlm_plan`, `submit_system1_rtc_chunk`, `step_system1_control_tick`, `set_dual_system_emergency_stop`, `dual_system_telemetry`.
  - **Points d'intégration WAM / MPC et RL en ligne** : `propose_action_candidates` (bifurcation KV CoW sans recalcul via `UniversalLlmEngine::fork_sequence` pour le scoring Best-of-N / MPC par modèle du monde) et méthodes de mise à jour de politique en ligne `LiveActionChunkAdapter` (`predict_action_chunk_with_logprob`, `evaluate_action_chunk_logprob`, `update_live_action_adapter`, `apply_action_chunk_grad_step`).
- **Exposition FFI** : Moteur de service Rust externe `SynOP-Serve` (isolé par `INV-5`).

---

## 6. Matrice complète de vérification FFI inter-langages et POD

SynOP expose ses primitives de parole/audio et de robotique des Couches 1, 3, 4 et 6 à travers `crates/synop-ffi` (`libsynop_ffi`, protégé par le pare-feu de paniques `ffi_guard`, le `ErrorSlot` TLS `!needs_drop` de `1032 B` et des assertions de taille POD sur 4 niveaux).

### 6.1 Primitives de pointe directes sur 7 langages (Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go 1.22+)

| Couche | Objet cœur Rust | Symbole ABI C99 (`libsynop_ffi`) | Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | C# / .NET 8 (`SynOP.*`) | Java 23 Panama (`rs.synop.*`) | Go 1.22+ (`synop.*`) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| L1 | `tdt_transducer_forward_loss` | `synop_tdt_transducer_forward_loss` | `compute.tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| L1 | `tdt_greedy_decode` | `synop_tdt_greedy_decode` | `compute.tdt_greedy_decode` | `compute.tdtGreedyDecode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| L1 | `fast_dct_action_encode` | `synop_fast_dct_action_encode` | `compute.fast_dct_action_encode` | `compute.fastDctActionEncode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| L1 | `fast_dct_action_decode` | `synop_fast_dct_action_decode` | `compute.fast_dct_action_decode` | `compute.fastDctActionDecode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| L3 | `RtcChunkStitcher::blend_prefix_inpaint` | `synop_rtc_blend_prefix_inpaint` | `nn.rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| L6 | `negative_wer_reward` | `synop_negative_wer_reward` | `rl.negative_wer_reward` | `rl.negativeWerReward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| L6 | `reinflow_step_loss` | `synop_reinflow_step_loss` | `rl.reinflow_step_loss` | `rl.reinflowStepLoss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| L6 | `fql_step` | `synop_fql_step` | `rl.fql_step` | `rl.fqlStep` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 6.2 Poignées FFI cœur audio, NN monde/physique et entraîneurs + POD à taille fixe

| Catégorie | Objet(s) cœur Rust | Export(s) ABI C99 | Taille POD / poignée | Couverture des langages |
| :--- | :--- | :--- | :---: | :--- |
| L1 CTC / RNN-T | `ctc_loss_fwd_bwd`, `rnnt_loss_fwd_bwd` | `synop_compute_ctc_loss_fwd_bwd`, `synop_audio_rnnt_loss_fwd_bwd` | Poignée Tensor | Rust, Py, TS, C/C++, C#, Java 23 (Go via ABI C99) |
| L1 Audio DSP | 24 noyaux spectraux/DSP (`stft_ex`, `griffin_lim`, `mfcc`, `spec_augment_batch`, ...) | `synop_audio_*` (`synop_c_audio.h`) | `SynopAudioStftConfig` (`20 B`), `SynopAudioCatalog` (`72 B`) | Rust, Py, TS, C/C++, C#, Java 23 (Go via ABI C99) |
| L3 Modèles et frontaux audio | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer`, `FsqQuantizer`, 10 frontaux | `synop_audio_{conformer_block,rnnt_model,rvq,fsq,...}_*` | Poignées opaques 8B | Rust, Py, TS, C/C++, C#, Java 23 (Go via ABI C99) |
| L3/L4 Contrôle physique | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyBounds` | `synop_nn_action_dynamics_*`, `synop_nn_action_head_*`, `synop_model_action_safety_bounds_*` | Poignées opaques 8B | Rust, Py, TS, C/C++, C#, Java 23 (Go via ABI C99) |
| L6 Entraîneurs audio | `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`, `audio_text_alignment_loss` | `synop_rl_audio_lm_{grpo,dpo,opd}_trainer_*`, `synop_rl_audio_text_alignment_loss` | PODs `176 B` / `128 B` / `144 B` / `32 B` | Rust, Py, TS, C/C++, C#, Java 23 (Go via ABI C99) |
| L6 PODs RL robotique | `ReinFlowConfig`/`Result`, `FlowQlearningConfig`/`Result` | `synop_reinflow_step_loss`, `synop_fql_step` | PODs `56 B` / `64 B` / `40 B` / `64 B` | Tous les 7 langages |
| Orchestrateurs natifs Rust | `TdtTransducerHead`, `ErgodicSlidingWindowEncoder`, `DelayedStreamsCodecAdapter`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator`, `OfflineStreamingConsistencyTrainer`, `RoboticsChunkPpoTrainer`, moteurs `SynOP-Serve` | APIs de crates Rust (`synop_audio`, `synop_serve`, `synop_framework`, `synop_llm_serve`) | Rust natif sans surcoût | Rust (et couche binaire/service `SynOP-Serve`) |

---

:::details Liste de contrôle de vérification et des invariants architecturaux
- **Isolation des couches (`INV-5`)** : `crates/synop-serve/src/exec/multimodal_runtime.rs` n'importe aucun symbole de la Couche 6 (`synop-framework`) et ne contient aucune boucle d'entraînement ni optimiseur.
- **Précision numérique des actionneurs (`GATE-07`)** : `ContinuousActionHead::ActionSafetyConfig::enforce_on_chunk` (`synop-nn`) et `UniversalVlaEngine::enforce_action_safety` (`SynOP-Serve`) imposent tous deux la précision `F32`/`F64` et rejettent ou déclenchent l'arrêt d'urgence sur toute commande d'actionneur non finie (`NaN`/`Inf`).
- **Mémoire bornée en flux continu** : `ErgodicSlidingWindowEncoder` rogne et réduit `k_ring`/`v_ring` à `<= window_size * d_model` ; `AsrStreamSession` plafonne `frame_buffer` à `<= ergodic_window_frames` en mode `StreamingLowLatency` ; `AudioStreamEngine` associe l'éviction `PagedAttentionSink` au retour arrière d'interruption CoW atomique.
- **Reproductibilité déterministe** : `griffin_lim`, `spec_augment`, `spec_augment_batch`, `ContinuousActionHead::denoise_action_chunk` et `FlowActionExpert::denoise_action_chunk` dérivent leur stochasticité exclusivement de flux PRNG déterministes `Philox4x32` ou `SplitMix64`.
:::
