# Band 4: Spracherkennung (ASR), Streaming-Duplex-Audio & Physical AI / Robotik-VLA & WAM

:::tldr
- **Umfang (Band 4 der SynOP Paper-zu-Objekt-Referenzenzyklopädie)** | Bildet **59 verifizierte Forschungspapiere und technische Publikationen** aus den Bereichen **Spracherkennung (ASR)**, **neuronale Audio-Codecs & Vollduplex-Streaming-Audio** sowie **Physical AI / Robotik-VLA, Real-Time Chunking (RTC), World Action Models (WAM) & Flow-Policy-RL** direkt auf jedes implementierte Rust-`struct`, `enum`, `trait` und jede `fn` über die Schichten 1, 3, 5, 6 sowie das externe `SynOP-Serve` ab.
- **Architektonische Trennung** | Modellagnostische DSP-Primitive, Alignment-Lattices und spektrale Aktions-Codecs liegen in Schicht 1 (`synop-compute`); neuronale Sprach-, Codec- und physische Steuerungsmodule liegen in Schicht 3 (`synop-audio`, `synop-nn`); reine Inferenz-Koordinatoren für Streaming-ASR und Dual-System-Robotik liegen in Schicht 5 (`synop-serve`, `INV-5` ohne Training); Destillations-, Präferenz-Alignment- und RL-Trainer liegen in Schicht 6 (`synop-framework`); konkrete HuggingFace-/LeRobot-Modellkataloge liegen ausschließlich im externen `SynOP-Serve`.
- **Echtzeit- & Sicherheitsgarantien** | Erzwingt begrenzten ergodischen $O(W)$-Sliding-Window-Speicher, Copy-on-Write-(CoW-)Barge-in-Rollback ohne Neuberechnung, `GATE-07`-FP32-/FP64-Aktorik-Präzision, Not-Aus bei nicht-endlichen Werten, Arbeitsraum-/Geschwindigkeits-/Ruckbegrenzung je Freiheitsgrad (DoF) sowie abhängigkeitsfreie polyglotte Freigabe über `libsynop_ffi`.
:::

---

## 1. End-to-End-Architektur: Vereinheitlichtes Streaming-ASR & Dual-System-200-Hz-Robotikregelung

SynOP vereint latenzarme Vollduplex-Sprachpipelines und hochfrequente Closed-Loop-Robotikregelung auf demselben geschichteten Substrat. Beide Domänen teilen harte Echtzeitanforderungen: begrenzten Zustandsspeicher über unbegrenzte Datenströme hinweg, exakten deterministischen Fallback bei Diskontinuitäten (Barge-in oder veraltete Pläne) sowie eine saubere Trennung zwischen hochfrequenten inneren Regelkreisen und niederfrequentem globalem Kontext bzw. Post-Training.

```mermaid
flowchart LR
    subgraph ASR["Vereinheitlichte Streaming-ASR- und Vollduplex-Audio-Pipeline"]
        PCM["PCM-Audiostream (16-24 kHz)"] --> RING["AudioChunkRingBuffer und StreamingVad (RMS, ZCR, Flatness)"]
        RING --> FRONT["LogMelFrontend / STFT (synop-audio)"]
        FRONT --> ERG["ErgodicSlidingWindowEncoder (Begrenzter O(W)-RoPE-Ring)"]
        ERG --> TDT["TdtTransducerHead (tdt_greedy_decode Frame-Sprung)"]
        TDT --> CTRL["UnifiedAsrStreamController (AsrExecutionMode-Umschaltung + CoW-Barge-In)"]
        CTRL --> DSM["DelayedStreamsCodecAdapter (Moshi / Kyutai RVQ + Textverzögerung)"]
        DSM --> VOC["OverlapAddSynthesizer / Vocoder (Hann-COLA-PCM)"]
    end

    subgraph VLA["Asynchrone Dual-System-Regelschleife S2-VLM zu S1 200 Hz RTC"]
        CAM["Mehrkamera-RGB + Prompt"] --> S2["System-2-VLM (7-9 Hz latenter Plan)"]
        S2 --> COORD["AsyncDualSystemCoordinator (Stale-Watchdog + Epochen-Sperre)"]
        PROP["Propriozeptionszustand (50-200 Hz)"] --> S1["System-1-FlowActionExpert / ContinuousActionHead"]
        COORD --> S1
        S1 --> DCT["fast_dct_action_decode (FAST Orthonormale IDCT-III)"]
        DCT --> RTC["RtcChunkStitcher (Festgeschriebenes Präfix + Exp-Soft-Maske)"]
        RTC --> SAFE["ActionSafetySpec und GATE-07-Clamp (Grenzen + Slew + Not-Aus)"]
        SAFE --> ACT["Roboter-Aktoren (5-ms-Tick-Ausgabe + Telemetrie)"]
    end

    subgraph POST["Schicht-6-Post-Training und 7-Sprachen-FFI-Substrat"]
        L6A["Audio-Destillation / Alignment / RL (OfflineStreamingConsistency, AudioLmOpd, AudioLmDpo, AudioLmGrpo + -WER)"]
        L6R["Robotik-RL (ReinFlow SDE, FlowQlearning FQL, RoboticsChunkPpo + WAM)"]
        ABI["libsynop_ffi C99-ABI (Rust, Python, TS, C/C++, C#, Java 23, Go)"]
    end

    CTRL -.-> L6A
    SAFE -.-> L6R
    TDT --> ABI
    RTC --> ABI
    L6A --> ABI
    L6R --> ABI
```

---

## 2. Gesamtindex der Forschungspapiere (59 verifizierte Publikationen)

Jede nachfolgende Zitation wurde gegen primäre Publikationsnachweise verifiziert. Verfügt ein industrielles System über keinen arXiv-Preprint (wie etwa Helix von Figure AI), wird es ausdrücklich als technische Publikation gekennzeichnet, statt ihm eine spekulative Kennung zuzuweisen.

### 2.1 Spracherkennung (ASR), akustisches DSP & vereinheitlichte Streaming-Modelle

| # | Kurzname | Exakter Titel des Papers | Autoren / Labor | Publikationsort / Jahr | Referenz |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **GLA** | *Signal Estimation from Modified Short-Time Fourier Transform* | D. W. Griffin, J. S. Lim (MIT) | IEEE Trans. ASSP 1984 | IEEE ASSP-32(2), S. 236–243 |
| 2 | **FGLA** | *A Fast Griffin-Lim Algorithm* | N. Perraudin, P. Balazs, P. L. Søndergaard | IEEE WASPAA 2013 | WASPAA 2013 |
| 3 | **CTC** | *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks* | A. Graves, S. Fernández, F. Gomez, J. Schmidhuber (IDSIA) | ICML 2006 | ICML 2006, S. 369–376 |
| 4 | **RNN-T** | *Sequence Transduction with Recurrent Neural Networks* | A. Graves (Univ. of Toronto) | ICML 2012 Workshop | [arXiv:1211.3711](https://arxiv.org/abs/1211.3711) |
| 5 | **SpecAugment** | *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition* | D. S. Park et al. (Google Brain) | Interspeech 2019 | [arXiv:1904.08779](https://arxiv.org/abs/1904.08779) |
| 6 | **Conformer** | *Conformer: Convolution-augmented Transformer for Speech Recognition* | A. Gulati et al. (Google) | Interspeech 2020 | [arXiv:2005.08100](https://arxiv.org/abs/2005.08100) |
| 7 | **Whisper** | *Robust Speech Recognition via Large-Scale Weak Supervision* | A. Radford et al. (OpenAI) | ICML 2023 | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) |
| 8 | **TDT / Parakeet-TDT** | *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* | H. Xu, F. Jia, S. Majumdar, H. Huang, S. Watanabe, B. Ginsburg (NVIDIA & CMU) | ICML 2023 | [arXiv:2304.06795](https://arxiv.org/abs/2304.06795) |
| 9 | **Whisper-Streaming** | *Turning Whisper into Real-Time Transcription System* | D. Macháček, R. Dabre, O. Bojar (Charles Univ. & NICT) | IJCNLP-AACL 2023 Demo | [arXiv:2307.14743](https://arxiv.org/abs/2307.14743) |
| 10 | **Cache-Aware FastConformer** | *Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition* | NVIDIA | Preprint 2023–2024 | [arXiv:2312.17279](https://arxiv.org/abs/2312.17279) |
| 11 | **Moonshine** | *Moonshine: Speech Recognition for Live Transcription and Voice Commands* | N. Jeffries, E. King, M. Kudlur, G. Nicholson, J. Wang, P. Warden (Useful Sensors) | Preprint 2024 | [arXiv:2410.15608](https://arxiv.org/abs/2410.15608) |
| 12 | **FireRedASR** | *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration* | Xiaohongshu Inc. | Preprint Jan. 2025 | [arXiv:2501.14350](https://arxiv.org/abs/2501.14350) |
| 13 | **Qwen3-ASR** | *Qwen3-ASR Technical Report* | Qwen Team (Alibaba) | Techn. Bericht Jan. 2026 | [arXiv:2601.21337](https://arxiv.org/abs/2601.21337) |
| 14 | **Moonshine v2** | *Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications* | Useful Sensors / Moonshine AI | Preprint Feb. 2026 | [arXiv:2602.12241](https://arxiv.org/abs/2602.12241) |
| 15 | **FireRedASR2S** | *FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System* | Xiaohongshu Inc. | Preprint März 2026 | [arXiv:2603.10420](https://arxiv.org/abs/2603.10420) |
| 16 | **Uni-ASR** | *Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition* | Alibaba (Qwen & Tongyi AI Lab) | Preprint März 2026 | [arXiv:2603.11123](https://arxiv.org/abs/2603.11123) |
| 17 | **MCR-RNNT** | *Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization* | NVIDIA | Preprint Apr. 2026 | [arXiv:2604.19079](https://arxiv.org/abs/2604.19079) |

### 2.2 Neuronale Audio-Codecs, Vollduplex-Sprache, Audiogenerierung & Post-Training

| # | Kurzname | Exakter Titel des Papers | Autoren / Labor | Publikationsort / Jahr | Referenz |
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
| 27 | **Moshi** | *Moshi: a speech-text foundation model for real-time dialogue* | A. Défossez et al. (Kyutai Labs) | Techn. Bericht Okt. 2024 | [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) |
| 28 | **F5-TTS** | *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* | Y. Chen et al. | Preprint Okt. 2024 | [arXiv:2410.06885](https://arxiv.org/abs/2410.06885) |
| 29 | **Qwen2.5-Omni** | *Qwen2.5-Omni Technical Report* | Qwen Team (Alibaba) | Techn. Bericht März 2025 | [arXiv:2503.20215](https://arxiv.org/abs/2503.20215) |
| 30 | **DSM (Kyutai STT/TTS)** | *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* | Kyutai Labs | Preprint Sep. 2025 | [arXiv:2509.08753](https://arxiv.org/abs/2509.08753) |
| 31 | **Qwen3-Omni** | *Qwen3-Omni Technical Report* | Qwen Team (Alibaba) | Techn. Bericht Sep. 2025 | [arXiv:2509.17765](https://arxiv.org/abs/2509.17765) |
| 32 | **GKD / OPD** | *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* | R. Agarwal, N. Vieillard et al. (Google DeepMind) | ICLR 2024 | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) |
| 33 | **DPO** | *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* | R. Rafailov et al. (Stanford) | NeurIPS 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| 34 | **IPO** | *A General Theoretical Paradigm to Understand Learning from Human Preferences* | M. G. Azar et al. (Google DeepMind) | AISTATS 2024 | [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) |
| 35 | **SimPO** | *Simple Preference Optimization with a Reference-Free Reward* | Y. Meng et al. | NeurIPS 2024 | [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) |
| 36 | **GRPO (DeepSeekMath)** | *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* | Z. Shao et al. (DeepSeek) | Preprint Feb. 2024 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |
| 37 | **RLOO** | *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs* | A. Ahmadian et al. (Cohere / Cohere For AI) | ACL 2024 | [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) |
| 38 | **Dr.GRPO** | *Understanding R1-Zero-Like Training: A Critical Perspective* | Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, M. Lin (Sea AI Lab / NUS / SMU) | Preprint März 2025 | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) |

### 2.3 Physical AI, Robotik-VLA, World Action Models & Flow-Policy-RL

| # | Kurzname | Exakter Titel des Papers | Autoren / Labor | Publikationsort / Jahr | Referenz |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 39 | **PPO** | *Proximal Policy Optimization Algorithms* | J. Schulman et al. (OpenAI) | Preprint 2017 | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |
| 40 | **DreamerV3** | *Mastering Diverse Domains through World Models* | D. Hafner et al. | Nature / Preprint 2023 | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) |
| 41 | **ACT (ALOHA)** | *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* | T. Z. Zhao, V. Kumar, S. Levine, C. Finn (Stanford / UW / UC Berkeley) | RSS 2023 | [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) |
| 42 | **RT-2** | *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* | A. Brohan et al. (Google DeepMind) | CoRL 2023 | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) |
| 43 | **Octo** | *Octo: An Open-Source Generalist Robot Policy* | Octo Model Team (UC Berkeley / Stanford / CMU / DeepMind) | RSS 2024 | [arXiv:2405.12213](https://arxiv.org/abs/2405.12213) |
| 44 | **OpenVLA** | *OpenVLA: An Open-Source Vision-Language-Action Model* | M. J. Kim, K. Pertsch, S. Karamcheti et al. (Stanford / UC Berkeley / TRI) | CoRL 2024 | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| 45 | **RDT-1B** | *RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation* | S. Liu, L. Wu, B. Li et al. (Tsinghua Univ.) | ICLR 2025 | [arXiv:2410.07864](https://arxiv.org/abs/2410.07864) |
| 46 | **$\pi_0$** | *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* | Physical Intelligence | RSS 2025 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 47 | **CogACT** | *CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation* | Q. Li, Y. Liang, Z. Wang et al. (MSRA & Tsinghua) | Preprint Nov. 2024 | [arXiv:2411.19650](https://arxiv.org/abs/2411.19650) |
| 48 | **FAST** | *FAST: Efficient Action Tokenization for Vision-Language-Action Models* | K. Pertsch, K. Stachowicz, B. Ichter, D. Driess, S. Nair, Q. Vuong, O. Mees, C. Finn, S. Levine (Physical Intelligence / UC Berkeley / Stanford) | RSS 2025 | [arXiv:2501.09747](https://arxiv.org/abs/2501.09747) |
| 49 | **FQL** | *Flow Q-Learning* | S. Park, Q. Li, S. Levine (UC Berkeley) | ICML 2025 | [arXiv:2502.02538](https://arxiv.org/abs/2502.02538) |
| 50 | **OpenVLA-OFT** | *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success* | M. J. Kim, C. Finn, P. Liang (Stanford) | RSS 2025 | [arXiv:2502.19645](https://arxiv.org/abs/2502.19645) |
| 51 | **Helix** | *Helix: A Vision-Language-Action Model for Generalist Humanoid Control* | Figure AI | Technische Publikation Feb. 2025 | Offizielle Figure-AI-Veröffentlichung (keine arXiv-ID) |
| 52 | **GR00T N1** | *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots* | NVIDIA Research (L. Fan, Y. Zhu et al.) | Preprint März 2025 | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) |
| 53 | **$\pi_{0.5}$** | *$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization* | Physical Intelligence | CoRL 2025 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) |
| 54 | **ReinFlow** | *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* | T. Zhang, C. Yu, S. Su, Y. Wang (CMU / Tsinghua / UT Austin) | NeurIPS 2025 | [arXiv:2505.22094](https://arxiv.org/abs/2505.22094) |
| 55 | **SmolVLA** | *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* | M. Shukor, R. Cadene, T. Wolf et al. (Hugging Face & Sorbonne Univ.) | Preprint Juni 2025 | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) |
| 56 | **RTC** | *Real-Time Execution of Action Chunking Flow Policies* | Physical Intelligence | NeurIPS 2025 | [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) |
| 57 | **V-JEPA 2** | *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* | M. Assran et al. (Meta FAIR) | Preprint Juni 2025 | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |
| 58 | **InternVLA-M1** | *InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy* | Shanghai AI Laboratory (InternRobotics) | Preprint Okt. 2025 | [arXiv:2510.13778](https://arxiv.org/abs/2510.13778) |
| 59 | **InternVLA-N1** | *Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation* | Shanghai AI Laboratory (InternRobotics) | Preprint Dez. 2025 | [arXiv:2512.08186](https://arxiv.org/abs/2512.08186) |

---

## 3. Teil I — Spracherkennung (ASR), spektrales DSP & Streaming-Transducer

### 3.1 Token-and-Duration Transducer (TDT / NVIDIA Parakeet-TDT)

- **Paper-Zitat**: Hainan Xu, Fei Jia, Somshubra Majumdar, He Huang, Shinji Watanabe, Boris Ginsburg (NVIDIA & CMU), *"Efficient Sequence Transduction by Jointly Predicting Tokens and Durations"*, ICML 2023, [arXiv:2304.06795](https://arxiv.org/abs/2304.06795).
- **Kernidee & Mathematik**: Standard-RNN-T erhöht den akustischen Encoder-Frame-Index strikt um $t \leftarrow t + 1$ bei Blank-Emissionen und um $t \leftarrow t$ bei Label-Emissionen, wodurch jeder Stille- und stationäre Vokal-Frame eine Auswertung des Joint-Netzwerks erzwingt. TDT entkoppelt das Joint-Netzwerk in zwei bedingt unabhängige Köpfe über Tokens $v \in \mathcal{V} \cup \{\varnothing\}$ und Kandidatendauern $d \in \mathcal{D} \subset \mathbb{Z}_{\ge 0}$:
  $$P(v, d \mid t, u) = P_{\text{tok}}(v \mid t, u)\, P_{\text{dur}}(d \mid t, u)$$
  Die exakte Vorwärtsrekursion im Log-Raum über das $(T+1) \times (U+1)$-Gitter summiert über Mehrfach-Frame-Blank-Sprünge ($d > 0$) und Label-Emissionen ($d \ge 0$):
  $$\alpha(t', u) = \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{>0}}} \big[\alpha(t, u) + \log P_{\text{tok}}(\varnothing \mid t, u) + \log P_{\text{dur}}(d \mid t, u)\big] \;\oplus\; \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{\ge 0}}} \big[\alpha(t, u-1) + \log P_{\text{tok}}(y_u \mid t, u-1) + \log P_{\text{dur}}(d \mid t, u-1)\big]$$
  wobei $\oplus$ für `log_add_exp` steht. Während der Inferenz überspringt die Emission eines Tokens $v$ mit vorhergesagter Dauer $d > 0$ direkt $d - 1$ Zwischen-Frames und erzielt damit bis zu $2.82\times$ Beschleunigung beim ASR-Decoding.

#### Objekt 1: `tdt_transducer_forward_loss` (`synop-compute`)
- **Speicherort**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (Kernel in `crates/synop-compute/src/kernels/multimodal_frontier_cpu.rs::cpu_tdt_transducer_forward_loss_slice`).
- **Signatur**: `pub fn tdt_transducer_forward_loss(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, targets: &[Vec<u32>], input_lengths: &[usize], durations: &[usize], blank_id: u32) -> ComputeResult<f32>`.
- **Tensor-Formen & Invarianten**:
  - `token_logits: [B, T, U+1, V]` (`F32`, zusammenhängend, strikt endlich) und `duration_logits: [B, T, U+1, D_dur]` (`F32`, übereinstimmend mit `[B, T, U+1]`).
  - `durations` muss nicht-leer sein, `D_dur` entsprechen und mindestens ein $d > 0$ enthalten, damit Blank-Übergänge Vorwärtsfortschritt garantieren.
  - Lehnt `blank_id >= V`, `input_lengths[b] == 0 || > T`, Ziel-Labels `>= V` oder gleich `blank_id`, nicht-endliche Logits sowie unerreichbare Endzustände `(T_b, U_b)` ab.
  - Akkumuliert die DP-Tabelle $\alpha$ im `f64`-Log-Raum mit stabilisiertem `log_softmax_into_f64` und `log_add_exp_f64` und liefert die auf $\ge 0.0$ begrenzte Batch-mittlere NLL zurück.
- **FFI-Freigabe (alle 7 Sprachen)**: `synop_tdt_transducer_forward_loss` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.tdt_transducer_forward_loss`, TypeScript `compute.tdtTransducerForwardLoss`, C99/C++20 `synop::compute::tdt_transducer_forward_loss`, C# `SynopCompute.TdtTransducerForwardLoss`, Java 23 `Compute.tdtTransducerForwardLoss`, Go `synop.TdtTransducerForwardLoss`.

#### Objekt 2: `tdt_greedy_decode` (`synop-compute`)
- **Speicherort**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (Kernel `cpu_tdt_greedy_decode_slice`).
- **Signatur**: `pub fn tdt_greedy_decode(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, durations: &[usize], blank_id: u32, max_symbols_per_step: usize) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)>`.
- **Invarianten & Latenzsicherheit**:
  - Nimmt Einzeläußerungs-Logits `[T, V]` und `[T, D_dur]` entgegen und gibt `(emitted_tokens, frame_timestamps, frames_skipped)` zurück.
  - **Blank-Fortschrittsgarantie**: Wählt `argmax(token_logits[t]) == blank_id` zusammen mit `argmax(duration_logits[t])` eine Dauer $d = 0$, wählt der Decoder automatisch die am höchsten bewertete positive Dauer $d > 0$ und verhindert so Endlosschleifen beim Decoding.
  - **Obergrenze für Null-Dauer-Emissionen**: Aufeinanderfolgende Nicht-Blank-Emissionen mit $d = 0$ an einem einzelnen Frame $t$ werden auf `max_symbols_per_step >= 1` begrenzt; danach wird `t += 1` erzwungen.
  - Protokolliert exakt `frames_skipped += next_t - t - 1`, sobald ein Schritt Frames überspringt.
- **FFI-Freigabe (alle 7 Sprachen)**: `synop_tdt_greedy_decode` -> Rust, Python `synop.compute.tdt_greedy_decode`, TypeScript `compute.tdtGreedyDecode`, C99/C++20 `synop::compute::tdt_greedy_decode`, C# `SynopCompute.TdtGreedyDecode`, Java 23 `Compute.tdtGreedyDecode`, Go `synop.TdtGreedyDecode`.

#### Objekt 3: `TdtTransducerHead` (`synop-audio`)
- **Speicherort**: `crates/synop-audio/src/streaming_tdt.rs`.
- **Felder**: `enc_dim`, `pred_dim`, `joint_dim`, `vocab_size`, `num_durations: usize`; `enc_proj`, `pred_proj`, `token_proj`, `duration_proj: Linear`; `init_pred_state: DenseTensor` (`[1, 1, D_pred]` BOS-/Blank-Anfangszustand).
- **Methoden & Traits**:
  - `new(ctx, enc_dim, pred_dim, joint_dim, vocab_size, num_durations, rng)` — deterministische `SplitMix64`-Initialisierung, lehnt Nulldimensionen ab.
  - `forward_joint(ctx, enc_out, pred_out)` — berechnet `tanh(enc_proj(enc_out)[:, :, None, :] + pred_proj(pred_out)[:, None, :, :])` über L1-`binary_broadcast(Add)` + `activation(Tanh)` und projiziert auf `(token_logits [B, T, U+1, V], duration_logits [B, T, U+1, D_dur])`.
  - `compute_loss(...)` — führt `forward_joint` aus und delegiert direkt an L1-`tdt_transducer_forward_loss`.
  - `greedy_decode_utterance(...)` & `greedy_decode_with_pred_state(...)` — akzeptiert `[T, D_enc]` oder `[1, T, D_enc]`, führt `forward_joint` gegen `init_pred_state` oder einen expliziten `[1, 1, D_pred]`-Zustand aus und delegiert direkt an `tdt_greedy_decode`.
  - Implementiert `synop_nn::Module` (`param_refs`, `param_muts`, `named_parameters`).
- **FFI-Freigabe**: Rust-natives L3-Modul (verwendet von `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel`); seine zugrunde liegenden L1-Kernel `tdt_transducer_forward_loss` und `tdt_greedy_decode` sind in allen 7 Sprachen freigegeben.

---

### 3.2 CTC & RNN-Transducer (Graves 2006 / Graves 2012)

- **Paper-Zitate**:
  - Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber, *"Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks"*, ICML 2006.
  - Alex Graves, *"Sequence Transduction with Recurrent Neural Networks"*, ICML 2012 Workshop, [arXiv:1211.3711](https://arxiv.org/abs/1211.3711).
- **Kernidee & Mathematik**: CTC eliminiert eine Vorabsegmentierung auf Frame-Ebene über eine Blank-erweiterte Kollapsabbildung $\mathcal{B}$ und Vorwärts-Rückwärts-Marginalisierung über `[T, B, V]`-Frame-Verteilungen unter bedingter Unabhängigkeit. RNN-T hebt die bedingte Unabhängigkeitsannahme von CTC auf, indem es einen akustischen Transkriptions-Encoder $f_t$ mit einem autoregressiven Label-Vorhersagenetzwerk $g_u$ innerhalb eines gemeinsamen Gitters $J(t, u) \in \mathbb{R}^{V}$ koppelt und exakte Vorwärts- ($\alpha$) sowie Rückwärtswahrscheinlichkeiten ($\beta$) für das Streaming-Alignment berechnet:
  $$\frac{\partial (-\log P(\mathbf{y}|\mathbf{x}))}{\partial \text{logit}_{t,u,v}} = \frac{e^{\alpha(t,u)+\beta(t,u)}}{P(\mathbf{y}|\mathbf{x})}\, p(v|t,u) - \mathbb{1}[v=\varnothing]\,\gamma_\varnothing(t,u) - \mathbb{1}[v=y_{u+1}]\,\gamma_y(t,u)$$

#### Objekt 4: `ctc_loss_fwd_bwd` (`synop-compute`)
- **Speicherort**: `crates/synop-compute/src/specialized_ops.rs`.
- **Signatur**: `pub fn ctc_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[Vec<u32>], blank: u32) -> ComputeResult<(f32, DenseTensor)>`.
- **Invarianten**: Erwartet 3D-`[T, B, V]`-Logits; führt eine exakte Vorwärts-Rückwärts-DP im `f64`-Log-Raum aus, erzwingt `assert_finite_if_strict` auf den skalaren Verlust sowie den Gradiententensor `dlogits` und bindet nahtlos an `synop-math`-Autograd (`Tape::ctc_loss`) an.
- **FFI-Freigabe**: `synop_compute_ctc_loss_fwd_bwd` (`crates/synop-ffi/src/compute/extra_ops.rs`) -> Rust, Python, TypeScript (`compute_ctc_loss_fwd_bwd`), C99/C++20, C# (`SynopCompute.CtcLossFwdBwd`), Java 23 Panama FFM (über C99-Header aus Go aufrufbar).

#### Objekt 5: `rnnt_loss_fwd_bwd` (`synop-compute::domains::audio`, re-exportiert in `synop-audio::dsp`)
- **Speicherort**: `crates/synop-compute/src/domains/audio.rs`.
- **Signatur**: `pub fn rnnt_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[i32], logit_lens: &[i32], target_lens: &[i32], blank_id: i32) -> ComputeResult<(f32, DenseTensor)>`.
- **Invarianten & Ausführung**: Validiert 4D-`[B, T, U, V]`, `targets.len() == B * (U - 1)` und `0 <= blank_id < V`. Läuft nativ auf CUDA über den kompilierten NVRTC-Kernel `synop_rnnt_fwd_bwd_f32` (mit `F64`-Geräte-DP-Tabellen `d_alpha`/`d_beta`) sowie über einen exakten `f64`-CPU-Referenzpfad und gibt `(batch_mean_loss, grad_logits)` zurück.
- **FFI-Freigabe**: `synop_audio_rnnt_loss_fwd_bwd` (`crates/synop-ffi/src/audio/dsp.rs`) -> Rust, Python, TypeScript, C99/C++20, C#, Java 23.

#### Objekt 6: `RnntTransducerModel` (`synop-audio::models`)
- **Speicherort**: `crates/synop-audio/src/models.rs`.
- **Felder**: `d_model`, `joint_dim`, `vocab_size`, `blank_id: usize`; `enc_proj: Linear`, `pred_embed: Embedding`, `pred_proj: Linear`, `joint_out: Linear`.
- **Methoden & Traits**:
  - `forward_joint(ctx, enc_frames, pred_tokens, batch, u_len)` — zu 100 % geräte-residentes `binary_broadcast(Add)` + `activation(Tanh)` + `joint_out`, das `[B, T, U, V]` ohne D2H-Kopien erzeugt.
  - `compute_rnnt_loss(...)` — stellt das BOS-Token `blank_id` voran, um `[B, U]`-Vorhersageeingaben aufzubauen, und ruft `rnnt_loss_fwd_bwd` auf.
  - `greedy_decode(ctx, enc_frames, max_symbols_per_step)` — frame-synchrones Streaming-Greedy-Decoding mit strikter Ablehnung nicht-endlicher Logits und begrenzter Emissionsanzahl je Frame (`max_symbols_per_step.max(1)`).
  - Implementiert `Module` und `PortModule` (mit `ParamOverlay`-LoRA-/Quantisierungsinjektion).
- **FFI-Freigabe**: `synop_audio_rnnt_model_{new,free,forward_joint,greedy_decode}` (`crates/synop-ffi/src/audio/models_catalog.rs`, opakes Handle `SynopAudioRnntModelHandle`) -> Rust, Python (`synop.audio.RnntTransducerModel`), TypeScript (`audio.RnntTransducerModel`), C99/C++20, C#, Java 23.

---

### 3.3 Conformer, spektrale DSP-Frontends, SpecAugment & Fast Griffin-Lim

- **Paper-Zitate**:
  - Anmol Gulati et al. (Google), *"Conformer: Convolution-augmented Transformer for Speech Recognition"*, Interspeech 2020, [arXiv:2005.08100](https://arxiv.org/abs/2005.08100).
  - Daniel S. Park et al. (Google Brain), *"SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition"*, Interspeech 2019, [arXiv:1904.08779](https://arxiv.org/abs/1904.08779).
  - Daniel W. Griffin & Jae S. Lim, *"Signal Estimation from Modified Short-Time Fourier Transform"*, IEEE Trans. ASSP 1984; Nathanaël Perraudin, Peter Balazs, Peter L. Søndergaard, *"A Fast Griffin-Lim Algorithm"*, IEEE WASPAA 2013.
  - Alec Radford et al. (OpenAI), *"Robust Speech Recognition via Large-Scale Weak Supervision"* (Whisper), ICML 2023, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356).
- **Kernidee & Mathematik**:
  - **Conformer-Macaron-Block**: Bettet globale Multi-Head-Self-Attention (MHSA) und lokale gegatete tiefenweise Faltung zwischen zwei Halbschritt-Feed-Forward-Netzwerke ein:
    $$\tilde{x} = x + \tfrac{1}{2}\operatorname{FFN}_1(x), \quad x' = \tilde{x} + \operatorname{MHSA}(\tilde{x}), \quad x'' = x' + \operatorname{Conv}(x'), \quad y = \operatorname{Norm}\!\left(x'' + \tfrac{1}{2}\operatorname{FFN}_2(x'')\right)$$
  - **Fast-Griffin-Lim-Momentum-Phasenrekonstruktion**: Beschleunigt die alternierende STFT-/iSTFT-Betragsprojektion durch Trägheitsextrapolation $\tilde{c}_k = \mathcal{S}(x_k) - \frac{\mu}{1+\mu} c_{k-1}$, gefolgt von Einheitsphasennormierung $c_{k+1} = M \odot \tilde{c}_k / \|\tilde{c}_k\|$.

#### Objekt 7: `ConformerBlock` (`synop-audio::models`)
- **Speicherort**: `crates/synop-audio/src/models.rs`.
- **Felder**: `d_model`, `num_heads`, `conv_kernel: usize`; `ffn1_up`, `ffn1_down`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `conv_pw1` (`D -> 2D` für GLU), `conv_dw: DenseTensor` (`[D, K]`), `conv_pw2`, `ffn2_up`, `ffn2_down: Linear`; `norm_ffn1`, `norm_attn`, `norm_conv`, `norm_ffn2`, `norm_final: RmsNorm`.
- **Invarianten & Ausführung**: Erzwingt `d_model % num_heads == 0` und ein ungerades `conv_kernel` (symmetrisches Padding `K / 2`). Der gesamte Vorwärtsdurchlauf (`forward_infer` / `forward_infer_with_overlay`) ist zu 100 % geräte-resident mittels L1-`sdpa`, `scale_inplace_f32(0.5)`, `conv1d(..., groups = d_model)`, `activation(Sigmoid/Silu)` und `ParamOverlay`-LoRA-Unterstützung. Implementiert `Module` und `PortModule`.
- **FFI-Freigabe**: `synop_audio_conformer_block_{new,free,forward}` (`SynopAudioConformerBlockHandle`) -> Rust, Python (`synop.audio.ConformerBlock`), TypeScript (`audio.ConformerBlock`), C99/C++20, C# (`SynOP.Domains.ConformerBlock`), Java 23.

#### Objekt 8: Schicht-1-Audio-DSP-Kernel-Suite (`synop-compute::domains::audio` + `special_domain_ops::spectral` + `synop-audio::dsp`)
- **Speicherort**: `crates/synop-compute/src/domains/audio.rs`, `crates/synop-compute/src/special_domain_ops/spectral.rs`, re-exportiert in `crates/synop-audio/src/dsp.rs`.
- **Implementierte Primitive & Typen**:
  - **STFT / iSTFT**: `stft`, `istft` (COLA-Normierung über quadrierte Fenster), `StftPadMode` (`Reflect`, `ConstantZero`), `StftConfig` (`n_fft`, `hop_length`, `window`, `center`, `pad_mode`, `normalized`), `stft_ex`, `istft_ex` (exaktes Center-Pad-Trimming auf `orig_len`), `stft_batch`, `istft_batch` (Mehrkern-CPU-Parallelität über den Batch).
  - **Mel & Cepstral**: `MelScaleKind` (`Htk`, `Slaney`), `mel_filterbank_matrix`, `mel_filterbank_ex` (mit optionaler Slaney-Flächennormierung $2 / (f_r - f_l)$), `log_mel_spectrogram`, `DbScaleKind` (`Power` $10\log_{10}$, `Magnitude` $20\log_{10}$), `amplitude_to_db` (mit `amin`-Untergrenze & `top_db`-Begrenzung), `dct_ii_matrix` (orthonormale DCT-II), `mfcc`, `compute_deltas` (lineare Regression $\Delta / \Delta\Delta$), `cmvn_normalize` (äußerungsweise `f64`-Mittelwert-Varianz-Normierung).
  - **Vocoding, Resampling & Kompandierung**: `griffin_lim` (Fast-Griffin-Lim-Momentum $\mu \in [0, 0.99]$ mit deterministischer zufälliger Anfangsphase über `PhiloxSampler`), `resample_sinc` (Kaiser-Bessel-$I_0$-gefensterter Anti-Aliasing-Sinc-Resampler), `preemphasis` ($y_n = x_n - \alpha x_{n-1}$), `mu_law_encode` / `mu_law_decode` (ITU-T-G.711-Kompandierung).
  - **Augmentierung & Phase-Vocoder**: `spec_augment` (Philox-geseedetes `FrequencyMasking` + `TimeMasking`), `spec_augment_batch` (ergänzt stückweise lineares `TimeWarping` je Batch-Element), `time_stretch_complex` (tonhöhenerhaltender Phase-Vocoder), `pitch_shift_waveform` (Phase-Vocoder-Dehnung + Sinc-Resampling).
- **FFI-Freigabe**: Alle 24 DSP-Kernel werden als `synop_audio_*` in `crates/synop-ffi/src/audio/dsp.rs` mit größenfixiertem `SynopAudioStftConfig` (`20 B`, `align(4)`) und `SynopAudioCatalog` (`72 B`, `align(4)`) exportiert.

#### Objekt 9: Schicht-3-Akustik-Frontend- & Vocoder-Objekte (`synop-audio::frontend`)
- **Speicherort**: `crates/synop-audio/src/frontend.rs`.
- **Structs**:
  - `LogMelFrontend` (`whisper_default()` setzt `16_000 Hz`, `n_fft = 400`, `hop_length = 160`, `n_mels = 80`, `eps = 1e-6`; `extract(ctx, pcm) -> [T, n_mels]`).
  - `MfccFrontend` (`speech_16k()` setzt `16_000 Hz`, `n_mels = 40`, `n_mfcc = 13`, `preemphasis_coeff = 0.97`, `include_deltas = true` -> `out_dim() = 39`; `extract`).
  - `SpectrogramController` (`stft: StftConfig`, `power: f32`; `spectrogram_batch`).
  - `SpecAugmentTransform`, `GriffinLimVocoder`, `SincResampler`, `MuLawCodec`, `TimeStretchTransform`, `PitchShiftTransform`, `CmvnTransform`.
- **FFI-Freigabe**: Alle 10 Frontend-/Vocoder-Structs sind als opake Handles (`SynopAudioLogMelFrontendHandle`, ..., `SynopAudioTimeStretchTransformHandle`) in `crates/synop-ffi/src/audio/frontends.rs` für Rust, Python, TypeScript, C99/C++20, C# und Java 23 freigegeben.

---

### 3.4 Moonshine & Moonshine v2 — Ergodisches Sliding-Window-Streaming-ASR

- **Paper-Zitate**:
  - Nat Jeffries, Evan King, Manjunath Kudlur, Guy Nicholson, James Wang, Pete Warden (Useful Sensors), *"Moonshine: Speech Recognition for Live Transcription and Voice Commands"*, 2024, [arXiv:2410.15608](https://arxiv.org/abs/2410.15608).
  - Useful Sensors / Moonshine AI, *"Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications"*, Feb. 2026, [arXiv:2602.12241](https://arxiv.org/abs/2602.12241).
- **Kernidee & Mathematik**: Whisper polstert alle Eingaben auf feste 30-Sekunden-Fenster mit absoluten Positionseinbettungen auf; Moonshine v1 ersetzte absolute Positionen durch 1D-RoPE für Audio variabler Länge, und Moonshine v2 ersetzte quadratische volle $O(T^2)$-Self-Attention durch eine **ergodische kausale Sliding-Window-Attention** fester Breite $W$:
  $$\text{Attn}(q_t) = \sum_{j = \max(0, t - W + 1)}^{t} \operatorname{softmax}_j\!\left(\frac{\langle \operatorname{RoPE}(q_t, t),\, \operatorname{RoPE}(k_j, j)\rangle}{\sqrt{d_h}}\right) v_j$$
  Da jede Query strikt nur von den letzten $W$ rotierten Key-/Value-Frames abhängt, wird der Encoder translationsinvariant („ergodisch“) mit konstantem $O(W \cdot d_{\text{model}})$-Speicher und von der Äußerungslänge unabhängiger TTFT, während er zwischen beliebigen gechunkten Streaming-Durchläufen und vollständigen kausalen Offline-Durchläufen bitkonsistent bleibt.

#### Objekt 10: `ErgodicEncoderState` & `ErgodicSlidingWindowEncoder` (`synop-audio::streaming_tdt`)
- **Speicherort**: `crates/synop-audio/src/streaming_tdt.rs`.
- **`ErgodicEncoderState` Felder & Methoden**: `k_ring: Vec<f32>`, `v_ring: Vec<f32>`, `frames_seen: usize`; `new()`, `cached_frames(d_model) -> usize`.
- **`ErgodicSlidingWindowEncoder` Felder**: `d_model`, `num_heads`, `d_ff`, `window_size: usize`, `rope_theta: f32`; `norm1`, `norm2: RmsNorm`; `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj: Linear`.
- **Methoden & Invarianten**:
  - `new(...)` (`rope_theta = 10_000.0`) & `new_with_rope_theta(...)` — erfordert `d_model % num_heads == 0`, gerades `head_dim` für 1D-RoPE, endliches `rope_theta > 0` und `window_size > 0`.
  - `forward_streaming_chunk(ctx, chunk: [1, C, D], state)` — validiert `state.k_ring.len() == min(frames_seen, window_size) * D`, wendet Pre-RMSNorm an, rotiert `Q`/`K` am absoluten Stream-Offset `prev_seen` über L1-`synop_compute::rope`, konkateniert historisches Ring-Ende + neuen Chunk, führt exakte `f64`-akkumulierte Sliding-Window-Attention über `[max(0, p_q + 1 - W), p_q]` aus, kürzt und ruft `shrink_to(window_size * d)` für beide KV-Ringe auf und wendet das Residual-SwiGLU-FFN (`synop_compute::swiglu`) an.
  - `forward_full_causal(ctx, full: [B, T, D])` — kausaler Offline-Sliding-Window-Durchlauf mit identischer `window_size`. In Unit-Tests verifiziert für Übereinstimmung mit beliebigen regulären und irregulären Streaming-Chunk-Partitionierungen (`C = 4`, `C = 3+5+8`) bis auf `< 1e-4` maximale absolute Abweichung bei strikt null Informationsleck von Frame `0` in Frame `>= window_size`.
  - Implementiert `Module`.
- **Streaming-Latenz- & Speichergarantie**: Strikt begrenztes `k_ring.len() <= window_size * d_model` und `v_ring.len() <= window_size * d_model` über beliebig lange Audiostreams (`shrink_to` verhindert ein Hochwasser-Driften des Allokators).
- **FFI-Freigabe**: Rust-natives L3-Modul; direkt verdrahtet in `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`).

---

### 3.5 Vereinheitlichtes Offline-Streaming-ASR: Konsistenzdestillation, Einzel-Checkpoint-Umschaltung & Negativ-WER-RL

- **Paper-Zitate**:
  - NVIDIA, *"Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition"*, 2023–2024, [arXiv:2312.17279](https://arxiv.org/abs/2312.17279).
  - NVIDIA, *"Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization"* (MCR-RNNT), Apr. 2026, [arXiv:2604.19079](https://arxiv.org/abs/2604.19079).
  - Alibaba (Qwen & Tongyi AI Lab), *"Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition"*, März 2026, [arXiv:2603.11123](https://arxiv.org/abs/2603.11123).
  - Qwen Team (Alibaba), *"Qwen3-ASR Technical Report"*, Jan. 2026, [arXiv:2601.21337](https://arxiv.org/abs/2601.21337).
  - Xiaohongshu Inc., *"FireRedASR"* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350)) & *"FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System"* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)).
- **Kernidee & Mathematik**: Das Bereitstellen eines einzigen vereinheitlichten Checkpoints sowohl für hochgenaue Vollkontext-Offline-Transkription als auch für latenzarmes Streaming erfordert das Schließen der Offline-vs.-Streaming-Genauigkeitslücke während des Trainings sowie das Verwalten von Live-Moduswechseln + VAD-Endpointing + Barge-in zur Serving-Zeit. Die Konsistenzdestillation minimiert die temperaturskalierte Divergenz zwischen Streaming-Student-Frame-Logits $z_s$ und eingefrorenen Vollkontext-Offline-Teacher-Logits $z_t$, optional verankert durch frame-alignierte CE-/CTC-Ziele $y_f$:
  $$\mathcal{L}_{\text{cons}} = w_{\text{distill}} \cdot \frac{T^2}{|\mathcal{M}|} \sum_{f \in \mathcal{M}} D\!\left(p_s^{(T)}(f) \,\|\, p_t^{(T)}(f)\right) + w_{\text{ce}} \cdot \frac{1}{|\mathcal{M}_y|} \sum_{f \in \mathcal{M}_y} \big(-\log p_s^{(1)}(y_f \mid f)\big)$$
  wobei $D$ Forward KL, Reverse KL, Generalized JSD ($\beta$) oder Skew KL ($\alpha$) umfasst. Für RLVR-ASR-Post-Training (im Stil von Qwen3-ASR / FireRedASR2S) liefert die verifizierbare negative Wortfehlerrate ($-\text{WER}$) eine exakte Sequenz-Level-Supervision ohne erlerntes Belohnungsmodell.

#### Objekt 11: `UnifiedAsrStreamController`, `AsrStreamSession` & `AsrExecutionMode` (`synop-serve`)
- **Speicherort**: `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **Namensverifikation**: In SynOPs Schicht-5-Laufzeit heißt das Ausführungsmodus-Enum **`AsrExecutionMode`** (statt `AsrDecodeMode`), mit den Varianten:
  - `AsrExecutionMode::OfflineFullContext` — vollständiger akustischer Kontext ohne Sliding-Window-Verdrängung.
  - `AsrExecutionMode::StreamingLowLatency { chunk_ms: u32, right_lookahead_frames: usize, ergodic_window_frames: usize }` — validiert `chunk_ms > 0`, `ergodic_window_frames > 0` und `right_lookahead_frames <= ergodic_window_frames`.
- **Unterstützende Structs & Enums**:
  - `AsrVadState` (`Silence`, `SpeechActive`, `EndpointDetected`)
  - `AcousticFrame` (`frame_idx`, `features: Vec<f32>`, `rms_energy`, `is_speech`)
  - `TdtEmittedToken` (`token_id`, `start_frame`, `duration_skip`)
  - `AsrFramePushReport` (`frames_pushed`, `buffered_frames`, `total_frames_ingested`, `speech_frames_in_batch`, `endpoint_triggered`, `vad_state`, `latest_rms_energy`)
  - `AsrControllerTelemetry` (`active_sessions`, `total_buffered_frames`, `total_emitted_tokens`, `total_barge_in_rollbacks`, `total_endpoint_events`)
- **Methoden & Garantien**:
  - `AsrStreamSession::set_mode(new_mode)` — Live-Umschaltung auf einem einzigen Checkpoint; der Wechsel in `StreamingLowLatency` verdrängt sofort ältere Frames, sodass `buffered_frame_count() <= ergodic_window_frames` gilt.
  - `push_acoustic_frames(frames)` — validiert endliche, nicht-leere Frames, berechnet die RMS-Energie je Frame, aktualisiert den Hangover-VAD-Endpointer (`DEFAULT_VAD_HANGOVER_FRAMES = 3`, konfigurierbar über `with_vad_hangover_frames`) und erzwingt im Streaming-Modus die ergodische Sliding-Window-Obergrenze.
  - `commit_tdt_step(token_id, duration_skip)` & `commit_tdt_blank(duration_skip >= 1)` — bewegt `frame_cursor` mit geprüfter Arithmetik vorwärts, lehnt ein Fortschreiten über `total_frames_ingested` hinaus ab und verfolgt `mean_tdt_duration_skip()`.
  - `snapshot_cursor() -> u64` & `rollback_barge_in(snapshot_id)` — atomarer Copy-on-Write-(`Arc<Vec<AcousticFrame>>`-)Snapshot und Rollback von Modus, Cursor, emittierten Tokens, VAD-Zustand, Hangover-Zähler, TDT-Zählern und Akustikpuffer bei Benutzer-Barge-in; ungültige Snapshot-IDs liefern `ServeError::SnapshotNotFound`.
  - `UnifiedAsrStreamController` verwaltet Multi-Session-Lebenszyklen (`open_session`, `open_session_with_mode`, `close_session`, `set_mode`, `push_acoustic_frames`, `commit_tdt_step`, `snapshot_cursor`, `rollback_barge_in`, `telemetry`) unter striktem `INV-5` (null Schicht-6-Importe).
- **FFI-Freigabe**: Rust-nativer Schicht-5-Controller für reine Inferenz; eingebettet in `SynOP-Serve::modalities::audio_stream::AudioStreamEngine`.

#### Objekt 12: `OfflineStreamingConsistencyTrainer`, `AsrConsistencyConfig` & `asr_consistency_sequence_step` (`synop-framework::distill`)
- **Speicherort**: `crates/synop-framework/src/distill/asr_consistency.rs`.
- **`AsrConsistencyConfig` Felder**: `temperature: f64` (`2.0`), `divergence: OpdDivergenceKind` (`ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`), `distill_weight: f64` (`1.0`), `ce_weight: f64` (`0.5`), `streaming_chunk_ms: f64` (`160.0`), `blank_token_id: Option<usize>`.
- **Funktionen & Trainer**:
  - `asr_consistency_sequence_step(streaming_logits, offline_logits, target_tokens, frame_mask, cfg) -> FrameworkResult<AsrConsistencyStepOutput>` & Einzel-Frame-Wrapper `asr_consistency_frame_step`.
  - Berechnet den Hinton-$T^2$-skalierten Divergenzverlust, optionalen unskalierten Frame-CE-/CTC-Verlust, exakte analytische Gradienten `d_student_logits[frame][vocab]` (unter Einbeziehung der Temperatur-Kettenregel $T = T^2 \cdot \frac{1}{T}$), gesamte `top1_agreement` sowie `non_blank_top1_agreement`, wenn `blank_token_id` konfiguriert ist.
  - `OfflineStreamingConsistencyTrainer` kapselt zustandsbehaftete Mehrschritt-Telemetrie (`total_steps`, `total_active_frames`, `mean_loss`, `mean_distill_loss`, `mean_ce_loss`, `mean_top1_agreement`, `last_total_loss`, `reset_telemetry`) und emittiert `TrainEvent::StepEnd` über `CallbackChain`.
- **Invarianten**: Reine Nicht-RL-Destillation (`crate::distill`); lehnt leere Batches, nicht-endliche Eingaben, `temperature <= 0`, negative Gewichte, außerhalb des Bereichs liegende `blank_token_id` oder `target_token` sowie ungültige JSD-/Skew-Parameter ab.
- **FFI-Freigabe**: Rust-nativer Schicht-6-Destillationstrainer.

#### Objekt 13: `negative_wer_reward` (`synop-framework::rl`)
- **Speicherort**: `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **Signatur**: `pub fn negative_wer_reward(reference_words: &[&str], hypothesis_words: &[&str]) -> f64`.
- **Mathematik & Randfälle**: Exakte Levenshtein-Wort-Editierdistanz in $O(|R| \cdot |H|)$ Zeit und $O(|H|)$ Speicher, die $-\text{WER} = -\frac{S + D + I}{\max(|R|, 1)} \in (-\infty, 0.0]$ zurückgibt:
  - Beide leer oder exakte Übereinstimmung $\rightarrow 0.0$.
  - Leere Referenz, nicht-leere Hypothese $\rightarrow -|H|$.
  - Nicht-leere Referenz, leere Hypothese $\rightarrow -1.0$.
  - Übermäßige Einfügungen können Belohnungen strikt unterhalb von $-1.0$ ergeben und halluzinierte Transkripte in GRPO-Rollouts getreu bestrafen.
- **FFI-Freigabe (alle 7 Sprachen)**: `synop_negative_wer_reward` (`crates/synop-ffi/src/rl/multimodal_training.rs`) -> Rust, Python `synop.rl.negative_wer_reward`, TypeScript `rl.negativeWerReward`, C99/C++20 `synop::rl::negative_wer_reward`, C# `RlOps.NegativeWerReward`, Java 23 `Rl.negativeWerReward`, Go `synop.NegativeWerReward`.

---

## 4. Teil II — Neuronale Audio-Codecs, Vollduplex-Sprache & Audiogenerierung / Post-Training

### 4.1 Residual Vector Quantization & Finite Scalar Quantization (SoundStream / EnCodec / FSQ)

- **Paper-Zitate**:
  - Neil Zeghidour et al. (Google Research), *"SoundStream: An End-to-End Neural Audio Codec"*, IEEE/ACM TASLP 2021, [arXiv:2107.03312](https://arxiv.org/abs/2107.03312).
  - Alexandre Défossez et al. (Meta AI), *"High Fidelity Neural Audio Compression"* (EnCodec), TMLR 2023, [arXiv:2210.13438](https://arxiv.org/abs/2210.13438).
  - Fabian Mentzer et al. (Google DeepMind), *"Finite Scalar Quantization: VQ-VAE Made Simple"*, ICLR 2024, [arXiv:2309.15505](https://arxiv.org/abs/2309.15505).
- **Kernidee & Mathematik**:
  - **RVQ**: Quantisiert Residualvektoren iterativ über $Q$ Stufen ($r_0 = z$, $k_q = \arg\min_k \|r_q - e_{q,k}\|_2^2$, $r_{q+1} = r_q - e_{q,k_q}$, $\hat{z} = \sum_{q=0}^{Q-1} e_{q,k_q}$) mit EMA-Codebook-Aktualisierungen und mittlerem Commitment-MSE $\mathcal{L}_{\text{commit}}$.
  - **FSQ**: Beseitigt Codebook-Kollaps und Commitment-Verluste vollständig, indem jede Koordinate $j$ in $\operatorname{round}\!\big(\tanh(z_j) \cdot \frac{L_j - 1}{2}\big)$ abgebildet und der Hyperwürfel bijektiv als $c = \sum_j i_j \prod_{m < j} L_m$ kodiert wird.

#### Objekt 14: `ResidualVectorQuantizer` (`synop-audio::models`)
- **Speicherort**: `crates/synop-audio/src/models.rs`.
- **Felder**: `num_quantizers`, `codebook_size`, `dim: usize`, `ema_decay: f32`, `codebooks: Vec<Vec<f32>>`, `ema_counts: Vec<Vec<f32>>`.
- **Methoden**: `new(...)`, `quantize(&mut self, ctx, x: [N, dim], update_ema: bool) -> ComputeResult<(DenseTensor, Vec<Vec<usize>>, f32)>` (CPU-Threadpool-parallele Nächste-Nachbarn-Suche je Stufe + optionale EMA-Codebook-Aktualisierung + mittlerer Commitment-Verlust), `decode_codes(ctx, codes) -> ComputeResult<DenseTensor>`.
- **FFI-Freigabe**: `synop_audio_rvq_{new,free,num_quantizers,quantize,decode_codes}` (`SynopAudioRvqHandle`) -> Rust, Python (`synop.audio.ResidualVectorQuantizer`), TypeScript (`audio.ResidualVectorQuantizer`), C99/C++20, C#, Java 23.

#### Objekt 15: `FsqQuantizer` (`synop-audio::models`)
- **Speicherort**: `crates/synop-audio/src/models.rs`.
- **Felder**: `levels: Vec<usize>` (alle $\ge 2$), `basis: Vec<usize>`, `codebook_size: usize`.
- **Methoden & Traits**: `new(levels)`, `quantize(ctx, z: [N, D]) -> (quantized, flat_codes)` (Mehrkern-CPU-paralleles `tanh` + Runden + Mixed-Radix-Index), `decode_codes(ctx, codes) -> [N, D]`; implementiert parameterfreies `Module`.
- **FFI-Freigabe**: `synop_audio_fsq_{new,free,codebook_size,quantize,decode_codes}` (`SynopAudioFsqHandle`) -> Rust, Python (`synop.audio.FsqQuantizer`), TypeScript (`audio.FsqQuantizer`), C99/C++20, C#, Java 23.

---

### 4.2 Moshi & Kyutai Delayed Streams Modeling (DSM)

- **Paper-Zitate**:
  - Alexandre Défossez et al. (Kyutai Labs), *"Moshi: a speech-text foundation model for real-time dialogue"*, Okt. 2024, [arXiv:2410.00037](https://arxiv.org/abs/2410.00037).
  - Kyutai Labs, *"Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling"*, Sep. 2025, [arXiv:2509.08753](https://arxiv.org/abs/2509.08753).
- **Kernidee & Mathematik**: Statt Offline-VAD $\to$ ASR $\to$ LLM $\to$ TTS hintereinanderzuschalten, richten Moshi und DSM parallele Ströme auf einem einzigen frame-synchronen Takt aus (z. B. 12.5 Hz / 80-ms-Mimi-Codec-Frames) und verwenden feste deterministische Versätze:
  - Text-Tokens werden relativ zu semantischem Audio ($k = 0$) um $\tau_{\text{text}}$ Frames (`text_delay_frames`) nach rechts verschoben, wobei führende `0..tau_text` mit `text_pad_id` aufgefüllt werden.
  - Akustische RVQ-Codebooks ($k \in \{1, \dots, K-1\}$) werden optional relativ zum semantischen Codebook $k = 0$ um $\tau_{\text{ac}}$ Frames (`acoustic_delay_frames`, Moshi Split-Delay) verzögert, sodass der Temporal-/Depth-Transformer die Semantik vor der feinen Akustik vorhersagt.
  - Die gesamte ausgerichtete Länge beträgt $T_{\text{aligned}} = T + \max(\tau_{\text{text}}, \tau_{\text{ac}}\,\mathbb{1}[K > 1])$, was eine exakte bijektive Rückgewinnung der ursprünglichen ungepolsterten Ströme garantiert.

#### Objekt 16: `DelayedStreamsCodecAdapter` & `AlignedDuplexStreams` (`synop-audio::streaming_tdt`)
- **Speicherort**: `crates/synop-audio/src/streaming_tdt.rs`.
- **`AlignedDuplexStreams` Felder**: `audio_tokens: Vec<u32>` (`[aligned_frames, num_codebooks]`), `text_tokens: Vec<u32>` (`[aligned_frames]`), `original_frames`, `aligned_frames`, `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`.
- **`DelayedStreamsCodecAdapter` Felder**: `num_codebooks`, `text_delay_frames`, `acoustic_delay_frames: usize`, `text_pad_id`, `audio_pad_id: u32`.
- **Methoden & Invarianten**:
  - `new(num_codebooks, text_delay_frames, text_pad_id, audio_pad_id)` & `new_with_acoustic_delay(...)` — erfordert `num_codebooks >= 1`.
  - `max_delay() -> usize`, `align_streams(audio_tokens, text_tokens) -> ComputeResult<AlignedDuplexStreams>`.
  - `extract_streams(aligned)` & `extract_from_slices(aligned_audio, aligned_text)` — exakte verlustfreie Round-Trip-Inverse, einschließlich des Randfalls $T = 0$.
  - `align_tensors(ctx, audio_tokens, text_tokens)` & `extract_tensors(ctx, aligned_audio, aligned_text)` — `U32`-`DenseTensor`-Wrapper.
  - `pack_joint_frame_tokens(aligned)` & `unpack_joint_frame_tokens(packed)` — packt/entpackt `[T_aligned, 1 + num_codebooks]`-Single-Pass-Moshi-Multistream-Tabellen `[text_tok, cb_0, ..., cb_{K-1}]`.
- **FFI-Freigabe**: Rust-nativer L3-Adapter; operativ freigegeben über `AudioStreamEngine::{align_delayed_duplex_streams, extract_delayed_duplex_streams, pack_delayed_joint_tokens, unpack_delayed_joint_tokens}` in `SynOP-Serve`.

---

### 4.3 Audio-LM-Post-Training: Multi-Codebook-GRPO, On-Policy Distillation (OPD) & DPO

- **Paper-Zitate**:
  - Zhihong Shao et al., *"DeepSeekMath"* (GRPO, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); *"Understanding R1-Zero-Like Training"* (Dr.GRPO, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Arash Ahmadian et al., *"Back to Basics: Revisiting REINFORCE-Style Optimization..."* (RLOO, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)).
  - Rishabh Agarwal, Nino Vieillard et al. (Google DeepMind), *"On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"* (GKD/OPD), ICLR 2024, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649).
  - Rafael Rafailov et al., *"Direct Preference Optimization"* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Mohammad Gheshlaghi Azar et al., *"IPO"* ([arXiv:2310.12036](https://arxiv.org/abs/2310.12036)); Yu Meng et al., *"SimPO"* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)).
- **Kernidee & Mathematik**: Sprach-/Audio-LMs erzeugen gekoppelte Text-Tokens und $Q$ hierarchische RVQ-Codebook-Ströme. Naives token-flaches RL ignoriert entweder akustische Natürlichkeit oder lässt feine akustische Codebooks semantische Updates überlagern. SynOP zerlegt Log-Wahrscheinlichkeiten in `(text, cb_0, ..., cb_{Q-1})`, gewichtet Kanäle explizit ($w_{\text{text}}, w_0, \dots, w_{Q-1}$, Standard `[1.0, 0.5, 0.25, 0.25]`), bestraft abnormale Audio-zu-Text-Sprechgeschwindigkeiten über quadratische Spannengrenzen `audio_text_alignment_loss` und unterstützt kreuzmodale OPD, bei der ein reiner Text-LLM-Teacher semantische Tokens überwacht, während eine eingefrorene akustische Referenz die RVQ-Codebooks $1\dots Q-1$ per Reverse KL verankert.

#### Objekt 17: `AudioLmGrpoTrainer` & `AudioLmGrpoConfig` (`synop-framework::rl`)
- **Speicherort**: `crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`.
- **`AudioLmGrpoConfig` Felder**: `train: TrainConfig`, `group_size` (`4`), `ppo_epochs` (`1`), `clip_low` (`0.2`), `clip_high` (`0.2`), `kl_beta` (`0.04`), `kl_estimator: KlEstimator` (`K3`), `advantage_kind: GrpoAdvantageKind` (`StandardGrpo`, `DrGrpo`, `Rloo`), `text_weight` (`1.0`), `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]`), `alignment_penalty_weight` (`0.05`), `min_frames_per_tok` (`1.0`), `max_frames_per_tok` (`8.0`).
- **Ausführungsablauf (`train_step`)**: Erzeugt `group_size` `AudioLmRollout`-Samples je Prompt, bewertet Belohnungen über `RewardFn` (z. B. `negative_wer_reward`, UTMOS, Sprecherähnlichkeit), subtrahiert `alignment_penalty_weight * audio_text_alignment_loss(spans, min, max)`, normalisiert Gruppenvorteile (`GrpoGroupNormalizer` oder `RlooEstimator`), zerlegt Log-Wahrscheinlichkeiten über `unflatten_audio_log_probs`, optimiert `rvq_multi_codebook_grpo_loss` über `ppo_epochs`, wendet einen geclippten Policy-Schritt an, publiziert optional Gewichte über `WeightSyncPort` und validiert endliche Metriken.
- **FFI-Freigabe**: `synop_rl_audio_lm_grpo_trainer_{new,free,step}`, `synop_rl_audio_text_alignment_loss`, `SynopRlAudioLmGrpoConfig` (`176 B`, `align(8)`), `SynopAudioLmGrpoTrainerHandle` -> Rust, Python (`synop.rl.AudioLmGrpoTrainer` + `AudioLmGrpoStepRunner`), TypeScript (`AudioLmGrpoTrainer`), C99/C++20, C# (`SynOP.Rl.AudioLmGrpoTrainer`), Java 23.

#### Objekt 18: `AudioLmOpdTrainer`, `AudioLmOpdConfig` & `AudioLmOpdMode` (`synop-framework::distill`)
- **Speicherort**: `crates/synop-framework/src/distill/audio_opd.rs`.
- **`AudioLmOpdMode` Varianten**:
  - `SpeechToSpeech` — vollständiger Audio-LM-Teacher überwacht sowohl Text- als auch Multi-Codebook-RVQ-Log-Wahrscheinlichkeiten über gewichteten `opd_divergence_loss` (Standard `ReverseKl`).
  - `TextTeacherToAudioStudent` — kreuzmodale OPD, bei der ein reiner Text-LLM-Teacher `text_ids` bewertet, während akustische Codebooks über `ReverseKl` (`acoustic_anchor_weight = 0.2`) an `acoustic_ref: Option<Arc<dyn ReferencePolicy>>` (mit Fallback auf zwischengespeicherte Referenz- oder alte Log-Wahrscheinlichkeiten) verankert werden, um Sprecheridentität und Stimmnatürlichkeit zu bewahren.
- **FFI-Freigabe**: `synop_rl_audio_lm_opd_trainer_{new,free,step}`, `SynopRlAudioLmOpdConfig` (`144 B`, `align(8)`), `SynopAudioLmOpdTrainerHandle` -> Rust, Python (`synop.distill.AudioLmOpdTrainer`), TypeScript (`AudioLmOpdTrainer`), C99/C++20, C#, Java 23.

#### Objekt 19: `AudioLmDpoTrainer` & `AudioLmDpoConfig` (`synop-framework::alignment`)
- **Speicherort**: `crates/synop-framework/src/alignment/audio_dpo.rs`.
- **`AudioLmDpoConfig` Felder**: `train: TrainConfig`, `beta` (`0.1`, endlich `> 0`), `loss_kind: DpoLossKind` (`Sigmoid`/DPO, IPO, cDPO, SimPO), `text_weight` (`1.0`), `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]`), `length_normalize` (`true`).
- **Ausführungsablauf (`train_step`)**: Verarbeitet `PreferencePair<AudioLmRollout>`, berechnet längennormierte kanalgewichtete skalare Log-Wahrscheinlichkeiten sowie exakte Backprop-Faktoren je Token (`weighted_scalar_and_factors`), wertet `dpo_loss` aus, verteilt Gradienten über Text- und RVQ-Kanäle und wendet den Schritt unter Protokollierung von `audio_lm_dpo/{loss,accuracy,margin}` an.
- **FFI-Freigabe**: `synop_rl_audio_lm_dpo_trainer_{new,free,step}`, `SynopRlAudioLmDpoConfig` (`128 B`, `align(8)`), `SynopAudioLmDpoTrainerHandle` -> Rust, Python (`synop.alignment.AudioLmDpoTrainer`), TypeScript (`AudioLmDpoTrainer`), C99/C++20, C#, Java 23.

---

### 4.4 `SynOP-Serve` Audiogenerierungs- & Echtzeit-Duplex-Streaming-Engines

- **Paper-Zitate**: MusicGen ([arXiv:2306.05284](https://arxiv.org/abs/2306.05284)), VALL-E ([arXiv:2301.02111](https://arxiv.org/abs/2301.02111)), F5-TTS ([arXiv:2410.06885](https://arxiv.org/abs/2410.06885)), Stable Audio Open ([arXiv:2407.14358](https://arxiv.org/abs/2407.14358)), AudioLDM 2 ([arXiv:2308.05734](https://arxiv.org/abs/2308.05734)), Vocos ([arXiv:2306.00814](https://arxiv.org/abs/2306.00814)), HiFi-GAN ([arXiv:2010.05646](https://arxiv.org/abs/2010.05646)), Whisper-Streaming LocalAgreement-n ([arXiv:2307.14743](https://arxiv.org/abs/2307.14743)), Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)), Qwen3-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)).

#### Objekt 20: `UniversalAudioGenEngine` & Audiogenerierungs-Primitive (`SynOP-Serve/src/modalities/audio_gen.rs`)
- **Architekturfamilien (`AudioGenArchFamily`) & 13-Modelle-Katalog (`AudioGenCatalogEntry`)**:
  - `ArMultiCodebookLm` (8 Modelle: `musicgen`, `musicgen_melody`, `bark`, `parler_tts`, `orpheus_tts`, `cosyvoice`, `valle`, `kokoro_ar`) — führt kausale Attention ausschließlich über `synop_serve::ComposableKvCache` aus (schaltet Flash/Paged/AttentionSink/TurboQuant + gebatchte `B=2`-CFG frei).
  - `FlowAudioDiT` (5 Modelle: `stable_audio`, `audioldm2`, `f5_tts`, `kokoro`, `kokoro_flow`) — 1D-RoPE + QK-RMSNorm + AdaLN-Zero-DiT + optionale Referenz-Präfixmaske für Zero-Shot-Voice-Cloning.
- **Zentrale Funktionen & Typen**:
  - `apply_delay_pattern(codes, pad_token_id)` & `deinterleave_delay_pattern(delayed, num_frames, pad_token_id)` — exakte diagonale $K$-Codebook-Staffelung nach MusicGen/Parler-TTS ($T \leftrightarrow T + K - 1$).
  - `sway_time_schedule(num_steps, sway_coef)` — exakter F5-TTS-Sway-Sampling-ODE-Zeitplan $t(u) = \operatorname{clamp}(u + s(\cos(\frac{\pi}{2}u) - 1 + u), 0, 1)$ für $s \in [-1, 1]$ mit exakten Endpunkten $t_0 = 0, t_N = 1$.
  - `AudioVocoderKind` (`Conv1dNeuralCodec` transponierte Faltung nach HiFi-GAN/EnCodec, `IstftComplexHead` Vocos/ISTFTNet über `istft_ex`, `MelGriffinLim` über `mel_filterbank_ex` + `griffin_lim`).
  - `AudioGenConfig`, `AudioGenRequest`, `AudioGenOutput` (`to_wav_bytes`), `AudioGenTelemetry`, `encode_wav_pcm16`, `pcm_to_wav_bytes`, `interleave_channels`, `extract_log_mel_frames`.
- **FFI-Freigabe**: Externe Rust-Serving-Engine `SynOP-Serve` (unter `INV-5` von den Kern-Crates isoliert).

#### Objekt 21: `AudioStreamEngine` & Echtzeit-Duplex-Primitive (`SynOP-Serve/src/modalities/audio_stream.rs`)
- **Architekturfamilien (`AudioStreamArchFamily`) & 11-Modelle-Katalog (`AudioStreamCatalogEntry`)**:
  - `FullDuplexAudioLm` (`moshi`, `moshi_delayed`, `qwen2_5_omni`, `qwen3_omni`) — Temporal- + Depth-Transformer über `PagedAttentionSink` (`ComposableKvCache`) + `RecurrentStatePool` (`causal_conv1d_silu` + `gated_deltanet_recurrence`).
  - `StreamingConformerRnnt` (`conformer_rnnt`) — kausaler Conformer + Linkskontext-`ComposableKvCache` + Streaming-RNN-T-Predictor/Joiner.
  - `ChunkedWhisperAsr` (`whisper_streaming`) — gleitendes PCM-Fenster + `log_mel_spectrogram` + Whisper-Encoder-Decoder + exaktes `LocalAgreement-2`.
  - `StreamingTtsVocoder` (`kyutai_tts`) — inkrementeller Delayed-Streams-Text-zu-RVQ-Codec + kausaler spektraler Vocoder + COLA-OLA.
  - `UnifiedStreamingTdtAsr` (`parakeet_tdt`, `moonshine_v2`, `qwen3_asr`, `firered_asr`) — kombiniert L3-`ErgodicSlidingWindowEncoder` + `TdtTransducerHead` + L5-`UnifiedAsrStreamController`.
- **Echtzeit-Primitive**:
  - `AudioChunkRingBuffer` — zirkulärer `f32`-PCM-Puffer mit Überlaufverfolgung und begrenztem gleitendem `history_window`.
  - `OverlapAddSynthesizer` — exakte Hann-Constant-Overlap-Add-(COLA-)Zerlegung der Eins (`fade_in[i] + fade_out[i] == 1.0`), Einschwingrampe und klickfreies `fade_out_reset()` bei Barge-in.
  - `StreamingVad` & `StreamingVadConfig` (`VadState::{Silence, SpeechStart, Speaking, EndpointDetected}`, `VadFrameMetrics`) — adaptiver Hintergrundrauschpegel (`-42 dBFS`, `8 dB` SNR-Reserve), Nulldurchgangsrate `[0.003, 0.45]`, STFT-Wiener-Spektralflachheit (`<= 0.62`), `[80 Hz, 4000 Hz]`-Sprachbandanteil (`>= 0.30`) und Hangover-Endpointing.
  - `LocalAgreementBuffer` — exakter LocalAgreement-$n$-Stabilisator nach Macháček et al. über längstes gemeinsames Präfix (`insert_hypothesis`, `flush`, `rollback_to`).
  - `checkpoint_session` & `interrupt_and_rollback -> BargeInRollbackReceipt` — stream-geordnetes atomares CoW-Barge-in, das `ComposableKvCache`, `RecurrentStatePool`, `UnifiedAsrStreamController`, `ErgodicEncoderState` und `LocalAgreementBuffer` gleichzeitig zurückspult und dabei das verbleibende PCM-Ende ohne Neuberechnung der Konversation ausblendet.
- **FFI-Freigabe**: Externe Rust-Serving-Engine `SynOP-Serve` (`INV-5`-isoliert).

---

## 5. Teil III — Physical AI, Robotik-VLA, Real-Time Chunking, WAM & Flow-Policy-RL

### 5.1 FAST — Aktionssequenz-Tokenisierung im Frequenzraum (DCT-II)

- **Paper-Zitat**: Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, Sergey Levine (Physical Intelligence / UC Berkeley / Stanford), *"FAST: Efficient Action Tokenization for Vision-Language-Action Models"*, RSS 2025, [arXiv:2501.09747](https://arxiv.org/abs/2501.09747).
- **Kernidee & Mathematik**: Naives zeitschrittweises Binning hochfrequenter (50–200 Hz) Robotertrajektorien erzeugt stark korrelierte Tokensequenzen, deren marginaler Informationsgehalt mit steigender Regelfrequenz gegen null geht und das autoregressive VLA-Training beeinträchtigt. FAST transformiert jeden Aktionshorizont-Chunk $a_{0:H-1, d}$ mittels der **orthonormalen diskreten Kosinustransformation vom Typ II (DCT-II)** in den Frequenzraum, konzentriert glatte Bewegungsenergie in tieffrequente Koeffizienten und quantisiert anschließend über den Skalierungsfaktor $s > 0$:
  $$c_k = \alpha_k \sum_{n=0}^{H-1} a_n \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right), \quad \alpha_0 = \sqrt{\frac{1}{H}}, \quad \alpha_{k>0} = \sqrt{\frac{2}{H}}, \quad q_k = \operatorname{round}(s \cdot c_k) \in \mathbb{Z}$$
  Beim Decoding wird $\hat{c}_k = q_k / s$ dequantisiert und die **orthonormale inverse DCT vom Typ III (IDCT-III)** $\hat{a}_n = \sum_{k=0}^{H-1} \alpha_k \hat{c}_k \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right)$ angewendet, was bei unquantisierten Koeffizienten eine exakte Invertierung ($\|\hat{a} - a\|_\infty < 10^{-5}$) liefert.

#### Objekt 22: `fast_dct_action_encode` (`synop-compute`)
- **Speicherort**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_encode`, CUDA `cuda_fast_dct_action_encode` / `synop_fast_dct_ii`).
- **Signatur**: `pub fn fast_dct_action_encode(ctx: &ComputeContext, actions: &DenseTensor, scale: f32) -> ComputeResult<(DenseTensor, DenseTensor)>`.
- **Invarianten & Ausführung**: Validiert dichtes `F32` `[B, H, A]` mit nicht-leeren Dimensionen und endlichem `scale > 0`. Läuft nativ auf Mehrkern-CPU (`f64`-Basisakkumulation) und CUDA NVRTC (`synop_fast_dct_ii`) und liefert `(quantized_tokens_i32: [B, H, A] I32, exact_coeffs_f32: [B, H, A] F32)` mit begrenzter `i32`-Rundung zurück.
- **FFI-Freigabe (alle 7 Sprachen)**: `synop_fast_dct_action_encode` (`crates/synop-ffi/src/compute/multimodal_frontier.rs`) -> Rust, Python `synop.compute.fast_dct_action_encode`, TypeScript `compute.fastDctActionEncode`, C99/C++20, C# `SynopCompute.FastDctActionEncode`, Java 23 `Compute.fastDctActionEncode`, Go `synop.FastDctActionEncode`.

#### Objekt 23: `fast_dct_action_decode` (`synop-compute`)
- **Speicherort**: `crates/synop-compute/src/multimodal_frontier_ops.rs` (CPU `cpu_fast_dct_action_decode`, CUDA `cuda_fast_dct_action_decode` / `synop_fast_idct_iii`).
- **Signatur**: `pub fn fast_dct_action_decode(ctx: &ComputeContext, tokens: &DenseTensor, scale: f32) -> ComputeResult<DenseTensor>`.
- **Invarianten & Ausführung**: Akzeptiert dichtes `[B, H, A]` entweder in `ScalarDType::I32` (quantisierte Spektral-Bins) oder in `ScalarDType::F32` (kontinuierliche Koeffizienten; `scale = 1.0` stellt den exakten Round-Trip wieder her) und gibt rekonstruierte kontinuierliche Trajektorien `[B, H, A]` (`F32`) auf CPU oder CUDA zurück.
- **FFI-Freigabe (alle 7 Sprachen)**: `synop_fast_dct_action_decode` -> Rust, Python, TypeScript, C99/C++20, C#, Java 23, Go.

---

### 5.2 Real-Time Chunking (RTC) Präfix-Inpainting

- **Paper-Zitat**: Physical Intelligence, *"Real-Time Execution of Action Chunking Flow Policies"* (RTC), NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).
- **Kernidee & Mathematik**: Die asynchrone Ausführung von Aktions-Chunks überlappt die Policy-Inferenz von Chunk $k+1$ mit der physischen Ausführung von Chunk $k$. Da während der Inferenz $d$ Zeitschritte verstreichen, verursacht ein naiver Chunk-Austausch abrupte Beschleunigungssprünge (Ruckspitzen) an den Chunk-Nahtstellen. RTC friert das bereits festgeschriebene Präfix $0 \le t < L_{\text{pre}}$ bitidentisch ein und geht über das Inferenzverzögerungsfenster $L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H)$ mithilfe einer streng monoton fallenden normierten exponentiellen Soft-Maske glatt über:
  $$w_{\text{prev}}(t) = \begin{cases} 1, & 0 \le t < L_{\text{pre}}, \\ \dfrac{e^{-\lambda u_t} - e^{-\lambda}}{1 - e^{-\lambda}}, & u_t = \dfrac{t - L_{\text{pre}} + 1}{W_{\text{trans}} + 1}, \; L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H), \\ 0, & \text{otherwise}, \end{cases}$$
  und erzeugt $a_{\text{out}}[t] = w_{\text{prev}}(t)\, a_{\text{prev}}[t] + (1 - w_{\text{prev}}(t))\, a_{\text{prop}}[t]$.

#### Objekt 24: `RtcChunkStitcher` (`synop-nn::looped_diffusion_mobius`)
- **Speicherort**: `crates/synop-nn/src/looped_diffusion_mobius.rs`.
- **Methoden & Invarianten**:
  - `soft_mask_weights(horizon, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — validiert `horizon > 0`, `committed_prefix_len <= horizon`, endliches `soft_mask_decay > 0`; fällt bei `1 - exp(-decay) <= 1e-6` sauber auf lineares `1.0 - u` zurück.
  - `blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon, action_dim, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — validiert exakte Slice-Längen `horizon * action_dim`, lehnt jeden nicht-endlichen Wert (`NaN`/`Inf`) in beiden Chunks ab, kopiert `0..committed_prefix_len` **bitidentisch** aus `prev_chunk`, überblendet die Übergangszone und kopiert die verbleibenden Suffix-Schritte **bitidentisch** aus `proposed_chunk`.
  - `build_rtc_training_prefix_mask(horizon, simulated_delay) -> Vec<f32>` — erstellt binäre Trainingszeit-RTC-Konditionierungsmasken (`1.0` auf dem eingefrorenen Präfix `0..simulated_delay.min(horizon)`, `0.0` auf dem vorhergesagten Suffix).
- **FFI-Freigabe (alle 7 Sprachen)**: `synop_rtc_blend_prefix_inpaint` (`crates/synop-ffi/src/nn/looped_diffusion.rs`) -> Rust, Python `synop.nn.rtc_blend_prefix_inpaint`, TypeScript `nn.rtcBlendPrefixInpaint`, C99/C++20 `synop::nn::rtc_blend_prefix_inpaint`, C# `NnUtils.RtcBlendPrefixInpaint`, Java 23 `Nn.rtcBlendPrefixInpaint`, Go `synop.RtcBlendPrefixInpaint`.

---

### 5.3 Aktionskonditionierte latente Weltmodelle & kontinuierliche Steuerungsköpfe

- **Paper-Zitate**:
  - Danijar Hafner et al., *"Mastering Diverse Domains through World Models"* (DreamerV3, [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)); Mahmoud Assran et al., *"V-JEPA 2"* ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)).
  - Physical Intelligence, *$\pi_0$* ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)) & *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)); Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Moo Jin Kim et al., *OpenVLA* ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)) & *OpenVLA-OFT* ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)).
- **Kernidee & Mathematik**: Latente World Action Models rollen $z_{t+1} = f_\theta(z_t, a_t, c)$ in einem kompakten latenten Raum aus (und vermeiden Fehlerakkumulation im Pixelraum), während kontinuierliche VLA-Köpfe direkte L1-/MSE-Aktions-Chunk-Regression (ACT / OpenVLA-OFT) sowie Rectified-Flow-Geschwindigkeitsfelder $v_\theta(a_\tau, \tau, c)$ vereinen, die aus gaußschem Rauschen $a_1 \sim \mathcal{N}(0, I)$ zu sauberen Aktionen $a_0$ integriert werden ($\pi_0$ / GR00T N1).

#### Objekt 25: `ActionConditionedDynamics` & `ActionConditionedDynamicsConfig` (`synop-nn::world_physical`)
- **Speicherort**: `crates/synop-nn/src/world_physical.rs`.
- **Felder**: `d_latent`, `d_action`, `d_cond: usize`; `action_in`, `action_out: Linear` (`Linear -> SiLU -> Linear`-Aktions-Encoder); `dit_block: ConditionedDiTBlock` (AdaLN-Zero-DiT-Übergang); `reward_head: Option<Linear>` (gepoolter skalarer Belohnungs-/Fortsetzungsprädiktor auf `PORT_REWARD = "reward"`).
- **Methoden & Traits**: `new(ctx, cfg, rng)`, `step_dynamics_with_overlay(ctx, latent: [B, S, D_latent], action: [B, D_action] | [B, H, D_action], extra_cond, encoder_kv, position_ids, prefix, overlay) -> (z_next, Option<reward>)` (führt automatisch Mean-Pooling über den Horizont `H` für 3D-Aktions-Chunks aus). Implementiert `Module` und `PortModule` (`PORT_LATENT`, `PORT_ACTION` -> `PORT_LATENT`, `PORT_OUTPUT`, optional `"reward"`).
- **FFI-Freigabe**: `synop_nn_action_dynamics_{new,free,step}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionDynamicsHandle`) -> Rust, Python (`synop.nn.ActionConditionedDynamics`), TypeScript, C99/C++20, C# (`ActionConditionedDynamics`), Java 23.

#### Objekt 26: `ContinuousActionHead`, `ActionHeadMode` & `ActionSafetyConfig` (`synop-nn::world_physical`)
- **Speicherort**: `crates/synop-nn/src/world_physical.rs`.
- **Enums & Sicherheitskonfiguration**:
  - `ActionHeadMode::{DirectRegression, FlowVelocity}`.
  - `ActionSafetyConfig`: `min_bounds: Vec<f32>`, `max_bounds: Vec<f32>`, `max_delta_per_step: Option<Vec<f32>>`, `enforce_finite: bool`; `symmetric(action_dim, limit, max_delta)`, `validate(action_dim)`, `enforce_on_chunk(ctx, raw_chunk, prev_proprio)` — erzwingt eine **obligatorische `GATE-07`-`F32`/`F64`-DType-Prüfung** (lehnt BF16-/FP16-/INT8-Aktorik-Ausgaben ab), sofortige Ablehnung von `NaN`/`Inf`, sequenzielle Slew-Rate-Begrenzung verankert an `prev_proprio` sowie harte Arbeitsraumgrenzen je DoF.
- **Methoden & Traits**:
  - `forward_action_with_overlay(...)` — gibt im Modus `DirectRegression` sicherheitsgeprüftes `[B, H, D_action]` aus; sagt im Modus `FlowVelocity` die rohe Geschwindigkeit $v_\theta(x_t, t, c)$ voraus.
  - `denoise_action_chunk(ctx, scheduler, cond, prev_proprio, num_steps, seed, counter, prefix, overlay)` — führt eine vollständige `num_steps`-Rectified-Flow-/Diffusions-Integration aus deterministischem Schicht-0-`Philox4x32`-Gaußrauschen aus und erzwingt `ActionSafetyConfig` auf dem finalen Chunk.
  - Implementiert `Module` und `PortModule` (vollständige `ParamOverlay`-LoRA-Unterstützung).
- **FFI-Freigabe**: `synop_nn_action_head_{new,free,forward}` (`crates/synop-ffi/src/nn/world_data.rs`, `SynopNnActionHeadHandle`) und Schicht-4-`synop_model_action_safety_bounds_{new,free,clamp}` (`crates/synop-ffi/src/model/multimodal.rs`) -> Rust, Python (`synop.nn.ContinuousActionHead`), TypeScript, C99/C++20, C#, Java 23.

---

### 5.4 Asynchrone Dual-System-Steuerungslaufzeit S2-VLM <-> S1-Hochfrequenzregelung

- **Paper-Zitate**:
  - NVIDIA Research, *"GR00T N1: An Open Foundation Model for Generalist Humanoid Robots"*, März 2025, [arXiv:2503.14734](https://arxiv.org/abs/2503.14734).
  - Figure AI, *"Helix: A Vision-Language-Action Model for Generalist Humanoid Control"*, Technische Publikation, Feb. 2025.
  - Mustafa Shukor et al. (Hugging Face & Sorbonne Univ.), *"SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics"*, Juni 2025, [arXiv:2506.01844](https://arxiv.org/abs/2506.01844).
  - Shanghai AI Laboratory, *"Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation"* (`InternVLA-N1` / DualVLN, [arXiv:2512.08186](https://arxiv.org/abs/2512.08186)) & *"InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy"* ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)).
  - Physical Intelligence, *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)) + *RTC* ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)).
- **Kernidee & Mathematik**: Humanoide und agile mobile Manipulation entkoppeln semantisches Schlussfolgern (**System 2**: 2–9 Hz VLM/VLN, das latente Ziele und Teilaufgaben-Tags publiziert) von reaktiver visuomotorischer Ausführung (**System 1**: 50–200 Hz Flow-/Diffusions-Policy mit 5–20-ms-Ticks ohne auf System 2 zu warten). Sicherheit erfordert strikt monotone Plan-Epochen, Echtzeit-RTC-Chunk-Stitching, Stale-Plan-Watchdog-Dämpfung ($a_t = \gamma_{\text{damp}} a_{t-1}$ bei `now_ms - issued_at_ms > max_stale_ms`), Chunk-Underrun-Dämpfung, harte Betrags-/Slew-Begrenzung je Tick sowie unverzüglichen Null-Drehmoment-/Null-Geschwindigkeits-Not-Aus.

#### Objekt 27: `AsyncDualSystemCoordinator`, `ActionSafetySpec`, `RtcChunkConfig` & `System2LatentPlan` (`synop-serve`)
- **Speicherort**: `crates/synop-serve/src/exec/multimodal_runtime.rs`.
- **Structs**:
  - `ActionSafetySpec` (`action_dim: usize`, `max_abs_action: f32`, `max_delta_per_tick: f32`, `emergency_stop: bool`; `validate()`).
  - `RtcChunkConfig` (`chunk_horizon`, `committed_prefix_len`, `inference_delay_steps: usize`, `soft_mask_decay: f32`; `validate()`).
  - `System2LatentPlan` (`epoch: u64`, `issued_at_ms: f64`, `latent_goal: Vec<f32>`, `subtask_tag: String`).
  - `DualSystemTickOutput` (`action: Vec<f32>`, `active_plan_epoch`, `plan_age_ms`, `stale_plan_fallback`, `emergency_stopped`, `clamped_by_safety`, `chunk_step_idx`, `tick_jitter_ms`).
  - `DualSystemTelemetry` (`total_ticks`, `system2_plans_published`, `system1_chunks_stitched`, `rtc_prefix_steps_preserved`, `rtc_transition_steps_blended`, `stale_plan_ticks`, `safety_clamp_events`, `emergency_stop_ticks`, `max_tick_jitter_ms`, `mean_tick_jitter_ms`).
- **Methoden & Echtzeitgarantien**:
  - `new(safety, rtc_config, nominal_tick_ms, max_stale_ms)` & `with_stale_damping(factor)` (`DEFAULT_STALE_DAMPING = 0.85`).
  - `publish_system2_plan(plan)` — erzwingt strikt steigende `epoch`, monoton nicht-fallende `issued_at_ms` sowie ein endliches, nicht-leeres `latent_goal`.
  - `submit_system1_chunk(plan_epoch, raw_chunk, now_ms)` — fügt den neuen Chunk an das unausgeführte Ende von `active_chunk` an: bewahrt `0..committed_prefix_len` identisch, überblendet `committed_prefix_len..committed_prefix_len + inference_delay_steps` mit $w_{\text{old}} = \exp(-\lambda k)$ und begrenzt jeden Schritt sequenziell gegen `ActionSafetySpec`.
  - `control_tick(now_ms) -> ServeResult<DualSystemTickOutput>` — lehnt nicht-monotone Zeitstempel ab, misst den Tick-Jitter `|dt - nominal_tick_ms|` und erzwingt eine priorisierte Sicherheitshierarchie: (1) sofortiger Nullvektor bei `emergency_stop`, (2) multiplikative Geschwindigkeitsdämpfung (`stale_damping_factor`), wenn kein Plan vorliegt oder `plan_age_ms > max_stale_ms`, (3) Chunk-Underrun-Dämpfung bei Erschöpfung des S1-Chunks und (4) abschließendes `clamp_action_step`, das `|a_t - a_{t-1}| <= max_delta_per_tick` und `|a_t| <= max_abs_action` durchsetzt.
- **FFI-Freigabe**: Rust-nativer Schicht-5-Koordinator für reine Inferenz (`INV-5`); sitzungsweise verdrahtet in `SynOP-Serve::modalities::vla::UniversalVlaEngine`.

---

### 5.5 Robotik- & Flow-Policy-Reinforcement-Learning: ReinFlow, Flow Q-Learning (FQL) & Action-Chunk-PPO

#### 5.5.1 ReinFlow — Online-RL für Flow-Matching-Policies
- **Paper-Zitat**: Tonghe Zhang, Chao Yu, Sichang Su, Yu Wang (CMU / Tsinghua / UT Austin), *"ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning"*, NeurIPS 2025, [arXiv:2505.22094](https://arxiv.org/abs/2505.22094).
- **Kernidee & Mathematik**: Deterministische ODE-Flow-Trajektorien besitzen keine handhabbaren Aktions-Likelihoods und leiden im Online-RL unter Explorationskollaps. ReinFlow injiziert lernbares, begrenztes schrittweises Explorationsrauschen $\sigma_{k,d} = \exp(\log \sigma_{k,d})$ in jeden der $K$ Entrauschungsübergänge und verwandelt den Flow-Pfad dadurch in eine zeitdiskrete gaußsche Markov-Kette mit exakter geschlossener Trajektorien-Log-Likelihood und gemeinsamer differentieller Entropie:
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \sum_{d=0}^{D-1} -\frac{1}{2}\!\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right), \quad H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1}\!\left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right)$$
  Die Optimierung des geclippten PPO-/GRPO-Surrogats $\mathcal{L} = -\min(r A, \operatorname{clip}(r) A) - c_H H(\pi_\theta) + \beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ liefert exakte analytische Gradienten sowohl bezüglich der Flow-Mittelwerte $\mu_{k,d}$ als auch bezüglich der Rauschskalen $\log\sigma_{k,d}$:
  $$\frac{\partial \log \pi_\theta}{\partial \mu_{k,d}} = \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \log \pi_\theta}{\partial \log\sigma_{k,d}} = \frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1$$

##### Objekt 28: `ReinFlowTrainer`, `ReinFlowConfig`, `reinflow_gaussian_log_prob` & `reinflow_step_loss` (`synop-framework::rl`)
- **Speicherort**: `crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`.
- **Typen**: `ReinFlowConfig` (`clip_low = 0.2`, `clip_high = 0.2`, `entropy_coef = 0.01`, `kl_beta = 0.02`, `kl_estimator = KlEstimator::K3`, `min_log_sigma = -10.0`, `max_log_sigma = 2.0`, `use_dr_grpo = false`), `ReinFlowTrajectoryInput<'a>`, `ReinFlowStepOutput`, `ReinFlowGroupReport`, `ReinFlowTrainer`.
- **Funktionen & Methoden**:
  - `reinflow_gaussian_log_prob(mu, log_sigma, next_actions) -> (total_lp, per_step_lps)`.
  - `reinflow_step_loss(mu, log_sigma, next_actions, old_log_prob, advantage, ref_log_prob, cfg) -> ReinFlowStepOutput` — begrenzt `log_ratio` auf `[-20, 20]` zur Vermeidung von Überläufen, berechnet exakte analytische `d_mu` und `d_log_sigma` (mit Subtraktion von `entropy_coef` von `d_log_sigma`) und unterstützt Schulman-Referenz-KL (`K1`/`K2`/`K3`).
  - `ReinFlowTrainer::{new, with_callback, step_trajectory, step_group, reset_telemetry}` — `step_group` führt GRPO- oder Dr.GRPO-gruppenrelative Normierung über Trajektorien mit gemeinsamer `group_id` aus und skaliert Elementgradienten mit $1 / B$.
- **Invarianten**: Lehnt `log_sigma` außerhalb von `[min_log_sigma, max_log_sigma]` ab (global begrenzt auf `[-20.0, 10.0]`), verhindert eine $\sigma \to 0$-Singularität oder Überläufe und validiert sämtliche Gradienten und Metriken auf Endlichkeit.
- **FFI-Freigabe (alle 7 Sprachen)**: `synop_reinflow_step_loss` (`crates/synop-ffi/src/rl/multimodal_training.rs`) mit größenfixierten PODs `SynopReinFlowConfig` (`56 B`, `align(8)`) und `SynopReinFlowResult` (`64 B`, `align(8)`) -> Rust, Python `synop.rl.reinflow_step_loss`, TypeScript `rl.reinflowStepLoss`, C99/C++20 `synop::rl::reinflow_step_loss`, C# `RlOps.ReinFlowStepLoss`, Java 23 `Rl.reinFlowStepLoss`, Go `synop.ReinFlowStepLoss`.

#### 5.5.2 Flow Q-Learning (FQL) — Offline- & Online-Flow-RL ohne BPTT
- **Paper-Zitat**: Seohong Park, Qiyang Li, Sergey Levine (UC Berkeley), *"Flow Q-Learning"*, ICML 2025, [arXiv:2502.02538](https://arxiv.org/abs/2502.02538).
- **Kernidee & Mathematik**: Das Rückpropagieren von Q-Funktions-Gradienten durch iterative $K$-Schritt-Flow-ODE-Solver führt zu starker Gradientenexplosion bzw. -verschwindung (BPTT-Instabilität). FQL entkoppelt mehrstufige Ausdrucksstärke von einstufiger RL-Optimierung über drei gekoppelte Verluste mit **null ODE-Backpropagation**:
  $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\big\|v_\theta(a_t, s, t) - (a_1 - a_0)\big\|_2^2, \qquad \mathcal{L}_Q = \Big(Q_\psi(s, a) - \big(r + \gamma(1 - d) Q_{\bar{\psi}}(s', a')\big)\Big)^2$$
  $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{1\text{step}}) + \frac{\alpha_{\text{distill}}}{D}\big\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\big\|_2^2$$
  und ergibt exakte geschlossene Gradienten `d_v_pred`, `d_q_pred` sowie `d_a_1step = actor_weight * (-d_q_da + alpha_distill * (2 / D) * (a_1step - a_flow_sg))`.

##### Objekt 29: `FlowQlearningTrainer`, `FlowQlearningConfig`, `flow_bc_interpolant` & `fql_step` (`synop-framework::rl`)
- **Speicherort**: `crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`.
- **Typen**: `FlowQlearningConfig` (`gamma = 0.99`, `alpha_distill = 10.0`, `bc_weight = 1.0`, `critic_weight = 1.0`, `actor_weight = 1.0`), `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `FlowQlearningTrainer`.
- **Funktionen & Methoden**:
  - `flow_bc_interpolant(a0_noise, a1_data, t) -> FrameworkResult<Vec<f64>>` — validiert `t in [0, 1]` und berechnet den linearen Rectified-Flow-Interpolanten $(1 - t) a_0 + t a_1$.
  - `fql_step(input, cfg) -> FrameworkResult<FqlStepOutput>` — wertet alle 3 Terme aus und gibt exakte analytische `(d_v_pred, d_q_pred, d_a_1step)` sowie `td_target`, `td_error`, `distill_mse` und strukturierte `fql/*`-Metriken zurück.
  - `FlowQlearningTrainer::{new, with_callback, step_fql, step_fql_batch, reset_telemetry}` — verfolgt laufende Mittelwerte für BC, Critic, Actor, Destillations-MSE und Q-Werte über Batches hinweg.
- **FFI-Freigabe (alle 7 Sprachen)**: `synop_fql_step` (`crates/synop-ffi/src/rl/multimodal_training.rs`) mit größenfixierten PODs `SynopFqlConfig` (`40 B`, `align(8)`) und `SynopFqlResult` (`64 B`, `align(8)`) -> Rust, Python `synop.rl.fql_step`, TypeScript `rl.fqlStep`, C99/C++20 `synop::rl::fql_step`, C# `RlOps.FqlStep`, Java 23 `Rl.fqlStep`, Go `synop.FqlStep`.

#### 5.5.3 Action-Chunk-PPO mit Sicherheitsbegrenzung & Dyna-/WAM-Imagination
- **Paper-Zitate**: John Schulman et al., *"Proximal Policy Optimization Algorithms"* ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)); Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Danijar Hafner et al., *DreamerV3* ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)).

##### Objekt 30: `RoboticsChunkPpoTrainer`, `RoboticsChunkPpoConfig` & `clamp_action_chunk_safe` (`synop-framework::rl`)
- **Speicherort**: `crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`.
- **`clamp_action_chunk_safe(raw_chunk, horizon, action_dim, low, high, max_delta) -> FrameworkResult<(Vec<f32>, u32)>`**: Lehnt jede nicht-endliche Eingabe ab, erzwingt Gelenkpositionsgrenzen `[low[d], high[d]]`, erzwingt aufeinanderfolgende Slew-Rate-Grenzen `|a[t,d] - a[t-1,d]| <= max_delta` und zählt exakte Grenzwertverletzungen für das Reward-Shaping.
- **`RoboticsChunkPpoConfig` Felder**: `train: TrainConfig`, `rollout_chunks` (`16`), `ppo_epochs` (`4`), `gamma` (`0.99`), `gae_lambda` (`0.95`), `clip_range` (`0.2`), `vf_coef` (`0.5`), `entropy_coef` (`0.005`), `kl_beta` (`0.05`, vortrainierter VLA-/BC-Anker), `kl_estimator` (`K3`), `safety_penalty_coef` (`0.1`), `enforce_safety_bounds` (`true`), `imagination_horizon` (`0`), `imagined_loss_weight` (`0.5`).
- **`RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`**: Sammelt Receding-Horizon-Aktions-Chunks, wertet exakte Log-Wahrscheinlichkeiten neu aus, sobald die Sicherheitsbegrenzung Rohaktionen modifiziert, formt Belohnungen (`raw_rew - safety_penalty_coef * violations`), berechnet GAE auf realen Chunks sowie segmentierte GAE auf optionalen synthetischen Dyna-/WAM-Rollouts (`ChunkWorldImaginer`), mischt reale und imaginierte Policy-Gradienten mit normierter Gewichtung $1 / (1 + w_{\text{imag}})$, verankert an vortrainierte BC-/VLA-Referenz-Log-Wahrscheinlichkeiten und synchronisiert Gewichte über `WeightSyncPort`.
- **FFI-Freigabe**: Rust-nativer generischer Schicht-6-Trainer (`ActionChunkPolicy`, `ActionChunkEnv`, `ChunkWorldImaginer`-SPI-Traits).

---

### 5.6 `SynOP-Serve` Universelle Robotik-VLA-Serving-Engine

- **Paper-Zitate**: $\pi_0$ ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)), $\pi_{0.5}$ ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)), FAST ([arXiv:2501.09747](https://arxiv.org/abs/2501.09747)), RTC ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)), GR00T N1 ([arXiv:2503.14734](https://arxiv.org/abs/2503.14734)), Helix (Figure AI 2025), SmolVLA ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844)), InternVLA-N1 ([arXiv:2512.08186](https://arxiv.org/abs/2512.08186)), InternVLA-M1 ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)), RDT-1B ([arXiv:2410.07864](https://arxiv.org/abs/2410.07864)), CogACT ([arXiv:2411.19650](https://arxiv.org/abs/2411.19650)), OpenVLA ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)), OpenVLA-OFT ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)), RT-2 ([arXiv:2307.15818](https://arxiv.org/abs/2307.15818)), Octo ([arXiv:2405.12213](https://arxiv.org/abs/2405.12213)), ACT ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)).

#### Objekt 31: `UniversalVlaEngine` & Robotik-VLA-Komponenten (`SynOP-Serve/src/modalities/vla.rs`)
- **Architekturfamilien (`VlaArchFamily`) & 14-Modelle-Katalog (`VlaCatalogEntry`)**:
  - `FlowMatchingExpert` (11 Modelle: `pi0`, `pi0_5`, `pi0_5_fast_rtc`, `gr00t_n1`, `groot_n1_async`, `helix`, `internvla_n1`, `internvla_m1`, `smolvla`, `rdt_1b`, `cogact`) — SigLIP-/ViT-Mehrkamera-Patch-Encoder (`SiglipVisionEncoder`) + `ProprioEncoder` + gemeinsames KV-gecachetes VLM-Backbone `UniversalLlmEngine` + `FlowActionExpert` (AdaLN-Zero-Cross-Attention-Transformer + Rectified-Flow-Euler-ODE aus `NoiseFlowScheduler`).
  - `DiscreteActionToken` (3 Modelle: `openvla`, `rt2`, `octo`) — VLM eingeschränkt durch eine 1-Bit-`GrammarBitmaskFsm` (`synop_serve::compile_action_chunk_fsm`), die mathematisch die Emission gültiger diskreter 256-Bin-Aktionstokens für `horizon * action_dim` Schritte gefolgt von EOS erzwingt, anschließend dequantisiert über `ActionNormStats` (`quantize_bin`, `dequantize_bin`, `dequantize_tokens`, `normalize_continuous_dim`, `unnormalize_chunk`).
- **Echtzeit-Closed-Loop-Subsysteme**:
  - `TemporalEnsembler` — exaktes exponentielles zeitliches Ensembling nach ACT/OpenVLA/$\pi_0$ $w(\text{age}) = e^{-k \cdot \text{age}} / \sum_j e^{-k \cdot \text{age}_j}$ über überlappende Aktions-Chunks, gestützt auf Schicht-4-`ControlWindowSlot`.
  - `enforce_action_safety` — 4-stufige Sicherheitsbarriere: (1) unverzüglicher NaN-/Inf-Not-Aus-Fallback mit Halten des letzten bekannten sicheren Befehls, (2) Schicht-4-`ActionSafetyBounds` über `ActionConstraintMode::ContinuousSafetyBounds`, (3) optionale Ruck-/Beschleunigungsbegrenzung 2. Ordnung (`max_accel_per_step`) und (4) Geschwindigkeitsbegrenzung je DoF (`max_delta_per_step`).
  - **Integrierte Frontier-Hooks**: `encode_action_chunk_fast_dct`, `decode_action_chunk_fast_dct`, `stitch_rtc_action_chunk`, `build_rtc_training_prefix_mask`, `init_dual_system_coordinator`, `init_default_dual_system_coordinator` (konfiguriert automatisch `5.0 ms` / 200 Hz für `helix`, `8.33 ms` / 120 Hz für `groot_n1_async`, `20.0 ms` / 50 Hz für `pi0_5_fast_rtc` & `internvla_n1`), `publish_system2_vlm_plan`, `submit_system1_rtc_chunk`, `step_system1_control_tick`, `set_dual_system_emergency_stop`, `dual_system_telemetry`.
  - **WAM- / MPC- & Live-RL-Hooks**: `propose_action_candidates` (CoW-KV-Fork ohne Neuberechnung über `UniversalLlmEngine::fork_sequence` für Best-of-N- / MPC-Weltmodell-Bewertung) sowie Online-Policy-Update-Methoden von `LiveActionChunkAdapter` (`predict_action_chunk_with_logprob`, `evaluate_action_chunk_logprob`, `update_live_action_adapter`, `apply_action_chunk_grad_step`).
- **FFI-Freigabe**: Externe Rust-Serving-Engine `SynOP-Serve` (`INV-5`-isoliert).

---

## 6. Vollständige sprachübergreifende FFI- & POD-Verifikationsmatrix

SynOP gibt seine Sprach-/Audio- und Robotik-Primitive der Schichten 1, 3, 4 und 6 über `crates/synop-ffi` (`libsynop_ffi`, abgesichert durch die `ffi_guard`-Panic-Firewall, den `1032 B` `!needs_drop`-TLS-`ErrorSlot` und 4-stufige POD-Größen-Assertions) frei.

### 6.1 Direkte 7-Sprachen-Frontier-Primitive (Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go 1.22+)

| Schicht | Rust-Kernobjekt | C99-ABI-Symbol (`libsynop_ffi`) | Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | C# / .NET 8 (`SynOP.*`) | Java 23 Panama (`rs.synop.*`) | Go 1.22+ (`synop.*`) |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| L1 | `tdt_transducer_forward_loss` | `synop_tdt_transducer_forward_loss` | `compute.tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| L1 | `tdt_greedy_decode` | `synop_tdt_greedy_decode` | `compute.tdt_greedy_decode` | `compute.tdtGreedyDecode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| L1 | `fast_dct_action_encode` | `synop_fast_dct_action_encode` | `compute.fast_dct_action_encode` | `compute.fastDctActionEncode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| L1 | `fast_dct_action_decode` | `synop_fast_dct_action_decode` | `compute.fast_dct_action_decode` | `compute.fastDctActionDecode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| L3 | `RtcChunkStitcher::blend_prefix_inpaint` | `synop_rtc_blend_prefix_inpaint` | `nn.rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| L6 | `negative_wer_reward` | `synop_negative_wer_reward` | `rl.negative_wer_reward` | `rl.negativeWerReward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| L6 | `reinflow_step_loss` | `synop_reinflow_step_loss` | `rl.reinflow_step_loss` | `rl.reinflowStepLoss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| L6 | `fql_step` | `synop_fql_step` | `rl.fql_step` | `rl.fqlStep` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 6.2 Kern-Audio-, Welt-/Physical-NN- & Trainer-FFI-Handles + größenfixierte PODs

| Kategorie | Rust-Kernobjekt(e) | C99-ABI-Export(e) | POD- / Handle-Größe | Sprachabdeckung |
| :--- | :--- | :--- | :---: | :--- |
| L1 CTC / RNN-T | `ctc_loss_fwd_bwd`, `rnnt_loss_fwd_bwd` | `synop_compute_ctc_loss_fwd_bwd`, `synop_audio_rnnt_loss_fwd_bwd` | Tensor-Handle | Rust, Py, TS, C/C++, C#, Java 23 (Go über C99-ABI) |
| L1 Audio-DSP | 24 Spektral-/DSP-Kernel (`stft_ex`, `griffin_lim`, `mfcc`, `spec_augment_batch`, ...) | `synop_audio_*` (`synop_c_audio.h`) | `SynopAudioStftConfig` (`20 B`), `SynopAudioCatalog` (`72 B`) | Rust, Py, TS, C/C++, C#, Java 23 (Go über C99-ABI) |
| L3 Audio-Modelle & Frontends | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer`, `FsqQuantizer`, 10 Frontends | `synop_audio_{conformer_block,rnnt_model,rvq,fsq,...}_*` | Opake 8B-Handles | Rust, Py, TS, C/C++, C#, Java 23 (Go über C99-ABI) |
| L3/L4 Physische Steuerung | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyBounds` | `synop_nn_action_dynamics_*`, `synop_nn_action_head_*`, `synop_model_action_safety_bounds_*` | Opake 8B-Handles | Rust, Py, TS, C/C++, C#, Java 23 (Go über C99-ABI) |
| L6 Audio-Trainer | `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`, `audio_text_alignment_loss` | `synop_rl_audio_lm_{grpo,dpo,opd}_trainer_*`, `synop_rl_audio_text_alignment_loss` | `176 B` / `128 B` / `144 B` / `32 B` PODs | Rust, Py, TS, C/C++, C#, Java 23 (Go über C99-ABI) |
| L6 Robotik-RL-PODs | `ReinFlowConfig`/`Result`, `FlowQlearningConfig`/`Result` | `synop_reinflow_step_loss`, `synop_fql_step` | `56 B` / `64 B` / `40 B` / `64 B` PODs | Alle 7 Sprachen |
| Rust-native Orchestratoren | `TdtTransducerHead`, `ErgodicSlidingWindowEncoder`, `DelayedStreamsCodecAdapter`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator`, `OfflineStreamingConsistencyTrainer`, `RoboticsChunkPpoTrainer`, `SynOP-Serve`-Engines | Rust-Crate-APIs (`synop_audio`, `synop_serve`, `synop_framework`, `synop_llm_serve`) | Natives Rust ohne Overhead | Rust (und `SynOP-Serve`-Binary-/Serviceschicht) |

---

:::details Checkliste für Verifikation & Architekturinvarianten
- **Schichtisolation (`INV-5`)**: `crates/synop-serve/src/exec/multimodal_runtime.rs` importiert null Symbole aus Schicht 6 (`synop-framework`) und enthält keine Trainingsschleifen oder Optimierer.
- **Numerische Aktorik-Präzision (`GATE-07`)**: Sowohl `ContinuousActionHead::ActionSafetyConfig::enforce_on_chunk` (`synop-nn`) als auch `UniversalVlaEngine::enforce_action_safety` (`SynOP-Serve`) schreiben zwingend `F32`/`F64`-Präzision vor und lehnen jeden nicht-endlichen (`NaN`/`Inf`) Aktorikbefehl ab bzw. lösen einen Not-Aus aus.
- **Begrenzter Streaming-Speicher**: `ErgodicSlidingWindowEncoder` kürzt und schrumpft `k_ring`/`v_ring` auf `<= window_size * d_model`; `AsrStreamSession` begrenzt `frame_buffer` im Modus `StreamingLowLatency` auf `<= ergodic_window_frames`; `AudioStreamEngine` paart `PagedAttentionSink`-Verdrängung mit atomarem CoW-Barge-in-Rollback.
- **Deterministische Reproduzierbarkeit**: `griffin_lim`, `spec_augment`, `spec_augment_batch`, `ContinuousActionHead::denoise_action_chunk` und `FlowActionExpert::denoise_action_chunk` beziehen Stochastik ausschließlich aus deterministischen `Philox4x32`- oder `SplitMix64`-PRNG-Strömen.
:::
