# 第 4 卷：语音识别（ASR）、流式全双工音频与物理 AI / 机器人 VLA 与 WAM

:::tldr
- **范围（SynOP 研究论文与实现对象百科全书第 4 卷）** | 将涵盖**语音识别（ASR）**、**神经音频编解码器与全双工流式音频**以及**物理 AI / 机器人 VLA、实时分块（Real-Time Chunking，RTC）、世界动作模型（World Action Models，WAM）与流策略强化学习**的 **59 篇经验证研究论文与技术文献**，直接映射至跨越 Layer 1、3、5、6 及外部 `SynOP-Serve` 中每一个已实现的 Rust `struct`、`enum`、`trait` 与 `fn`。
- **架构分层隔离** | 模型无关的数字信号处理（DSP）、对齐格网与频谱动作编解码器位于 Layer 1（`synop-compute`）；神经语音、编解码器与物理控制模块位于 Layer 3（`synop-audio`、`synop-nn`）；纯推理流式 ASR 与双系统机器人协调器位于 Layer 5（`synop-serve`，严格恪守 `INV-5` 零训练依赖）；蒸馏、偏好对齐与强化学习训练器位于 Layer 6（`synop-framework`）；具体的 HuggingFace / LeRobot 模型目录则完全独立托管于外部 `SynOP-Serve` 中。
- **实时性与安全保障** | 强制实施有界 $O(W)$ 遍历滑动窗口内存、零重算写时复制（Copy-on-Write，CoW）语音打断（barge-in）回滚、`GATE-07` FP32/FP64 执行器数值精度、非有限值紧急停止、逐自由度（DoF）工作空间/速度/加加速度（jerk）钳制，以及经由 `libsynop_ffi` 提供的零外部依赖多语言接口暴露。
:::

---

## 1. 端到端架构：统一流式 ASR 与双系统 200 Hz 机器人控制

SynOP 将低延迟全双工语音管线与高频闭环机器人控制统一构建在同一套分层架构基座之上。这两个领域共享严苛的硬实时约束：在无界流上维持有界状态内存、在遭遇不连续事件（语音打断或规划过期）时执行精确的确定性回退，以及将高频内环控制与低频全局上下文或后训练清晰解耦。

```mermaid
flowchart LR
    subgraph ASR["统一流式 ASR 与全双工音频管线"]
        PCM["PCM 音频流 (16-24 kHz)"] --> RING["AudioChunkRingBuffer 与 StreamingVad (RMS, ZCR, 谱平坦度)"]
        RING --> FRONT["LogMelFrontend / STFT (synop-audio)"]
        FRONT --> ERG["ErgodicSlidingWindowEncoder (有界 O(W) RoPE 环形缓存)"]
        ERG --> TDT["TdtTransducerHead (tdt_greedy_decode 帧跳过)"]
        TDT --> CTRL["UnifiedAsrStreamController (AsrExecutionMode 切换 + CoW 打断回滚)"]
        CTRL --> DSM["DelayedStreamsCodecAdapter (Moshi / Kyutai RVQ + 文本延迟)"]
        DSM --> VOC["OverlapAddSynthesizer / 声码器 (Hann COLA PCM)"]
    end

    subgraph VLA["异步双系统 S2 VLM 至 S1 200 Hz RTC 机器人控制环"]
        CAM["多相机 RGB + 文本提示"] --> S2["System 2 VLM (7-9 Hz 潜空间规划)"]
        S2 --> COORD["AsyncDualSystemCoordinator (过期看门狗 + 纪元锁)"]
        PROP["本体感知状态 (50-200 Hz)"] --> S1["System 1 FlowActionExpert / ContinuousActionHead"]
        COORD --> S1
        S1 --> DCT["fast_dct_action_decode (FAST 正交 IDCT-III)"]
        DCT --> RTC["RtcChunkStitcher (已提交前缀 + 指数软掩码)"]
        RTC --> SAFE["ActionSafetySpec 与 GATE-07 钳制 (边界 + 摆率 + 急停)"]
        SAFE --> ACT["机器人执行器 (5 ms 步进输出 + 遥测)"]
    end

    subgraph POST["Layer 6 后训练与 7 语言 FFI 基座"]
        L6A["音频蒸馏 / 对齐 / RL (OfflineStreamingConsistency, AudioLmOpd, AudioLmDpo, AudioLmGrpo + -WER)"]
        L6R["机器人 RL (ReinFlow SDE, FlowQlearning FQL, RoboticsChunkPpo + WAM)"]
        ABI["libsynop_ffi C99 ABI (Rust, Python, TS, C/C++, C#, Java 23, Go)"]
    end

    CTRL -.-> L6A
    SAFE -.-> L6R
    TDT --> ABI
    RTC --> ABI
    L6A --> ABI
    L6R --> ABI
```

---

## 2. 经验证研究论文总索引（59 篇经验证文献）

以下每一条引文均已对照原始出版记录逐一核验。对于没有 arXiv 预印本的工业界系统（例如 Figure AI 的 Helix），文档均明确标注为官方技术发布，绝不赋予推测性编号。

### 2.1 语音识别（ASR）、声学 DSP 与统一流式模型

| # | 简称 | 精确论文标题 | 作者 / 机构 | 会议 / 年份 | 参考文献 |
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
| 12 | **FireRedASR** | *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration* | Xiaohongshu Inc. | Preprint Jan 2025 | [arXiv:2501.14350](https://arxiv.org/abs/2501.14350) |
| 13 | **Qwen3-ASR** | *Qwen3-ASR Technical Report* | Qwen Team (Alibaba) | Tech Report Jan 2026 | [arXiv:2601.21337](https://arxiv.org/abs/2601.21337) |
| 14 | **Moonshine v2** | *Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications* | Useful Sensors / Moonshine AI | Preprint Feb 2026 | [arXiv:2602.12241](https://arxiv.org/abs/2602.12241) |
| 15 | **FireRedASR2S** | *FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System* | Xiaohongshu Inc. | Preprint Mar 2026 | [arXiv:2603.10420](https://arxiv.org/abs/2603.10420) |
| 16 | **Uni-ASR** | *Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition* | Alibaba (Qwen & Tongyi AI Lab) | Preprint Mar 2026 | [arXiv:2603.11123](https://arxiv.org/abs/2603.11123) |
| 17 | **MCR-RNNT** | *Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization* | NVIDIA | Preprint Apr 2026 | [arXiv:2604.19079](https://arxiv.org/abs/2604.19079) |

### 2.2 神经音频编解码器、全双工语音、音频生成与后训练

| # | 简称 | 精确论文标题 | 作者 / 机构 | 会议 / 年份 | 参考文献 |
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
| 27 | **Moshi** | *Moshi: a speech-text foundation model for real-time dialogue* | A. Défossez et al. (Kyutai Labs) | Tech Report Oct 2024 | [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) |
| 28 | **F5-TTS** | *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* | Y. Chen et al. | Preprint Oct 2024 | [arXiv:2410.06885](https://arxiv.org/abs/2410.06885) |
| 29 | **Qwen2.5-Omni** | *Qwen2.5-Omni Technical Report* | Qwen Team (Alibaba) | Tech Report Mar 2025 | [arXiv:2503.20215](https://arxiv.org/abs/2503.20215) |
| 30 | **DSM (Kyutai STT/TTS)** | *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* | Kyutai Labs | Preprint Sep 2025 | [arXiv:2509.08753](https://arxiv.org/abs/2509.08753) |
| 31 | **Qwen3-Omni** | *Qwen3-Omni Technical Report* | Qwen Team (Alibaba) | Tech Report Sep 2025 | [arXiv:2509.17765](https://arxiv.org/abs/2509.17765) |
| 32 | **GKD / OPD** | *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* | R. Agarwal, N. Vieillard et al. (Google DeepMind) | ICLR 2024 | [arXiv:2306.13649](https://arxiv.org/abs/2306.13649) |
| 33 | **DPO** | *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* | R. Rafailov et al. (Stanford) | NeurIPS 2023 | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) |
| 34 | **IPO** | *A General Theoretical Paradigm to Understand Learning from Human Preferences* | M. G. Azar et al. (Google DeepMind) | AISTATS 2024 | [arXiv:2310.12036](https://arxiv.org/abs/2310.12036) |
| 35 | **SimPO** | *Simple Preference Optimization with a Reference-Free Reward* | Y. Meng et al. | NeurIPS 2024 | [arXiv:2405.14734](https://arxiv.org/abs/2405.14734) |
| 36 | **GRPO (DeepSeekMath)** | *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* | Z. Shao et al. (DeepSeek) | Preprint Feb 2024 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |
| 37 | **RLOO** | *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs* | A. Ahmadian et al. (Cohere / Cohere For AI) | ACL 2024 | [arXiv:2402.14740](https://arxiv.org/abs/2402.14740) |
| 38 | **Dr.GRPO** | *Understanding R1-Zero-Like Training: A Critical Perspective* | Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, M. Lin (Sea AI Lab / NUS / SMU) | Preprint Mar 2025 | [arXiv:2503.20783](https://arxiv.org/abs/2503.20783) |

### 2.3 物理 AI、机器人 VLA、世界动作模型与流策略强化学习

| # | 简称 | 精确论文标题 | 作者 / 机构 | 会议 / 年份 | 参考文献 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 39 | **PPO** | *Proximal Policy Optimization Algorithms* | J. Schulman et al. (OpenAI) | Preprint 2017 | [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) |
| 40 | **DreamerV3** | *Mastering Diverse Domains through World Models* | D. Hafner et al. | Nature / Preprint 2023 | [arXiv:2301.04104](https://arxiv.org/abs/2301.04104) |
| 41 | **ACT (ALOHA)** | *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* | T. Z. Zhao, V. Kumar, S. Levine, C. Finn (Stanford / UW / UC Berkeley) | RSS 2023 | [arXiv:2304.13705](https://arxiv.org/abs/2304.13705) |
| 42 | **RT-2** | *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* | A. Brohan et al. (Google DeepMind) | CoRL 2023 | [arXiv:2307.15818](https://arxiv.org/abs/2307.15818) |
| 43 | **Octo** | *Octo: An Open-Source Generalist Robot Policy* | Octo Model Team (UC Berkeley / Stanford / CMU / DeepMind) | RSS 2024 | [arXiv:2405.12213](https://arxiv.org/abs/2405.12213) |
| 44 | **OpenVLA** | *OpenVLA: An Open-Source Vision-Language-Action Model* | M. J. Kim, K. Pertsch, S. Karamcheti et al. (Stanford / UC Berkeley / TRI) | CoRL 2024 | [arXiv:2406.09246](https://arxiv.org/abs/2406.09246) |
| 45 | **RDT-1B** | *RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation* | S. Liu, L. Wu, B. Li et al. (Tsinghua Univ.) | ICLR 2025 | [arXiv:2410.07864](https://arxiv.org/abs/2410.07864) |
| 46 | **$\pi_0$** | *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* | Physical Intelligence | RSS 2025 | [arXiv:2410.24164](https://arxiv.org/abs/2410.24164) |
| 47 | **CogACT** | *CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in Robotic Manipulation* | Q. Li, Y. Liang, Z. Wang et al. (MSRA & Tsinghua) | Preprint Nov 2024 | [arXiv:2411.19650](https://arxiv.org/abs/2411.19650) |
| 48 | **FAST** | *FAST: Efficient Action Tokenization for Vision-Language-Action Models* | K. Pertsch, K. Stachowicz, B. Ichter, D. Driess, S. Nair, Q. Vuong, O. Mees, C. Finn, S. Levine (Physical Intelligence / UC Berkeley / Stanford) | RSS 2025 | [arXiv:2501.09747](https://arxiv.org/abs/2501.09747) |
| 49 | **FQL** | *Flow Q-Learning* | S. Park, Q. Li, S. Levine (UC Berkeley) | ICML 2025 | [arXiv:2502.02538](https://arxiv.org/abs/2502.02538) |
| 50 | **OpenVLA-OFT** | *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success* | M. J. Kim, C. Finn, P. Liang (Stanford) | RSS 2025 | [arXiv:2502.19645](https://arxiv.org/abs/2502.19645) |
| 51 | **Helix** | *Helix: A Vision-Language-Action Model for Generalist Humanoid Control* | Figure AI | Technical Publication Feb 2025 | Figure AI 官方发布（无 arXiv 编号） |
| 52 | **GR00T N1** | *GR00T N1: An Open Foundation Model for Generalist Humanoid Robots* | NVIDIA Research (L. Fan, Y. Zhu et al.) | Preprint Mar 2025 | [arXiv:2503.14734](https://arxiv.org/abs/2503.14734) |
| 53 | **$\pi_{0.5}$** | *$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization* | Physical Intelligence | CoRL 2025 | [arXiv:2504.16054](https://arxiv.org/abs/2504.16054) |
| 54 | **ReinFlow** | *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* | T. Zhang, C. Yu, S. Su, Y. Wang (CMU / Tsinghua / UT Austin) | NeurIPS 2025 | [arXiv:2505.22094](https://arxiv.org/abs/2505.22094) |
| 55 | **SmolVLA** | *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics* | M. Shukor, R. Cadene, T. Wolf et al. (Hugging Face & Sorbonne Univ.) | Preprint Jun 2025 | [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) |
| 56 | **RTC** | *Real-Time Execution of Action Chunking Flow Policies* | Physical Intelligence | NeurIPS 2025 | [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) |
| 57 | **V-JEPA 2** | *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning* | M. Assran et al. (Meta FAIR) | Preprint Jun 2025 | [arXiv:2506.09985](https://arxiv.org/abs/2506.09985) |
| 58 | **InternVLA-M1** | *InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy* | Shanghai AI Laboratory (InternRobotics) | Preprint Oct 2025 | [arXiv:2510.13778](https://arxiv.org/abs/2510.13778) |
| 59 | **InternVLA-N1** | *Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation* | Shanghai AI Laboratory (InternRobotics) | Preprint Dec 2025 | [arXiv:2512.08186](https://arxiv.org/abs/2512.08186) |

---

## 3. 第一部分 — 语音识别（ASR）、频谱 DSP 与流式 Transducer

### 3.1 Token-and-Duration Transducer（TDT / NVIDIA Parakeet-TDT）

- **论文引文**：Hainan Xu, Fei Jia, Somshubra Majumdar, He Huang, Shinji Watanabe, Boris Ginsburg (NVIDIA & CMU), *"Efficient Sequence Transduction by Jointly Predicting Tokens and Durations"*, ICML 2023, [arXiv:2304.06795](https://arxiv.org/abs/2304.06795).
- **核心洞见与数学原理**：标准 RNN-T 在发射空白符（blank）时严格以 $t \leftarrow t + 1$ 推进声学编码器帧索引，在发射标签时保持 $t \leftarrow t$ 不变，迫使每一帧静音与稳态元音都必须执行一次联合网络评估。TDT 将联合网络解耦为两个条件独立的输出头，分别预测 Token $v \in \mathcal{V} \cup \{\varnothing\}$ 与候选持续时长 $d \in \mathcal{D} \subset \mathbb{Z}_{\ge 0}$：
  $$P(v, d \mid t, u) = P_{\text{tok}}(v \mid t, u)\, P_{\text{dur}}(d \mid t, u)$$
  在 $(T+1) \times (U+1)$ 格网上的精确对数空间前向递推同时汇总了多帧空白跳步（$d > 0$）与标签发射（$d \ge 0$）：
  $$\alpha(t', u) = \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{>0}}} \big[\alpha(t, u) + \log P_{\text{tok}}(\varnothing \mid t, u) + \log P_{\text{dur}}(d \mid t, u)\big] \;\oplus\; \bigoplus_{\substack{t + d = t',\, d \in \mathcal{D}_{\ge 0}}} \big[\alpha(t, u-1) + \log P_{\text{tok}}(y_u \mid t, u-1) + \log P_{\text{dur}}(d \mid t, u-1)\big]$$
  其中 $\oplus$ 表示 `log_add_exp`。在推理阶段，发射带有预测持续时长 $d > 0$ 的 Token $v$ 会直接跳过 $d - 1$ 个中间帧，实现最高达 $2.82\times$ 的 ASR 解码加速。

#### 对象 1：`tdt_transducer_forward_loss`（`synop-compute`）
- **代码位置**：`crates/synop-compute/src/multimodal_frontier_ops.rs`（内核位于 `crates/synop-compute/src/kernels/multimodal_frontier_cpu.rs::cpu_tdt_transducer_forward_loss_slice`）。
- **函数签名**：`pub fn tdt_transducer_forward_loss(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, targets: &[Vec<u32>], input_lengths: &[usize], durations: &[usize], blank_id: u32) -> ComputeResult<f32>`。
- **张量形状与不变量**：
  - `token_logits: [B, T, U+1, V]`（`F32`，连续内存，严格有限）与 `duration_logits: [B, T, U+1, D_dur]`（`F32`，匹配 `[B, T, U+1]`）。
  - `durations` 必须非空、长度匹配 `D_dur`，且至少包含一个 $d > 0$，以确保空白转移必然向前推进。
  - 拒绝 `blank_id >= V`、`input_lengths[b] == 0 || > T`、目标标签 `>= V` 或等于 `blank_id`、非有限 logit 以及不可达终止状态 `(T_b, U_b)`。
  - 在 `f64` 对数空间中使用数值稳定的 `log_softmax_into_f64` 与 `log_add_exp_f64` 累积动态规划表 $\alpha$，返回钳制至 $\ge 0.0$ 的批平均负对数似然（NLL）。
- **FFI 暴露（全部 7 种语言）**：`synop_tdt_transducer_forward_loss`（`crates/synop-ffi/src/compute/multimodal_frontier.rs`）-> Rust、Python `synop.compute.tdt_transducer_forward_loss`、TypeScript `compute.tdtTransducerForwardLoss`、C99/C++20 `synop::compute::tdt_transducer_forward_loss`、C# `SynopCompute.TdtTransducerForwardLoss`、Java 23 `Compute.tdtTransducerForwardLoss`、Go `synop.TdtTransducerForwardLoss`。

#### 对象 2：`tdt_greedy_decode`（`synop-compute`）
- **代码位置**：`crates/synop-compute/src/multimodal_frontier_ops.rs`（内核 `cpu_tdt_greedy_decode_slice`）。
- **函数签名**：`pub fn tdt_greedy_decode(ctx: &ComputeContext, token_logits: &DenseTensor, duration_logits: &DenseTensor, durations: &[usize], blank_id: u32, max_symbols_per_step: usize) -> ComputeResult<(Vec<u32>, Vec<usize>, usize)>`。
- **不变量与延迟安全性**：
  - 接收单条语句的 `[T, V]` 与 `[T, D_dur]` logit，返回 `(emitted_tokens, frame_timestamps, frames_skipped)`。
  - **空白前进保证**：若 `argmax(token_logits[t]) == blank_id` 且 `argmax(duration_logits[t])` 选中了 $d = 0$，解码器会自动改选得分最高的正持续时长 $d > 0$，彻底杜绝无限解码死循环。
  - **零时长发射上限**：在单个帧 $t$ 上连续执行的 $d = 0$ 非空白发射次数被限制在 `max_symbols_per_step >= 1` 以内，达到上限后强制推进 `t += 1`。
  - 每当某一步发生跳帧时，精确累计 `frames_skipped += next_t - t - 1`。
- **FFI 暴露（全部 7 种语言）**：`synop_tdt_greedy_decode` -> Rust、Python `synop.compute.tdt_greedy_decode`、TypeScript `compute.tdtGreedyDecode`、C99/C++20 `synop::compute::tdt_greedy_decode`、C# `SynopCompute.TdtGreedyDecode`、Java 23 `Compute.tdtGreedyDecode`、Go `synop.TdtGreedyDecode`。

#### 对象 3：`TdtTransducerHead`（`synop-audio`）
- **代码位置**：`crates/synop-audio/src/streaming_tdt.rs`。
- **字段**：`enc_dim`、`pred_dim`、`joint_dim`、`vocab_size`、`num_durations: usize`；`enc_proj`、`pred_proj`、`token_proj`、`duration_proj: Linear`；`init_pred_state: DenseTensor`（`[1, 1, D_pred]` BOS/空白初始状态）。
- **方法与 Trait**：
  - `new(ctx, enc_dim, pred_dim, joint_dim, vocab_size, num_durations, rng)` — 确定性 `SplitMix64` 初始化，拒绝零维度参数。
  - `forward_joint(ctx, enc_out, pred_out)` — 通过 L1 `binary_broadcast(Add)` + `activation(Tanh)` 计算 `tanh(enc_proj(enc_out)[:, :, None, :] + pred_proj(pred_out)[:, None, :, :])`，并投影输出 `(token_logits [B, T, U+1, V], duration_logits [B, T, U+1, D_dur])`。
  - `compute_loss(...)` — 运行 `forward_joint` 并直接委派至 L1 `tdt_transducer_forward_loss`。
  - `greedy_decode_utterance(...)` 与 `greedy_decode_with_pred_state(...)` — 接收 `[T, D_enc]` 或 `[1, T, D_enc]`，结合 `init_pred_state` 或显式 `[1, 1, D_pred]` 状态执行 `forward_joint`，随后直接委派至 `tdt_greedy_decode`。
  - 实现 `synop_nn::Module`（`param_refs`、`param_muts`、`named_parameters`）。
- **FFI 暴露**：Rust 原生 L3 模块（由 `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel` 消费）；其底层 L1 内核 `tdt_transducer_forward_loss` 与 `tdt_greedy_decode` 已向全部 7 种语言暴露。

---

### 3.2 CTC 与 RNN-Transducer（Graves 2006 / Graves 2012）

- **论文引文**：
  - Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber, *"Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks"*, ICML 2006.
  - Alex Graves, *"Sequence Transduction with Recurrent Neural Networks"*, ICML 2012 Workshop, [arXiv:1211.3711](https://arxiv.org/abs/1211.3711).
- **核心洞见与数学原理**：CTC 通过引入含空白符的折叠映射 $\mathcal{B}$，在条件独立假设下对 `[T, B, V]` 帧分布执行前向-后向边缘化，从而消除了对帧级预对齐分割的依赖。RNN-T 进一步移除了 CTC 的条件独立假设，将声学转录编码器 $f_t$ 与自回归标签预测网络 $g_u$ 在联合格网 $J(t, u) \in \mathbb{R}^{V}$ 中配对，并计算精确的前向（$\alpha$）与后向（$\beta$）概率以实现流式对齐：
  $$\frac{\partial (-\log P(\mathbf{y}|\mathbf{x}))}{\partial \text{logit}_{t,u,v}} = \frac{e^{\alpha(t,u)+\beta(t,u)}}{P(\mathbf{y}|\mathbf{x})}\, p(v|t,u) - \mathbb{1}[v=\varnothing]\,\gamma_\varnothing(t,u) - \mathbb{1}[v=y_{u+1}]\,\gamma_y(t,u)$$

#### 对象 4：`ctc_loss_fwd_bwd`（`synop-compute`）
- **代码位置**：`crates/synop-compute/src/specialized_ops.rs`。
- **函数签名**：`pub fn ctc_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[Vec<u32>], blank: u32) -> ComputeResult<(f32, DenseTensor)>`。
- **不变量**：要求输入 3D `[T, B, V]` logit；执行精确的 `f64` 对数空间前向-后向动态规划，对标量损失与梯度张量 `dlogits` 强制执行 `assert_finite_if_strict`，并无缝接入 `synop-math` 自动微分（`Tape::ctc_loss`）。
- **FFI 暴露**：`synop_compute_ctc_loss_fwd_bwd`（`crates/synop-ffi/src/compute/extra_ops.rs`）-> Rust、Python、TypeScript（`compute_ctc_loss_fwd_bwd`）、C99/C++20、C#（`SynopCompute.CtcLossFwdBwd`）、Java 23 Panama FFM（Go 可经由 C99 头文件调用）。

#### 对象 5：`rnnt_loss_fwd_bwd`（`synop-compute::domains::audio`，重导出于 `synop-audio::dsp`）
- **代码位置**：`crates/synop-compute/src/domains/audio.rs`。
- **函数签名**：`pub fn rnnt_loss_fwd_bwd(ctx: &ComputeContext, logits: &DenseTensor, targets: &[i32], logit_lens: &[i32], target_lens: &[i32], blank_id: i32) -> ComputeResult<(f32, DenseTensor)>`。
- **不变量与执行方式**：校验 4D `[B, T, U, V]`、`targets.len() == B * (U - 1)` 以及 `0 <= blank_id < V`。在 CUDA 上通过已编译的 NVRTC 内核 `synop_rnnt_fwd_bwd_f32`（配合 `F64` 设备端 `d_alpha`/`d_beta` 动态规划表）原生运行，同时提供精确的 `f64` CPU 参考路径，返回 `(batch_mean_loss, grad_logits)`。
- **FFI 暴露**：`synop_audio_rnnt_loss_fwd_bwd`（`crates/synop-ffi/src/audio/dsp.rs`）-> Rust、Python、TypeScript、C99/C++20、C#、Java 23。

#### 对象 6：`RnntTransducerModel`（`synop-audio::models`）
- **代码位置**：`crates/synop-audio/src/models.rs`。
- **字段**：`d_model`、`joint_dim`、`vocab_size`、`blank_id: usize`；`enc_proj: Linear`、`pred_embed: Embedding`、`pred_proj: Linear`、`joint_out: Linear`。
- **方法与 Trait**：
  - `forward_joint(ctx, enc_frames, pred_tokens, batch, u_len)` — 100% 设备端驻留执行 `binary_broadcast(Add)` + `activation(Tanh)` + `joint_out`，生成 `[B, T, U, V]` 且全程零 D2H 拷贝。
  - `compute_rnnt_loss(...)` — 前置 `blank_id` BOS Token 以构造 `[B, U]` 预测输入，并调用 `rnnt_loss_fwd_bwd`。
  - `greedy_decode(ctx, enc_frames, max_symbols_per_step)` — 帧同步流式贪心解码，严格拒绝非有限 logit 并限制每帧最大发射数（`max_symbols_per_step.max(1)`）。
  - 实现 `Module` 与 `PortModule`（支持通过 `ParamOverlay` 注入 LoRA / 量化覆盖）。
- **FFI 暴露**：`synop_audio_rnnt_model_{new,free,forward_joint,greedy_decode}`（`crates/synop-ffi/src/audio/models_catalog.rs`，不透明句柄 `SynopAudioRnntModelHandle`）-> Rust、Python（`synop.audio.RnntTransducerModel`）、TypeScript（`audio.RnntTransducerModel`）、C99/C++20、C#、Java 23。

---

### 3.3 Conformer、频谱 DSP 前端、SpecAugment 与 Fast Griffin-Lim

- **论文引文**：
  - Anmol Gulati et al. (Google), *"Conformer: Convolution-augmented Transformer for Speech Recognition"*, Interspeech 2020, [arXiv:2005.08100](https://arxiv.org/abs/2005.08100).
  - Daniel S. Park et al. (Google Brain), *"SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition"*, Interspeech 2019, [arXiv:1904.08779](https://arxiv.org/abs/1904.08779).
  - Daniel W. Griffin & Jae S. Lim, *"Signal Estimation from Modified Short-Time Fourier Transform"*, IEEE Trans. ASSP 1984; Nathanaël Perraudin, Peter Balazs, Peter L. Søndergaard, *"A Fast Griffin-Lim Algorithm"*, IEEE WASPAA 2013.
  - Alec Radford et al. (OpenAI), *"Robust Speech Recognition via Large-Scale Weak Supervision"* (Whisper), ICML 2023, [arXiv:2212.04356](https://arxiv.org/abs/2212.04356).
- **核心洞见与数学原理**：
  - **Conformer Macaron 块**：将全局多头自注意力（MHSA）与局部带门控深度卷积夹在两个半步前馈网络之间：
    $$\tilde{x} = x + \tfrac{1}{2}\operatorname{FFN}_1(x), \quad x' = \tilde{x} + \operatorname{MHSA}(\tilde{x}), \quad x'' = x' + \operatorname{Conv}(x'), \quad y = \operatorname{Norm}\!\left(x'' + \tfrac{1}{2}\operatorname{FFN}_2(x'')\right)$$
  - **Fast Griffin-Lim 动量相位恢复**：通过惯性外推 $\tilde{c}_k = \mathcal{S}(x_k) - \frac{\mu}{1+\mu} c_{k-1}$ 衔接单位相位归一化 $c_{k+1} = M \odot \tilde{c}_k / \|\tilde{c}_k\|$，大幅加速交替 STFT/iSTFT 幅度投影的收敛速度。

#### 对象 7：`ConformerBlock`（`synop-audio::models`）
- **代码位置**：`crates/synop-audio/src/models.rs`。
- **字段**：`d_model`、`num_heads`、`conv_kernel: usize`；`ffn1_up`、`ffn1_down`、`q_proj`、`k_proj`、`v_proj`、`o_proj`、`conv_pw1`（用于 GLU 的 `D -> 2D` 投影）、`conv_dw: DenseTensor`（`[D, K]`）、`conv_pw2`、`ffn2_up`、`ffn2_down: Linear`；`norm_ffn1`、`norm_attn`、`norm_conv`、`norm_ffn2`、`norm_final: RmsNorm`。
- **不变量与执行方式**：强制校验 `d_model % num_heads == 0` 以及奇数 `conv_kernel`（对称填充 `K / 2`）。完整前向传播（`forward_infer` / `forward_infer_with_overlay`）100% 驻留设备端执行，采用 L1 `sdpa`、`scale_inplace_f32(0.5)`、`conv1d(..., groups = d_model)`、`activation(Sigmoid/Silu)`，并支持 `ParamOverlay` LoRA 注入。实现 `Module` 与 `PortModule`。
- **FFI 暴露**：`synop_audio_conformer_block_{new,free,forward}`（`SynopAudioConformerBlockHandle`）-> Rust、Python（`synop.audio.ConformerBlock`）、TypeScript（`audio.ConformerBlock`）、C99/C++20、C#（`SynOP.Domains.ConformerBlock`）、Java 23。

#### 对象 8：Layer 1 音频 DSP 内核套件（`synop-compute::domains::audio` + `special_domain_ops::spectral` + `synop-audio::dsp`）
- **代码位置**：`crates/synop-compute/src/domains/audio.rs`、`crates/synop-compute/src/special_domain_ops/spectral.rs`，并在 `crates/synop-audio/src/dsp.rs` 中重导出。
- **已实现原语与类型**：
  - **STFT / iSTFT**：`stft`、`istft`（COLA 窗平方归一化）、`StftPadMode`（`Reflect`、`ConstantZero`）、`StftConfig`（`n_fft`、`hop_length`、`window`、`center`、`pad_mode`、`normalized`）、`stft_ex`、`istft_ex`（精确裁剪中心填充至 `orig_len`）、`stft_batch`、`istft_batch`（按批次多核 CPU 并行）。
  - **梅尔谱与倒谱**：`MelScaleKind`（`Htk`、`Slaney`）、`mel_filterbank_matrix`、`mel_filterbank_ex`（可选 Slaney 面积归一化 $2 / (f_r - f_l)$）、`log_mel_spectrogram`、`DbScaleKind`（`Power` $10\log_{10}$、`Magnitude` $20\log_{10}$）、`amplitude_to_db`（带 `amin` 下限与 `top_db` 钳制）、`dct_ii_matrix`（正交 DCT-II）、`mfcc`、`compute_deltas`（线性回归 $\Delta / \Delta\Delta$）、`cmvn_normalize`（逐语句 `f64` 均值方差归一化）。
  - **声码、重采样与压扩**：`griffin_lim`（采用确定性 `PhiloxSampler` 随机初始相位的 Fast Griffin-Lim 动量 $\mu \in [0, 0.99]$）、`resample_sinc`（Kaiser-Bessel $I_0$ 加窗抗混叠 sinc 重采样器）、`preemphasis`（$y_n = x_n - \alpha x_{n-1}$）、`mu_law_encode` / `mu_law_decode`（ITU-T G.711 压扩）。
  - **数据增强与相位声码器**：`spec_augment`（Philox 种子驱动的 `FrequencyMasking` + `TimeMasking`）、`spec_augment_batch`（为每条样本额外叠加分段线性 `TimeWarping`）、`time_stretch_complex`（保持音高的相位声码器）、`pitch_shift_waveform`（相位声码器变速 + sinc 重采样）。
- **FFI 暴露**：全部 24 个 DSP 内核在 `crates/synop-ffi/src/audio/dsp.rs` 中以 `synop_audio_*` 形式导出，配套定长布局的 `SynopAudioStftConfig`（`20 B`，`align(4)`）与 `SynopAudioCatalog`（`72 B`，`align(4)`）。

#### 对象 9：Layer 3 声学前端与声码器对象（`synop-audio::frontend`）
- **代码位置**：`crates/synop-audio/src/frontend.rs`。
- **结构体**：
  - `LogMelFrontend`（`whisper_default()` 配置 `16_000 Hz`、`n_fft = 400`、`hop_length = 160`、`n_mels = 80`、`eps = 1e-6`；`extract(ctx, pcm) -> [T, n_mels]`）。
  - `MfccFrontend`（`speech_16k()` 配置 `16_000 Hz`、`n_mels = 40`、`n_mfcc = 13`、`preemphasis_coeff = 0.97`、`include_deltas = true` -> `out_dim() = 39`；`extract`）。
  - `SpectrogramController`（`stft: StftConfig`、`power: f32`；`spectrogram_batch`）。
  - `SpecAugmentTransform`、`GriffinLimVocoder`、`SincResampler`、`MuLawCodec`、`TimeStretchTransform`、`PitchShiftTransform`、`CmvnTransform`。
- **FFI 暴露**：全部 10 个前端/声码器结构体均在 `crates/synop-ffi/src/audio/frontends.rs` 中以不透明句柄（`SynopAudioLogMelFrontendHandle`、...、`SynopAudioTimeStretchTransformHandle`）暴露给 Rust、Python、TypeScript、C99/C++20、C# 与 Java 23。

---

### 3.4 Moonshine 与 Moonshine v2 — 遍历滑动窗口流式 ASR

- **论文引文**：
  - Nat Jeffries, Evan King, Manjunath Kudlur, Guy Nicholson, James Wang, Pete Warden (Useful Sensors), *"Moonshine: Speech Recognition for Live Transcription and Voice Commands"*, 2024, [arXiv:2410.15608](https://arxiv.org/abs/2410.15608).
  - Useful Sensors / Moonshine AI, *"Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications"*, Feb 2026, [arXiv:2602.12241](https://arxiv.org/abs/2602.12241).
- **核心洞见与数学原理**：Whisper 将所有输入填充至固定 30 秒窗口并使用绝对位置编码；Moonshine v1 以 1D RoPE 替换绝对位置以支持变长音频，而 Moonshine v2 进一步将二次复杂度 $O(T^2)$ 的全自注意力替换为固定宽度为 $W$ 的**遍历因果滑动窗口注意力（ergodic causal sliding-window attention）**：
  $$\text{Attn}(q_t) = \sum_{j = \max(0, t - W + 1)}^{t} \operatorname{softmax}_j\!\left(\frac{\langle \operatorname{RoPE}(q_t, t),\, \operatorname{RoPE}(k_j, j)\rangle}{\sqrt{d_h}}\right) v_j$$
  由于每个查询仅严格依赖最近 $W$ 帧经过旋转编码的键/值，编码器具备了平移不变性（"遍历性"），拥有恒定的 $O(W \cdot d_{\text{model}})$ 显存占用以及与语句时长无关的首 Token 延迟（TTFT），同时在任意分块流式推理与完整因果离线前向之间保持比特级一致。

#### 对象 10：`ErgodicEncoderState` 与 `ErgodicSlidingWindowEncoder`（`synop-audio::streaming_tdt`）
- **代码位置**：`crates/synop-audio/src/streaming_tdt.rs`。
- **`ErgodicEncoderState` 字段与方法**：`k_ring: Vec<f32>`、`v_ring: Vec<f32>`、`frames_seen: usize`；`new()`、`cached_frames(d_model) -> usize`。
- **`ErgodicSlidingWindowEncoder` 字段**：`d_model`、`num_heads`、`d_ff`、`window_size: usize`、`rope_theta: f32`；`norm1`、`norm2: RmsNorm`；`q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj: Linear`。
- **方法与不变量**：
  - `new(...)`（`rope_theta = 10_000.0`）与 `new_with_rope_theta(...)` — 要求 `d_model % num_heads == 0`、满足 1D RoPE 要求的偶数 `head_dim`、有限的 `rope_theta > 0` 以及 `window_size > 0`。
  - `forward_streaming_chunk(ctx, chunk: [1, C, D], state)` — 校验 `state.k_ring.len() == min(frames_seen, window_size) * D`，应用 Pre-RMSNorm，通过 L1 `synop_compute::rope` 在绝对流偏移 `prev_seen` 处旋转 `Q`/`K`，拼接历史环形尾部与新块，在 `[max(0, p_q + 1 - W), p_q]` 上运行精确的 `f64` 累加滑动窗口注意力，裁剪并对两个 KV 环形缓冲区执行 `shrink_to(window_size * d)`，最后施加残差 SwiGLU FFN（`synop_compute::swiglu`）。
  - `forward_full_causal(ctx, full: [B, T, D])` — 使用相同 `window_size` 的离线因果滑动窗口前向传播。经单元测试验证，其结果与任意规则及不规则流式分块划分（`C = 4`、`C = 3+5+8`）的最大绝对误差 `< 1e-4`，且严格保证帧 `0` 对帧 `>= window_size` 零信息泄漏。
  - 实现 `Module`。
- **流式延迟与内存保障**：在任意长度的音频流上严格维持 `k_ring.len() <= window_size * d_model` 与 `v_ring.len() <= window_size * d_model`（通过 `shrink_to` 防止分配器高水位漂移）。
- **FFI 暴露**：Rust 原生 L3 模块；直接装配于 `SynOP-Serve::modalities::audio_stream::UnifiedStreamingTdtAsrModel`（`parakeet_tdt`、`moonshine_v2`、`qwen3_asr`、`firered_asr`）内部。

---

### 3.5 统一离线-流式 ASR：一致性蒸馏、单检查点模式切换与负 WER 强化学习

- **论文引文**：
  - NVIDIA, *"Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition"*, 2023–2024, [arXiv:2312.17279](https://arxiv.org/abs/2312.17279).
  - NVIDIA, *"Reducing the Offline-Streaming Gap for Unified ASR Transducer with Consistency Regularization"* (MCR-RNNT), April 2026, [arXiv:2604.19079](https://arxiv.org/abs/2604.19079).
  - Alibaba (Qwen & Tongyi AI Lab), *"Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition"*, March 2026, [arXiv:2603.11123](https://arxiv.org/abs/2603.11123).
  - Qwen Team (Alibaba), *"Qwen3-ASR Technical Report"*, January 2026, [arXiv:2601.21337](https://arxiv.org/abs/2601.21337).
  - Xiaohongshu Inc., *"FireRedASR"* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350)) & *"FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System"* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)).
- **核心洞见与数学原理**：使用同一个统一检查点同时服务高精度全上下文离线转录与低延迟流式转录，需要在训练阶段缩小离线与流式之间的精度鸿沟，并在服务阶段处理在线模式切换、VAD 端点检测（endpointing）与语音打断（barge-in）。一致性蒸馏最小化流式学生帧 logit $z_s$ 与冻结的全上下文离线教师 logit $z_t$ 之间的温度缩放散度，并可选地以帧对齐 CE/CTC 目标 $y_f$ 进行锚定：
  $$\mathcal{L}_{\text{cons}} = w_{\text{distill}} \cdot \frac{T^2}{|\mathcal{M}|} \sum_{f \in \mathcal{M}} D\!\left(p_s^{(T)}(f) \,\|\, p_t^{(T)}(f)\right) + w_{\text{ce}} \cdot \frac{1}{|\mathcal{M}_y|} \sum_{f \in \mathcal{M}_y} \big(-\log p_s^{(1)}(y_f \mid f)\big)$$
  其中 $D$ 涵盖前向 KL（Forward KL）、反向 KL（Reverse KL）、广义 JSD（$\beta$）或 Skew KL（$\alpha$）。在面向 RLVR 的 ASR 后训练（Qwen3-ASR / FireRedASR2S 风格）中，可验证的负词错误率（$-\text{WER}$）无需学习奖励模型即可提供精确的序列级监督信号。

#### 对象 11：`UnifiedAsrStreamController`、`AsrStreamSession` 与 `AsrExecutionMode`（`synop-serve`）
- **代码位置**：`crates/synop-serve/src/exec/multimodal_runtime.rs`。
- **命名核验**：在 SynOP 的 Layer 5 运行时中，执行模式枚举命名为 **`AsrExecutionMode`**（而非 `AsrDecodeMode`），包含以下变体：
  - `AsrExecutionMode::OfflineFullContext` — 完整声学上下文，不执行滑动窗口逐出。
  - `AsrExecutionMode::StreamingLowLatency { chunk_ms: u32, right_lookahead_frames: usize, ergodic_window_frames: usize }` — 校验 `chunk_ms > 0`、`ergodic_window_frames > 0` 以及 `right_lookahead_frames <= ergodic_window_frames`。
- **辅助结构体与枚举**：
  - `AsrVadState`（`Silence`、`SpeechActive`、`EndpointDetected`）
  - `AcousticFrame`（`frame_idx`、`features: Vec<f32>`、`rms_energy`、`is_speech`）
  - `TdtEmittedToken`（`token_id`、`start_frame`、`duration_skip`）
  - `AsrFramePushReport`（`frames_pushed`、`buffered_frames`、`total_frames_ingested`、`speech_frames_in_batch`、`endpoint_triggered`、`vad_state`、`latest_rms_energy`）
  - `AsrControllerTelemetry`（`active_sessions`、`total_buffered_frames`、`total_emitted_tokens`、`total_barge_in_rollbacks`、`total_endpoint_events`）
- **方法与保障**：
  - `AsrStreamSession::set_mode(new_mode)` — 单检查点实时模式切换；切入 `StreamingLowLatency` 时立即逐出历史旧帧，确保 `buffered_frame_count() <= ergodic_window_frames`。
  - `push_acoustic_frames(frames)` — 校验有限且非空的音频帧，计算逐帧 RMS 能量，更新挂起延迟（hangover）VAD 端点检测器（`DEFAULT_VAD_HANGOVER_FRAMES = 3`，可通过 `with_vad_hangover_frames` 配置），并在流式模式下强制施加遍历滑动窗口容量上限。
  - `commit_tdt_step(token_id, duration_skip)` 与 `commit_tdt_blank(duration_skip >= 1)` — 使用带溢出检查的算术推进 `frame_cursor`，拒绝推进超过 `total_frames_ingested`，并追踪 `mean_tdt_duration_skip()`。
  - `snapshot_cursor() -> u64` 与 `rollback_barge_in(snapshot_id)` — 在用户语音打断时对模式、游标、已发射 Token、VAD 状态、挂起计数器、TDT 计数器与声学缓冲区执行原子级写时复制（`Arc<Vec<AcousticFrame>>`）快照与回滚；无效快照 ID 返回 `ServeError::SnapshotNotFound`。
  - `UnifiedAsrStreamController` 在严格 `INV-5`（零 Layer 6 导入）约束下管理多会话生命周期（`open_session`、`open_session_with_mode`、`close_session`、`set_mode`、`push_acoustic_frames`、`commit_tdt_step`、`snapshot_cursor`、`rollback_barge_in`、`telemetry`）。
- **FFI 暴露**：Rust 原生 Layer 5 纯推理控制器；嵌入于 `SynOP-Serve::modalities::audio_stream::AudioStreamEngine` 内部。

#### 对象 12：`OfflineStreamingConsistencyTrainer`、`AsrConsistencyConfig` 与 `asr_consistency_sequence_step`（`synop-framework::distill`）
- **代码位置**：`crates/synop-framework/src/distill/asr_consistency.rs`。
- **`AsrConsistencyConfig` 字段**：`temperature: f64`（`2.0`）、`divergence: OpdDivergenceKind`（`ForwardKl`、`ReverseKl`、`GeneralizedJsd { beta }`、`SkewKl { alpha }`）、`distill_weight: f64`（`1.0`）、`ce_weight: f64`（`0.5`）、`streaming_chunk_ms: f64`（`160.0`）、`blank_token_id: Option<usize>`。
- **函数与训练器**：
  - `asr_consistency_sequence_step(streaming_logits, offline_logits, target_tokens, frame_mask, cfg) -> FrameworkResult<AsrConsistencyStepOutput>` 与单帧封装 `asr_consistency_frame_step`。
  - 计算 Hinton $T^2$ 缩放散度损失、可选的无缩放帧级 CE/CTC 损失、精确解析梯度 `d_student_logits[frame][vocab]`（精确合并 $T = T^2 \cdot \frac{1}{T}$ 温度链式法则因子）、总体 `top1_agreement`，以及在配置 `blank_token_id` 时计算 `non_blank_top1_agreement`。
  - `OfflineStreamingConsistencyTrainer` 封装带状态的多步遥测统计（`total_steps`、`total_active_frames`、`mean_loss`、`mean_distill_loss`、`mean_ce_loss`、`mean_top1_agreement`、`last_total_loss`、`reset_telemetry`），并通过 `CallbackChain` 发出 `TrainEvent::StepEnd` 事件。
- **不变量**：纯非 RL 蒸馏模块（`crate::distill`）；拒绝空批次、非有限输入、`temperature <= 0`、负权重、越界的 `blank_token_id` 或 `target_token` 以及非法 JSD/Skew 参数。
- **FFI 暴露**：Rust 原生 Layer 6 蒸馏训练器。

#### 对象 13：`negative_wer_reward`（`synop-framework::rl`）
- **代码位置**：`crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`。
- **函数签名**：`pub fn negative_wer_reward(reference_words: &[&str], hypothesis_words: &[&str]) -> f64`。
- **数学定义与边界条件**：精确的 $O(|R| \cdot |H|)$ 时间复杂度、$O(|H|)$ 空间复杂度 Levenshtein 词级编辑距离，返回 $-\text{WER} = -\frac{S + D + I}{\max(|R|, 1)} \in (-\infty, 0.0]$：
  - 两者均为空或完全匹配 $\rightarrow 0.0$。
  - 参考为空、假设非空 $\rightarrow -|H|$。
  - 参考非空、假设为空 $\rightarrow -1.0$。
  - 过多插入错误会产生严格低于 $-1.0$ 的奖励值，在 GRPO rollout 中忠实惩罚幻觉转录。
- **FFI 暴露（全部 7 种语言）**：`synop_negative_wer_reward`（`crates/synop-ffi/src/rl/multimodal_training.rs`）-> Rust、Python `synop.rl.negative_wer_reward`、TypeScript `rl.negativeWerReward`、C99/C++20 `synop::rl::negative_wer_reward`、C# `RlOps.NegativeWerReward`、Java 23 `Rl.negativeWerReward`、Go `synop.NegativeWerReward`。

---

## 4. 第二部分 — 神经音频编解码器、全双工语音与音频生成 / 后训练

### 4.1 残差矢量量化与有限标量量化（SoundStream / EnCodec / FSQ）

- **论文引文**：
  - Neil Zeghidour et al. (Google Research), *"SoundStream: An End-to-End Neural Audio Codec"*, IEEE/ACM TASLP 2021, [arXiv:2107.03312](https://arxiv.org/abs/2107.03312).
  - Alexandre Défossez et al. (Meta AI), *"High Fidelity Neural Audio Compression"* (EnCodec), TMLR 2023, [arXiv:2210.13438](https://arxiv.org/abs/2210.13438).
  - Fabian Mentzer et al. (Google DeepMind), *"Finite Scalar Quantization: VQ-VAE Made Simple"*, ICLR 2024, [arXiv:2309.15505](https://arxiv.org/abs/2309.15505).
- **核心洞见与数学原理**：
  - **RVQ**：跨 $Q$ 个阶段迭代量化残差向量（$r_0 = z$，$k_q = \arg\min_k \|r_q - e_{q,k}\|_2^2$，$r_{q+1} = r_q - e_{q,k_q}$，$\hat{z} = \sum_{q=0}^{Q-1} e_{q,k_q}$），配合 EMA 码本更新与平均承诺均方误差 $\mathcal{L}_{\text{commit}}$。
  - **FSQ**：通过将每个坐标 $j$ 压缩量化至 $\operatorname{round}\!\big(\tanh(z_j) \cdot \frac{L_j - 1}{2}\big)$，并将超立方体双射编码为 $c = \sum_j i_j \prod_{m < j} L_m$，彻底消除码本坍塌与承诺损失。

#### 对象 14：`ResidualVectorQuantizer`（`synop-audio::models`）
- **代码位置**：`crates/synop-audio/src/models.rs`。
- **字段**：`num_quantizers`、`codebook_size`、`dim: usize`、`ema_decay: f32`、`codebooks: Vec<Vec<f32>>`、`ema_counts: Vec<Vec<f32>>`。
- **方法**：`new(...)`、`quantize(&mut self, ctx, x: [N, dim], update_ema: bool) -> ComputeResult<(DenseTensor, Vec<Vec<usize>>, f32)>`（逐阶段 CPU 线程池并行最近邻搜索 + 可选 EMA 码本更新 + 平均承诺损失）、`decode_codes(ctx, codes) -> ComputeResult<DenseTensor>`。
- **FFI 暴露**：`synop_audio_rvq_{new,free,num_quantizers,quantize,decode_codes}`（`SynopAudioRvqHandle`）-> Rust、Python（`synop.audio.ResidualVectorQuantizer`）、TypeScript（`audio.ResidualVectorQuantizer`）、C99/C++20、C#、Java 23。

#### 对象 15：`FsqQuantizer`（`synop-audio::models`）
- **代码位置**：`crates/synop-audio/src/models.rs`。
- **字段**：`levels: Vec<usize>`（全部 $\ge 2$）、`basis: Vec<usize>`、`codebook_size: usize`。
- **方法与 Trait**：`new(levels)`、`quantize(ctx, z: [N, D]) -> (quantized, flat_codes)`（多核 CPU 并行 `tanh` + 取整 + 混合基数索引）、`decode_codes(ctx, codes) -> [N, D]`；实现无参数 `Module`。
- **FFI 暴露**：`synop_audio_fsq_{new,free,codebook_size,quantize,decode_codes}`（`SynopAudioFsqHandle`）-> Rust、Python（`synop.audio.FsqQuantizer`）、TypeScript（`audio.FsqQuantizer`）、C99/C++20、C#、Java 23。

---

### 4.2 Moshi 与 Kyutai 延迟流建模（Delayed Streams Modeling，DSM）

- **论文引文**：
  - Alexandre Défossez et al. (Kyutai Labs), *"Moshi: a speech-text foundation model for real-time dialogue"*, October 2024, [arXiv:2410.00037](https://arxiv.org/abs/2410.00037).
  - Kyutai Labs, *"Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling"*, September 2025, [arXiv:2509.08753](https://arxiv.org/abs/2509.08753).
- **核心洞见与数学原理**：Moshi 与 DSM 摒弃了离线级联 VAD $\to$ ASR $\to$ LLM $\to$ TTS 管线，转而在单一帧同步时钟（例如 12.5 Hz / 80 ms Mimi 编解码帧）上利用固定确定性偏移量对齐并行流：
  - 文本 Token 相对于语义音频（$k = 0$）右移 $\tau_{\text{text}}$ 帧（`text_delay_frames`），前导 `0..tau_text` 位置使用 `text_pad_id` 填充。
  - 声学 RVQ 码本（$k \in \{1, \dots, K-1\}$）可选地相对于语义码本 $k = 0$ 延迟 $\tau_{\text{ac}}$ 帧（`acoustic_delay_frames`，即 Moshi 分裂延迟），使时序/深度 Transformer 在预测细粒度声学之前先预测高层语义。
  - 对齐后总长度为 $T_{\text{aligned}} = T + \max(\tau_{\text{text}}, \tau_{\text{ac}}\,\mathbb{1}[K > 1])$，确保对原始未填充流的精确双射无损恢复。

#### 对象 16：`DelayedStreamsCodecAdapter` 与 `AlignedDuplexStreams`（`synop-audio::streaming_tdt`）
- **代码位置**：`crates/synop-audio/src/streaming_tdt.rs`。
- **`AlignedDuplexStreams` 字段**：`audio_tokens: Vec<u32>`（`[aligned_frames, num_codebooks]`）、`text_tokens: Vec<u32>`（`[aligned_frames]`）、`original_frames`、`aligned_frames`、`num_codebooks`、`text_delay_frames`、`acoustic_delay_frames: usize`。
- **`DelayedStreamsCodecAdapter` 字段**：`num_codebooks`、`text_delay_frames`、`acoustic_delay_frames: usize`、`text_pad_id`、`audio_pad_id: u32`。
- **方法与不变量**：
  - `new(num_codebooks, text_delay_frames, text_pad_id, audio_pad_id)` 与 `new_with_acoustic_delay(...)` — 要求 `num_codebooks >= 1`。
  - `max_delay() -> usize`、`align_streams(audio_tokens, text_tokens) -> ComputeResult<AlignedDuplexStreams>`。
  - `extract_streams(aligned)` 与 `extract_from_slices(aligned_audio, aligned_text)` — 精确无损往返逆变换，含 $T = 0$ 边界情况处理。
  - `align_tensors(ctx, audio_tokens, text_tokens)` 与 `extract_tensors(ctx, aligned_audio, aligned_text)` — `U32` `DenseTensor` 封装接口。
  - `pack_joint_frame_tokens(aligned)` 与 `unpack_joint_frame_tokens(packed)` — 打包/解包 `[T_aligned, 1 + num_codebooks]` 单遍 Moshi 多流张量表 `[text_tok, cb_0, ..., cb_{K-1}]`。
- **FFI 暴露**：Rust 原生 L3 适配器；在 `SynOP-Serve` 中通过 `AudioStreamEngine::{align_delayed_duplex_streams, extract_delayed_duplex_streams, pack_delayed_joint_tokens, unpack_delayed_joint_tokens}` 提供服务级操作接口。

---

### 4.3 音频语言模型后训练：多码本 GRPO、在线策略蒸馏（OPD）与 DPO

- **论文引文**：
  - Zhihong Shao et al., *"DeepSeekMath"* (GRPO, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); *"Understanding R1-Zero-Like Training"* (Dr.GRPO, [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Arash Ahmadian et al., *"Back to Basics: Revisiting REINFORCE-Style Optimization..."* (RLOO, [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)).
  - Rishabh Agarwal, Nino Vieillard et al. (Google DeepMind), *"On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes"* (GKD/OPD), ICLR 2024, [arXiv:2306.13649](https://arxiv.org/abs/2306.13649).
  - Rafael Rafailov et al., *"Direct Preference Optimization"* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Mohammad Gheshlaghi Azar et al., *"IPO"* ([arXiv:2310.12036](https://arxiv.org/abs/2310.12036)); Yu Meng et al., *"SimPO"* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)).
- **核心洞见与数学原理**：语音/音频语言模型同时生成相互耦合的文本 Token 以及 $Q$ 层分级 RVQ 码本流。朴素的扁平 Token 强化学习要么忽视声学自然度，要么让细粒度声学码本淹没语义梯度更新。SynOP 将对数概率显式分解为 `(text, cb_0, ..., cb_{Q-1})`，并对各通道显式加权（$w_{\text{text}}, w_0, \dots, w_{Q-1}$，默认 `[1.0, 0.5, 0.25, 0.25]`），通过二次跨度边界 `audio_text_alignment_loss` 惩罚异常音文语速比例，同时支持跨模态 OPD——由纯文本 LLM 教师监督语义 Token，同时由冻结的声学参考策略经反向 KL 锚定 RVQ 码本 $1\dots Q-1$。

#### 对象 17：`AudioLmGrpoTrainer` 与 `AudioLmGrpoConfig`（`synop-framework::rl`）
- **代码位置**：`crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`。
- **`AudioLmGrpoConfig` 字段**：`train: TrainConfig`、`group_size`（`4`）、`ppo_epochs`（`1`）、`clip_low`（`0.2`）、`clip_high`（`0.2`）、`kl_beta`（`0.04`）、`kl_estimator: KlEstimator`（`K3`）、`advantage_kind: GrpoAdvantageKind`（`StandardGrpo`、`DrGrpo`、`Rloo`）、`text_weight`（`1.0`）、`codebook_weights`（`[1.0, 0.5, 0.25, 0.25]`）、`alignment_penalty_weight`（`0.05`）、`min_frames_per_tok`（`1.0`）、`max_frames_per_tok`（`8.0`）。
- **执行流程（`train_step`）**：为每个提示生成 `group_size` 条 `AudioLmRollout` 采样，通过 `RewardFn`（如 `negative_wer_reward`、UTMOS、说话人相似度）打分，扣除 `alignment_penalty_weight * audio_text_alignment_loss(spans, min, max)`，归一化组内优势（`GrpoGroupNormalizer` 或 `RlooEstimator`），经 `unflatten_audio_log_probs` 拆解多通道对数概率，在 `ppo_epochs` 轮内优化 `rvq_multi_codebook_grpo_loss`，执行裁剪策略更新，可选地通过 `WeightSyncPort` 发布权重，并校验全部指标均为有限值。
- **FFI 暴露**：`synop_rl_audio_lm_grpo_trainer_{new,free,step}`、`synop_rl_audio_text_alignment_loss`、`SynopRlAudioLmGrpoConfig`（`176 B`，`align(8)`）、`SynopAudioLmGrpoTrainerHandle` -> Rust、Python（`synop.rl.AudioLmGrpoTrainer` + `AudioLmGrpoStepRunner`）、TypeScript（`AudioLmGrpoTrainer`）、C99/C++20、C#（`SynOP.Rl.AudioLmGrpoTrainer`）、Java 23。

#### 对象 18：`AudioLmOpdTrainer`、`AudioLmOpdConfig` 与 `AudioLmOpdMode`（`synop-framework::distill`）
- **代码位置**：`crates/synop-framework/src/distill/audio_opd.rs`。
- **`AudioLmOpdMode` 变体**：
  - `SpeechToSpeech` — 完整 Audio LM 教师通过加权 `opd_divergence_loss`（默认 `ReverseKl`）同时监督文本与多码本 RVQ 对数概率。
  - `TextTeacherToAudioStudent` — 跨模态 OPD：由纯文本 LLM 教师为 `text_ids` 评分，同时声学码本通过 `ReverseKl`（`acoustic_anchor_weight = 0.2`）锚定至 `acoustic_ref: Option<Arc<dyn ReferencePolicy>>`（回退至缓存参考或旧策略对数概率），以保持说话人音色身份与声音自然度。
- **FFI 暴露**：`synop_rl_audio_lm_opd_trainer_{new,free,step}`、`SynopRlAudioLmOpdConfig`（`144 B`，`align(8)`）、`SynopAudioLmOpdTrainerHandle` -> Rust、Python（`synop.distill.AudioLmOpdTrainer`）、TypeScript（`AudioLmOpdTrainer`）、C99/C++20、C#、Java 23。

#### 对象 19：`AudioLmDpoTrainer` 与 `AudioLmDpoConfig`（`synop-framework::alignment`）
- **代码位置**：`crates/synop-framework/src/alignment/audio_dpo.rs`。
- **`AudioLmDpoConfig` 字段**：`train: TrainConfig`、`beta`（`0.1`，有限且 `> 0`）、`loss_kind: DpoLossKind`（`Sigmoid`/DPO、IPO、cDPO、SimPO）、`text_weight`（`1.0`）、`codebook_weights`（`[1.0, 0.5, 0.25, 0.25]`）、`length_normalize`（`true`）。
- **执行流程（`train_step`）**：消费 `PreferencePair<AudioLmRollout>`，计算长度归一化通道加权标量对数概率及精确逐 Token 反向传播系数（`weighted_scalar_and_factors`），评估 `dpo_loss`，将梯度分发回文本与 RVQ 通道并执行更新步，同时记录 `audio_lm_dpo/{loss,accuracy,margin}`。
- **FFI 暴露**：`synop_rl_audio_lm_dpo_trainer_{new,free,step}`、`SynopRlAudioLmDpoConfig`（`128 B`，`align(8)`）、`SynopAudioLmDpoTrainerHandle` -> Rust、Python（`synop.alignment.AudioLmDpoTrainer`）、TypeScript（`AudioLmDpoTrainer`）、C99/C++20、C#、Java 23。

---

### 4.4 `SynOP-Serve` 音频生成与实时全双工流式引擎

- **论文引文**：MusicGen ([arXiv:2306.05284](https://arxiv.org/abs/2306.05284))、VALL-E ([arXiv:2301.02111](https://arxiv.org/abs/2301.02111))、F5-TTS ([arXiv:2410.06885](https://arxiv.org/abs/2410.06885))、Stable Audio Open ([arXiv:2407.14358](https://arxiv.org/abs/2407.14358))、AudioLDM 2 ([arXiv:2308.05734](https://arxiv.org/abs/2308.05734))、Vocos ([arXiv:2306.00814](https://arxiv.org/abs/2306.00814))、HiFi-GAN ([arXiv:2010.05646](https://arxiv.org/abs/2010.05646))、Whisper-Streaming LocalAgreement-n ([arXiv:2307.14743](https://arxiv.org/abs/2307.14743))、Qwen2.5-Omni ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215))、Qwen3-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765))。

#### 对象 20：`UniversalAudioGenEngine` 与音频生成原语（`SynOP-Serve/src/modalities/audio_gen.rs`）
- **架构家族（`AudioGenArchFamily`）与 13 模型目录（`AudioGenCatalogEntry`）**：
  - `ArMultiCodebookLm`（8 个模型：`musicgen`、`musicgen_melody`、`bark`、`parler_tts`、`orpheus_tts`、`cosyvoice`、`valle`、`kokoro_ar`）— 全部因果注意力严格经由 `synop_serve::ComposableKvCache` 执行（解锁 Flash/Paged/AttentionSink/TurboQuant 以及批大小 `B=2` CFG）。
  - `FlowAudioDiT`（5 个模型：`stable_audio`、`audioldm2`、`f5_tts`、`kokoro`、`kokoro_flow`）— 1D RoPE + QK-RMSNorm + AdaLN-Zero DiT + 可选零样本声音克隆参考前缀掩码。
- **关键函数与类型**：
  - `apply_delay_pattern(codes, pad_token_id)` 与 `deinterleave_delay_pattern(delayed, num_frames, pad_token_id)` — 精确的 MusicGen/Parler-TTS $K$-码本对角交错延迟模式（$T \leftrightarrow T + K - 1$）。
  - `sway_time_schedule(num_steps, sway_coef)` — 精确的 F5-TTS Sway Sampling ODE 时间调度 $t(u) = \operatorname{clamp}(u + s(\cos(\frac{\pi}{2}u) - 1 + u), 0, 1)$（$s \in [-1, 1]$，保持精确端点 $t_0 = 0, t_N = 1$）。
  - `AudioVocoderKind`（`Conv1dNeuralCodec` HiFi-GAN/EnCodec 转置卷积、`IstftComplexHead` 基于 `istft_ex` 的 Vocos/ISTFTNet、`MelGriffinLim` 基于 `mel_filterbank_ex` + `griffin_lim`）。
  - `AudioGenConfig`、`AudioGenRequest`、`AudioGenOutput`（`to_wav_bytes`）、`AudioGenTelemetry`、`encode_wav_pcm16`、`pcm_to_wav_bytes`、`interleave_channels`、`extract_log_mel_frames`。
- **FFI 暴露**：外部 `SynOP-Serve` Rust 推理服务引擎（在 `INV-5` 约束下与核心 crate 彻底隔离）。

#### 对象 21：`AudioStreamEngine` 与实时全双工原语（`SynOP-Serve/src/modalities/audio_stream.rs`）
- **架构家族（`AudioStreamArchFamily`）与 11 模型目录（`AudioStreamCatalogEntry`）**：
  - `FullDuplexAudioLm`（`moshi`、`moshi_delayed`、`qwen2_5_omni`、`qwen3_omni`）— 基于 `PagedAttentionSink`（`ComposableKvCache`）+ `RecurrentStatePool`（`causal_conv1d_silu` + `gated_deltanet_recurrence`）的时序 + 深度 Transformer。
  - `StreamingConformerRnnt`（`conformer_rnnt`）— 因果 Conformer + 左上下文 `ComposableKvCache` + 流式 RNN-T 预测网络/联合网络。
  - `ChunkedWhisperAsr`（`whisper_streaming`）— 滑动 PCM 窗口 + `log_mel_spectrogram` + Whisper 编码器-解码器 + 精确 `LocalAgreement-2`。
  - `StreamingTtsVocoder`（`kyutai_tts`）— 延迟流增量文本到 RVQ 编解码器 + 因果频谱声码器 + COLA 重叠相加（OLA）。
  - `UnifiedStreamingTdtAsr`（`parakeet_tdt`、`moonshine_v2`、`qwen3_asr`、`firered_asr`）— 组合 L3 `ErgodicSlidingWindowEncoder` + `TdtTransducerHead` + L5 `UnifiedAsrStreamController`。
- **实时原语**：
  - `AudioChunkRingBuffer` — 带溢出计数追踪与有界滑动 `history_window` 的循环 `f32` PCM 缓冲区。
  - `OverlapAddSynthesizer` — 精确的 Hann 恒定重叠相加（COLA）单位分解（`fade_in[i] + fade_out[i] == 1.0`）、起始淡入斜坡，以及语音打断时的无爆音 `fade_out_reset()`。
  - `StreamingVad` 与 `StreamingVadConfig`（`VadState::{Silence, SpeechStart, Speaking, EndpointDetected}`、`VadFrameMetrics`）— 自适应背景噪声基底（`-42 dBFS`、`8 dB` 信噪比余量）、过零率 `[0.003, 0.45]`、STFT Wiener 谱平坦度（`<= 0.62`）、`[80 Hz, 4000 Hz]` 语音频带能量占比（`>= 0.30`）以及挂起延迟端点检测。
  - `LocalAgreementBuffer` — 精确的 Macháček 等人 LocalAgreement-$n$ 最长公共前缀稳定器（`insert_hypothesis`、`flush`、`rollback_to`）。
  - `checkpoint_session` 与 `interrupt_and_rollback -> BargeInRollbackReceipt` — 按流序执行的原子级 CoW 语音打断回滚，同步回退 `ComposableKvCache`、`RecurrentStatePool`、`UnifiedAsrStreamController`、`ErgodicEncoderState` 与 `LocalAgreementBuffer`，同时平滑淡出残余 PCM 尾音，全程零对话重算。
- **FFI 暴露**：外部 `SynOP-Serve` Rust 推理服务引擎（`INV-5` 隔离）。

---

## 5. 第三部分 — 物理 AI、机器人 VLA、实时分块、WAM 与流策略强化学习

### 5.1 FAST — 频域动作序列分词（DCT-II）

- **论文引文**：Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, Sergey Levine (Physical Intelligence / UC Berkeley / Stanford), *"FAST: Efficient Action Tokenization for Vision-Language-Action Models"*, RSS 2025, [arXiv:2501.09747](https://arxiv.org/abs/2501.09747).
- **核心洞见与数学原理**：对高频（50–200 Hz）机器人轨迹进行朴素的逐时间步分箱会产生高度相关的 Token 序列，随着控制频率升高其边际信息量趋近于零，从而严重损害自回归 VLA 的训练效率。FAST 通过**正交 II 型离散余弦变换（DCT-II）**将每个动作视界块 $a_{0:H-1, d}$ 变换至频域，将平滑运动能量集中到低频系数，随后按缩放因子 $s > 0$ 执行量化：
  $$c_k = \alpha_k \sum_{n=0}^{H-1} a_n \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right), \quad \alpha_0 = \sqrt{\frac{1}{H}}, \quad \alpha_{k>0} = \sqrt{\frac{2}{H}}, \quad q_k = \operatorname{round}(s \cdot c_k) \in \mathbb{Z}$$
  解码阶段先反量化得到 $\hat{c}_k = q_k / s$，再应用**正交 III 型逆离散余弦变换（IDCT-III）** $\hat{a}_n = \sum_{k=0}^{H-1} \alpha_k \hat{c}_k \cos\!\left(\frac{\pi k (n + \frac{1}{2})}{H}\right)$，在未量化系数上实现精确可逆重构（$\|\hat{a} - a\|_\infty < 10^{-5}$）。

#### 对象 22：`fast_dct_action_encode`（`synop-compute`）
- **代码位置**：`crates/synop-compute/src/multimodal_frontier_ops.rs`（CPU `cpu_fast_dct_action_encode`，CUDA `cuda_fast_dct_action_encode` / `synop_fast_dct_ii`）。
- **函数签名**：`pub fn fast_dct_action_encode(ctx: &ComputeContext, actions: &DenseTensor, scale: f32) -> ComputeResult<(DenseTensor, DenseTensor)>`。
- **不变量与执行方式**：校验稠密 `F32` `[B, H, A]` 张量，确保各维度非空且 `scale > 0` 为有限值。原生运行于多核 CPU（`f64` 基函数累加）及 CUDA NVRTC（`synop_fast_dct_ii`），返回 `(quantized_tokens_i32: [B, H, A] I32, exact_coeffs_f32: [B, H, A] F32)`，并对 `i32` 取整执行范围钳制。
- **FFI 暴露（全部 7 种语言）**：`synop_fast_dct_action_encode`（`crates/synop-ffi/src/compute/multimodal_frontier.rs`）-> Rust、Python `synop.compute.fast_dct_action_encode`、TypeScript `compute.fastDctActionEncode`、C99/C++20、C# `SynopCompute.FastDctActionEncode`、Java 23 `Compute.fastDctActionEncode`、Go `synop.FastDctActionEncode`。

#### 对象 23：`fast_dct_action_decode`（`synop-compute`）
- **代码位置**：`crates/synop-compute/src/multimodal_frontier_ops.rs`（CPU `cpu_fast_dct_action_decode`，CUDA `cuda_fast_dct_action_decode` / `synop_fast_idct_iii`）。
- **函数签名**：`pub fn fast_dct_action_decode(ctx: &ComputeContext, tokens: &DenseTensor, scale: f32) -> ComputeResult<DenseTensor>`。
- **不变量与执行方式**：接收 `ScalarDType::I32`（量化频谱分箱）或 `ScalarDType::F32`（连续系数；`scale = 1.0` 恢复精确往返）类型的稠密 `[B, H, A]` 张量，在 CPU 或 CUDA 上返回重构后的连续轨迹 `[B, H, A]`（`F32`）。
- **FFI 暴露（全部 7 种语言）**：`synop_fast_dct_action_decode` -> Rust、Python、TypeScript、C99/C++20、C#、Java 23、Go。

---

### 5.2 实时分块（Real-Time Chunking，RTC）前缀修复

- **论文引文**：Physical Intelligence, *"Real-Time Execution of Action Chunking Flow Policies"* (RTC), NeurIPS 2025, [arXiv:2506.07339](https://arxiv.org/abs/2506.07339).
- **核心洞见与数学原理**：异步动作分块执行将第 $k+1$ 块的策略推理与第 $k$ 块的物理执行重叠并行。由于推理期间会流逝 $d$ 个时间步，直接替换动作块会在分块接缝处引入剧烈的加速度不连续（加加速度尖峰）。RTC 将已提交前缀 $0 \le t < L_{\text{pre}}$ 以比特级完全一致的方式冻结保留，并在推理延迟窗口 $L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H)$ 上使用严格递减的归一化指数软掩码平滑过渡：
  $$w_{\text{prev}}(t) = \begin{cases} 1, & 0 \le t < L_{\text{pre}}, \\ \dfrac{e^{-\lambda u_t} - e^{-\lambda}}{1 - e^{-\lambda}}, & u_t = \dfrac{t - L_{\text{pre}} + 1}{W_{\text{trans}} + 1}, \; L_{\text{pre}} \le t < \min(L_{\text{pre}} + d, H), \\ 0, & \text{otherwise}, \end{cases}$$
  从而生成 $a_{\text{out}}[t] = w_{\text{prev}}(t)\, a_{\text{prev}}[t] + (1 - w_{\text{prev}}(t))\, a_{\text{prop}}[t]$。

#### 对象 24：`RtcChunkStitcher`（`synop-nn::looped_diffusion_mobius`）
- **代码位置**：`crates/synop-nn/src/looped_diffusion_mobius.rs`。
- **方法与不变量**：
  - `soft_mask_weights(horizon, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — 校验 `horizon > 0`、`committed_prefix_len <= horizon` 以及有限的 `soft_mask_decay > 0`；当 `1 - exp(-decay) <= 1e-6` 时优雅回退至线性权重 `1.0 - u`。
  - `blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon, action_dim, committed_prefix_len, delay_steps, soft_mask_decay) -> ComputeResult<Vec<f32>>` — 校验精确切片长度 `horizon * action_dim`，拒绝任一分块中的任何非有限值（`NaN`/`Inf`），将 `0..committed_prefix_len` 从 `prev_chunk` **比特级精确拷贝**，对过渡区执行加权混合，并将剩余后缀步从 `proposed_chunk` **比特级精确拷贝**。
  - `build_rtc_training_prefix_mask(horizon, simulated_delay) -> Vec<f32>` — 构造训练时 RTC 二值条件掩码（在冻结前缀 `0..simulated_delay.min(horizon)` 处为 `1.0`，在待预测后缀处为 `0.0`）。
- **FFI 暴露（全部 7 种语言）**：`synop_rtc_blend_prefix_inpaint`（`crates/synop-ffi/src/nn/looped_diffusion.rs`）-> Rust、Python `synop.nn.rtc_blend_prefix_inpaint`、TypeScript `nn.rtcBlendPrefixInpaint`、C99/C++20 `synop::nn::rtc_blend_prefix_inpaint`、C# `NnUtils.RtcBlendPrefixInpaint`、Java 23 `Nn.rtcBlendPrefixInpaint`、Go `synop.RtcBlendPrefixInpaint`。

---

### 5.3 动作条件潜空间世界模型与连续控制输出头

- **论文引文**：
  - Danijar Hafner et al., *"Mastering Diverse Domains through World Models"* (DreamerV3, [arXiv:2301.04104](https://arxiv.org/abs/2301.04104)); Mahmoud Assran et al., *"V-JEPA 2"* ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)).
  - Physical Intelligence, *$\pi_0$* ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164)) & *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)); Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Moo Jin Kim et al., *OpenVLA* ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246)) & *OpenVLA-OFT* ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645)).
- **核心洞见与数学原理**：潜空间世界动作模型（WAM）在紧凑的潜空间中推演 $z_{t+1} = f_\theta(z_t, a_t, c)$（避免像素空间误差累积），而连续 VLA 输出头则将直接 L1/MSE 动作块回归（ACT / OpenVLA-OFT）与从高斯噪声 $a_1 \sim \mathcal{N}(0, I)$ 积分至干净动作 $a_0$ 的 Rectified Flow 速度场 $v_\theta(a_\tau, \tau, c)$（$\pi_0$ / GR00T N1）统一于同一抽象之下。

#### 对象 25：`ActionConditionedDynamics` 与 `ActionConditionedDynamicsConfig`（`synop-nn::world_physical`）
- **代码位置**：`crates/synop-nn/src/world_physical.rs`。
- **字段**：`d_latent`、`d_action`、`d_cond: usize`；`action_in`、`action_out: Linear`（`Linear -> SiLU -> Linear` 动作编码器）；`dit_block: ConditionedDiTBlock`（AdaLN-Zero DiT 转移模块）；`reward_head: Option<Linear>`（位于 `PORT_REWARD = "reward"` 上的池化标量奖励/延续预测头）。
- **方法与 Trait**：`new(ctx, cfg, rng)`、`step_dynamics_with_overlay(ctx, latent: [B, S, D_latent], action: [B, D_action] | [B, H, D_action], extra_cond, encoder_kv, position_ids, prefix, overlay) -> (z_next, Option<reward>)`（自动沿视界维度 `H` 对 3D 动作块进行均值池化）。实现 `Module` 与 `PortModule`（`PORT_LATENT`、`PORT_ACTION` -> `PORT_LATENT`、`PORT_OUTPUT` 以及可选的 `"reward"`）。
- **FFI 暴露**：`synop_nn_action_dynamics_{new,free,step}`（`crates/synop-ffi/src/nn/world_data.rs`，`SynopNnActionDynamicsHandle`）-> Rust、Python（`synop.nn.ActionConditionedDynamics`）、TypeScript、C99/C++20、C#（`ActionConditionedDynamics`）、Java 23。

#### 对象 26：`ContinuousActionHead`、`ActionHeadMode` 与 `ActionSafetyConfig`（`synop-nn::world_physical`）
- **代码位置**：`crates/synop-nn/src/world_physical.rs`。
- **枚举与安全配置**：
  - `ActionHeadMode::{DirectRegression, FlowVelocity}`。
  - `ActionSafetyConfig`：`min_bounds: Vec<f32>`、`max_bounds: Vec<f32>`、`max_delta_per_step: Option<Vec<f32>>`、`enforce_finite: bool`；`symmetric(action_dim, limit, max_delta)`、`validate(action_dim)`、`enforce_on_chunk(ctx, raw_chunk, prev_proprio)` — 强制执行**必检 `GATE-07` `F32`/`F64` 数据类型校验**（拒绝 BF16/FP16/INT8 执行器输出）、即时 `NaN`/`Inf` 拒绝、锚定于 `prev_proprio` 的顺序摆率（slew-rate）钳制，以及硬性逐自由度工作空间边界约束。
- **方法与 Trait**：
  - `forward_action_with_overlay(...)` — 在 `DirectRegression` 模式下输出经安全屏障强制约束的 `[B, H, D_action]`；在 `FlowVelocity` 模式下预测原始速度场 $v_\theta(x_t, t, c)$。
  - `denoise_action_chunk(ctx, scheduler, cond, prev_proprio, num_steps, seed, counter, prefix, overlay)` — 从确定性 Layer 0 `Philox4x32` 高斯噪声出发运行完整的 `num_steps` 步 Rectified Flow / 扩散积分，并在最终动作块上强制应用 `ActionSafetyConfig`。
  - 实现 `Module` 与 `PortModule`（完整支持 `ParamOverlay` LoRA 注入）。
- **FFI 暴露**：`synop_nn_action_head_{new,free,forward}`（`crates/synop-ffi/src/nn/world_data.rs`，`SynopNnActionHeadHandle`）与 Layer 4 `synop_model_action_safety_bounds_{new,free,clamp}`（`crates/synop-ffi/src/model/multimodal.rs`）-> Rust、Python（`synop.nn.ContinuousActionHead`）、TypeScript、C99/C++20、C#、Java 23。

---

### 5.4 异步双系统 S2 VLM <-> S1 高频控制运行时

- **论文引文**：
  - NVIDIA Research, *"GR00T N1: An Open Foundation Model for Generalist Humanoid Robots"*, March 2025, [arXiv:2503.14734](https://arxiv.org/abs/2503.14734).
  - Figure AI, *"Helix: A Vision-Language-Action Model for Generalist Humanoid Control"*, Technical Publication, February 2025.
  - Mustafa Shukor et al. (Hugging Face & Sorbonne Univ.), *"SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics"*, June 2025, [arXiv:2506.01844](https://arxiv.org/abs/2506.01844).
  - Shanghai AI Laboratory, *"Ground Slow, Move Fast: A Dual-System Foundation Model for Generalizable Vision-and-Language Navigation"* (`InternVLA-N1` / DualVLN, [arXiv:2512.08186](https://arxiv.org/abs/2512.08186)) & *"InternVLA-M1: A Spatially Guided Vision-Language-Action Framework for Generalist Robot Policy"* ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778)).
  - Physical Intelligence, *$\pi_{0.5}$* ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054)) + *RTC* ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339)).
- **核心洞见与数学原理**：人形机器人与敏捷移动操作将语义推理（**System 2**：以 2–9 Hz 发布潜空间目标与子任务标签的 VLM/VLN）与反应式视觉运动执行（**System 1**：无需阻塞等待 System 2、以 5–20 ms 节拍运行于 50–200 Hz 的流/扩散策略）彻底解耦。硬实时安全性要求具备严格单调递增的规划纪元（epoch）、实时 RTC 分块拼接、过期规划看门狗阻尼（当 `now_ms - issued_at_ms > max_stale_ms` 时施加 $a_t = \gamma_{\text{damp}} a_{t-1}$）、动作块耗尽（underrun）阻尼、逐拍硬性幅值/摆率钳制，以及瞬时零力矩/零速度紧急停止。

#### 对象 27：`AsyncDualSystemCoordinator`、`ActionSafetySpec`、`RtcChunkConfig` 与 `System2LatentPlan`（`synop-serve`）
- **代码位置**：`crates/synop-serve/src/exec/multimodal_runtime.rs`。
- **结构体**：
  - `ActionSafetySpec`（`action_dim: usize`、`max_abs_action: f32`、`max_delta_per_tick: f32`、`emergency_stop: bool`；`validate()`）。
  - `RtcChunkConfig`（`chunk_horizon`、`committed_prefix_len`、`inference_delay_steps: usize`、`soft_mask_decay: f32`；`validate()`）。
  - `System2LatentPlan`（`epoch: u64`、`issued_at_ms: f64`、`latent_goal: Vec<f32>`、`subtask_tag: String`）。
  - `DualSystemTickOutput`（`action: Vec<f32>`、`active_plan_epoch`、`plan_age_ms`、`stale_plan_fallback`、`emergency_stopped`、`clamped_by_safety`、`chunk_step_idx`、`tick_jitter_ms`）。
  - `DualSystemTelemetry`（`total_ticks`、`system2_plans_published`、`system1_chunks_stitched`、`rtc_prefix_steps_preserved`、`rtc_transition_steps_blended`、`stale_plan_ticks`、`safety_clamp_events`、`emergency_stop_ticks`、`max_tick_jitter_ms`、`mean_tick_jitter_ms`）。
- **方法与实时性保障**：
  - `new(safety, rtc_config, nominal_tick_ms, max_stale_ms)` 与 `with_stale_damping(factor)`（`DEFAULT_STALE_DAMPING = 0.85`）。
  - `publish_system2_plan(plan)` — 强制校验严格递增的 `epoch`、单调非递减的 `issued_at_ms` 以及有限且非空的 `latent_goal`。
  - `submit_system1_chunk(plan_epoch, raw_chunk, now_ms)` — 将新动作块拼接到 `active_chunk` 未执行的尾部：原样保留 `0..committed_prefix_len`，以权重 $w_{\text{old}} = \exp(-\lambda k)$ 混合 `committed_prefix_len..committed_prefix_len + inference_delay_steps`，并依据 `ActionSafetySpec` 对每一步顺序执行安全钳制。
  - `control_tick(now_ms) -> ServeResult<DualSystemTickOutput>` — 拒绝非单调时间戳，度量节拍抖动 `|dt - nominal_tick_ms|`，并按优先级顺序执行四级安全层次：（1）触发 `emergency_stop` 时立即输出零向量，（2）当尚无规划或 `plan_age_ms > max_stale_ms` 时施加乘性速度阻尼（`stale_damping_factor`），（3）当 S1 动作块耗尽时施加欠载阻尼，以及（4）最终调用 `clamp_action_step` 强制保证 `|a_t - a_{t-1}| <= max_delta_per_tick` 与 `|a_t| <= max_abs_action`。
- **FFI 暴露**：Rust 原生 Layer 5 纯推理协调器（`INV-5`）；按会话装配于 `SynOP-Serve::modalities::vla::UniversalVlaEngine` 内部。

---

### 5.5 机器人与流策略强化学习：ReinFlow、Flow Q-Learning（FQL）与动作块 PPO

#### 5.5.1 ReinFlow — 面向流匹配策略的在线强化学习
- **论文引文**：Tonghe Zhang, Chao Yu, Sichang Su, Yu Wang (CMU / Tsinghua / UT Austin), *"ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning"*, NeurIPS 2025, [arXiv:2505.22094](https://arxiv.org/abs/2505.22094).
- **核心洞见与数学原理**：确定性 ODE 流轨迹缺乏可解的动作似然，并且在在线强化学习中容易发生探索坍塌。ReinFlow 在 $K$ 步去噪转移的每一步中注入可学习的有界探索噪声 $\sigma_{k,d} = \exp(\log \sigma_{k,d})$，将流路径转化为具有精确闭式轨迹对数似然与联合微分熵的离散时间高斯马尔可夫链：
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \sum_{d=0}^{D-1} -\frac{1}{2}\!\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right), \quad H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1}\!\left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right)$$
  优化裁剪后的 PPO/GRPO 代理目标 $\mathcal{L} = -\min(r A, \operatorname{clip}(r) A) - c_H H(\pi_\theta) + \beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 可得到关于流均值 $\mu_{k,d}$ 与噪声尺度 $\log\sigma_{k,d}$ 的精确解析梯度：
  $$\frac{\partial \log \pi_\theta}{\partial \mu_{k,d}} = \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \log \pi_\theta}{\partial \log\sigma_{k,d}} = \frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1$$

##### 对象 28：`ReinFlowTrainer`、`ReinFlowConfig`、`reinflow_gaussian_log_prob` 与 `reinflow_step_loss`（`synop-framework::rl`）
- **代码位置**：`crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`。
- **类型**：`ReinFlowConfig`（`clip_low = 0.2`、`clip_high = 0.2`、`entropy_coef = 0.01`、`kl_beta = 0.02`、`kl_estimator = KlEstimator::K3`、`min_log_sigma = -10.0`、`max_log_sigma = 2.0`、`use_dr_grpo = false`）、`ReinFlowTrajectoryInput<'a>`、`ReinFlowStepOutput`、`ReinFlowGroupReport`、`ReinFlowTrainer`。
- **函数与方法**：
  - `reinflow_gaussian_log_prob(mu, log_sigma, next_actions) -> (total_lp, per_step_lps)`。
  - `reinflow_step_loss(mu, log_sigma, next_actions, old_log_prob, advantage, ref_log_prob, cfg) -> ReinFlowStepOutput` — 将 `log_ratio` 钳制至 `[-20, 20]` 以防止指数溢出，计算精确解析梯度 `d_mu` 与 `d_log_sigma`（从 `d_log_sigma` 中减去 `entropy_coef`），并支持 Schulman `K1`/`K2`/`K3` 参考 KL 估计器。
  - `ReinFlowTrainer::{new, with_callback, step_trajectory, step_group, reset_telemetry}` — `step_group` 对共享相同 `group_id` 的轨迹执行 GRPO 或 Dr.GRPO 组内相对归一化，并将单条样本梯度按 $1 / B$ 缩放。
- **不变量**：拒绝超出 `[min_log_sigma, max_log_sigma]`（全局限定在 `[-20.0, 10.0]` 内）的 `log_sigma`，防止 $\sigma \to 0$ 奇异或数值溢出，并校验全部梯度与指标的有限性。
- **FFI 暴露（全部 7 种语言）**：`synop_reinflow_step_loss`（`crates/synop-ffi/src/rl/multimodal_training.rs`），配套定长布局 POD `SynopReinFlowConfig`（`56 B`，`align(8)`）与 `SynopReinFlowResult`（`64 B`，`align(8)`）-> Rust、Python `synop.rl.reinflow_step_loss`、TypeScript `rl.reinflowStepLoss`、C99/C++20 `synop::rl::reinflow_step_loss`、C# `RlOps.ReinFlowStepLoss`、Java 23 `Rl.reinFlowStepLoss`、Go `synop.ReinFlowStepLoss`。

#### 5.5.2 Flow Q-Learning（FQL）— 零 BPTT 离线与在线流强化学习
- **论文引文**：Seohong Park, Qiyang Li, Sergey Levine (UC Berkeley), *"Flow Q-Learning"*, ICML 2025, [arXiv:2502.02538](https://arxiv.org/abs/2502.02538).
- **核心洞见与数学原理**：将 Q 函数梯度直接反向传播穿越 $K$ 步迭代流 ODE 求解器会导致严重的梯度爆炸/消失（BPTT 不稳定性）。FQL 通过三个相互耦合的损失函数将多步流表达能力与单步 RL 优化彻底解耦，实现**零 ODE 反向传播**：
  $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\big\|v_\theta(a_t, s, t) - (a_1 - a_0)\big\|_2^2, \qquad \mathcal{L}_Q = \Big(Q_\psi(s, a) - \big(r + \gamma(1 - d) Q_{\bar{\psi}}(s', a')\big)\Big)^2$$
  $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{1\text{step}}) + \frac{\alpha_{\text{distill}}}{D}\big\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\big\|_2^2$$
  由此导出精确闭式梯度 `d_v_pred`、`d_q_pred` 以及 `d_a_1step = actor_weight * (-d_q_da + alpha_distill * (2 / D) * (a_1step - a_flow_sg))`。

##### 对象 29：`FlowQlearningTrainer`、`FlowQlearningConfig`、`flow_bc_interpolant` 与 `fql_step`（`synop-framework::rl`）
- **代码位置**：`crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`。
- **类型**：`FlowQlearningConfig`（`gamma = 0.99`、`alpha_distill = 10.0`、`bc_weight = 1.0`、`critic_weight = 1.0`、`actor_weight = 1.0`）、`FqlStepInput<'a>`、`FqlStepOutput`、`FqlBatchReport`、`FlowQlearningTrainer`。
- **函数与方法**：
  - `flow_bc_interpolant(a0_noise, a1_data, t) -> FrameworkResult<Vec<f64>>` — 校验 `t in [0, 1]` 并计算线性 Rectified Flow 插值 $(1 - t) a_0 + t a_1$。
  - `fql_step(input, cfg) -> FrameworkResult<FqlStepOutput>` — 计算全部 3 个损失项并返回精确解析梯度 `(d_v_pred, d_q_pred, d_a_1step)`，以及 `td_target`、`td_error`、`distill_mse` 和结构化 `fql/*` 指标。
  - `FlowQlearningTrainer::{new, with_callback, step_fql, step_fql_batch, reset_telemetry}` — 跨批次追踪滑动平均 BC 损失、Critic 损失、Actor 损失、蒸馏 MSE 与 Q 值。
- **FFI 暴露（全部 7 种语言）**：`synop_fql_step`（`crates/synop-ffi/src/rl/multimodal_training.rs`），配套定长布局 POD `SynopFqlConfig`（`40 B`，`align(8)`）与 `SynopFqlResult`（`64 B`，`align(8)`）-> Rust、Python `synop.rl.fql_step`、TypeScript `rl.fqlStep`、C99/C++20 `synop::rl::fql_step`、C# `RlOps.FqlStep`、Java 23 `Rl.fqlStep`、Go `synop.FqlStep`。

#### 5.5.3 带安全钳制与 Dyna/WAM 想象推演的动作块 PPO
- **论文引文**：John Schulman et al., *"Proximal Policy Optimization Algorithms"* ([arXiv:1707.06347](https://arxiv.org/abs/1707.06347)); Tony Z. Zhao et al., *ACT* ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705)); Danijar Hafner et al., *DreamerV3* ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104)).

##### 对象 30：`RoboticsChunkPpoTrainer`、`RoboticsChunkPpoConfig` 与 `clamp_action_chunk_safe`（`synop-framework::rl`）
- **代码位置**：`crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`。
- **`clamp_action_chunk_safe(raw_chunk, horizon, action_dim, low, high, max_delta) -> FrameworkResult<(Vec<f32>, u32)>`**：拒绝任何非有限输入，强制实施关节位置边界 `[low[d], high[d]]` 与相邻步摆率限制 `|a[t,d] - a[t-1,d]| <= max_delta`，并精确统计违规次数用于奖励塑形。
- **`RoboticsChunkPpoConfig` 字段**：`train: TrainConfig`、`rollout_chunks`（`16`）、`ppo_epochs`（`4`）、`gamma`（`0.99`）、`gae_lambda`（`0.95`）、`clip_range`（`0.2`）、`vf_coef`（`0.5`）、`entropy_coef`（`0.005`）、`kl_beta`（`0.05`，预训练 VLA/BC 锚定系数）、`kl_estimator`（`K3`）、`safety_penalty_coef`（`0.1`）、`enforce_safety_bounds`（`true`）、`imagination_horizon`（`0`）、`imagined_loss_weight`（`0.5`）。
- **`RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`**：采集滚动视界（receding-horizon）动作块，当安全钳制修改原始动作时重新评估精确对数概率，对奖励进行塑形（`raw_rew - safety_penalty_coef * violations`），在真实动作块上计算 GAE 并在可选的 Dyna/WAM 合成推演（`ChunkWorldImaginer`）上计算分段 GAE，以归一化权重 $1 / (1 + w_{\text{imag}})$ 混合真实与想象策略梯度，锚定至预训练 BC/VLA 参考对数概率，并通过 `WeightSyncPort` 同步权重。
- **FFI 暴露**：Rust 原生泛型 Layer 6 训练器（基于 `ActionChunkPolicy`、`ActionChunkEnv`、`ChunkWorldImaginer` SPI trait）。

---

### 5.6 `SynOP-Serve` 通用机器人 VLA 推理服务引擎

- **论文引文**：$\pi_0$ ([arXiv:2410.24164](https://arxiv.org/abs/2410.24164))、$\pi_{0.5}$ ([arXiv:2504.16054](https://arxiv.org/abs/2504.16054))、FAST ([arXiv:2501.09747](https://arxiv.org/abs/2501.09747))、RTC ([arXiv:2506.07339](https://arxiv.org/abs/2506.07339))、GR00T N1 ([arXiv:2503.14734](https://arxiv.org/abs/2503.14734))、Helix (Figure AI 2025)、SmolVLA ([arXiv:2506.01844](https://arxiv.org/abs/2506.01844))、InternVLA-N1 ([arXiv:2512.08186](https://arxiv.org/abs/2512.08186))、InternVLA-M1 ([arXiv:2510.13778](https://arxiv.org/abs/2510.13778))、RDT-1B ([arXiv:2410.07864](https://arxiv.org/abs/2410.07864))、CogACT ([arXiv:2411.19650](https://arxiv.org/abs/2411.19650))、OpenVLA ([arXiv:2406.09246](https://arxiv.org/abs/2406.09246))、OpenVLA-OFT ([arXiv:2502.19645](https://arxiv.org/abs/2502.19645))、RT-2 ([arXiv:2307.15818](https://arxiv.org/abs/2307.15818))、Octo ([arXiv:2405.12213](https://arxiv.org/abs/2405.12213))、ACT ([arXiv:2304.13705](https://arxiv.org/abs/2304.13705))。

#### 对象 31：`UniversalVlaEngine` 与机器人 VLA 组件（`SynOP-Serve/src/modalities/vla.rs`）
- **架构家族（`VlaArchFamily`）与 14 模型目录（`VlaCatalogEntry`）**：
  - `FlowMatchingExpert`（11 个模型：`pi0`、`pi0_5`、`pi0_5_fast_rtc`、`gr00t_n1`、`groot_n1_async`、`helix`、`internvla_n1`、`internvla_m1`、`smolvla`、`rdt_1b`、`cogact`）— SigLIP/ViT 多相机图像块编码器（`SiglipVisionEncoder`）+ `ProprioEncoder` + 共享 `UniversalLlmEngine` KV 缓存 VLM 主干 + `FlowActionExpert`（AdaLN-Zero 交叉注意力 Transformer + 基于 `NoiseFlowScheduler` 的 Rectified Flow 欧拉 ODE）。
  - `DiscreteActionToken`（3 个模型：`openvla`、`rt2`、`octo`）— 受 1-bit `GrammarBitmaskFsm`（`synop_serve::compile_action_chunk_fsm`）约束的 VLM，在数学上强制连续发射 `horizon * action_dim` 步合法的 256 分箱离散动作 Token 后紧跟 EOS，再经 `ActionNormStats`（`quantize_bin`、`dequantize_bin`、`dequantize_tokens`、`normalize_continuous_dim`、`unnormalize_chunk`）反量化。
- **闭环实时子系统**：
  - `TemporalEnsembler` — 精确的 ACT/OpenVLA/$\pi_0$ 跨重叠动作块指数时间集成 $w(\text{age}) = e^{-k \cdot \text{age}} / \sum_j e^{-k \cdot \text{age}_j}$，底层由 Layer 4 `ControlWindowSlot` 支撑。
  - `enforce_action_safety` — 四阶段安全屏障：（1）遭遇 NaN/Inf 时立即触发急停回退并保持最后已知安全指令，（2）经由 `ActionConstraintMode::ContinuousSafetyBounds` 施加 Layer 4 `ActionSafetyBounds`，（3）可选的二阶加加速度/加速度限幅（`max_accel_per_step`），以及（4）逐自由度速度限幅（`max_delta_per_step`）。
  - **集成前沿钩子**：`encode_action_chunk_fast_dct`、`decode_action_chunk_fast_dct`、`stitch_rtc_action_chunk`、`build_rtc_training_prefix_mask`、`init_dual_system_coordinator`、`init_default_dual_system_coordinator`（自动为 `helix` 配置 `5.0 ms` / 200 Hz、为 `groot_n1_async` 配置 `8.33 ms` / 120 Hz、为 `pi0_5_fast_rtc` 与 `internvla_n1` 配置 `20.0 ms` / 50 Hz）、`publish_system2_vlm_plan`、`submit_system1_rtc_chunk`、`step_system1_control_tick`、`set_dual_system_emergency_stop`、`dual_system_telemetry`。
  - **WAM / MPC 与在线 RL 钩子**：`propose_action_candidates`（借助 `UniversalLlmEngine::fork_sequence` 实现面向 Best-of-N / MPC 世界模型评分的零重算 CoW KV 分叉）以及 `LiveActionChunkAdapter` 在线策略更新方法（`predict_action_chunk_with_logprob`、`evaluate_action_chunk_logprob`、`update_live_action_adapter`、`apply_action_chunk_grad_step`）。
- **FFI 暴露**：外部 `SynOP-Serve` Rust 推理服务引擎（`INV-5` 隔离）。

---

## 6. 跨语言 FFI 与 POD 完整核验矩阵

SynOP 通过 `crates/synop-ffi`（`libsynop_ffi`，受 `ffi_guard` panic 防火墙、`1032 B` `!needs_drop` TLS `ErrorSlot` 以及 4 层 POD 字节大小断言保护）暴露其 Layer 1、Layer 3、Layer 4 与 Layer 6 的语音/音频及机器人原语。

### 6.1 7 语言直连前沿原语（Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go 1.22+）

| 层级 | Rust 核心对象 | C99 ABI 符号（`libsynop_ffi`） | Python（`synop.*`） | TypeScript（`@synop-rs/synop`） | C# / .NET 8（`SynOP.*`） | Java 23 Panama（`rs.synop.*`） | Go 1.22+（`synop.*`） |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| L1 | `tdt_transducer_forward_loss` | `synop_tdt_transducer_forward_loss` | `compute.tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| L1 | `tdt_greedy_decode` | `synop_tdt_greedy_decode` | `compute.tdt_greedy_decode` | `compute.tdtGreedyDecode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| L1 | `fast_dct_action_encode` | `synop_fast_dct_action_encode` | `compute.fast_dct_action_encode` | `compute.fastDctActionEncode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| L1 | `fast_dct_action_decode` | `synop_fast_dct_action_decode` | `compute.fast_dct_action_decode` | `compute.fastDctActionDecode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| L3 | `RtcChunkStitcher::blend_prefix_inpaint` | `synop_rtc_blend_prefix_inpaint` | `nn.rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| L6 | `negative_wer_reward` | `synop_negative_wer_reward` | `rl.negative_wer_reward` | `rl.negativeWerReward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| L6 | `reinflow_step_loss` | `synop_reinflow_step_loss` | `rl.reinflow_step_loss` | `rl.reinflowStepLoss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| L6 | `fql_step` | `synop_fql_step` | `rl.fql_step` | `rl.fqlStep` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 6.2 核心音频、世界/物理神经网络与训练器 FFI 句柄及定长布局 POD

| 类别 | Rust 核心对象 | C99 ABI 导出符号 | POD / 句柄大小 | 语言覆盖范围 |
| :--- | :--- | :--- | :---: | :--- |
| L1 CTC / RNN-T | `ctc_loss_fwd_bwd`, `rnnt_loss_fwd_bwd` | `synop_compute_ctc_loss_fwd_bwd`, `synop_audio_rnnt_loss_fwd_bwd` | 张量句柄 | Rust, Py, TS, C/C++, C#, Java 23（Go 经由 C99 ABI） |
| L1 音频 DSP | 24 个频谱/DSP 内核（`stft_ex`, `griffin_lim`, `mfcc`, `spec_augment_batch`, ...） | `synop_audio_*`（`synop_c_audio.h`） | `SynopAudioStftConfig`（`20 B`）, `SynopAudioCatalog`（`72 B`） | Rust, Py, TS, C/C++, C#, Java 23（Go 经由 C99 ABI） |
| L3 音频模型与前端 | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer`, `FsqQuantizer`, 10 个前端 | `synop_audio_{conformer_block,rnnt_model,rvq,fsq,...}_*` | 8B 不透明句柄 | Rust, Py, TS, C/C++, C#, Java 23（Go 经由 C99 ABI） |
| L3/L4 物理控制 | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyBounds` | `synop_nn_action_dynamics_*`, `synop_nn_action_head_*`, `synop_model_action_safety_bounds_*` | 8B 不透明句柄 | Rust, Py, TS, C/C++, C#, Java 23（Go 经由 C99 ABI） |
| L6 音频训练器 | `AudioLmGrpoTrainer`, `AudioLmDpoTrainer`, `AudioLmOpdTrainer`, `audio_text_alignment_loss` | `synop_rl_audio_lm_{grpo,dpo,opd}_trainer_*`, `synop_rl_audio_text_alignment_loss` | `176 B` / `128 B` / `144 B` / `32 B` POD | Rust, Py, TS, C/C++, C#, Java 23（Go 经由 C99 ABI） |
| L6 机器人 RL POD | `ReinFlowConfig`/`Result`, `FlowQlearningConfig`/`Result` | `synop_reinflow_step_loss`, `synop_fql_step` | `56 B` / `64 B` / `40 B` / `64 B` POD | 全部 7 种语言 |
| Rust 原生编排器 | `TdtTransducerHead`, `ErgodicSlidingWindowEncoder`, `DelayedStreamsCodecAdapter`, `UnifiedAsrStreamController`, `AsyncDualSystemCoordinator`, `OfflineStreamingConsistencyTrainer`, `RoboticsChunkPpoTrainer`, `SynOP-Serve` 引擎 | Rust crate API（`synop_audio`, `synop_serve`, `synop_framework`, `synop_llm_serve`） | 零开销原生 Rust | Rust（及 `SynOP-Serve` 二进制/服务层） |

---

:::details 验证与架构不变量检查清单
- **分层隔离（`INV-5`）**：`crates/synop-serve/src/exec/multimodal_runtime.rs` 零导入来自 Layer 6（`synop-framework`）的任何符号，且不包含任何训练循环或优化器。
- **执行器数值精度（`GATE-07`）**：`ContinuousActionHead::ActionSafetyConfig::enforce_on_chunk`（`synop-nn`）与 `UniversalVlaEngine::enforce_action_safety`（`SynOP-Serve`）均强制要求 `F32`/`F64` 精度，并在遇到任何非有限（`NaN`/`Inf`）执行器指令时直接拒绝或触发紧急停止。
- **有界流式内存**：`ErgodicSlidingWindowEncoder` 将 `k_ring`/`v_ring` 裁剪并收缩至 `<= window_size * d_model`；`AsrStreamSession` 在 `StreamingLowLatency` 模式下将 `frame_buffer` 上限锁定为 `<= ergodic_window_frames`；`AudioStreamEngine` 将 `PagedAttentionSink` 逐出与原子级 CoW 语音打断回滚配对结合。
- **确定性可复现性**：`griffin_lim`、`spec_augment`、`spec_augment_batch`、`ContinuousActionHead::denoise_action_chunk` 与 `FlowActionExpert::denoise_action_chunk` 的随机性全部严格源自确定性的 `Philox4x32` 或 `SplitMix64` 伪随机数流。
:::
