# 多模态、循环扩散、Intern-S2-Mobius、流式 ASR、视频/世界模型与物理 AI 架构

:::tldr
- **统一六大领域架构** | SynOP 将**图像扩散与流匹配**、**循环扩散（Looped Diffusion）**、**上海人工智能实验室 Intern 系列与 `Intern-S2-Mobius`**、**流式 ASR 与全双工语音**、**视频生成与世界模型**以及**物理 AI / 机器人 VLA 与 WAM** 六大前沿领域统一至同一套严格且模型无关的分层架构基底之上（`L0 HAL` -> `L1 synop-compute` -> `L3 synop-nn / synop-vision / synop-audio` -> `L5 synop-serve` -> `L6 synop-framework` -> 外部 `SynOP-Serve`）。
- **严格分类体系与隔离边界** | Layer 5 中的纯推理运行时严格恪守 `INV-5`（零训练循环、零优化器、零模型家族分支）；Layer 6 将 `distill::`（11 个非 RL 蒸馏/直接奖励训练器）、`rl::`（15 个在线/离线 RL 训练器）、`alignment::`（4 个离线偏好对齐训练器）与 `supervised::`（1 个 SFT 训练器）严格分离，共构成 **31 个实时训练器**。
- **7 语言多语种能力对等** | **15 个新增 C99 FFI 符号**（总计 `1,857` 个）与 **8 个定长布局 POD**（总计 `193` 个）在 **Rust、Python（零 NumPy）、TypeScript（Node-API v9）、C99/C++20、C#/.NET 8、Java 23（Panama FFM）与 Go 1.22+（cgo）** 全部 7 种宿主语言中以零外部依赖的方式暴露计算、循环扩散、RTC 前缀修复、蒸馏与机器人 RL 原语。
:::

---

## 1. 覆盖六大领域的严格 6 层归属图谱

SynOP 不为不同模态重复构建专用管线，而是将全部六大前沿领域解耦为正交、模型无关的底层原语，并交由各自精确对应的无环架构层级负责。具体的模型检查点与推理服务目录（例如 `intern_s2_mobius`、`internvl3_5`、`internvideo3`、`internvla_n1`、`looped_dit`、`loop_mdm`、`parakeet_tdt`、`moonshine_v2`、`wan2_2_moe`、`pi0_5_fast_rtc`、`helix`）均遵循 `INV-5`，严格隔离于核心 crate 之外，托管在独立的 **`SynOP-Serve`** 中。

```mermaid
flowchart TD
    subgraph L0["Layer 0: synop-hal (ZERO_EXT)"]
        H0["StreamL2PinGuard &amp; L2AccessPolicyWindow<br/>面向共享 FFN / 循环核心的 CUDA 持久 L2 驻留锁定"]:::copper
    end

    subgraph L1["Layer 1: synop-compute (CPU + CUDA NVRTC, ZERO_EXT)"]
        C1["radial_spatiotemporal_attn &amp;<br/>svg2_semantic_block_sparse_attn"]:::teal
        C2["sage_smooth_quant_attn<br/>通道平滑 INT8 注意力"]:::teal
        C3["tdt_transducer_forward_loss &amp;<br/>tdt_greedy_decode (Token + 时长)"]:::teal
        C4["fast_dct_action_encode &amp;<br/>fast_dct_action_decode (FAST DCT-II)"]:::teal
    end

    subgraph L3["Layer 3: synop-nn / synop-vision / synop-audio"]
        N1["扩散与循环核心 (synop-nn)<br/>FlowMapConditioner · LoopedDiTBlock · DualLoopStateCarry<br/>TaylorSeerForecaster · LatentCycleShiftSchedule"]:::teal
        N2["Intern-S2-Mobius 与路由器 (synop-nn / synop-vision)<br/>SharedMemoryFfnPool · MobiusBackwardResidual · MobiusDecoupledBlock<br/>VisualResolutionRouter (ViR) · HierarchicalVideoCompressor (HiCo)"]:::teal
        N3["流式语音与物理 AI (synop-audio / synop-nn / synop-vision)<br/>TdtTransducerHead · ErgodicSlidingWindowEncoder · DelayedStreamsCodecAdapter<br/>RtcChunkStitcher · Vjepa3dPredictorBlock"]:::teal
    end

    subgraph L5["Layer 5: synop-serve (纯推理, INV-5: 零框架依赖)"]
        S1["扩散与视觉运行时<br/>DiffusionStepCacheRuntime (TeaCache + TaylorSeer)<br/>DecoupledVisionPrefillPipeline (DvD)"]:::copper
        S2["视频与音频流式运行时<br/>RollingVideoKvCache · FramePackContextCompressor<br/>UnifiedAsrStreamController · AsrStreamSession"]:::copper
        S3["物理 AI 控制运行时<br/>AsyncDualSystemCoordinator (S2 VLM + S1 200Hz RTC)<br/>ActionSafetySpec &amp; CoW 安全边界"]:::copper
    end

    subgraph L6["Layer 6: synop-framework (31 个实时训练器, 严格分类)"]
        F1["distill:: (11 个非 RL)<br/>MeanFlowTrainer · ShortcutScfmTrainer · CausVidWorldDistillTrainer<br/>OfflineStreamingConsistencyTrainer · DepthDistillation · SelfForcing"]:::slate
        F2["rl:: (15 个纯 RL)<br/>FlowGrpoTrainer (+ GrpoGuardConfig) · AudioLmGrpo (+ -WER)<br/>CascadeRlOrchestrator · ReinFlowTrainer · FlowQlearningTrainer (FQL)"]:::slate
        F3["alignment:: (4) &amp; supervised:: (1)<br/>DpoTrainer · DiffusionDpo · AudioLmDpo · RewardTrainer · SftTrainer"]:::slate
    end

    subgraph EXT["外部: SynOP-Serve (模型目录, INV-5 隔离)"]
        E1["图像 / 循环 / 视频生成<br/>FLUX · Looped-DiT · LoopMDM · Wan2.2 · FramePack"]:::warn
        E2["Intern 与语音 / VLA 目录<br/>Intern-S2-Mobius · InternVL3.5 · Parakeet-TDT · Moonshine v2<br/>pi0.5-FAST-RTC · GR00T N1 · Helix · InternVLA-N1 · V-JEPA 2-AC"]:::warn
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
    F1 -.->|"WeightHotSwap (单向)"| E1
    F2 -.->|"WeightHotSwap (单向)"| E2
```

---

## 2. 分领域技术架构

### 2.1 领域 1 — 图像扩散与流匹配（Flow Matching）

SynOP 将流映射条件化、推理特征外推预测、量化注意力、少步流蒸馏（`distill::`）以及方差调节在线强化学习（`rl::`）清晰拆分至 Layer 1、3、5 与 6：

- **通道平滑量化注意力（L1 `synop-compute::sage_smooth_quant_attn`）**：在分块 INT8 量化（`block_size`，默认 `16`）前先减去逐通道键均值 $\bar{K}_c$，再精确重缩放 $Q K^\top$ 点积；即使存在 $\pm 500$ 量级的通道离群值，也能保持 Softmax 平移不变性，同时确保 CPU 与 CUDA NVRTC 执行路径语义完全一致。
- **统一流映射条件化与特征预测（L3 `synop-nn`）**：
  - `TransportFormulation` 统一封装 `RectifiedFlow`、`MeanFlow { r_t_ratio }`、`ShortcutFlow { step_size_d }`、`DiffusionForcing { per_frame_t }` 与 `FlowSdeExploration { sigma_scale }`。
  - `FlowMapConditioner` 通过正弦傅里叶嵌入与经校验的条件通道，将主时间步 $t$ 与次级区间端点 $r$（MeanFlow）或步长 $d$（Shortcut/SCFM）成对编码。
  - `TaylorSeerForecaster` 实现 `FeatureCacheForecaster`，在两次完整 DiT 前向评估之间，通过有限差分 $k$ 阶泰勒多项式外推去噪步隐激活。
- **跳步缓存推理运行时（L5 `synop-serve::DiffusionStepCacheRuntime`）**：在 `INV-5` 约束下，将 `DiffusionCachePolicy`（TeaCache 相对 L1 嵌入漂移门控 + TaylorSeer 有限差分外推）与无锁 `DiffusionCacheTelemetry` 组合为纯推理运行时。
- **单步与少步速度场蒸馏（L6 `synop-framework::distill`）**：
  - **`MeanFlowTrainer`（`mean_flow_step`、`MeanFlowConfig`）**：依据 MeanFlow JVP 恒等式学习区间 $[r, t]$ 上的平均速度 $u_\theta(z_t, r, t)$：
    $$u_{\text{target}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad \mathcal{L}_{\text{MF}} = \frac{\|u_\theta - u_{\text{target}}\|_2^2}{\big(\|u_\theta - u_{\text{target}}\|_2^2 + c\big)^{p}}$$
    支持可选的 `jvp_clip_norm` 稳定化裁剪，并返回精确解析梯度 `d_u_pred`。
  - **`ShortcutScfmTrainer`（`shortcut_scfm_step`、`ShortcutScfmConfig`）**：针对双倍步长 $2d$ 施加两步自洽约束 $s_{\text{target}} = \frac{1}{2}(s_1 + s_2)$（`sc_weight = 1.0`），并可选结合基础流匹配锚定（`fm_weight = 0.25`）与累积轨迹一致性损失（`cumulative_weight = 0.1`）。
- **方差调节流式 RL（L6 `synop-framework::rl::GrpoGuardConfig`）**：通过 `grpo_guard_regulated_ratio` 扩展 `FlowGrpoTrainer`，在非对称裁剪（`eps_low = 0.2`、`eps_high = 0.28`）之前，将每个时间步跨组的对数比率方差归一化至 `target_std`（`0.2`），从而防止高噪声时间步比率弥散引发的奖励作弊（reward hacking）。

### 2.2 领域 2 — 循环扩散（`Looped-DiT` · `LoopMDM` · `dLoop` · 潜在循环移位）

循环扩散沿两个正交轴反复迭代共享核心：外部去噪时间步 $t$ 与内部深度循环 $k$。SynOP 将这些原语直接与 Layer 0 L2 驻留锁定及 Layer 5 的 `CrossLoop` / `CDB` / `LoopFold` 运行时深度集成：

- **`LoopedDiTBlock`（`synop-nn`）**：每个去噪步重复执行权重绑定的 DiT 核心 $K$ 次，支持 `zero_init_adaln`、按循环索引的 AdaLN 条件化（`adaln_rmsnorm`）、防止跨循环特征坍缩的自调制注意力，以及中间循环深度监督钩子（`forward_looped`、`forward_looped_with_overlay`）。
- **`DualLoopStateCarry`（`synop-nn`）**：为掩码与连续循环扩散（`LoopMDM`、`dLoop`、*Don't Restart the Loop*）实现双轴循环状态持久化——同时保留跨外部去噪步 $t \to t - 1$ 的**横向延续（horizontal carry）**与跨内部深度迭代 $k \to k + 1$ 的**纵向延续（vertical carry）**，避免在循环接缝处重置隐状态。
- **`LatentCycleShiftSchedule` 与 `latent_cycle_shift_frames`（`synop-nn`）**：在去噪步之间对 4D `[B, F, S, D]` 视频潜在 Token 张量施加确定性时间循环移位（`shift_offset = step_idx * stride % num_frames`）与精确逆移位，零额外训练参数即可生成无缝首尾衔接的循环视频。
- **块内因果循环推测**：将 `DFlashBlockDiffusionDrafter` 与 `DLoopSpeculativeDrafter<D>` 组合，实现置信度门控的多阶段并行草稿生成（参见[循环模型与 DLoop 加速](looped-models-and-dloop-acceleration.md)）。

### 2.3 领域 3 — 上海人工智能实验室 Intern 系列与 `Intern-S2-Mobius`

SynOP 在 Layer 0、3、5 与 6 中实现了 Intern 生态的模型无关基础组件——涵盖 `Intern-S2-Mobius`（`Mobius-v0`）的知识/推理双解耦架构、`InternVL3.5` 动态视觉路由/解耦部署/Cascade RL，以及 `InternVideo` 分层视频压缩：

- **解耦知识与推理（`Intern-S2-Mobius` / `Mobius-v0`，L3 `synop-nn` + L0/L5 L2 驻留锁定）**：
  - **`SharedMemoryFfnPool`**：集中式全局共享 FFN 记忆池，供循环推理步反复查询，而非为每层复制静态 FFN 权重。直接配合 Layer 0 `StreamL2PinGuard` 与 Layer 5 `LoopedL2ResidencyPlanner`，将活跃的共享 FFN 权重块持久锁定在 GPU L2 缓存中。
  - **`MobiusBackwardResidual`**：间接反向残差连接，使深层推理轮次能够回溯关注浅层表征，同时让浅层得以访问全局共享上下文。
  - **`MobiusDecoupledBlock` 与 `MobiusAttentionReasoner`**：协调多个轻量级自注意力推理器，在反复查询 `SharedMemoryFfnPool` 的过程中传递隐状态，并返回结构化的 `MobiusReasoningOutput`。
- **动态视觉 Token 路由与视频压缩（L3 `synop-vision`）**：
  - **`VisualResolutionRouter`（ViR，`InternVL3.5`）**：对每个图像块（patch）的视觉复杂度进行打分，将简单图块路由至压缩 Token 预算，将复杂图块路由至高分辨率通道（`VisualRoutingOutput`）。
  - **`HierarchicalVideoCompressor`（HiCo，`InternVideo 2.5 / 3`）**：跨时间关键帧（`new_with_keyframe_stride`）对长时程视频特征序列执行分层压缩，并汇报 `HiCoCompressionStats`。
- **视觉-语言解耦部署（L5 `synop-serve::DecoupledVisionPrefillPipeline`，DvD）**：将异步视觉编码（`VisionEncodeTicket`）与 LLM 文本预填充/解码队列解耦，并配备无锁 `DvDTelemetry`，将 SynOP 的分离式服务模型平滑扩展至多模态输入。
- **级联强化学习（Cascade RL，`InternVL3.5`，L6 `synop-framework::rl::CascadeRlOrchestrator`）**：在统一的 `CascadeKlHandoff` KL 预算（`total_kl_budget = 1.0`、`offline_kl_budget_fraction = 0.4`、`CascadeTransitionPolicy::{MinSteps, TargetMargin, Either, Both}`）下，将**阶段 1 离线偏好对齐（`alignment::` MPO/DPO）**串行衔接至**阶段 2 在线 RL（`rl::` GRPO）**，在不模糊模块边界的前提下优雅桥接 `alignment::` 与 `rl::`。

### 2.4 领域 4 — 语音识别（ASR）与全双工流式音频

SynOP 统一了时长感知转导器、有界显存流式编码器、全双工延迟编解码流、离线-流式一致性蒸馏与基于 WER 的语音强化学习：

- **Token 与时长联合转导器（L1 `synop-compute` + L3 `synop-audio`）**：
  - `tdt_transducer_forward_loss`：精确的对数半环前向-后向格点损失，联合对任意整数跳帧集合（例如 `durations = [0, 1, 2, 4]`）上的 Token logits `[B, T, U+1, V]` 与跳帧时长 logits `[B, T, U+1, D]` 进行打分，在 CPU 与 CUDA NVRTC 上原生跳过冗余声学帧。
  - `tdt_greedy_decode`：确定性跳帧贪心解码器，返回 `(tokens, timestamps, frames_skipped)`，并内置零时长发射上限保护（`max_symbols_per_step`）。
  - `TdtTransducerHead`（`synop-audio`）：有状态的联合编码器-预测器-时长头，原生支持流式话语解码（`greedy_decode_with_pred_state`）。
- **有界显存流式编码与全双工编解码器（L3 `synop-audio` + L5 `synop-serve`）**：
  - `ErgodicSlidingWindowEncoder`（`Moonshine v2` 模式）：以滑动窗口 1D-RoPE 自注意力与有界 `ErgodicEncoderState` 替代 $O(T^2)$ 全话语编码器注意力，实现常数显存的流式分块编码（`forward_streaming_chunk`）。
  - `DelayedStreamsCodecAdapter`（`Moshi` / `Kyutai STT` 模式）：通过可配置的 `text_delay_frames` 与 `acoustic_delay` 对齐多码本声学帧与文本 Token（`AlignedDuplexStreams`、`pack_joint_frame_tokens`）。
  - `UnifiedAsrStreamController` 与 `AsrStreamSession`（`synop-serve`）：使单个检查点可在 `AsrExecutionMode` 离线模式与流式分块模式间无缝切换，统一管理 `AsrVadState`、`TdtEmittedToken` 流式输出以及写时复制（CoW）打断回滚。
- **流式一致性蒸馏与语音强化学习（L6 `synop-framework`）**：
  - `distill::OfflineStreamingConsistencyTrainer`（`AsrConsistencyConfig`，默认 `streaming_chunk_ms = 160.0`、`temperature = 2.0`、`ForwardKl`）：将全上下文离线声学-文本分布蒸馏至低延迟因果流式分块模型（`asr_consistency_frame_step`、`asr_consistency_sequence_step`）。
  - `rl::negative_wer_reward`：精确的动态规划 Levenshtein 词编辑距离计算，为 `AudioLmGrpoTrainer` 返回 $-\text{WER} \in (-\infty, 0.0]$ 奖励信号。

### 2.5 领域 5 — 视频生成与交互式世界模型

长时程视频生成与交互式世界仿真需要亚二次方时空注意力、常数预算滚动上下文压缩以及无曝光偏差（exposure-bias-free）的因果蒸馏：

- **亚二次方时空注意力（L1 `synop-compute`）**：
  - `radial_spatiotemporal_attn`（`Radial Attention` 模式）：在 `(frames, spatial_tokens, base_band_width)` 上施加静态分层 $O(n \log n)$ 时空能量衰减带状掩码，支持可选的 `causal_temporal` 约束（严格杜绝未来帧泄漏），并返回 `(output, active_density)`。
  - `svg2_semantic_block_sparse_attn`（`Sparse VideoGen 2` 模式）：运行确定性 $k$-means 聚类（`num_clusters`、`kmeans_iters`），仅对语义最相关的前 $K$ 个键/值簇（`top_k_clusters`）重排并计算注意力，返回 `(output, active_density)`，且当 `top_k_clusters == num_clusters` 时严格退化为稠密 SDPA。
- **常数预算滚动视频 KV 与帧打包压缩（L5 `synop-serve`）**：
  - `FramePackContextCompressor`（`FramePackConfig`）：沿几何重要性金字塔（`tokens_at_level`）压缩历史视频帧，使总上下文 Token 数与视频时长无关、恒为 $O(1)$（`pack_middle_frames`）。
  - `RollingVideoKvCache`：追踪逐帧噪声水平（经由 `update_frame_noise` 支持 `Diffusion Forcing`），管理 `VideoFrameSlot` 窗口，支持面向交互式回退的原子操作 `rewind_to_frame(frame_idx)`，并暴露 `RollingVideoContextStats`。
- **因果世界模型蒸馏（L6 `synop-framework::distill::CausVidWorldDistillTrainer`）**：结合分数匹配（`score_matching_weight = 1.0`）、DMD 分布匹配（`dmd_weight = 0.5`、`normalize_dmd = true`）与 `ActionGuidanceScores`（`action_guidance_weight = 0.25`）及时间衰减权重 `frame_weight_decay`，将双向视频 DiT 蒸馏为动作条件化的因果世界模型（`causvid_world_distill_step`）。

### 2.6 领域 6 — 物理 AI、机器人 VLA 与世界动作模型（WAM）

实时机器人控制需要桥接慢速多模态语义规划（7–9 Hz 的 System 2 VLM）与高频连续运动执行（50–200 Hz 的 System 1 流/扩散策略），同时严格施加确定性动作安全边界：

- **高频连续动作编解码器（L1 `synop-compute::fast_dct_action_encode` / `decode`）**：实现 $\pi_0$-FAST 正交 DCT-II 动作分词器——将连续的 `[..., horizon, action_dim]` 运动动作块变换为缩放量化的 `I32` 频谱 Token（`fast_dct_action_encode(actions, scale)`），并通过逆 DCT-III 重建平滑连续的电机轨迹（`fast_dct_action_decode(tokens, scale)`）。
- **实时分块（RTC）前缀修复（L3 `synop-nn::RtcChunkStitcher` 与 `rtc_blend_prefix_inpaint`）**：在推理延迟 `delay_steps` 期间冻结长度为 `committed_prefix_len` 的已提交动作前缀，随后以指数软掩码（`soft_mask_decay`）在剩余时间域上平滑融合新提议的动作块，消除分块边界处的加加速度（jerk）跳变。
- **3D-RoPE 隐空间世界预测器（L3 `synop-vision::Vjepa3dPredictorBlock`）**：以连续动作为条件预测未来 3D 时空隐表征（`forward_predict`、`rollout_latent_plan`），并为图像目标 MPC 轨迹打分（`mpc_goal_l1_energy`）。
- **异步双系统控制运行时（L5 `synop-serve::AsyncDualSystemCoordinator`）**：协调慢速 System 2 隐规划发布（`System2LatentPlan`，含过期截止时间检查）、高频 System 1 RTC 前缀修复（`RtcChunkConfig`）以及 `GATE-07` `F32` CoW 安全边界（`ActionSafetySpec`：关节限位 + 相邻步摆率限幅 + NaN 急停），将 `GR00T N1`、`Helix`、`SmolVLA`、`InternVLA-N1 (DualVLN)` 与 `pi0.5 + RTC` 统一至单一 `INV-5` 运行时。
- **在线与离线流策略 RL（L6 `synop-framework::rl`）**：
  - **`ReinFlowTrainer`（`reinflow_step_loss`、`ReinFlowConfig`）**：沿流去噪轨迹注入可学习的有界高斯探索噪声（$\log\sigma \in [\text{min\_log\_sigma}, \text{max\_log\_sigma}]$），计算裁剪后的 PPO/GRPO 代理损失、熵奖励、K3 KL 正则化项以及精确解析梯度 `(d_mu, d_log_sigma)`。
  - **`FlowQlearningTrainer`（FQL，`fql_step`、`FlowQlearningConfig`）**：通过三项联合更新彻底消除跨多步流 ODE 反向传播（BPTT）的不稳定性：
    $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2, \quad \mathcal{L}_Q = \big(Q_\phi - (r + \gamma(1-d)Q_{\text{targ}})\big)^2, \quad \mathcal{L}_{\pi_1} = -Q(s, a_{1\text{step}}) + \frac{\alpha}{D}\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2$$
    无需展开任何 ODE 步即可返回精确梯度 `d_v_pred`、`d_q_pred` 与 `d_a_1step`。

---

## 3. 异步双系统 S2 VLM <-> S1 200 Hz RTC 执行协议

下图展示了 Layer 5 `AsyncDualSystemCoordinator`、Layer 3 `RtcChunkStitcher`、Layer 1 `fast_dct_action_decode` 与 `ActionSafetySpec` 如何将非阻塞的 7–9 Hz VLM 隐规划与确定性 200 Hz 电机控制节拍协同起来：

```mermaid
sequenceDiagram
    autonumber
    participant Cam as 传感器与状态
    participant S2 as System 2 VLM (7-9 Hz)
    participant Coord as AsyncDualSystemCoordinator
    participant S1 as System 1 策略 (200 Hz)
    participant RTC as RtcChunkStitcher + 安全边界
    participant Motor as 机器人执行器

    Cam->>S2: RGB-D 帧 + 任务指令
    S2-->>Coord: 发布 System2LatentPlan (轮次 e, 过期预算)
    Note over Coord,S1: S1 以 200 Hz 异步运行，不阻塞等待 S2
    Cam->>S1: 节拍 t 处的本体感知状态
    Coord->>S1: 读取最新未过期的 System2LatentPlan (CoW 快照)
    S1-->>RTC: 提议动作块 (或经由 fast_dct_action_decode 解码)
    RTC->>RTC: 冻结已提交前缀 (延迟 d) + 软掩码前缀修复融合
    RTC->>RTC: ActionSafetySpec 限幅 (关节限位 + 最大摆率变化量 + 有限值守卫)
    RTC-->>Motor: 安全 5 ms 电机控制指令 + DualSystemTelemetry
    Note over Coord,Motor: 若 S2 规划超过 max_stale_ms 或出现 NaN，立即触发有界保持/急停
```

---

## 4. 完整 15 符号多语言 API 参考与 8 个定长布局 C99 POD

每一项新增的跨领域原语均通过 `crates/synop-ffi`（`libsynop_ffi`，**1,857** 个 C99 符号、**193** 个定长布局 POD）导出，并在全部 7 种宿主语言中保持零外部运行时依赖。

### 4.1 15 个导出的多语言符号（全部 7 种宿主语言）

| # | 领域 / 层级 | Rust 与 Python（`synop.*`） | TypeScript（`@synop-rs/synop`） | C99 ABI（`synop_c_*.h`）与 C++20 | C# / .NET 8（`SynOP.*`） | Java 23 Panama FFM（`rs.synop.*`） | Go 1.22+ cgo（`synop.*`） |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 视频 / L1 | `radial_spatiotemporal_attn` | `compute.radialSpatiotemporalAttn` | `synop_radial_spatiotemporal_attn` | `SynopCompute.RadialSpatiotemporalAttn` | `Compute.radialSpatiotemporalAttn` | `synop.RadialSpatiotemporalAttn` |
| 2 | 视频 / L1 | `svg2_semantic_block_sparse_attn` | `compute.svg2SemanticBlockSparseAttn` | `synop_svg2_semantic_block_sparse_attn` | `SynopCompute.Svg2SemanticBlockSparseAttn` | `Compute.svg2SemanticBlockSparseAttn` | `synop.Svg2SemanticBlockSparseAttn` |
| 3 | 扩散 / L1 | `sage_smooth_quant_attn` | `compute.sageSmoothQuantAttn` | `synop_sage_smooth_quant_attn` | `SynopCompute.SageSmoothQuantAttn` | `Compute.sageSmoothQuantAttn` | `synop.SageSmoothQuantAttn` |
| 4 | ASR / L1 | `tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `synop_tdt_transducer_forward_loss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| 5 | ASR / L1 | `tdt_greedy_decode` | `compute.tdtGreedyDecode` | `synop_tdt_greedy_decode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| 6 | 机器人 / L1 | `fast_dct_action_encode` | `compute.fastDctActionEncode` | `synop_fast_dct_action_encode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| 7 | 机器人 / L1 | `fast_dct_action_decode` | `compute.fastDctActionDecode` | `synop_fast_dct_action_decode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| 8 | 机器人 / L3 | `rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `synop_rtc_blend_prefix_inpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| 9 | 循环视频 / L3 | `latent_cycle_shift_frames` | `nn.latentCycleShiftFrames` | `synop_latent_cycle_shift_frames` | `NnUtils.LatentCycleShiftFrames` | `Nn.latentCycleShiftFrames` | `synop.LatentCycleShiftFrames` |
| 10 | 蒸馏 / L6 | `mean_flow_step` | `framework.meanFlowStep` | `synop_mean_flow_step` | `RlOps.MeanFlowStep` | `Rl.meanFlowStep` | `synop.MeanFlowStep` |
| 11 | 蒸馏 / L6 | `shortcut_scfm_step` | `framework.shortcutScfmStep` | `synop_shortcut_scfm_step` | `RlOps.ShortcutScfmStep` | `Rl.shortcutScfmStep` | `synop.ShortcutScfmStep` |
| 12 | 扩散 RL / L6 | `grpo_guard_regulated_ratio` | `rl.grpoGuardRegulatedRatio` | `synop_grpo_guard_regulated_ratio` | `RlOps.GrpoGuardRegulatedRatio` | `Rl.grpoGuardRegulatedRatio` | `synop.GrpoGuardRegulatedRatio` |
| 13 | 音频 RL / L6 | `negative_wer_reward` | `rl.negativeWerReward` | `synop_negative_wer_reward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| 14 | 机器人 RL / L6 | `reinflow_step_loss` | `rl.reinflowStepLoss` | `synop_reinflow_step_loss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| 15 | 机器人 RL / L6 | `fql_step` | `rl.fqlStep` | `synop_fql_step` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 4.2 8 个新增定长布局 C99 ABI POD（`synop_c_rl.h`）

| POD 结构体 | 锁定尺寸 | 关键字段 |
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

## 5. 全部 7 种宿主语言的多语言使用示例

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

@tab [py] Python（零 NumPy）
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

完整可运行的零 NumPy 示例脚本：[`examples/python/multimodal_6domains_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/multimodal_6domains_quickstart.py)。

@tab [ts] TypeScript（Node-API v9）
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

@tab [java] Java 23（Panama FFM）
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

@tab [go] Go 1.22+（cgo）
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

**相关指南**：[04 — 模型与高吞吐推理服务](../guides/04-models-and-serving.md) · [05 — 通用强化学习与后训练](../guides/05-universal-rl-and-post-training.md) · [08 — 多语言互操作与游戏/移动端引擎](../guides/08-polyglot-interop-and-engines.md) · [循环模型与 DLoop 加速](looped-models-and-dloop-acceleration.md) · [校准 System-1 决策与 RLCD](calibrated-decisions-and-rlcd.md)
