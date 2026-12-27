# 研究论文与实现对象百科全书 — 第 3 卷：图像扩散、流匹配、视频生成、视觉/3D 与交互式世界模型

:::tldr
- **范围与代码锚定** | 第 3 卷将 **65 篇同行评审及 arXiv 研究论文**——涵盖**图像扩散与流匹配**、**少步流/一致性蒸馏与步级缓存**、**扩散偏好对齐与在线强化学习**、**时空视频扩散与稀疏/量化注意力**、**自回归因果视频与上下文压缩打包**、**多模态视觉-语言效率优化**、**交互式世界模型**以及**视觉主干网络与 3D 神经渲染**——直接映射至跨越 SynOP Layer 1、3、5、6 及外部 `SynOP-Serve` 中经验证的 Rust `struct`、`enum`、`trait` 与 `fn` 实现。
- **严格分层隔离（`INV-5`）** | 数学计算内核位于 Layer 1（`synop-compute`），可微架构原语位于 Layer 3（`synop-nn`、`synop-vision`、`synop-3d`），零训练依赖的纯推理运行时位于 Layer 5（`synop-serve`），严格分区的训练器（`distill::`、`alignment::`、`rl::`）位于 Layer 6（`synop-framework`），具体模型推理服务目录则位于独立的 `SynOP-Serve` 中。
- **逐对象精确映射** | 每个已实现符号均记录其精确的 crate/模块路径、逐字标识符、配置不变量、数学公式，以及在训练（Training）与推理服务（Serving）生命周期中的职责角色。
:::

---

## 架构映射图：从研究论文到 SynOP L1 / L3 / L5 / L6 / 推理服务对象

```mermaid
flowchart TD
    subgraph PAPERS["研究文献基础"]
        P1["Flow Matching / Rectified Flow / DDPM / DDIM / EDM / DPM-Solver++"]
        P2["MeanFlow / Shortcut / SCFM / sCM (TrigFlow) / DMD & DMD2"]
        P3["TeaCache / TaylorSeer / Radial Attn / SVG2 / SageAttention2"]
        P4["ReFL / DRaFT / Diffusion-DPO / DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard"]
        P5["DiT / SD3 MMDiT / Wan 2.1-2.2 / Mobius Shift / Diffusion Forcing / CausVid / Self-Forcing / FramePack"]
        P6["InternVL3.5 (ViR, DvD, Cascade RL) / InternVideo2.5 (HiCo)"]
        P7["V-JEPA 2-AC / DreamerV3 / Cosmos / DIAMOND / Genie / IRIS"]
        P8["ResNet / ViT / Swin / ConvNeXt / Deformable DETR / FPN / SENet / 3DGS / NeRF / Instant-NGP / PointNet++"]
    end

    subgraph L1["Layer 1：synop-compute（CPU + CUDA NVRTC 内核）"]
        C1["radial_spatiotemporal_attn / svg2_semantic_block_sparse_attn / sage_smooth_quant_attn"]
        C2["roi_align_2d / grid_sample_2d / giou_loss_boxes / nms_2d / window_partition_2d"]
        C3["gaussian_3d_project_splats / gaussian_splat_rasterize_fwd / hash_grid_encode_fwd / nerf_volume_render_fwd"]
    end

    subgraph L3["Layer 3：synop-nn / synop-vision / synop-3d（可微模块）"]
        N1["NoiseFlowScheduler / TransportFormulation / FlowMapConditioner / SinusoidalTimestepEmbed / cfg_combine"]
        N2["ConditionedDiTBlock / MMDiTBlock / LoopedDiTBlock / DualLoopStateCarry / LatentCycleShiftSchedule"]
        N3["CausalConv3d / ConvTranspose3d / PatchEmbed3d / Unpatchify3d / TaylorSeerForecaster"]
        N4["VisualResolutionRouter / HierarchicalVideoCompressor / Vjepa3dPredictorBlock / ActionConditionedDynamics"]
        N5["ResidualBlock / VitVisionBlock / SwinTransformerBlock / ConvNeXtBlock / MultiScaleDeformableAttention / FeaturePyramidNetwork"]
        N6["GaussianSplat3dScene / InstantNgpNerfModel / PointNet2SetAbstraction"]
    end

    subgraph L5["Layer 5：synop-serve（纯推理运行时，INV-5）"]
        S1["DiffusionStepCacheRuntime (TeaCache + TaylorSeer)"]
        S2["RollingVideoKvCache / FramePackContextCompressor"]
        S3["DecoupledVisionPrefillPipeline (DvD)"]
    end

    subgraph L6["Layer 6：synop-framework（蒸馏、对齐与 RL 训练器）"]
        F1["distill:: MeanFlowTrainer / ShortcutScfmTrainer / ScmTrainer / DmdTrainer / CausVidWorldDistillTrainer / SelfForcingVideoTrainer / ReflTrainer"]
        F2["alignment:: DiffusionDpoTrainer / diffusion_dpo_loss"]
        F3["rl:: FlowGrpoTrainer (GrpoGuardConfig) / VideoGrpoTrainer / CascadeRlOrchestrator / DreamerTrainer"]
    end

    subgraph SERVE["外部：SynOP-Serve（模型推理服务目录）"]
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

## 1. 连续时间流匹配、Rectified Flow 与扩散求解器

### 1.1 奠基性研究论文

1. **DDPM** — Jonathan Ho, Ajay Jain, Pieter Abbeel (UC Berkeley), *"Denoising Diffusion Probabilistic Models"*, NeurIPS 2020, [`arXiv:2006.11239`](https://arxiv.org/abs/2006.11239).
   - **核心洞见与数学原理**：将数据生成建模为离散时间高斯马尔可夫加噪链 $q(x_t \mid x_0) = \mathcal{N}\!\big(\sqrt{\bar{\alpha}_t}\,x_0, (1 - \bar{\alpha}_t) I\big)$ 的逆过程，其中 $\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$；通过简化的 $\epsilon$ 预测均方误差 $\mathbb{E}_{t, x_0, \epsilon}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|_2^2\right]$ 进行训练，并在逆向后验方差上提供 $\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\beta_t$（`FixedSmall`）或 $\beta_t$（`FixedLarge`）两种选择。
2. **Improved DDPM** — Alex Nichol, Prafulla Dhariwal (OpenAI), *"Improved Denoising Diffusion Probabilistic Models"*, ICML 2021, [`arXiv:2102.09672`](https://arxiv.org/abs/2102.09672).
   - **核心洞见与数学原理**：针对线性 $\beta_t$ 调度在 $t \to T$ 附近过早破坏信号的问题，将其替换为余弦累积 alpha 调度：
     $$\bar{\alpha}_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\!\left(\frac{t/T + s}{1 + s}\cdot\frac{\pi}{2}\right).$$
3. **DDIM** — Jiaming Song, Chenlin Meng, Stefano Ermon (Stanford), *"Denoising Diffusion Implicit Models"*, ICLR 2021, [`arXiv:2010.02502`](https://arxiv.org/abs/2010.02502).
   - **核心洞见与数学原理**：将 DDPM 推广为共享相同边缘分布 $q(x_t \mid x_0)$ 的非马尔可夫推理轨迹，允许通过下式进行子序列跳步采样：
     $$x_{t_{\text{next}}} = \sqrt{\bar{\alpha}_{t_{\text{next}}}}\,\hat{x}_0(x_t, \epsilon_\theta) + \sqrt{1 - \bar{\alpha}_{t_{\text{next}}} - \sigma_t^2}\,\epsilon_\theta(x_t, t) + \sigma_t z, \qquad \sigma_t = \eta \sqrt{\frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t_{\text{next}}}}\right)},$$
     其中 $\eta = 0$ 时退化为确定性概率流 ODE 采样器。
4. **Classifier-Free Diffusion Guidance (CFG)** — Jonathan Ho, Tim Salimans (Google Research), *"Classifier-Free Diffusion Guidance"*, NeurIPS 2021 Workshop / 2022, [`arXiv:2207.12598`](https://arxiv.org/abs/2207.12598).
   - **核心洞见与数学原理**：联合训练条件与空条件分数/速度估计器，无需辅助分类器即可沿条件分数方向外推：
     $$\tilde{f}_\theta(x_t, c) = f_\theta(x_t, \varnothing) + w\big(f_\theta(x_t, c) - f_\theta(x_t, \varnothing)\big).$$
5. **EDM** — Tero Karras, Miika Aittala, Timo Aila, Samuli Laine (NVIDIA), *"Elucidating the Design Space of Diffusion-Based Generative Models"*, NeurIPS 2022, [`arXiv:2206.00364`](https://arxiv.org/abs/2206.00364).
   - **核心洞见与数学原理**：解耦预处理（preconditioning）、噪声调度与 ODE/SDE 积分，引入受控随机扰动（stochastic churn：`S_churn`、`S_tmin`、`S_tmax`、`S_noise`），在执行确定性积分步之前先临时将噪声水平提升至 $\hat{\sigma}_i = \sigma_i(1 + \gamma_i)$，其中 $\gamma_i = \min(S_{\text{churn}} / N, \sqrt{2} - 1)$。
6. **DPM-Solver & DPM-Solver++** — Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, Jun Zhu (Tsinghua), *"DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps"*, NeurIPS 2022, [`arXiv:2206.00927`](https://arxiv.org/abs/2206.00927); and *"DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models"*, 2022, [`arXiv:2211.01095`](https://arxiv.org/abs/2211.01095).
   - **核心洞见与数学原理**：在对数信噪比（log-SNR）空间 $\lambda_t = \ln(\alpha_t / \sigma_t)$ 中结合数据预测 $D_\theta(x_t, t) \approx \hat{x}_0$ 建立扩散概率流 ODE，从而在引导采样（guided sampling）下保持数值稳定。设 $h_i = \lambda_{t_{\text{next}}} - \lambda_{t}$、$r_i = h_{i-1} / h_i$，二阶多步更新（DPM-Solver++ 2M）形式为：
     $$D_{\text{eff}} = \left(1 + \frac{1}{2 r_i}\right) D_i - \frac{1}{2 r_i} D_{i-1}, \qquad x_{t_{\text{next}}} = \frac{\sigma_{t_{\text{next}}}}{\sigma_t} x_t + \alpha_{t_{\text{next}}}\big(1 - e^{-h_i}\big) D_{\text{eff}}.$$
7. **Input Perturbation** — Mang Ning, Enver Sangineto, Angelo Porrello, Simone Calderara, Rita Cucchiara (Utrecht / Modena), *"Input Perturbation Reduces Exposure Bias in Diffusion Models"*, ICML 2023, [`arXiv:2301.11706`](https://arxiv.org/abs/2301.11706).
   - **核心洞见与数学原理**：仅对前向加噪输入 $x_t$ 施加扰动噪声 $\epsilon_{\text{in}} = \epsilon + \gamma \xi$（$\xi \sim \mathcal{N}(0, I)$），同时保留干净未扰动的 $\epsilon$ 作为回归目标，从而缓解扩散模型的训练-推理暴露偏差（exposure bias）。
8. **Flow Matching** — Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le (Meta FAIR / Weizmann), *"Flow Matching for Generative Modeling"*, ICLR 2023, [`arXiv:2210.02747`](https://arxiv.org/abs/2210.02747).
   - **核心洞见与数学原理**：通过将神经速度场 $v_\theta(x_t, t)$ 回归到生成条件高斯概率路径 $p_t(x \mid x_1)$ 的条件向量场 $u_t(x \mid x_1)$ 上，实现连续归一化流（Continuous Normalizing Flows）的无模拟训练，并证明其期望梯度与不可解的边缘流匹配完全一致。在最优传输（OT）线性位移路径下，速度沿射线保持恒定。
9. **Rectified Flow** — Xingchao Liu, Chengyue Gong, Qiang Liu (UT Austin), *"Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"*, ICLR 2023, [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003).
   - **核心洞见与数学原理**：沿线性轨迹 $x_t = (1 - t) x_0 + t \epsilon$ 耦合噪声 $\epsilon \sim \mathcal{N}(0, I)$ 与数据 $x_0$，目标速度为 $v = \epsilon - x_0$，并采用精确欧拉 ODE 步进 $x_{t_{\text{next}}} = x_t + (t_{\text{next}} - t) v_\theta(x_t, t)$。递归重流（recursive reflow）在保持凸传输代价非递增的前提下逐步拉直轨迹。

### 1.2 已实现的 SynOP 对象

- **`NoiseScheduleKind`**（`enum`，`synop-nn` :: `synop_nn::diffusion_flow::scheduler::NoiseScheduleKind`，在 `synop_nn::diffusion_flow::NoiseScheduleKind` 处重导出）
  - **变体与不变量**：
    - `DdpmLinear { num_train_steps: usize, beta_start: f32, beta_end: f32 }`（`num_train_steps >= 2`，`0 < beta_start < beta_end < 1`）
    - `DdpmCosine { num_train_steps: usize, s: f32 }`（`num_train_steps >= 2`，`s >= 0.0`，将 $\bar{\alpha}_t$ 钳制在 $[10^{-5}, 0.9999]$ 内）
    - `Ddim { num_train_steps: usize, beta_start: f32, beta_end: f32, eta: f32 }`（`eta` 钳制至 `[0.0, 1.0]`）
    - `RectifiedFlow { shift: f32 }`（`shift > 0.0`；当 `shift > 1.0` 时应用 SD3/Flux/Wan 分辨率时间偏移 $t' = \frac{s \cdot t}{1 + (s - 1) t}$）
  - **生命周期**：在 L3/L6 前向加噪（训练）与 L3/`SynOP-Serve` 逆向 ODE/SDE 积分（推理服务）之间共享。
- **`PredictionType`**（`enum`，`synop-nn` :: `synop_nn::diffusion_flow::PredictionType`）
  - **变体**：`Epsilon`（默认噪声预测）、`Sample`（直接预测干净样本 $x_0$）以及 `VPrediction`（$v = \sqrt{\bar{\alpha}_t}\epsilon - \sqrt{1 - \bar{\alpha}_t} x_0$）。
  - **生命周期**：控制 `NoiseFlowScheduler::step_ex` 与 `UniversalImageGenEngine`（`SchedulerRuntime`）内部主干输出到 $(\hat{x}_0, \hat{\epsilon})$ 的转换。
- **`VarianceType`**（`enum`，`synop-nn` :: `synop_nn::diffusion_flow::VarianceType`）
  - **变体**：`FixedSmall`（$\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t_{\text{next}}}}{1 - \bar{\alpha}_t}(1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}})$）与 `FixedLarge`（$\beta_{\text{step}} = 1 - \bar{\alpha}_t/\bar{\alpha}_{t_{\text{next}}}$）。
  - **生命周期**：推理服务阶段用于随机 DDPM/DDIM 步的后验方差选择。
- **`NoiseInjectionConfig`**（`struct`，`synop-nn` :: `synop_nn::diffusion_flow::NoiseInjectionConfig`）
  - **字段与不变量**：`noise_offset: f32`（按通道广播的 `[B, C, 1, ...]` 偏移量，同时加至输入噪声与目标噪声）、`input_perturbation: f32`（Ning 等人提出的输入扰动，仅叠加于输入噪声，保持目标噪声不受扰动）。
  - **生命周期**：仅用于训练阶段，通过 `NoiseFlowScheduler::prepare_training_noise` 执行噪声增强。
- **`FlowChurnConfig`**（`struct`，`synop-nn` :: `synop_nn::diffusion_flow::FlowChurnConfig`）
  - **字段与默认值**：`s_churn: f32`（`0.0`）、`s_tmin: f32`（`0.0`）、`s_tmax: f32`（`f32::INFINITY`）、`s_noise: f32`（`1.0`）。当 `s_churn > 0` 且 $t \in [s_{\text{tmin}}, s_{\text{tmax}}]$ 时，在欧拉积分前施加 Karras EDM 扰动 $\gamma = \min(s_{\text{churn}} / N, \sqrt{2} - 1)$。
  - **生命周期**：推理服务阶段在 `NoiseFlowScheduler::step_ex` 内为 `RectifiedFlow` 提供随机扰动。
- **`DiffusionStepOptions`**（`struct`，`synop-nn` :: `synop_nn::diffusion_flow::DiffusionStepOptions`）
  - **字段**：`prediction_type: PredictionType`、`variance_type: VarianceType`、`clip_sample: Option<f32>`、`dynamic_thresholding_ratio: Option<f32>`（对 $\hat{x}_0$ 应用 Imagen 分位数动态阈值裁剪）、`flow_churn: FlowChurnConfig`、`num_inference_steps: usize`（默认 `50`）。
  - **生命周期**：推理服务阶段传入 `NoiseFlowScheduler::step_ex` 的步进参数包。
- **`NoiseFlowScheduler`**（`struct`，`synop-nn` :: `synop_nn::diffusion_flow::NoiseFlowScheduler`）
  - **字段与方法**：保存 `kind: NoiseScheduleKind` 及预计算的 `alpha_cumprod: Vec<f32>`。提供基于 L0/L1 `Philox4x32` 的确定性噪声生成（`sample_gaussian`、`sample_gaussian_with_key`，在 `RngDomain::DIFFUSION_INIT` 与 `RngDomain::DIFFUSION_STEP` 下进行域隔离）、`sample_logit_normal_timesteps`（$t = \sigma(\mu + s \cdot \mathcal{N}(0, 1))$）、`timesteps(num_inference_steps)`（长度为 `N + 1` 的降序 `[1.0 -> 0.0]` 时间步序列）、`alpha_bar`、`add_noise`、`add_noise_batch`、`prepare_training_noise`、`get_velocity`、`step`、`step_ex` 以及 `sinusoidal_timestep_embedding`。
  - **生命周期**：贯穿训练（噪声准备、logit-normal 采样、速度目标构建、前向加噪）与推理服务（跨越图像、视频、世界模型及 VLA 动作头的确定性逆向 ODE/SDE 步进）。
- **`integrate_schedule_curve`**（`fn`，`synop-nn` :: `synop_nn::diffusion_flow::integrate_schedule_curve`）
  - **签名与不变量**：在 `panels.max(1)` 个子区间上使用复合 4 点 Gauss-Legendre 求积（`synop_math::calculus::QuadratureRule::GaussLegendre4`），对调度加权函数 $f(t)$ 在 $[t_0, t_1]$ 上进行数值积分。
  - **生命周期**：用于训练与调度器配置中的调度校准及 ELBO/SNR 加权分析。
- **`SinusoidalTimestepEmbed`**（`struct`，`synop-nn` :: `synop_nn::multimodal_gen::SinusoidalTimestepEmbed`）
  - **字段与不变量**：`freq_dim: usize`（偶数且 `> 0`）、`d_out: usize`（`> 0`）、`max_period: f32`（`10_000.0`）、`fc1: Linear`、`fc2: Linear`。实现 `Module`；通过傅里叶余弦/正弦频率将 `[B]` 标量时间步经 `Linear -> SiLU -> Linear` 映射为 `[B, d_out]`。
  - **生命周期**：训练与推理服务阶段用于 DiT、MMDiT 与 UNet 主干的时间步条件编码。
- **`cfg_combine`**（`fn`，`synop-nn` :: `synop_nn::multimodal_gen::cfg_combine`）
  - **语义与不变量**：设备端驻留的无分类器引导 `out = uncond + guidance_scale * (cond - uncond)`；严格校验 `uncond` 与 `cond` 的秩与形状完全一致。
  - **生命周期**：推理服务阶段在图像与视频生成引擎中执行推理引导。
- **`multi_cfg_combine`**（`fn`，`synop-nn` :: `synop_nn::multimodal_gen::multi_cfg_combine`）
  - **语义与不变量**：多条件推广形式 `out = uncond + sum_k scale_k * (cond_k - uncond)`，支持任意切片 `&[(&DenseTensor, f32)]`（如文本 + 图像 + 音频引导），全程无主机端往返拷贝。
  - **生命周期**：推理服务阶段用于多模态扩散管线的推理引导。
- **`TransportFormulation`**（`enum`，`synop-nn` :: `synop_nn::looped_diffusion_mobius::TransportFormulation`）
  - **变体与校验不变量**（`validate`、`validate_conditioning_pair`）：
    - `RectifiedFlow`：要求 $t \in [0, 1]$。
    - `MeanFlow { r_t_ratio: f32 }`：要求 `r_t_ratio` 为 `[0, 1]` 内的有限值，且批内满足 $0 \le r \le t \le 1$。
    - `ShortcutFlow { step_size_d: f32 }`：要求 `step_size_d > 0` 且有限，批内满足 $t \in [0, 1]$、$d > 0$。
    - `DiffusionForcing { per_frame_t: Vec<f32> }`：要求 `per_frame_t` 非空且所有元素位于 `[0, 1]` 内。
    - `FlowSdeExploration { sigma_scale: f32 }`：要求 `sigma_scale >= 0` 且有限。
  - **生命周期**：统一的条件化契约，桥接 L3 `FlowMapConditioner`、L6 流蒸馏/RL 训练器与 `SynOP-Serve` 的 `ImageGenRequest::with_transport_formulation`。
- **`FlowMapConditioner`**（`struct`，`synop-nn` :: `synop_nn::looped_diffusion_mobius::FlowMapConditioner`）
  - **字段与不变量**：`freq_dim: usize`（偶数且 `> 0`）、`cond_dim: usize`（`> 0`）、`max_period: f32`（`10_000.0`）、`fc1: Linear`（`2 * freq_dim -> cond_dim`）、`fc2: Linear`（`cond_dim -> cond_dim`）。实现 `Module` 与 `ParamOverlay`（`forward_with_overlay`），并提供 `derive_secondary_channel` 按 `TransportFormulation` 将主时间步 `t` 映射为默认的副通道值。
  - **生命周期**：训练与推理服务阶段面向 Rectified Flow、MeanFlow、Shortcut/SCFM、Diffusion Forcing 与 Flow-SDE 主干的双标量 `(t, r_or_d)` 条件编码器。
- **`ImageGenSchedulerKind`**（`enum`，`SynOP-Serve` :: `modalities::image_gen::ImageGenSchedulerKind`）
  - **变体**：`RectifiedFlowEuler`、`Ddim` 与 `DpmSolver2`（在 `SchedulerRuntime` 中于 log-SNR 空间实现的二阶多步 DPM-Solver++ 2M，跨步保存 `prev_d0` 与 `prev_lambda`，并支持将 `RectifiedFlow`、`Epsilon`、`Sample` 和 `VPrediction` 转换为 $D_i = \hat{x}_0$）。
  - **生命周期**：外部 `SynOP-Serve` 中面向 `UniversalImageGenEngine` 的推理服务调度器选择器。
- **`shift_flow_timestep`**（`fn`，`SynOP-Serve` :: `modalities::video_gen::shift_flow_timestep`）
  - **公式**：精确的 SD3/Wan2.1/HunyuanVideo/LTX-Video 偏移 rectified-flow 时间扭曲 $t_{\text{shifted}} = \frac{\text{shift}\cdot t}{1 + (\text{shift} - 1)t}$（$t \in (0, 1)$），并对边界钳制至 $[0, 1]$。
  - **生命周期**：推理服务阶段用于 `UniversalVideoGenEngine` 中的时间步调度偏移变换。

---

## 2. 少步流/一致性蒸馏与免训练步级缓存

### 2.1 奠基性研究论文

10. **MeanFlow** — Zhengyang Geng, Mingyang Deng, Xingjian Bai, J. Zico Kolter, Kaiming He (CMU / MIT), *"Mean Flows for One-step Generative Modeling"*, NeurIPS 2025 (Oral), [`arXiv:2505.13447`](https://arxiv.org/abs/2505.13447).
    - **核心洞见与数学原理**：不再建模瞬时速度 $v_t$，而是直接建模区间 $[r, t]$ 上的平均速度 $u_\theta(z_t, r, t) = \frac{1}{t - r}\int_r^t v(z_\tau, \tau)\,d\tau$。将 $(t - r) u(z_t, r, t) = \int_r^t v(z_\tau, \tau)\,d\tau$ 对 $t$ 求导即可得到含雅可比-向量积（JVP）切向量 $\frac{d}{dt} u_\theta$ 的 **MeanFlow 恒等式（MeanFlow Identity）**：
      $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_\theta - u_{\text{tgt}}\|_2^2 + c)^p}\right), \qquad \mathcal{L}_{\text{MF}} = w \cdot \frac{1}{D}\|u_\theta - u_{\text{tgt}}\|_2^2.$$
      直接求值 $u_\theta(z_1, 0, 1)$ 即可得到无需多阶段蒸馏的 1-NFE 生成器。
11. **Shortcut Models** — Kevin Frans, Danijar Hafner, Sergey Levine, Pieter Abbeel (UC Berkeley), *"One Step Diffusion via Shortcut Models"*, ICLR 2025 (Oral), [`arXiv:2410.12557`](https://arxiv.org/abs/2410.12557).
    - **核心洞见与数学原理**：将速度网络 $s_\theta(x_t, t, d)$ 同时条件化于时间步 $t$ 与步长 $d \in \{2^{-k}\}$，联合最小化基础流匹配损失（$d = 0$）与两步自一致性损失：
      $$x_{t+d} = x_t + d\,s_1, \quad s_{\text{tgt}} = \operatorname{sg}\!\left(\tfrac{1}{2}\big(s_\theta(x_t, t, d) + s_\theta(x_{t+d}, t + d, d)\big)\right), \quad \mathcal{L}_{\text{sc}} = \frac{1}{D}\|s_\theta(x_t, t, 2d) - s_{\text{tgt}}\|_2^2.$$
12. **SCFM** — Xu Cai, Yang Wu, Qianli Chen, Haoran Wu, Lichuan Xiang, Hongkai Wen, *"Shortcutting Pre-trained Flow Matching Diffusion Models is Almost Free Lunch"*, NeurIPS 2025, [`arXiv:2510.17858`](https://arxiv.org/abs/2510.17858).
    - **核心洞见与数学原理**：将速度空间捷径化（shortcutting）拓展至预训练流匹配模型的后训练蒸馏，通过在跨度 $2d$ 上约束多子步平均速度 $s_{\text{cum}} = \frac{1}{M}\sum_{m=1}^M s^{(m)}$ 的累积位移一致性来提升蒸馏精度：
      $$\mathcal{L}_{\text{cum}} = \frac{4 d^2}{D}\|s_{2d} - s_{\text{cum}}\|_2^2.$$
13. **sCM & TrigFlow** — Cheng Lu, Yang Song (OpenAI), *"Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models"*, ICLR 2025 (Oral), [`arXiv:2410.11081`](https://arxiv.org/abs/2410.11081).
    - **核心洞见与数学原理**：在 **TrigFlow** 超球面 $x_t = \cos\!\left(\frac{\pi}{2}t\right) x_0 + \sin\!\left(\frac{\pi}{2}t\right)\epsilon$ 上统一扩散与流的参数化形式，并结合 Pseudo-Huber 损失 $\sqrt{\|d\|^2 + c^2} - c$ 与线性切向量预热（tangent warmup），稳定连续时间一致性训练 $G_\theta(x_t, c, t) \approx \operatorname{sg}(G_\theta(x_{t - \Delta t}, c, t - \Delta t))$。
14. **DMD** — Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, Taesung Park (MIT / Adobe), *"One-step Diffusion with Distribution Matching Distillation"*, CVPR 2024, [`arXiv:2311.18828`](https://arxiv.org/abs/2311.18828).
    - **核心洞见与数学原理**：通过最小化重加噪后的假样本分布与真样本分布之间的近似 KL 散度，将多步教师模型蒸馏为单步生成器 $x_{\text{fake}} = G_\theta(z, c)$；其梯度可归约为在线假分数网络与冻结真实教师分数之差的归一化形式，并辅以 ODE 回归锚点进行稳定：
      $$\nabla_{x_{\text{fake}}}\mathcal{L}_{\text{DMD}} = \frac{s_{\text{fake}}(x_t, c, t) - s_{\text{real}}(x_t, c, t)}{\operatorname{mean}(|x_{\text{fake}} - s_{\text{real}}|)}.$$
15. **DMD2** — Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman (MIT / Adobe), *"Improved Distribution Matching Distillation for Fast Image Synthesis"*, NeurIPS 2024 (Oral), [`arXiv:2405.14867`](https://arxiv.org/abs/2405.14867).
    - **核心洞见与数学原理**：通过 **双时间尺度更新规则（Two Time-Scale Update Rule，TTUR）**（每步生成器更新执行 $K$ 次在线假分数评判器更新）配合面向真实/生成加噪潜变量的非饱和 GAN 判别器损失，彻底消除了 DMD 对昂贵成对 ODE 回归数据集的依赖：
      $$\mathcal{L}_D = -\log\sigma(D(x_{\text{real},t})) - \log\sigma(-D(x_{\text{fake},t})), \qquad \mathcal{L}_G^{\text{GAN}} = -\log\sigma(D(x_{\text{fake},t})).$$
16. **TeaCache** — Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao et al. (CAS / Alibaba / Fudan / NTU), *"Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model"*, CVPR 2025, [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108).
    - **核心洞见与数学原理**：利用廉价的调制时间步嵌入相对 L1 变化量 $\delta_t$ 与昂贵的 DiT 块输出变化之间的强相关性，使用拟合三次多项式 $p(\delta_t) = |c_0 + c_1 \delta_t + c_2 \delta_t^2 + c_3 \delta_t^3|$ 在跳过步之间累积漂移量 $\sum p(\delta_t)$，仅当累积漂移达到阈值 $\tau_{\text{L1}}$ 时才触发完整 DiT 重计算。
17. **TaylorSeer** — Jiacheng Liu, Chang Zou, Yuanhuiyi Lyu, Junjie Chen, Linfeng Zhang (SJTU / SDU / UESTC / HKUST-GZ), *"From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers"*, ICCV 2025, [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923).
    - **核心洞见与数学原理**：将被动特征复用替换为基于最近若干精确特征快照 $\{F(t_i)\}$ 的 $k$ 阶（$k \in \{1, 2, 3\}$）泰勒外推，通过精确牛顿向后均差（Newton backward divided differences，同时兼容均匀与非均匀时间步网格）进行预测：
      $$\hat{F}(t_{\text{target}}) = \sum_{m=0}^{n-1} F[t_K, t_{K-1}, \dots, t_{K-m}] \prod_{j=0}^{m-1} (t_{\text{target}} - t_{K-j}).$$

### 2.2 已实现的 SynOP 对象

- **`MeanFlowConfig`**（`struct`，`synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowConfig`）
  - **字段与不变量**：`adaptive_p: f64`（`>= 0.0`，默认 `1.0`；`0.0` = 无加权 MSE，`0.5` = Pseudo-Huber 梯度缩放，`1.0` = log-Cauchy 缩放）、`adaptive_c: f64`（`> 0.0`，默认 `1e-3`）、`jvp_clip_norm: Option<f64>`（若设置则要求 `> 0.0`）。通过 `validate()` 校验。
  - **生命周期**：用于 1-NFE MeanFlow 蒸馏的 L6 训练配置。
- **`MeanFlowStepOutput`**（`struct`，`synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowStepOutput`）
  - **字段**：`r`、`t`、`interval_span`（$t - r$）、`u_target`、`adaptive_weight`、`mse_loss`、`loss`、`effective_potential_loss`（精确光滑原函数 $\Phi_p$，其无约束梯度等于 `d_u_pred`）、`one_step_nfe_residual`（$\sqrt{\text{mse\_loss}}$）、`d_u_pred` 以及 `metrics: MetricMap`。
  - **生命周期**：L6 训练步诊断与梯度载荷。
- **`mean_flow_step`**（`fn`，`synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_step`）
  - **不变量**：强制校验有限且等长的切片 `(u_pred, v_t, jvp_du_dt)` 以及 $0 \le r \le t \le 1$，对停止梯度的 JVP 切向量应用可选的 L2 裁剪，并同时计算 `d_u_pred[i] = w * (2/D) * (u_pred[i] - u_target[i])` 与光滑原函数势能 $\Phi_p$（在 $p = 1$ 时为 `ln_1p(sq_err_sum / c) / D`）。
  - **生命周期**：L6 纯函数式训练损失/梯度计算内核。
- **`mean_flow_fixed_weight_surrogate`**（`fn`，`synop-framework` :: `synop_framework::distill::mean_flow::mean_flow_fixed_weight_surrogate`）
  - **语义**：计算 `fixed_weight * (1 / D) * ||u_pred - u_target||_2^2`，用于显式停止梯度校验。
  - **生命周期**：L6 训练校验工具函数。
- **`MeanFlowTrainer`**（`struct`，`synop-framework` :: `synop_framework::distill::mean_flow::MeanFlowTrainer`）
  - **字段与方法**：封装 `MeanFlowConfig`、`CallbackChain` 以及运行期统计量 `total_steps`、`mean_loss`、`one_step_nfe_residual`、`last_loss`、`last_one_step_nfe_residual` 的有状态训练器。`step_mean_flow` 执行 `mean_flow_step`、触发 `TrainEvent::StepEnd` 并以原子方式更新运行遥测数据。
  - **生命周期**：L6 训练（`distill::`）非 RL 流蒸馏器。
- **`ShortcutScfmConfig`**（`struct`，`synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmConfig`）
  - **字段与不变量**：`sc_weight: f64`（`>= 0.0`，默认 `1.0`）、`fm_weight: f64`（`>= 0.0`，默认 `0.25`）、`cumulative_weight: f64`（`>= 0.0`，默认 `0.1`）。
  - **生命周期**：结合 Shortcut Models 与 SCFM 的 L6 训练配置。
- **`ShortcutScfmStepOutput`**（`struct`，`synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmStepOutput`）
  - **字段**：`t`、`step_size_d`、`s_target`（$\frac{1}{2}(s_1 + s_2)$）、`sc_loss`、`fm_loss`、`cumulative_loss`、`total_loss`、`d_s_2d`、`d_s_base: Option<Vec<f64>>`、`metrics: MetricMap`。
  - **生命周期**：L6 训练梯度与指标载荷。
- **`shortcut_midpoint_state`**（`fn`，`synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_midpoint_state`）
  - **不变量**：针对有限且等长切片与 $d \in (0, 1]$，计算欧拉中点状态 $x_{t+d} = x_t + d\,s_1$。
  - **生命周期**：L6 训练轨迹自举辅助函数。
- **`cumulative_velocity_from_steps`**（`fn`，`synop-framework` :: `synop_framework::distill::shortcut_scfm::cumulative_velocity_from_steps`）
  - **不变量**：将区间 $[t, t + 2d]$ 上 $M \ge 1$ 个等子步速度求平均，得到 $s_{\text{cum}} = \frac{1}{M}\sum_m s^{(m)}$。
  - **生命周期**：L6 训练 SCFM 累积目标构建器。
- **`shortcut_step_sizes`**（`fn`，`synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_step_sizes`）
  - **不变量**：针对 `max_pow2 in 1..=30` 生成二进步长序列 $[2^{-\text{max\_pow2}}, \dots, 1/2]$。
  - **生命周期**：L6 训练与推理服务二进步长调度生成器。
- **`shortcut_scfm_step`**（`fn`，`synop-framework` :: `synop_framework::distill::shortcut_scfm::shortcut_scfm_step`）
  - **不变量**：强制校验 $t \in [0, 1)$、$d > 0$、$t + 2d \le 1 + 10^{-9}$；返回精确解析梯度 `d_s_2d`（组合自一致性与可选的 $4 d^2$ 缩放 SCFM 累积一致性）及用于流匹配锚定损失的可选 `d_s_base`。
  - **生命周期**：L6 训练纯函数式内核。
- **`ShortcutScfmTrainer`**（`struct`，`synop-framework` :: `synop_framework::distill::shortcut_scfm::ShortcutScfmTrainer`）
  - **方法**：`new`、`with_callback`、`step_shortcut`、`reset_telemetry`，以及滑动均值访问器（`mean_total_loss`、`mean_sc_loss`、`mean_fm_loss`、`mean_cumulative_loss`）。
  - **生命周期**：L6 训练（`distill::`）有状态训练器。
- **`ScmBatchItem` & `ScmConfig`**（多个 `struct`，`synop-framework` :: `synop_framework::distill::scm::{ScmBatchItem, ScmConfig}`）
  - **字段**：`ScmBatchItem` 保存 `clean_sample`、`noise`、`conditioning`、`t_high`、`t_low`；`ScmConfig` 配置 `train: TrainConfig`、`huber_c: f64`（`0.05`）以及 `tangent_warmup_steps: usize`（`10`）。
  - **生命周期**：面向 sCM/TrigFlow 蒸馏的 L6 训练批次与配置。
- **`ScmTrainer<G: GeneratorBackend>`**（`struct`，`synop-framework` :: `synop_framework::distill::scm::ScmTrainer`）
  - **机制**：构造 TrigFlow 球面状态 $x_t = \cos(\frac{\pi}{2}t) x_0 + \sin(\frac{\pi}{2}t)\epsilon$（`trigflow_state`），在 `t_low <= 1e-4` 时强制使用精确干净边界目标，否则采用停止梯度的生成器自预测；按线性预热因子 $\min(1, (\text{step} + 1) / \text{tangent\_warmup\_steps})$ 缩放损失，并通过 `GeneratorBackend` 执行裁剪后的参数更新步。
  - **生命周期**：L6 训练（`distill::`）连续时间一致性蒸馏器。
- **`scm_consistency_loss`**（`fn`，`synop-framework` :: `synop_framework::distill::losses::scm_consistency_loss`）
  - **公式与不变量**：计算加权 Pseudo-Huber 损失 $\frac{w}{D}\sum_i (\sqrt{d_i^2 + c^2} - c)$（其中 $c = \max(\text{huber\_c}, 10^{-5})$）及其精确解析梯度 $\frac{w}{D}\frac{d_i}{\sqrt{d_i^2 + c^2}}$。
  - **生命周期**：由 `ScmTrainer` 调用的 L6 训练计算内核。
- **`DmdBatchItem` & `DmdConfig`**（多个 `struct`，`synop-framework` :: `synop_framework::distill::dmd::{DmdBatchItem, DmdConfig}`）
  - **字段**：`DmdBatchItem` 携带 `noise`、`conditioning`、`diffusion_noise`、`timestep`、可选 `real_sample`（用于 DMD2 GAN 判别头）以及可选 `ode_anchor`（用于 DMD 回归锚点）。`DmdConfig` 配置 `train: TrainConfig`、`fake_score_lr: f64`（`1e-4`，严格有限且 `> 0`）、`fake_score_steps_per_gen_step: usize`（默认 `2`，TTUR 评判器步数比）、`normalize_dmd_grad: bool`（`true`）、`gan_weight: f64`（`0.0`）以及 `regression_anchor_weight: f64`（`0.0`）。
  - **生命周期**：面向 DMD/DMD2 的 L6 训练批次与超参数规范。
- **`DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`**（`struct`，`synop-framework` :: `synop_framework::distill::dmd::DmdTrainer`）
  - **机制**：执行 4 阶段 `train_step`：(1) 单步生成 $x_{\text{fake}} = G_\theta(z, c, 1.0)$ 与 Rectified-Flow 重加噪 $x_t = (1 - t) x_{\text{fake}} + t\epsilon$（将 $t$ 钳制至 $[10^{-4}, 1 - 10^{-4}]$）；(2) 执行 `fake_score_steps_per_gen_step` 次 TTUR 在线假分数评判器更新；(3) 在重加噪的真实与生成样本上执行可选的 DMD2 GAN 判别器更新；(4) 计算归一化 DMD 分数匹配生成器梯度并叠加可选的 ODE 回归锚点，执行裁剪更新步，并可通过 `WeightSyncPort` 发布权重。
  - **生命周期**：L6 训练（`distill::`），通过单向 `WeightSyncPort` 向推理服务交付权重。
- **`dmd_score_matching_grad`**、**`fake_score_denoising_loss`**、**`dmd2_gan_critic_loss`**、**`dmd2_gan_generator_loss`**、**`dmd_regression_anchor_loss`**（多个 `fn`，`synop-framework` :: `synop_framework::distill::losses`）
  - **公式**：
    - `dmd_score_matching_grad`：$g_i = \frac{w_t}{D\cdot\text{norm}}(s_{\text{fake},i} - s_{\text{real},i})$，其中当 `normalize == true` 时 $\text{norm} = \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4})$。
    - `fake_score_denoising_loss`：`weight * mean((pred - target)^2)`。
    - `dmd2_gan_critic_loss`：$\operatorname{mean}(-\log\sigma(r) - \log\sigma(-f))$；`dmd2_gan_generator_loss`：$\operatorname{mean}(-\log\sigma(f))$。
    - `dmd_regression_anchor_loss`：$\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$，精确梯度为 $\frac{w}{D}(x_{\text{fake}} - x_{\text{anchor}})$。
  - **生命周期**：由 `DmdTrainer` 与 `SelfForcingVideoTrainer` 共享的 L6 训练解析损失/梯度原语。
- **`FeatureCacheForecaster`**（`trait`，`synop-nn` :: `synop_nn::looped_diffusion_mobius::FeatureCacheForecaster`）
  - **契约**：动态分发兼容（`Send + Sync`，通过 `const _: Option<&dyn FeatureCacheForecaster> = None` 验证）的 L3 接口，提供 `name`、`order`、`len`、`is_empty`、`reset`、`observe(&mut self, t: f32, feature: DenseTensor)` 以及 `forecast(&self, ctx: &ComputeContext, target_t: f32) -> ComputeResult<DenseTensor>`。
  - **生命周期**：用于 DiT 与 Looped-DiT 去噪循环的 L3 推理服务加速 SPI。
- **`TaylorSeerForecaster`**（`struct`，`synop-nn` :: `synop_nn::looped_diffusion_mobius::TaylorSeerForecaster`）
  - **字段与不变量**：`order: usize`（`1..=3`）、滑动历史 `history: Vec<(f32, DenseTensor)>`（上限为 `order + 1` 个严格不同的时间步，对间距 `1e-9` 以内的坐标去重）以及 `expected_shape` 形状守卫。`newton_weights(target_t)` 通过 Horner 求值在单位基向量上求解 `f64` 精度牛顿均差表，`forecast` 则对缓存的 `DenseTensor` 执行 100% 设备端驻留加权张量求和。
  - **生命周期**：L3 推理服务免训练特征预测原语。
- **`DiffusionCachePolicy`**、**`DiffusionCacheTelemetry`** 与 **`DiffusionStepCacheRuntime`**（`enum`、`struct`、`struct`，`synop-serve` :: `synop_serve::exec::multimodal_runtime`）
  - **变体与不变量**：
    - `DiffusionCachePolicy::TeaCache { l1_drift_threshold: f32, rescale_poly: [f32; 4] }`：采用 Horner 法对 $|{\text{timestep\_embed\_delta\_l1}}|$ 求值 $|c_0 + x(c_1 + x(c_2 + x c_3))|$，累积漂移直至 `>= l1_drift_threshold`，并在跳过步直接复用上一次缓存特征。
    - `DiffusionCachePolicy::TaylorSeer { order: usize, compute_interval: usize, max_extrapolation_steps: usize }`：要求 `order in 1..=3` 且 `compute_interval >= 1`；预热 `order + 1` 个精确快照，强制校验单调递增的 `step_idx` 与 `max_extrapolation_steps`，并在 `predict_or_get_features` 内部执行精确的原地 `f64` 牛顿向后均差计算。
    - `DiffusionCacheTelemetry` 报告 `total_steps`、`computed_steps`、`skipped_steps` 与 `speedup_factor = total_steps / computed_steps`。
  - **生命周期**：由 `UniversalImageGenEngine` 与 `UniversalVideoGenEngine` 直接调用的 L5 纯推理服务运行时（`INV-5`：零训练依赖导入）。

---

## 3. 直接可微奖励、偏好对齐与在线扩散/流强化学习

### 3.1 奠基性研究论文

18. **ImageReward & ReFL** — Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, Yuxiao Dong (Tsinghua / Zhipu), *"ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation"*, NeurIPS 2023, [`arXiv:2304.05977`](https://arxiv.org/abs/2304.05977).
    - **核心洞见与数学原理**：训练通用文生图人类偏好奖励模型（`ImageReward`），并提出 **奖励反馈学习（Reward Feedback Learning，ReFL）**，直接通过后期去噪步的干净预测 $\hat{x}_0$ 反向传播可微奖励梯度，同时施加正则项抑制相对于预训练模型的漂移。
19. **DRaFT** — Kevin Clark, Paul Vicol, Kevin Swersky, David J. Fleet (Google DeepMind), *"Directly Fine-Tuning Diffusion Models on Differentiable Rewards"*, ICLR 2024, [`arXiv:2309.17400`](https://arxiv.org/abs/2309.17400).
    - **核心洞见与数学原理**：指出沿完整去噪轨迹对可微奖励做反向传播在显存上不可行，进而提出 **DRaFT-$K$**，将梯度流严格截断至最后 $K$ 个去噪步（`trunc_backprop_steps`）。
20. **Diffusion-DPO** — Bram Wallace, Meihua Dang, Rafael Rafailov, Linqi Zhou, Aaron Lou, Senthil Purushwalkam, Stefano Ermon, Caiming Xiong, Shafiq Joty, Nikhil Naik (Salesforce AI / Stanford), *"Diffusion Model Alignment Using Direct Preference Optimization"*, CVPR 2024, [`arXiv:2311.12908`](https://arxiv.org/abs/2311.12908).
    - **核心洞见与数学原理**：将 DPO 适配至扩散/流模型，用偏好轨迹（`w`）与非偏好轨迹（`l`）相对于冻结参考模型的 ELBO 去噪 MSE 差值替代难以计算的轨迹对数似然比：
      $$m = -\frac{\beta}{2}\Big[\big(\text{MSE}_\theta(w) - \text{MSE}_{\text{ref}}(w)\big) - \big(\text{MSE}_\theta(l) - \text{MSE}_{\text{ref}}(l)\big)\Big], \qquad \mathcal{L}_{\text{Diff-DPO}} = -\log\sigma(m).$$
21. **DDPO** — Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, Sergey Levine (UC Berkeley / MIT), *"Training Diffusion Models with Reinforcement Learning"*, ICLR 2024, [`arXiv:2305.13301`](https://arxiv.org/abs/2305.13301).
    - **核心洞见与数学原理**：将多步逆向去噪建模为有限时域马尔可夫决策过程，其中每个随机转移步均具备精确高斯转移对数概率 $\log p_\theta(x_{t-1} \mid x_t, c)$，从而可针对任意不可微黑盒奖励执行 PPO 裁剪策略梯度更新。
22. **Flow-GRPO** — Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, Wanli Ouyang, *"Flow-GRPO: Training Flow Matching Models via Online RL"*, 2025, [`arXiv:2505.05470`](https://arxiv.org/abs/2505.05470).
    - **核心洞见与数学原理**：将确定性 Rectified Flow ODE 转换为边缘分布等价的 Flow-SDE 以暴露随机单步转移对数概率，并与按提示词分组采样计算的无评判器群组相对策略优化（GRPO）优势函数相结合。
23. **DanceGRPO** — Zeyue Xue, Jie Wu, Yu Gao et al. (ByteDance Seed / HKU), *"DanceGRPO: Unleashing GRPO on Visual Generation"*, 2025, [`arXiv:2505.07818`](https://arxiv.org/abs/2505.07818).
    - **核心洞见与数学原理**：将 GRPO 统一至扩散与 rectified-flow 视觉生成（文生图、文生视频与图生视频），在组内共享初始噪声，并跨时空轨迹采用按时间步/分块加权的代理目标聚合。
24. **GRPO-Guard** — Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, Meng Wang, Pengfei Wan, Xiaodan Liang, *"GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping"*, 2025, [`arXiv:2510.22319`](https://arxiv.org/abs/2510.22319).
    - **核心洞见与数学原理**：诊断出 Flow-GRPO/DanceGRPO 中的奖励作弊源于高噪时间步上严重的跨组对数比率方差爆炸 $\sigma_t \gg \sigma_{\text{target}}$。在执行非对称裁剪 $\operatorname{clip}(\exp(\Delta_i / s_t), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})$ 之前，先用 $s_t = \max\!\big(1, \sqrt{\operatorname{Var}(\Delta) + \epsilon} / \sigma_{\text{target}}\big)$ 对单步跨组对数比率 $\Delta_i = \log \pi_\theta - \log \pi_{\text{old}}$ 进行归一化，并将未裁剪梯度按 $1 / s_t$ 缩放。

### 3.2 已实现的 SynOP 对象

- **`DifferentiableReward`**（`trait`，`synop-framework` :: `synop_framework::distill::refl::DifferentiableReward`）
  - **契约**：开放的 `Send + Sync` SPI，提供 `score_and_grad(&self, traj: &DenoisingTrajectory, pred: &[f32]) -> FrameworkResult<(f32, Vec<f32>)>`，用于接入 ImageReward、HPSv2、PickScore 或 VideoAlign 等可微奖励评估器。
  - **生命周期**：L6 训练 SPI（`distill::`）。
- **`ReflConfig` & `ReflTrainer<P: PolicyBackend>`**（多个 `struct`，`synop-framework` :: `synop_framework::distill::refl`）
  - **字段与机制**：`ReflConfig` 设置 `train: TrainConfig`、`reward_scale: f64`（`1.0`）、`anchor_weight: f64`（`0.1`）以及 `trunc_backprop_steps: usize`（`1`，即 DRaFT-$K$）。`ReflTrainer::train_step` 查询 `PolicyBackend`、评估 `DifferentiableReward::score_and_grad`，将锚点 MSE 梯度与 `-reward_scale * d_rew_d_pred` 合并，校验有限性并执行裁剪策略更新。
  - **生命周期**：L6 训练（`distill::`，与在线 `rl::` 严格分离，因其使用解析奖励梯度而非策略梯度探索）。
- **`refl_direct_reward_loss`**（`fn`，`synop-framework` :: `synop_framework::distill::losses::refl_direct_reward_loss`）
  - **公式**：计算 $-\text{reward\_scale}\cdot r + \text{anchor\_weight}\cdot \frac{1}{D}\|p - p_{\text{ref}}\|_2^2$，并返回精确锚点梯度 $\frac{2\cdot\text{anchor\_weight}}{D}(p_i - p_{\text{ref},i})$。
  - **生命周期**：L6 训练损失原语。
- **`DiffusionDpoConfig` & `DiffusionDpoTrainer<P: PolicyBackend>`**（多个 `struct`，`synop-framework` :: `synop_framework::alignment::diffusion_dpo`）
  - **字段与机制**：`DiffusionDpoConfig` 保存 `train: TrainConfig` 与 `beta: f64`（默认 `100.0`，严格有限且 `> 0`；原始扩散 MSE 通常取 `500..5000`，归一化流速度通常取 `1..10`）。`DiffusionDpoTrainer::train_step` 将 `PreferencePair<DenoisingTrajectory>` 拆分为偏好/非偏好样本，调用 `diffusion_dpo_loss`，记录 `diffusion_dpo/{loss,margin,accuracy}` 并更新 `PolicyBackend`。
  - **生命周期**：L6 训练（`alignment::`）离线成对偏好训练器，同时支持图像（`T = 1`）与视频（`T > 1`）轨迹。
- **`diffusion_dpo_loss`**（`fn`，`synop-framework` :: `synop_framework::alignment::losses::diffusion_dpo_loss`）
  - **公式**：计算 $m = -0.5\beta\big((\text{MSE}_w - \text{MSE}_{\text{ref},w}) - (\text{MSE}_l - \text{MSE}_{\text{ref},l})\big)$、$\mathcal{L} = -\log\sigma(m)$，以及关于预测速度/噪声向量的精确解析梯度 `grad_w` 与 `grad_l`。
  - **生命周期**：L6 训练偏好损失计算内核。
- **`ddpo_flow_grpo_loss`**（`fn`，`synop-framework` :: `synop_framework::rl::losses::diffusion_control::ddpo_flow_grpo_loss`）
  - **公式与不变量**：计算带有非对称边界 `[1 - clip_low, 1 + clip_high]` 的归一化单步加权裁剪 PPO/GRPO 代理损失、精确对数概率梯度（被裁剪时为 `0.0`，否则为 `-wt * ratio * adv`），以及基于 `KlEstimator::{K1, K2, K3}` 的可选参考 KL 惩罚。
  - **生命周期**：由 `FlowGrpoTrainer` 与 `VideoGrpoTrainer` 共享的 L6 训练（`rl::`）核心损失函数。
- **`GrpoGuardConfig`**、**`GrpoGuardRatioOutput`** 与 **`grpo_guard_regulated_ratio`**（`struct`、`struct`、`fn`，`synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`）
  - **字段与不变量**：`target_std: f64`（`0.2`，`> 0`）、`variance_eps: f64`（`1e-8`，`> 0`）、`eps_low: f64`（`0.2`，位于 `(0, 1)`）、`eps_high: f64`（`0.28`，`> 0`）、`center_log_ratios: bool`（`false`）、`always_normalize: bool`（`false` 表示仅在 $\sigma_t > \text{target\_std}$ 时施加阻尼）。`grpo_guard_regulated_ratio` 计算跨组均值/标准差、除数 `normalization_scale`、钳制后的调节对数比率（`[-20, 20]`）、`unclipped_ratios`、落在 `[1 - eps_low, 1 + eps_high]` 内的 `regulated_ratios` 以及 `clip_fraction`。
  - **生命周期**：L6 训练（`rl::`）方差调节守卫，用于防止扩散/流强化学习中的奖励作弊。
- **`FlowGrpoConfig` & `FlowGrpoTrainer<P: PolicyBackend>`**（多个 `struct`，`synop-framework` :: `synop_framework::rl::trainers::diffusion::flow_grpo`）
  - **字段与机制**：配置 `group_size`（`4`）、`ppo_epochs`（`1`）、`clip_low`/`clip_high`（`0.1`）、`kl_beta`（`0.02`）、`kl_estimator`（`K3`）、`advantage_kind: GrpoAdvantageKind`（`StandardGrpo`、`DrGrpo`、`Rloo`）以及 `video_early_step_boost: f32`（`1.0`）。可选启用 `with_grpo_guard(GrpoGuardConfig)` 将每个 `(group_id, t)` 切片路由至 `grpo_guard_regulated_ratio` 与 `guarded_flow_grpo_sample_loss`（将未裁剪梯度按 `1 / scale_t` 缩放），同时输出 `flow_grpo/grpo_guard_mean_scale` 与可选 `WeightSyncPort` 快照。
  - **生命周期**：L6 训练（`rl::`），面向 5D `[B, T, C, H, W]` 轨迹的统一 DDPO / Flow-GRPO / DanceGRPO / GRPO-Guard 训练器。
- **`VideoGrpoConfig` & `VideoGrpoTrainer<P: PolicyBackend>`**（多个 `struct`，`synop-framework` :: `synop_framework::rl::trainers::video::video_grpo`）
  - **字段与机制**：原生作用于 `SamplePayload::Video`（`VideoTrajectory`），配置 `temporal_smoothness_penalty: f64`（`0.1`）、`flicker_penalty: f64`（`0.2`）以及 `early_chunk_weight: f32`（对前半部分因果分块施加 `1.25` 倍权重）。在执行群组优势归一化（`StandardGrpo` / `DrGrpo` / `Rloo`）与 `ddpo_flow_grpo_loss` 之前，先从原始多轴奖励中减去 `video_temporal_consistency_loss`。
  - **生命周期**：L6 训练（`rl::`）视频原生 RL 训练器，支持可选 `WeightSyncPort`。
- **`video_temporal_consistency_loss`**（`fn`，`synop-framework` :: `synop_framework::distill::losses::video_temporal_consistency_loss`）
  - **公式**：在 `frame_latents: &[Vec<f32>]` 上计算 $w_1 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - z_t\|_2^2 + w_2 \cdot \operatorname{mean}_t \frac{1}{D}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$（一阶运动跳变惩罚 + 二阶抗闪烁加速度惩罚）。
  - **生命周期**：由 `VideoGrpoTrainer` 与 `SelfForcingVideoTrainer` 共享的 L6 训练正则项。

---

## 4. 图像与视频扩散主干、循环扩散与时空注意力

### 4.1 奠基性研究论文

25. **DiT** — William Peebles, Saining Xie (UC Berkeley / NYU), *"Scalable Diffusion Models with Transformers"*, ICCV 2023, [`arXiv:2212.09748`](https://arxiv.org/abs/2212.09748).
    - **核心洞见与数学原理**：以各向同性分块化视觉 Transformer 取代 U-Net 卷积主干，并通过 **AdaLN-Zero** 实现条件注入：零初始化投影层将 $\operatorname{SiLU}(c) \mapsto (\beta_1, \gamma_1, \alpha_1, \beta_2, \gamma_2, \alpha_2) \in \mathbb{R}^{6D}$，分别按 $\operatorname{LN}(x) \odot (1 + \gamma) + \beta$ 调制 LayerNorm、按 $x + \alpha \odot f(\cdot)$ 门控残差分支，保证初始化阶段精确满足恒等映射（`y == x`）。
26. **Stable Diffusion 3 (MMDiT)** — Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller et al. (Stability AI), *"Scaling Rectified Flow Transformers for High-Resolution Image Synthesis"*, ICML 2024, [`arXiv:2403.03206`](https://arxiv.org/abs/2403.03206).
    - **核心洞见与数学原理**：提出 **多模态扩散 Transformer（Multimodal Diffusion Transformer，MMDiT）** 双流模块，为视觉潜变量 token $A \in \mathbb{R}^{B \times S_a \times D}$ 与文本 token $B \in \mathbb{R}^{B \times S_b \times D}$ 维护各自独立的权重（AdaLN-Zero、QKV 投影、QK-RMSNorm、输出投影与 FFN），同时沿序列轴（$S_a + S_b$）拼接 $Q, K, V$ 执行联合双向注意力，并结合 logit-normal Rectified Flow 时间步采样与分辨率相关偏移调度。
27. **Wan 2.1 / Wan 2.2 MoE-DiT** — Wan Team (Alibaba Group), *"Wan: Open and Advanced Large-Scale Video Generative Models"*, 2025, [`arXiv:2503.20314`](https://arxiv.org/abs/2503.20314).
    - **核心洞见与数学原理**：将时间因果 3D 视频 VAE（严格左侧时间填充以杜绝未来帧泄漏，并支持流式分块解码）与 3D 管状分块化（tubelet-patchified）Flow DiT 结合，采用 3D 分解式 $(t, h, w)$ RoPE 与偏移 Rectified Flow（`shift = 5.0`）。Wan 2.2 进一步将架构扩展为双边界混合专家去噪（`boundary = 0.875`），分别特化高噪与低噪专家。
28. **Mobius (Latent Cycle Shift)** — Xiuli Bi, Jianfei Yuan, Bo Liu, Yong Zhang, Xiaodong Cun, Chi-Man Pun, Bin Xiao, *"Mobius: Text to Seamless Looping Video Generation via Latent Shift"*, 2025, [`arXiv:2502.20307`](https://arxiv.org/abs/2502.20307).
    - **核心洞见与数学原理**：无需重新训练即可消除视频扩散中的首尾循环接缝——在每个去噪步之前对视频潜张量沿帧轴施加循环移位 $f \mapsto (f + s_k) \bmod F$，并在速度预测后执行精确逆移位还原。
29. **Radial Attention** — Muyang Li, Haocheng Xi, Song Han, Yujun Lin, Xingyang Li (MIT), *"Radial Attention: $\mathcal{O}(n\log n)$ Sparse Attention with Energy Decay for Long Video Generation"*, 2025, [`arXiv:2506.19852`](https://arxiv.org/abs/2506.19852).
    - **核心洞见与数学原理**：利用跨时间距离 $\Delta t = |t_q - t_k|$ 的时空能量衰减规律，将允许的空间注意力带宽按对数规律衰减：$\operatorname{band}(\Delta t) = \max\!\big(1, \lfloor W_{\text{base}} / 2^{\lfloor\log_2(\Delta t + 1)\rfloor}\rfloor\big)$，从而将注意力复杂度从 $O(N^2)$ 降至 $O(N \log N)$。
30. **Sparse VideoGen2 (SVG2)** — Shuo Yang, Haocheng Xi, Yilong Zhao, Muyang Li, Jintao Zhang et al. (UC Berkeley / MIT / Stanford / Tsinghua), *"Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation"*, 2025, [`arXiv:2505.18875`](https://arxiv.org/abs/2505.18875).
    - **核心洞见与数学原理**：通过 $k$-means 对键 token 聚类，将语义相关 token 置换为连续块；随后根据查询与聚类中心的打分选取 top-$k$ 语义簇，执行致密化的块稀疏注意力，并将输出散射回原始 token 顺序。
31. **SageAttention2** — Jintao Zhang, Haofeng Huang, Pengle Zhang, Jia Wei, Jun Zhu, Jianfei Chen (Tsinghua), *"SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization"*, ICML 2025, [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958).
    - **核心洞见与数学原理**：利用 softmax 平移不变性 $\operatorname{softmax}(q (K - \bar{k})^\top) = \operatorname{softmax}(q K^\top)$，在进行低比特分块量化前先减去键的通道均值 $\bar{K}_c = \operatorname{mean}_t K_{t,c}$，消除注意力 logit 中严重的通道离群值量化误差。

### 4.2 已实现的 SynOP 对象

- **`ConditionedDiTConfig` & `ConditionedDiTBlock`**（多个 `struct`，`synop-nn` :: `synop_nn::diffusion_flow::dit`）
  - **字段与不变量**：`d_model`、`d_cond`、`n_heads`、`n_kv_heads`、`d_ff`、`cross_attn_kv_dim: Option<usize>`、`qk_norm`、`use_swiglu`、`mask_mode`、`pos_encoding`、`norm_eps`。`ada_ln_proj` 在构造时严格零初始化，确保模块初始状态精确为恒等映射（`y == x`）。实现 `Module` 与 `PortModule`（`PORT_HIDDEN`/`PORT_LATENT`/`PORT_INPUT` + `PORT_COND`/`PORT_TIMESTEP` + 可选 `PORT_ENCODER_KV`/`PORT_MASK`/`PORT_POSITION_IDS`），并完整传播 `ParamOverlay`（LoRA/量化）。
  - **生命周期**：L3 训练与推理服务核心 DiT 构建模块。
- **`MMDiTConfig` & `MMDiTBlock`**（多个 `struct`，`synop-nn` :: `synop_nn::multimodal_gen::mmdit`）
  - **字段与不变量**：包含双流 A（`ada_a`、`qkv_a`、可选按头维度的 `q_norm_a`/`k_norm_a`、`proj_a`、SwiGLU `mlp_{gate,up,down}_a`）与 B（`*_b`），两路均采用 AdaLN-Zero 初始化。`forward` 沿 $S_a + S_b$ 执行 100% 设备端驻留的 `cat_dim`，继而调用原生 L1 `sdpa` 与 `slice_dim` 拆分回两路。要求 `d_model % n_heads == 0`。
  - **生命周期**：用于 SD3、FLUX、AuraFlow 及音视频 DiT 的 L3 训练与推理服务双流多模态 DiT 模块。
- **`CausalConv3d`**（`struct`，`synop-nn` :: `synop_nn::multimodal_gen::video3d::CausalConv3d`）
  - **字段与不变量**：封装 `Conv3d`、`kernel_t` 与 `spatial_padding: [usize; 2]`。在调用 `conv3d` 前通过设备端驻留 `cat_dim` 严格于时间轴 `dim = 2` 的左侧（过去方向）补齐 `kernel_t - 1` 个零帧，保证在 5D `[N, C, T, H, W]` 张量上零未来帧泄漏。
  - **生命周期**：L3 训练与推理服务因果 3D 视频 VAE 编码器/解码器层。
- **`ConvTranspose3d`**（`struct`，`synop-nn` :: `synop_nn::multimodal_gen::video3d::ConvTranspose3d`）
  - **字段与不变量**：`weight: [C_in, C_out, kD, kH, kW]`、可选 `bias`、`stride`、`padding`、`output_padding: [usize; 3]`。采用工作窃取 CPU 并行策略在 `[N, C_in, D, H, W]` 上执行三维转置卷积。
  - **生命周期**：L3 训练与推理服务 3D 视频 VAE 解码器与体素上采样层。
- **`PatchEmbed3d` & `Unpatchify3d`**（多个 `struct`，`synop-nn` :: `synop_nn::multimodal_gen::video3d`）
  - **字段与不变量**：`patch_size: [pt, ph, pw]` 与线性层 `proj`。`PatchEmbed3d::forward` 执行设备端驻留的 8 阶 `reshape` + `permute_nd(&[0, 2, 4, 6, 1, 3, 5, 7])`，将 `[B, C, T, H, W]` 映射为 `(tokens: [B, gt*gh*gw, D], coords: Vec<[usize; 3]>)`，同时输出供 3D M-RoPE 使用的 `(t, h, w)` 网格坐标。`Unpatchify3d::forward` 则通过精确逆向 8 阶 `permute_nd(&[0, 4, 1, 5, 2, 6, 3, 7])` 还原为 5D 视频潜变量。
  - **生命周期**：L3 训练与推理服务视频 DiT 输入/输出管状分块编解码器。
- **`AudioVisualSyncBlock`**、**`ConvTranspose1d`** 与 **`SnakeActivation`**（多个 `struct`，`synop-nn` :: `synop_nn::multimodal_gen::audio_av`）
  - **字段与不变量**：`AudioVisualSyncBlock` 通过带有高斯相对时间对齐先验 $-\frac{(t_q - t_k)^2}{2\sigma^2}$（`temporal_sigma.max(1e-3)`）的双向残差交叉注意力同步视频 `[B, T_v, D]` 与音频 `[B, T_a, D]`。`ConvTranspose1d` 经由 `conv_transpose2d(H=1)` 实现设备端驻留 1D 转置卷积；`SnakeActivation` 按逐通道可学习参数 `alpha` 计算 $x + \frac{1}{\alpha}\sin^2(\alpha x)$。
  - **生命周期**：并置于 `multimodal_gen` 中的 L3 训练与推理服务音视频同步与神经声码器原语。
- **`LoopedDiTConfig` & `LoopedDiTBlock`**（多个 `struct`，`synop-nn` :: `synop_nn::looped_diffusion_mobius`）
  - **字段与不变量**：权重共享循环 DiT 模块，采用融合 L1 `adaln_rmsnorm` 与 `tanh` 有界残差门控（`gate_msa`、`gate_mlp`）、防止跨循环特征塌缩的 **自调制注意力（Self-Modulating Attention）**（`sigmoid(self_mod_gate(h_mod1)) * attn_raw`）、`zero_init_adaln`、SwiGLU/GELU FFN，以及 `forward_looped` / `forward_looped_with_overlay`（当 `collect_deep_supervision == true` 时收集全部 $K$ 个中间循环隐藏状态）。
  - **生命周期**：L3 训练（跨 $K$ 次权重绑定循环的深度监督）与推理服务（参数高效的迭代精化）。
- **`DualLoopStateCarry`**（`struct`，`synop-nn` :: `synop_nn::looped_diffusion_mobius::DualLoopStateCarry`）
  - **字段与不变量**：维护 `cur_norm`、`horiz_norm`、`vert_norm`（`RmsNorm`）以及 `horiz_gate_proj`、`vert_gate_proj`（`Linear(2D -> D)`）。`carry_step` 沿水平去噪步轴 $t$ 与垂直深度循环轴 $k$ 分别执行凸 sigmoid 插值 $\text{acc} + \sigma(W[\operatorname{norm}(\text{acc}); \operatorname{norm}(\text{prev})])\odot(\text{prev} - \text{acc})$，保证精确不动点保持与严格凸包有界性。
  - **生命周期**：面向双重迭代掩码与连续循环扩散的 L3 训练与推理服务状态传递桥接器。
- **`LatentCycleShiftSchedule`**（`struct`，`synop-nn` :: `synop_nn::looped_diffusion_mobius::LatentCycleShiftSchedule`）
  - **字段与不变量**：`num_frames: usize`（`> 0`）、`stride: usize`。`step_shift_offset` 使用防溢出 `u128` 算术计算 `(step_idx * stride) % num_frames`；`shift_frames` / `unshift_frames` 在 4D `[B, F, S, D]` 潜张量上调用 L1 `roll(ctx, x, ±k, 1)`，保证比特级精确往返可逆性 `unshift(shift(x, k), k) == x`。
  - **生命周期**：L3 推理服务（零参数免训练推理），当设置 `VideoGenRequest::cycle_shift_stride` 时由 `UniversalVideoGenEngine` 调用。
- **`SharedMemoryFfnPool`**、**`MobiusBackwardResidual`**、**`MobiusAttentionReasoner`**、**`MobiusDecoupledConfig`**、**`MobiusReasoningOutput`** 与 **`MobiusDecoupledBlock`**（多个 `struct`，`synop-nn` :: `synop_nn::looped_diffusion_mobius`）
  - **字段与不变量**：与循环扩散原语并置的知识-推理解耦架构。`SharedMemoryFfnPool` 持有一份可由 `Arc` 共享的 `SwiGluExpertBank`（`num_experts`，`1 <= top_k <= num_experts`），经由 `moe_topk_permute_fwd` / `moe_unpermute_combine_fwd` 路由，实现跨模块零参数复制。`MobiusBackwardResidual` 维护浅层锚点 + 轮转深层载体库（`capacity >= 1`，当 `capacity >= 2` 时锁定槽位 `0`），执行内容寻址软注意力与门控反向残差融合 $h + \sigma(W_g[h; c_{\text{mix}}])\odot W_p(c_{\text{mix}})$。`MobiusDecoupledBlock` 运行 `M = num_reasoners` 个独立的 `MobiusAttentionReasoner` 阶段，在 `num_loops >= 1` 个周期内查询唯一的 `SharedMemoryFfnPool` 并返回 `MobiusReasoningOutput`。
  - **生命周期**：与 L0 CUDA L2 持久锁定协同工作的 L3 训练与推理服务推理-记忆解耦原语。
- **`radial_spatiotemporal_attn`**（`fn`，`synop-compute` :: `synop_compute::multimodal_frontier_ops::radial_spatiotemporal_attn`）
  - **签名与不变量**：面向稠密 F32 `[B, H, N, D]` 查询 `Q` 与 `[B, H_kv, N, D]` 键值 `K, V`（`H % H_kv == 0`、`frames * spatial_tokens == N`），在 `NativeCuda`、`NativeCpu` 与 `HostBridged` 之间分发。应用 $\operatorname{band}(\Delta t) = \max(1, \text{base\_band\_width} \gg \lfloor\log_2(\Delta t + 1)\rfloor)$ 及可选 `causal_temporal` 掩码，返回 `(out, active_density)`。
  - **生命周期**：用于长视频 DiT 自注意力的 L1 训练与推理服务计算内核。
- **`svg2_semantic_block_sparse_attn`**（`fn`，`synop-compute` :: `synop_compute::multimodal_frontier_ops::svg2_semantic_block_sparse_attn`）
  - **签名与不变量**：校验 `1 <= top_k_clusters <= num_clusters <= N`；运行确定性跨步初始化的 Lloyd $k$-means（`kmeans_iters`），将 `K`/`V` 置换为聚类块，为每个查询路由至 `top_k_clusters` 个簇及其自身所属簇（确保 softmax 质量严格为正），再将输出散射回原位。当 `top_k_clusters == num_clusters` 时与精确稠密 SDPA 完全等价。
  - **生命周期**：用于推理服务与长上下文训练的 L1 计算内核。
- **`sage_smooth_quant_attn`**（`fn`，`synop-compute` :: `synop_compute::multimodal_frontier_ops::sage_smooth_quant_attn`）
  - **签名与不变量**：校验 `block_size >= 1` 与 `H % H_kv == 0`；减去键的通道均值 $\bar{K}_c$，按 `block_size` 分块将 `Q` 与 $K_{\text{smooth}}$ 对称量化至 INT8（`[-127, 127]`），并在 CPU 与 CUDA NVRTC 上执行带 FP32 值累加的稳定在线 softmax。
  - **生命周期**：用于高吞吐推理服务的 L1 量化注意力内核。
- **`ImageGenArchFamily`**、**`ImageGenCatalogEntry`**、**`ImageGenConfig`**、**`ImageGenRequest`**、**`ImageGenTelemetry`**、**`ImageGenOutput`**、**`ImageVae2d`** 与 **`UniversalImageGenEngine`**（`enum` + 多个 `struct`，`SynOP-Serve` :: `modalities::image_gen`，含目录辅助函数 `supported_image_gen_models`、`normalize_image_gen_model_type`、`lookup_image_gen_model`、`rgb_tensor_to_ppm_bytes`）
  - **架构覆盖范围**：在 4 个 `ImageGenArchFamily` 变体下收录 11 种模型：`MmDiTFlow`（`flux`、`sd3`、`auraflow`、`qwen_image`）、`CrossAttnDiT`（`dit`、`pixart`、`lumina`、`hunyuan_dit`）、`LatentUNet`（`sdxl`、`sd15`）以及 `LoopedDiTFlow`（`looped_dit`，直接接入 L3 `LoopedDiTBlock` + `FlowMapConditioner`）。内含兼容 AutoencoderKL 的 `ImageVae2d`、Diffusers + FLUX BFL/ComfyUI 权重方言规范化（`from_hf_dir`、`from_hf_dir_with_lora`）、`with_transport_formulation`、`with_step_cache_policy`（`DiffusionStepCacheRuntime`）以及 `forward_looped_deep_supervision`。
  - **生命周期**：外部 `SynOP-Serve` 纯推理引擎（依 `INV-5` 严格位于核心 crate 之外）。
- **`VideoGenArchFamily`**、**`VideoGenCatalogEntry`**、**`VideoGenConfig`**、**`VideoAttentionBackend`**、**`VideoGenRequest`**、**`I2vConditioning`**、**`VideoGenTelemetry`**、**`VideoGenOutput`**、**`CausalVideoVae3d`**、**`UniversalVideoGenEngine`** 与 **`RollingVideoStreamSession`**（多个 `enum` + `struct`，`SynOP-Serve` :: `modalities::video_gen`，含 `supported_video_gen_models`、`normalize_video_gen_model_type`、`lookup_video_gen_model`）
  - **架构覆盖范围**：在 3 个 `VideoGenArchFamily` 变体下收录 13 种视频架构：`SpatioTemporalFlowDiT`（`wan`、`wan2_2`、`wan2_2_moe`、`framepack`、`causvid`、`self_forcing`、`hunyuan_video`、`ltx_video`、`mochi`、`cosmos_predict`）、`ExpertAdaptiveVideoDiT`（`cogvideox`、`opensora`）以及 `ImageToVideoUNet3D`（`svd`）。暴露可选的 `VideoAttentionBackend::{DenseFlash, RadialSpatiotemporal, Svg2SemanticSparse, SageSmoothInt8}`、带流式时间分块（`temporal_tile_frames`）的 `CausalVideoVae3d`、经由 `DiffusionStepCacheRuntime` 的 TeaCache/TaylorSeer、Mobius `cycle_shift_stride`，以及由 L5 `RollingVideoKvCache` 驱动的 `RollingVideoStreamSession`。
  - **生命周期**：外部 `SynOP-Serve` 纯推理引擎（`generate_video`、`generate_i2v`、`generate_streaming_rolling_video`）。

---

## 5. 自回归因果视频生成与长时程上下文压缩打包

### 5.1 奠基性研究论文

32. **Diffusion Forcing** — Boyuan Chen, Diego Marti Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, Vincent Sitzmann (MIT), *"Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion"*, NeurIPS 2024, [`arXiv:2407.01392`](https://arxiv.org/abs/2407.01392).
    - **核心洞见与数学原理**：通过为序列 $x_{1:T}$ 中的每一帧 $f$ 分配独立的连续噪声水平 $t_f \in [0, 1]$，统一了下一 token 自回归预测与全序列扩散。推理时，过去上下文帧固定在低噪声 $t_{\text{ctx}}$，而新生成帧从 $t = 1 \to 0$ 逐步去噪，从而支持可变时程滚动生成与因果稳定化。
33. **CausVid** — Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, Xun Huang (MIT / Adobe), *"From Slow Bidirectional to Fast Autoregressive Video Diffusion Models"*, CVPR 2025, [`arXiv:2412.07772`](https://arxiv.org/abs/2412.07772).
    - **核心洞见与数学原理**：通过将因果学生模型的逐帧分数与双向教师分数（以及可选的在线 DMD 假分数评判器偏移）对齐，把缓慢的双向视频扩散教师蒸馏为带 KV 缓存的快速少步因果自回归学生模型。
34. **Vid2World** — Siqiao Huang et al., *"Vid2World: Crafting Video Diffusion Models to Interactive World Models"*, 2025, [`arXiv:2505.14357`](https://arxiv.org/abs/2505.14357).
    - **核心洞见与数学原理**：借助因果化改造与 **因果动作引导（causal action guidance）**——令学生模型由动作引发的分数偏移 $(s_{\text{student}} - s_{\text{student},\varnothing})$ 匹配缩放后的教师动作增量 $\gamma_a (s_{\text{teacher}} - s_{\text{teacher},\varnothing})$——将预训练非因果视频扩散模型转化为动作条件交互式世界模型。
35. **Self-Forcing** — Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, Eli Shechtman (Adobe / UT Austin), *"Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion"*, NeurIPS 2025, [`arXiv:2506.08009`](https://arxiv.org/abs/2506.08009).
    - **核心洞见与数学原理**：训练期间不再以真值教师强制帧为条件，而是以**学生自身先前生成的因果分块**为条件展开后续分块，并在自滚动轨迹上施加整体 DMD 分布匹配与跨分块接缝连续性正则，从而消除自回归视频扩散中的训练-测试暴露偏差。
36. **FramePack** — Lvmin Zhang, Shengqu Cai, Muyang Li, Gordon Wetzstein, Maneesh Agrawala (Stanford), *"Packing Input Frame Context in Next-Frame Prediction Models for Video Generation"*, 2025, [`arXiv:2504.12626`](https://arxiv.org/abs/2504.12626).
    - **核心洞见与数学原理**：无论视频时长如何增长，都将 Transformer 上下文长度限制在 $O(1)$：以 $1\times$ 分辨率保留锚点汇聚帧（sink frames）与最近窗口帧，同时通过几何多步幅池化层级（$s \in [2, 4, 8, \dots]$）压缩越发久远的中间历史帧，确保活跃 token 总数永不超出硬性显存预算。

### 5.2 已实现的 SynOP 对象

- **`FramePackConfig`**（`struct`，`synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackConfig`）
  - **字段与不变量**：`num_sink_frames`、`recent_window_frames`、`compression_strides: Vec<usize>`（每项 `>= 2`）、`max_total_context_tokens`（`> 0`）、`tokens_per_frame`（`> 0`）。`validate()` 强制执行防溢出的可满足性校验 `max_total_context_tokens >= (num_sink_frames + recent_window_frames).max(1) * tokens_per_frame`；`tokens_at_level(level)` 对 `level >= 1` 计算 `tokens_per_frame.div_ceil(stride).max(1)`。
  - **生命周期**：L5 纯推理服务配置（`INV-5`）。
- **`VideoFrameSlot` & `RollingVideoContextStats`**（多个 `struct`，`synop-serve` :: `synop_serve::exec::multimodal_runtime`）
  - **字段**：`VideoFrameSlot` 追踪 `frame_idx`、Diffusion Forcing 逐帧 `noise_level_t`（$\ge 0$）、`compression_level`（`0` = 1x 未压缩，`1..=L` = 池化层级）、`token_count` 与池化后的 `features: Vec<f32>`。`RollingVideoContextStats` 报告 `total_frames_seen`、`active_frames_stored`、`active_context_tokens`、`compression_ratio` 与 `mean_active_noise_t`。
  - **生命周期**：L5 推理服务逐帧 KV 槽位与上下文遥测结构。
- **`FramePackContextCompressor`**（`struct`，`synop-serve` :: `synop_serve::exec::multimodal_runtime::FramePackContextCompressor`）
  - **方法与机制**：`compress_frame` 按步幅 `compression_strides[level - 1]` 跨 `[tokens_per_frame, feat_dim]` 行（或连续特征块）执行确定性 `f64` 累加均值池化。`pack_middle_frames` 从最新到最旧将剩余中间 token 预算分配至由细到粗的池化层级，随后恢复时间先后顺序。
  - **生命周期**：L5 推理服务分层视频 KV 压缩器。
- **`RollingVideoKvCache`**（`struct`，`synop-serve` :: `synop_serve::exec::multimodal_runtime::RollingVideoKvCache`）
  - **方法与不变量**：维护固定的 `sink_history`、`non_sink_history` 与按时间排序的有界 `active_slots`。`push_frame` 强制校验严格递增的 `frame_idx`、有限且 `>= 0` 的 `noise_level_t`，以及即使超过 $10{,}000+$ 帧仍受 `max_total_context_tokens` 约束的 $O(1)$ 重建开销。`update_frame_noise` 在帧去噪过程中原地更新既有帧的 Diffusion Forcing 噪声水平 $t_f$。`rewind_to_frame(frame_idx)` 原子截断历史回滚至 `frame_idx`，支持交互式世界模型的精确分支与回溯。
  - **生命周期**：同时嵌入 `UniversalVideoGenEngine`（`RollingVideoStreamSession`）与 `UniversalWorldModelEngine` 的 L5 纯推理服务运行时。
- **`CausVidConfig`**、**`ActionGuidanceScores`**、**`CausVidStepOutput`**、**`causvid_world_distill_step`** 与 **`CausVidWorldDistillTrainer`**（多个 `struct` + `fn`，`synop-framework` :: `synop_framework::distill::causvid`）
  - **字段与公式**：`CausVidConfig` 保存 `score_matching_weight`（`1.0`）、`dmd_weight`（`0.5`）、`normalize_dmd`（`true`）、`action_guidance_weight`（`0.25`）、`action_guidance_scale`（`1.0`）以及几何衰减系数 `frame_weight_decay`（`1.0`，严格 `> 0`）。`causvid_world_distill_step` 计算逐帧归一化权重 $w_f$、可选 DMD 偏移 $s_{\text{eff}} = s_{\text{teacher}} - \lambda_{\text{dmd}}(s_{\text{fake}} - s_{\text{teacher}}) / \text{norm}_f$、可选 Vid2World 动作引导一致性损失 $\frac{1}{D}\|(s_{\text{stud}} - s_{\text{stud},\varnothing}) - \gamma_a(s_{\text{teach}} - s_{\text{teach},\varnothing})\|_2^2$，以及精确解析梯度 `d_student_score` 与 `d_student_uncond_score`。`CausVidWorldDistillTrainer::step_world_distill` 追踪累积帧数与滑动损失并触发回调。
  - **生命周期**：L6 训练（`distill::`）双向到因果视频及交互式世界模型蒸馏器。
- **`SelfForcingVideoItem`**、**`SelfForcingConfig`** 与 **`SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`**（多个 `struct`，`synop-framework` :: `synop_framework::distill::self_forcing`）
  - **字段与机制**：`SelfForcingVideoItem` 提供逐分块的 `chunk_noises`、`chunk_diff_noises`、独立的 Diffusion Forcing `chunk_timesteps` 以及共享 `prompt_conditioning`。`SelfForcingConfig` 额外提供 `boundary_continuity_weight`（`0.1`）与可选的 `grad_horizon_chunks`（在长时程下将梯度截断至末尾 $H$ 个分块）。`SelfForcingVideoTrainer::train_step` 以学生自身先前生成的分块 $k - 1$ 为条件自回归展开分块 $k$，在自滚动分块上更新在线假分数评判器，计算因果 DMD 分数匹配梯度与跨分块接缝连续性梯度 $\frac{2 w_b}{D}(c_k - c_{k-1})$，屏蔽超出 `grad_horizon_chunks` 的早期分块，更新 `GeneratorBackend` 并按需触发 `WeightSyncPort`。
  - **生命周期**：L6 训练（`distill::`）因果自回归视频蒸馏器。

---

## 6. 多模态视觉-语言效率优化：InternVL3.5 与 InternVideo2.5/3

### 6.1 奠基性研究论文

37. **InternVL3.5** — Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui et al. (Shanghai AI Lab / OpenGVLab), *"InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency"*, 2025, [`arXiv:2508.18265`](https://arxiv.org/abs/2508.18265).
    - **核心洞见与数学原理**：提出三项正交的效率与推理支柱：
      1. **视觉分辨率路由器（Visual Resolution Router，ViR）**：将 2D ViT 图像块网格划分为 $s \times s$ 空间组（默认 $2 \times 2$），结合可学习线性门控与局部空间方差对图像块复杂度打分，保留 top-$\rho$（`high_res_ratio`）高复杂度组的全 $1\times$ 分辨率（$s^2$ 个 token），并将平滑背景组合并为每组 1 个均值池化 token。
      2. **解耦视觉-语言部署（Decoupled Vision-Language Deployment，DvD）**：借助内容哈希去重（`modality_hash`）与 token 预算批打包，将异步 ViT 编码队列与 LLM 预填充/解码队列解耦，避免队头阻塞。
      3. **级联强化学习（Cascade RL）**：在共享累积 KL 预算与经校准的 KL 惩罚交接机制下，将 **阶段 1 离线偏好优化**（DPO/MPO）串联至 **阶段 2 在线群组相对强化学习**（GRPO）。
38. **InternVideo2.5** — Yi Wang, Xinhao Li, Ziang Yan, Yinan He, Jiashuo Yu et al. (Shanghai AI Lab / OpenGVLab), *"InternVideo2.5: Empowering Video MLLMs with Long and Rich Context Modeling"*, 2025, [`arXiv:2501.12386`](https://arxiv.org/abs/2501.12386).
    - **核心洞见与数学原理**：提出面向长上下文视频多模态大语言模型的 **分层 Token 压缩（Hierarchical Token Compression，HiCo）**：以较细空间粒度（`keyframe_spatial_stride`）保留周期性关键帧，同时在时间（`temporal_stride`）与空间（`spatial_stride`）两个维度上对关键帧间隔段进行池化压缩，并为每个层级附加可学习的层级嵌入，随后经 RMSNorm 残差投影输出。

### 6.2 已实现的 SynOP 对象

- **`VisualRoutingOutput` & `VisualResolutionRouter`**（多个 `struct`，`synop-vision` :: `synop_vision::multimodal_routers`）
  - **字段与不变量**：`d_model`（`> 0`）、`merge_stride`（`>= 2`，默认 `2`）、`high_res_ratio`（位于 `[0.0, 1.0]`）、`variance_weight`（`>= 0.0`，默认 `1.0`）、`router_gate: Linear(d_model -> 1)`。`forward_route` 接收稠密 F32 4D `[B, H, W, D]` 块网格（对不可整除边界执行边缘复制），按组计算 `f64` 均值与空间方差，以 `gate_logits[g] + variance_weight * group_vars[g]` 打分，确定性地选取 top-`k_high` 组（按组索引打破平局），按空间顺序输出 `[B, S_routed, D]` 并返回 `VisualRoutingOutput { tokens, group_high_res_flags, raw_token_count, routed_token_count, compression_ratio }`。实现 `Module`。
  - **生命周期**：L3 训练（可训练的 `router_gate`）与推理服务（接入 `UniversalMllmEngine::encode_image_with_vir`）。
- **`HiCoCompressionStats` & `HierarchicalVideoCompressor`**（多个 `struct`，`synop-vision` :: `synop_vision::multimodal_routers`）
  - **字段与不变量**：`d_model`、`temporal_keyframe_stride`、`keyframe_spatial_stride`（默认 `1`）、`temporal_stride`、`spatial_stride`（均 `>= 1`）、可学习 `keyframe_tier_emb` 与 `context_tier_emb`（`[d_model]`）、`out_norm: RmsNorm`、`out_proj: Linear`。`forward_compress` 按时间顺序处理 5D `[B, T, H, W, D]` 视频网格中的关键帧（`t % temporal_keyframe_stride == 0`）与上下文分箱段，执行 `f64` 时空均值池化 + 层级嵌入 + 残差 `out_proj(out_norm(x))`，并返回 `(DenseTensor [B, S_compressed, D], HiCoCompressionStats)`。实现 `Module`。
  - **生命周期**：L3 训练与推理服务（接入 `UniversalMllmEngine::encode_video_with_hico`）。
- **`VisionEncodeTicket`**、**`DvDTelemetry`** 与 **`DecoupledVisionPrefillPipeline`**（多个 `struct`，`synop-serve` :: `synop_serve::exec::multimodal_runtime`）
  - **字段与不变量**：`VisionEncodeTicket` 封装 `req_id`、`modality_hash`、`raw_patch_count`（`> 0`）、`routed_token_count`（`> 0`）、`resolution_compression_ratio` 以及有限非空的 `embeddings`。`DecoupledVisionPrefillPipeline` 维护以 `modality_hash` 为键的有界 FIFO 淘汰 `vision_cache`（`DEFAULT_CACHE_CAPACITY = 1024`）及异步 `ready_queue`。`submit_cached_for_request` 在缓存命中时完全跳过 ViT 执行；`submit_vision_encoded` 对唯一编码结果去重并缓存；`pop_ready_for_prefill(max_tokens_budget)` 按 FIFO 顺序打包满足预算的票据，同时延后超长队头票据以消除队头阻塞；`telemetry()` 返回 `DvDTelemetry`。
  - **生命周期**：L5 纯推理服务运行时（`INV-5`）。
- **`CascadeRlStage`**、**`CascadeTransitionPolicy`**、**`CascadeRlConfig`**、**`CascadeKlHandoff`**、**`CascadeOfflineStepOutput`**、**`CascadeOnlineStepOutput`**、**`CascadeRlTelemetry`** 与 **`CascadeRlOrchestrator`**（多个 `enum` + `struct`，`synop-framework` :: `synop_framework::rl::trainers::llm::cascade_rl`）
  - **字段与不变量**：`CascadeRlStage::{OfflinePreference, OnlineGrpo}` 与 `CascadeTransitionPolicy::{Either, Both}`。`CascadeRlConfig` 强制校验 `dpo_beta > 0`、`min_offline_steps >= 1`、`total_kl_budget > 0`（`1.0`）、`offline_kl_budget_fraction in (0, 1)`（`0.4`）、`0 <= online_kl_beta_initial <= online_kl_beta_max`（`0.04..0.5`）、`clip_low in (0, 1)`（`0.2`）、`clip_high > 0`（`0.28`）、`kl_estimator: KlEstimator`（`K3`）以及 `use_dr_grpo`。`step_offline_preference` 调用 `alignment::losses::dpo_loss`，追踪阶段 1 KL 消耗，并在满足步数、边际差或离线 KL 上限条件时生成 `CascadeKlHandoff` 回执以校准 `initial_online_kl_beta`。`step_online_grpo` 运行 `rl::losses::grpo_loss_masked`，当剩余在线预算跌破已分配预算的 50% 时自适应收紧 KL beta。
  - **生命周期**：L6 训练（`rl::`）多阶段偏好到强化学习编排器，清晰桥接 `alignment::` 与 `rl::`。
- **`MllmArchFamily`**、**`VisionTowerKind`**、**`MmProjectorKind`**、**`AudioTowerKind`**、**`MllmCatalogEntry`**、**`MllmConfig`**、**`VisionTower`**、**`MmProjector`**、**`AudioTower`**、**`VirEncodedVisionOutput`**、**`HiCoEncodedVideoOutput`**、**`DvdSubmissionReceipt`**、**`DvdPrefillResult`** 与 **`UniversalMllmEngine`**（多个 `enum` + `struct`，`SynOP-Serve` :: `modalities::mllm`，含 `compute_image_modality_hash`、`merge_multimodal_embeddings`、`build_multimodal_radix_key`）
  - **架构覆盖范围**：服务 20 种 HuggingFace MLLM 架构，覆盖 `DynamicRotaryVlm`（`qwen2_vl`、`qwen2_5_vl`、`qwen3_vl`、`qwen3_5`、`pixtral`、`kimi_vl`）、`SigLipVlm`（`paligemma`、`gemma3_mm`、`idefics3`、`smolvlm`、`llava_next`、`minicpm_v`）、`ClipVlm`（`llava`、`internvl`、`internvl3_5`、`internvideo3`、`molmo`）以及 `OmniMultimodal`（`phi4_multimodal`、`qwen2_5_omni`、`qwen3_omni`）。针对 `internvl3_5` / `internvideo3` 自动初始化 L3 `VisualResolutionRouter` 与 `HierarchicalVideoCompressor`，并将 RFC 7693 BLAKE2b-256 `ModalityHash` 摘要接入 L5 `DecoupledVisionPrefillPipeline`（`submit_image_dvd`、`submit_video_dvd`、`run_dvd_prefill_batch`）以及构建于 `UniversalLlmEngine` 之上的前缀缓存 `RadixEdgeKey` 合并流程。
  - **生命周期**：外部 `SynOP-Serve` 纯推理引擎。

---

## 7. 交互式世界模型与表征空间动力学

### 7.1 奠基性研究论文

39. **V-JEPA 2 / V-JEPA 2-AC** — Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes et al. (Meta FAIR), *"V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"*, 2025, [`arXiv:2506.09985`](https://arxiv.org/abs/2506.09985).
    - **核心洞见与数学原理**：在大规模视频上于表征空间预训练联合嵌入预测架构（规避像素空间重建），随后后训练动作条件 3D-RoPE 时空预测器（**V-JEPA 2-AC**）预测未来潜状态 $\hat{z}_{t+1:t+H} = P_\phi(z_t, a_{t:t+H-1})$。通过终态潜空间 L1 能量对候选开环动作序列打分，实现零样本目标条件模型预测控制（MPC）：
      $$E(a_{0:H-1}) = \frac{1}{N}\big\|\hat{z}_{t+H}(a_{0:H-1}) - z_{\text{goal}}\big\|_1.$$
40. **DreamerV3** — Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, Timothy Lillicrap (Google DeepMind / University of Toronto), *"Mastering Diverse Domains through World Models"*, Nature 2025, [`arXiv:2301.04104`](https://arxiv.org/abs/2301.04104).
    - **核心洞见与数学原理**：学习包含确定性循环状态、1% 均匀混合下界分类随机潜变量（unimix categorical stochastic latents，防止零概率塌缩）、free-bits 平衡 KL 动力学损失 $\max(b_{\text{free}}, \operatorname{KL}(q \| p))$ 与 symlog 奖励/价值预测器的循环状态空间模型（RSSM）。利用 $\lambda$-回报纯粹在潜空间想象轨迹（时域 $H$）上训练 Actor-Critic：
      $$R_t^\lambda = r_t + \gamma c_t \Big((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda\Big).$$
41. **Cosmos World Foundation Model** — Niket Agarwal, Arslan Ali et al. (NVIDIA), *"Cosmos World Foundation Model Platform for Physical AI"*, 2025, [`arXiv:2501.03575`](https://arxiv.org/abs/2501.03575).
    - **核心洞见与数学原理**：将因果 3D 视觉分词器与以自我/机器人动作及提示词为条件的 Diffusion-Forcing / Rectified-Flow 时空 DiT 相结合，面向物理 AI 执行未来世界仿真。
42. **DIAMOND** — Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, François Fleuret (University of Geneva / Edinburgh / Microsoft), *"Diffusion for World Modeling: Visual Details Matter in Atari"*, NeurIPS 2024, [`arXiv:2405.12399`](https://arxiv.org/abs/2405.12399).
    - **核心洞见与数学原理**：证明以历史观测与动作为条件的连续扩散世界模型能够保留对长时程交互式博弈及 RL 策略训练至关重要的细粒度视觉细节。
43. **Genie** — Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi et al. (Google DeepMind), *"Genie: Generative Interactive Environments"*, ICML 2024, [`arXiv:2402.15391`](https://arxiv.org/abs/2402.15391).
    - **核心洞见与数学原理**：结合时空离散视频分词器（VQ/FSQ）、将帧间变化量化为离散潜在动作的无监督潜在动作模型（Latent Action Model，LAM）以及自回归动力学 Transformer，生成交互式可游玩推演。
44. **IRIS** — Vincent Micheli, Eloi Alonso, François Fleuret (University of Geneva), *"Transformers are Sample-Efficient World Models"*, ICLR 2023, [`arXiv:2209.00588`](https://arxiv.org/abs/2209.00588).
    - **核心洞见与数学原理**：借助 VQ-VAE 将每帧编码为离散 token 序列，再通过因果 Transformer 预测后续帧 token、奖励及回合终止信号，从而将交互式环境建模为自回归离散 token 序列。

### 7.2 已实现的 SynOP 对象

- **`ActionConditionedDynamicsConfig` & `ActionConditionedDynamics`**（多个 `struct`，`synop-nn` :: `synop_nn::world_physical`）
  - **字段与不变量**：`d_latent`、`d_action`、`d_cond`、`n_heads`、`d_ff`（均 `> 0`）、`with_reward_head: bool`、`norm_eps`。将连续动作（`[B, d_action]` 或沿时域池化的 `[B, H, d_action]`）经 `action_in -> SiLU -> action_out` 编码，融合可选 `extra_cond`/`timestep`，通过 AdaLN-Zero `ConditionedDiTBlock` 调制 3D `[B, S, d_latent]` 潜变量 token，并可选地经均值池化 `reward_head` 预测标量奖励。实现 `Module`、`PortModule`（`PORT_LATENT`、`PORT_ACTION` -> `PORT_LATENT`、`PORT_OUTPUT`、可选 `PORT_REWARD`）以及 `ParamOverlay`。
  - **生命周期**：L3 训练与推理服务模型无关潜空间世界状态转移模块。
- **`ActionHeadMode`**、**`ActionSafetyConfig`** 与 **`ContinuousActionHead`**（`enum`、`struct`、`struct`，`synop-nn` :: `synop_nn::world_physical`）
  - **字段与不变量**：`ActionHeadMode::{DirectRegression, FlowVelocity}`。`ActionSafetyConfig` 强制执行 `GATE-07` FP32/FP64 精度约束（拒绝 FP16/BF16/INT8 执行器输出）、`enforce_finite`（拒绝 `NaN`/`Inf`）、相对于 `prev_proprio`（`PORT_PROPRIO`）及跨越规划时域 $h = 0 \dots H - 1$ 的可选逐自由度 `max_delta_per_step` 变化率钳制，以及经由 `enforce_on_chunk` 实施的 `[min_bounds, max_bounds]` 工作空间硬限幅。`ContinuousActionHead::denoise_action_chunk` 在最终安全钳制之前通过 `NoiseFlowScheduler` 运行确定性 L0 `Philox4x32` Rectified Flow / Diffusion 积分。实现 `Module` 与 `PortModule`。
  - **生命周期**：桥接世界模型与 VLA 策略的 L3 训练与推理服务连续控制动作头。
- **`Vjepa3dPredictorBlock`**（`struct`，`synop-vision` :: `synop_vision::multimodal_routers::Vjepa3dPredictorBlock`）
  - **字段与不变量**：`d_model`、`action_dim`、`num_heads`、`d_ff`（`d_model % num_heads == 0`，供 3D-RoPE 使用的偶数 `head_dim`）、`rope_theta`（`10_000.0`，`> 0`）、`causal: bool`（`true`）、`action_proj -> SiLU -> action_gate` 广播条件注入、Pre-RMSNorm + Q/K/V/O + L1 `partial_mrope` 3D $(T, H, W)$ RoPE + `sdpa` + SwiGLU FFN。暴露 `forward_predict`、`forward_predict_at_step`、`forward_predict_with_overlay`、多步自回归 `rollout_latent_plan`（`[B, H_plan, action_dim] -> Vec<DenseTensor>`）以及计算与 `goal_latent` 精确平均 L1 潜距离的 `mpc_goal_l1_energy`。实现 `Module` 与 `PortModule`。
  - **生命周期**：嵌入于 `UniversalWorldModelEngine` 的 L3 训练与推理服务表征空间预测器。
- **`DreamerConfig` & `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`**（多个 `struct`，`synop-framework` :: `synop_framework::rl::trainers::world::dreamer`）
  - **字段与机制**：`DreamerConfig` 配置 `train: TrainConfig`、`world_model_lr`（`3e-4`）、`batch_size`（`16`）、`learning_starts`（`16`）、`imagination_horizon`（`8`）、`gamma`（`0.99`）、`lambda`（`0.95`）。`DreamerTrainer::train_step` 执行：(1) 将真实 `Env` 交互转移收集至 `ReplayBuffer`；(2) 当 `replay.len() >= learning_starts.max(batch_size)` 时更新世界模型动力学/重建/奖励/继续预测头；(3) 通过 `world.imagine_rollouts` 想象潜空间轨迹；(4) 计算 `dreamer_lambda_returns` 与优势 `r - v`；(5) 纯粹在想象空间内更新 Actor-Critic，同时记录 `dreamer/{total_loss,world_model_loss,dynamics_kl,actor_loss,critic_loss,real_step_reward,env_steps}`。
  - **生命周期**：L6 训练（`rl::`）基于模型的世界模型强化学习训练器。
- **`dreamer_lambda_returns` & `world_dynamics_kl_loss`**（多个 `fn`，`synop-framework` :: `synop_framework::rl::losses::multimodal_world`）
  - **公式与不变量**：`dreamer_lambda_returns` 在 `f64` 精度下执行带完整有限性校验的反向递推 $R_t^\lambda = r_t + \gamma \cdot \operatorname{clamp}(c_t, 0, 1)\cdot ((1 - \lambda) V_{t+1} + \lambda R_{t+1}^\lambda)$。`world_dynamics_kl_loss` 计算带 free-bits 下界的分类分布 KL 散度 $\max(\text{free\_bits}, \sum_i e^{\ell_{\text{post},i}}(\ell_{\text{post},i} - \ell_{\text{prior},i}))$。
  - **生命周期**：用于 DreamerV3/Dyna 世界模型的 L6 训练损失/回报原语。
- **`WorldModelArchFamily`**、**`WorldModelCatalogEntry`**、**`WorldModelConfig`** 与 **`UniversalWorldModelEngine`**（`enum` + 多个 `struct`，`SynOP-Serve` :: `modalities::world_model`，含 `supported_world_models`、`lookup_world_model_entry`）
  - **架构覆盖范围**：在 3 个 `WorldModelArchFamily` 变体下服务 11 种世界动作模型（World Action Model）架构：
    1. `DiffusionForcingWorld`（`cosmos_world`、`diamond`、`oasis`、`gaia`、`framepack`、`causvid`、`self_forcing`），基于 `ComposableKvCache` 与可选 L5 `RollingVideoKvCache`。
    2. `AutoregressiveTokenWorld`（`genie2`、`iris`），结合 L1 `fsq_quantize` / `rvq_quantize` 码本与精确 `fork_sequence` 树分支。
    3. `LatentDynamicsPredictor`（`vjepa2_ac`、`dreamerv3`），由 $O(1)$ `RecurrentStatePool`（`causal_conv1d_silu` + `gated_deltanet_recurrence`）及可选 L3 `Vjepa3dPredictorBlock` 支撑。
  - **运行时能力**：在每次 `step_world` 调用上强制实施 L4 `ActionSafetyBounds`；追踪每会话 `WorldLatentSlot`；支持 $O(1)$/D2D 写时拷贝 `fork_world_session`、`snapshot_world_session`、`restore_world_session`、`rewind_world_rolling_kv`、`vjepa3d_zero_shot_goal_mpc` 以及零泄漏树/MPC 规划器（`plan_best_action_sequence`、`plan_best_flat_action_chunks`、`plan_cem_action_sequence`）。
  - **生命周期**：外部 `SynOP-Serve` 交互式仿真与规划引擎。

---

## 8. 视觉主干网络、空间算子、数据增强与 3D 神经渲染

### 8.1 奠基性研究论文

45. **ResNet** — Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research), *"Deep Residual Learning for Image Recognition"*, CVPR 2016, [`arXiv:1512.03385`](https://arxiv.org/abs/1512.03385).
    - **核心洞见与数学原理**：将深层网络重构为学习残差映射 $\mathcal{F}(x) = \mathcal{H}(x) - x$ 并引入恒等跳跃连接 $y = x + \mathcal{F}(x)$，消除任意深度堆叠中的优化退化问题。
46. **ViT** — Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai et al. (Google Research), *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, ICLR 2021, [`arXiv:2010.11929`](https://arxiv.org/abs/2010.11929).
    - **核心洞见与数学原理**：通过跨步卷积将图像 $[N, C, H, W]$ 划分为互不重叠的 $P \times P$ 图像块并展平为 $[N, (H/P)(W/P), D]$ token 序列，再送入 Pre-Norm 多头自注意力与 GELU MLP 处理。
47. **CaiT / LayerScale** — Hugo Touvron, Matthieu Cord, Alexandre Sablayrolles, Gabriel Synnaeve, Hervé Jégou (Meta FAIR / Sorbonne), *"Going deeper with Image Transformers"*, ICCV 2021, [`arXiv:2103.17239`](https://arxiv.org/abs/2103.17239).
    - **核心洞见与数学原理**：将每个残差分支的输出乘以初始化为极小常数（如 $10^{-6}$）的逐通道可学习对角向量 $\gamma \in \mathbb{R}^C$，从而稳定深层视觉 Transformer 与卷积网络的训练。
48. **Swin Transformer** — Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo (Microsoft Research Asia), *"Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"*, ICCV 2021, [`arXiv:2103.14030`](https://arxiv.org/abs/2103.14030).
    - **核心洞见与数学原理**：将自注意力限制在局部 $M \times M$ 非重叠窗口（`W-MSA`）内并引入可学习 2D 相对位置偏置表 $B \in \mathbb{R}^{(2M-1)^2 \times H}$，与循环移位窗口（`SW-MSA`）交替执行，从而以关于图像像素数的线性复杂度实现跨窗口交互。
49. **ConvNeXt** — Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, Saining Xie (FAIR / UC Berkeley), *"A ConvNet for the 2020s"*, CVPR 2022, [`arXiv:2201.03545`](https://arxiv.org/abs/2201.03545).
    - **核心洞见与数学原理**：融合大卷积核（$7 \times 7$）深度可分离卷积、通道置后 `LayerNorm`、$4\times$ 倒残差瓶颈逐点 `Linear -> GELU -> Linear` 以及 `LayerScale` 残差门控，对残差卷积网络进行现代化重构。
50. **Deformable DETR** — Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang, Jifeng Dai (SenseTime / USTC / CUHK), *"Deformable DETR: Deformable Transformers for End-to-End Object Detection"*, ICLR 2021, [`arXiv:2010.04159`](https://arxiv.org/abs/2010.04159).
    - **核心洞见与数学原理**：以 **多尺度可变形注意力（Multi-Scale Deformable Attention，`MSDeformAttn`）** 替代平方级稠密注意力，跨 $L$ 个多尺度特征图仅在参考点 $p_q$ 周围的 $P$ 个学习采样偏移位置通过双线性网格插值聚合特征：
      $$\operatorname{MSDeformAttn}(z_q, \hat{p}_q, \{x^l\}_{l=1}^L) = \sum_{m=1}^{M} W_m \left[\sum_{l=1}^{L}\sum_{k=1}^{P} A_{mlqk} \cdot W'_m x^l\!\big(\phi_l(\hat{p}_q) + \Delta p_{mlqk}\big)\right].$$
51. **FPN** — Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, Serge Belongie (FAIR / Cornell), *"Feature Pyramid Networks for Object Detection"*, CVPR 2017, [`arXiv:1612.03144`](https://arxiv.org/abs/1612.03144).
    - **核心洞见与数学原理**：通过 $1 \times 1$ 横向通道投影、自顶向下 $2\times$ 双线性上采样相加与 $3 \times 3$ 抗混叠平滑卷积，构建兼具强语义与多尺度分辨率的特征金字塔 $\{P_2, P_3, \dots\}$。
52. **SENet** — Jie Hu, Li Shen, Samuel Albanie, Gang Sun, Enhua Wu (Momenta / Oxford), *"Squeeze-and-Excitation Networks"*, CVPR 2018, [`arXiv:1709.01507`](https://arxiv.org/abs/1709.01507).
    - **核心洞见与数学原理**：经由空间全局平均池化（`squeeze`）与瓶颈门控 $\sigma(W_2\,\text{act}(W_1\,\operatorname{GAP}(x)))$（`excitation`）动态重标定通道响应。
53. **EfficientNet** — Mingxing Tan, Quoc V. Le (Google Brain), *"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"*, ICML 2019, [`arXiv:1905.11946`](https://arxiv.org/abs/1905.11946).
    - **核心洞见与数学原理**：堆叠移动倒残差瓶颈（`MBConv`）模块（`1x1 expand -> depthwise conv -> Squeeze-and-Excitation -> 1x1 project`，并在满足 `stride == 1 && C_in == C_out` 时加入条件残差跳跃连接）。
54. **Spatial Transformer Networks / Mask R-CNN / GIoU** — Max Jaderberg, Karen Simonyan, Andrew Zisserman, Koray Kavukcuoglu (DeepMind), *"Spatial Transformer Networks"*, NeurIPS 2015, [`arXiv:1506.02025`](https://arxiv.org/abs/1506.02025); Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick (FAIR), *"Mask R-CNN"*, ICCV 2017, [`arXiv:1703.06870`](https://arxiv.org/abs/1703.06870) (`RoIAlign`); Hamid Rezatofighi, Nathan Tsoi, JunYoung Gwak, Amir Sadeghian, Ian Reid, Silvio Savarese, *"Generalized Intersection over Union: A Metric and A Loss for Bounding Box Regression"*, CVPR 2019, [`arXiv:1902.09630`](https://arxiv.org/abs/1902.09630).
    - **核心洞见与数学原理**：确立可微双线性空间采样（`grid_sample_2d`）、无量化误差的双线性 RoI 池化（`roi_align_2d`）以及面向非重叠边界框仍保持有效梯度的广义交并比损失 $\mathcal{L}_{\text{GIoU}} = 1 - \left(\text{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}\right)$。
55. **Mixup / CutMix / Random Erasing** — Hongyi Zhang, Moustapha Cisse, Yann N. Dauphin, David Lopez-Paz (FAIR), *"mixup: Beyond Empirical Risk Minimization"*, ICLR 2018, [`arXiv:1710.09412`](https://arxiv.org/abs/1710.09412); Sangdoo Yun, Dongyoon Han, Seong Joon Oh, Sanghyuk Chun, Junsuk Choe, Youngjoon Yoo (Clova AI), *"CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features"*, ICCV 2019, [`arXiv:1905.04899`](https://arxiv.org/abs/1905.04899); Zhun Zhong, Liang Zheng, Guoliang Kang, Shaozi Li, Yi Yang, *"Random Erasing Data Augmentation"*, AAAI 2020, [`arXiv:1708.04896`](https://arxiv.org/abs/1708.04896).
    - **核心洞见与数学原理**：通过图像-标签凸插值（$\tilde{x} = \lambda x_i + (1 - \lambda) x_j$）、按面积比例混合标签的矩形空间块替换以及随机遮挡掩码，对视觉分类器施加正则化。
56. **3D Gaussian Splatting (3DGS)** — Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis (Inria / MPII), *"3D Gaussian Splatting for Real-Time Radiance Field Rendering"*, SIGGRAPH 2023 (ACM TOG), [`arXiv:2308.04079`](https://arxiv.org/abs/2308.04079).
    - **核心洞见与数学原理**：将场景表示为各向异性 3D 高斯集合 $(\mu_i, \Sigma_i = R_i S_i S_i^\top R_i^\top, c_i, \alpha_i)$，经 EWA 泼溅将协方差投影至 2D（$\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$），按深度由前至后排序并合成颜色 $C = \sum_i c_i \alpha'_i \prod_{j < i}(1 - \alpha'_j)$，同时通过基于梯度的克隆与低不透明度剪枝自适应演化场景拓扑。
57. **NeRF** — Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng (UC Berkeley / Google / UCSD), *"NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"*, ECCV 2020, [`arXiv:2003.08934`](https://arxiv.org/abs/2003.08934).
    - **核心洞见与数学原理**：将连续 3D 坐标映射至体密度 $\sigma \ge 0$ 与颜色 $c \in [0, 1]^3$，并通过离散发射-吸收体渲染求积沿相机光线合成像素颜色：
      $$T_i = \exp\!\left(-\sum_{j < i} \sigma_j \delta_j\right), \qquad \alpha_i = 1 - \exp(-\sigma_i \delta_i), \qquad \hat{C} = \sum_i T_i \alpha_i c_i + T_{\text{end}} c_{\text{bg}}.$$
58. **Instant-NGP** — Thomas Müller, Alex Evans, Christoph Schied, Alexander Keller (NVIDIA), *"Instant Neural Graphics Primitives with a Multiresolution Hash Encoding"*, SIGGRAPH 2022 (ACM TOG), [`arXiv:2201.05989`](https://arxiv.org/abs/2201.05989).
    - **核心洞见与数学原理**：以 $L$ 层多分辨率空间哈希表（`[L, T, F]`）替代深层位置编码 MLP：在按几何级数递增的网格分辨率 $N_l = \lfloor N_{\min} b^l \rfloor$ 上使用素数异或哈希 $h(x, y, z) = (x \oplus y\pi_2 \oplus z\pi_3) \bmod T$ 与三线性插值提取特征，再送入紧凑的 2 层密度/RGB MLP。
59. **PointNet & PointNet++** — Charles R. Qi, Hao Su, Kaichun Mo, Leonidas J. Guibas (Stanford), *"PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"*, CVPR 2017, [`arXiv:1612.00593`](https://arxiv.org/abs/1612.00593); Charles R. Qi, Li Yi, Hao Su, Leonidas J. Guibas, *"PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space"*, NeurIPS 2017, [`arXiv:1706.02413`](https://arxiv.org/abs/1706.02413).
    - **核心洞见与数学原理**：通过共享逐点 MLP 与对称最大池化实现置换不变点集学习（`PointNet`），并进一步拓展为分层结构（`PointNet++`），其集合抽象层（Set Abstraction）融合了 **最远点采样（Farthest Point Sampling，FPS）**、度量空间 **球查询（Ball Query）** 局部邻域分组、相对坐标编码 $[p_j - p_c \| f_j]$、共享 MLP 以及逐中心点最大池化。

### 8.2 已实现的 SynOP 对象

- **`ResidualBlock`**（`struct`，`synop-nn` :: `synop_nn::module::ResidualBlock`）
  - **字段与机制**：包装任意装箱模块 `Box<dyn UnaryModule>`（`inner`），在 `forward_train`（自动微分 `Tape::add`）、`forward_infer` 与 `forward_infer_with_overlay` 中计算 `x + inner(x)`，并完整转发 `Module` 参数与黎曼流形域信息。
  - **生命周期**：L3 训练与推理服务通用 ResNet 残差跳跃包装器。
- **`PatchEmbed2d` & `VitVisionBlock`**（多个 `struct`，`synop-vision` :: `synop_vision::blocks::transformer`）
  - **字段与机制**：`PatchEmbed2d` 执行跨步 `Conv2d(k=P, s=P)` + 设备端驻留 `permute_nd(&[0, 2, 3, 1])`，输出 `[N, (H/P)(W/P), embed_dim]`。`VitVisionBlock` 实现 Pre-LayerNorm ViT / DINOv2 / EVA-02 注意力（`sdpa`、`LayerScale2d` `ls1`/`ls2`、GELU MLP），支持 `Module`、`PortModule` 及实时 `ParamOverlay`（`forward_tokens_with_overlay`）。
  - **生命周期**：L3 训练与推理服务视觉 Transformer 原语。
- **`LayerScale2d`**（`struct`，`synop-vision` :: `synop_vision::blocks::conv::LayerScale2d`）
  - **字段与机制**：初始化为 `init_value`（如 `1e-6`）的可学习 `[channels]` 向量 `gamma`，同时支持 NCHW（`forward_nchw`）与 token 尾维（`forward_last_dim`）广播缩放。实现 `Module`。
  - **生命周期**：用于 ViT 与 ConvNeXt 的 L3 训练与推理服务残差稳定化原语。
- **`SwinTransformerBlock`**（`struct`，`synop-vision` :: `synop_vision::blocks::transformer::SwinTransformerBlock`）
  - **字段与不变量**：`dim % num_heads == 0`、`window_size`、`shift_size`、`norm1`/`norm2`、`qkv`、`proj`、可学习 `rel_pos_bias_table: [(2*Ws - 1)^2, num_heads]` 以及 GELU MLP（`fc1`、`fc2`）。`forward_nhwc` 执行 100% 设备端驻留的 `cyclic_shift_2d_tensor`、`window_partition_2d_tensor`、基于 `index_select` 的相对偏置注意力、`window_reverse_2d_tensor` 与逆向循环移位。实现 `Module` 与 `PortModule`。
  - **生命周期**：L3 训练与推理服务分层窗口视觉 Transformer 模块。
- **`SwinWindowAttention`**、**`AxialAttentionConfig`** 与 **`AxialAttention`**（多个 `struct`，`synop-nn` :: `synop_nn::spatial_attn`）
  - **字段与机制**：`SwinWindowAttention` 将 `UniversalAttention`（`PositionEncodingKind::RelativeBias2D`）与 L1 `cyclic_shift_2d_tensor` 及 `window_partition_2d_tensor` / `window_reverse_2d_tensor` 组合。`AxialAttention` 经由基于 `UniversalAttention` 实例的设备端驻留 `permute_nd`，将 2D `[B, H, W, C]` 注意力分解为 $O(HW(H + W))$（`forward_2d`），将 3D `[B, T, H, W, C]` 注意力分解为 $O(THW(T + H + W))$（`forward_3d`，支持可选 `causal_time`）。
  - **生命周期**：L3 训练与推理服务空间/时空注意力模块。
- **`ConvNeXtBlock`**（`struct`，`synop-vision` :: `synop_vision::blocks::conv::ConvNeXtBlock`）
  - **字段与机制**：深度可分离 `Conv2d`（`groups = channels`，如 $7 \times 7$）、通道置后 `LayerNorm`、倒残差瓶颈 `pwconv1 -> GELU -> pwconv2`，以及通过设备端驻留 `permute_nd` 完成的 `LayerScale2d` 残差相加。同时支持 4D NCHW（`forward_nchw_with_overlay`）以及经由带 `ParamOverlay` 的 `PortModule` 处理重塑后的 2D token 网格。
  - **生命周期**：L3 训练与推理服务 ConvNeXt 主干模块。
- **`MSDeformAttnConfig`**、**`MultiScaleDeformableAttention`**、**`ms_deform_attn_core_f32`** 与 **`ms_deform_attn_core_bwd_f32`**（多个 `struct` + `fn`，`synop-nn` :: `synop_nn::spatial_attn`）
  - **字段与不变量**：`d_model % n_heads == 0`、`n_levels`、`n_points > 0`；包含可学习的 `value_proj`、`sampling_offsets`（`d_model -> H*L*P*2`）、`attention_weights`（`d_model -> H*L*P`，沿 `L*P` 执行 softmax 归一化）以及 `output_proj`。`ms_deform_attn_core_f32` 执行零填充双线性采样（`align_corners = false`：`ix = loc_x * W - 0.5`），`ms_deform_attn_core_bwd_f32` 提供精确解析梯度 `(d_value, d_sampling_locations, d_attention_weights)`。
  - **生命周期**：L3 训练（解析前向/反向）与推理服务多尺度可变形注意力。
- **`FeaturePyramidNetwork`**（`struct`，`synop-vision` :: `synop_vision::blocks::conv::FeaturePyramidNetwork`）
  - **字段与机制**：每一金字塔层均包含 `lateral_convs`（$1 \times 1$）与 `output_convs`（$3 \times 3$）；`forward_pyramid_with_overlay` 借助 L1 `interpolate_2d(Bilinear, false)` + `add` 自粗至细融合特征。实现 `Module` 与 `PortModule`（`c2, c3, ... -> p2, p3, ...`）。
  - **生命周期**：L3 训练与推理服务多尺度检测/分割颈部网络。
- **`SqueezeExcite2d` & `MbConvBlock`**（多个 `struct`，`synop-vision` :: `synop_vision::blocks::conv`）
  - **字段与机制**：`SqueezeExcite2d` 执行 `mean_dim` GAP -> `fc_reduce -> SiLU -> fc_expand -> Sigmoid` 通道门控。`MbConvBlock` 执行 `conv_expand (1x1) -> SiLU -> conv_dw (groups=mid) -> SiLU -> SqueezeExcite2d -> conv_project (1x1)`，在满足 `stride == 1 && in_channels == out_channels` 时启用残差跳跃连接，支持 `Module`、`PortModule` 与 `ParamOverlay`。
  - **生命周期**：L3 训练与推理服务 EfficientNet / MobileNetV3 模块。
- **空间视觉算子**（多个 `fn` + `enum`，`synop-vision::ops` 重导出自 `synop_compute::domains::vision` 与 `synop_compute::vision_ext_ops`）：
  - `roi_align_2d`：精确 Mask R-CNN 双线性 `RoIAlign`（支持 `aligned` 半像素偏移，CPU 并行 + CUDA NVRTC `synop_roi_align_2d_f32`）。
  - `grid_sample_2d` & `GridPaddingMode`：可配置边界填充模式的可微空间变换器双线性采样。
  - `box_iou_matrix` / `box_iou_matrix_tensor`、`nms_2d`、`giou_loss_boxes`：目标检测成对 IoU、贪心非极大值抑制与广义 IoU 回归损失。
  - `window_partition_2d` / `window_partition_2d_tensor`、`window_reverse_2d` / `window_reverse_2d_tensor`、`cyclic_shift_2d` / `cyclic_shift_2d_tensor`：Swin 窗口划分与 2D 循环移位内核。
  - `interpolate_2d` / `interpolate_2d_bwd` & `pad_2d` / `pad_2d_bwd`：支持 `NativeCpu` / `NativeCuda` / `HostBridged` 可插拔分发且带解析反向传播的 2D 空间重采样与填充算子。
  - **生命周期**：由训练与推理服务视觉模型共享的 L1 计算内核。
- **`PadMode`**、**`VisionTransformOp`**、**`VisionPipeline`** 与 **`VisionTransforms`**（多个 `enum` + `struct`，`synop-vision` :: `synop_vision::transforms`）
  - **变体与方法**：采用确定性 Philox 子种子（`PhiloxKey::from_seed_domain(_, RngDomain::DROPOUT)`）的可组合 `torchvision.transforms.v2` / `timm` 数据增强管线。提供 `horizontal_flip_nchw`、`vertical_flip_nchw`、`random_horizontal_flip_nchw`、`random_vertical_flip_nchw`、`pad_nchw`（`PadMode::{Constant, Reflect, Edge}`，经由 L1 `pad_2d` 实现零拷贝快速路径）、`center_crop_nchw`、`random_crop_nchw`、`random_resized_crop_nchw`（双线性）、`color_jitter_nchw`（BT.601 亮度对比度 + 精确 RGB $\leftrightarrow$ HSV 色调偏移）、`random_erasing_nchw`、`normalize_image_nchw` 以及 `mixup_cutmix_batch`（返回 `(mixed_images, mixed_soft_labels, effective_lambda)`）。
  - **生命周期**：训练数据增强与推理服务预处理。
- **`CameraIntrinsics`**、**`ProjectedSplatSet`**、**`gaussian_3d_project_splats`**、**`gaussian_splat_rasterize_fwd`**、**`gaussian_splat_rasterize_bwd` / `gaussian_splat_rasterize_bwd_tensor`** 与 **`GaussianSplat3dScene`**（多个 `struct` + `fn`，`synop-3d` :: `synop_3d::{ops, gs3d}`，内核位于 `synop_compute::domains::rendering`）
  - **字段与不变量**：`GaussianSplat3dScene` 存储可学习参数 `means3d: [N, 3]`、`log_scales: [N, 3]`、`quats_wxyz: [N, 4]`、`sh_dc: [N, 3]` 与 `opacity_logits: [N]`。`gaussian_3d_project_splats` 计算 EWA 透视投影 $\Sigma_{2\text{D}} = J W \Sigma_{3\text{D}} W^\top J^\top + 0.3 I$、SH-0 颜色 `sh_dc * 0.2820948 + 0.5`，以及 IEEE-754 全序由前至后深度排序（`f32::total_cmp`，剔除 `tz <= 0.1` 或 `det <= 1e-8`；严格可失败变体 `try_gaussian_3d_project_splats` 拒绝 `NaN`/`Inf`）。`render_camera` 调用 `gaussian_splat_rasterize_fwd`，`backward_raster` 暴露解析梯度 `(d_means2d, d_conics, d_colors, d_opacities)`，`densify_and_prune` 对超过 `grad_threshold` 的高斯执行克隆（将 `log_scales` 缩小 `-0.2`），同时剪枝 $\sigma(\text{opacity}) < \text{min\_opacity}$ 的高斯。实现带 `ParamOverlay` 的 `Module` 与 `PortModule`。
  - **生命周期**：L1 内核 + L3 可微 3D 场景优化（训练）与实时视角渲染（推理服务）。
- **`HashGridConfig`**、**`hash_grid_encode_fwd`**、**`hash_grid_encode_bwd`**、**`nerf_volume_render_fwd` / `nerf_volume_render_fwd_tensor`**、**`nerf_volume_render_bwd` / `nerf_volume_render_bwd_tensor`** 与 **`InstantNgpNerfModel`**（多个 `struct` + `fn`，`synop-3d` :: `synop_3d::{ops, nerf}`，内核位于 `synop_compute::domains::rendering`）
  - **字段与不变量**：`HashGridConfig` 配置 `num_levels`（`8`）、`table_size`（`4096`）、`feat_dim`（`2`）、`base_resolution`（`8`）、`per_level_scale`（`1.5`），并通过 `level_resolutions()` 计算 $\lfloor N_0 s^l \rfloor$。`hash_grid_encode_fwd` 与 `hash_grid_encode_bwd` 运行于 CUDA NVRTC（`atomicAdd` 散射累加）或无锁逐层 CPU 线程，采用素数异或哈希（`2_654_435_761`、`805_459_861`）。`InstantNgpNerfModel` 将 `hash_table: [L, T, F]` 与 `mlp_fc1 -> ReLU -> mlp_out` 耦合以输出 `softplus` 密度 $\sigma$ 与 `sigmoid` RGB（`query_points_with_overlay`），并提供体渲染光线求积（`render_rays`）及解析反向钩子（`backward_hash_grid`、`backward_volume_render`）。实现 `Module` 与 `PortModule`。
  - **生命周期**：L1 内核 + L3 可微 NeRF 训练与新视角合成推理服务。
- **`PointNet2SetAbstraction`**（`struct`，`synop-3d` :: `synop_3d::pointnet::PointNet2SetAbstraction`）与 **`ball_query_gpu` / `scatter_sum_gpu`**（多个 `fn`，`synop-3d::ops`）
  - **字段与机制**：`num_centroids`、`radius`、`max_samples`、`coord_dim`、`in_feat_dim`、`out_dim`、`mlp_1: Linear(coord_dim + in_feat_dim -> hidden_dim)`、`mlp_2: Linear(hidden_dim -> out_dim)`。`forward_infer` 依次执行确定性 `synop_tensor::farthest_point_sampling`、`synop_tensor::ball_query` 分组（空槽位默认回退至中心点）、相对坐标做差 `p_j - p_c`、`mlp_1 -> ReLU -> mlp_2` 以及对称逐中心点最大池化，返回 `(centroid_coords, pooled_features, centroid_indices)`。实现 `Module`。
  - **生命周期**：L3 训练与推理服务 3D 点云编码器层。

---

## 论文到实现对象总交叉索引矩阵

| 领域 | 经验证论文（arXiv ID） | 主要 SynOP Crate 与模块路径 | 关键经验证对象 |
| :--- | :--- | :--- | :--- |
| **1. 流匹配与扩散求解器** | DDPM (`2006.11239`), iDDPM (`2102.09672`), DDIM (`2010.02502`), CFG (`2207.12598`), EDM (`2206.00364`), DPM-Solver (`2206.00927`), DPM-Solver++ (`2211.01095`), Input Perturb (`2301.11706`), Flow Matching (`2210.02747`), Rectified Flow (`2209.03003`) | `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `NoiseFlowScheduler`, `NoiseScheduleKind`, `PredictionType`, `VarianceType`, `NoiseInjectionConfig`, `FlowChurnConfig`, `DiffusionStepOptions`, `integrate_schedule_curve`, `SinusoidalTimestepEmbed`, `cfg_combine`, `multi_cfg_combine`, `TransportFormulation`, `FlowMapConditioner`, `ImageGenSchedulerKind`, `shift_flow_timestep` |
| **2. 蒸馏与步级缓存** | MeanFlow (`2505.13447`), Shortcut (`2410.12557`), SCFM (`2510.17858`), sCM (`2410.11081`), DMD (`2311.18828`), DMD2 (`2405.14867`), TeaCache (`2411.19108`), TaylorSeer (`2503.06923`) | `synop_framework::distill::{mean_flow, shortcut_scfm, scm, dmd, losses}`, `synop_nn::looped_diffusion_mobius`, `synop_serve::exec::multimodal_runtime` | `MeanFlowTrainer`, `mean_flow_step`, `ShortcutScfmTrainer`, `shortcut_scfm_step`, `ScmTrainer`, `scm_consistency_loss`, `DmdTrainer`, `dmd_score_matching_grad`, `dmd2_gan_critic_loss`, `FeatureCacheForecaster`, `TaylorSeerForecaster`, `DiffusionCachePolicy`, `DiffusionStepCacheRuntime` |
| **3. 奖励、对齐与流强化学习** | ReFL (`2304.05977`), DRaFT (`2309.17400`), Diffusion-DPO (`2311.12908`), DDPO (`2305.13301`), Flow-GRPO (`2505.05470`), DanceGRPO (`2505.07818`), GRPO-Guard (`2510.22319`) | `synop_framework::{distill::refl, alignment::diffusion_dpo, rl::trainers::{diffusion::flow_grpo, video::video_grpo}}` | `DifferentiableReward`, `ReflTrainer`, `refl_direct_reward_loss`, `DiffusionDpoTrainer`, `diffusion_dpo_loss`, `ddpo_flow_grpo_loss`, `FlowGrpoTrainer`, `GrpoGuardConfig`, `grpo_guard_regulated_ratio`, `VideoGrpoTrainer`, `video_temporal_consistency_loss` |
| **4. 主干网络、循环与视频注意力** | DiT (`2212.09748`), SD3 MMDiT (`2403.03206`), Wan 2.1/2.2 (`2503.20314`), Mobius Shift (`2502.20307`), Radial Attn (`2506.19852`), SVG2 (`2505.18875`), SageAttention2 (`2411.10958`) | `synop_compute::multimodal_frontier_ops`, `synop_nn::{diffusion_flow, multimodal_gen, looped_diffusion_mobius}`, `SynOP-Serve::modalities::{image_gen, video_gen}` | `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `ConvTranspose3d`, `PatchEmbed3d`, `Unpatchify3d`, `AudioVisualSyncBlock`, `LoopedDiTBlock`, `DualLoopStateCarry`, `LatentCycleShiftSchedule`, `SharedMemoryFfnPool`, `MobiusBackwardResidual`, `MobiusDecoupledBlock`, `radial_spatiotemporal_attn`, `svg2_semantic_block_sparse_attn`, `sage_smooth_quant_attn`, `UniversalImageGenEngine`, `UniversalVideoGenEngine` |
| **5. 因果视频与上下文打包** | Diffusion Forcing (`2407.01392`), CausVid (`2412.07772`), Vid2World (`2505.14357`), Self-Forcing (`2506.08009`), FramePack (`2504.12626`) | `synop_serve::exec::multimodal_runtime`, `synop_framework::distill::{causvid, self_forcing}` | `FramePackConfig`, `VideoFrameSlot`, `FramePackContextCompressor`, `RollingVideoKvCache`, `CausVidWorldDistillTrainer`, `causvid_world_distill_step`, `SelfForcingVideoTrainer` |
| **6. InternVL3.5 与 InternVideo** | InternVL3.5 (`2508.18265`), InternVideo2.5 (`2501.12386`) | `synop_vision::multimodal_routers`, `synop_serve::exec::multimodal_runtime`, `synop_framework::rl::trainers::llm::cascade_rl`, `SynOP-Serve::modalities::mllm` | `VisualResolutionRouter`, `HierarchicalVideoCompressor`, `VisionEncodeTicket`, `DecoupledVisionPrefillPipeline`, `CascadeRlOrchestrator`, `CascadeKlHandoff`, `UniversalMllmEngine`, `VisionTower`, `MmProjector`, `AudioTower` |
| **7. 交互式世界模型** | V-JEPA 2 (`2506.09985`), DreamerV3 (`2301.04104`), Cosmos (`2501.03575`), DIAMOND (`2405.12399`), Genie (`2402.15391`), IRIS (`2209.00588`) | `synop_nn::world_physical`, `synop_vision::multimodal_routers`, `synop_framework::rl::trainers::world::dreamer`, `SynOP-Serve::modalities::world_model` | `ActionConditionedDynamics`, `ContinuousActionHead`, `ActionSafetyConfig`, `Vjepa3dPredictorBlock`, `DreamerTrainer`, `dreamer_lambda_returns`, `world_dynamics_kl_loss`, `UniversalWorldModelEngine` |
| **8. 视觉主干与 3D 渲染** | ResNet (`1512.03385`), ViT (`2010.11929`), CaiT (`2103.17239`), Swin (`2103.14030`), ConvNeXt (`2201.03545`), Deformable DETR (`2010.04159`), FPN (`1612.03144`), SENet (`1709.01507`), EfficientNet (`1905.11946`), STN (`1506.02025`), Mask R-CNN (`1703.06870`), GIoU (`1902.09630`), Mixup (`1710.09412`), CutMix (`1905.04899`), Random Erasing (`1708.04896`), 3DGS (`2308.04079`), NeRF (`2003.08934`), Instant-NGP (`2201.05989`), PointNet (`1612.00593`), PointNet++ (`1706.02413`) | `synop_nn::{module, spatial_attn}`, `synop_vision::{blocks, ops, transforms}`, `synop_3d::{gs3d, nerf, pointnet, ops}` | `ResidualBlock`, `PatchEmbed2d`, `VitVisionBlock`, `LayerScale2d`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `ConvNeXtBlock`, `MultiScaleDeformableAttention`, `FeaturePyramidNetwork`, `SqueezeExcite2d`, `MbConvBlock`, `roi_align_2d`, `grid_sample_2d`, `giou_loss_boxes`, `VisionPipeline`, `VisionTransforms`, `GaussianSplat3dScene`, `InstantNgpNerfModel`, `PointNet2SetAbstraction` |
