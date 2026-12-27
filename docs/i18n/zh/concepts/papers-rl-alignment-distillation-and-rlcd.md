# 研究论文与实现对象百科全书 — 第 5 卷：通用强化学习（全部 31 个活跃训练器）、偏好对齐、知识/深度蒸馏与校准 System-1 决策（RLCD）

:::tldr
- **严格的 Layer-6 四路分区（`synop-framework`）** | 全部 **31 个活跃训练器** 被划分为四个互不重叠、完全互斥的模块：`supervised::`（**1** 个训练器）、`alignment::`（**4** 个训练器）、`distill::`（**11** 个训练器）与 `rl::`（**15** 个训练器），并由共享的 `rl::space`、`rl::spi`、`rl::advantage`、`rl::losses` 与 `runtime::` 原语提供底层支撑。
- **闭环校准 System-1 决策（`synop-serve` + `synop-framework`）** | Layer 5（`exec::decision`）以零训练代码依赖的方式执行零额外解码步的前缀无关 `CandidateSuffixTrie` 打分、阻尼 Newton-Raphson `TemperatureScaler` 校准以及 `EscalationPolicy` 门控；Layer 6（`rl::calibrated_decision`）则直接结合严格恰当评分规则、平滑列表级间隔、冻结参考 KL 锚定以及精确字典树边反向传播来训练决策策略。
- **经验证的文献锚定** | 每一个训练器、优势估计器、损失内核、SPI trait、运行时权重同步桥接器、Layer 5 决策原语以及 C99 FFI 符号（`crates/synop-ffi/src/{rl,rl_trainers,serve/decision}`）均逐一映射至其经验证的原始研究文献（共 **66 篇经验证参考文献**）。
:::

---

## 1. 严格的 Layer-6 四路分区与 System-1 校准决策架构

后训练（post-training）管线常常将四种在数学本质上截然不同的学习范式混杂在同一个不加区分的“RL”命名空间之下：最大似然模仿学习（`SFT`）、静态离线偏好优化（`DPO`/`IPO`/`SimPO`/`ORPO`/`KTO`/`RM`）、教师分布/速度场/直接奖励匹配（`OPD`/`Depth`/`DMD`/`sCM`/`MeanFlow`/`Shortcut`/`Self-Forcing`/`CausVid`/`ReFL`），以及真正的环境/rollout 交互式强化学习（`PPO`/`GRPO`/`Agentic`/`Cascade`/`Flow-GRPO`/`Video-GRPO`/`AudioLM-GRPO`/`DQN`/`SAC`/`MAPPO`/`Dreamer`/`Robotics-Chunk-PPO`/`ReinFlow`/`FQL`）。

`synop-framework` 在编译期强制实施严格的四路模块边界（`#![forbid(unsafe_code)]`），并与完全解耦的 Layer 5 推理运行时（`synop-serve::exec::decision`，零 Layer 6 训练代码导入）协同工作：

```mermaid
flowchart TD
    FOUND["Layer-6 共享基础设施: rl::space (载荷类型) | rl::spi (Traits 与回放缓冲区) | runtime:: (重分片, HotSwap, LoRA-Disable Ref, UnifiedHub)"]

    SUP["supervised:: (1 个活跃训练器) | 纯 MLE 补全掩码交叉熵: SftTrainer"]
    ALIGN["alignment:: (4 个活跃训练器) | 静态离线偏好与 RM: DpoTrainer | RewardTrainer | DiffusionDpoTrainer | AudioLmDpoTrainer"]
    DIST["distill:: (11 个活跃训练器) | 分布、速度、深度与直接奖励匹配: OpdTrainer | DepthDistillationTrainer | DmdTrainer | ScmTrainer | MeanFlowTrainer | ShortcutScfmTrainer | AudioLmOpdTrainer | OfflineStreamingConsistencyTrainer | SelfForcingVideoTrainer | CausVidWorldDistillTrainer | ReflTrainer"]
    RL["rl:: (15 个活跃训练器) | 纯强化学习 (PG, Cascade, 离策略, MARL, 世界模型, 扩散/音频/机器人): PpoTrainer | GrpoTrainer | AgenticGrpoTrainer | CascadeRlOrchestrator | FlowGrpoTrainer | VideoGrpoTrainer | AudioLmGrpoTrainer | EnvPpoTrainer | SacTrainer | DqnTrainer | MappoTrainer | DreamerTrainer | RoboticsChunkPpoTrainer | ReinFlowTrainer | FlowQlearningTrainer"]

    FOUND --> SUP
    FOUND --> ALIGN
    FOUND --> DIST
    FOUND --> RL

    TRIE["Layer 5: CandidateSuffixTrie (前缀无关 Arena 字典树)"]
    PRIM["Layer 5: DecisionPrimitive (Binary | Choice | OrdinalScore)"]
    TEMP["Layer 5: TemperatureScaler (基于 u = ln T 的 Newton-Raphson) 与 CalibrationMetrics"]
    GATE["Layer 5: EscalationPolicy 与 DecisionGateTelemetry (原子审计)"]
    S1["FastAccept (System-1 零额外步判决)"]
    S2["EscalateSystem2 (完整深度推理 / CoT)"]
    RLCD["Layer 6: rl::calibrated_decision (RLCD 恰当评分 + 字典树反向传播)"]
    SYNC["runtime::HotSwapWeightSync 与 UnifiedHubWeightSync (原子切换)"]

    TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"所有边界均通过"| S1
    GATE -->|"任一边界违背"| S2
    S1 -->|"记录结果与验证器反馈"| RLCD
    S2 -->|"真实标签 / 软教师目标"| RLCD
    RLCD -->|"校准策略更新"| SYNC
    RL -->|"在线策略更新"| SYNC
    SYNC -->|"更新后的 WeightBank / AdapterSlot"| TRIE
```

### 为什么四个模块彼此严格互斥

| Layer-6 模块 | 活跃训练器数量 | 学习信号与随机优化结构 | 明确的边界准则 |
| :--- | :---: | :--- | :--- |
| **`supervised::`** | **1** | 真实目标 Token 序列；纯补全掩码最大似然估计（MLE）。 | 零奖励信号、零偏好对、零教师分布、零重要性采样比率。 |
| **`alignment::`** | **4** | 静态离线偏好对 $(y_w \succ y_l)$ 或非成对二元合意性标记 $(y, \pm)$，外加两两比较奖励模型。 | 闭式隐式奖励或 Bradley-Terry 似然；零在线 rollout 探索，零 TD 价值自举（bootstrapping）。 |
| **`distill::`** | **11** | 稠密教师 logits/对数概率、分数批判器（score-critic）向量场、ODE 速度自一致性，或可直接微分求导的奖励函数。 | 直接通过解析梯度最小化显式散度或速度/奖励目标；不使用 REINFORCE/PPO 似然比估计或 MDP 价值批判器。 |
| **`rl::`** | **15** | 来自验证器、奖励模型或交互式环境的标量奖励；策略梯度重要性比率、组内基线、Bellman TD 回溯或潜空间世界模型想象。 | 仅限纯强化学习（包括 `CascadeRlOrchestrator`，其第 1 阶段调用 `alignment::losses::dpo_loss` 仅作为带 KL 预算的预热交接，用于衔接第 2 阶段在线 GRPO）。 |

---

## 2. 通用空间、载荷类型、SPI 与共享运行时基础设施

### 2.1 领域多态空间与载荷类型（`crates/synop-framework/src/rl/space.rs`）

`synop_framework::rl::space` 并非为每种模态重复搭建训练器基础设施，而是定义了一套强类型的统一载荷层级，完整覆盖文本 LLM、多轮工具智能体、5D 图像/视频潜变量、多码本 RVQ 语音语言模型、经典控制、CTDE 多智能体控制、机器人动作分块（action chunks）与潜空间世界模型：

| Rust 对象 | 职责与领域语义 | 关键字段 / 辅助方法 |
| :--- | :--- | :--- |
| `ActionSpace` | 跨离散、连续、Token 与潜变量领域的统一且经校验的动作空间描述符。 | `Discrete(usize)`、`Box { low, high }`、`TokenSequence { vocab_size, max_len }`、`LatentTensor { shape: [usize; 5] }`；`validate()`、`dim()`。 |
| `ObservationSpace` | 支持向量、视觉、视频、Token 与多模态字典输入的统一观测空间描述符。 | `Vector(usize)`、`Image([C, H, W])`、`Video([T, C, H, W])`、`Tokens { max_len }`、`Hybrid(Vec<String>)`；`flat_dim()`。 |
| `Action` | 传递给 `Env` / `VecEnv` / `MultiAgentEnv` 的具体策略采样动作。 | `Discrete(usize)`、`Continuous(Vec<f32>)`、`Tokens(Vec<u32>)`；强类型访问器 `as_discrete`、`as_continuous`、`as_tokens`。 |
| `RolloutPrompt` | 传递给 `RolloutBackend::generate` 的条件化输入。 | `prompt_id`、`text`、`token_ids`、`conditioning`（例如 CLIP/T5/UMT5 嵌入）、`ground_truth`（供 RLVR 验证器使用）、`metadata`；`from_tokens`、`from_conditioning`。 |
| `TokenRollout` | 供 PPO、GRPO、DPO、OPD、SFT 与 RM 使用的单轮 LLM / 多模态 Token 轨迹。 | `prompt_ids`、`response_ids`、`old_log_probs`、`ref_log_probs`、`values`、`finish_reason`。 |
| `AgenticTrajectory` | 带显式损失掩码与过期度追踪的多轮工具调用及多智能体角色图轨迹。 | `loss_mask: Vec<u8>`（`1` = 可训练智能体 Token，`0` = 被掩码的 `<tool_response>`）、`turn_boundaries`、`turn_rewards`、`agent_roles`、`policy_generation`；`active_token_count()`、`masked_token_count()`、`turn_spans()`、`num_turns()`。 |
| `DenoisingTrajectory` | 5D `[B, T, C, H, W]` 图像（`T = 1`）或视频（`T > 1`）扩散/流去噪轨迹。 | `latent_shape`、`timesteps`、`step_log_probs`、`step_ref_log_probs`、`step_weights`、`pred_velocity_or_eps`、`ref_velocity_or_eps`、`target_velocity_or_eps`、`final_sample`、`prompt_embedding`；`is_video()`、`num_frames()`、`num_steps()`。 |
| `VideoTrajectory` | 面向视频原生的 Diffusion Forcing / 因果分块轨迹，携带逐帧时间步与潜空间闪烁遥测。 | `latent_shape`、`per_frame_timesteps`、`chunk_boundaries`、`chunk_log_probs`、`chunk_ref_log_probs`、`frame_latents: Vec<Vec<f32>>`、`motion_magnitudes`、`conditioning`、`fps`；`num_frames()`、`num_chunks()`。 |
| `AlignmentSpan` | 全双工文本-音频时间对齐区间 `[text_start, text_end) <-> [audio_frame_start, audio_frame_end)`。 | 供 `audio_text_alignment_loss` 与 `AudioLmGrpoTrainer` 使用的 Copy 结构体。 |
| `AudioLmRollout` | 联合文本 + 多层 RVQ 语音编解码器轨迹（`codebook 0` 为语义码本，`1..Q-1` 为精细声学码本）。 | `text_ids`、`text_old_log_probs`、`text_ref_log_probs`、`codebook_tokens`、`codebook_old_log_probs`、`codebook_ref_log_probs`、`alignment_spans`、`sample_rate_hz`、`frame_rate_hz`、`transcript`、`speaker_embedding`；`flatten_old_log_probs()`、`flatten_ref_log_probs()`、`duration_sec()`。 |
| `EnvTransition` | 标准单智能体 MDP 转移 $(s, a, r, s', \text{term}, \text{trunc}, \log \pi, V)$。 | `done() -> self.terminated \|\| self.truncated`。 |
| `MultiAgentStep` / `MultiAgentTransition` | 同步 CTDE 多智能体步进与单智能体转移，同时携带局部 `obs` 与中心化 `global_state`。 | `obs_per_agent`、`global_state`、`rewards_per_agent`、`team_reward`、`terminated_per_agent`、`truncated`；`all_done()`、`any_done()`。 |
| `ActionChunkTransition` | 滚动时域机器人/VLA 动作分块转移（`[horizon * action_dim]`），附带安全违规计数与想象标记。 | `action_chunk`、`horizon`、`action_dim`、`ref_log_prob`、`safety_violations`、`is_imagined`。 |
| `WorldImaginationRollout` | 在世界模型内部想象生成的潜空间 rollout（Dreamer / Dyna）。 | `latent_states`、`actions`、`predicted_rewards`、`predicted_continues`、`values`、`log_probs`。 |
| `SamplePayload` & `RolloutSample` | 携带 `sample_id`、共享 `group_id`、`payload` 与 `metadata` 的领域多态信封。 | 8 种载荷变体（`Tokens`、`Agentic`、`Denoising`、`Video`、`AudioLm`、`Control`、`ActionChunk`、`WorldImagination`），配套强类型构造器与 `as_*` 访问器。 |
| `PreferencePair<T>` / `KtoSample<T>` / `SftSample` | 与 `alignment::` 及 `supervised::` 共享的非 RL 训练批单元。 | `PreferencePair { prompt_id, chosen, rejected }`、`KtoSample { prompt_id, sample, desirable }`、`SftSample { input_ids, target_ids, loss_mask }`。 |

### 2.2 开放服务提供者接口（SPI）与经验回放缓冲区（`crates/synop-framework/src/rl/spi.rs`）

所有训练器均严格面向对象安全的 SPI trait（在跨工作线程共享处满足 `Send + Sync`）编程，使外部仿真器、远程 vLLM/SGLang rollout 引擎、验证器服务端以及自定义 FFI 回调均可在不耦合 SynOP 内部实现的前提下自由接入：

- **奖励与 Rollout SPI**：
  - `RewardOutcome`（`score: f32`、`breakdown: BTreeMap<String, f32>`）、`RewardFn`（`name`、`score`）、`CompositeReward`（带自动非有限值保护与点分指标拆解的加权求和器）、`FnReward<F>`（闭包适配器）。
  - `RolloutBackend`（`generate(prompts, group_size)`）、`ReferencePolicy`（`ref_log_probs(samples)`）、`TeacherPolicy`（`teacher_log_probs(samples)`）、`PolicyBackend`（`compute_log_probs`、`compute_values`、`apply_step`、`weight_generation`、`snapshot_params`）。
  - `WeightSyncReceipt`（`generation`、`synced_tensors`、`backend_tag`）与 `WeightSyncPort`（`sync_weights`）。
- **生成式蒸馏 SPI**：
  - `GeneratorBackend`（`generate(noise, conditioning, timestep)`、`apply_generator_step`、`weight_generation`、`snapshot_params`），服务于单步/少步学生生成器（`DmdTrainer`、`ScmTrainer`、`SelfForcingVideoTrainer`）。
  - `ScoreCriticBackend`（`predict_real_score`、`predict_fake_score`、`update_fake_score`，以及可选的 DMD2 `gan_logit` 与 `update_gan_critic`）。
- **控制、MARL、世界模型与机器人 SPI**：
  - `EnvStep`、`Env`、`VecEnv`、`SyncVecEnv`（将 `Vec<Box<dyn Env>>` 提升为 `VecEnv`，支持确定性自动重置，同时保留终止态 `step.obs` 以确保精确自举）。
  - `WorldModelUpdateStats`（`dynamics_kl`、`recon_loss`、`reward_loss`、`continue_loss`、`grad_norm`）与 `WorldModelBackend`（`update_world_model`、`imagine_rollouts`、`update_actor_critic_imagined`、`act_real`）。
  - `MultiAgentEnv`（`reset_multi`、`step_multi`）与 `MultiAgentActorCritic`（`act`、`central_value`、`evaluate`、`update_batch`，默认 `update_agent`）。
  - `ActionChunkEnv`（`action_bounds`、`max_action_delta`、`reset_chunk`、`step_chunk`）、`ActionChunkPolicy`（`act_chunk`、`value`、`evaluate_chunk`、`update_chunk_policy`）、`ChunkWorldImaginer`（`imagine_chunk_transitions`）。
- **离策略经验回放缓冲区（Schaul et al., ICLR 2016, `arXiv:1511.05952`）**：
  - `ReplayBatch`（`indices`、`transitions`、`weights`）、`ReplayBuffer` trait（`capacity`、`len`、`push`、`sample`、`update_priorities`）。
  - `UniformReplayBuffer`：固定容量环形缓冲区，由确定性 Layer-0 `synop_dtype::PhiloxRng`（`RngDomain::DATA_SHUFFLE`）驱动。
  - `PrioritizedReplayBuffer`：分层按比例优先经验回放（Prioritized Experience Replay，PER），优先级 $p_i = (|\delta_i| + \epsilon)^\alpha$（$\epsilon = 10^{-5}$），采样概率 $P(i) = p_i / \sum_k p_k$，并采用归一化重要性采样偏差校正权重：
    $$w_i = \frac{(N \cdot P(i))^{-\beta}}{\max_{j \in \mathcal{B}} (N \cdot P(j))^{-\beta}}, \qquad \alpha, \beta \in [0, 1]$$
    支持通过 `set_beta(beta)` 执行退火调度。
  - **C99 FFI 暴露（`crates/synop-ffi/src/rl/{replay,adapters}.rs`）**：`synop_rl_uniform_replay_{new,free,capacity,len,push,sample}`、`synop_rl_prioritized_replay_{new,free,capacity,len,push,sample,update_priorities,set_beta}`、`synop_rl_replay_batch_{len,item_info,copy_obs,copy_next_obs,copy_action,free}`、`synop_rl_composite_reward_{new,free,len,add_fn,score_tokens}`、`synop_rl_sync_vec_env_{new,free,num_envs,obs_dim,action_dim,reset_all,step_all}`。

### 2.3 共享运行时权重同步、零拷贝参考策略与 Layer 4+5 桥接器（`crates/synop-framework/src/runtime/`）

**论文依据 — LoRA 基础权重共享**：
- **Hu et al. (Microsoft, ICLR 2022)** — *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685`)。由于 LoRA 冻结基础权重矩阵 $W_0$ 并仅学习加性低秩更新 $\Delta W = B A$，评估冻结参考策略 $\pi_{\text{ref}}$ 时只需停用当前激活的适配器叠加层——仅需 **0 字节** 重复基础模型显存。

| Rust 对象 | 源文件 | 机制与职责 | FFI 暴露 |
| :--- | :--- | :--- | :--- |
| `WeightSyncResharder` | `runtime/reshard.rs` | 将 Layer 6 直接连接至 Layer 4 的 `synop_dist::RolloutLearnerResharder::reshard_learner_to_rollout`，以零主机拷贝方式将 FSDP/TP 分片的训练端 `DTensor` 转换为 rollout 布局（例如 `Shard(0) -> Replicate`）。 | Rust 原生（`synop-dist` 桥接器） |
| `NoOpWeightSync` | `runtime/adapters.rs` | 面向单进程或离线循环的零开销 `WeightSyncPort`，返回 `backend_tag: "noop"`。 | `synop_rl_noop_weight_sync_{new,free,sync}` |
| `CachedRefPolicy` | `runtime/adapters.rs` | 直接从每一种 `SamplePayload` 变体读取预计算 `ref_log_probs` 的 `ReferencePolicy`（缺省时回退至行为策略对数概率），消除冗余的参考模型前向传播。 | `synop_rl_cached_ref_policy_{new,free,insert_token_sample,len,lookup}` |
| `LoraDisableRef<F>` | `runtime/adapters.rs` | 由 `synop_model::AdapterBank::base_weights()` 支撑的 0 字节基础权重拷贝 `ReferencePolicy`，在关闭 LoRA/DoRA/Steering 叠加层的状态下基于不可变基础 `WeightBank` 为 rollout 打分。 | Rust 原生（`synop-model` 适配器） |
| `LocalServeRollout` | `runtime/adapters.rs` | 将 `synop_serve::ServingEngine::generate_rollout_batch` 桥接至 `RolloutBackend`，把 `TokenStreamFrame` 的对数概率与停止标志直接映射为 `TokenRollout` 样本。 | Rust 原生（`synop-serve` 适配器） |
| `HotSwapWeightSync` | `runtime/adapters.rs` | 原子化 `WeightSyncPort`，通过 `WeightBank::cow_replace` 更新规范张量，经 `WeightHotSwapCoordinator::push_weight_cutover` 发布并在失败时自动回滚提交（`backend_tag: "synop_serve_hot_swap"`）。 | Rust 原生（`synop-serve` 适配器） |
| `UnifiedHubRolloutBackend` | `runtime/l45_bridge.rs` | 由 Layer 5 `UnifiedRuntimeHub` 支撑的 `RolloutBackend`：按样本执行可选的 $O(1)$ CoW `StateBank` `fork_branch`/`discard_branch`，自动将 `role_tag` 解析至活跃 `AdapterSlot`，并产出带有 `policy_epoch` 标记的 `AgenticTrajectory`。 | Rust 原生（L4+5 枢纽桥接器） |
| `UnifiedHubRefPolicy` | `runtime/l45_bridge.rs` | 以 `policy_slot: None`、`role_tag: None` 且 `metadata["mode"] = "score_ref"` 调用 `UnifiedRuntimeHub` 的 `ReferencePolicy`，在全部 8 种 `SamplePayload` 变体上实现 0 字节冻结基础权重打分。 | Rust 原生（L4+5 枢纽桥接器） |
| `UnifiedHubWeightSync<F>` | `runtime/l45_bridge.rs` | 经由 `UnifiedRuntimeHub::hot_swap_role_policy` 将训练后的 `AdapterSlot` 参数原子发布至 Layer 4 `AdapterBank` 与 Layer 5 `WeightHotSwapCoordinator` 的 `WeightSyncPort`。 | Rust 原生（L4+5 枢纽桥接器） |
| `SynopPolicyWeightBus` | `runtime/l45_bridge.rs` | 线程安全（`RwLock`）、带代数戳的进程内 `WeightSyncPort`，拒绝过时代数（`generation < current`）并校验张量有限性，服务于多工作进程/MARL 同步。 | Rust 原生（进程内总线） |

---

## 3. 共享 RL 数学内核：优势估计器、KL 估计器与损失函数

### 3.1 优势与回报估计器（`crates/synop-framework/src/rl/advantage.rs`）

**经验证论文**：
- **Schulman et al. (UC Berkeley, ICLR 2016)** — *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (`arXiv:1506.02438`)
- **Shao et al. (DeepSeek-AI, 2024)** — *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (`arXiv:2402.03300`)
- **Ahmadian et al. (Cohere For AI, ACL 2024)** — *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (`arXiv:2402.14740`)
- **Liu et al. (Sea AI Lab / NUS, 2025)** — *Understanding R1-Zero-Like Training: A Critical Perspective* (`arXiv:2503.20783`, Dr. GRPO)

| Rust 对象 | 数学定义 | 设计角色与 FFI 暴露 |
| :--- | :--- | :--- |
| `GrpoGroupNormalizer` (`standard()`, `dr_grpo()`) | 对每个提示词组 $g$ 及其奖励 $\{r_i\}_{i \in g}$：**标准 GRPO**（`scale_by_std = true`）计算 $\hat{A}_i = \dfrac{r_i - \bar{r}_g}{\sigma_g + \epsilon}$（$\epsilon = 10^{-6}$）；**Dr. GRPO**（`scale_by_std = false`）计算 $\hat{A}_i = r_i - \bar{r}_g$。 | 适用于 LLM、扩散、视频与音频 GRPO 的无批判器（critic-free）组内相对优势。Dr. GRPO 消除了标准差难度偏置，并防止错误回答出现长度膨胀。FFI：`synop_rl_grpo_advantages`、`synop_rl_grpo_normalizer_{new,compute,free}`。 |
| `RlooEstimator` | 当组大小 $K \ge 2$ 时（$K = 1$ 时为 $0$）：$\hat{A}_i = r_i - \dfrac{1}{K - 1} \sum_{j \in g,\, j \neq i} r_j = \dfrac{K}{K - 1}(r_i - \bar{r}_g)$ | 无偏留一法（leave-one-out）REINFORCE 基线，避免小分组中的自包含偏差。FFI：`synop_rl_rloo_advantages`、`synop_rl_rloo_estimator_{new,compute,free}`。 |
| `GaeEstimator` & `GaeOutput` | TD 残差 $\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t)$，反向递推 $\hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$，价值目标 $R_t = \hat{A}_t + V(s_t)$（可选批归一化 $(\hat{A}_t - \mu)/(\sigma + 10^{-8})$）。 | 服务于 `PpoTrainer`、`EnvPpoTrainer`、`MappoTrainer` 与 `RoboticsChunkPpoTrainer` 的偏差-方差可控优势与回报目标。FFI：`synop_rl_gae_advantages`、`synop_rl_gae_estimator_{new,compute,free}`。 |
| `monte_carlo_returns` | $G_t = r_t + \gamma (1 - d_t) G_{t+1}$ | 供离线评估与 REINFORCE 基线使用的精确折扣回合回报。FFI：`synop_rl_monte_carlo_returns`。 |
| `n_step_td_targets` | $G_t^{(n)} = \sum_{k=0}^{m-1} \gamma^k r_{t+k} + \mathbf{1}_{\text{non-term}}\, \gamma^m V(s_{t+m})$，其中 $m = \min(n, T - t)$ 或提前终止步数。 | 供离策略价值批判器（DQN/Rainbow/SAC）使用的多步自举 TD 目标。FFI：`synop_rl_n_step_td_targets`。 |

### 3.2 KL 估计器与带掩码在策略代理目标（`crates/synop-framework/src/rl/losses/policy.rs`）

**经验证论文**：
- **Schulman et al. (OpenAI, 2017)** — *Proximal Policy Optimization Algorithms* (`arXiv:1707.06347`)
- **Schulman (2020)** — *Approximating KL Divergence* (`http://joschu.net/blog/kl-approx.html`)
- **Shao et al. (2024)** (`arXiv:2402.03300`) & **DeepSeek-AI (2025)** — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (`arXiv:2501.12948`)
- **Yu et al. (ByteDance Seed / Tsinghua AIR, 2025)** — *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (`arXiv:2503.14476`)
- **MiniMax (2025)** — *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (`arXiv:2506.13585`, CISPO)
- **Zheng et al. (Qwen Team, Alibaba, 2025)** — *Group Sequence Policy Optimization* (`arXiv:2507.18071`, GSPO)

#### `KlEstimator`（`K1`、`K2`、`K3`）与 `kl_divergence`
记 $\Delta = \log \pi_{\text{ref}} - \log \pi_\theta$（指数项钳制至 $[-20, 20]$ 以保障有限算术安全）：

| 变体 | 估计器公式 $\widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ | 解析梯度 $\frac{\partial \widehat{\mathrm{KL}}}{\partial \log \pi_\theta}$ | 统计性质 |
| :--- | :--- | :--- | :--- |
| `KlEstimator::K1` | $-\Delta = \log \pi_\theta - \log \pi_{\text{ref}}$ | $1$ | 无偏，方差较高，单个样本上可能为负值。 |
| `KlEstimator::K2` | $\frac{1}{2} \Delta^2 = \frac{1}{2}(\log \pi_\theta - \log \pi_{\text{ref}})^2$ | $\log \pi_\theta - \log \pi_{\text{ref}}$ | 有偏、非负，在 $\pi_\theta \approx \pi_{\text{ref}}$ 附近呈低方差二次惩罚。 |
| `KlEstimator::K3` *（默认）* | $e^{\Delta} - \Delta - 1 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ | $1 - e^{\Delta}$ | 无偏、严格非负（$\ge 0$），借助控制变量实现低方差。 |

#### 带掩码策略代理目标家族（`SurrogateObjective`、`PolicyLossOutput`）
令 $\mathcal{M} = \{t : \text{mask}_t \neq 0\}$ 为活跃 Token 集合（共 $|\mathcal{M}|$ 个活跃 Token；$\text{mask}_t = 0$ 的被掩码 Token 获得精确为 `0.0` 的损失与精确为 `0.0` 的梯度），采用非对称裁剪边界 $[1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}]$（DAPO Clip-Higher 使用 $\epsilon_{\text{low}} = 0.2, \epsilon_{\text{high}} = 0.28$ 以防止熵坍缩）：

1. **`ppo_clip_loss_masked` / `ppo_clip_loss` / `grpo_loss_masked` / `grpo_loss`（`SurrogateObjective::PpoClip`）**：
   设逐 Token 比率为 $\rho_t = \exp(\operatorname{clamp}(\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t), -20, 20))$，裁剪后比率为 $\tilde{\rho}_t = \operatorname{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$：
   $$\mathcal{L}_{\text{PPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\min(\rho_t \hat{A}_t,\, \tilde{\rho}_t \hat{A}_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t - c_{\text{ent}} (-\log \pi_\theta(a_t)) \Bigr]$$
   对 $\log \pi_\theta(a_t)$（$t \in \mathcal{M}$）的解析梯度：触发裁剪（$\tilde{\rho}_t \hat{A}_t < \rho_t \hat{A}_t$）时策略梯度为零，否则为 $-\rho_t \hat{A}_t / |\mathcal{M}|$，并加上熵项 $+c_{\text{ent}}/|\mathcal{M}|$ 与 KL 导数 $\frac{\beta_{\text{kl}}}{|\mathcal{M}|}\frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}$。（`grpo_loss_masked` 是将 `entropy_coef = 0.0` 的 `ppo_clip_loss_masked` 特化形式。）
2. **`cispo_loss_masked`（`SurrogateObjective::Cispo`，MiniMax-M1）**：
   仅裁剪已分离梯度的（detached）重要性采样权重，使被裁剪 Token 仍保留非零梯度（对长 CoT 中罕见的反思/分支 Token 至关重要）：
   $$\mathcal{L}_{\text{CISPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\operatorname{sg}(\tilde{\rho}_t)\, \hat{A}_t \log \pi_\theta(a_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t \Bigr], \qquad \frac{\partial \mathcal{L}_{\text{CISPO}}}{\partial \log \pi_\theta(a_t)} = \frac{1}{|\mathcal{M}|}\Bigl(-\tilde{\rho}_t \hat{A}_t + \beta_{\text{kl}} \frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}\Bigr)$$
3. **`gspo_loss_masked`（`SurrogateObjective::Gspo`，Qwen GSPO）**：
   以活跃 Token 上按长度归一化的几何序列重要性比率 $s$ 替代噪声较大的 Token 级重要性比率，消除 MoE 与长时域 RL 中的方差累积：
   $$\bar{\ell} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} (\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t)), \qquad s = e^{\operatorname{clamp}(\bar{\ell}, -20, 20)}, \qquad \hat{A}_{\text{seq}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \hat{A}_t$$
   $$\mathcal{L}_{\text{GSPO}} = -\min\!\bigl(s \hat{A}_{\text{seq}},\, \operatorname{clip}(s, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_{\text{seq}}\bigr) + \frac{\beta_{\text{kl}}}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \widehat{\mathrm{KL}}_t$$
   未裁剪时每个活跃 Token 获得精确一致的序列策略梯度 $-s \hat{A}_{\text{seq}} / |\mathcal{M}|$（否则为 `0.0`），再加上各自的逐 Token KL 导数。
4. **`surrogate_policy_loss_masked`**：统一调度器，可在 `PpoClip`、`Cispo` 与 `Gspo` 间选择，并支持在全部三种目标上叠加可选的蒙特卡洛熵奖励。
5. **FFI 暴露**：`synop_rl_kl_divergence`、`synop_rl_ppo_clip_loss`、`synop_rl_grpo_loss`、`synop_rl_grpo_loss_ex`、`synop_rl_ppo_clip_loss_masked`、`synop_rl_cispo_loss_masked`、`synop_rl_gspo_loss_masked`。

### 3.3 扩散、控制、离线、音频与世界模型 RL 损失内核（`crates/synop-framework/src/rl/losses/{diffusion_control,multimodal_world}.rs`）

**经验证论文**：DDPO (`arXiv:2305.13301`)、Flow-GRPO (`arXiv:2505.05470`)、DanceGRPO (`arXiv:2505.07818`)、Double DQN (`arXiv:1509.06461`)、SAC (`arXiv:1801.01290`, `arXiv:1812.05905`)、TD3 (`arXiv:1802.09477`)、CQL (`arXiv:2006.04779`)、IQL (`arXiv:2110.06169`)、DreamerV3 (`arXiv:2301.04104`)。

| 内核函数 | 精确数学目标与输出 | 主要论文与 FFI 符号 |
| :--- | :--- | :--- |
| `ddpo_flow_grpo_loss` | 按去噪步加权的裁剪代理目标 $\sum_t \tilde{w}_t [-\min(\rho_t \hat{A}, \tilde{\rho}_t \hat{A}) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t]$，配归一化步权重 $\tilde{w}_t = w_t / \sum_\tau w_\tau$ 与精确 `log_prob_grads`。 | Black et al. (2024); Liu et al. (2025); Xue et al. (2025)。FFI：`synop_rl_ddpo_flow_grpo_loss`。 |
| `rvq_multi_codebook_grpo_loss` | 在文本通道（`text_weight`）与 RVQ 音频码本 $q \in \{0,\dots,Q-1\}$（`codebook_weights`）上对 `grpo_loss` 加权求和，返回按总活跃权重归一化的展平梯度 `[text..., cb0..., cb1...]`。 | Shao et al. (2024); RVQ 语音编解码器 LM 强化学习。FFI：`synop_rl_rvq_multi_codebook_grpo_loss`。 |
| `double_dqn_huber_loss` | 带阈值为 $\delta$ 的重要性采样加权 Huber（smooth-$L_1$）Bellman 误差 $\frac{1}{N} \sum_i w_i H_\delta(Q(s_i, a_i) - y_i)$，返回 `(loss, td_errors)` 供 PER 优先级更新使用。 | van Hasselt et al. (AAAI 2016, `1509.06461`)。FFI：`synop_rl_double_dqn_huber_loss`。 |
| `sac_critic_loss` | 重要性采样加权 Bellman 均方误差 $\frac{1}{2N}\sum_i w_i (Q(s_i, a_i) - y_i)^2$，返回 `(loss, td_errors)`。 | Haarnoja et al. (ICML 2018, `1801.01290`)。FFI：`synop_rl_sac_critic_loss`。 |
| `sac_actor_loss` | 最大熵策略目标 $\frac{1}{N}\sum_i \bigl(\alpha \log \pi(a_i \mid s_i) - \min(Q_1, Q_2)\bigr)$。 | Haarnoja et al. (ICML 2018, `1801.01290`)。FFI：`synop_rl_sac_actor_loss`。 |
| `sac_alpha_loss` | 对偶温度损失 $\mathcal{L}(\log \alpha) = -\log \alpha \cdot \frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$，附精确解析梯度 $-\frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$。 | Haarnoja et al. (2018, `1812.05905`)。FFI：`synop_rl_sac_alpha_loss`。 |
| `td3_actor_loss` | 确定性策略梯度代理目标 $-\frac{1}{N} \sum_i Q_1(s_i, \mu_\theta(s_i))$。 | Fujimoto, van Hoof & Meger (ICML 2018, `1802.09477`)。FFI：`synop_rl_td3_actor_loss`。 |
| `cql_conservative_penalty` | 离线分布外（OOD）价值下界正则项 $\alpha_{\text{CQL}} \cdot \frac{1}{N} \sum_i \bigl(\operatorname{logsumexp}_a Q(s_i, a) - Q(s_i, a_i^{\text{data}})\bigr)$。 | Kumar et al. (NeurIPS 2020, `2006.04779`)。FFI：`synop_rl_cql_conservative_penalty`。 |
| `iql_expectile_loss` | 样本内非对称期望分位数回归（expectile regression）$\frac{1}{N}\sum_i |\tau - \mathbf{1}(Q_i - V_i < 0)| (Q_i - V_i)^2$（$\tau \in (0, 1)$），避免查询分布外动作。 | Kostrikov, Nair & Levine (ICLR 2022, `2110.06169`)。FFI：`synop_rl_iql_expectile_loss`。 |
| `dreamer_lambda_returns` | 想象轨迹 $\lambda$-回报 $R_t^\lambda = \hat{r}_t + \gamma \hat{c}_t \bigl((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\bigr)$，其中 $\hat{c}_t \in [0, 1]$ 为延续概率。 | Hafner et al. (DreamerV3, `2301.04104`)。FFI：`synop_rl_dreamer_lambda_returns`。 |
| `world_dynamics_kl_loss` | 带自由比特（free-bits）平衡的潜空间动力学 KL $\max\!\bigl(\text{free\_bits},\, \sum_k p_{\text{post},k}(\log p_{\text{post},k} - \log p_{\text{prior},k})\bigr)$。 | Hafner et al. (DreamerV3, `2301.04104`)。FFI：`synop_rl_world_dynamics_kl_loss`。 |

*（注：DreamerV3 的 `symlog` / `symexp` 变换位于 `synop_math`，并在 C99 FFI 中以 `synop_rl_symlog` 和 `synop_rl_symexp` 暴露。）*

---

## 4. 模块 I：`supervised::` — 有监督微调（1 个活跃训练器）

### 训练器 1 — `SftTrainer`（`crates/synop-framework/src/supervised/{sft,losses}.rs`）

- **论文引用**：**Ouyang et al. (OpenAI, NeurIPS 2022)** — *Training language models to follow instructions with human feedback* (`arXiv:2203.02155`, Stage 1 Supervised Fine-Tuning)。
- **数学目标与精确梯度**：
  给定逐 Token 目标对数概率 $\ell_t = \log \pi_\theta(y_t \mid x, y_{<t})$ 与布尔补全掩码 $m_t \in \{0, 1\}$（活跃计数 $M = \sum_t m_t > 0$）：
  $$\mathcal{L}_{\text{SFT}} = -\frac{1}{M} \sum_{t} m_t \log \pi_\theta(y_t \mid x, y_{<t}), \qquad \frac{\partial \mathcal{L}_{\text{SFT}}}{\partial \ell_t} = \begin{cases} -1/M & \text{if } m_t = 1 \\ 0 & \text{if } m_t = 0 \end{cases}$$
- **逐对象拆解**：
  - `sft_masked_ce_loss`：计算精确的补全掩码负对数似然与逐 Token 梯度，带 `ensure_finite_f32` / `ensure_finite_f64` 有限性守卫，并拒绝空活跃掩码。
  - `SftConfig`：封装 `TrainConfig` 与 `completion_only: bool`（默认为 `true`，使提示词 Token 损失为零）。
  - `SftTrainer<P: PolicyBackend>`：封装任意 `PolicyBackend`、生命周期 `CallbackChain` 与可选 `CheckpointPort`。`train_step(&[SftSample])` 输出 `sft/loss`、`sft/perplexity`（$\exp(\min(\mathcal{L}, 20))$）、`sft/active_tokens` 与 `train/grad_norm`；`train_batches` 驱动完整多步训练并支持早停回调处理。
- **为何归属 `supervised::`**：纯教师强制（teacher-forced）最大似然估计，不涉及任何偏好对、教师概率分布或 RL 奖励/优势机制。
- **FFI 暴露**：`synop_rl_sft_masked_ce_loss`、`synop_rl_sft_trainer_{new,step,free}`（`SynopSftTrainerHandle`、`SynopRlSftConfig`）。

---

## 5. 模块 II：`alignment::` — 离线偏好对齐与奖励建模（4 个活跃训练器）

### 共享对齐损失内核（`crates/synop-framework/src/alignment/losses.rs`）

全部五个静态偏好与奖励建模内核均经由 `synop_math::{sigmoid_f64, log_sigmoid_f64}` 在 `f64` 精度下执行，并返回带严格有限性守卫的解析梯度：

1. **`dpo_loss`（`DpoLossKind`、`PreferenceLossOutput`）**：
   记 $h_i = (\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))$：
   - **`DpoLossKind::Sigmoid`**（**Rafailov et al., NeurIPS 2023**, `arXiv:2305.18290`）：$\mathcal{L} = -\log \sigma(\beta h_i)$，$\frac{\partial \mathcal{L}}{\partial \log \pi_w} = -\beta (1 - \sigma(\beta h_i))/N$。
   - **`DpoLossKind::Cdpo { label_smoothing }`**（**Mitchell, 2023**, `https://ericmitchell.ai/cdpo.pdf`）：标注噪声 $\epsilon \in [0, 0.49]$ 下的保守 DPO：$\mathcal{L} = -(1-\epsilon)\log \sigma(\beta h_i) - \epsilon \log \sigma(-\beta h_i)$，梯度为 $\beta(\sigma(\beta h_i) - (1-\epsilon))/N$（在目标噪声上限处自然衰减为零）。
   - **`DpoLossKind::Ipo`**（**Azar et al., AISTATS 2024**, `arXiv:2310.12036`）：恒等偏好优化（Identity Preference Optimization）平方间隔损失 $\mathcal{L} = \bigl(h_i - \frac{1}{2\beta}\bigr)^2$，梯度为 $2(h_i - \frac{1}{2\beta})/N$（防止确定性偏好过拟合）。
   - **`DpoLossKind::SimPo { gamma }`**（**Meng, Xia & Chen, NeurIPS 2024**, `arXiv:2405.14734`）：无参考模型的长度归一化间隔 $\tilde{h}_i = \beta(\bar{\ell}_w - \bar{\ell}_l) - \gamma$，$\mathcal{L} = -\log \sigma(\tilde{h}_i)$（忽略 `ref` 对数概率）。
2. **`orpo_loss`**（**Hong, Lee & Thorne, EMNLP 2024**, `arXiv:2403.07691`）：
   基于平均对数概率 $\bar{\ell}_w, \bar{\ell}_l < 0$ 的无参考模型一体化 SFT + 对数几率比（log-odds ratio）目标：
   $$\operatorname{log\_odds}(\bar{\ell}) = \bar{\ell} - \log(1 - e^{\bar{\ell}}), \qquad \mathcal{L}_{\text{ORPO}} = -\bar{\ell}_w - \lambda \log \sigma\bigl(\operatorname{log\_odds}(\bar{\ell}_w) - \operatorname{log\_odds}(\bar{\ell}_l)\bigr)$$
   利用 $\frac{d\,\operatorname{log\_odds}(\bar{\ell})}{d\bar{\ell}} = \frac{1}{1 - e^{\bar{\ell}}}$ 计算精确链式法则导数。
3. **`kto_loss`**（**Ethayarajh et al., ICML 2024**, `arXiv:2402.01306`）：
   面向非成对二元合意性标签 $y_i \in \{\text{desirable}, \text{undesirable}\}$ 的前景理论（prospect-theoretic）优化，采用批内 KL 参考点 $z_0 = \max\!\bigl(0,\, \frac{1}{N}\sum_j (\log \pi_\theta(x_j) - \log \pi_{\text{ref}}(x_j))\bigr)$：
   $$\mathcal{L}_{\text{KTO}} = \frac{1}{N}\sum_{i=1}^N w_i \bigl(1 - \sigma(s_i \beta (\Delta_i - z_0))\bigr), \qquad (w_i, s_i) = \begin{cases} (\lambda_D, +1) & \text{desirable} \\ (\lambda_U, -1) & \text{undesirable} \end{cases}$$
4. **`bradley_terry_reward_loss`**（**Bradley & Terry, Biometrika 1952**, `DOI: 10.1093/biomet/39.3-4.324`；**Ouyang et al., NeurIPS 2022**, `arXiv:2203.02155`）：
   $$\mathcal{L}_{\text{BT}} = -\frac{1}{N} \sum_{i=1}^N \log \sigma(r_w^{(i)} - r_l^{(i)} - m), \qquad \frac{\partial \mathcal{L}_{\text{BT}}}{\partial r_w^{(i)}} = -\frac{1 - \sigma(r_w^{(i)} - r_l^{(i)} - m)}{N}$$
5. **`diffusion_dpo_loss`**（**Wallace et al., CVPR 2024**, `arXiv:2311.12908`）：
   在展平潜变量预测上基于 ELBO 推导的速度/噪声 MSE 偏好间隔：
   $$m = -\frac{\beta}{2}\Bigl[(\operatorname{MSE}(\hat{v}_w, v_w^*) - \operatorname{MSE}(\hat{v}_w^{\text{ref}}, v_w^*)) - (\operatorname{MSE}(\hat{v}_l, v_l^*) - \operatorname{MSE}(\hat{v}_l^{\text{ref}}, v_l^*))\Bigr], \qquad \mathcal{L} = -\log \sigma(m)$$
   返回关于 $\hat{v}_w$ 与 $\hat{v}_l$ 的精确逐元素梯度 `(grad_w, grad_l)`。

### 训练器 2 — `DpoTrainer`（`crates/synop-framework/src/alignment/dpo.rs`）

- **论文引用**：DPO (`arXiv:2305.18290`)、IPO (`arXiv:2310.12036`)、cDPO (`ericmitchell.ai/cdpo.pdf`)、SimPO (`arXiv:2405.14734`)、ORPO (`arXiv:2403.07691`)、KTO (`arXiv:2402.01306`)。
- **逐对象拆解**：
  - `PreferenceAlgorithm`：统一枚举，分发 `Dpo(DpoLossKind)`、`Orpo { lambda }` 与 `Kto { desirable_weight, undesirable_weight }`。
  - `DpoConfig`：包含 `train`、`beta`（默认 `0.1`）、`algorithm`、`length_normalize`（对 SimPO 与 ORPO 自动强制设为 `true`，使平均对数概率严格匹配其理论推导）。
  - `DpoTrainer<P: PolicyBackend>`：为成对算法提供 `train_step(&[PreferencePair<TokenRollout>])`，为非成对 KTO 批次提供 `train_kto_step(&[KtoSample<TokenRollout>])`，将序列级梯度均匀广播至各 Token（长度归一化时按 `1/L` 缩放），并记录 `dpo/{loss,accuracy,margin,chosen_reward,rejected_reward}` 或 `kto/loss`。
- **为何归属 `alignment::`**：静态离线偏好数据集优化，不包含在线 rollout 探索或价值自举。
- **FFI 暴露**：`synop_rl_dpo_loss`、`synop_rl_kto_loss`、`synop_rl_orpo_loss`、`synop_rl_dpo_trainer_{new,step,kto_step,free}`（`SynopDpoTrainerHandle`、`SynopRlDpoConfig`）。

### 训练器 3 — `RewardTrainer`（`crates/synop-framework/src/alignment/reward.rs`）

- **论文引用**：Bradley & Terry (1952, `DOI: 10.1093/biomet/39.3-4.324`)；InstructGPT RM (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`)。
- **逐对象拆解**：
  - `RewardConfig`：包含 `train` 以及可选排序间隔 `margin: f64`（默认 `0.0`）。
  - `RewardTrainer<P: PolicyBackend>`：利用 `compute_values` 的末端价值对 `(chosen, rejected)` 样本对打分（若未挂载标量价值头则回退至 `compute_log_probs` 均值），应用 `bradley_terry_reward_loss`，并记录 `rm/{loss,accuracy,margin,chosen_mean,rejected_mean}`。
- **为何归属 `alignment::`**：训练供下游 RL 训练器消费的静态偏好打分器，而非自身执行策略梯度 RL。
- **FFI 暴露**：`synop_rl_bradley_terry_reward_loss`、`synop_rl_reward_trainer_{new,step,free}`（`SynopRewardTrainerHandle`、`SynopRlRewardConfig`）。

### 训练器 4 — `DiffusionDpoTrainer`（`crates/synop-framework/src/alignment/diffusion_dpo.rs`）

- **论文引用**：**Wallace et al. (Salesforce AI / Stanford, CVPR 2024)** — *Diffusion Model Alignment Using Direct Preference Optimization* (`arXiv:2311.12908`)。
- **逐对象拆解**：
  - `DiffusionDpoConfig`：包含 `train`、`beta`（默认 `100.0`；未归一化 DDPM 噪声 MSE 通常取 `500..5000`，归一化流速度通常取 `1..10`）。
  - `DiffusionDpoTrainer<P: PolicyBackend>`：通过 `diffusion_dpo_loss` 对图像（`T = 1`）与视频（`T > 1`）潜变量的 `PreferencePair<DenoisingTrajectory>` 进行评估，并记录 `diffusion_dpo/{loss,margin,accuracy}`。
- **为何归属 `alignment::`**：基于成对胜出/落败轨迹的离线去噪偏好对齐，不涉及 SDE 策略梯度探索。
- **FFI 暴露**：`synop_rl_diffusion_dpo_loss`、`synop_rl_diffusion_dpo_trainer_{new,step,free}`（`SynopDiffusionDpoTrainerHandle`、`SynopRlDiffusionDpoConfig`）。

### 训练器 5 — `AudioLmDpoTrainer`（`crates/synop-framework/src/alignment/audio_dpo.rs`）

- **论文引用**：**Zhang et al. (Fudan University, NeurIPS 2024)** — *SpeechAlign: Aligning Speech Generation to Human Preferences* (`arXiv:2404.05600`)。
- **逐对象拆解**：
  - `AudioLmDpoConfig`：包含 `train`、`beta`、`loss_kind: DpoLossKind`、`text_weight`、`codebook_weights`（默认 `[1.0, 0.5, 0.25, 0.25]`，赋予语义码本 0 高于精细声学层的权重）与 `length_normalize`。
  - `AudioLmDpoTrainer<P: PolicyBackend>`：将联合文本 + 多码本 RVQ 对数概率（`AudioLmRollout`）还原为分流结构，以精确逐元素链式法则因子将各流归约为加权标量分数，应用 `dpo_loss` 并回传精确的逐码本梯度。
- **为何归属 `alignment::`**：面向成对编解码器/语音 rollout 的静态偏好优化。
- **FFI 暴露**：`synop_rl_audio_lm_dpo_trainer_{new,step,free}`（`SynopAudioLmDpoTrainerHandle`、`SynopRlAudioLmDpoConfig`）。

---

## 6. 模块 III：`distill::` — 知识、深度、扩散/流、视频/世界、音频与直接奖励蒸馏（11 个活跃训练器）

### 共享蒸馏损失内核（`crates/synop-framework/src/distill/losses.rs`）

| 内核 / 类型 | 数学目标与解析梯度 | 主要论文与 FFI 符号 |
| :--- | :--- | :--- |
| `OpdDivergenceKind` & `OpdLossOutput` | 4 种散度族：`ForwardKl`、`ReverseKl`、`GeneralizedJsd { beta }`、`SkewKl { alpha }`。 | Agarwal et al. (2024); Gu et al. (2024); Ko et al. (2024)。 |
| `opd_divergence_loss` | 适合 RPC 传输的标量采样对数概率散度（无需全词表 logits）：K3 反向 KL $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$、重要性加权前向 KL 代理、对数空间混合 JSD 以及偏斜反向 KL（Skew Reverse KL）。 | 同上。FFI：`synop_rl_opd_divergence_loss`、`synop_rl_opd_divergence_loss_ex`。 |
| `opd_hybrid_advantage` | 稠密+稀疏混合 Token 优势 $A_t = w_{\text{rl}} A_{\text{rl}} + w_{\text{opd}} \operatorname{clamp}(\log \pi_T(a_t) - \log \pi_S(a_t), -10, 10)$。 | 混合 GKD / RLVR 监督。FFI：`synop_rl_opd_hybrid_advantage`。 |
| `dmd_score_matching_grad` | 归一化 DMD 分数差 $g = w_t (s_{\text{fake}} - s_{\text{real}}) / (D \cdot \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4}))$，配代理损失 $\frac{1}{2D}\|s_{\text{fake}} - s_{\text{real}}\|_2^2$。 | Yin et al. (CVPR 2024 `2311.18828`; NeurIPS 2024 `2405.14867`)。FFI：`synop_rl_dmd_score_matching_grad`。 |
| `fake_score_denoising_loss` | 加权 MSE $w \cdot \frac{1}{D}\|s_{\text{fake}} - x_{\text{target}}\|_2^2$，用于更新在线伪分数批判器（fake score critic）。 | DMD / DMD2。FFI：`synop_rl_fake_score_denoising_loss`。 |
| `dmd2_gan_critic_loss` / `dmd2_gan_generator_loss` | 非饱和 GAN 损失：$\mathcal{L}_D = \operatorname{mean}(-\log\sigma(d_{\text{real}}) - \log\sigma(-d_{\text{fake}}))$，$\mathcal{L}_G = \operatorname{mean}(-\log\sigma(d_{\text{fake}}))$。 | DMD2 (`2405.14867`)。FFI：`synop_rl_dmd2_gan_critic_loss`、`synop_rl_dmd2_gan_generator_loss`。 |
| `dmd_regression_anchor_loss` | 成对教师 ODE 锚定损失 $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$，梯度为 $w(x_{\text{fake}} - x_{\text{anchor}})/D$。 | DMD (`2311.18828`)。FFI：`synop_rl_dmd_regression_anchor_loss`。 |
| `scm_consistency_loss` | Pseudo-Huber 一致性损失 $\frac{w}{D}\sum_i \bigl(\sqrt{(y_i - \hat{y}_i)^2 + c^2} - c\bigr)$，梯度为 $\frac{w}{D}\frac{y_i - \hat{y}_i}{\sqrt{(y_i - \hat{y}_i)^2 + c^2}}$。 | Lu & Song (ICLR 2025 `2410.11081`)。FFI：`synop_rl_scm_consistency_loss`。 |
| `refl_direct_reward_loss` | $-w_r R(\hat{x}) + \frac{w_a}{D}\|\hat{x} - \hat{x}_{\text{anchor}}\|_2^2$，返回与 $-w_r \nabla_{\hat{x}} R$ 合成后的锚定 MSE 梯度。 | Xu et al. (2023 `2304.05977`); Clark et al. (2024 `2309.17400`)。FFI：`synop_rl_refl_direct_reward_loss`。 |
| `video_temporal_consistency_loss` | $w_1 \operatorname{mean}\|z_{t+1} - z_t\|_2^2 + w_2 \operatorname{mean}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$（一阶运动平滑项 + 二阶防闪烁项）。 | 视频蒸馏与 RL 奖励塑形。FFI：`synop_rl_video_temporal_consistency_loss`。 |
| `audio_text_alignment_loss` | 当全双工对齐区间的帧/Token 比率偏离 $[\rho_{\min}, \rho_{\max}]$ 时的二次惩罚项。 | 全双工语音 LM 对齐。FFI：`synop_rl_audio_text_alignment_loss`。 |

### 训练器 6 — `OpdTrainer`（`crates/synop-framework/src/distill/opd.rs`）

- **论文引用**：**Agarwal et al. (Google DeepMind, ICLR 2024)** — *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (`arXiv:2306.13649`, GKD)；**Gu et al. (ICLR 2024)** — *MiniLLM* (`arXiv:2306.08543`)；**Ko et al. (ICML 2024)** — *DistiLLM* (`arXiv:2402.03898`)。
- **数学目标**：通过 `RolloutBackend` 生成在策略学生轨迹，在冻结的 `TeacherPolicy` 下为其打分，最小化 $w_{\text{distill}} D(\pi_S, \pi_T)$（`opd_divergence_loss`）；当 `rl_weight > 0` 时，还可通过 `opd_hybrid_advantage` 与裁剪 `grpo_loss` 混合执行 OPD + RLVR。
- **对象**：`OpdConfig`、`OpdTrainer<P: PolicyBackend>`（支持可选 `RewardFn`、`WeightSyncPort`、`Callback`）。
- **为何归属 `distill::`**：核心学习信号是学生自生成 rollout 上的教师-学生分布散度。
- **FFI 暴露**：`synop_rl_opd_trainer_{new,step,free}`（`SynopOpdTrainerHandle`、`SynopRlOpdConfig`）。

### 训练器 7 — `DepthDistillationTrainer`（`crates/synop-framework/src/distill/depth_distillation.rs`）

- **论文引用**：**Hinton, Vinyals & Dean (2015)** — *Distilling the Knowledge in a Neural Network* (`arXiv:1503.02531`)；**Elhoushi et al. (Meta FAIR, ACL 2024)** — *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* (`arXiv:2404.16710`)；**Geiping et al. (2025)** — *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (`arXiv:2502.05171`)；**Leviathan, Kalman & Matias (Google Research, ICML 2023)** — *Fast Inference from Transformers via Speculative Decoding* (`arXiv:2211.17192`)。
- **数学目标与精确解析梯度**：
  对于循环深度 $k$ 处的学生 logits $z_S$、深度 $k'$ 处的冻结教师 logits $z_T$（`Ladder` 模式下为 $k+1$，`TopTeacher` 模式下为 $K_{\max}$）、可选冻结锚点 logits $z_A$、可选真实标签 Token $y$ 及温度 $T > 0$：
  $$\mathcal{L} = w_{\text{kl}}\, T^2 D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}}\left(-\log p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  针对全部四种 `OpdDivergenceKind` 变体均在 `f64` 精度下计算全词表精确解析梯度（`ForwardKl`：$T(p_S^{(T)} - p_T^{(T)})$；`ReverseKl`：$T p_S^{(T)} [(\log p_S^{(T)} - \log p_T^{(T)}) - \mathrm{KL}]$；以及精确的 `GeneralizedJsd` 与 `SkewKl` softmax-Jacobian 导数）。同时计算面向 `loop_draft` 的精确理论单 Token 自投机接收概率（Leviathan et al., 2023）：
  $$\alpha_{\text{accept}} = \sum_{v \in V} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v \in V} \left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$
- **对象**：`DepthDistillationMode`（`Ladder`、`TopTeacher`）、`DepthDistillationConfig`、`DepthDistillationStepOutput`、`DepthDistillationBatchReport`、`depth_ladder_schedule`、`depth_distillation_step`、`DepthDistillationTrainer`（`step_multi_depth`，维护滑动 `per_depth_mean_kl` 与 `per_depth_mean_accept_prob`）。
- **为何归属 `distill::`**：纯模型内部深度到深度知识蒸馏，对更深层教师循环施加停止梯度（stop-gradient）。
- **FFI 暴露**：`synop_distill_depth_step`（`SynopDepthDistillationResult`、`SYNOP_DISTILL_MODE_*`、`SYNOP_DISTILL_DIV_*`）。

### 训练器 8 — `DmdTrainer`（`crates/synop-framework/src/distill/dmd.rs`）

- **论文引用**：**Yin et al. (MIT / Adobe, CVPR 2024)** — *One-step Diffusion with Distribution Matching Distillation* (`arXiv:2311.18828`)；**Yin et al. (NeurIPS 2024)** — *Improved Distribution Matching Distillation for Fast Image Synthesis* (`arXiv:2405.14867`, DMD2)；**Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`)。
- **数学目标**：实现双时间尺度 DMD2 循环：（1）生成 $x_{\text{fake}} = G_\theta(z, c, 1)$ 并经由 Rectified Flow 插值 $x_t = (1-t)x_{\text{fake}} + t\epsilon$ 重新加噪；（2）运行 `fake_score_steps_per_gen_step` 步在线 `ScoreCriticBackend` 去噪更新（`fake_score_denoising_loss`）；（3）提供 `real_sample` 时运行可选 DMD2 GAN 判别器更新（`dmd2_gan_critic_loss`/`dmd2_gan_generator_loss`）；（4）使用 `dmd_score_matching_grad` 外加可选 `dmd_regression_anchor_loss` 更新 `GeneratorBackend`。
- **对象**：`DmdBatchItem`、`DmdConfig`、`DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`。
- **为何归属 `distill::`**：通过匹配边际分数函数，将多步预训练扩散教师蒸馏为单步/少步生成器。
- **FFI 暴露**：`synop_rl_dmd_trainer_{new,step,free}`（`SynopDmdTrainerHandle`、`SynopRlDmdConfig`）及全部 5 个 DMD/DMD2 损失内核。

### 训练器 9 — `ScmTrainer`（`crates/synop-framework/src/distill/scm.rs`）

- **论文引用**：**Lu & Song (OpenAI, ICLR 2025)** — *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (`arXiv:2410.11081`, sCM / TrigFlow)。
- **数学目标**：沿 TrigFlow 球面轨迹 $x_t = \cos(\frac{\pi}{2} t)\,x_0 + \sin(\frac{\pi}{2} t)\,\epsilon$ 映射干净潜变量 $x_0$ 与噪声 $\epsilon$，借助按线性切线预热 $\min(1, (\text{step}+1)/\text{tangent\_warmup\_steps})$ 缩放的 Pseudo-Huber `scm_consistency_loss` 强制满足自一致性 $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \operatorname{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$（当 $t_{\text{lo}} \le 10^{-4}$ 时取精确 $x_0$ 边界）。
- **对象**：`ScmBatchItem`、`ScmConfig`、`ScmTrainer<G: GeneratorBackend>`。
- **为何归属 `distill::`**：面向 1–2 步采样的连续时间一致性蒸馏，不涉及奖励或 MDP 价值函数。
- **FFI 暴露**：`synop_rl_scm_consistency_loss`、`synop_rl_scm_trainer_{new,step,free}`（`SynopScmTrainerHandle`、`SynopRlScmConfig`）。

### 训练器 10 — `MeanFlowTrainer`（`crates/synop-framework/src/distill/mean_flow.rs`）

- **论文引用**：**Geng et al. (CMU / MIT, NeurIPS 2025)** — *Mean Flows for One-step Generative Modeling* (`arXiv:2505.13447`)。
- **数学目标与精确解析势能**：
  在任意区间 $[r, t] \subseteq [0, 1]$ 上，构造带停止梯度的平均速度目标（支持可选 JVP $L_2$-范数裁剪）：
  $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\mathrm{JVP}\!\left(\frac{du}{dt}\right)\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2 + c)^p}\right)$$
  $$\mathcal{L} = w \cdot \frac{1}{D}\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2, \qquad \frac{\partial \Phi_p}{\partial u_{\text{pred}, i}} = w \cdot \frac{2}{D}(u_{\text{pred}, i} - u_{\text{tgt}, i})$$
  同时计算精确原函数平滑势能 `effective_potential_loss`（$p = 1$ 时为 $\frac{1}{D}\ln(1 + \|e\|_2^2/c)$，$p \neq 1$ 时为 $\frac{1}{D}\frac{(\|e\|_2^2 + c)^{1-p} - c^{1-p}}{1-p}$）以及 `one_step_nfe_residual`（$\sqrt{\operatorname{MSE}}$）。
- **对象**：`MeanFlowConfig`、`MeanFlowStepOutput`、`mean_flow_step`、`mean_flow_fixed_weight_surrogate`、`MeanFlowTrainer`（`step_mean_flow`）。
- **为何归属 `distill::`**：直接面向 1-NFE 的流场平均速度恒等式蒸馏。
- **FFI 暴露**：`synop_mean_flow_step`（`SynopMeanFlowResult`）。

### 训练器 11 — `ShortcutScfmTrainer`（`crates/synop-framework/src/distill/shortcut_scfm.rs`）

- **论文引用**：**Frans et al. (UC Berkeley, ICLR 2025)** — *One Step Diffusion via Shortcut Models* (`arXiv:2410.12557`)；**Yang et al. (2024)** — *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency* (`arXiv:2407.02398`)；**Lipman et al. (Meta AI, ICLR 2023)** — *Flow Matching for Generative Modeling* (`arXiv:2210.02747`)。
- **数学目标**：
  计算欧拉中点 $x_{t+d} = x_t + d\, s_1$（`shortcut_midpoint_state`）、二进步长 $\{2^{-K}, \dots, 2^{-1}\}$（`shortcut_step_sizes`）以及停止梯度自一致性目标 $s_{\text{tgt}} = \frac{1}{2}(s_1 + s_2)$，并组合三项精确解析 MSE 目标：
  $$\mathcal{L} = \frac{w_{\text{sc}}}{D}\|s_{2d} - s_{\text{tgt}}\|_2^2 + \frac{w_{\text{fm}}}{D}\|s_{\text{base}} - v_{\text{true}}\|_2^2 + \frac{4 d^2 w_{\text{cum}}}{D}\|s_{2d} - s_{\text{cum}}\|_2^2$$
  返回精确解析梯度 `d_s_2d` 与可选 `d_s_base`。
- **对象**：`ShortcutScfmConfig`、`ShortcutScfmStepOutput`、`shortcut_midpoint_state`、`cumulative_velocity_from_steps`、`shortcut_step_sizes`、`shortcut_scfm_step`、`ShortcutScfmTrainer`（`step_shortcut`）。
- **为何归属 `distill::`**：纯步长条件化速度自一致性蒸馏。
- **FFI 暴露**：`synop_shortcut_scfm_step`（`SynopShortcutScfmResult`）。

### 训练器 12 — `AudioLmOpdTrainer`（`crates/synop-framework/src/distill/audio_opd.rs`）

- **论文引用**：GKD (`arXiv:2306.13649`)、MiniLLM (`arXiv:2306.08543`)。
- **数学目标**：将 `AudioLmRollout` 还原为文本 + $Q$ 个 RVQ 码本流，并支持两种范式（`AudioLmOpdMode`）：
  - `SpeechToSpeech`：对照完整 Audio LM 教师，在文本与全部 $Q$ 个 RVQ 码本上应用加权 `opd_divergence_loss`。
  - `TextTeacherToAudioStudent`：跨模态 OPD，由纯文本 LLM 教师监督文本/语义流（`text_weight`），同时由声学 `ReferencePolicy` 通过反向 KL 锚定 RVQ 码本（`acoustic_anchor_weight`），以保持语音自然度与说话人身份特征。
- **对象**：`AudioLmOpdMode`、`AudioLmOpdConfig`、`AudioLmOpdTrainer<P: PolicyBackend>`。
- **为何归属 `distill::`**：由教师对数概率驱动的在策略跨模态/语音知识蒸馏。
- **FFI 暴露**：`synop_rl_audio_lm_opd_trainer_{new,step,free}`（`SynopAudioLmOpdTrainerHandle`、`SynopRlAudioLmOpdConfig`）。

### 训练器 13 — `OfflineStreamingConsistencyTrainer`（`crates/synop-framework/src/distill/asr_consistency.rs`）

- **论文引用**：**Yu et al. (Google, ICLR 2021)** — *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling* (`arXiv:2010.06030`)。
- **数学目标**：
  在活跃帧 $f \in \mathcal{F}_{\text{act}}$ 上将全上下文离线 ASR 教师帧 logits $z_{T,f}$ 蒸馏至低延迟分块流式学生 logits $z_{S,f}$：
  $$\mathcal{L} = w_{\text{distill}} \frac{T^2}{|\mathcal{F}_{\text{act}}|} \sum_{f \in \mathcal{F}_{\text{act}}} D\!\left(p_{T,f}^{(T)},\, p_{S,f}^{(T)}\right) + w_{\text{ce}} \frac{1}{|\mathcal{F}_{\text{lbl}}|} \sum_{f \in \mathcal{F}_{\text{lbl}}} \bigl(-\log p_{S,f}^{(1)}(y_f)\bigr)$$
  计算精确逐帧解析梯度 `d_student_logits[frame][vocab]`、整体 `top1_agreement` 以及可选 CTC `non_blank_top1_agreement`（排除 `blank_token_id`）。
- **对象**：`AsrConsistencyConfig`、`AsrConsistencyStepOutput`、`asr_consistency_sequence_step`、`asr_consistency_frame_step`、`OfflineStreamingConsistencyTrainer`（`step_sequence`、`step_frame`）。
- **为何归属 `distill::`**：原地离线到流式声学蒸馏，不涉及任何 RL 探索。
- **FFI 暴露**：位于 `synop-framework::distill` 的 Rust 原生实现（复用 `OpdDivergenceKind`）。

### 训练器 14 — `SelfForcingVideoTrainer`（`crates/synop-framework/src/distill/self_forcing.rs`）

- **论文引用**：**Huang et al. (Adobe Research / UT Austin, NeurIPS 2025)** — *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* (`arXiv:2506.08009`)；**Chen et al. (MIT, NeurIPS 2024)** — *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion* (`arXiv:2407.01392`)。
- **数学目标**：以学生**自身先前生成的分块**为条件（`build_causal_cond`）滚动生成 $K$ 个因果视频分块，从而消除自回归暴露偏差（exposure bias）；在自滚动分块上运行在线伪分数批判器去噪，应用带可选尾部梯度截断（`grad_horizon_chunks`）的因果 `dmd_score_matching_grad`，并在 `video_temporal_consistency_loss` 之外叠加跨分块接缝连续性梯度 $2 w_{\text{seam}} (x_k - x_{k-1})/D$。
- **对象**：`SelfForcingVideoItem`、`SelfForcingConfig`、`SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`。
- **为何归属 `distill::`**：基于自滚动视频轨迹的因果分数匹配蒸馏。
- **FFI 暴露**：`synop_rl_self_forcing_video_trainer_{new,step,free}`（`SynopSelfForcingVideoTrainerHandle`、`SynopRlSelfForcingConfig`）。

### 训练器 15 — `CausVidWorldDistillTrainer`（`crates/synop-framework/src/distill/causvid.rs`）

- **论文引用**：**Yin et al. (MIT / Adobe, CVPR 2025)** — *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (`arXiv:2412.07772`, CausVid)；**Huang et al. (2025)** — *Vid2World: Crafting Video Diffusion Models to Interactive World Models* (`arXiv:2505.14357`)。
- **数学目标**：
  以归一化帧权重 $w_f$（显式指定或按几何衰减 `frame_weight_decay^f`）在 $T$ 帧上将双向教师蒸馏为因果动作条件化世界模型：
  - **分数 / DMD 蒸馏**：有效目标 $s_{\text{eff}, f} = s_{\text{teach}, f} - w_{\text{dmd}}\frac{s_{\text{fake}, f} - s_{\text{teach}, f}}{\text{norm}_f}$，损失 $\ell_{\text{sm}}(f) = \frac{1}{D}\|s_{\text{stud}, f} - s_{\text{eff}, f}\|_2^2$。
  - **动作引导一致性**（`ActionGuidanceScores`）：将学生动作增量对齐至缩放后的教师动作增量：
    $$\ell_{\text{act}}(f) = \frac{1}{D}\left\|(s_{\text{stud}, f} - s_{\text{stud,uncond}, f}) - \gamma_a (s_{\text{teach}, f} - s_{\text{teach,uncond}, f})\right\|_2^2$$
  返回精确解析梯度 `d_student_score` 与 `d_student_uncond_score`。
- **对象**：`CausVidConfig`、`ActionGuidanceScores<'a>`、`CausVidStepOutput`、`causvid_world_distill_step`、`CausVidWorldDistillTrainer`（`step_world_distill`）。
- **为何归属 `distill::`**：双向到因果分数匹配与 CFG/动作引导蒸馏。
- **FFI 暴露**：位于 `synop-framework::distill` 的 Rust 原生实现。

### 训练器 16 — `ReflTrainer`（`crates/synop-framework/src/distill/refl.rs`）

- **论文引用**：**Xu et al. (Tsinghua / Zhipu AI, NeurIPS 2023)** — *ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation* (`arXiv:2304.05977`, ReFL)；**Clark et al. (Google DeepMind, ICLR 2024)** — *Directly Fine-Tuning Diffusion Models on Differentiable Rewards* (`arXiv:2309.17400`, DRaFT)。
- **数学目标**：通过 `DifferentiableReward::score_and_grad` 将解析奖励梯度直接反向传播穿过最后 `trunc_backprop_steps` 步（DRaFT-$K$），将 $-w_r \nabla_{\hat{v}} R$ 与来自 `refl_direct_reward_loss` 的预训练速度/噪声锚定 MSE 梯度合并。
- **对象**：`DifferentiableReward` trait、`ReflConfig`、`ReflTrainer<P: PolicyBackend>`。
- **为何归属 `distill::`**：通过可微奖励模型与锚定回归直接进行解析微分，而非采用随机 RL 策略梯度或重要性采样。
- **FFI 暴露**：`synop_rl_refl_direct_reward_loss`、`synop_rl_refl_trainer_{new,step,free}`（`SynopReflTrainerHandle`、`SynopRlReflConfig`）。

---

## 7. 模块 IV：`rl::` — 纯强化学习（横跨 8 大领域的 15 个活跃训练器）

### 7.1 LLM 在策略策略梯度、智能体 RLVR 与级联 RL（4 个训练器）

#### 训练器 17 — `PpoTrainer`（`crates/synop-framework/src/rl/trainers/llm/ppo.rs`）
- **论文引用**：PPO (Schulman et al., 2017, `arXiv:1707.06347`)；GAE (Schulman et al., ICLR 2016, `arXiv:1506.02438`)；InstructGPT RLHF (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`)。
- **数学目标**：构造逐 Token 塑形奖励 $r_t = -\beta_{\text{kl}} \widehat{\mathrm{KL}}_t + \mathbf{1}_{t=T-1} R_{\text{seq}}$，通过 `GaeEstimator` 计算归一化的逐序列优势与价值目标 $R_t$，并执行 `ppo_epochs` 轮迭代以最小化 $\mathcal{L}_{\text{PPO}} + c_{\text{vf}} \cdot \frac{1}{2T}\sum_t (V_\theta(s_t) - R_t)^2$。
- **对象**：`PpoConfig`、`PpoTrainer<P: PolicyBackend>`（支持可选 `ReferencePolicy`、`WeightSyncPort`、`Callback`）。
- **为何归属 `rl::`**：经典的在策略 Actor-Critic RLHF，具备在线 rollout、批判器价值回归与 GAE。
- **FFI 暴露**：`synop_rl_ppo_trainer_{new,step,free}`（`SynopPpoTrainerHandle`、`SynopRlPpoConfig`）。

#### 训练器 18 — `GrpoTrainer`（`crates/synop-framework/src/rl/trainers/llm/grpo.rs`）
- **论文引用**：DeepSeekMath (`arXiv:2402.03300`)、DeepSeek-R1 (`arXiv:2501.12948`)、Dr. GRPO (`arXiv:2503.20783`)、DAPO (`arXiv:2503.14476`)、RLOO (`arXiv:2402.14740`)、CISPO / MiniMax-M1 (`arXiv:2506.13585`)、GSPO (`arXiv:2507.18071`)。
- **数学目标**：为每条提示词生成 `group_size` 条 rollout，可选丢弃零方差分组（当 $\sigma_g < 10^{-6}$ 时启用 `drop_zero_std_groups`，即 DAPO 动态采样），计算组内相对优势（`GrpoAdvantageKind::{StandardGrpo, DrGrpo, Rloo}`），并通过 `surrogate_policy_loss_masked`（`PpoClip`、`Cispo` 或 `Gspo`）运行 `ppo_epochs` 步带掩码代理更新。统一支持 `Tokens`、`Agentic`、`Denoising`、`Video` 与 `AudioLm` 载荷。
- **对象**：`GrpoAdvantageKind`、`GrpoConfig`、`GrpoTrainer<P: PolicyBackend>`（`train_step`、`train_prompt_batches`，支持可选 `CheckpointPort` 与 `WeightSyncPort`）。
- **为何归属 `rl::`**：无批判器在线组内相对 RLVR 策略优化。
- **FFI 暴露**：`synop_rl_grpo_trainer_{new,step,free}`（`SynopGrpoTrainerHandle`、`SynopRlGrpoConfig`）以及 `synop_rl_grpo_loss`、`synop_rl_grpo_loss_ex`、`synop_rl_cispo_loss_masked`、`synop_rl_gspo_loss_masked`。

#### 训练器 19 — `AgenticGrpoTrainer`（`crates/synop-framework/src/rl/trainers/llm/agentic_grpo.rs`）
- **论文引用**：**Jin et al. (UIUC et al., 2025)** — *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning* (`arXiv:2503.09516`)；**Feng et al. (ByteDance Seed, 2025)** — *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs* (`arXiv:2504.11536`)；DAPO (`arXiv:2503.14476`)；CISPO (`arXiv:2506.13585`)；GSPO (`arXiv:2507.18071`)。
- **数学目标**：将 GRPO 扩展至多轮工具调用与多智能体角色图（`AgenticTrajectory`）：
  1. **过期度 / 策略滞后守卫**：过滤代数滞后满足 $\text{gen}_{\text{policy}} - \text{gen}_{\text{traj}} > \text{max\_policy\_lag}$ 的轨迹。
  2. **严格环境 Token 掩码**：对 `<tool_response>` Token（`loss_mask[t] == 0`）强制施加精确为 `0.0` 的损失与梯度。
  3. **分层过程 + 结果信用分配**：在 `turn_spans()` 上计算反向折扣逐轮过程回报 $G_k^{\text{turn}} = r_k^{\text{turn}} + \gamma_{\text{turn}} G_{k+1}^{\text{turn}}$，为第 $k$ 轮中的每个活跃 Token 分配混合优势 $\hat{A}_{k,t} = \hat{A}_{\text{outcome}} + w_{\text{turn}} G_k^{\text{turn}}$，并结合 DAPO Clip-Higher（`clip_low = 0.2, clip_high = 0.28`）与可选 `SurrogateObjective` 进行优化。
- **对象**：`AgenticGrpoConfig`、`AgenticGrpoTrainer<P: PolicyBackend>`（`train_step`、`train_prompt_batches`），记录 `agentic/{active_token_fraction,masked_tokens,active_groups,dropped_zero_std_groups,dropped_stale_samples,mean_turns,max_policy_lag,unique_roles}`。
- **为何归属 `rl::`**：具备离策略滞后守卫与过程奖励信用分配的多轮环境交互式智能体 RLVR。
- **FFI 暴露**：位于 `synop-framework::rl` 的 Rust 原生有状态编排器；其底层带掩码代理内核（`synop_rl_ppo_clip_loss_masked`、`synop_rl_cispo_loss_masked`、`synop_rl_gspo_loss_masked`）已通过 C99 FFI 暴露。

#### 训练器 20 — `CascadeRlOrchestrator`（`crates/synop-framework/src/rl/trainers/llm/cascade_rl.rs`）
- **论文引用**：**Wang et al. (Shanghai AI Laboratory, 2025)** — *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (`arXiv:2508.18265`, Cascade RL)。
- **数学目标**：在单一累计 KL 预算 $B_{\text{total}}$ 下编排由粗到细的两阶段 RL 管线：
  1. **阶段 1（`CascadeRlStage::OfflinePreference`）**：调用 `alignment::losses::dpo_loss`，同时通过 `kl_divergence` 核算每步 KL 消耗。
  2. **显式 KL 预算交接（`CascadeKlHandoff`）**：由 `CascadeTransitionPolicy::{Either, Both}` 依据 `min_offline_steps`、`target_margin`、`max_offline_steps` 或阶段 1 KL 上限 $B_{\text{total}} \cdot f_{\text{off}}$ 触发（也可通过 `force_transition_to_online` 手动触发）。移交剩余预算 $B_{\text{on}} = \max(0, B_{\text{total}} - \mathrm{KL}_{\text{off}})$，并在阶段 1 超支时收紧阶段 2 初始惩罚系数 $\beta_{\text{on}} = \min\!\bigl(\beta_{\max},\, \beta_{\text{init}} \cdot \frac{B_{\text{on,nom}}}{\max(B_{\text{on}}, 10^{-6})}\bigr)$。
  3. **阶段 2（`CascadeRlStage::OnlineGrpo`）**：执行 `grpo_loss_masked`（标准 GRPO 或 Dr. GRPO），并在剩余预算低于 $0.5 B_{\text{on}}$ 后动态收紧 $\beta_{\text{on}}$。
- **对象**：`CascadeRlStage`、`CascadeTransitionPolicy`、`CascadeRlConfig`、`CascadeKlHandoff`、`CascadeOfflineStepOutput`、`CascadeOnlineStepOutput`、`CascadeRlTelemetry`、`CascadeRlOrchestrator`（`step_offline_preference`、`force_transition_to_online`、`step_online_grpo`、`telemetry`）。
- **为何归属 `rl::`**：统筹端到端在线 RL 课程学习，其带 KL 预算的状态机负责驱动第 2 阶段在线 GRPO。
- **FFI 暴露**：构建于 FFI 暴露的 `synop_rl_dpo_loss` 与 `synop_rl_grpo_loss_ex` 之上的 Rust 原生编排器。

---

### 7.2 图像与视频扩散 / 流匹配 RL（2 个训练器）

#### 训练器 21 — `FlowGrpoTrainer` 与 GRPO-Guard（`crates/synop-framework/src/rl/trainers/diffusion/flow_grpo.rs`）
- **论文引用**：**Black et al. (UC Berkeley, ICLR 2024)** — *Training Diffusion Models with Reinforcement Learning* (`arXiv:2305.13301`, DDPO)；**Liu et al. (NeurIPS 2025)** — *Flow-GRPO: Training Flow Matching Models via Online RL* (`arXiv:2505.05470`)；**Xue et al. (2025)** — *DanceGRPO: Unleashing GRPO on Visual Generation* (`arXiv:2505.07818`)；**Wang et al. (2025)** — *GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping* (`arXiv:2510.22319`)。
- **数学目标**：通过 `ddpo_flow_grpo_loss` 优化 5D `[B, T, C, H, W]` `DenoisingTrajectory` rollout，并支持可选的视频早中期时间步增强（`video_early_step_boost`）。挂载 `GrpoGuardConfig`（`with_grpo_guard`）时，计算每组每时间步的跨组对数比率方差 $\sigma_t = \sqrt{\operatorname{Var}_g(\delta_t) + \epsilon_v}$，构造调节尺度 $s_t = \max(1, \sigma_t / \sigma_{\text{target}})$（当 `always_normalize = true` 时恒取 $s_t = \sigma_t / \sigma_{\text{target}}$），形成受调控比率 $\tilde{r}_i = \operatorname{clip}(\exp(\delta_i / s_t), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$，并施加精确链式法则梯度缩放 $-w_t r_i \hat{A}_i / s_t$，防止在高方差噪声步上出现隐式奖励过优化。
- **对象**：`GrpoGuardConfig`、`GrpoGuardRatioOutput`、`grpo_guard_regulated_ratio`、`FlowGrpoConfig`、`FlowGrpoTrainer<P: PolicyBackend>`。
- **为何归属 `rl::`**：基于多步去噪 MDP 的在线 SDE 策略梯度强化学习。
- **FFI 暴露**：`synop_grpo_guard_regulated_ratio`（`SynopGrpoGuardConfig`、`SynopGrpoGuardResult`）、`synop_rl_ddpo_flow_grpo_loss`、`synop_rl_flow_grpo_trainer_{new,step,free}`（`SynopFlowGrpoTrainerHandle`、`SynopRlFlowGrpoConfig`）。

#### 训练器 22 — `VideoGrpoTrainer`（`crates/synop-framework/src/rl/trainers/video/video_grpo.rs`）
- **论文引用**：DanceGRPO (`arXiv:2505.07818`)、Diffusion Forcing (`arXiv:2407.01392`)。
- **数学目标**：使用塑形奖励 $r_{\text{shaped}} = r_{\text{raw}} - \mathcal{L}_{\text{temp}}(\text{frame\_latents}; w_{\text{smooth}}, w_{\text{flicker}})$（`video_temporal_consistency_loss`）评估 `VideoTrajectory` 分块，归一化组内优势（`StandardGrpo`/`DrGrpo`/`Rloo`），并通过 `ddpo_flow_grpo_loss` 更新分块对数概率，同时以 `early_chunk_weight` 重点加权决定全局布局与运动的早期分块。
- **对象**：`VideoGrpoConfig`、`VideoGrpoTrainer<P: PolicyBackend>`。
- **为何归属 `rl::`**：面向视频生成轨迹、带时空奖励塑形的在线组内相对强化学习。
- **FFI 暴露**：`synop_rl_video_grpo_trainer_{new,step,free}`（`SynopVideoGrpoTrainerHandle`、`SynopRlVideoGrpoConfig`）。

---

### 7.3 音频语言模型 RL（1 个训练器）

#### 训练器 23 — `AudioLmGrpoTrainer`（`crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`）
- **论文引用**：DeepSeekMath (`arXiv:2402.03300`)、SpeechAlign (`arXiv:2404.05600`)。
- **数学目标**：用全双工语速对齐惩罚塑形多轴语音奖励 $r = r_{\text{raw}} - w_{\text{align}} \mathcal{L}_{\text{align}}(\text{alignment\_spans})$，计算组内优势，并应用带差异化 `text_weight` 与逐码本 `codebook_weights` 的 `rvq_multi_codebook_grpo_loss`。同时内置 `negative_wer_reward(reference_words, hypothesis_words)`，计算精确 Levenshtein 词编辑距离 $-\mathrm{edit\_dist}(R, H) / \max(|R|, 1) \in (-\infty, 0]$，支撑可验证的 ASR/TTS RLVR。
- **对象**：`AudioLmGrpoConfig`、`negative_wer_reward`、`AudioLmGrpoTrainer<P: PolicyBackend>`。
- **为何归属 `rl::`**：在联合文本 + 多码本 RVQ 动作流上执行的在线组内相对策略优化。
- **FFI 暴露**：`synop_negative_wer_reward`、`synop_rl_rvq_multi_codebook_grpo_loss`、`synop_rl_audio_text_alignment_loss`、`synop_rl_audio_lm_grpo_trainer_{new,step,free}`（`SynopAudioLmGrpoTrainerHandle`、`SynopRlAudioLmGrpoConfig`）。

---

### 7.4 通用在策略 / 离策略控制 RL（3 个训练器）

#### 训练器 24 — `EnvPpoTrainer`（`crates/synop-framework/src/rl/trainers/control/env_ppo.rs`）
- **论文引用**：PPO (`arXiv:1707.06347`)、GAE (`arXiv:1506.02438`)。
- **数学目标**：从向量化 `VecEnv` 收集 `rollout_steps * num_envs` 条转移，对非终止尾部状态自举价值 $V(s_T)$ 以通过 `GaeEstimator` 计算精确的逐环境优势与回报，并经由 `ControlActorCritic` 执行 `ppo_epochs` 轮裁剪代理 + 批判器 MSE 更新。
- **对象**：`ActorCriticAction`、`ActorCriticEval`、`ControlActorCritic` trait、`EnvPpoConfig`、`EnvPpoTrainer<A: ControlActorCritic, E: VecEnv>`。
- **为何归属 `rl::`**：经典向量化在策略 Actor-Critic 环境强化学习。
- **FFI 暴露**：`synop_rl_env_ppo_trainer_{new,step,free}`（`SynopEnvPpoTrainerHandle`、`SynopRlEnvPpoConfig`）。

#### 训练器 25 — `SacTrainer`（`crates/synop-framework/src/rl/trainers/control/sac.rs`）
- **论文引用**：**Haarnoja et al. (UC Berkeley, ICML 2018)** — *Soft Actor-Critic* (`arXiv:1801.01290`)；**Haarnoja et al. (2018)** — *Soft Actor-Critic Algorithms and Applications* (`arXiv:1812.05905`)；**Fujimoto et al. (ICML 2018)** — 双重裁剪 Q (`arXiv:1802.09477`)；**Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`)。
- **数学目标**：最大熵离策略连续控制，采用裁剪双目标批判器 $y = r + \gamma (1 - d) \bigl(\min(Q_{\bar{1}}, Q_{\bar{2}})(s', a') - \alpha \log \pi(a' \mid s')\bigr)$、结合 PER 优先级更新的 `sac_critic_loss`、`sac_actor_loss`、在 $\log \alpha \in [-10, 4]$ 上执行的自动对偶温度更新（`sac_alpha_loss`）以及 Polyak 目标网络软更新 $\bar{\theta} \leftarrow \tau \theta + (1 - \tau)\bar{\theta}$。
- **对象**：`SacActorSample`、`SacAgentBackend` trait、`SacConfig`、`SacTrainer<A: SacAgentBackend, E: Env, B: ReplayBuffer>`。
- **为何归属 `rl::`**：带经验回放记忆的离策略最大熵 Actor-Critic 控制。
- **FFI 暴露**：`synop_rl_sac_{critic,actor,alpha}_loss`、`synop_rl_sac_trainer_{new,step,free}`（`SynopSacTrainerHandle`、`SynopRlSacConfig`）。

#### 训练器 26 — `DqnTrainer`（`crates/synop-framework/src/rl/trainers/control/dqn.rs`）
- **论文引用**：**van Hasselt, Guez & Silver (DeepMind, AAAI 2016)** — *Deep Reinforcement Learning with Double Q-learning* (`arXiv:1509.06461`)；**Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`)。
- **数学目标**：线性退火 $\epsilon$-贪婪探索与 Double-DQN 目标解耦（在线网络选择 argmax 动作，目标网络评估价值）：
  $$y = r + \gamma (1 - d)\, Q_{\text{target}}\!\left(s',\, \arg\max_{a'} Q_{\text{online}}(s', a')\right)$$
  最小化重要性采样加权的 `double_dqn_huber_loss`，基于 TD 误差更新 PER 优先级，并每隔 `target_update_every` 梯度步同步目标网络（`target_tau == 1.0` 时执行硬拷贝，否则执行 Polyak 软更新）。
- **对象**：`DqnAgentBackend` trait、`DqnConfig`、`DqnTrainer<A: DqnAgentBackend, E: Env, B: ReplayBuffer>`。
- **为何归属 `rl::`**：离策略离散动作值函数 TD 控制。
- **FFI 暴露**：`synop_rl_double_dqn_huber_loss`、`synop_rl_dqn_trainer_{new,step,free}`（`SynopDqnTrainerHandle`、`SynopRlDqnConfig`）。

---

### 7.5 多智能体 CTDE RL（1 个训练器）

#### 训练器 27 — `MappoTrainer`（`crates/synop-framework/src/rl/trainers/multi_agent/mappo.rs`）
- **论文引用**：**Yu et al. (Tsinghua / UC Berkeley, NeurIPS 2022)** — *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (`arXiv:2103.01955`)。
- **数学目标**：实现中心化训练、去中心化执行（Centralized Training, Decentralized Execution，CTDE）：每个智能体 $i$ 仅依据局部观测 $o_i$ 选择动作，而其批判器在 `use_centralized_critic = true` 时估计 $V_i(s_{\text{global}})$（MAPPO），或在 `false` 时估计 $V_i(o_i)$（IPPO）。支持合作/混合动机奖励融合 $r_i^{\text{blend}} = w r_i + (1 - w) r_{\text{team}}$、带中心化价值自举的逐智能体 GAE、`ppo_clip_loss_masked` 以及可选 `WeightSyncPort` 发布。
- **对象**：`MappoConfig`、`MappoTrainer<A: MultiAgentActorCritic, E: MultiAgentEnv>`。
- **为何归属 `rl::`**：面向同步多智能体环境的在策略多智能体 Actor-Critic 强化学习。
- **FFI 暴露**：位于 `synop-framework::rl`、构建于 FFI 暴露的 `ppo_clip_loss_masked` 与 `GaeEstimator` 之上的 Rust 原生训练器。

---

### 7.6 基于模型的世界模型 RL（1 个训练器）

#### 训练器 28 — `DreamerTrainer`（`crates/synop-framework/src/rl/trainers/world/dreamer.rs`）
- **论文引用**：**Hafner et al. (Google DeepMind, 2023 / Nature 2025)** — *Mastering Diverse Domains through World Models* (`arXiv:2301.04104`, DreamerV3)；**Sutton (ACM SIGART Bulletin, 1991)** — *Dyna* (`DOI: 10.1145/122344.122377`)。
- **数学目标**：交替执行：（1）经由 `WorldModelBackend::act_real` 在真实环境中采集数据；（2）在经验回放批次上训练潜空间动力学 + 重建 + 奖励 + 延续概率世界模型（`WorldModelUpdateStats` 配带自由比特的 `world_dynamics_kl_loss`）；（3）展开长度为 `imagination_horizon` 的潜空间想象 rollout；（4）在想象空间内利用 `dreamer_lambda_returns` 与优势 $\hat{A}_t = R_t^\lambda - V(z_t)$ 更新 Actor-Critic。
- **对象**：`DreamerConfig`、`DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`。
- **为何归属 `rl::`**：在学得的潜空间世界模型想象内部优化 Actor-Critic 行为的基于模型强化学习。
- **FFI 暴露**：`synop_rl_dreamer_lambda_returns`、`synop_rl_world_dynamics_kl_loss`、`synop_rl_symlog`、`synop_rl_symexp`、`synop_rl_dreamer_trainer_{new,step,free}`（`SynopDreamerTrainerHandle`、`SynopRlDreamerConfig`）。

---

### 7.7 机器人与 VLA 动作分块 / 流策略 RL（3 个训练器）

#### 训练器 29 — `RoboticsChunkPpoTrainer`（`crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`）
- **论文引用**：**Zhao et al. (Stanford / UC Berkeley, RSS 2023)** — *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (`arXiv:2304.13705`, ACT Action Chunking)；PPO (`arXiv:1707.06347`)；Dyna (`DOI: 10.1145/122344.122377`)。
- **数学目标**：执行带确定性物理安全投影的滚动时域 `[horizon * action_dim]` 动作分块 rollout（`clamp_action_chunk_safe`：强制关节边界 $[l_d, h_d]$ 与相邻步摆率上限 $|a_{t,d} - a_{t-1,d}| \le \Delta_{\max}$，触发钳制时重新评估精确实际执行对数概率，并将奖励塑形为 $r_{\text{shaped}} = r - c_{\text{safe}} \cdot N_{\text{viol}}$）。经由 `kl_beta` 将策略更新锚定至预训练 VLA/BC 参考策略，并可选混入 Dyna / 世界动作模型（WAM）合成动作分块（`ChunkWorldImaginer`），配合分段 GAE 与梯度权重 $w_{\text{imag}} / (1 + w_{\text{imag}})$。
- **对象**：`clamp_action_chunk_safe`、`RoboticsChunkPpoConfig`、`RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`。
- **为何归属 `rl::`**：带安全约束与 Dyna 想象混合的在策略滚动时域机器人 PPO。
- **FFI 暴露**：位于 `synop-framework::rl`、构建于 FFI 暴露的 `ppo_clip_loss_masked` 与 `GaeEstimator` 之上的 Rust 原生训练器。

#### 训练器 30 — `ReinFlowTrainer`（`crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`）
- **论文引用**：**Zhang et al. (NeurIPS 2025)** — *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* (`arXiv:2505.22094`)。
- **数学目标与精确解析梯度**：
  通过注入可学习的步噪声 $\sigma_{k,d} = \exp(\log \sigma_{k,d})$（限定于 `min_log_sigma..=max_log_sigma`），将 $K$ 步确定性流匹配 ODE 策略转化为离散时间高斯 SDE：
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \left[-\frac{1}{2}\sum_{d=0}^{D-1} \left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right)\right]$$
  $$H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1} \left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right), \qquad \mathcal{L} = -\min(r\hat{A}, \tilde{r}\hat{A}) - c_{\text{ent}} H(\pi_\theta) + \beta_{\text{kl}} \widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
  同时计算关于流均值与探索噪声的精确解析梯度：
  $$\frac{\partial \mathcal{L}}{\partial \mu_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta} \cdot \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \mathcal{L}}{\partial \log \sigma_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta}\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1\right) - c_{\text{ent}}$$
- **对象**：`ReinFlowConfig`、`ReinFlowStepOutput`、`ReinFlowTrajectoryInput<'a>`、`ReinFlowGroupReport`、`reinflow_gaussian_log_prob`、`reinflow_step_loss`、`ReinFlowTrainer`（用于 PPO 的 `step_trajectory`，以及用于组内相对 GRPO / Dr. GRPO 的 `step_group`）。
- **为何归属 `rl::`**：直接微调多步流匹配机器人/VLA 策略的在线 SDE 策略梯度强化学习。
- **FFI 暴露**：`synop_reinflow_step_loss`（`SynopReinFlowConfig`、`SynopReinFlowResult`）。

#### 训练器 31 — `FlowQlearningTrainer`（`crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`）
- **论文引用**：**Park, Li & Levine (UC Berkeley, ICML 2025)** — *Flow Q-Learning* (`arXiv:2502.02538`, FQL)；**Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`)。
- **数学目标（零 BPTT 三项联合更新）**：
  借助三项同步优化目标，彻底消除穿过步数较多的流 ODE 进行反向传播的不稳定性：
  1. **多步流行为克隆损失**（采用 `flow_bc_interpolant` $a_t = (1-t)a_0 + t a_1$）：$\mathcal{L}_{\text{bc}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2$，梯度为 $\frac{2 w_{\text{bc}}}{D}(v_\theta - (a_1 - a_0))$。
  2. **Bellman TD 批判器损失**：$y = r + \gamma(1-d)Q_{\bar{\psi}}(s', a')$，$\mathcal{L}_q = (Q_\psi - y)^2$，梯度为 $2 w_q (Q_\psi - y)$。
  3. **单步蒸馏执行器损失（零 ODE 反向传播）**：
     $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{\text{1step}}) + \frac{\alpha_{\text{distill}}}{D}\|a_{\text{1step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2, \qquad \frac{\partial \mathcal{L}_{\text{tot}}}{\partial a_{\text{1step}, i}} = w_a\!\left(-\frac{\partial Q_\psi}{\partial a_i} + \frac{2\alpha_{\text{distill}}}{D}(a_{\text{1step}, i} - a_{\text{flow}, i})\right)$$
- **对象**：`FlowQlearningConfig`、`FqlStepInput<'a>`、`FqlStepOutput`、`FqlBatchReport`、`flow_bc_interpolant`、`fql_step`、`FlowQlearningTrainer`（`step_fql`、`step_fql_batch`）。
- **为何归属 `rl::`**：通过 Bellman 回溯优化高表达力流策略的离策略 / 离线转在线 Q 学习 Actor-Critic。
- **FFI 暴露**：`synop_fql_step`（`SynopFqlConfig`、`SynopFqlResult`）。

---

## 8. 校准 System-1 决策（`synop-serve::exec::decision`）与 Layer 6 RLCD（`synop-framework::rl::calibrated_decision`）

**经验证论文**：
- **Gneiting & Raftery (Journal of the American Statistical Association, 2007)** — *Strictly Proper Scoring Rules, Prediction, and Estimation* (`DOI: 10.1198/016214506000001437`)
- **Guo, Pleiss, Sun & Weinberger (Cornell, ICML 2017)** — *On Calibration of Modern Neural Networks* (`arXiv:1706.04599`)
- **Geifman & El-Yaniv (Technion, NeurIPS 2017)** — *Selective Classification for Deep Neural Networks* (`arXiv:1705.08500`)

### 8.1 Layer 5 纯推理运行时（`crates/synop-serve/src/exec/decision.rs`）

Layer 5 将有界候选集合编译为前缀无关字典树，从而彻底消除自回归语言化开销（verbalization tax）：在单 Token 快速路径下以 $O(1)$ 零额外解码步为候选打分，在多 Token 路径下每条共享前缀边至多计算一次；随后经由阻尼 Newton-Raphson 温度缩放校准概率，并在触发 System-2 深度推理前强制执行选择性分类拒答门控。Layer 5 零导入任何 Layer 6 模块。

| Rust 对象 | 数学 / 算法机制 | 职责与 FFI 暴露 |
| :--- | :--- | :--- |
| `TrieNode`、`CandidateScoreVector`、`CandidateSuffixTrie` | Arena 分配的前缀无关字典树（`nodes[0]` = 根节点，父节点索引恒 `<` 子节点索引）。`from_candidates` 拒绝重叠前缀；`from_candidates_with_eos` 以 $O(\sum_k |c_k|)$ 复杂度为严格前缀追加 `eos_token_id`。单 Token 快速路径（`score_single_token_logits`）在 `f64` 精度下计算精确 $\ell_k = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$；多 Token 路径（`score_trie_log_probs`）每条字典树边至多查询一次 `node_log_probs(parent, tok)` 并累加 $\ell_k = \sum_{e \in \text{path}(k)} \log P(e)$。输出 `probabilities`、`confidence`（$\max_k p_k$）、`margin`（$p_{(1)} - p_{(2)}$）、`entropy`（$-\sum_k p_k \ln p_k$）与 `normalized_entropy`（$H / \ln K \in [0, 1]$）。 | 零语言化开销的精确候选打分。FFI：`synop_serve_score_decision_candidates`。 |
| `DecisionPrimitive`、`BinaryDecision`、`ChoiceDecision`、`OrdinalScoreDecision`、`DecisionOutput`、`evaluate_from_candidate_log_scores` | 强类型决策模式：`Binary`（`verdict = p_pos >= p_neg`）、`Choice`（$K \ge 2$）与 `OrdinalScore`（$K \ge 2$ 个有限量表分档 $\ell_k$，精确计算 $\mathbb{E}[L] = \sum_k \ell_k p_k$、$\operatorname{Var}(L) = \sum_k p_k(\ell_k - \mathbb{E}[L])^2$ 与 $\sigma_L = \sqrt{\operatorname{Var}(L)}$）。 | 强类型决策判决与不确定性统计量。FFI：`synop_serve_score_decision_candidates`（`SynopServeDecisionSummary`）。 |
| `CalibrationMetrics` & `compute_calibration_metrics` | 等宽置信度直方图分箱 $B_b = [b/M, (b+1)/M)$（Guo et al., 2017）：$\mathrm{ECE} = \sum_b \frac{|B_b|}{N}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$、$\mathrm{MCE} = \max_{b:|B_b|>0}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$、多分类 $\mathrm{Brier} = \frac{1}{N}\sum_{i,k}(p_{i,k} - \mathbf{1}[k=y_i])^2$ 与 $\mathrm{NLL}$。 | 留出集校准度诊断。FFI：`synop_serve_compute_calibration_metrics`（`SynopServeCalibrationMetrics`）。 |
| `TemperatureScaler` (`new`, `fit_from_logits`, `apply`, `apply_batch`) | 以阻尼 Newton-Raphson 求解 $T = e^u$（$\beta = e^{-u}$，$u \in [-10, 10]$）最小化批 NLL，使用精确解析导数：$g(u) = \frac{1}{N}\sum_i \beta(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i])$、Fisher 曲率 $F(u) = \frac{\beta^2}{N}\sum_i \operatorname{Var}_{p_i}(Z_i)$、精确 Hessian $H(u) = F(u) - g(u)$、正定性保护（当 $H > 10^{-8}$ 时取 $\kappa = H$，否则取 $\max(F, 10^{-6})$）、步长钳制 $[-4, 4]$ 以及 Armijo 回溯线搜索（$c_1 = 10^{-4}$）。 | 保持 argmax 准确率不变的事后校准（Guo et al., 2017）。FFI：`synop_serve_fit_temperature_newton`。 |
| `EscalationReason`、`EscalationDecision`、`EscalationPolicy` | 选择性分类拒答门控（Geifman & El-Yaniv, 2017），校验 4 项正交边界：`min_confidence`（`0.70`）、`min_margin`（`0.15`）、`max_normalized_entropy`（`0.65`）与可选 `max_ordinal_std`。仅当零边界违背时输出 `FastAccept`，否则输出 `EscalateSystem2 { reasons }`。 | System-1 $\to$ System-2 路由策略。FFI：`synop_serve_evaluate_escalation_gate`（`SynopServeEscalationResult`、`SYNOP_SERVE_ESCALATE_*`）。 |
| `DecisionGateTelemetry`、`DecisionGateTelemetrySnapshot`、`DecisionEvalReport`、`DecisionRuntime` | 无锁 `AtomicU64` 审计计数器（`total_decisions`、`fast_accepted`、`escalated`、`fast_accept_rate`、`escalation_rate`），与 `TemperatureScaler` 和 `EscalationPolicy` 组合封装于 `evaluate_single_token`、`evaluate_trie` 与 `evaluate_log_scores` 之后。 | 生产级审计/遥测与统一 Layer 5 决策门面。 |

### 8.2 Layer 6 RLCD 严格恰当评分与树因子分解反向传播（`crates/synop-framework/src/rl/calibrated_decision.rs`）

事后温度缩放仅调节单一标量 $T$，而 **RLCD（Reinforcement Learning for Calibrated Decisions，面向校准决策的强化学习）** 则直接在严格恰当评分规则（Gneiting & Raftery, 2007）下训练策略权重，从而使期望损失在且仅在预测概率 $p_\theta = \operatorname{softmax}(s/\tau)$ 等于真实条件结果分布 $q^*$ 时取得唯一最小值：

1. **`ProperScoringRule`（`LogScore`、`BrierScore`、`SphericalScore`、`CalibratedHybrid`）**：
   在缩放 logits $u = s / \tau$、概率分布 $p = \operatorname{softmax}(u)$ 与硬/软单纯形目标 $q \in \Delta^{K-1}$（`DecisionTarget::{Hard, Soft}`）上定义：
   - **`LogScore`**：$\mathcal{L}_{\log} = -\sum_k q_k \log p_k$，解析梯度为 $\frac{\partial \mathcal{L}}{\partial u_i} = p_i - q_i$。
   - **`BrierScore`**：$\mathcal{L}_{\text{Brier}} = \sum_k (p_k - q_k)^2$，精确 softmax-Jacobian 梯度为 $\frac{\partial \mathcal{L}}{\partial u_i} = p_i \bigl(2(p_i - q_i) - \sum_j 2 p_j (p_j - q_j)\bigr)$。
   - **`SphericalScore`**：$\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$，通过将 $\frac{\partial \mathcal{L}}{\partial p_i} = -\frac{q_i - \alpha (p_i / \|p\|_2)}{\|p\|_2}$（$\alpha = \langle q, p\rangle / \|p\|_2$）与 softmax Jacobian 复合得到精确梯度。
   - **`CalibratedHybrid`**：上述全部三种恰当评分规则与 $C^\infty$-平滑列表级间隔损失（`TreeListwiseMarginLoss`）的非负加权组合。
2. **`TreeListwiseMarginLoss`**：
   定义平滑最大竞争者 logit $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$，并评估 $\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}(m + M_{-y} - u_y)$（对软目标则取期望间隔 $\sum_y q_y \mathcal{L}_{\text{margin}}(u, y)$），在目标 $y$ 上给出精确梯度 $-\sigma(\text{viol})$，在竞争者上给出 $+\sigma(\text{viol}) \operatorname{softmax}_{k \neq y}(u_k)$。
3. **冻结参考 KL 锚定（`CalibratedDecisionObjective`）**：
   添加 $\beta_{\text{kl}}\,\mathrm{KL}(p_\theta \,\|\, p_{\text{ref}})$，其中 $p_{\text{ref}} = \operatorname{softmax}(r / \tau)$（只要满足 $s = r + c \mathbf{1}$ 即恒为 `0.0`），精确梯度为 $\beta_{\text{kl}} p_i \bigl((\log p_i - \log p_{\text{ref}, i}) - \mathrm{KL}\bigr) / \tau$。
4. **树因子分解字典树边反向传播（`calibrated_decision_loss`、`tree_factorized_calibrated_loss`、`tree_factorized_calibrated_soft_loss`、`tree_path_calibrated_step`、`CalibratedDecisionLossOutput`、`CalibratedDecisionStepOutput`）**：
   由于候选路径对数分数具有可加性（$s_k = \sum_{e \in \text{path}(k)} z_e$），`tree_path_calibrated_step` 精确反传逐边梯度 $g_e = \sum_{k:\, e \in \text{path}(k)} \frac{\partial \mathcal{L}}{\partial s_k}$。由 softmax 的平移不变性（$\sum_k \frac{\partial \mathcal{L}}{\partial s_k} = 0$）可知，**每一条共享根前缀边均自动获得精确为 `0.0` 的梯度**。
5. **有界严格恰当在线 RLCD 奖励与批校准评估（`rlcd_reward_from_outcome`、`evaluate_calibrated_batch`、`evaluate_calibrated_soft_batch`、`BatchCalibrationStats`）**：
   将类别概率 $p$ 与观测结果 $y$ 映射为 $[0, 1]$ 区间内的有界严格恰当奖励（`LogScore`：$1 + \frac{\ln\max(p_y, 10^{-12})}{-\ln(10^{-12})}$；`BrierScore`：$1 - \frac{1}{2}\|p - e_y\|_2^2$；`SphericalScore`：$p_y / \|p\|_2$；`CalibratedHybrid`：仅对恰当评分项作凸组合，显式剔除间隔项以保持严格恰当性！）。
6. **FFI 暴露（`crates/synop-ffi/src/rl/calibrated_masked.rs`）**：`synop_rl_calibrated_decision_loss`（`SynopRlCalibratedLossResult`、`SYNOP_RL_SCORING_*`）、`synop_rl_rlcd_reward`。

---

## 9. 全部 31 个训练器总对照矩阵与经验证参考文献

### 9.1 全部 31 个活跃训练器 — 分类体系、核心论文与 FFI 对等矩阵

| # | 活跃训练器 | 所属模块 | 源文件 | 主要论文 | FFI 暴露（`synop-ffi`） |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `SftTrainer` | `supervised::` | `supervised/sft.rs` | Ouyang et al. (2022) | RAII 句柄（`synop_rl_sft_trainer_*`）+ `synop_rl_sft_masked_ce_loss` |
| 2 | `DpoTrainer` | `alignment::` | `alignment/dpo.rs` | Rafailov (2023); Azar (2024); Mitchell (2023); Meng (2024); Hong (2024); Ethayarajh (2024) | RAII 句柄（`synop_rl_dpo_trainer_{new,step,kto_step,free}`）+ `dpo/kto/orpo` 损失内核 |
| 3 | `RewardTrainer` | `alignment::` | `alignment/reward.rs` | Bradley & Terry (1952); Ouyang et al. (2022) | RAII 句柄（`synop_rl_reward_trainer_*`）+ `synop_rl_bradley_terry_reward_loss` |
| 4 | `DiffusionDpoTrainer` | `alignment::` | `alignment/diffusion_dpo.rs` | Wallace et al. (CVPR 2024) | RAII 句柄（`synop_rl_diffusion_dpo_trainer_*`）+ `synop_rl_diffusion_dpo_loss` |
| 5 | `AudioLmDpoTrainer` | `alignment::` | `alignment/audio_dpo.rs` | Zhang et al. (NeurIPS 2024, SpeechAlign) | RAII 句柄（`synop_rl_audio_lm_dpo_trainer_*`） |
| 6 | `OpdTrainer` | `distill::` | `distill/opd.rs` | Agarwal (2024, GKD); Gu (2024, MiniLLM); Ko (2024, DistiLLM) | RAII 句柄（`synop_rl_opd_trainer_*`）+ `opd_divergence_loss(_ex)` + `opd_hybrid_advantage` |
| 7 | `DepthDistillationTrainer` | `distill::` | `distill/depth_distillation.rs` | Hinton (2015); Elhoushi (2024, LayerSkip); Geiping (2025); Leviathan (2023) | 无状态 C99 内核（`synop_distill_depth_step`） |
| 8 | `DmdTrainer` | `distill::` | `distill/dmd.rs` | Yin et al. (CVPR 2024, DMD; NeurIPS 2024, DMD2) | RAII 句柄（`synop_rl_dmd_trainer_*`）+ 5 个 DMD/DMD2 损失内核 |
| 9 | `ScmTrainer` | `distill::` | `distill/scm.rs` | Lu & Song (ICLR 2025, sCM / TrigFlow) | RAII 句柄（`synop_rl_scm_trainer_*`）+ `synop_rl_scm_consistency_loss` |
| 10 | `MeanFlowTrainer` | `distill::` | `distill/mean_flow.rs` | Geng et al. (NeurIPS 2025, MeanFlow) | 无状态 C99 内核（`synop_mean_flow_step`） |
| 11 | `ShortcutScfmTrainer` | `distill::` | `distill/shortcut_scfm.rs` | Frans et al. (ICLR 2025, Shortcut); Yang et al. (2024, CFM) | 无状态 C99 内核（`synop_shortcut_scfm_step`） |
| 12 | `AudioLmOpdTrainer` | `distill::` | `distill/audio_opd.rs` | Agarwal et al. (2024); Gu et al. (2024) | RAII 句柄（`synop_rl_audio_lm_opd_trainer_*`） |
| 13 | `OfflineStreamingConsistencyTrainer` | `distill::` | `distill/asr_consistency.rs` | Yu et al. (ICLR 2021, Dual-mode ASR) | Rust 原生（`synop-framework::distill`） |
| 14 | `SelfForcingVideoTrainer` | `distill::` | `distill/self_forcing.rs` | Huang et al. (NeurIPS 2025, Self Forcing); Chen et al. (2024) | RAII 句柄（`synop_rl_self_forcing_video_trainer_*`） |
| 15 | `CausVidWorldDistillTrainer` | `distill::` | `distill/causvid.rs` | Yin et al. (CVPR 2025, CausVid); Huang et al. (2025, Vid2World) | Rust 原生（`synop-framework::distill`） |
| 16 | `ReflTrainer` | `distill::` | `distill/refl.rs` | Xu et al. (2023, ReFL); Clark et al. (2024, DRaFT) | RAII 句柄（`synop_rl_refl_trainer_*`）+ `synop_rl_refl_direct_reward_loss` |
| 17 | `PpoTrainer` | `rl::` | `rl/trainers/llm/ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO); Ouyang (2022) | RAII 句柄（`synop_rl_ppo_trainer_*`）+ `synop_rl_ppo_clip_loss` |
| 18 | `GrpoTrainer` | `rl::` | `rl/trainers/llm/grpo.rs` | Shao (2024); DeepSeek-R1 (2025); Liu (2025); Yu (2025); MiniMax (2025); Zheng (2025); Ahmadian (2024) | RAII 句柄（`synop_rl_grpo_trainer_*`）+ `grpo/cispo/gspo` 内核 |
| 19 | `AgenticGrpoTrainer` | `rl::` | `rl/trainers/llm/agentic_grpo.rs` | Jin (2025, Search-R1); Feng (2025, ReTool); Yu (2025); MiniMax (2025); Zheng (2025) | 基于 FFI 带掩码内核（`ppo/cispo/gspo_loss_masked`）的 Rust 原生实现 |
| 20 | `CascadeRlOrchestrator` | `rl::` | `rl/trainers/llm/cascade_rl.rs` | Wang et al. (2025, InternVL3.5 Cascade RL) | 基于 FFI `dpo_loss` + `grpo_loss_ex` 的 Rust 原生实现 |
| 21 | `FlowGrpoTrainer` | `rl::` | `rl/trainers/diffusion/flow_grpo.rs` | Black (2024, DDPO); Liu (2025, Flow-GRPO); Xue (2025, DanceGRPO); Wang (2025, GRPO-Guard) | RAII 句柄（`synop_rl_flow_grpo_trainer_*`）+ `synop_grpo_guard_regulated_ratio` |
| 22 | `VideoGrpoTrainer` | `rl::` | `rl/trainers/video/video_grpo.rs` | Xue et al. (2025, DanceGRPO); Chen et al. (2024) | RAII 句柄（`synop_rl_video_grpo_trainer_*`） |
| 23 | `AudioLmGrpoTrainer` | `rl::` | `rl/trainers/audio_lm/audio_grpo.rs` | Shao et al. (2024); Zhang et al. (2024) | RAII 句柄（`synop_rl_audio_lm_grpo_trainer_*`）+ `synop_negative_wer_reward` |
| 24 | `EnvPpoTrainer` | `rl::` | `rl/trainers/control/env_ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO) | RAII 句柄（`synop_rl_env_ppo_trainer_*`） |
| 25 | `SacTrainer` | `rl::` | `rl/trainers/control/sac.rs` | Haarnoja et al. (ICML 2018; 2018 auto-alpha); Fujimoto (2018); Schaul (2016) | RAII 句柄（`synop_rl_sac_trainer_*`）+ `sac_{critic,actor,alpha}_loss` |
| 26 | `DqnTrainer` | `rl::` | `rl/trainers/control/dqn.rs` | van Hasselt et al. (AAAI 2016); Schaul et al. (ICLR 2016) | RAII 句柄（`synop_rl_dqn_trainer_*`）+ `synop_rl_double_dqn_huber_loss` |
| 27 | `MappoTrainer` | `rl::` | `rl/trainers/multi_agent/mappo.rs` | Yu et al. (NeurIPS 2022, MAPPO) | 基于 FFI `ppo_clip_loss_masked` + `gae_advantages` 的 Rust 原生实现 |
| 28 | `DreamerTrainer` | `rl::` | `rl/trainers/world/dreamer.rs` | Hafner et al. (2023/2025, DreamerV3); Sutton (1991, Dyna) | RAII 句柄（`synop_rl_dreamer_trainer_*`）+ `dreamer_lambda_returns` + `world_dynamics_kl_loss` |
| 29 | `RoboticsChunkPpoTrainer` | `rl::` | `rl/trainers/robotics/chunk_ppo.rs` | Zhao et al. (RSS 2023, ACT); Schulman (2017); Sutton (1991) | 基于 FFI `ppo_clip_loss_masked` + `gae_advantages` 的 Rust 原生实现 |
| 30 | `ReinFlowTrainer` | `rl::` | `rl/trainers/robotics/reinflow.rs` | Zhang et al. (NeurIPS 2025, ReinFlow) | 无状态 C99 内核（`synop_reinflow_step_loss`） |
| 31 | `FlowQlearningTrainer` | `rl::` | `rl/trainers/robotics/flow_qlearning.rs` | Park, Li & Levine (ICML 2025, FQL); Liu et al. (2023) | 无状态 C99 内核（`synop_fql_step`） |

### 9.2 完整经验证参考文献列表（66 篇原始文献）

1. **Schulman, J., Moritz, P., Levine, S., Jordan, M. I., & Abbeel, P.** (ICLR 2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. `arXiv:1506.02438`.
2. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O.** (2017). *Proximal Policy Optimization Algorithms*. `arXiv:1707.06347`.
3. **Schulman, J.** (2020). *Approximating KL Divergence*. `http://joschu.net/blog/kl-approx.html`.
4. **Ahmadian, A., et al.** (ACL 2024). *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. `arXiv:2402.14740`.
5. **Shao, Z., et al.** (DeepSeek-AI, 2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. `arXiv:2402.03300`.
6. **DeepSeek-AI** (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. `arXiv:2501.12948`.
7. **Liu, Z., et al.** (Sea AI Lab / NUS, 2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO). `arXiv:2503.20783`.
8. **Yu, Q., et al.** (ByteDance Seed / Tsinghua AIR, 2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. `arXiv:2503.14476`.
9. **Zheng, C., et al.** (Qwen Team, Alibaba, 2025). *Group Sequence Policy Optimization* (GSPO). `arXiv:2507.18071`.
10. **MiniMax** (2025). *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (CISPO). `arXiv:2506.13585`.
11. **Wang, W., et al.** (Shanghai AI Laboratory, 2025). *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (Cascade RL). `arXiv:2508.18265`.
12. **Jin, B., et al.** (UIUC et al., 2025). *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*. `arXiv:2503.09516`.
13. **Feng, J., et al.** (ByteDance Seed, 2025). *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs*. `arXiv:2504.11536`.
14. **Bradley, R. A., & Terry, M. E.** (Biometrika, 1952). *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. `DOI: 10.1093/biomet/39.3-4.324`.
15. **Ouyang, L., et al.** (OpenAI, NeurIPS 2022). *Training language models to follow instructions with human feedback* (InstructGPT). `arXiv:2203.02155`.
16. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C.** (NeurIPS 2023). *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. `arXiv:2305.18290`.
17. **Azar, M. G., Guo, Z. D., Piot, B., Munos, R., Rowland, M., Valko, M., & Calandriello, D.** (Google DeepMind, AISTATS 2024). *A General Theoretical Paradigm to Understand Learning from Human Preferences* (IPO). `arXiv:2310.12036`.
18. **Mitchell, E.** (2023). *A Note on DPO with Noisy Preferences & Relationship to IPO* (cDPO). `https://ericmitchell.ai/cdpo.pdf`.
19. **Meng, Y., Xia, M., & Chen, D.** (Princeton / UVA, NeurIPS 2024). *SimPO: Simple Preference Optimization with a Reference-Free Reward*. `arXiv:2405.14734`.
20. **Hong, J., Lee, N., & Thorne, J.** (KAIST, EMNLP 2024). *ORPO: Monolithic Preference Optimization without Reference Model*. `arXiv:2403.07691`.
21. **Ethayarajh, K., Xu, W., Muennighoff, N., Jurafsky, D., & Kiela, D.** (ICML 2024). *KTO: Model Alignment as Prospect Theoretic Optimization*. `arXiv:2402.01306`.
22. **Wallace, B., et al.** (Salesforce AI / Stanford, CVPR 2024). *Diffusion Model Alignment Using Direct Preference Optimization*. `arXiv:2311.12908`.
23. **Zhang, D., et al.** (Fudan University, NeurIPS 2024). *SpeechAlign: Aligning Speech Generation to Human Preferences*. `arXiv:2404.05600`.
24. **Hinton, G., Vinyals, O., & Dean, J.** (2015). *Distilling the Knowledge in a Neural Network*. `arXiv:1503.02531`.
25. **Gu, Y., Dong, L., Wei, F., & Huang, M.** (ICLR 2024). *MiniLLM: Knowledge Distillation of Large Language Models*. `arXiv:2306.08543`.
26. **Agarwal, R., et al.** (Google DeepMind, ICLR 2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD). `arXiv:2306.13649`.
27. **Ko, J., Kim, S., Chen, T., & Yun, S.-Y.** (KAIST / Microsoft, ICML 2024). *DistiLLM: Towards Streamlined Distillation for Large Language Models* (Skew KL). `arXiv:2402.03898`.
28. **Elhoushi, M., et al.** (Meta FAIR, ACL 2024). *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding*. `arXiv:2404.16710`.
29. **Geiping, J., et al.** (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. `arXiv:2502.05171`.
30. **Leviathan, Y., Kalman, M., & Matias, Y.** (Google Research, ICML 2023). *Fast Inference from Transformers via Speculative Decoding*. `arXiv:2211.17192`.
31. **Yin, T., et al.** (MIT / Adobe, CVPR 2024). *One-step Diffusion with Distribution Matching Distillation* (DMD). `arXiv:2311.18828`.
32. **Yin, T., et al.** (MIT / Adobe, NeurIPS 2024). *Improved Distribution Matching Distillation for Fast Image Synthesis* (DMD2). `arXiv:2405.14867`.
33. **Lu, C., & Song, Y.** (OpenAI, ICLR 2025). *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (sCM / TrigFlow). `arXiv:2410.11081`.
34. **Geng, Z., et al.** (CMU / MIT, NeurIPS 2025). *Mean Flows for One-step Generative Modeling*. `arXiv:2505.13447`.
35. **Frans, K., Hafner, D., Levine, S., & Abbeel, P.** (UC Berkeley, ICLR 2025). *One Step Diffusion via Shortcut Models*. `arXiv:2410.12557`.
36. **Yang, L., et al.** (2024). *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency*. `arXiv:2407.02398`.
37. **Liu, X., Gong, C., & Liu, Q.** (UT Austin, ICLR 2023). *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. `arXiv:2209.03003`.
38. **Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M.** (Meta AI, ICLR 2023). *Flow Matching for Generative Modeling*. `arXiv:2210.02747`.
39. **Yu, J., et al.** (Google, ICLR 2021). *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling*. `arXiv:2010.06030`.
40. **Chen, B., et al.** (MIT, NeurIPS 2024). *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion*. `arXiv:2407.01392`.
41. **Huang, X., Li, Z., He, G., Zhou, M., & Shechtman, E.** (Adobe Research / UT Austin, NeurIPS 2025). *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion*. `arXiv:2506.08009`.
42. **Yin, T., et al.** (MIT / Adobe, CVPR 2025). *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (CausVid). `arXiv:2412.07772`.
43. **Huang, S., et al.** (2025). *Vid2World: Crafting Video Diffusion Models to Interactive World Models*. `arXiv:2505.14357`.
44. **Xu, J., et al.** (Tsinghua / Zhipu AI, NeurIPS 2023). *ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation* (ReFL). `arXiv:2304.05977`.
45. **Clark, K., Vicol, P., Swersky, K., & Fleet, D. J.** (Google DeepMind, ICLR 2024). *Directly Fine-Tuning Diffusion Models on Differentiable Rewards* (DRaFT). `arXiv:2309.17400`.
46. **van Hasselt, H., Guez, A., & Silver, D.** (DeepMind, AAAI 2016). *Deep Reinforcement Learning with Double Q-learning*. `arXiv:1509.06461`.
47. **Schaul, T., Quan, J., Antonoglou, I., & Silver, D.** (DeepMind, ICLR 2016). *Prioritized Experience Replay*. `arXiv:1511.05952`.
48. **Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S.** (UC Berkeley, ICML 2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*. `arXiv:1801.01290`.
49. **Haarnoja, T., et al.** (UC Berkeley, 2018). *Soft Actor-Critic Algorithms and Applications*. `arXiv:1812.05905`.
50. **Fujimoto, S., van Hoof, H., & Meger, D.** (McGill / UvA, ICML 2018). *Addressing Function Approximation Error in Actor-Critic Methods* (TD3). `arXiv:1802.09477`.
51. **Kumar, A., Zhou, A., Tucker, G., & Levine, S.** (UC Berkeley, NeurIPS 2020). *Conservative Q-Learning for Offline Reinforcement Learning*. `arXiv:2006.04779`.
52. **Kostrikov, I., Nair, A., & Levine, S.** (UC Berkeley, ICLR 2022). *Offline Reinforcement Learning with Implicit Q-Learning*. `arXiv:2110.06169`.
53. **Yu, C., et al.** (Tsinghua / UC Berkeley, NeurIPS 2022). *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (MAPPO). `arXiv:2103.01955`.
54. **Sutton, R. S.** (ACM SIGART Bulletin, 1991). *Dyna, an integrated architecture for learning, planning, and reacting*. `DOI: 10.1145/122344.122377`.
55. **Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T.** (Google DeepMind, 2023 / Nature 2025). *Mastering Diverse Domains through World Models* (DreamerV3). `arXiv:2301.04104`.
56. **Black, K., Janner, M., Du, Y., Kostrikov, I., & Levine, S.** (UC Berkeley, ICLR 2024). *Training Diffusion Models with Reinforcement Learning* (DDPO). `arXiv:2305.13301`.
57. **Liu, J., et al.** (NeurIPS 2025). *Flow-GRPO: Training Flow Matching Models via Online RL*. `arXiv:2505.05470`.
58. **Xue, Z., et al.** (2025). *DanceGRPO: Unleashing GRPO on Visual Generation*. `arXiv:2505.07818`.
59. **Wang, J., et al.** (2025). *GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping*. `arXiv:2510.22319`.
60. **Zhao, T. Z., Kumar, V., Levine, S., & Finn, C.** (Stanford / UC Berkeley, RSS 2023). *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT). `arXiv:2304.13705`.
61. **Zhang, T., et al.** (NeurIPS 2025). *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning*. `arXiv:2505.22094`.
62. **Park, S., Li, Q., & Levine, S.** (UC Berkeley, ICML 2025). *Flow Q-Learning* (FQL). `arXiv:2502.02538`.
63. **Gneiting, T., & Raftery, A. E.** (JASA, 2007). *Strictly Proper Scoring Rules, Prediction, and Estimation*. `DOI: 10.1198/016214506000001437`.
64. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q.** (Cornell, ICML 2017). *On Calibration of Modern Neural Networks*. `arXiv:1706.04599`.
65. **Geifman, Y., & El-Yaniv, R.** (Technion, NeurIPS 2017). *Selective Classification for Deep Neural Networks*. `arXiv:1705.08500`.
66. **Hu, E. J., et al.** (Microsoft, ICLR 2022). *LoRA: Low-Rank Adaptation of Large Language Models*. `arXiv:2106.09685`.
