# Enciclopedia de artículos de investigación a implementación — Volumen 5: RL universal (los 31 entrenadores activos), alineación de preferencias, destilación de conocimiento/profundidad y decisiones calibradas del Sistema 1 (RLCD)

:::tldr
- **Taxonomía estricta en 4 vías de la Capa 6 (`synop-framework`)** | Los **31 entrenadores activos** se particionan en cuatro módulos mutuamente excluyentes con cero solapamiento: `supervised::` (**1** entrenador), `alignment::` (**4** entrenadores), `distill::` (**11** entrenadores) y `rl::` (**15** entrenadores), respaldados por primitivas compartidas en `rl::space`, `rl::spi`, `rl::advantage`, `rl::losses` y `runtime::`.
- **Decisiones calibradas del Sistema 1 en lazo cerrado (`synop-serve` + `synop-framework`)** | La Capa 5 (`exec::decision`) ejecuta puntuación en `CandidateSuffixTrie` libre de prefijos sin pasos adicionales, calibración mediante `TemperatureScaler` con Newton-Raphson amortiguado y compuertas `EscalationPolicy` con cero importaciones de entrenamiento; la Capa 6 (`rl::calibrated_decision`) entrena políticas de decisión directamente mediante reglas de puntuación estrictamente propias, márgenes *listwise* suaves, anclaje KL a una referencia congelada y retropropagación exacta por arista de trie.
- **Verificación fundamentada** | Cada entrenador, estimador de ventaja, kernel de pérdida, trait SPI, puente de sincronización de pesos en runtime, primitiva de decisión de la Capa 5 y símbolo FFI C99 (`crates/synop-ffi/src/{rl,rl_trainers,serve/decision}`) se mapea uno a uno con su literatura primaria de investigación verificada (**66 referencias verificadas**).
:::

---

## 1. Taxonomía estricta en 4 vías de la Capa 6 y arquitectura de decisiones calibradas del Sistema 1

Los pipelines de postentrenamiento suelen mezclar cuatro paradigmas de aprendizaje matemáticamente distintos bajo un único espacio de nombres indiferenciado de «RL»: imitación por máxima verosimilitud (`SFT`), optimización estática de preferencias offline (`DPO`/`IPO`/`SimPO`/`ORPO`/`KTO`/`RM`), ajuste de profesor/velocidad/recompensa directa (`OPD`/`Depth`/`DMD`/`sCM`/`MeanFlow`/`Shortcut`/`Self-Forcing`/`CausVid`/`ReFL`) y aprendizaje por refuerzo genuino interactivo con entorno o rollouts (`PPO`/`GRPO`/`Agentic`/`Cascade`/`Flow-GRPO`/`Video-GRPO`/`AudioLM-GRPO`/`DQN`/`SAC`/`MAPPO`/`Dreamer`/`Robotics-Chunk-PPO`/`ReinFlow`/`FQL`).

`synop-framework` impone en tiempo de compilación una frontera estricta de 4 vías entre módulos (`#![forbid(unsafe_code)]`) junto con un runtime de inferencia de Capa 5 estrictamente desacoplado (`synop-serve::exec::decision`) que importa cero código de entrenamiento de la Capa 6:

```mermaid
flowchart TD
    FOUND["Fundamentos compartidos de Capa 6: rl::space (Payloads) | rl::spi (Traits y Replay) | runtime:: (Reshard, HotSwap, LoRA-Disable Ref, UnifiedHub)"]

    SUP["supervised:: (1 entrenador activo) | MLE pura CE con máscara de completado: SftTrainer"]
    ALIGN["alignment:: (4 entrenadores activos) | Preferencias offline estáticas y RM: DpoTrainer | RewardTrainer | DiffusionDpoTrainer | AudioLmDpoTrainer"]
    DIST["distill:: (11 entrenadores activos) | Ajuste de distribución, velocidad, profundidad y recompensa directa: OpdTrainer | DepthDistillationTrainer | DmdTrainer | ScmTrainer | MeanFlowTrainer | ShortcutScfmTrainer | AudioLmOpdTrainer | OfflineStreamingConsistencyTrainer | SelfForcingVideoTrainer | CausVidWorldDistillTrainer | ReflTrainer"]
    RL["rl:: (15 entrenadores activos) | RL puro (PG, Cascade, Off-Policy, MARL, World, Difusión/Audio/Robótica): PpoTrainer | GrpoTrainer | AgenticGrpoTrainer | CascadeRlOrchestrator | FlowGrpoTrainer | VideoGrpoTrainer | AudioLmGrpoTrainer | EnvPpoTrainer | SacTrainer | DqnTrainer | MappoTrainer | DreamerTrainer | RoboticsChunkPpoTrainer | ReinFlowTrainer | FlowQlearningTrainer"]

    FOUND --> SUP
    FOUND --> ALIGN
    FOUND --> DIST
    FOUND --> RL

    TRIE["Capa 5: CandidateSuffixTrie (Trie en arena libre de prefijos)"]
    PRIM["Capa 5: DecisionPrimitive (Binary | Choice | OrdinalScore)"]
    TEMP["Capa 5: TemperatureScaler (Newton-Raphson en u = ln T) y CalibrationMetrics"]
    GATE["Capa 5: EscalationPolicy y DecisionGateTelemetry (Auditoría atómica)"]
    S1["FastAccept (Veredicto del Sistema 1 con cero pasos adicionales)"]
    S2["EscalateSystem2 (Deliberación completa / CoT)"]
    RLCD["Capa 6: rl::calibrated_decision (Puntuación propia RLCD + Retropropagación en trie)"]
    SYNC["runtime::HotSwapWeightSync y UnifiedHubWeightSync (Conmutación atómica)"]

    TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"Todas las cotas superadas"| S1
    GATE -->|"Alguna cota incumplida"| S2
    S1 -->|"Resultados registrados y retroalimentación del verificador"| RLCD
    S2 -->|"Objetivos de verdad terreno / profesor suave"| RLCD
    RLCD -->|"Actualización de política calibrada"| SYNC
    RL -->|"Actualización de política online"| SYNC
    SYNC -->|"WeightBank / AdapterSlot actualizado"| TRIE
```

### Por qué cada uno de los cuatro módulos es mutuamente excluyente

| Módulo de Capa 6 | Número de entrenadores activos | Señal de aprendizaje y estructura estocástica | Regla explícita de frontera |
| :--- | :---: | :--- | :--- |
| **`supervised::`** | **1** | Secuencias de tokens objetivo de verdad terreno; estimación por máxima verosimilitud (MLE) pura con máscara de completado. | Cero recompensas, cero pares de preferencias, cero distribuciones de profesor, cero razones de importancia. |
| **`alignment::`** | **4** | Pares estáticos de preferencias offline $(y_w \succ y_l)$ o indicadores binarios no emparejados de deseabilidad $(y, \pm)$, además de modelos de recompensa por pares. | Recompensas implícitas en forma cerrada o verosimilitudes de Bradley-Terry; cero exploración mediante rollouts online ni *bootstrapping* de valor TD. |
| **`distill::`** | **11** | Logits/log-probabilidades densas de un profesor, campos vectoriales de críticos de *score*, autoconsistencia de velocidad ODE o funciones de recompensa diferenciadas directamente. | Minimiza divergencias explícitas u objetivos de velocidad/recompensa directamente mediante gradientes analíticos; sin estimación por razón de verosimilitud REINFORCE/PPO ni críticos de valor MDP. |
| **`rl::`** | **15** | Recompensas escalares de verificadores, modelos de recompensa o entornos interactivos; razones de importancia de gradiente de política, líneas base grupales, respaldos TD de Bellman o imaginación en modelos de mundo latentes. | Únicamente aprendizaje por refuerzo puro (incluido `CascadeRlOrchestrator`, cuya Etapa 1 invoca `alignment::losses::dpo_loss` exclusivamente como arranque en caliente con presupuesto KL hacia la Etapa 2 de GRPO online). |

---

## 2. Espacios universales, payloads, SPI e infraestructura compartida de runtime

### 2.1 Espacios y payloads polimórficos por dominio (`crates/synop-framework/src/rl/space.rs`)

En lugar de duplicar la infraestructura de entrenamiento por modalidad, `synop_framework::rl::space` define una única jerarquía de payloads fuertemente tipada que cubre LLM de texto, agentes con herramientas multiturno, latentes 5D de imagen/vídeo, LM de voz RVQ multicódigo, control clásico, control multiagente CTDE, fragmentos de acción robótica y modelos de mundo latentes:

| Objeto Rust | Rol y semántica de dominio | Campos clave / Métodos auxiliares |
| :--- | :--- | :--- |
| `ActionSpace` | Descriptor unificado y validado del espacio de acciones en dominios discretos, continuos, de tokens y latentes. | `Discrete(usize)`, `Box { low, high }`, `TokenSequence { vocab_size, max_len }`, `LatentTensor { shape: [usize; 5] }`; `validate()`, `dim()`. |
| `ObservationSpace` | Descriptor unificado del espacio de observaciones que soporta entradas vectoriales, visuales, de vídeo, de tokens y diccionarios multimodales. | `Vector(usize)`, `Image([C, H, W])`, `Video([T, C, H, W])`, `Tokens { max_len }`, `Hybrid(Vec<String>)`; `flat_dim()`. |
| `Action` | Acción concreta muestreada de la política que se pasa a `Env` / `VecEnv` / `MultiAgentEnv`. | `Discrete(usize)`, `Continuous(Vec<f32>)`, `Tokens(Vec<u32>)`; accesores tipados `as_discrete`, `as_continuous`, `as_tokens`. |
| `RolloutPrompt` | Entrada de condicionamiento pasada a `RolloutBackend::generate`. | `prompt_id`, `text`, `token_ids`, `conditioning` (p. ej., embeddings CLIP/T5/UMT5), `ground_truth` (para verificadores RLVR), `metadata`; `from_tokens`, `from_conditioning`. |
| `TokenRollout` | Trayectoria de tokens de un solo turno para LLM / multimodal destinada a PPO, GRPO, DPO, OPD, SFT y RM. | `prompt_ids`, `response_ids`, `old_log_probs`, `ref_log_probs`, `values`, `finish_reason`. |
| `AgenticTrajectory` | Trayectoria de uso de herramientas multiturno y grafo de roles multiagente con enmascaramiento explícito de pérdida y seguimiento de obsolescencia. | `loss_mask: Vec<u8>` (`1` = token entrenable del agente, `0` = `<tool_response>` enmascarado), `turn_boundaries`, `turn_rewards`, `agent_roles`, `policy_generation`; `active_token_count()`, `masked_token_count()`, `turn_spans()`, `num_turns()`. |
| `DenoisingTrajectory` | Trayectoria de difusión/flujo 5D `[B, T, C, H, W]` para imagen (`T = 1`) o vídeo (`T > 1`). | `latent_shape`, `timesteps`, `step_log_probs`, `step_ref_log_probs`, `step_weights`, `pred_velocity_or_eps`, `ref_velocity_or_eps`, `target_velocity_or_eps`, `final_sample`, `prompt_embedding`; `is_video()`, `num_frames()`, `num_steps()`. |
| `VideoTrajectory` | Trayectoria nativa de vídeo con Diffusion Forcing / fragmentos causales, pasos temporales por fotograma y telemetría de parpadeo latente. | `latent_shape`, `per_frame_timesteps`, `chunk_boundaries`, `chunk_log_probs`, `chunk_ref_log_probs`, `frame_latents: Vec<Vec<f32>>`, `motion_magnitudes`, `conditioning`, `fps`; `num_frames()`, `num_chunks()`. |
| `AlignmentSpan` | Intervalo de alineación temporal dúplex texto-a-audio `[text_start, text_end) <-> [audio_frame_start, audio_frame_end)`. | Struct `Copy` utilizada por `audio_text_alignment_loss` y `AudioLmGrpoTrainer`. |
| `AudioLmRollout` | Trayectoria conjunta de texto y códec de voz RVQ multicapa (`codebook 0` semántico, `1..Q-1` acústicos finos). | `text_ids`, `text_old_log_probs`, `text_ref_log_probs`, `codebook_tokens`, `codebook_old_log_probs`, `codebook_ref_log_probs`, `alignment_spans`, `sample_rate_hz`, `frame_rate_hz`, `transcript`, `speaker_embedding`; `flatten_old_log_probs()`, `flatten_ref_log_probs()`, `duration_sec()`. |
| `EnvTransition` | Transición MDP estándar de un solo agente $(s, a, r, s', \text{term}, \text{trunc}, \log \pi, V)$. | `done() -> self.terminated \|\| self.truncated`. |
| `MultiAgentStep` / `MultiAgentTransition` | Paso multiagente CTDE síncrono y transición por agente que portan tanto la observación local `obs` como el estado global centralizado `global_state`. | `obs_per_agent`, `global_state`, `rewards_per_agent`, `team_reward`, `terminated_per_agent`, `truncated`; `all_done()`, `any_done()`. |
| `ActionChunkTransition` | Transición de fragmento de acción de robótica/VLA con horizonte deslizante (`[horizon * action_dim]`) e indicadores de seguridad e imaginación. | `action_chunk`, `horizon`, `action_dim`, `ref_log_prob`, `safety_violations`, `is_imagined`. |
| `WorldImaginationRollout` | Rollout latente imaginado dentro de un modelo de mundo (Dreamer / Dyna). | `latent_states`, `actions`, `predicted_rewards`, `predicted_continues`, `values`, `log_probs`. |
| `SamplePayload` y `RolloutSample` | Envoltorio polimórfico por dominio que porta `sample_id`, `group_id` compartido, `payload` y `metadata`. | 8 variantes de payload (`Tokens`, `Agentic`, `Denoising`, `Video`, `AudioLm`, `Control`, `ActionChunk`, `WorldImagination`) con constructores tipados y accesores `as_*`. |
| `PreferencePair<T>` / `KtoSample<T>` / `SftSample` | Unidades de lote de entrenamiento no RL compartidas con `alignment::` y `supervised::`. | `PreferencePair { prompt_id, chosen, rejected }`, `KtoSample { prompt_id, sample, desirable }`, `SftSample { input_ids, target_ids, loss_mask }`. |

### 2.2 Interfaces abiertas de proveedores de servicios (SPI) y búferes de repetición (`crates/synop-framework/src/rl/spi.rs`)

Todos los entrenadores se programan exclusivamente contra traits SPI seguros para objetos (`Send + Sync` cuando se comparten entre trabajadores), lo que permite conectar simuladores externos, motores remotos de rollout vLLM/SGLang, servidores de verificadores y callbacks FFI personalizados sin acoplarse a los detalles internos de SynOP:

- **SPI de recompensa y rollout**:
  - `RewardOutcome` (`score: f32`, `breakdown: BTreeMap<String, f32>`), `RewardFn` (`name`, `score`), `CompositeReward` (suma ponderada con guarda automática de finitud y desglose de métricas con notación de punto), `FnReward<F>` (adaptador de clausura).
  - `RolloutBackend` (`generate(prompts, group_size)`), `ReferencePolicy` (`ref_log_probs(samples)`), `TeacherPolicy` (`teacher_log_probs(samples)`), `PolicyBackend` (`compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params`).
  - `WeightSyncReceipt` (`generation`, `synced_tensors`, `backend_tag`) y `WeightSyncPort` (`sync_weights`).
- **SPI de destilación generativa**:
  - `GeneratorBackend` (`generate(noise, conditioning, timestep)`, `apply_generator_step`, `weight_generation`, `snapshot_params`) para generadores estudiante de 1 paso / pocos pasos (`DmdTrainer`, `ScmTrainer`, `SelfForcingVideoTrainer`).
  - `ScoreCriticBackend` (`predict_real_score`, `predict_fake_score`, `update_fake_score`, más `gan_logit` y `update_gan_critic` opcionales de DMD2).
- **SPI de control, MARL, modelos de mundo y robótica**:
  - `EnvStep`, `Env`, `VecEnv`, `SyncVecEnv` (eleva `Vec<Box<dyn Env>>` a `VecEnv` con reinicio automático determinista preservando la `step.obs` terminal para un *bootstrapping* exacto).
  - `WorldModelUpdateStats` (`dynamics_kl`, `recon_loss`, `reward_loss`, `continue_loss`, `grad_norm`) y `WorldModelBackend` (`update_world_model`, `imagine_rollouts`, `update_actor_critic_imagined`, `act_real`).
  - `MultiAgentEnv` (`reset_multi`, `step_multi`) y `MultiAgentActorCritic` (`act`, `central_value`, `evaluate`, `update_batch`, implementación por defecto `update_agent`).
  - `ActionChunkEnv` (`action_bounds`, `max_action_delta`, `reset_chunk`, `step_chunk`), `ActionChunkPolicy` (`act_chunk`, `value`, `evaluate_chunk`, `update_chunk_policy`), `ChunkWorldImaginer` (`imagine_chunk_transitions`).
- **Búferes de repetición off-policy (Schaul et al., ICLR 2016, `arXiv:1511.05952`)**:
  - `ReplayBatch` (`indices`, `transitions`, `weights`), trait `ReplayBuffer` (`capacity`, `len`, `push`, `sample`, `update_priorities`).
  - `UniformReplayBuffer`: búfer circular de capacidad fija impulsado por el generador determinista de Capa 0 `synop_dtype::PhiloxRng` (`RngDomain::DATA_SHUFFLE`).
  - `PrioritizedReplayBuffer`: repetición priorizada de experiencias (PER) proporcional estratificada con prioridad $p_i = (|\delta_i| + \epsilon)^\alpha$ ($\epsilon = 10^{-5}$), probabilidad de muestreo $P(i) = p_i / \sum_k p_k$ y pesos normalizados de corrección de sesgo por muestreo de importancia:
    $$w_i = \frac{(N \cdot P(i))^{-\beta}}{\max_{j \in \mathcal{B}} (N \cdot P(j))^{-\beta}}, \qquad \alpha, \beta \in [0, 1]$$
    Soporta recocido (*annealing*) mediante `set_beta(beta)`.
  - **Exposición FFI C99 (`crates/synop-ffi/src/rl/{replay,adapters}.rs`)**: `synop_rl_uniform_replay_{new,free,capacity,len,push,sample}`, `synop_rl_prioritized_replay_{new,free,capacity,len,push,sample,update_priorities,set_beta}`, `synop_rl_replay_batch_{len,item_info,copy_obs,copy_next_obs,copy_action,free}`, `synop_rl_composite_reward_{new,free,len,add_fn,score_tokens}`, `synop_rl_sync_vec_env_{new,free,num_envs,obs_dim,action_dim,reset_all,step_all}`.

### 2.3 Sincronización compartida de pesos en runtime, referencia sin copias y puentes de Capas 4+5 (`crates/synop-framework/src/runtime/`)

**Fundamento bibliográfico — Compartición de pesos base con LoRA**:
- **Hu et al. (Microsoft, ICLR 2022)** — *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685`). Dado que LoRA congela la matriz de pesos base $W_0$ y aprende actualizaciones aditivas de bajo rango $\Delta W = B A$, evaluar la política de referencia congelada $\pi_{\text{ref}}$ consiste simplemente en desactivar la superposición del adaptador activo, requiriendo **0 bytes** de memoria duplicada del modelo base.

| Objeto Rust | Archivo fuente | Mecanismo y rol | Exposición FFI |
| :--- | :--- | :--- | :--- |
| `WeightSyncResharder` | `runtime/reshard.rs` | Conecta la Capa 6 directamente con `synop_dist::RolloutLearnerResharder::reshard_learner_to_rollout` de la Capa 4, transicionando `DTensor`s particionados por FSDP/TP del aprendiz a disposiciones de rollout (p. ej., `Shard(0) -> Replicate`) sin copias en el anfitrión. | Nativo de Rust (puente `synop-dist`) |
| `NoOpWeightSync` | `runtime/adapters.rs` | `WeightSyncPort` de sobrecarga nula para bucles de un solo proceso u offline que devuelve `backend_tag: "noop"`. | `synop_rl_noop_weight_sync_{new,free,sync}` |
| `CachedRefPolicy` | `runtime/adapters.rs` | `ReferencePolicy` que lee `ref_log_probs` precalculadas directamente de cada variante de `SamplePayload` (recurriendo a las log-probabilidades de comportamiento cuando faltan), eliminando pasadas *forward* redundantes de referencia. | `synop_rl_cached_ref_policy_{new,free,insert_token_sample,len,lookup}` |
| `LoraDisableRef<F>` | `runtime/adapters.rs` | `ReferencePolicy` con 0 bytes de copia base respaldada por `synop_model::AdapterBank::base_weights()`, que puntúa rollouts contra el `WeightBank` base inmutable con LoRA/DoRA/Steering desactivados. | Nativo de Rust (adaptador `synop-model`) |
| `LocalServeRollout` | `runtime/adapters.rs` | Conecta `synop_serve::ServingEngine::generate_rollout_batch` con `RolloutBackend`, mapeando las log-probabilidades y banderas de parada de `TokenStreamFrame` directamente a muestras `TokenRollout`. | Nativo de Rust (adaptador `synop-serve`) |
| `HotSwapWeightSync` | `runtime/adapters.rs` | `WeightSyncPort` atómico que actualiza tensores canónicos mediante `WeightBank::cow_replace`, publica a través de `WeightHotSwapCoordinator::push_weight_cutover` y confirma con reversión automática ante fallos (`backend_tag: "synop_serve_hot_swap"`). | Nativo de Rust (adaptador `synop-serve`) |
| `UnifiedHubRolloutBackend` | `runtime/l45_bridge.rs` | `RolloutBackend` respaldado por `UnifiedRuntimeHub` de la Capa 5: realiza opcionalmente `fork_branch`/`discard_branch` CoW $O(1)$ de `StateBank` por muestra, resuelve automáticamente `role_tag` al `AdapterSlot` activo y emite `AgenticTrajectory` etiquetada con `policy_epoch`. | Nativo de Rust (puente hub L4+5) |
| `UnifiedHubRefPolicy` | `runtime/l45_bridge.rs` | `ReferencePolicy` que invoca `UnifiedRuntimeHub` con `policy_slot: None`, `role_tag: None` y `metadata["mode"] = "score_ref"` para puntuar con pesos base congelados en 0 bytes sobre las 8 variantes de `SamplePayload`. | Nativo de Rust (puente hub L4+5) |
| `UnifiedHubWeightSync<F>` | `runtime/l45_bridge.rs` | `WeightSyncPort` que publica atómicamente los parámetros entrenados de `AdapterSlot` en `AdapterBank` de la Capa 4 y `WeightHotSwapCoordinator` de la Capa 5 mediante `UnifiedRuntimeHub::hot_swap_role_policy`. | Nativo de Rust (puente hub L4+5) |
| `SynopPolicyWeightBus` | `runtime/l45_bridge.rs` | `WeightSyncPort` en proceso seguro para hilos (`RwLock`) con marca de generación que rechaza generaciones obsoletas (`generation < current`) y valida la finitud de los tensores para sincronización multitrabajador/MARL. | Nativo de Rust (bus en proceso) |

---

## 3. Kernels matemáticos compartidos de RL: ventajas, estimadores KL y funciones de pérdida

### 3.1 Estimadores de ventaja y retorno (`crates/synop-framework/src/rl/advantage.rs`)

**Artículos verificados**:
- **Schulman et al. (UC Berkeley, ICLR 2016)** — *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (`arXiv:1506.02438`)
- **Shao et al. (DeepSeek-AI, 2024)** — *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (`arXiv:2402.03300`)
- **Ahmadian et al. (Cohere For AI, ACL 2024)** — *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (`arXiv:2402.14740`)
- **Liu et al. (Sea AI Lab / NUS, 2025)** — *Understanding R1-Zero-Like Training: A Critical Perspective* (`arXiv:2503.20783`, Dr. GRPO)

| Objeto Rust | Definición matemática | Rol de diseño y exposición FFI |
| :--- | :--- | :--- |
| `GrpoGroupNormalizer` (`standard()`, `dr_grpo()`) | Para cada grupo de prompts $g$ con recompensas $\{r_i\}_{i \in g}$: **GRPO estándar** (`scale_by_std = true`) calcula $\hat{A}_i = \dfrac{r_i - \bar{r}_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$); **Dr. GRPO** (`scale_by_std = false`) calcula $\hat{A}_i = r_i - \bar{r}_g$. | Ventaja relativa sin crítico para GRPO de LLM, difusión, vídeo y audio. Dr. GRPO elimina el sesgo de dificultad introducido por la desviación estándar y evita la inflación de longitud en respuestas incorrectas. FFI: `synop_rl_grpo_advantages`, `synop_rl_grpo_normalizer_{new,compute,free}`. |
| `RlooEstimator` | Para un tamaño de grupo $K \ge 2$ (y $0$ cuando $K = 1$): $\hat{A}_i = r_i - \dfrac{1}{K - 1} \sum_{j \in g,\, j \neq i} r_j = \dfrac{K}{K - 1}(r_i - \bar{r}_g)$ | Línea base REINFORCE *leave-one-out* insesgada que evita el sesgo de autoinclusión en grupos pequeños. FFI: `synop_rl_rloo_advantages`, `synop_rl_rloo_estimator_{new,compute,free}`. |
| `GaeEstimator` y `GaeOutput` | Residuo TD $\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t)$, recursión hacia atrás $\hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$, objetivo de valor $R_t = \hat{A}_t + V(s_t)$ (normalización opcional por lote $(\hat{A}_t - \mu)/(\sigma + 10^{-8})$). | Ventaja con compromiso sesgo-varianza controlado y objetivo de retorno para `PpoTrainer`, `EnvPpoTrainer`, `MappoTrainer` y `RoboticsChunkPpoTrainer`. FFI: `synop_rl_gae_advantages`, `synop_rl_gae_estimator_{new,compute,free}`. |
| `monte_carlo_returns` | $G_t = r_t + \gamma (1 - d_t) G_{t+1}$ | Retornos descontados exactos por episodio para evaluación offline y líneas base REINFORCE. FFI: `synop_rl_monte_carlo_returns`. |
| `n_step_td_targets` | $G_t^{(n)} = \sum_{k=0}^{m-1} \gamma^k r_{t+k} + \mathbf{1}_{\text{non-term}}\, \gamma^m V(s_{t+m})$ donde $m = \min(n, T - t)$ o el paso de terminación temprana. | Objetivos TD con *bootstrapping* multipaso para críticos de valor off-policy (DQN/Rainbow/SAC). FFI: `synop_rl_n_step_td_targets`. |

### 3.2 Estimadores KL y sustitutos on-policy enmascarados (`crates/synop-framework/src/rl/losses/policy.rs`)

**Artículos verificados**:
- **Schulman et al. (OpenAI, 2017)** — *Proximal Policy Optimization Algorithms* (`arXiv:1707.06347`)
- **Schulman (2020)** — *Approximating KL Divergence* (`http://joschu.net/blog/kl-approx.html`)
- **Shao et al. (2024)** (`arXiv:2402.03300`) y **DeepSeek-AI (2025)** — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (`arXiv:2501.12948`)
- **Yu et al. (ByteDance Seed / Tsinghua AIR, 2025)** — *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (`arXiv:2503.14476`)
- **MiniMax (2025)** — *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (`arXiv:2506.13585`, CISPO)
- **Zheng et al. (Qwen Team, Alibaba, 2025)** — *Group Sequence Policy Optimization* (`arXiv:2507.18071`, GSPO)

#### `KlEstimator` (`K1`, `K2`, `K3`) y `kl_divergence`
Sea $\Delta = \log \pi_{\text{ref}} - \log \pi_\theta$ (con la exponencial acotada a $[-20, 20]$ para garantizar seguridad en aritmética finita):

| Variante | Fórmula del estimador $\widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ | Gradiente analítico $\frac{\partial \widehat{\mathrm{KL}}}{\partial \log \pi_\theta}$ | Propiedades estadísticas |
| :--- | :--- | :--- | :--- |
| `KlEstimator::K1` | $-\Delta = \log \pi_\theta - \log \pi_{\text{ref}}$ | $1$ | Insesgado, varianza elevada, puede ser negativo por muestra. |
| `KlEstimator::K2` | $\frac{1}{2} \Delta^2 = \frac{1}{2}(\log \pi_\theta - \log \pi_{\text{ref}})^2$ | $\log \pi_\theta - \log \pi_{\text{ref}}$ | Sesgado, no negativo, penalización cuadrática de baja varianza cerca de $\pi_\theta \approx \pi_{\text{ref}}$. |
| `KlEstimator::K3` *(por defecto)* | $e^{\Delta} - \Delta - 1 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ | $1 - e^{\Delta}$ | Insesgado, estrictamente no negativo ($\ge 0$), baja varianza mediante variable de control. |

#### Familia de sustitutos de política enmascarados (`SurrogateObjective`, `PolicyLossOutput`)
Sea $\mathcal{M} = \{t : \text{mask}_t \neq 0\}$ el conjunto de tokens activos ($|\mathcal{M}|$ tokens activos; los tokens enmascarados con $\text{mask}_t = 0$ reciben exactamente pérdida `0.0` y gradiente `0.0`), con cotas asimétricas de recorte $[1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}]$ (Clip-Higher de DAPO utiliza $\epsilon_{\text{low}} = 0.2, \epsilon_{\text{high}} = 0.28$ para evitar el colapso de entropía):

1. **`ppo_clip_loss_masked` / `ppo_clip_loss` / `grpo_loss_masked` / `grpo_loss` (`SurrogateObjective::PpoClip`)**:
   Con la razón por token $\rho_t = \exp(\operatorname{clamp}(\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t), -20, 20))$ y $\tilde{\rho}_t = \operatorname{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$:
   $$\mathcal{L}_{\text{PPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\min(\rho_t \hat{A}_t,\, \tilde{\rho}_t \hat{A}_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t - c_{\text{ent}} (-\log \pi_\theta(a_t)) \Bigr]$$
   Gradiente analítico respecto a $\log \pi_\theta(a_t)$ ($t \in \mathcal{M}$): gradiente de política nulo cuando se recorta ($\tilde{\rho}_t \hat{A}_t < \rho_t \hat{A}_t$), y en caso contrario $-\rho_t \hat{A}_t / |\mathcal{M}|$, más el término de entropía $+c_{\text{ent}}/|\mathcal{M}|$ y la derivada KL $\frac{\beta_{\text{kl}}}{|\mathcal{M}|}\frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}$. (`grpo_loss_masked` especializa `ppo_clip_loss_masked` con `entropy_coef = 0.0`.)
2. **`cispo_loss_masked` (`SurrogateObjective::Cispo`, MiniMax-M1)**:
   Recorta únicamente el peso de muestreo de importancia desacoplado del gradiente (*detached*) para que los tokens recortados conserven un gradiente no nulo (crítico para tokens infrecuentes de reflexión/ramificación en cadenas de pensamiento largas):
   $$\mathcal{L}_{\text{CISPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\operatorname{sg}(\tilde{\rho}_t)\, \hat{A}_t \log \pi_\theta(a_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t \Bigr], \qquad \frac{\partial \mathcal{L}_{\text{CISPO}}}{\partial \log \pi_\theta(a_t)} = \frac{1}{|\mathcal{M}|}\Bigl(-\tilde{\rho}_t \hat{A}_t + \beta_{\text{kl}} \frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}\Bigr)$$
3. **`gspo_loss_masked` (`SurrogateObjective::Gspo`, Qwen GSPO)**:
   Reemplaza las razones de importancia ruidosas a nivel de token por la razón geométrica de importancia a nivel de secuencia normalizada por longitud $s$ sobre los tokens activos, eliminando la acumulación de varianza en MoE y RL de horizonte largo:
   $$\bar{\ell} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} (\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t)), \qquad s = e^{\operatorname{clamp}(\bar{\ell}, -20, 20)}, \qquad \hat{A}_{\text{seq}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \hat{A}_t$$
   $$\mathcal{L}_{\text{GSPO}} = -\min\!\bigl(s \hat{A}_{\text{seq}},\, \operatorname{clip}(s, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_{\text{seq}}\bigr) + \frac{\beta_{\text{kl}}}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \widehat{\mathrm{KL}}_t$$
   Cada token activo recibe el gradiente de política uniforme exacto de secuencia $-s \hat{A}_{\text{seq}} / |\mathcal{M}|$ cuando no se recorta (`0.0` en caso contrario), más su derivada KL por token.
4. **`surrogate_policy_loss_masked`**: Despachador unificado que selecciona `PpoClip`, `Cispo` o `Gspo` y admite una bonificación opcional de entropía de Monte Carlo en los tres objetivos.
5. **Exposición FFI**: `synop_rl_kl_divergence`, `synop_rl_ppo_clip_loss`, `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

### 3.3 Kernels de pérdida RL de difusión, control, offline, audio y modelos de mundo (`crates/synop-framework/src/rl/losses/{diffusion_control,multimodal_world}.rs`)

**Artículos verificados**: DDPO (`arXiv:2305.13301`), Flow-GRPO (`arXiv:2505.05470`), DanceGRPO (`arXiv:2505.07818`), Double DQN (`arXiv:1509.06461`), SAC (`arXiv:1801.01290`, `arXiv:1812.05905`), TD3 (`arXiv:1802.09477`), CQL (`arXiv:2006.04779`), IQL (`arXiv:2110.06169`), DreamerV3 (`arXiv:2301.04104`).

| Función kernel | Objetivo matemático exacto y salida | Artículo principal y símbolo FFI |
| :--- | :--- | :--- |
| `ddpo_flow_grpo_loss` | Sustituto recortado ponderado por paso de eliminación de ruido $\sum_t \tilde{w}_t [-\min(\rho_t \hat{A}, \tilde{\rho}_t \hat{A}) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t]$ con pesos de paso normalizados $\tilde{w}_t = w_t / \sum_\tau w_\tau$ y `log_prob_grads` exactos. | Black et al. (2024); Liu et al. (2025); Xue et al. (2025). FFI: `synop_rl_ddpo_flow_grpo_loss`. |
| `rvq_multi_codebook_grpo_loss` | Suma ponderada de `grpo_loss` sobre el canal de texto (`text_weight`) y los libros de códigos RVQ de audio $q \in \{0,\dots,Q-1\}$ (`codebook_weights`), devolviendo gradientes aplanados `[text..., cb0..., cb1...]` normalizados por el peso activo total. | Shao et al. (2024); RL de LM de códecs de voz RVQ. FFI: `synop_rl_rvq_multi_codebook_grpo_loss`. |
| `double_dqn_huber_loss` | Error de Bellman de Huber ($L_1$ suave) ponderado por IS $\frac{1}{N} \sum_i w_i H_\delta(Q(s_i, a_i) - y_i)$ con umbral $\delta$, devolviendo `(loss, td_errors)` para actualizar prioridades PER. | van Hasselt et al. (AAAI 2016, `1509.06461`). FFI: `synop_rl_double_dqn_huber_loss`. |
| `sac_critic_loss` | MSE de Bellman ponderado por IS $\frac{1}{2N}\sum_i w_i (Q(s_i, a_i) - y_i)^2$, devolviendo `(loss, td_errors)`. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI: `synop_rl_sac_critic_loss`. |
| `sac_actor_loss` | Objetivo de política de máxima entropía $\frac{1}{N}\sum_i \bigl(\alpha \log \pi(a_i \mid s_i) - \min(Q_1, Q_2)\bigr)$. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI: `synop_rl_sac_actor_loss`. |
| `sac_alpha_loss` | Pérdida dual de temperatura $\mathcal{L}(\log \alpha) = -\log \alpha \cdot \frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$ con gradiente analítico exacto $-\frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$. | Haarnoja et al. (2018, `1812.05905`). FFI: `synop_rl_sac_alpha_loss`. |
| `td3_actor_loss` | Sustituto de gradiente de política determinista $-\frac{1}{N} \sum_i Q_1(s_i, \mu_\theta(s_i))$. | Fujimoto, van Hoof & Meger (ICML 2018, `1802.09477`). FFI: `synop_rl_td3_actor_loss`. |
| `cql_conservative_penalty` | Regularizador offline de cota inferior de valor OOD $\alpha_{\text{CQL}} \cdot \frac{1}{N} \sum_i \bigl(\operatorname{logsumexp}_a Q(s_i, a) - Q(s_i, a_i^{\text{data}})\bigr)$. | Kumar et al. (NeurIPS 2020, `2006.04779`). FFI: `synop_rl_cql_conservative_penalty`. |
| `iql_expectile_loss` | Regresión expectil asimétrica *in-sample* $\frac{1}{N}\sum_i |\tau - \mathbf{1}(Q_i - V_i < 0)| (Q_i - V_i)^2$ ($\tau \in (0, 1)$), evitando consultas de acciones OOD. | Kostrikov, Nair & Levine (ICLR 2022, `2110.06169`). FFI: `synop_rl_iql_expectile_loss`. |
| `dreamer_lambda_returns` | $\lambda$-retornos imaginados $R_t^\lambda = \hat{r}_t + \gamma \hat{c}_t \bigl((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\bigr)$ con probabilidades de continuación $\hat{c}_t \in [0, 1]$. | Hafner et al. (DreamerV3, `2301.04104`). FFI: `synop_rl_dreamer_lambda_returns`. |
| `world_dynamics_kl_loss` | KL balanceada de dinámica latente con *free-bits* $\max\!\bigl(\text{free\_bits},\, \sum_k p_{\text{post},k}(\log p_{\text{post},k} - \log p_{\text{prior},k})\bigr)$. | Hafner et al. (DreamerV3, `2301.04104`). FFI: `synop_rl_world_dynamics_kl_loss`. |

*(Nota: las transformaciones `symlog` / `symexp` de DreamerV3 residen en `synop_math` y se exponen mediante `synop_rl_symlog` y `synop_rl_symexp` en la FFI C99.)*

---

## 4. Módulo I: `supervised::` — Ajuste fino supervisado (1 entrenador activo)

### Entrenador 1 — `SftTrainer` (`crates/synop-framework/src/supervised/{sft,losses}.rs`)

- **Cita bibliográfica**: **Ouyang et al. (OpenAI, NeurIPS 2022)** — *Training language models to follow instructions with human feedback* (`arXiv:2203.02155`, Etapa 1 de ajuste fino supervisado).
- **Objetivo matemático y gradiente exacto**:
  Dadas las log-probabilidades objetivo por token $\ell_t = \log \pi_\theta(y_t \mid x, y_{<t})$ y una máscara booleana de completado $m_t \in \{0, 1\}$ con conteo activo $M = \sum_t m_t > 0$:
  $$\mathcal{L}_{\text{SFT}} = -\frac{1}{M} \sum_{t} m_t \log \pi_\theta(y_t \mid x, y_{<t}), \qquad \frac{\partial \mathcal{L}_{\text{SFT}}}{\partial \ell_t} = \begin{cases} -1/M & \text{if } m_t = 1 \\ 0 & \text{if } m_t = 0 \end{cases}$$
- **Desglose objeto por objeto**:
  - `sft_masked_ce_loss`: Calcula la log-verosimilitud negativa exacta con máscara de completado y los gradientes por token con guardas `ensure_finite_f32` / `ensure_finite_f64`, rechazando máscaras activas vacías.
  - `SftConfig`: Envuelve `TrainConfig` junto con `completion_only: bool` (por defecto `true`, de modo que los tokens del prompt reciban pérdida nula).
  - `SftTrainer<P: PolicyBackend>`: Envuelve cualquier `PolicyBackend`, una cadena de ciclo de vida `CallbackChain` y un `CheckpointPort` opcional. `train_step(&[SftSample])` emite `sft/loss`, `sft/perplexity` ($\exp(\min(\mathcal{L}, 20))$), `sft/active_tokens` y `train/grad_norm`; `train_batches` ejecuta corridas completas multipaso con manejo de callbacks de parada temprana.
- **Por qué `supervised::`**: Máxima verosimilitud pura con *teacher forcing*, cero pares de preferencias, cero distribuciones de probabilidad de profesor y cero maquinaria de recompensas o ventajas de RL.
- **Exposición FFI**: `synop_rl_sft_masked_ce_loss`, `synop_rl_sft_trainer_{new,step,free}` (`SynopSftTrainerHandle`, `SynopRlSftConfig`).

---

## 5. Módulo II: `alignment::` — Alineación de preferencias offline y modelado de recompensas (4 entrenadores activos)

### Kernels compartidos de pérdida de alineación (`crates/synop-framework/src/alignment/losses.rs`)

Los cinco kernels estáticos de preferencias y modelado de recompensas operan en `f64` mediante `synop_math::{sigmoid_f64, log_sigmoid_f64}` y devuelven gradientes analíticos con guardas estrictas de finitud:

1. **`dpo_loss` (`DpoLossKind`, `PreferenceLossOutput`)**:
   Sea $h_i = (\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))$:
   - **`DpoLossKind::Sigmoid`** (**Rafailov et al., NeurIPS 2023**, `arXiv:2305.18290`): $\mathcal{L} = -\log \sigma(\beta h_i)$, $\frac{\partial \mathcal{L}}{\partial \log \pi_w} = -\beta (1 - \sigma(\beta h_i))/N$.
   - **`DpoLossKind::Cdpo { label_smoothing }`** (**Mitchell, 2023**, `https://ericmitchell.ai/cdpo.pdf`): DPO conservador bajo ruido de etiquetas $\epsilon \in [0, 0.49]$: $\mathcal{L} = -(1-\epsilon)\log \sigma(\beta h_i) - \epsilon \log \sigma(-\beta h_i)$, gradiente $\beta(\sigma(\beta h_i) - (1-\epsilon))/N$ (se anula limpiamente en el techo de ruido objetivo).
   - **`DpoLossKind::Ipo`** (**Azar et al., AISTATS 2024**, `arXiv:2310.12036`): Pérdida de margen cuadrático *Identity Preference Optimization* $\mathcal{L} = \bigl(h_i - \frac{1}{2\beta}\bigr)^2$, gradiente $2(h_i - \frac{1}{2\beta})/N$ (evita el sobreajuste ante preferencias deterministas).
   - **`DpoLossKind::SimPo { gamma }`** (**Meng, Xia & Chen, NeurIPS 2024**, `arXiv:2405.14734`): Margen normalizado por longitud sin modelo de referencia $\tilde{h}_i = \beta(\bar{\ell}_w - \bar{\ell}_l) - \gamma$, $\mathcal{L} = -\log \sigma(\tilde{h}_i)$ (se ignoran las log-probabilidades `ref`).
2. **`orpo_loss`** (**Hong, Lee & Thorne, EMNLP 2024**, `arXiv:2403.07691`):
   SFT monolítico sin modelo de referencia + razón de log-odds sobre log-probabilidades medias $\bar{\ell}_w, \bar{\ell}_l < 0$:
   $$\operatorname{log\_odds}(\bar{\ell}) = \bar{\ell} - \log(1 - e^{\bar{\ell}}), \qquad \mathcal{L}_{\text{ORPO}} = -\bar{\ell}_w - \lambda \log \sigma\bigl(\operatorname{log\_odds}(\bar{\ell}_w) - \operatorname{log\_odds}(\bar{\ell}_l)\bigr)$$
   Calcula derivadas exactas por regla de la cadena usando $\frac{d\,\operatorname{log\_odds}(\bar{\ell})}{d\bar{\ell}} = \frac{1}{1 - e^{\bar{\ell}}}$.
3. **`kto_loss`** (**Ethayarajh et al., ICML 2024**, `arXiv:2402.01306`):
   Optimización basada en la teoría prospectiva sobre etiquetas binarias no emparejadas de deseabilidad $y_i \in \{\text{desirable}, \text{undesirable}\}$ usando el punto de referencia KL del lote $z_0 = \max\!\bigl(0,\, \frac{1}{N}\sum_j (\log \pi_\theta(x_j) - \log \pi_{\text{ref}}(x_j))\bigr)$:
   $$\mathcal{L}_{\text{KTO}} = \frac{1}{N}\sum_{i=1}^N w_i \bigl(1 - \sigma(s_i \beta (\Delta_i - z_0))\bigr), \qquad (w_i, s_i) = \begin{cases} (\lambda_D, +1) & \text{desirable} \\ (\lambda_U, -1) & \text{undesirable} \end{cases}$$
4. **`bradley_terry_reward_loss`** (**Bradley & Terry, Biometrika 1952**, `DOI: 10.1093/biomet/39.3-4.324`; **Ouyang et al., NeurIPS 2022**, `arXiv:2203.02155`):
   $$\mathcal{L}_{\text{BT}} = -\frac{1}{N} \sum_{i=1}^N \log \sigma(r_w^{(i)} - r_l^{(i)} - m), \qquad \frac{\partial \mathcal{L}_{\text{BT}}}{\partial r_w^{(i)}} = -\frac{1 - \sigma(r_w^{(i)} - r_l^{(i)} - m)}{N}$$
5. **`diffusion_dpo_loss`** (**Wallace et al., CVPR 2024**, `arXiv:2311.12908`):
   Margen de preferencia MSE de velocidad/ruido derivado de la ELBO sobre predicciones latentes aplanadas:
   $$m = -\frac{\beta}{2}\Bigl[(\operatorname{MSE}(\hat{v}_w, v_w^*) - \operatorname{MSE}(\hat{v}_w^{\text{ref}}, v_w^*)) - (\operatorname{MSE}(\hat{v}_l, v_l^*) - \operatorname{MSE}(\hat{v}_l^{\text{ref}}, v_l^*))\Bigr], \qquad \mathcal{L} = -\log \sigma(m)$$
   Devuelve gradientes elemento a elemento exactos `(grad_w, grad_l)` respecto a $\hat{v}_w$ y $\hat{v}_l$.

### Entrenador 2 — `DpoTrainer` (`crates/synop-framework/src/alignment/dpo.rs`)

- **Citas bibliográficas**: DPO (`arXiv:2305.18290`), IPO (`arXiv:2310.12036`), cDPO (`ericmitchell.ai/cdpo.pdf`), SimPO (`arXiv:2405.14734`), ORPO (`arXiv:2403.07691`), KTO (`arXiv:2402.01306`).
- **Desglose objeto por objeto**:
  - `PreferenceAlgorithm`: Enum unificado que despacha `Dpo(DpoLossKind)`, `Orpo { lambda }` y `Kto { desirable_weight, undesirable_weight }`.
  - `DpoConfig`: `train`, `beta` (por defecto `0.1`), `algorithm`, `length_normalize` (forzado automáticamente a `true` para SimPO y ORPO de modo que las log-probabilidades medias coincidan con sus derivaciones teóricas).
  - `DpoTrainer<P: PolicyBackend>`: Proporciona `train_step(&[PreferencePair<TokenRollout>])` para algoritmos emparejados y `train_kto_step(&[KtoSample<TokenRollout>])` para lotes KTO no emparejados, distribuyendo uniformemente los gradientes a nivel de secuencia entre los tokens (escalados por `1/L` cuando están normalizados por longitud) y emitiendo `dpo/{loss,accuracy,margin,chosen_reward,rejected_reward}` o `kto/loss`.
- **Por qué `alignment::`**: Optimización sobre conjuntos de datos estáticos de preferencias offline sin exploración mediante rollouts online ni *bootstrapping* de valor.
- **Exposición FFI**: `synop_rl_dpo_loss`, `synop_rl_kto_loss`, `synop_rl_orpo_loss`, `synop_rl_dpo_trainer_{new,step,kto_step,free}` (`SynopDpoTrainerHandle`, `SynopRlDpoConfig`).

### Entrenador 3 — `RewardTrainer` (`crates/synop-framework/src/alignment/reward.rs`)

- **Citas bibliográficas**: Bradley & Terry (1952, `DOI: 10.1093/biomet/39.3-4.324`); InstructGPT RM (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`).
- **Desglose objeto por objeto**:
  - `RewardConfig`: `train`, margen de clasificación opcional `margin: f64` (por defecto `0.0`).
  - `RewardTrainer<P: PolicyBackend>`: Puntúa pares `(chosen, rejected)` usando el valor terminal de `compute_values` (recurriendo a la media de `compute_log_probs` si no hay cabeza de valor escalar acoplada), aplica `bradley_terry_reward_loss` y registra `rm/{loss,accuracy,margin,chosen_mean,rejected_mean}`.
- **Por qué `alignment::`**: Entrena el puntuador estático de preferencias consumido por los entrenadores de RL posteriores, en lugar de realizar RL por gradiente de política por sí mismo.
- **Exposición FFI**: `synop_rl_bradley_terry_reward_loss`, `synop_rl_reward_trainer_{new,step,free}` (`SynopRewardTrainerHandle`, `SynopRlRewardConfig`).

### Entrenador 4 — `DiffusionDpoTrainer` (`crates/synop-framework/src/alignment/diffusion_dpo.rs`)

- **Cita bibliográfica**: **Wallace et al. (Salesforce AI / Stanford, CVPR 2024)** — *Diffusion Model Alignment Using Direct Preference Optimization* (`arXiv:2311.12908`).
- **Desglose objeto por objeto**:
  - `DiffusionDpoConfig`: `train`, `beta` (por defecto `100.0`; normalmente `500..5000` para MSE de ruido DDPM sin normalizar, `1..10` para velocidad de flujo normalizada).
  - `DiffusionDpoTrainer<P: PolicyBackend>`: Evalúa `PreferencePair<DenoisingTrajectory>` para latentes tanto de imagen (`T = 1`) como de vídeo (`T > 1`) mediante `diffusion_dpo_loss`, registrando `diffusion_dpo/{loss,margin,accuracy}`.
- **Por qué `alignment::`**: Alineación offline de preferencias de eliminación de ruido sobre pares de trayectorias ganadoras/perdedoras sin exploración SDE por gradiente de política.
- **Exposición FFI**: `synop_rl_diffusion_dpo_loss`, `synop_rl_diffusion_dpo_trainer_{new,step,free}` (`SynopDiffusionDpoTrainerHandle`, `SynopRlDiffusionDpoConfig`).

### Entrenador 5 — `AudioLmDpoTrainer` (`crates/synop-framework/src/alignment/audio_dpo.rs`)

- **Cita bibliográfica**: **Zhang et al. (Fudan University, NeurIPS 2024)** — *SpeechAlign: Aligning Speech Generation to Human Preferences* (`arXiv:2404.05600`).
- **Desglose objeto por objeto**:
  - `AudioLmDpoConfig`: `train`, `beta`, `loss_kind: DpoLossKind`, `text_weight`, `codebook_weights` (por defecto `[1.0, 0.5, 0.25, 0.25]` priorizando el libro de códigos semántico 0 sobre las capas acústicas finas), `length_normalize`.
  - `AudioLmDpoTrainer<P: PolicyBackend>`: Desaplana log-probabilidades conjuntas de texto + RVQ multicódigo (`AudioLmRollout`), reduce cada flujo a una puntuación escalar ponderada con factores exactos de regla de la cadena por elemento, aplica `dpo_loss` y devuelve gradientes exactos por libro de códigos.
- **Por qué `alignment::`**: Optimización estática de preferencias sobre pares de rollouts de códec/voz.
- **Exposición FFI**: `synop_rl_audio_lm_dpo_trainer_{new,step,free}` (`SynopAudioLmDpoTrainerHandle`, `SynopRlAudioLmDpoConfig`).

---

## 6. Módulo III: `distill::` — Destilación de conocimiento, profundidad, difusión/flujo, vídeo/modelos de mundo, audio y recompensa directa (11 entrenadores activos)

### Kernels compartidos de pérdida de destilación (`crates/synop-framework/src/distill/losses.rs`)

| Kernel / Tipo | Objetivo matemático y gradiente analítico | Artículo principal y símbolo FFI |
| :--- | :--- | :--- |
| `OpdDivergenceKind` y `OpdLossOutput` | 4 familias de divergencia: `ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`. | Agarwal et al. (2024); Gu et al. (2024); Ko et al. (2024). |
| `opd_divergence_loss` | Divergencia escalar de log-probabilidades muestreadas apta para RPC (sin necesidad de logits de vocabulario completo): KL inversa K3 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$, sustituto de KL directa ponderado por importancia, JSD de mezcla en espacio logarítmico y KL inversa sesgada. | Mismos autores que arriba. FFI: `synop_rl_opd_divergence_loss`, `synop_rl_opd_divergence_loss_ex`. |
| `opd_hybrid_advantage` | Ventaja híbrida densa+dispersa por token $A_t = w_{\text{rl}} A_{\text{rl}} + w_{\text{opd}} \operatorname{clamp}(\log \pi_T(a_t) - \log \pi_S(a_t), -10, 10)$. | Supervisión híbrida GKD / RLVR. FFI: `synop_rl_opd_hybrid_advantage`. |
| `dmd_score_matching_grad` | Diferencia normalizada de *score* DMD $g = w_t (s_{\text{fake}} - s_{\text{real}}) / (D \cdot \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4}))$ con pérdida sustituta $\frac{1}{2D}\|s_{\text{fake}} - s_{\text{real}}\|_2^2$. | Yin et al. (CVPR 2024 `2311.18828`; NeurIPS 2024 `2405.14867`). FFI: `synop_rl_dmd_score_matching_grad`. |
| `fake_score_denoising_loss` | MSE ponderado $w \cdot \frac{1}{D}\|s_{\text{fake}} - x_{\text{target}}\|_2^2$ que actualiza el crítico online de *score* falso. | DMD / DMD2. FFI: `synop_rl_fake_score_denoising_loss`. |
| `dmd2_gan_critic_loss` / `dmd2_gan_generator_loss` | Pérdidas GAN no saturantes: $\mathcal{L}_D = \operatorname{mean}(-\log\sigma(d_{\text{real}}) - \log\sigma(-d_{\text{fake}}))$, $\mathcal{L}_G = \operatorname{mean}(-\log\sigma(d_{\text{fake}}))$. | DMD2 (`2405.14867`). FFI: `synop_rl_dmd2_gan_critic_loss`, `synop_rl_dmd2_gan_generator_loss`. |
| `dmd_regression_anchor_loss` | Ancla ODE emparejada del profesor $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ con gradiente $w(x_{\text{fake}} - x_{\text{anchor}})/D$. | DMD (`2311.18828`). FFI: `synop_rl_dmd_regression_anchor_loss`. |
| `scm_consistency_loss` | Pérdida de consistencia Pseudo-Huber $\frac{w}{D}\sum_i \bigl(\sqrt{(y_i - \hat{y}_i)^2 + c^2} - c\bigr)$ con gradiente $\frac{w}{D}\frac{y_i - \hat{y}_i}{\sqrt{(y_i - \hat{y}_i)^2 + c^2}}$. | Lu & Song (ICLR 2025 `2410.11081`). FFI: `synop_rl_scm_consistency_loss`. |
| `refl_direct_reward_loss` | $-w_r R(\hat{x}) + \frac{w_a}{D}\|\hat{x} - \hat{x}_{\text{anchor}}\|_2^2$ que devuelve gradientes MSE del ancla combinados con $-w_r \nabla_{\hat{x}} R$. | Xu et al. (2023 `2304.05977`); Clark et al. (2024 `2309.17400`). FFI: `synop_rl_refl_direct_reward_loss`. |
| `video_temporal_consistency_loss` | $w_1 \operatorname{mean}\|z_{t+1} - z_t\|_2^2 + w_2 \operatorname{mean}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$ (suavidad de movimiento de 1.er orden + antiparpadeo de 2.º orden). | Destilación de vídeo y moldeado de recompensa RL. FFI: `synop_rl_video_temporal_consistency_loss`. |
| `audio_text_alignment_loss` | Penalización cuadrática sobre intervalos de alineación dúplex cuya razón fotogramas-por-token se desvía fuera de $[\rho_{\min}, \rho_{\max}]$. | Alineación de LM de voz dúplex. FFI: `synop_rl_audio_text_alignment_loss`. |

### Entrenador 6 — `OpdTrainer` (`crates/synop-framework/src/distill/opd.rs`)

- **Citas bibliográficas**: **Agarwal et al. (Google DeepMind, ICLR 2024)** — *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (`arXiv:2306.13649`, GKD); **Gu et al. (ICLR 2024)** — *MiniLLM* (`arXiv:2306.08543`); **Ko et al. (ICML 2024)** — *DistiLLM* (`arXiv:2402.03898`).
- **Objetivo matemático**: Genera trayectorias on-policy del estudiante mediante `RolloutBackend`, las puntúa bajo un `TeacherPolicy` congelado, minimiza $w_{\text{distill}} D(\pi_S, \pi_T)$ (`opd_divergence_loss`) y opcionalmente combina OPD + RLVR híbrido mediante `opd_hybrid_advantage` y `grpo_loss` recortada cuando `rl_weight > 0`.
- **Objetos**: `OpdConfig`, `OpdTrainer<P: PolicyBackend>` (con `RewardFn`, `WeightSyncPort`, `Callback` opcionales).
- **Por qué `distill::`**: La señal principal de aprendizaje es la divergencia de distribución profesor-estudiante sobre rollouts autogenerados.
- **Exposición FFI**: `synop_rl_opd_trainer_{new,step,free}` (`SynopOpdTrainerHandle`, `SynopRlOpdConfig`).

### Entrenador 7 — `DepthDistillationTrainer` (`crates/synop-framework/src/distill/depth_distillation.rs`)

- **Citas bibliográficas**: **Hinton, Vinyals & Dean (2015)** — *Distilling the Knowledge in a Neural Network* (`arXiv:1503.02531`); **Elhoushi et al. (Meta FAIR, ACL 2024)** — *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* (`arXiv:2404.16710`); **Geiping et al. (2025)** — *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (`arXiv:2502.05171`); **Leviathan, Kalman & Matias (Google Research, ICML 2023)** — *Fast Inference from Transformers via Speculative Decoding* (`arXiv:2211.17192`).
- **Objetivo matemático y gradientes analíticos exactos**:
  Para los logits del estudiante $z_S$ a profundidad de bucle $k$, logits del profesor congelado $z_T$ a profundidad $k'$ ($k+1$ en `Ladder`, $K_{\max}$ en `TopTeacher`), logits de ancla congelada opcionales $z_A$, token de verdad terreno opcional $y$ y temperatura $T > 0$:
  $$\mathcal{L} = w_{\text{kl}}\, T^2 D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}}\left(-\log p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  Los gradientes analíticos exactos sobre todo el vocabulario se calculan en `f64` para las cuatro variantes de `OpdDivergenceKind` (`ForwardKl`: $T(p_S^{(T)} - p_T^{(T)})$; `ReverseKl`: $T p_S^{(T)} [(\log p_S^{(T)} - \log p_T^{(T)}) - \mathrm{KL}]$; derivadas exactas del jacobiano de softmax para `GeneralizedJsd` y `SkewKl`). Simultáneamente calcula la probabilidad teórica exacta de aceptación autoespeculativa de 1 token para `loop_draft` (Leviathan et al., 2023):
  $$\alpha_{\text{accept}} = \sum_{v \in V} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v \in V} \left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$
- **Objetos**: `DepthDistillationMode` (`Ladder`, `TopTeacher`), `DepthDistillationConfig`, `DepthDistillationStepOutput`, `DepthDistillationBatchReport`, `depth_ladder_schedule`, `depth_distillation_step`, `DepthDistillationTrainer` (`step_multi_depth`, manteniendo promedios acumulados `per_depth_mean_kl` y `per_depth_mean_accept_prob`).
- **Por qué `distill::`**: Destilación pura de conocimiento de profundidad a profundidad dentro del mismo modelo con *stop-gradient* sobre los bucles más profundos del profesor.
- **Exposición FFI**: `synop_distill_depth_step` (`SynopDepthDistillationResult`, `SYNOP_DISTILL_MODE_*`, `SYNOP_DISTILL_DIV_*`).

### Entrenador 8 — `DmdTrainer` (`crates/synop-framework/src/distill/dmd.rs`)

- **Citas bibliográficas**: **Yin et al. (MIT / Adobe, CVPR 2024)** — *One-step Diffusion with Distribution Matching Distillation* (`arXiv:2311.18828`); **Yin et al. (NeurIPS 2024)** — *Improved Distribution Matching Distillation for Fast Image Synthesis* (`arXiv:2405.14867`, DMD2); **Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`).
- **Objetivo matemático**: Implementa el bucle DMD2 de doble escala temporal: (1) genera $x_{\text{fake}} = G_\theta(z, c, 1)$ y vuelve a inyectar ruido mediante interpolación de flujo rectificado $x_t = (1-t)x_{\text{fake}} + t\epsilon$; (2) ejecuta `fake_score_steps_per_gen_step` actualizaciones de eliminación de ruido online sobre `ScoreCriticBackend` (`fake_score_denoising_loss`); (3) ejecuta actualizaciones opcionales del discriminador GAN de DMD2 (`dmd2_gan_critic_loss`/`dmd2_gan_generator_loss`) cuando se proporciona `real_sample`; (4) actualiza `GeneratorBackend` con `dmd_score_matching_grad` más el término opcional `dmd_regression_anchor_loss`.
- **Objetos**: `DmdBatchItem`, `DmdConfig`, `DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`.
- **Por qué `distill::`**: Destila profesores de difusión preentrenados multipaso en generadores de 1 paso / pocos pasos mediante el emparejamiento de funciones de *score* marginales.
- **Exposición FFI**: `synop_rl_dmd_trainer_{new,step,free}` (`SynopDmdTrainerHandle`, `SynopRlDmdConfig`) además de los 5 kernels de pérdida DMD/DMD2.

### Entrenador 9 — `ScmTrainer` (`crates/synop-framework/src/distill/scm.rs`)

- **Cita bibliográfica**: **Lu & Song (OpenAI, ICLR 2025)** — *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (`arXiv:2410.11081`, sCM / TrigFlow).
- **Objetivo matemático**: Proyecta el latente limpio $x_0$ y el ruido $\epsilon$ a lo largo de la trayectoria esférica TrigFlow $x_t = \cos(\frac{\pi}{2} t)\,x_0 + \sin(\frac{\pi}{2} t)\,\epsilon$, imponiendo autoconsistencia $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \operatorname{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ (condición de frontera exacta $x_0$ en $t_{\text{lo}} \le 10^{-4}$) mediante la pérdida Pseudo-Huber `scm_consistency_loss` escalada por un calentamiento lineal de tangente $\min(1, (\text{step}+1)/\text{tangent\_warmup\_steps})$.
- **Objetos**: `ScmBatchItem`, `ScmConfig`, `ScmTrainer<G: GeneratorBackend>`.
- **Por qué `distill::`**: Destilación por consistencia en tiempo continuo para muestreo en 1 a 2 pasos sin recompensas ni funciones de valor MDP.
- **Exposición FFI**: `synop_rl_scm_consistency_loss`, `synop_rl_scm_trainer_{new,step,free}` (`SynopScmTrainerHandle`, `SynopRlScmConfig`).

### Entrenador 10 — `MeanFlowTrainer` (`crates/synop-framework/src/distill/mean_flow.rs`)

- **Cita bibliográfica**: **Geng et al. (CMU / MIT, NeurIPS 2025)** — *Mean Flows for One-step Generative Modeling* (`arXiv:2505.13447`).
- **Objetivo matemático y potencial analítico exacto**:
  Sobre cualquier intervalo $[r, t] \subseteq [0, 1]$, construye el objetivo de velocidad media con *stop-gradient* (con recorte opcional de norma $L_2$ sobre la JVP):
  $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\mathrm{JVP}\!\left(\frac{du}{dt}\right)\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2 + c)^p}\right)$$
  $$\mathcal{L} = w \cdot \frac{1}{D}\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2, \qquad \frac{\partial \Phi_p}{\partial u_{\text{pred}, i}} = w \cdot \frac{2}{D}(u_{\text{pred}, i} - u_{\text{tgt}, i})$$
  También calcula el potencial suave antiderivado exacto `effective_potential_loss` ($\frac{1}{D}\ln(1 + \|e\|_2^2/c)$ en $p = 1$, o $\frac{1}{D}\frac{(\|e\|_2^2 + c)^{1-p} - c^{1-p}}{1-p}$ para $p \neq 1$) y `one_step_nfe_residual` ($\sqrt{\operatorname{MSE}}$).
- **Objetos**: `MeanFlowConfig`, `MeanFlowStepOutput`, `mean_flow_step`, `mean_flow_fixed_weight_surrogate`, `MeanFlowTrainer` (`step_mean_flow`).
- **Por qué `distill::`**: Destilación directa de identidad de velocidad media en campo de flujo para 1-NFE.
- **Exposición FFI**: `synop_mean_flow_step` (`SynopMeanFlowResult`).

### Entrenador 11 — `ShortcutScfmTrainer` (`crates/synop-framework/src/distill/shortcut_scfm.rs`)

- **Citas bibliográficas**: **Frans et al. (UC Berkeley, ICLR 2025)** — *One Step Diffusion via Shortcut Models* (`arXiv:2410.12557`); **Yang et al. (2024)** — *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency* (`arXiv:2407.02398`); **Lipman et al. (Meta AI, ICLR 2023)** — *Flow Matching for Generative Modeling* (`arXiv:2210.02747`).
- **Objetivo matemático**:
  Calcula el punto medio de Euler $x_{t+d} = x_t + d\, s_1$ (`shortcut_midpoint_state`), tamaños de paso diádicos $\{2^{-K}, \dots, 2^{-1}\}$ (`shortcut_step_sizes`), el objetivo de autoconsistencia con *stop-gradient* $s_{\text{tgt}} = \frac{1}{2}(s_1 + s_2)$ y combina tres términos MSE analíticos exactos:
  $$\mathcal{L} = \frac{w_{\text{sc}}}{D}\|s_{2d} - s_{\text{tgt}}\|_2^2 + \frac{w_{\text{fm}}}{D}\|s_{\text{base}} - v_{\text{true}}\|_2^2 + \frac{4 d^2 w_{\text{cum}}}{D}\|s_{2d} - s_{\text{cum}}\|_2^2$$
  devolviendo gradientes analíticos exactos `d_s_2d` y opcionalmente `d_s_base`.
- **Objetos**: `ShortcutScfmConfig`, `ShortcutScfmStepOutput`, `shortcut_midpoint_state`, `cumulative_velocity_from_steps`, `shortcut_step_sizes`, `shortcut_scfm_step`, `ShortcutScfmTrainer` (`step_shortcut`).
- **Por qué `distill::`**: Destilación pura por autoconsistencia de velocidad condicionada al tamaño de paso.
- **Exposición FFI**: `synop_shortcut_scfm_step` (`SynopShortcutScfmResult`).

### Entrenador 12 — `AudioLmOpdTrainer` (`crates/synop-framework/src/distill/audio_opd.rs`)

- **Citas bibliográficas**: GKD (`arXiv:2306.13649`), MiniLLM (`arXiv:2306.08543`).
- **Objetivo matemático**: Desaplana `AudioLmRollout` en flujos de texto + $Q$ libros de códigos RVQ y soporta dos regímenes (`AudioLmOpdMode`):
  - `SpeechToSpeech`: Aplica `opd_divergence_loss` ponderada tanto sobre el texto como sobre los $Q$ libros de códigos RVQ frente a un profesor completo de Audio LM.
  - `TextTeacherToAudioStudent`: OPD multimodal cruzado donde un profesor LLM solo de texto supervisa el flujo de texto/semántico (`text_weight`) mientras una `ReferencePolicy` acústica ancla los libros de códigos RVQ mediante KL inversa (`acoustic_anchor_weight`) para preservar la naturalidad vocal y la identidad del hablante.
- **Objetos**: `AudioLmOpdMode`, `AudioLmOpdConfig`, `AudioLmOpdTrainer<P: PolicyBackend>`.
- **Por qué `distill::`**: Destilación de conocimiento on-policy de voz/multimodal guiada por log-probabilidades del profesor.
- **Exposición FFI**: `synop_rl_audio_lm_opd_trainer_{new,step,free}` (`SynopAudioLmOpdTrainerHandle`, `SynopRlAudioLmOpdConfig`).

### Entrenador 13 — `OfflineStreamingConsistencyTrainer` (`crates/synop-framework/src/distill/asr_consistency.rs`)

- **Cita bibliográfica**: **Yu et al. (Google, ICLR 2021)** — *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling* (`arXiv:2010.06030`).
- **Objetivo matemático**:
  Destila los logits por fotograma de un profesor ASR offline de contexto completo $z_{T,f}$ en los logits de un estudiante en streaming por fragmentos de baja latencia $z_{S,f}$ sobre fotogramas activos $f \in \mathcal{F}_{\text{act}}$:
  $$\mathcal{L} = w_{\text{distill}} \frac{T^2}{|\mathcal{F}_{\text{act}}|} \sum_{f \in \mathcal{F}_{\text{act}}} D\!\left(p_{T,f}^{(T)},\, p_{S,f}^{(T)}\right) + w_{\text{ce}} \frac{1}{|\mathcal{F}_{\text{lbl}}|} \sum_{f \in \mathcal{F}_{\text{lbl}}} \bigl(-\log p_{S,f}^{(1)}(y_f)\bigr)$$
  Calcula gradientes analíticos exactos por fotograma `d_student_logits[frame][vocab]`, el acuerdo global `top1_agreement` y el indicador CTC opcional `non_blank_top1_agreement` (excluyendo `blank_token_id`).
- **Objetos**: `AsrConsistencyConfig`, `AsrConsistencyStepOutput`, `asr_consistency_sequence_step`, `asr_consistency_frame_step`, `OfflineStreamingConsistencyTrainer` (`step_sequence`, `step_frame`).
- **Por qué `distill::`**: Destilación acústica offline-a-streaming *in situ* con cero exploración RL.
- **Exposición FFI**: Nativo de Rust en `synop-framework::distill` (reutiliza `OpdDivergenceKind`).

### Entrenador 14 — `SelfForcingVideoTrainer` (`crates/synop-framework/src/distill/self_forcing.rs`)

- **Citas bibliográficas**: **Huang et al. (Adobe Research / UT Austin, NeurIPS 2025)** — *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* (`arXiv:2506.08009`); **Chen et al. (MIT, NeurIPS 2024)** — *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion* (`arXiv:2407.01392`).
- **Objetivo matemático**: Elimina el sesgo de exposición autorregresivo desplegando $K$ fragmentos causales condicionados a los **propios fragmentos previamente generados por el estudiante** (`build_causal_cond`), ejecutando eliminación de ruido del crítico de *score* falso online sobre fragmentos autodesplegados, aplicando `dmd_score_matching_grad` causal con truncamiento opcional de gradiente en los fragmentos finales (`grad_horizon_chunks`) y añadiendo gradientes de continuidad de costura entre fragmentos $2 w_{\text{seam}} (x_k - x_{k-1})/D$ junto con `video_temporal_consistency_loss`.
- **Objetos**: `SelfForcingVideoItem`, `SelfForcingConfig`, `SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`.
- **Por qué `distill::`**: Destilación causal por emparejamiento de *score* sobre trayectorias de vídeo autodesplegadas.
- **Exposición FFI**: `synop_rl_self_forcing_video_trainer_{new,step,free}` (`SynopSelfForcingVideoTrainerHandle`, `SynopRlSelfForcingConfig`).

### Entrenador 15 — `CausVidWorldDistillTrainer` (`crates/synop-framework/src/distill/causvid.rs`)

- **Citas bibliográficas**: **Yin et al. (MIT / Adobe, CVPR 2025)** — *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (`arXiv:2412.07772`, CausVid); **Huang et al. (2025)** — *Vid2World: Crafting Video Diffusion Models to Interactive World Models* (`arXiv:2505.14357`).
- **Objetivo matemático**:
  Destila un profesor bidireccional en un modelo de mundo causal condicionado por acciones a lo largo de $T$ fotogramas con pesos normalizados $w_f$ (explícitos o geométricos `frame_weight_decay^f`):
  - **Destilación por *score* / DMD**: objetivo efectivo $s_{\text{eff}, f} = s_{\text{teach}, f} - w_{\text{dmd}}\frac{s_{\text{fake}, f} - s_{\text{teach}, f}}{\text{norm}_f}$, pérdida $\ell_{\text{sm}}(f) = \frac{1}{D}\|s_{\text{stud}, f} - s_{\text{eff}, f}\|_2^2$.
  - **Consistencia de guía de acciones** (`ActionGuidanceScores`): alinea el delta de acción del estudiante con el delta de acción escalado del profesor:
    $$\ell_{\text{act}}(f) = \frac{1}{D}\left\|(s_{\text{stud}, f} - s_{\text{stud,uncond}, f}) - \gamma_a (s_{\text{teach}, f} - s_{\text{teach,uncond}, f})\right\|_2^2$$
  Devuelve gradientes analíticos exactos `d_student_score` y `d_student_uncond_score`.
- **Objetos**: `CausVidConfig`, `ActionGuidanceScores<'a>`, `CausVidStepOutput`, `causvid_world_distill_step`, `CausVidWorldDistillTrainer` (`step_world_distill`).
- **Por qué `distill::`**: Emparejamiento de *score* de bidireccional a causal y destilación de CFG/guía de acciones.
- **Exposición FFI**: Nativo de Rust en `synop-framework::distill`.

### Entrenador 16 — `ReflTrainer` (`crates/synop-framework/src/distill/refl.rs`)

- **Citas bibliográficas**: **Xu et al. (Tsinghua / Zhipu AI, NeurIPS 2023)** — *ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation* (`arXiv:2304.05977`, ReFL); **Clark et al. (Google DeepMind, ICLR 2024)** — *Directly Fine-Tuning Diffusion Models on Differentiable Rewards* (`arXiv:2309.17400`, DRaFT).
- **Objetivo matemático**: Retropropaga gradientes analíticos de recompensa directamente a través de los últimos `trunc_backprop_steps` (DRaFT-$K$) mediante `DifferentiableReward::score_and_grad`, combinando $-w_r \nabla_{\hat{v}} R$ con gradientes MSE de anclaje a la velocidad/ruido preentrenados procedentes de `refl_direct_reward_loss`.
- **Objetos**: Trait `DifferentiableReward`, `ReflConfig`, `ReflTrainer<P: PolicyBackend>`.
- **Por qué `distill::`**: Utiliza diferenciación analítica directa a través de un modelo de recompensa diferenciable más regresión de anclaje en lugar de gradientes estocásticos de política RL o muestreo de importancia.
- **Exposición FFI**: `synop_rl_refl_direct_reward_loss`, `synop_rl_refl_trainer_{new,step,free}` (`SynopReflTrainerHandle`, `SynopRlReflConfig`).

---

## 7. Módulo IV: `rl::` — Aprendizaje por refuerzo puro (15 entrenadores activos en 8 dominios)

### 7.1 Gradientes de política on-policy para LLM, RLVR agéntico y Cascade RL (4 entrenadores)

#### Entrenador 17 — `PpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/ppo.rs`)
- **Citas bibliográficas**: PPO (Schulman et al., 2017, `arXiv:1707.06347`); GAE (Schulman et al., ICLR 2016, `arXiv:1506.02438`); InstructGPT RLHF (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`).
- **Objetivo matemático**: Moldea las recompensas por token $r_t = -\beta_{\text{kl}} \widehat{\mathrm{KL}}_t + \mathbf{1}_{t=T-1} R_{\text{seq}}$, calcula ventajas y objetivos de valor $R_t$ normalizados por secuencia mediante `GaeEstimator` y ejecuta `ppo_epochs` iteraciones minimizando $\mathcal{L}_{\text{PPO}} + c_{\text{vf}} \cdot \frac{1}{2T}\sum_t (V_\theta(s_t) - R_t)^2$.
- **Objetos**: `PpoConfig`, `PpoTrainer<P: PolicyBackend>` (con `ReferencePolicy`, `WeightSyncPort`, `Callback` opcionales).
- **Por qué `rl::`**: RLHF canónico *actor-critic* on-policy con rollouts online, regresión de valor del crítico y GAE.
- **Exposición FFI**: `synop_rl_ppo_trainer_{new,step,free}` (`SynopPpoTrainerHandle`, `SynopRlPpoConfig`).

#### Entrenador 18 — `GrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/grpo.rs`)
- **Citas bibliográficas**: DeepSeekMath (`arXiv:2402.03300`), DeepSeek-R1 (`arXiv:2501.12948`), Dr. GRPO (`arXiv:2503.20783`), DAPO (`arXiv:2503.14476`), RLOO (`arXiv:2402.14740`), CISPO / MiniMax-M1 (`arXiv:2506.13585`), GSPO (`arXiv:2507.18071`).
- **Objetivo matemático**: Genera `group_size` rollouts por prompt, descarta opcionalmente grupos de varianza nula (`drop_zero_std_groups` cuando $\sigma_g < 10^{-6}$, muestreo dinámico de DAPO), calcula ventajas relativas al grupo (`GrpoAdvantageKind::{StandardGrpo, DrGrpo, Rloo}`) y ejecuta `ppo_epochs` pasos sustitutos enmascarados mediante `surrogate_policy_loss_masked` (`PpoClip`, `Cispo` o `Gspo`). Soporta uniformemente los payloads `Tokens`, `Agentic`, `Denoising`, `Video` y `AudioLm`.
- **Objetos**: `GrpoAdvantageKind`, `GrpoConfig`, `GrpoTrainer<P: PolicyBackend>` (`train_step`, `train_prompt_batches`, `CheckpointPort` y `WeightSyncPort` opcionales).
- **Por qué `rl::`**: Optimización de políticas RLVR online relativa a grupos sin crítico.
- **Exposición FFI**: `synop_rl_grpo_trainer_{new,step,free}` (`SynopGrpoTrainerHandle`, `SynopRlGrpoConfig`) además de `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

#### Entrenador 19 — `AgenticGrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/agentic_grpo.rs`)
- **Citas bibliográficas**: **Jin et al. (UIUC et al., 2025)** — *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning* (`arXiv:2503.09516`); **Feng et al. (ByteDance Seed, 2025)** — *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs* (`arXiv:2504.11536`); DAPO (`arXiv:2503.14476`); CISPO (`arXiv:2506.13585`); GSPO (`arXiv:2507.18071`).
- **Objetivo matemático**: Extiende GRPO para uso de herramientas multiturno y grafos de roles multiagente (`AgenticTrajectory`):
  1. **Guarda de obsolescencia / desfase de política**: Filtra las trayectorias cuyo desfase de generación satisface $\text{gen}_{\text{policy}} - \text{gen}_{\text{traj}} > \text{max\_policy\_lag}$.
  2. **Enmascaramiento estricto de tokens del entorno**: Impone exactamente pérdida `0.0` y gradiente `0.0` sobre los tokens `<tool_response>` (`loss_mask[t] == 0`).
  3. **Asignación jerárquica de crédito de proceso + resultado**: Calcula retornos de proceso descontados hacia atrás por turno $G_k^{\text{turn}} = r_k^{\text{turn}} + \gamma_{\text{turn}} G_{k+1}^{\text{turn}}$ sobre `turn_spans()` y asigna a cada token activo del turno $k$ la ventaja combinada $\hat{A}_{k,t} = \hat{A}_{\text{outcome}} + w_{\text{turn}} G_k^{\text{turn}}$, optimizada con Clip-Higher de DAPO (`clip_low = 0.2, clip_high = 0.28`) y `SurrogateObjective` seleccionable.
- **Objetos**: `AgenticGrpoConfig`, `AgenticGrpoTrainer<P: PolicyBackend>` (`train_step`, `train_prompt_batches`), registrando `agentic/{active_token_fraction,masked_tokens,active_groups,dropped_zero_std_groups,dropped_stale_samples,mean_turns,max_policy_lag,unique_roles}`.
- **Por qué `rl::`**: RLVR agéntico interactivo con entorno multiturno, con guardas de desfase off-policy y asignación de crédito por recompensa de proceso.
- **Exposición FFI**: Orquestador con estado nativo de Rust en `synop-framework::rl`; los kernels sustitutos enmascarados subyacentes (`synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`) están expuestos en la FFI C99.

#### Entrenador 20 — `CascadeRlOrchestrator` (`crates/synop-framework/src/rl/trainers/llm/cascade_rl.rs`)
- **Cita bibliográfica**: **Wang et al. (Shanghai AI Laboratory, 2025)** — *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (`arXiv:2508.18265`, Cascade RL).
- **Objetivo matemático**: Orquesta un pipeline de RL en dos etapas de grueso a fino bajo un único presupuesto KL acumulado $B_{\text{total}}$:
  1. **Etapa 1 (`CascadeRlStage::OfflinePreference`)**: Invoca `alignment::losses::dpo_loss` mientras contabiliza el gasto KL por paso mediante `kl_divergence`.
  2. **Traspaso explícito de presupuesto KL (`CascadeKlHandoff`)**: Disparado por `CascadeTransitionPolicy::{Either, Both}` sobre `min_offline_steps`, `target_margin`, `max_offline_steps` o el tope KL de la Etapa 1 $B_{\text{total}} \cdot f_{\text{off}}$ (o manualmente mediante `force_transition_to_online`). Transfiere $B_{\text{on}} = \max(0, B_{\text{total}} - \mathrm{KL}_{\text{off}})$ y endurece la penalización inicial de la Etapa 2 $\beta_{\text{on}} = \min\!\bigl(\beta_{\max},\, \beta_{\text{init}} \cdot \frac{B_{\text{on,nom}}}{\max(B_{\text{on}}, 10^{-6})}\bigr)$ siempre que la Etapa 1 exceda su cuota.
  3. **Etapa 2 (`CascadeRlStage::OnlineGrpo`)**: Ejecuta `grpo_loss_masked` (estándar o Dr. GRPO) con endurecimiento dinámico de $\beta_{\text{on}}$ una vez que el presupuesto restante cae por debajo de $0.5 B_{\text{on}}$.
- **Objetos**: `CascadeRlStage`, `CascadeTransitionPolicy`, `CascadeRlConfig`, `CascadeKlHandoff`, `CascadeOfflineStepOutput`, `CascadeOnlineStepOutput`, `CascadeRlTelemetry`, `CascadeRlOrchestrator` (`step_offline_preference`, `force_transition_to_online`, `step_online_grpo`, `telemetry`).
- **Por qué `rl::`**: Gobierna un currículo completo de RL online cuya máquina de estados con presupuesto KL impulsa la Etapa 2 de GRPO online.
- **Exposición FFI**: Orquestador nativo de Rust sobre `synop_rl_dpo_loss` y `synop_rl_grpo_loss_ex` expuestos en FFI.

---

### 7.2 RL de difusión / flujo para imagen y vídeo (2 entrenadores)

#### Entrenador 21 — `FlowGrpoTrainer` y GRPO-Guard (`crates/synop-framework/src/rl/trainers/diffusion/flow_grpo.rs`)
- **Citas bibliográficas**: **Black et al. (UC Berkeley, ICLR 2024)** — *Training Diffusion Models with Reinforcement Learning* (`arXiv:2305.13301`, DDPO); **Liu et al. (NeurIPS 2025)** — *Flow-GRPO: Training Flow Matching Models via Online RL* (`arXiv:2505.05470`); **Xue et al. (2025)** — *DanceGRPO: Unleashing GRPO on Visual Generation* (`arXiv:2505.07818`); **Wang et al. (2025)** — *GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping* (`arXiv:2510.22319`).
- **Objetivo matemático**: Optimiza rollouts `DenoisingTrajectory` 5D `[B, T, C, H, W]` mediante `ddpo_flow_grpo_loss` con refuerzo opcional de pasos tempranos a intermedios en vídeo (`video_early_step_boost`). Cuando `GrpoGuardConfig` está acoplado (`with_grpo_guard`), calcula la varianza de log-razón entre miembros del grupo por grupo y por paso temporal $\sigma_t = \sqrt{\operatorname{Var}_g(\delta_t) + \epsilon_v}$, regula la escala $s_t = \max(1, \sigma_t / \sigma_{\text{target}})$ (o siempre $s_t = \sigma_t / \sigma_{\text{target}}$ cuando `always_normalize = true`), construye razones reguladas $\tilde{r}_i = \operatorname{clip}(\exp(\delta_i / s_t), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$ y aplica el escalado exacto de gradiente por regla de la cadena $-w_t r_i \hat{A}_i / s_t$ para evitar la sobreoptimización implícita de recompensas en pasos de ruido de alta varianza.
- **Objetos**: `GrpoGuardConfig`, `GrpoGuardRatioOutput`, `grpo_guard_regulated_ratio`, `FlowGrpoConfig`, `FlowGrpoTrainer<P: PolicyBackend>`.
- **Por qué `rl::`**: RL online por gradiente de política SDE sobre MDP de eliminación de ruido multipaso.
- **Exposición FFI**: `synop_grpo_guard_regulated_ratio` (`SynopGrpoGuardConfig`, `SynopGrpoGuardResult`), `synop_rl_ddpo_flow_grpo_loss`, `synop_rl_flow_grpo_trainer_{new,step,free}` (`SynopFlowGrpoTrainerHandle`, `SynopRlFlowGrpoConfig`).

#### Entrenador 22 — `VideoGrpoTrainer` (`crates/synop-framework/src/rl/trainers/video/video_grpo.rs`)
- **Citas bibliográficas**: DanceGRPO (`arXiv:2505.07818`), Diffusion Forcing (`arXiv:2407.01392`).
- **Objetivo matemático**: Evalúa fragmentos de `VideoTrajectory` con recompensa moldeada $r_{\text{shaped}} = r_{\text{raw}} - \mathcal{L}_{\text{temp}}(\text{frame\_latents}; w_{\text{smooth}}, w_{\text{flicker}})$ (`video_temporal_consistency_loss`), normaliza ventajas por grupo (`StandardGrpo`/`DrGrpo`/`Rloo`) y actualiza las log-probabilidades por fragmento mediante `ddpo_flow_grpo_loss` con `early_chunk_weight` enfatizando los fragmentos iniciales de composición y movimiento.
- **Objetos**: `VideoGrpoConfig`, `VideoGrpoTrainer<P: PolicyBackend>`.
- **Por qué `rl::`**: RL online relativo a grupos con moldeado espaciotemporal de recompensa sobre trayectorias de generación de vídeo.
- **Exposición FFI**: `synop_rl_video_grpo_trainer_{new,step,free}` (`SynopVideoGrpoTrainerHandle`, `SynopRlVideoGrpoConfig`).

---

### 7.3 RL para modelos de lenguaje de audio (1 entrenador)

#### Entrenador 23 — `AudioLmGrpoTrainer` (`crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`)
- **Citas bibliográficas**: DeepSeekMath (`arXiv:2402.03300`), SpeechAlign (`arXiv:2404.05600`).
- **Objetivo matemático**: Moldea recompensas de voz multieje con penalización de velocidad de habla dúplex $r = r_{\text{raw}} - w_{\text{align}} \mathcal{L}_{\text{align}}(\text{alignment\_spans})$, calcula ventajas grupales y aplica `rvq_multi_codebook_grpo_loss` con `text_weight` diferenciado y `codebook_weights` por libro de códigos. También incluye `negative_wer_reward(reference_words, hypothesis_words)`, que calcula la distancia de edición exacta de Levenshtein a nivel de palabra $-\mathrm{edit\_dist}(R, H) / \max(|R|, 1) \in (-\infty, 0]$ para RLVR verificable en ASR/TTS.
- **Objetos**: `AudioLmGrpoConfig`, `negative_wer_reward`, `AudioLmGrpoTrainer<P: PolicyBackend>`.
- **Por qué `rl::`**: Optimización online de políticas relativa a grupos sobre flujos de acción conjuntos de texto + RVQ multicódigo.
- **Exposición FFI**: `synop_negative_wer_reward`, `synop_rl_rvq_multi_codebook_grpo_loss`, `synop_rl_audio_text_alignment_loss`, `synop_rl_audio_lm_grpo_trainer_{new,step,free}` (`SynopAudioLmGrpoTrainerHandle`, `SynopRlAudioLmGrpoConfig`).

---

### 7.4 RL de control general on-policy y off-policy (3 entrenadores)

#### Entrenador 24 — `EnvPpoTrainer` (`crates/synop-framework/src/rl/trainers/control/env_ppo.rs`)
- **Citas bibliográficas**: PPO (`arXiv:1707.06347`), GAE (`arXiv:1506.02438`).
- **Objetivo matemático**: Recolecta `rollout_steps * num_envs` transiciones de un `VecEnv` vectorizado, realiza *bootstrapping* de valores finales no terminales $V(s_T)$ para ventajas y retornos exactos por entorno mediante `GaeEstimator`, y ejecuta `ppo_epochs` actualizaciones de sustituto recortado + MSE de crítico a través de `ControlActorCritic`.
- **Objetos**: `ActorCriticAction`, `ActorCriticEval`, trait `ControlActorCritic`, `EnvPpoConfig`, `EnvPpoTrainer<A: ControlActorCritic, E: VecEnv>`.
- **Por qué `rl::`**: RL clásico *actor-critic* on-policy en entornos vectorizados.
- **Exposición FFI**: `synop_rl_env_ppo_trainer_{new,step,free}` (`SynopEnvPpoTrainerHandle`, `SynopRlEnvPpoConfig`).

#### Entrenador 25 — `SacTrainer` (`crates/synop-framework/src/rl/trainers/control/sac.rs`)
- **Citas bibliográficas**: **Haarnoja et al. (UC Berkeley, ICML 2018)** — *Soft Actor-Critic* (`arXiv:1801.01290`); **Haarnoja et al. (2018)** — *Soft Actor-Critic Algorithms and Applications* (`arXiv:1812.05905`); **Fujimoto et al. (ICML 2018)** — críticos Q gemelos recortados (`arXiv:1802.09477`); **Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`).
- **Objetivo matemático**: Control continuo off-policy de máxima entropía con críticos objetivo gemelos recortados $y = r + \gamma (1 - d) \bigl(\min(Q_{\bar{1}}, Q_{\bar{2}})(s', a') - \alpha \log \pi(a' \mid s')\bigr)$, `sac_critic_loss` con actualizaciones de prioridad PER, `sac_actor_loss`, actualización dual automática de temperatura sobre $\log \alpha \in [-10, 4]$ (`sac_alpha_loss`) y actualizaciones objetivo de Polyak $\bar{\theta} \leftarrow \tau \theta + (1 - \tau)\bar{\theta}$.
- **Objetos**: `SacActorSample`, trait `SacAgentBackend`, `SacConfig`, `SacTrainer<A: SacAgentBackend, E: Env, B: ReplayBuffer>`.
- **Por qué `rl::`**: Control *actor-critic* off-policy de máxima entropía con memoria de repetición.
- **Exposición FFI**: `synop_rl_sac_{critic,actor,alpha}_loss`, `synop_rl_sac_trainer_{new,step,free}` (`SynopSacTrainerHandle`, `SynopRlSacConfig`).

#### Entrenador 26 — `DqnTrainer` (`crates/synop-framework/src/rl/trainers/control/dqn.rs`)
- **Citas bibliográficas**: **van Hasselt, Guez & Silver (DeepMind, AAAI 2016)** — *Deep Reinforcement Learning with Double Q-learning* (`arXiv:1509.06461`); **Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`).
- **Objetivo matemático**: Exploración $\epsilon$-voraz con recocido lineal y desacoplamiento de objetivo Double-DQN (selección argmax online evaluada por la red objetivo):
  $$y = r + \gamma (1 - d)\, Q_{\text{target}}\!\left(s',\, \arg\max_{a'} Q_{\text{online}}(s', a')\right)$$
  Minimiza `double_dqn_huber_loss` ponderada por IS, actualiza prioridades PER a partir de errores TD y sincroniza los objetivos cada `target_update_every` pasos de gradiente (copia dura con `target_tau == 1.0` o actualización suave de Polyak).
- **Objetos**: Trait `DqnAgentBackend`, `DqnConfig`, `DqnTrainer<A: DqnAgentBackend, E: Env, B: ReplayBuffer>`.
- **Por qué `rl::`**: Control TD discreto basado en valor y off-policy.
- **Exposición FFI**: `synop_rl_double_dqn_huber_loss`, `synop_rl_dqn_trainer_{new,step,free}` (`SynopDqnTrainerHandle`, `SynopRlDqnConfig`).

---

### 7.5 RL multiagente CTDE (1 entrenador)

#### Entrenador 27 — `MappoTrainer` (`crates/synop-framework/src/rl/trainers/multi_agent/mappo.rs`)
- **Cita bibliográfica**: **Yu et al. (Tsinghua / UC Berkeley, NeurIPS 2022)** — *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (`arXiv:2103.01955`).
- **Objetivo matemático**: Implementa entrenamiento centralizado con ejecución descentralizada (CTDE): cada agente $i$ selecciona acciones únicamente a partir de su observación local $o_i$, mientras que su crítico estima $V_i(s_{\text{global}})$ cuando `use_centralized_critic = true` (MAPPO) o $V_i(o_i)$ cuando es `false` (IPPO). Soporta mezcla de recompensas cooperativas o de motivación mixta $r_i^{\text{blend}} = w r_i + (1 - w) r_{\text{team}}$, GAE por agente con *bootstrapping* de valor centralizado, `ppo_clip_loss_masked` y publicación opcional mediante `WeightSyncPort`.
- **Objetos**: `MappoConfig`, `MappoTrainer<A: MultiAgentActorCritic, E: MultiAgentEnv>`.
- **Por qué `rl::`**: RL multiagente *actor-critic* on-policy sobre entornos multiagente simultáneos.
- **Exposición FFI**: Entrenador nativo de Rust en `synop-framework::rl` construido sobre `ppo_clip_loss_masked` y `GaeEstimator` expuestos en FFI.

---

### 7.6 RL basado en modelos de mundo (1 entrenador)

#### Entrenador 28 — `DreamerTrainer` (`crates/synop-framework/src/rl/trainers/world/dreamer.rs`)
- **Citas bibliográficas**: **Hafner et al. (Google DeepMind, 2023 / Nature 2025)** — *Mastering Diverse Domains through World Models* (`arXiv:2301.04104`, DreamerV3); **Sutton (ACM SIGART Bulletin, 1991)** — *Dyna* (`DOI: 10.1145/122344.122377`).
- **Objetivo matemático**: Alterna (1) recolección en el entorno real mediante `WorldModelBackend::act_real`, (2) entrenamiento de dinámica latente + reconstrucción + recompensa + continuación del modelo de mundo sobre lotes de repetición (`WorldModelUpdateStats` con `world_dynamics_kl_loss` de *free-bits*), (3) rollouts de imaginación latente de longitud `imagination_horizon` y (4) actualizaciones *actor-critic* dentro de la imaginación usando `dreamer_lambda_returns` y ventajas $\hat{A}_t = R_t^\lambda - V(z_t)$.
- **Objetos**: `DreamerConfig`, `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`.
- **Por qué `rl::`**: RL basado en modelos que optimiza el comportamiento *actor-critic* dentro de la imaginación de un modelo de mundo latente aprendido.
- **Exposición FFI**: `synop_rl_dreamer_lambda_returns`, `synop_rl_world_dynamics_kl_loss`, `synop_rl_symlog`, `synop_rl_symexp`, `synop_rl_dreamer_trainer_{new,step,free}` (`SynopDreamerTrainerHandle`, `SynopRlDreamerConfig`).

---

### 7.7 RL para robótica y VLA con fragmentos de acción / políticas de flujo (3 entrenadores)

#### Entrenador 29 — `RoboticsChunkPpoTrainer` (`crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`)
- **Citas bibliográficas**: **Zhao et al. (Stanford / UC Berkeley, RSS 2023)** — *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (`arXiv:2304.13705`, ACT Action Chunking); PPO (`arXiv:1707.06347`); Dyna (`DOI: 10.1145/122344.122377`).
- **Objetivo matemático**: Ejecuta rollouts de fragmentos de acción `[horizon * action_dim]` con horizonte deslizante y proyección determinista de seguridad física (`clamp_action_chunk_safe`: impone cotas articulares $[l_d, h_d]$ y límite de tasa de cambio consecutivo $|a_{t,d} - a_{t-1,d}| \le \Delta_{\max}$, reevaluando la log-probabilidad exacta ejecutada cuando hay recorte y moldeando la recompensa $r_{\text{shaped}} = r - c_{\text{safe}} \cdot N_{\text{viol}}$). Ancla las actualizaciones de política a una política de referencia VLA/BC preentrenada mediante `kl_beta`, y mezcla opcionalmente fragmentos sintéticos Dyna / Modelo de Acción del Mundo (`ChunkWorldImaginer`) con GAE segmentado y peso de gradiente $w_{\text{imag}} / (1 + w_{\text{imag}})$.
- **Objetos**: `clamp_action_chunk_safe`, `RoboticsChunkPpoConfig`, `RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`.
- **Por qué `rl::`**: PPO de robótica on-policy con horizonte deslizante, restricciones de seguridad y mezcla de imaginación Dyna.
- **Exposición FFI**: Entrenador nativo de Rust en `synop-framework::rl` construido sobre `ppo_clip_loss_masked` y `GaeEstimator` expuestos en FFI.

#### Entrenador 30 — `ReinFlowTrainer` (`crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`)
- **Cita bibliográfica**: **Zhang et al. (NeurIPS 2025)** — *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* (`arXiv:2505.22094`).
- **Objetivo matemático y gradientes analíticos exactos**:
  Convierte una política ODE determinista de Flow Matching de $K$ pasos en una SDE gaussiana en tiempo discreto inyectando ruido de paso aprendible $\sigma_{k,d} = \exp(\log \sigma_{k,d})$ (acotado a `min_log_sigma..=max_log_sigma`):
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \left[-\frac{1}{2}\sum_{d=0}^{D-1} \left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right)\right]$$
  $$H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1} \left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right), \qquad \mathcal{L} = -\min(r\hat{A}, \tilde{r}\hat{A}) - c_{\text{ent}} H(\pi_\theta) + \beta_{\text{kl}} \widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
  Calcula gradientes analíticos exactos tanto respecto a las medias del flujo como respecto al ruido de exploración:
  $$\frac{\partial \mathcal{L}}{\partial \mu_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta} \cdot \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \mathcal{L}}{\partial \log \sigma_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta}\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1\right) - c_{\text{ent}}$$
- **Objetos**: `ReinFlowConfig`, `ReinFlowStepOutput`, `ReinFlowTrajectoryInput<'a>`, `ReinFlowGroupReport`, `reinflow_gaussian_log_prob`, `reinflow_step_loss`, `ReinFlowTrainer` (`step_trajectory` para PPO, `step_group` para GRPO / Dr. GRPO relativo a grupos).
- **Por qué `rl::`**: RL online por gradiente de política SDE que ajusta directamente políticas multipaso de Flow Matching para robótica/VLA.
- **Exposición FFI**: `synop_reinflow_step_loss` (`SynopReinFlowConfig`, `SynopReinFlowResult`).

#### Entrenador 31 — `FlowQlearningTrainer` (`crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`)
- **Citas bibliográficas**: **Park, Li & Levine (UC Berkeley, ICML 2025)** — *Flow Q-Learning* (`arXiv:2502.02538`, FQL); **Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`).
- **Objetivo matemático (actualización de 3 términos sin BPTT)**:
  Elimina la retropropagación inestable a través de ODE de flujo multipaso mediante tres términos simultáneos:
  1. **Pérdida Flow BC multipaso** (usando `flow_bc_interpolant` $a_t = (1-t)a_0 + t a_1$): $\mathcal{L}_{\text{bc}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2$, gradiente $\frac{2 w_{\text{bc}}}{D}(v_\theta - (a_1 - a_0))$.
  2. **Pérdida del crítico TD de Bellman**: $y = r + \gamma(1-d)Q_{\bar{\psi}}(s', a')$, $\mathcal{L}_q = (Q_\psi - y)^2$, gradiente $2 w_q (Q_\psi - y)$.
  3. **Pérdida del actor destilado de un paso (cero retropropagación por la ODE)**:
     $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{\text{1step}}) + \frac{\alpha_{\text{distill}}}{D}\|a_{\text{1step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2, \qquad \frac{\partial \mathcal{L}_{\text{tot}}}{\partial a_{\text{1step}, i}} = w_a\!\left(-\frac{\partial Q_\psi}{\partial a_i} + \frac{2\alpha_{\text{distill}}}{D}(a_{\text{1step}, i} - a_{\text{flow}, i})\right)$$
- **Objetos**: `FlowQlearningConfig`, `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `flow_bc_interpolant`, `fql_step`, `FlowQlearningTrainer` (`step_fql`, `step_fql_batch`).
- **Por qué `rl::`**: *Actor-critic* de Q-learning off-policy / offline-a-online que optimiza políticas de flujo expresivas mediante respaldos de Bellman.
- **Exposición FFI**: `synop_fql_step` (`SynopFqlConfig`, `SynopFqlResult`).

---

## 8. Decisiones calibradas del Sistema 1 (`synop-serve::exec::decision`) y RLCD de Capa 6 (`synop-framework::rl::calibrated_decision`)

**Artículos verificados**:
- **Gneiting & Raftery (Journal of the American Statistical Association, 2007)** — *Strictly Proper Scoring Rules, Prediction, and Estimation* (`DOI: 10.1198/016214506000001437`)
- **Guo, Pleiss, Sun & Weinberger (Cornell, ICML 2017)** — *On Calibration of Modern Neural Networks* (`arXiv:1706.04599`)
- **Geifman & El-Yaniv (Technion, NeurIPS 2017)** — *Selective Classification for Deep Neural Networks* (`arXiv:1705.08500`)

### 8.1 Runtime de inferencia pura de Capa 5 (`crates/synop-serve/src/exec/decision.rs`)

La Capa 5 elimina el coste de verbalización autorregresiva compilando conjuntos acotados de candidatos en un trie libre de prefijos, puntuando candidatos en $O(1)$ con cero pasos extra de decodificación (ruta rápida de un solo token) o una vez por arista de prefijo compartido (ruta multitoken), calibrando probabilidades mediante escalado de temperatura con Newton-Raphson amortiguado e imponiendo compuertas de abstención por clasificación selectiva antes de invocar la deliberación del Sistema 2. La Capa 5 importa cero módulos de la Capa 6.

| Objeto Rust | Mecanismo matemático / algorítmico | Rol y exposición FFI |
| :--- | :--- | :--- |
| `TrieNode`, `CandidateScoreVector`, `CandidateSuffixTrie` | Trie libre de prefijos asignado en arena (`nodes[0]` = raíz, el índice del padre es siempre `<` al del hijo). `from_candidates` rechaza solapamientos; `from_candidates_with_eos` añade `eos_token_id` a los prefijos estrictos en $O(\sum_k |c_k|)$. La ruta rápida de un solo token (`score_single_token_logits`) calcula en `f64` exacto $\ell_k = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$; la ruta multitoken (`score_trie_log_probs`) consulta `node_log_probs(parent, tok)` como máximo una vez por arista del trie y suma $\ell_k = \sum_{e \in \text{path}(k)} \log P(e)$. Devuelve `probabilities`, `confidence` ($\max_k p_k$), `margin` ($p_{(1)} - p_{(2)}$), `entropy` ($-\sum_k p_k \ln p_k$) y `normalized_entropy` ($H / \ln K \in [0, 1]$). | Puntuación exacta de candidatos sin coste de verbalización. FFI: `synop_serve_score_decision_candidates`. |
| `DecisionPrimitive`, `BinaryDecision`, `ChoiceDecision`, `OrdinalScoreDecision`, `DecisionOutput`, `evaluate_from_candidate_log_scores` | Esquemas fuertemente tipados: `Binary` (`verdict = p_pos >= p_neg`), `Choice` ($K \ge 2$) y `OrdinalScore` ($K \ge 2$ niveles finitos de rúbrica $\ell_k$ que calculan exactamente $\mathbb{E}[L] = \sum_k \ell_k p_k$, $\operatorname{Var}(L) = \sum_k p_k(\ell_k - \mathbb{E}[L])^2$, $\sigma_L = \sqrt{\operatorname{Var}(L)}$). | Veredictos de decisión tipados y estadísticas de incertidumbre. FFI: `synop_serve_score_decision_candidates` (`SynopServeDecisionSummary`). |
| `CalibrationMetrics` y `compute_calibration_metrics` | Contenedores de histograma de confianza de igual anchura $B_b = [b/M, (b+1)/M)$ (Guo et al., 2017): $\mathrm{ECE} = \sum_b \frac{|B_b|}{N}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$, $\mathrm{MCE} = \max_{b:|B_b|>0}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$, $\mathrm{Brier} = \frac{1}{N}\sum_{i,k}(p_{i,k} - \mathbf{1}[k=y_i])^2$ multiclase y $\mathrm{NLL}$. | Diagnósticos de calibración sobre datos de validación. FFI: `synop_serve_compute_calibration_metrics` (`SynopServeCalibrationMetrics`). |
| `TemperatureScaler` (`new`, `fit_from_logits`, `apply`, `apply_batch`) | Optimiza $T = e^u$ ($\beta = e^{-u}$, $u \in [-10, 10]$) minimizando la NLL del lote mediante Newton-Raphson amortiguado con derivadas analíticas exactas: $g(u) = \frac{1}{N}\sum_i \beta(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i])$, curvatura de Fisher $F(u) = \frac{\beta^2}{N}\sum_i \operatorname{Var}_{p_i}(Z_i)$, hessiano exacto $H(u) = F(u) - g(u)$, salvaguarda definida positiva ($\kappa = H$ si $H > 10^{-8}$, en caso contrario $\max(F, 10^{-6})$), recorte de paso $[-4, 4]$ y búsqueda lineal retrospectiva de Armijo ($c_1 = 10^{-4}$). | Calibración post-hoc que preserva la exactitud argmax (Guo et al., 2017). FFI: `synop_serve_fit_temperature_newton`. |
| `EscalationReason`, `EscalationDecision`, `EscalationPolicy` | Compuerta de abstención por clasificación selectiva (Geifman & El-Yaniv, 2017) que comprueba 4 cotas ortogonales: `min_confidence` (`0.70`), `min_margin` (`0.15`), `max_normalized_entropy` (`0.65`) y opcionalmente `max_ordinal_std`. Emite `FastAccept` si y solo si no se incumple ninguna cota; en caso contrario, `EscalateSystem2 { reasons }`. | Política de enrutamiento Sistema 1 $\to$ Sistema 2. FFI: `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`, `SYNOP_SERVE_ESCALATE_*`). |
| `DecisionGateTelemetry`, `DecisionGateTelemetrySnapshot`, `DecisionEvalReport`, `DecisionRuntime` | Contadores de auditoría `AtomicU64` sin bloqueos (`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`) compuestos con `TemperatureScaler` y `EscalationPolicy` detrás de `evaluate_single_token`, `evaluate_trie` y `evaluate_log_scores`. | Auditoría/telemetría en producción y fachada unificada de decisión en la Capa 5. |

### 8.2 Puntuación propia RLCD y retropropagación factorizada en árbol de Capa 6 (`crates/synop-framework/src/rl/calibrated_decision.rs`)

Mientras que el escalado de temperatura post-hoc ajusta únicamente un único escalar $T$, **RLCD (Reinforcement Learning for Calibrated Decisions)** entrena los pesos de la política directamente bajo reglas de puntuación estrictamente propias (Gneiting & Raftery, 2007) de modo que la pérdida esperada se minimice de forma única si y solo si las probabilidades predichas $p_\theta = \operatorname{softmax}(s/\tau)$ coinciden con la distribución condicional verdadera de resultados $q^*$:

1. **`ProperScoringRule` (`LogScore`, `BrierScore`, `SphericalScore`, `CalibratedHybrid`)**:
   Sobre logits escalados $u = s / \tau$, probabilidades $p = \operatorname{softmax}(u)$ y objetivo duro o suave en el símplex $q \in \Delta^{K-1}$ (`DecisionTarget::{Hard, Soft}`):
   - **`LogScore`**: $\mathcal{L}_{\log} = -\sum_k q_k \log p_k$, gradiente analítico $\frac{\partial \mathcal{L}}{\partial u_i} = p_i - q_i$.
   - **`BrierScore`**: $\mathcal{L}_{\text{Brier}} = \sum_k (p_k - q_k)^2$, gradiente exacto por el jacobiano de softmax $\frac{\partial \mathcal{L}}{\partial u_i} = p_i \bigl(2(p_i - q_i) - \sum_j 2 p_j (p_j - q_j)\bigr)$.
   - **`SphericalScore`**: $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$, gradiente exacto mediante $\frac{\partial \mathcal{L}}{\partial p_i} = -\frac{q_i - \alpha (p_i / \|p\|_2)}{\|p\|_2}$ ($\alpha = \langle q, p\rangle / \|p\|_2$) compuesto con el jacobiano de softmax.
   - **`CalibratedHybrid`**: Combinación ponderada no negativa de las tres reglas propias más la pérdida de margen *listwise* suave $C^\infty$ (`TreeListwiseMarginLoss`).
2. **`TreeListwiseMarginLoss`**:
   Define el máximo suave de logit competidor $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$ y evalúa $\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}(m + M_{-y} - u_y)$ (y margen esperado $\sum_y q_y \mathcal{L}_{\text{margin}}(u, y)$ para objetivos suaves), produciendo gradientes exactos $-\sigma(\text{viol})$ sobre el objetivo $y$ y $+\sigma(\text{viol}) \operatorname{softmax}_{k \neq y}(u_k)$ sobre los competidores.
3. **Anclaje KL a referencia congelada (`CalibratedDecisionObjective`)**:
   Añade $\beta_{\text{kl}}\,\mathrm{KL}(p_\theta \,\|\, p_{\text{ref}})$ donde $p_{\text{ref}} = \operatorname{softmax}(r / \tau)$ (idénticamente `0.0` siempre que $s = r + c \mathbf{1}$), con gradiente exacto $\beta_{\text{kl}} p_i \bigl((\log p_i - \log p_{\text{ref}, i}) - \mathrm{KL}\bigr) / \tau$.
4. **Retropropagación por arista de trie factorizada en árbol (`calibrated_decision_loss`, `tree_factorized_calibrated_loss`, `tree_factorized_calibrated_soft_loss`, `tree_path_calibrated_step`, `CalibratedDecisionLossOutput`, `CalibratedDecisionStepOutput`)**:
   Dado que las log-puntuaciones de ruta de cada candidato son aditivas ($s_k = \sum_{e \in \text{path}(k)} z_e$), `tree_path_calibrated_step` retropropaga gradientes exactos por arista $g_e = \sum_{k:\, e \in \text{path}(k)} \frac{\partial \mathcal{L}}{\partial s_k}$. Por la invariancia ante desplazamientos de softmax ($\sum_k \frac{\partial \mathcal{L}}{\partial s_k} = 0$), **toda arista compartida del prefijo raíz recibe automáticamente gradiente exacto `0.0`**.
5. **Recompensas RLCD online acotadas estrictamente propias y evaluación de calibración por lotes (`rlcd_reward_from_outcome`, `evaluate_calibrated_batch`, `evaluate_calibrated_soft_batch`, `BatchCalibrationStats`)**:
   Mapea probabilidades categóricas $p$ y el resultado observado $y$ a recompensas estrictamente propias acotadas en $[0, 1]$ (`LogScore`: $1 + \frac{\ln\max(p_y, 10^{-12})}{-\ln(10^{-12})}$; `BrierScore`: $1 - \frac{1}{2}\|p - e_y\|_2^2$; `SphericalScore`: $p_y / \|p\|_2$; `CalibratedHybrid`: combinación convexa únicamente de los términos propios, omitiendo explícitamente el término de margen para preservar la propiedad estricta).
6. **Exposición FFI (`crates/synop-ffi/src/rl/calibrated_masked.rs`)**: `synop_rl_calibrated_decision_loss` (`SynopRlCalibratedLossResult`, `SYNOP_RL_SCORING_*`), `synop_rl_rlcd_reward`.

---

## 9. Matriz maestra de referencia de los 31 entrenadores y bibliografía verificada

### 9.1 Los 31 entrenadores activos — Taxonomía, artículos y matriz de paridad FFI

| # | Entrenador activo | Módulo | Archivo fuente | Artículo(s) principal(es) | Exposición FFI (`synop-ffi`) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `SftTrainer` | `supervised::` | `supervised/sft.rs` | Ouyang et al. (2022) | Manejador RAII (`synop_rl_sft_trainer_*`) + `synop_rl_sft_masked_ce_loss` |
| 2 | `DpoTrainer` | `alignment::` | `alignment/dpo.rs` | Rafailov (2023); Azar (2024); Mitchell (2023); Meng (2024); Hong (2024); Ethayarajh (2024) | Manejador RAII (`synop_rl_dpo_trainer_{new,step,kto_step,free}`) + pérdidas `dpo/kto/orpo` |
| 3 | `RewardTrainer` | `alignment::` | `alignment/reward.rs` | Bradley & Terry (1952); Ouyang et al. (2022) | Manejador RAII (`synop_rl_reward_trainer_*`) + `synop_rl_bradley_terry_reward_loss` |
| 4 | `DiffusionDpoTrainer` | `alignment::` | `alignment/diffusion_dpo.rs` | Wallace et al. (CVPR 2024) | Manejador RAII (`synop_rl_diffusion_dpo_trainer_*`) + `synop_rl_diffusion_dpo_loss` |
| 5 | `AudioLmDpoTrainer` | `alignment::` | `alignment/audio_dpo.rs` | Zhang et al. (NeurIPS 2024, SpeechAlign) | Manejador RAII (`synop_rl_audio_lm_dpo_trainer_*`) |
| 6 | `OpdTrainer` | `distill::` | `distill/opd.rs` | Agarwal (2024, GKD); Gu (2024, MiniLLM); Ko (2024, DistiLLM) | Manejador RAII (`synop_rl_opd_trainer_*`) + `opd_divergence_loss(_ex)` + `opd_hybrid_advantage` |
| 7 | `DepthDistillationTrainer` | `distill::` | `distill/depth_distillation.rs` | Hinton (2015); Elhoushi (2024, LayerSkip); Geiping (2025); Leviathan (2023) | Kernel C99 sin estado (`synop_distill_depth_step`) |
| 8 | `DmdTrainer` | `distill::` | `distill/dmd.rs` | Yin et al. (CVPR 2024, DMD; NeurIPS 2024, DMD2) | Manejador RAII (`synop_rl_dmd_trainer_*`) + 5 kernels de pérdida DMD/DMD2 |
| 9 | `ScmTrainer` | `distill::` | `distill/scm.rs` | Lu & Song (ICLR 2025, sCM / TrigFlow) | Manejador RAII (`synop_rl_scm_trainer_*`) + `synop_rl_scm_consistency_loss` |
| 10 | `MeanFlowTrainer` | `distill::` | `distill/mean_flow.rs` | Geng et al. (NeurIPS 2025, MeanFlow) | Kernel C99 sin estado (`synop_mean_flow_step`) |
| 11 | `ShortcutScfmTrainer` | `distill::` | `distill/shortcut_scfm.rs` | Frans et al. (ICLR 2025, Shortcut); Yang et al. (2024, CFM) | Kernel C99 sin estado (`synop_shortcut_scfm_step`) |
| 12 | `AudioLmOpdTrainer` | `distill::` | `distill/audio_opd.rs` | Agarwal et al. (2024); Gu et al. (2024) | Manejador RAII (`synop_rl_audio_lm_opd_trainer_*`) |
| 13 | `OfflineStreamingConsistencyTrainer` | `distill::` | `distill/asr_consistency.rs` | Yu et al. (ICLR 2021, Dual-mode ASR) | Nativo de Rust (`synop-framework::distill`) |
| 14 | `SelfForcingVideoTrainer` | `distill::` | `distill/self_forcing.rs` | Huang et al. (NeurIPS 2025, Self Forcing); Chen et al. (2024) | Manejador RAII (`synop_rl_self_forcing_video_trainer_*`) |
| 15 | `CausVidWorldDistillTrainer` | `distill::` | `distill/causvid.rs` | Yin et al. (CVPR 2025, CausVid); Huang et al. (2025, Vid2World) | Nativo de Rust (`synop-framework::distill`) |
| 16 | `ReflTrainer` | `distill::` | `distill/refl.rs` | Xu et al. (2023, ReFL); Clark et al. (2024, DRaFT) | Manejador RAII (`synop_rl_refl_trainer_*`) + `synop_rl_refl_direct_reward_loss` |
| 17 | `PpoTrainer` | `rl::` | `rl/trainers/llm/ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO); Ouyang (2022) | Manejador RAII (`synop_rl_ppo_trainer_*`) + `synop_rl_ppo_clip_loss` |
| 18 | `GrpoTrainer` | `rl::` | `rl/trainers/llm/grpo.rs` | Shao (2024); DeepSeek-R1 (2025); Liu (2025); Yu (2025); MiniMax (2025); Zheng (2025); Ahmadian (2024) | Manejador RAII (`synop_rl_grpo_trainer_*`) + kernels `grpo/cispo/gspo` |
| 19 | `AgenticGrpoTrainer` | `rl::` | `rl/trainers/llm/agentic_grpo.rs` | Jin (2025, Search-R1); Feng (2025, ReTool); Yu (2025); MiniMax (2025); Zheng (2025) | Nativo de Rust sobre kernels enmascarados FFI (`ppo/cispo/gspo_loss_masked`) |
| 20 | `CascadeRlOrchestrator` | `rl::` | `rl/trainers/llm/cascade_rl.rs` | Wang et al. (2025, InternVL3.5 Cascade RL) | Nativo de Rust sobre `dpo_loss` + `grpo_loss_ex` en FFI |
| 21 | `FlowGrpoTrainer` | `rl::` | `rl/trainers/diffusion/flow_grpo.rs` | Black (2024, DDPO); Liu (2025, Flow-GRPO); Xue (2025, DanceGRPO); Wang (2025, GRPO-Guard) | Manejador RAII (`synop_rl_flow_grpo_trainer_*`) + `synop_grpo_guard_regulated_ratio` |
| 22 | `VideoGrpoTrainer` | `rl::` | `rl/trainers/video/video_grpo.rs` | Xue et al. (2025, DanceGRPO); Chen et al. (2024) | Manejador RAII (`synop_rl_video_grpo_trainer_*`) |
| 23 | `AudioLmGrpoTrainer` | `rl::` | `rl/trainers/audio_lm/audio_grpo.rs` | Shao et al. (2024); Zhang et al. (2024) | Manejador RAII (`synop_rl_audio_lm_grpo_trainer_*`) + `synop_negative_wer_reward` |
| 24 | `EnvPpoTrainer` | `rl::` | `rl/trainers/control/env_ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO) | Manejador RAII (`synop_rl_env_ppo_trainer_*`) |
| 25 | `SacTrainer` | `rl::` | `rl/trainers/control/sac.rs` | Haarnoja et al. (ICML 2018; 2018 auto-alpha); Fujimoto (2018); Schaul (2016) | Manejador RAII (`synop_rl_sac_trainer_*`) + `sac_{critic,actor,alpha}_loss` |
| 26 | `DqnTrainer` | `rl::` | `rl/trainers/control/dqn.rs` | van Hasselt et al. (AAAI 2016); Schaul et al. (ICLR 2016) | Manejador RAII (`synop_rl_dqn_trainer_*`) + `synop_rl_double_dqn_huber_loss` |
| 27 | `MappoTrainer` | `rl::` | `rl/trainers/multi_agent/mappo.rs` | Yu et al. (NeurIPS 2022, MAPPO) | Nativo de Rust sobre `ppo_clip_loss_masked` + `gae_advantages` en FFI |
| 28 | `DreamerTrainer` | `rl::` | `rl/trainers/world/dreamer.rs` | Hafner et al. (2023/2025, DreamerV3); Sutton (1991, Dyna) | Manejador RAII (`synop_rl_dreamer_trainer_*`) + `dreamer_lambda_returns` + `world_dynamics_kl_loss` |
| 29 | `RoboticsChunkPpoTrainer` | `rl::` | `rl/trainers/robotics/chunk_ppo.rs` | Zhao et al. (RSS 2023, ACT); Schulman (2017); Sutton (1991) | Nativo de Rust sobre `ppo_clip_loss_masked` + `gae_advantages` en FFI |
| 30 | `ReinFlowTrainer` | `rl::` | `rl/trainers/robotics/reinflow.rs` | Zhang et al. (NeurIPS 2025, ReinFlow) | Kernel C99 sin estado (`synop_reinflow_step_loss`) |
| 31 | `FlowQlearningTrainer` | `rl::` | `rl/trainers/robotics/flow_qlearning.rs` | Park, Li & Levine (ICML 2025, FQL); Liu et al. (2023) | Kernel C99 sin estado (`synop_fql_step`) |

### 9.2 Bibliografía completa de investigación verificada (66 referencias primarias)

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
