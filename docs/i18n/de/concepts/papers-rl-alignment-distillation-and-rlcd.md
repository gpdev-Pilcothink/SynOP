# Forschungspapier-zu-Implementierung-Enzyklopädie — Band 5: Universelles RL (alle 31 Live-Trainer), Präferenz-Alignment, Wissens-/Tiefendestillation & kalibrierte System-1-Entscheidungen (RLCD)

:::tldr
- **Strikte 4-Wege-Schicht-6-Taxonomie (`synop-framework`)** | Alle **31 Live-Trainer** sind ohne jede Überschneidung in vier wechselseitig exklusive Module partitioniert: `supervised::` (**1** Trainer), `alignment::` (**4** Trainer), `distill::` (**11** Trainer) und `rl::` (**15** Trainer), getragen von den gemeinsamen Primitiven `rl::space`, `rl::spi`, `rl::advantage`, `rl::losses` und `runtime::`.
- **Geschlossener Regelkreis kalibrierter System-1-Entscheidungen (`synop-serve` + `synop-framework`)** | Schicht 5 (`exec::decision`) führt präfixfreies `CandidateSuffixTrie`-Scoring mit null Zusatzschritten, Kalibrierung über den gedämpften Newton-Raphson-`TemperatureScaler` sowie `EscalationPolicy`-Gating völlig ohne Trainingsimporte aus; Schicht 6 (`rl::calibrated_decision`) trainiert Entscheidungs-Policies direkt mittels streng eigentlicher Bewertungsregeln, glatter Listwise-Margins, eingefrorener Referenz-KL-Verankerung und exakter Trie-Kanten-Backpropagation.
- **Fundierte Verifikation** | Jeder Trainer, Advantage-Schätzer, Loss-Kernel, jedes SPI-Trait, jede Runtime-Gewichtssynchronisations-Brücke, jedes Schicht-5-Entscheidungsprimitiv und jedes C99-FFI-Symbol (`crates/synop-ffi/src/{rl,rl_trainers,serve/decision}`) ist 1-zu-1 auf seine verifizierte Primärforschungsliteratur (**66 verifizierte Referenzen**) abgebildet.
:::

---

## 1. Strikte 4-Wege-Schicht-6-Taxonomie & Architektur kalibrierter System-1-Entscheidungen

Post-Training-Pipelines vermengen häufig vier mathematisch eigenständige Lernparadigmen unter einem einzigen undifferenzierten „RL“-Namensraum: Maximum-Likelihood-Imitation (`SFT`), statische Offline-Präferenzoptimierung (`DPO`/`IPO`/`SimPO`/`ORPO`/`KTO`/`RM`), Teacher-/Geschwindigkeits-/Direkt-Reward-Abgleich (`OPD`/`Depth`/`DMD`/`sCM`/`MeanFlow`/`Shortcut`/`Self-Forcing`/`CausVid`/`ReFL`) sowie echtes umgebungs- bzw. rollout-interaktives Reinforcement Learning (`PPO`/`GRPO`/`Agentic`/`Cascade`/`Flow-GRPO`/`Video-GRPO`/`AudioLM-GRPO`/`DQN`/`SAC`/`MAPPO`/`Dreamer`/`Robotics-Chunk-PPO`/`ReinFlow`/`FQL`).

`synop-framework` erzwingt eine strikte 4-Wege-Modulgrenze zur Kompilierzeit (`#![forbid(unsafe_code)]`) neben einer vollständig entkoppelten Schicht-5-Inferenzlaufzeit (`synop-serve::exec::decision`), die keinerlei Schicht-6-Trainingscode importiert:

```mermaid
flowchart TD
    FOUND["Schicht-6-Grundlagen: rl::space (Payloads) | rl::spi (Traits & Replay) | runtime:: (Reshard, HotSwap, LoRA-Disable Ref, UnifiedHub)"]

    SUP["supervised:: (1 Live-Trainer) | Reines MLE Completion-Masked CE: SftTrainer"]
    ALIGN["alignment:: (4 Live-Trainer) | Statische Offline-Präferenzen & RM: DpoTrainer | RewardTrainer | DiffusionDpoTrainer | AudioLmDpoTrainer"]
    DIST["distill:: (11 Live-Trainer) | Verteilungs-, Geschwindigkeits-, Tiefen- & Direkt-Reward-Abgleich: OpdTrainer | DepthDistillationTrainer | DmdTrainer | ScmTrainer | MeanFlowTrainer | ShortcutScfmTrainer | AudioLmOpdTrainer | OfflineStreamingConsistencyTrainer | SelfForcingVideoTrainer | CausVidWorldDistillTrainer | ReflTrainer"]
    RL["rl:: (15 Live-Trainer) | Reines RL (PG, Cascade, Off-Policy, MARL, Weltmodelle, Diffusion/Audio/Robotik): PpoTrainer | GrpoTrainer | AgenticGrpoTrainer | CascadeRlOrchestrator | FlowGrpoTrainer | VideoGrpoTrainer | AudioLmGrpoTrainer | EnvPpoTrainer | SacTrainer | DqnTrainer | MappoTrainer | DreamerTrainer | RoboticsChunkPpoTrainer | ReinFlowTrainer | FlowQlearningTrainer"]

    FOUND --> SUP
    FOUND --> ALIGN
    FOUND --> DIST
    FOUND --> RL

    TRIE["Schicht 5: CandidateSuffixTrie (Präfixfreier Arena-Trie)"]
    PRIM["Schicht 5: DecisionPrimitive (Binary | Choice | OrdinalScore)"]
    TEMP["Schicht 5: TemperatureScaler (Newton-Raphson auf u = ln T) & CalibrationMetrics"]
    GATE["Schicht 5: EscalationPolicy & DecisionGateTelemetry (Atomares Audit)"]
    S1["FastAccept (System-1-Urteil ohne Zusatzschritt)"]
    S2["EscalateSystem2 (Volle Deliberation / CoT)"]
    RLCD["Schicht 6: rl::calibrated_decision (RLCD Eigentliche Bewertung + Trie-Backprop)"]
    SYNC["runtime::HotSwapWeightSync & UnifiedHubWeightSync (Atomarer Cutover)"]

    TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"Alle Schranken erfüllt"| S1
    GATE -->|"Eine Schranke verletzt"| S2
    S1 -->|"Protokollierte Ergebnisse & Verifier-Feedback"| RLCD
    S2 -->|"Ground-Truth- / Soft-Teacher-Ziele"| RLCD
    RLCD -->|"Kalibriertes Policy-Update"| SYNC
    RL -->|"Online-Policy-Update"| SYNC
    SYNC -->|"Aktualisierte WeightBank / AdapterSlot"| TRIE
```

### Warum die vier Module wechselseitig exklusiv sind

| Schicht-6-Modul | Anzahl Live-Trainer | Lernsignal & stochastische Struktur | Explizite Grenzregel |
| :--- | :---: | :--- | :--- |
| **`supervised::`** | **1** | Ground-Truth-Zieltokensequenzen; reine Completion-maskierte Maximum-Likelihood-Schätzung (MLE). | Keine Rewards, keine Präferenzpaare, keine Teacher-Verteilungen, keine Importance-Ratios. |
| **`alignment::`** | **4** | Statische Offline-Präferenzpaare $(y_w \succ y_l)$ oder ungepaarte binäre Erwünschtheits-Flags $(y, \pm)$ sowie paarweise Reward-Modelle. | Implizite Rewards in geschlossener Form oder Bradley-Terry-Likelihoods; keine Online-Rollout-Exploration und kein TD-Value-Bootstrapping. |
| **`distill::`** | **11** | Dichte Teacher-Logits/Log-Wahrscheinlichkeiten, Score-Critic-Vektorfelder, ODE-Geschwindigkeits-Selbstkonsistenz oder direkt differenzierte Reward-Funktionen. | Minimiert explizite Divergenz- oder Geschwindigkeits-/Reward-Zielfunktionen direkt über analytische Gradienten; keine REINFORCE-/PPO-Likelihood-Ratio-Schätzung und keine MDP-Value-Critics. |
| **`rl::`** | **15** | Skalare Rewards aus Verifiern, Reward-Modellen oder interaktiven Umgebungen; Policy-Gradient-Importance-Ratios, Gruppen-Baselines, Bellman-TD-Backups oder latente Weltmodell-Imagination. | Ausschließlich reines Reinforcement Learning (einschließlich `CascadeRlOrchestrator`, dessen Stufe 1 `alignment::losses::dpo_loss` ausschließlich als KL-budgetierten Warmstart-Übergang in Online-GRPO der Stufe 2 aufruft). |

---

## 2. Universelle Räume, Payloads, SPIs & gemeinsame Runtime-Infrastruktur

### 2.1 Domänenpolymorphe Räume & Payloads (`crates/synop-framework/src/rl/space.rs`)

Statt Trainer-Infrastruktur für jede Modalität zu duplizieren, definiert `synop_framework::rl::space` eine einzige stark typisierte Payload-Hierarchie für Text-LLMs, Multi-Turn-Tool-Agenten, 5D-Bild-/Video-Latents, Multi-Codebook-RVQ-Sprach-LMs, klassische Regelung, CTDE-Multi-Agenten-Regelung, Robotik-Aktions-Chunks und latente Weltmodelle:

| Rust-Objekt | Rolle & Domänensemantik | Zentrale Felder / Hilfsmethoden |
| :--- | :--- | :--- |
| `ActionSpace` | Einheitlicher validierter Aktionsraum-Deskriptor über diskrete, kontinuierliche, Token- und Latent-Domänen hinweg. | `Discrete(usize)`, `Box { low, high }`, `TokenSequence { vocab_size, max_len }`, `LatentTensor { shape: [usize; 5] }`; `validate()`, `dim()`. |
| `ObservationSpace` | Einheitlicher Beobachtungsraum-Deskriptor mit Unterstützung für Vektor-, Bild-, Video-, Token- und multimodale Dict-Eingaben. | `Vector(usize)`, `Image([C, H, W])`, `Video([T, C, H, W])`, `Tokens { max_len }`, `Hybrid(Vec<String>)`; `flat_dim()`. |
| `Action` | Konkret gesampelte Policy-Aktion, die an `Env` / `VecEnv` / `MultiAgentEnv` übergeben wird. | `Discrete(usize)`, `Continuous(Vec<f32>)`, `Tokens(Vec<u32>)`; typisierte Zugriffe `as_discrete`, `as_continuous`, `as_tokens`. |
| `RolloutPrompt` | Konditionierungseingabe für `RolloutBackend::generate`. | `prompt_id`, `text`, `token_ids`, `conditioning` (z. B. CLIP-/T5-/UMT5-Embeddings), `ground_truth` (für RLVR-Verifier), `metadata`; `from_tokens`, `from_conditioning`. |
| `TokenRollout` | Single-Turn-LLM- / multimodale Token-Trajektorie für PPO, GRPO, DPO, OPD, SFT und RM. | `prompt_ids`, `response_ids`, `old_log_probs`, `ref_log_probs`, `values`, `finish_reason`. |
| `AgenticTrajectory` | Multi-Turn-Tool-Use- und Multi-Agenten-Rollengraph-Trajektorie mit expliziter Loss-Maskierung und Staleness-Tracking. | `loss_mask: Vec<u8>` (`1` = trainierbares Agenten-Token, `0` = maskierte `<tool_response>`), `turn_boundaries`, `turn_rewards`, `agent_roles`, `policy_generation`; `active_token_count()`, `masked_token_count()`, `turn_spans()`, `num_turns()`. |
| `DenoisingTrajectory` | 5D-`[B, T, C, H, W]`-Bild- (`T = 1`) oder Video- (`T > 1`) Diffusions-/Flow-Trajektorie. | `latent_shape`, `timesteps`, `step_log_probs`, `step_ref_log_probs`, `step_weights`, `pred_velocity_or_eps`, `ref_velocity_or_eps`, `target_velocity_or_eps`, `final_sample`, `prompt_embedding`; `is_video()`, `num_frames()`, `num_steps()`. |
| `VideoTrajectory` | Videonative Diffusion-Forcing- / kausale Chunk-Trajektorie mit Frame-individuellen Zeitschritten und Latent-Flacker-Telemetrie. | `latent_shape`, `per_frame_timesteps`, `chunk_boundaries`, `chunk_log_probs`, `chunk_ref_log_probs`, `frame_latents: Vec<Vec<f32>>`, `motion_magnitudes`, `conditioning`, `fps`; `num_frames()`, `num_chunks()`. |
| `AlignmentSpan` | Zeitliches Duplex-Text-zu-Audio-Alignment-Intervall `[text_start, text_end) <-> [audio_frame_start, audio_frame_end)`. | Copy-Struct, verwendet von `audio_text_alignment_loss` und `AudioLmGrpoTrainer`. |
| `AudioLmRollout` | Gemeinsame Text- + mehrschichtige RVQ-Sprachcodec-Trajektorie (`codebook 0` semantisch, `1..Q-1` feinakustisch). | `text_ids`, `text_old_log_probs`, `text_ref_log_probs`, `codebook_tokens`, `codebook_old_log_probs`, `codebook_ref_log_probs`, `alignment_spans`, `sample_rate_hz`, `frame_rate_hz`, `transcript`, `speaker_embedding`; `flatten_old_log_probs()`, `flatten_ref_log_probs()`, `duration_sec()`. |
| `EnvTransition` | Standard-Einzelagenten-MDP-Übergang $(s, a, r, s', \text{term}, \text{trunc}, \log \pi, V)$. | `done() -> self.terminated \|\| self.truncated`. |
| `MultiAgentStep` / `MultiAgentTransition` | Synchroner CTDE-Multi-Agenten-Schritt und agentenspezifischer Übergang, der sowohl lokale `obs` als auch den zentralisierten `global_state` trägt. | `obs_per_agent`, `global_state`, `rewards_per_agent`, `team_reward`, `terminated_per_agent`, `truncated`; `all_done()`, `any_done()`. |
| `ActionChunkTransition` | Receding-Horizon-Robotik-/VLA-Aktions-Chunk-Übergang (`[horizon * action_dim]`) mit Sicherheits- und Imaginations-Flags. | `action_chunk`, `horizon`, `action_dim`, `ref_log_prob`, `safety_violations`, `is_imagined`. |
| `WorldImaginationRollout` | Im Inneren eines Weltmodells imaginierter latenter Rollout (Dreamer / Dyna). | `latent_states`, `actions`, `predicted_rewards`, `predicted_continues`, `values`, `log_probs`. |
| `SamplePayload` & `RolloutSample` | Domänenpolymorpher Umschlag mit `sample_id`, geteilter `group_id`, `payload` und `metadata`. | 8 Payload-Varianten (`Tokens`, `Agentic`, `Denoising`, `Video`, `AudioLm`, `Control`, `ActionChunk`, `WorldImagination`) mit typisierten Konstruktoren und `as_*`-Zugriffen. |
| `PreferencePair<T>` / `KtoSample<T>` / `SftSample` | Nicht-RL-Trainingsbatch-Einheiten, geteilt mit `alignment::` und `supervised::`. | `PreferencePair { prompt_id, chosen, rejected }`, `KtoSample { prompt_id, sample, desirable }`, `SftSample { input_ids, target_ids, loss_mask }`. |

### 2.2 Offene Service-Provider-Interfaces & Replay-Puffer (`crates/synop-framework/src/rl/spi.rs`)

Alle Trainer programmieren ausschließlich gegen objektsichere SPI-Traits (`Send + Sync`, sofern über Worker geteilt), sodass externe Simulatoren, entfernte vLLM-/SGLang-Rollout-Engines, Verifier-Server und benutzerdefinierte FFI-Callbacks ohne Kopplung an SynOP-Interna angebunden werden können:

- **Reward- & Rollout-SPIs**:
  - `RewardOutcome` (`score: f32`, `breakdown: BTreeMap<String, f32>`), `RewardFn` (`name`, `score`), `CompositeReward` (gewichtete Summe mit automatischem Schutz gegen nicht-endliche Werte und punktgetrennter Metrikaufschlüsselung), `FnReward<F>` (Closure-Adapter).
  - `RolloutBackend` (`generate(prompts, group_size)`), `ReferencePolicy` (`ref_log_probs(samples)`), `TeacherPolicy` (`teacher_log_probs(samples)`), `PolicyBackend` (`compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params`).
  - `WeightSyncReceipt` (`generation`, `synced_tensors`, `backend_tag`) & `WeightSyncPort` (`sync_weights`).
- **SPIs für generative Destillation**:
  - `GeneratorBackend` (`generate(noise, conditioning, timestep)`, `apply_generator_step`, `weight_generation`, `snapshot_params`) für 1-Schritt-/Few-Step-Student-Generatoren (`DmdTrainer`, `ScmTrainer`, `SelfForcingVideoTrainer`).
  - `ScoreCriticBackend` (`predict_real_score`, `predict_fake_score`, `update_fake_score`, optional DMD2 `gan_logit` und `update_gan_critic`).
- **SPIs für Regelung, MARL, Weltmodelle & Robotik**:
  - `EnvStep`, `Env`, `VecEnv`, `SyncVecEnv` (hebt `Vec<Box<dyn Env>>` in `VecEnv` mit deterministischem Auto-Reset an, während terminale `step.obs` für exaktes Bootstrapping erhalten bleiben).
  - `WorldModelUpdateStats` (`dynamics_kl`, `recon_loss`, `reward_loss`, `continue_loss`, `grad_norm`) & `WorldModelBackend` (`update_world_model`, `imagine_rollouts`, `update_actor_critic_imagined`, `act_real`).
  - `MultiAgentEnv` (`reset_multi`, `step_multi`) & `MultiAgentActorCritic` (`act`, `central_value`, `evaluate`, `update_batch`, Standard `update_agent`).
  - `ActionChunkEnv` (`action_bounds`, `max_action_delta`, `reset_chunk`, `step_chunk`), `ActionChunkPolicy` (`act_chunk`, `value`, `evaluate_chunk`, `update_chunk_policy`), `ChunkWorldImaginer` (`imagine_chunk_transitions`).
- **Off-Policy-Replay-Puffer (Schaul et al., ICLR 2016, `arXiv:1511.05952`)**:
  - `ReplayBatch` (`indices`, `transitions`, `weights`), `ReplayBuffer`-Trait (`capacity`, `len`, `push`, `sample`, `update_priorities`).
  - `UniformReplayBuffer`: Ringpuffer fester Kapazität, gesteuert durch das deterministische Schicht-0-`synop_dtype::PhiloxRng` (`RngDomain::DATA_SHUFFLE`).
  - `PrioritizedReplayBuffer`: Stratifiziertes proportionales Prioritized Experience Replay (PER) mit Priorität $p_i = (|\delta_i| + \epsilon)^\alpha$ ($\epsilon = 10^{-5}$), Sampling-Wahrscheinlichkeit $P(i) = p_i / \sum_k p_k$ und normalisierten Importance-Sampling-Bias-Korrekturgewichten:
    $$w_i = \frac{(N \cdot P(i))^{-\beta}}{\max_{j \in \mathcal{B}} (N \cdot P(j))^{-\beta}}, \qquad \alpha, \beta \in [0, 1]$$
    Unterstützt Annealing über `set_beta(beta)`.
  - **C99-FFI-Freigabe (`crates/synop-ffi/src/rl/{replay,adapters}.rs`)**: `synop_rl_uniform_replay_{new,free,capacity,len,push,sample}`, `synop_rl_prioritized_replay_{new,free,capacity,len,push,sample,update_priorities,set_beta}`, `synop_rl_replay_batch_{len,item_info,copy_obs,copy_next_obs,copy_action,free}`, `synop_rl_composite_reward_{new,free,len,add_fn,score_tokens}`, `synop_rl_sync_vec_env_{new,free,num_envs,obs_dim,action_dim,reset_all,step_all}`.

### 2.3 Gemeinsame Runtime-Gewichtssynchronisation, Zero-Copy-Referenz & Schicht-4+5-Brücken (`crates/synop-framework/src/runtime/`)

**Literaturverankerung — Teilen von LoRA-Basisgewichten**:
- **Hu et al. (Microsoft, ICLR 2022)** — *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685`). Da LoRA die Basisgewichtsmatrix $W_0$ einfriert und additive Niedrigrang-Updates $\Delta W = B A$ lernt, deaktiviert die Auswertung der eingefrorenen Referenz-Policy $\pi_{\text{ref}}$ schlicht das aktive Adapter-Overlay — bei **0 Bytes** dupliziertem Basismodell-Speicher.

| Rust-Objekt | Quelldatei | Mechanismus & Rolle | FFI-Freigabe |
| :--- | :--- | :--- | :--- |
| `WeightSyncResharder` | `runtime/reshard.rs` | Verbindet Schicht 6 direkt mit Schicht 4 `synop_dist::RolloutLearnerResharder::reshard_learner_to_rollout` und überführt FSDP-/TP-geshardete Learner-`DTensor`s ohne Host-Kopien in Rollout-Platzierungen (z. B. `Shard(0) -> Replicate`). | Rust-nativ (`synop-dist`-Brücke) |
| `NoOpWeightSync` | `runtime/adapters.rs` | Overhead-freier `WeightSyncPort` für Einzelprozess- oder Offline-Schleifen mit Rückgabe `backend_tag: "noop"`. | `synop_rl_noop_weight_sync_{new,free,sync}` |
| `CachedRefPolicy` | `runtime/adapters.rs` | `ReferencePolicy`, die vorberechnete `ref_log_probs` direkt aus jeder `SamplePayload`-Variante liest (mit Fallback auf Behavior-Log-Wahrscheinlichkeiten bei Fehlen) und redundante Referenz-Forward-Pässe eliminiert. | `synop_rl_cached_ref_policy_{new,free,insert_token_sample,len,lookup}` |
| `LoraDisableRef<F>` | `runtime/adapters.rs` | `ReferencePolicy` mit 0-Byte-Basiskopie auf Grundlage von `synop_model::AdapterBank::base_weights()`, die Rollouts bei deaktiviertem LoRA/DoRA/Steering gegen die unveränderliche Basis-`WeightBank` bewertet. | Rust-nativ (`synop-model`-Adapter) |
| `LocalServeRollout` | `runtime/adapters.rs` | Verbindet `synop_serve::ServingEngine::generate_rollout_batch` mit `RolloutBackend` und bildet `TokenStreamFrame`-Log-Wahrscheinlichkeiten sowie Stopp-Flags direkt auf `TokenRollout`-Samples ab. | Rust-nativ (`synop-serve`-Adapter) |
| `HotSwapWeightSync` | `runtime/adapters.rs` | Atomarer `WeightSyncPort`, der kanonische Tensoren über `WeightBank::cow_replace` aktualisiert, über `WeightHotSwapCoordinator::push_weight_cutover` publiziert und mit automatischem Rollback im Fehlerfall committet (`backend_tag: "synop_serve_hot_swap"`). | Rust-nativ (`synop-serve`-Adapter) |
| `UnifiedHubRolloutBackend` | `runtime/l45_bridge.rs` | `RolloutBackend` auf Basis des Schicht-5-`UnifiedRuntimeHub`: führt optionales $O(1)$-CoW-`StateBank` `fork_branch`/`discard_branch` pro Sample aus, löst `role_tag` automatisch auf den aktiven `AdapterSlot` auf und emittiert mit `policy_epoch` getaggte `AgenticTrajectory`. | Rust-nativ (L4+5-Hub-Brücke) |
| `UnifiedHubRefPolicy` | `runtime/l45_bridge.rs` | `ReferencePolicy`, die `UnifiedRuntimeHub` mit `policy_slot: None`, `role_tag: None` und `metadata["mode"] = "score_ref"` für 0-Byte-Bewertung gegen eingefrorene Basisgewichte über alle 8 `SamplePayload`-Varianten aufruft. | Rust-nativ (L4+5-Hub-Brücke) |
| `UnifiedHubWeightSync<F>` | `runtime/l45_bridge.rs` | `WeightSyncPort`, der trainierte `AdapterSlot`-Parameter atomar über `UnifiedRuntimeHub::hot_swap_role_policy` in Schicht-4-`AdapterBank` und Schicht-5-`WeightHotSwapCoordinator` publiziert. | Rust-nativ (L4+5-Hub-Brücke) |
| `SynopPolicyWeightBus` | `runtime/l45_bridge.rs` | Thread-sicherer (`RwLock`), generationsgestempelter In-Process-`WeightSyncPort`, der veraltete Generationen (`generation < current`) ablehnt und Tensor-Endlichkeit für Multi-Worker-/MARL-Synchronisation validiert. | Rust-nativ (In-Process-Bus) |

---

## 3. Gemeinsame mathematische RL-Kernel: Advantages, KL-Schätzer & Loss-Funktionen

### 3.1 Advantage- & Return-Schätzer (`crates/synop-framework/src/rl/advantage.rs`)

**Verifizierte Forschungspapiere**:
- **Schulman et al. (UC Berkeley, ICLR 2016)** — *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (`arXiv:1506.02438`)
- **Shao et al. (DeepSeek-AI, 2024)** — *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (`arXiv:2402.03300`)
- **Ahmadian et al. (Cohere For AI, ACL 2024)** — *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (`arXiv:2402.14740`)
- **Liu et al. (Sea AI Lab / NUS, 2025)** — *Understanding R1-Zero-Like Training: A Critical Perspective* (`arXiv:2503.20783`, Dr. GRPO)

| Rust-Objekt | Mathematische Definition | Designrolle & FFI-Freigabe |
| :--- | :--- | :--- |
| `GrpoGroupNormalizer` (`standard()`, `dr_grpo()`) | Für jede Prompt-Gruppe $g$ mit Rewards $\{r_i\}_{i \in g}$: **Standard-GRPO** (`scale_by_std = true`) berechnet $\hat{A}_i = \dfrac{r_i - \bar{r}_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$); **Dr. GRPO** (`scale_by_std = false`) berechnet $\hat{A}_i = r_i - \bar{r}_g$. | Critic-freier relativer Advantage für LLM-, Diffusions-, Video- und Audio-GRPO. Dr. GRPO beseitigt die Standardabweichungs-Schwierigkeitsverzerrung und verhindert das Aufblähen der Länge falscher Antworten. FFI: `synop_rl_grpo_advantages`, `synop_rl_grpo_normalizer_{new,compute,free}`. |
| `RlooEstimator` | Für Gruppengröße $K \ge 2$ (und $0$ bei $K = 1$): $\hat{A}_i = r_i - \dfrac{1}{K - 1} \sum_{j \in g,\, j \neq i} r_j = \dfrac{K}{K - 1}(r_i - \bar{r}_g)$ | Unverzerrte Leave-One-Out-REINFORCE-Baseline, die Selbsteinschluss-Bias in kleinen Gruppen vermeidet. FFI: `synop_rl_rloo_advantages`, `synop_rl_rloo_estimator_{new,compute,free}`. |
| `GaeEstimator` & `GaeOutput` | TD-Residuum $\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t)$, Rückwärtsrekursion $\hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$, Value-Ziel $R_t = \hat{A}_t + V(s_t)$ (optionale Batch-Normalisierung $(\hat{A}_t - \mu)/(\sigma + 10^{-8})$). | Bias-Varianz-gesteuerter Advantage und Return-Zielwert für `PpoTrainer`, `EnvPpoTrainer`, `MappoTrainer` und `RoboticsChunkPpoTrainer`. FFI: `synop_rl_gae_advantages`, `synop_rl_gae_estimator_{new,compute,free}`. |
| `monte_carlo_returns` | $G_t = r_t + \gamma (1 - d_t) G_{t+1}$ | Exakte diskontierte Episoden-Returns für Offline-Auswertung und REINFORCE-Baselines. FFI: `synop_rl_monte_carlo_returns`. |
| `n_step_td_targets` | $G_t^{(n)} = \sum_{k=0}^{m-1} \gamma^k r_{t+k} + \mathbf{1}_{\text{non-term}}\, \gamma^m V(s_{t+m})$ mit $m = \min(n, T - t)$ oder vorzeitigem Terminierungsschritt. | Mehrstufig gebootstrappte TD-Ziele für Off-Policy-Value-Critics (DQN/Rainbow/SAC). FFI: `synop_rl_n_step_td_targets`. |

### 3.2 KL-Schätzer & maskierte On-Policy-Surrogate (`crates/synop-framework/src/rl/losses/policy.rs`)

**Verifizierte Forschungspapiere**:
- **Schulman et al. (OpenAI, 2017)** — *Proximal Policy Optimization Algorithms* (`arXiv:1707.06347`)
- **Schulman (2020)** — *Approximating KL Divergence* (`http://joschu.net/blog/kl-approx.html`)
- **Shao et al. (2024)** (`arXiv:2402.03300`) & **DeepSeek-AI (2025)** — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (`arXiv:2501.12948`)
- **Yu et al. (ByteDance Seed / Tsinghua AIR, 2025)** — *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (`arXiv:2503.14476`)
- **MiniMax (2025)** — *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (`arXiv:2506.13585`, CISPO)
- **Zheng et al. (Qwen Team, Alibaba, 2025)** — *Group Sequence Policy Optimization* (`arXiv:2507.18071`, GSPO)

#### `KlEstimator` (`K1`, `K2`, `K3`) & `kl_divergence`
Sei $\Delta = \log \pi_{\text{ref}} - \log \pi_\theta$ (wobei der Exponent aus Gründen endlicher Arithmetiksicherheit auf $[-20, 20]$ geklemmt wird):

| Variante | Schätzerformel $\widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ | Analytischer Gradient $\frac{\partial \widehat{\mathrm{KL}}}{\partial \log \pi_\theta}$ | Statistische Eigenschaften |
| :--- | :--- | :--- | :--- |
| `KlEstimator::K1` | $-\Delta = \log \pi_\theta - \log \pi_{\text{ref}}$ | $1$ | Unverzerrt, hohe Varianz, kann pro Sample negativ sein. |
| `KlEstimator::K2` | $\frac{1}{2} \Delta^2 = \frac{1}{2}(\log \pi_\theta - \log \pi_{\text{ref}})^2$ | $\log \pi_\theta - \log \pi_{\text{ref}}$ | Verzerrt, nicht-negativ, quadratische Strafe mit geringer Varianz nahe $\pi_\theta \approx \pi_{\text{ref}}$. |
| `KlEstimator::K3` *(Standard)* | $e^{\Delta} - \Delta - 1 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ | $1 - e^{\Delta}$ | Unverzerrt, strikt nicht-negativ ($\ge 0$), geringe Varianz durch Kontrollvariate. |

#### Familie maskierter Policy-Surrogate (`SurrogateObjective`, `PolicyLossOutput`)
Sei $\mathcal{M} = \{t : \text{mask}_t \neq 0\}$ die Menge der aktiven Tokens ($|\mathcal{M}|$ aktive Tokens; maskierte Tokens mit $\text{mask}_t = 0$ erhalten exakt `0.0` Loss und exakt `0.0` Gradient), mit asymmetrischen Clip-Grenzen $[1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}]$ (DAPO Clip-Higher verwendet $\epsilon_{\text{low}} = 0.2, \epsilon_{\text{high}} = 0.28$, um Entropiekollaps zu verhindern):

1. **`ppo_clip_loss_masked` / `ppo_clip_loss` / `grpo_loss_masked` / `grpo_loss` (`SurrogateObjective::PpoClip`)**:
   Mit Token-Ratio $\rho_t = \exp(\operatorname{clamp}(\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t), -20, 20))$ und $\tilde{\rho}_t = \operatorname{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$:
   $$\mathcal{L}_{\text{PPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\min(\rho_t \hat{A}_t,\, \tilde{\rho}_t \hat{A}_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t - c_{\text{ent}} (-\log \pi_\theta(a_t)) \Bigr]$$
   Analytischer Gradient bzgl. $\log \pi_\theta(a_t)$ ($t \in \mathcal{M}$): Policy-Gradient gleich null bei Clipping ($\tilde{\rho}_t \hat{A}_t < \rho_t \hat{A}_t$), sonst $-\rho_t \hat{A}_t / |\mathcal{M}|$, zuzüglich Entropieterm $+c_{\text{ent}}/|\mathcal{M}|$ und KL-Ableitung $\frac{\beta_{\text{kl}}}{|\mathcal{M}|}\frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}$. (`grpo_loss_masked` spezialisiert `ppo_clip_loss_masked` mit `entropy_coef = 0.0`.)
2. **`cispo_loss_masked` (`SurrogateObjective::Cispo`, MiniMax-M1)**:
   Clippt ausschließlich das abgekoppelte Importance-Sampling-Gewicht, sodass geclippte Tokens einen nicht verschwindenden Gradienten behalten (entscheidend für seltene Reflexions-/Verzweigungs-Tokens in langen CoTs):
   $$\mathcal{L}_{\text{CISPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\operatorname{sg}(\tilde{\rho}_t)\, \hat{A}_t \log \pi_\theta(a_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t \Bigr], \qquad \frac{\partial \mathcal{L}_{\text{CISPO}}}{\partial \log \pi_\theta(a_t)} = \frac{1}{|\mathcal{M}|}\Bigl(-\tilde{\rho}_t \hat{A}_t + \beta_{\text{kl}} \frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}\Bigr)$$
3. **`gspo_loss_masked` (`SurrogateObjective::Gspo`, Qwen GSPO)**:
   Ersetzt verrauschte Importance-Ratios auf Token-Ebene durch das längennormalisierte geometrische Sequenz-Importance-Ratio $s$ über aktive Tokens und eliminiert so Varianzakkumulation in MoE- und Langhorizont-RL:
   $$\bar{\ell} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} (\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t)), \qquad s = e^{\operatorname{clamp}(\bar{\ell}, -20, 20)}, \qquad \hat{A}_{\text{seq}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \hat{A}_t$$
   $$\mathcal{L}_{\text{GSPO}} = -\min\!\bigl(s \hat{A}_{\text{seq}},\, \operatorname{clip}(s, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_{\text{seq}}\bigr) + \frac{\beta_{\text{kl}}}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \widehat{\mathrm{KL}}_t$$
   Jedes aktive Token erhält den exakten gleichförmigen Sequenz-Policy-Gradienten $-s \hat{A}_{\text{seq}} / |\mathcal{M}|$, wenn es nicht geclippt ist (sonst `0.0`), zuzüglich seiner Token-KL-Ableitung.
4. **`surrogate_policy_loss_masked`**: Einheitlicher Dispatcher zur Auswahl von `PpoClip`, `Cispo` oder `Gspo` mit Unterstützung eines optionalen Monte-Carlo-Entropiebonus über alle drei Zielfunktionen.
5. **FFI-Freigabe**: `synop_rl_kl_divergence`, `synop_rl_ppo_clip_loss`, `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

### 3.3 Diffusions-, Regelungs-, Offline-, Audio- & Weltmodell-RL-Loss-Kernel (`crates/synop-framework/src/rl/losses/{diffusion_control,multimodal_world}.rs`)

**Verifizierte Forschungspapiere**: DDPO (`arXiv:2305.13301`), Flow-GRPO (`arXiv:2505.05470`), DanceGRPO (`arXiv:2505.07818`), Double DQN (`arXiv:1509.06461`), SAC (`arXiv:1801.01290`, `arXiv:1812.05905`), TD3 (`arXiv:1802.09477`), CQL (`arXiv:2006.04779`), IQL (`arXiv:2110.06169`), DreamerV3 (`arXiv:2301.04104`).

| Kernel-Funktion | Exakte mathematische Zielfunktion & Ausgabe | Primärpaper & FFI-Symbol |
| :--- | :--- | :--- |
| `ddpo_flow_grpo_loss` | Gewichtetes geclipptes Surrogat pro Entrauschungsschritt $\sum_t \tilde{w}_t [-\min(\rho_t \hat{A}, \tilde{\rho}_t \hat{A}) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t]$ mit normalisierten Schrittgewichten $\tilde{w}_t = w_t / \sum_\tau w_\tau$ und exakten `log_prob_grads`. | Black et al. (2024); Liu et al. (2025); Xue et al. (2025). FFI: `synop_rl_ddpo_flow_grpo_loss`. |
| `rvq_multi_codebook_grpo_loss` | Gewichtete Summe von `grpo_loss` über Textkanal (`text_weight`) und RVQ-Audio-Codebooks $q \in \{0,\dots,Q-1\}$ (`codebook_weights`), mit flach ausgegebenen `[text..., cb0..., cb1...]`-Gradienten, normalisiert durch das aktive Gesamtgewicht. | Shao et al. (2024); RVQ-Sprachcodec-LM-RL. FFI: `synop_rl_rvq_multi_codebook_grpo_loss`. |
| `double_dqn_huber_loss` | IS-gewichteter Huber-(Smooth-$L_1$-)Bellman-Fehler $\frac{1}{N} \sum_i w_i H_\delta(Q(s_i, a_i) - y_i)$ mit Schwelle $\delta$, liefert `(loss, td_errors)` für PER-Prioritäts-Updates. | van Hasselt et al. (AAAI 2016, `1509.06461`). FFI: `synop_rl_double_dqn_huber_loss`. |
| `sac_critic_loss` | IS-gewichteter Bellman-MSE $\frac{1}{2N}\sum_i w_i (Q(s_i, a_i) - y_i)^2$, liefert `(loss, td_errors)`. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI: `synop_rl_sac_critic_loss`. |
| `sac_actor_loss` | Maximum-Entropie-Policy-Zielfunktion $\frac{1}{N}\sum_i \bigl(\alpha \log \pi(a_i \mid s_i) - \min(Q_1, Q_2)\bigr)$. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI: `synop_rl_sac_actor_loss`. |
| `sac_alpha_loss` | Dualer Temperatur-Loss $\mathcal{L}(\log \alpha) = -\log \alpha \cdot \frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$ mit exaktem analytischem Gradienten $-\frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$. | Haarnoja et al. (2018, `1812.05905`). FFI: `synop_rl_sac_alpha_loss`. |
| `td3_actor_loss` | Deterministisches Policy-Gradient-Surrogat $-\frac{1}{N} \sum_i Q_1(s_i, \mu_\theta(s_i))$. | Fujimoto, van Hoof & Meger (ICML 2018, `1802.09477`). FFI: `synop_rl_td3_actor_loss`. |
| `cql_conservative_penalty` | Konservativer Offline-OOD-Value-Untergrenzen-Regularisierer $\alpha_{\text{CQL}} \cdot \frac{1}{N} \sum_i \bigl(\operatorname{logsumexp}_a Q(s_i, a) - Q(s_i, a_i^{\text{data}})\bigr)$. | Kumar et al. (NeurIPS 2020, `2006.04779`). FFI: `synop_rl_cql_conservative_penalty`. |
| `iql_expectile_loss` | In-Sample-asymmetrische Expectile-Regression $\frac{1}{N}\sum_i |\tau - \mathbf{1}(Q_i - V_i < 0)| (Q_i - V_i)^2$ ($\tau \in (0, 1)$), vermeidet OOD-Aktionsabfragen. | Kostrikov, Nair & Levine (ICLR 2022, `2110.06169`). FFI: `synop_rl_iql_expectile_loss`. |
| `dreamer_lambda_returns` | Imaginierte $\lambda$-Returns $R_t^\lambda = \hat{r}_t + \gamma \hat{c}_t \bigl((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\bigr)$ mit Fortsetzungswahrscheinlichkeiten $\hat{c}_t \in [0, 1]$. | Hafner et al. (DreamerV3, `2301.04104`). FFI: `synop_rl_dreamer_lambda_returns`. |
| `world_dynamics_kl_loss` | Free-Bits-balancierte KL-Divergenz der latenten Dynamik $\max\!\bigl(\text{free\_bits},\, \sum_k p_{\text{post},k}(\log p_{\text{post},k} - \log p_{\text{prior},k})\bigr)$. | Hafner et al. (DreamerV3, `2301.04104`). FFI: `synop_rl_world_dynamics_kl_loss`. |

*(Hinweis: DreamerV3s `symlog`- / `symexp`-Transformationen liegen in `synop_math` und sind über `synop_rl_symlog` sowie `synop_rl_symexp` in der C99-FFI freigegeben.)*

---

## 4. Modul I: `supervised::` — Supervised Fine-Tuning (1 Live-Trainer)

### Trainer 1 — `SftTrainer` (`crates/synop-framework/src/supervised/{sft,losses}.rs`)

- **Paper-Zitation**: **Ouyang et al. (OpenAI, NeurIPS 2022)** — *Training language models to follow instructions with human feedback* (`arXiv:2203.02155`, Stage 1 Supervised Fine-Tuning).
- **Mathematische Zielfunktion & exakter Gradient**:
  Gegeben seien Ziel-Log-Wahrscheinlichkeiten pro Token $\ell_t = \log \pi_\theta(y_t \mid x, y_{<t})$ und eine boolesche Completion-Maske $m_t \in \{0, 1\}$ mit aktiver Anzahl $M = \sum_t m_t > 0$:
  $$\mathcal{L}_{\text{SFT}} = -\frac{1}{M} \sum_{t} m_t \log \pi_\theta(y_t \mid x, y_{<t}), \qquad \frac{\partial \mathcal{L}_{\text{SFT}}}{\partial \ell_t} = \begin{cases} -1/M & \text{if } m_t = 1 \\ 0 & \text{if } m_t = 0 \end{cases}$$
- **Objekt-für-Objekt-Aufschlüsselung**:
  - `sft_masked_ce_loss`: Berechnet exakte Completion-maskierte negative Log-Likelihood sowie Token-Gradienten mit `ensure_finite_f32`-/`ensure_finite_f64`-Schutz und weist leere aktive Masken ab.
  - `SftConfig`: Umschließt `TrainConfig` plus `completion_only: bool` (Standard `true`, sodass Prompt-Tokens null Loss erhalten).
  - `SftTrainer<P: PolicyBackend>`: Umschließt ein beliebiges `PolicyBackend`, eine Lebenszyklus-`CallbackChain` und einen optionalen `CheckpointPort`. `train_step(&[SftSample])` emittiert `sft/loss`, `sft/perplexity` ($\exp(\min(\mathcal{L}, 20))$), `sft/active_tokens` und `train/grad_norm`; `train_batches` steuert vollständige mehrstufige Läufe mit Early-Stop-Callback-Behandlung.
- **Warum `supervised::`**: Reine Teacher-Forced Maximum-Likelihood-Schätzung ohne Präferenzpaare, ohne Teacher-Wahrscheinlichkeitsverteilungen und ohne RL-Reward-/Advantage-Maschinerie.
- **FFI-Freigabe**: `synop_rl_sft_masked_ce_loss`, `synop_rl_sft_trainer_{new,step,free}` (`SynopSftTrainerHandle`, `SynopRlSftConfig`).

---

## 5. Modul II: `alignment::` — Offline-Präferenz-Alignment & Reward-Modellierung (4 Live-Trainer)

### Gemeinsame Alignment-Loss-Kernel (`crates/synop-framework/src/alignment/losses.rs`)

Alle fünf statischen Präferenz- und Reward-Modellierungs-Kernel arbeiten in `f64` über `synop_math::{sigmoid_f64, log_sigmoid_f64}` und liefern analytische Gradienten mit strenger Endlichkeitsprüfung:

1. **`dpo_loss` (`DpoLossKind`, `PreferenceLossOutput`)**:
   Sei $h_i = (\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))$:
   - **`DpoLossKind::Sigmoid`** (**Rafailov et al., NeurIPS 2023**, `arXiv:2305.18290`): $\mathcal{L} = -\log \sigma(\beta h_i)$, $\frac{\partial \mathcal{L}}{\partial \log \pi_w} = -\beta (1 - \sigma(\beta h_i))/N$.
   - **`DpoLossKind::Cdpo { label_smoothing }`** (**Mitchell, 2023**, `https://ericmitchell.ai/cdpo.pdf`): Konservatives DPO unter Label-Rauschen $\epsilon \in [0, 0.49]$: $\mathcal{L} = -(1-\epsilon)\log \sigma(\beta h_i) - \epsilon \log \sigma(-\beta h_i)$, Gradient $\beta(\sigma(\beta h_i) - (1-\epsilon))/N$ (verschwindet sauber an der Ziel-Rauschdecke).
   - **`DpoLossKind::Ipo`** (**Azar et al., AISTATS 2024**, `arXiv:2310.12036`): Quadratischer Margin-Loss der Identity Preference Optimization $\mathcal{L} = \bigl(h_i - \frac{1}{2\beta}\bigr)^2$, Gradient $2(h_i - \frac{1}{2\beta})/N$ (verhindert Overfitting bei deterministischen Präferenzen).
   - **`DpoLossKind::SimPo { gamma }`** (**Meng, Xia & Chen, NeurIPS 2024**, `arXiv:2405.14734`): Referenzfreie längennormalisierte Margin $\tilde{h}_i = \beta(\bar{\ell}_w - \bar{\ell}_l) - \gamma$, $\mathcal{L} = -\log \sigma(\tilde{h}_i)$ (`ref`-Log-Wahrscheinlichkeiten werden ignoriert).
2. **`orpo_loss`** (**Hong, Lee & Thorne, EMNLP 2024**, `arXiv:2403.07691`):
   Monolithisches referenzfreies SFT + Log-Odds-Verhältnis über durchschnittliche Log-Wahrscheinlichkeiten $\bar{\ell}_w, \bar{\ell}_l < 0$:
   $$\operatorname{log\_odds}(\bar{\ell}) = \bar{\ell} - \log(1 - e^{\bar{\ell}}), \qquad \mathcal{L}_{\text{ORPO}} = -\bar{\ell}_w - \lambda \log \sigma\bigl(\operatorname{log\_odds}(\bar{\ell}_w) - \operatorname{log\_odds}(\bar{\ell}_l)\bigr)$$
   Berechnet exakte Kettenregel-Ableitungen mittels $\frac{d\,\operatorname{log\_odds}(\bar{\ell})}{d\bar{\ell}} = \frac{1}{1 - e^{\bar{\ell}}}$.
3. **`kto_loss`** (**Ethayarajh et al., ICML 2024**, `arXiv:2402.01306`):
   Prospekttheoretische Optimierung über ungepaarte binäre Erwünschtheits-Labels $y_i \in \{\text{desirable}, \text{undesirable}\}$ mit Batch-KL-Referenzpunkt $z_0 = \max\!\bigl(0,\, \frac{1}{N}\sum_j (\log \pi_\theta(x_j) - \log \pi_{\text{ref}}(x_j))\bigr)$:
   $$\mathcal{L}_{\text{KTO}} = \frac{1}{N}\sum_{i=1}^N w_i \bigl(1 - \sigma(s_i \beta (\Delta_i - z_0))\bigr), \qquad (w_i, s_i) = \begin{cases} (\lambda_D, +1) & \text{desirable} \\ (\lambda_U, -1) & \text{undesirable} \end{cases}$$
4. **`bradley_terry_reward_loss`** (**Bradley & Terry, Biometrika 1952**, `DOI: 10.1093/biomet/39.3-4.324`; **Ouyang et al., NeurIPS 2022**, `arXiv:2203.02155`):
   $$\mathcal{L}_{\text{BT}} = -\frac{1}{N} \sum_{i=1}^N \log \sigma(r_w^{(i)} - r_l^{(i)} - m), \qquad \frac{\partial \mathcal{L}_{\text{BT}}}{\partial r_w^{(i)}} = -\frac{1 - \sigma(r_w^{(i)} - r_l^{(i)} - m)}{N}$$
5. **`diffusion_dpo_loss`** (**Wallace et al., CVPR 2024**, `arXiv:2311.12908`):
   Aus der ELBO hergeleitete Geschwindigkeits-/Rausch-MSE-Präferenz-Margin über flachgelegte Latent-Vorhersagen:
   $$m = -\frac{\beta}{2}\Bigl[(\operatorname{MSE}(\hat{v}_w, v_w^*) - \operatorname{MSE}(\hat{v}_w^{\text{ref}}, v_w^*)) - (\operatorname{MSE}(\hat{v}_l, v_l^*) - \operatorname{MSE}(\hat{v}_l^{\text{ref}}, v_l^*))\Bigr], \qquad \mathcal{L} = -\log \sigma(m)$$
   Liefert exakte elementweise Gradienten `(grad_w, grad_l)` bzgl. $\hat{v}_w$ und $\hat{v}_l$.

### Trainer 2 — `DpoTrainer` (`crates/synop-framework/src/alignment/dpo.rs`)

- **Paper-Zitationen**: DPO (`arXiv:2305.18290`), IPO (`arXiv:2310.12036`), cDPO (`ericmitchell.ai/cdpo.pdf`), SimPO (`arXiv:2405.14734`), ORPO (`arXiv:2403.07691`), KTO (`arXiv:2402.01306`).
- **Objekt-für-Objekt-Aufschlüsselung**:
  - `PreferenceAlgorithm`: Einheitliches Enum zum Dispatching von `Dpo(DpoLossKind)`, `Orpo { lambda }` und `Kto { desirable_weight, undesirable_weight }`.
  - `DpoConfig`: `train`, `beta` (Standard `0.1`), `algorithm`, `length_normalize` (für SimPO & ORPO automatisch auf `true` erzwungen, damit durchschnittliche Log-Wahrscheinlichkeiten ihren theoretischen Herleitungen entsprechen).
  - `DpoTrainer<P: PolicyBackend>`: Stellt `train_step(&[PreferencePair<TokenRollout>])` für gepaarte Algorithmen und `train_kto_step(&[KtoSample<TokenRollout>])` für ungepaarte KTO-Batches bereit, verteilt Sequenzgradienten gleichmäßig über die Tokens (bei Längennormalisierung mit `1/L` skaliert) und emittiert `dpo/{loss,accuracy,margin,chosen_reward,rejected_reward}` bzw. `kto/loss`.
- **Warum `alignment::`**: Statische Offline-Präferenzdatensatz-Optimierung ohne Online-Rollout-Exploration oder Value-Bootstrapping.
- **FFI-Freigabe**: `synop_rl_dpo_loss`, `synop_rl_kto_loss`, `synop_rl_orpo_loss`, `synop_rl_dpo_trainer_{new,step,kto_step,free}` (`SynopDpoTrainerHandle`, `SynopRlDpoConfig`).

### Trainer 3 — `RewardTrainer` (`crates/synop-framework/src/alignment/reward.rs`)

- **Paper-Zitationen**: Bradley & Terry (1952, `DOI: 10.1093/biomet/39.3-4.324`); InstructGPT RM (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`).
- **Objekt-für-Objekt-Aufschlüsselung**:
  - `RewardConfig`: `train`, optionale Ranking-Margin `margin: f64` (Standard `0.0`).
  - `RewardTrainer<P: PolicyBackend>`: Bewertet `(chosen, rejected)`-Paare mithilfe des terminalen Werts aus `compute_values` (mit Fallback auf den Mittelwert aus `compute_log_probs`, falls kein skalarer Value-Head angeschlossen ist), wendet `bradley_terry_reward_loss` an und protokolliert `rm/{loss,accuracy,margin,chosen_mean,rejected_mean}`.
- **Warum `alignment::`**: Trainiert den statischen Präferenz-Scorer, der von nachgelagerten RL-Trainern konsumiert wird, statt selbst Policy-Gradient-RL auszuführen.
- **FFI-Freigabe**: `synop_rl_bradley_terry_reward_loss`, `synop_rl_reward_trainer_{new,step,free}` (`SynopRewardTrainerHandle`, `SynopRlRewardConfig`).

### Trainer 4 — `DiffusionDpoTrainer` (`crates/synop-framework/src/alignment/diffusion_dpo.rs`)

- **Paper-Zitation**: **Wallace et al. (Salesforce AI / Stanford, CVPR 2024)** — *Diffusion Model Alignment Using Direct Preference Optimization* (`arXiv:2311.12908`).
- **Objekt-für-Objekt-Aufschlüsselung**:
  - `DiffusionDpoConfig`: `train`, `beta` (Standard `100.0`; typischerweise `500..5000` für unnormalisierten DDPM-Rausch-MSE, `1..10` für normalisierte Flow-Geschwindigkeit).
  - `DiffusionDpoTrainer<P: PolicyBackend>`: Wertet `PreferencePair<DenoisingTrajectory>` sowohl für Bild- (`T = 1`) als auch für Video- (`T > 1`) Latents über `diffusion_dpo_loss` aus und protokolliert `diffusion_dpo/{loss,margin,accuracy}`.
- **Warum `alignment::`**: Offline-Entrauschungs-Präferenz-Alignment über gepaarte gewinnende/verlierende Trajektorien ohne SDE-Policy-Gradient-Exploration.
- **FFI-Freigabe**: `synop_rl_diffusion_dpo_loss`, `synop_rl_diffusion_dpo_trainer_{new,step,free}` (`SynopDiffusionDpoTrainerHandle`, `SynopRlDiffusionDpoConfig`).

### Trainer 5 — `AudioLmDpoTrainer` (`crates/synop-framework/src/alignment/audio_dpo.rs`)

- **Paper-Zitation**: **Zhang et al. (Fudan University, NeurIPS 2024)** — *SpeechAlign: Aligning Speech Generation to Human Preferences* (`arXiv:2404.05600`).
- **Objekt-für-Objekt-Aufschlüsselung**:
  - `AudioLmDpoConfig`: `train`, `beta`, `loss_kind: DpoLossKind`, `text_weight`, `codebook_weights` (Standard `[1.0, 0.5, 0.25, 0.25]` mit Priorisierung des semantischen Codebooks 0 gegenüber feinakustischen Schichten), `length_normalize`.
  - `AudioLmDpoTrainer<P: PolicyBackend>`: Entflacht gemeinsame Text- + Multi-Codebook-RVQ-Log-Wahrscheinlichkeiten (`AudioLmRollout`), reduziert jeden Datenstrom mit exakten elementweisen Kettenregelfaktoren zu einem gewichteten skalaren Score, wendet `dpo_loss` an und propagiert exakte Codebook-Gradienten zurück.
- **Warum `alignment::`**: Statische Präferenzoptimierung über gepaarte Codec-/Sprach-Rollouts.
- **FFI-Freigabe**: `synop_rl_audio_lm_dpo_trainer_{new,step,free}` (`SynopAudioLmDpoTrainerHandle`, `SynopRlAudioLmDpoConfig`).

---

## 6. Modul III: `distill::` — Wissens-, Tiefen-, Diffusions-/Flow-, Video-/Weltmodell-, Audio- & Direkt-Reward-Destillation (11 Live-Trainer)

### Gemeinsame Destillations-Loss-Kernel (`crates/synop-framework/src/distill/losses.rs`)

| Kernel / Typ | Mathematische Zielfunktion & analytischer Gradient | Primärpaper & FFI-Symbol |
| :--- | :--- | :--- |
| `OpdDivergenceKind` & `OpdLossOutput` | 4 Divergenzfamilien: `ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`. | Agarwal et al. (2024); Gu et al. (2024); Ko et al. (2024). |
| `opd_divergence_loss` | RPC-freundliche skalare Divergenz über gesampelte Log-Wahrscheinlichkeiten (keine Full-Vocab-Logits erforderlich): K3-Reverse-KL $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$, Importance-gewichtetes Forward-KL-Surrogat, Log-Space-Mischungs-JSD und Skewed-Reverse-KL. | Wie oben. FFI: `synop_rl_opd_divergence_loss`, `synop_rl_opd_divergence_loss_ex`. |
| `opd_hybrid_advantage` | Hybrider dichter+spärlicher Token-Advantage $A_t = w_{\text{rl}} A_{\text{rl}} + w_{\text{opd}} \operatorname{clamp}(\log \pi_T(a_t) - \log \pi_S(a_t), -10, 10)$. | Hybride GKD-/RLVR-Supervision. FFI: `synop_rl_opd_hybrid_advantage`. |
| `dmd_score_matching_grad` | Normalisierte DMD-Score-Differenz $g = w_t (s_{\text{fake}} - s_{\text{real}}) / (D \cdot \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4}))$ mit Proxy-Loss $\frac{1}{2D}\|s_{\text{fake}} - s_{\text{real}}\|_2^2$. | Yin et al. (CVPR 2024 `2311.18828`; NeurIPS 2024 `2405.14867`). FFI: `synop_rl_dmd_score_matching_grad`. |
| `fake_score_denoising_loss` | Gewichteter MSE $w \cdot \frac{1}{D}\|s_{\text{fake}} - x_{\text{target}}\|_2^2$ zur Aktualisierung des Online-Fake-Score-Critics. | DMD / DMD2. FFI: `synop_rl_fake_score_denoising_loss`. |
| `dmd2_gan_critic_loss` / `dmd2_gan_generator_loss` | Nicht-sättigende GAN-Losses: $\mathcal{L}_D = \operatorname{mean}(-\log\sigma(d_{\text{real}}) - \log\sigma(-d_{\text{fake}}))$, $\mathcal{L}_G = \operatorname{mean}(-\log\sigma(d_{\text{fake}}))$. | DMD2 (`2405.14867`). FFI: `synop_rl_dmd2_gan_critic_loss`, `synop_rl_dmd2_gan_generator_loss`. |
| `dmd_regression_anchor_loss` | Gepaarter Teacher-ODE-Anker $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ mit Gradient $w(x_{\text{fake}} - x_{\text{anchor}})/D$. | DMD (`2311.18828`). FFI: `synop_rl_dmd_regression_anchor_loss`. |
| `scm_consistency_loss` | Pseudo-Huber-Konsistenz-Loss $\frac{w}{D}\sum_i \bigl(\sqrt{(y_i - \hat{y}_i)^2 + c^2} - c\bigr)$ mit Gradient $\frac{w}{D}\frac{y_i - \hat{y}_i}{\sqrt{(y_i - \hat{y}_i)^2 + c^2}}$. | Lu & Song (ICLR 2025 `2410.11081`). FFI: `synop_rl_scm_consistency_loss`. |
| `refl_direct_reward_loss` | $-w_r R(\hat{x}) + \frac{w_a}{D}\|\hat{x} - \hat{x}_{\text{anchor}}\|_2^2$; liefert Anker-MSE-Gradienten kombiniert mit $-w_r \nabla_{\hat{x}} R$. | Xu et al. (2023 `2304.05977`); Clark et al. (2024 `2309.17400`). FFI: `synop_rl_refl_direct_reward_loss`. |
| `video_temporal_consistency_loss` | $w_1 \operatorname{mean}\|z_{t+1} - z_t\|_2^2 + w_2 \operatorname{mean}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$ (Bewegungsglättung 1. Ordnung + Anti-Flackern 2. Ordnung). | Video-Destillation & RL-Shaping. FFI: `synop_rl_video_temporal_consistency_loss`. |
| `audio_text_alignment_loss` | Quadratische Strafe auf Duplex-Alignment-Spannen, deren Verhältnis von Frames pro Token aus $[\rho_{\min}, \rho_{\max}]$ driftet. | Duplex-Sprach-LM-Alignment. FFI: `synop_rl_audio_text_alignment_loss`. |

### Trainer 6 — `OpdTrainer` (`crates/synop-framework/src/distill/opd.rs`)

- **Paper-Zitationen**: **Agarwal et al. (Google DeepMind, ICLR 2024)** — *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (`arXiv:2306.13649`, GKD); **Gu et al. (ICLR 2024)** — *MiniLLM* (`arXiv:2306.08543`); **Ko et al. (ICML 2024)** — *DistiLLM* (`arXiv:2402.03898`).
- **Mathematische Zielfunktion**: Generiert On-Policy-Student-Trajektorien über `RolloutBackend`, bewertet sie unter der eingefrorenen `TeacherPolicy`, minimiert $w_{\text{distill}} D(\pi_S, \pi_T)$ (`opd_divergence_loss`) und mischt bei `rl_weight > 0` optional hybrides OPD + RLVR über `opd_hybrid_advantage` sowie geclipptes `grpo_loss` bei.
- **Objekte**: `OpdConfig`, `OpdTrainer<P: PolicyBackend>` (mit optionalem `RewardFn`, `WeightSyncPort`, `Callback`).
- **Warum `distill::`**: Das zentrale Lernsignal ist die Teacher-Student-Verteilungsdivergenz auf selbst generierten Rollouts.
- **FFI-Freigabe**: `synop_rl_opd_trainer_{new,step,free}` (`SynopOpdTrainerHandle`, `SynopRlOpdConfig`).

### Trainer 7 — `DepthDistillationTrainer` (`crates/synop-framework/src/distill/depth_distillation.rs`)

- **Paper-Zitationen**: **Hinton, Vinyals & Dean (2015)** — *Distilling the Knowledge in a Neural Network* (`arXiv:1503.02531`); **Elhoushi et al. (Meta FAIR, ACL 2024)** — *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* (`arXiv:2404.16710`); **Geiping et al. (2025)** — *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (`arXiv:2502.05171`); **Leviathan, Kalman & Matias (Google Research, ICML 2023)** — *Fast Inference from Transformers via Speculative Decoding* (`arXiv:2211.17192`).
- **Mathematische Zielfunktion & exakte analytische Gradienten**:
  Für Student-Logits $z_S$ auf Schleifentiefe $k$, eingefrorene Teacher-Logits $z_T$ auf Tiefe $k'$ ($k+1$ in `Ladder`, $K_{\max}$ in `TopTeacher`), optionale eingefrorene Anker-Logits $z_A$, optionales Ground-Truth-Token $y$ und Temperatur $T > 0$:
  $$\mathcal{L} = w_{\text{kl}}\, T^2 D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}}\left(-\log p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  Exakte analytische Gradienten über das gesamte Vokabular werden in `f64` für alle vier `OpdDivergenceKind`-Varianten berechnet (`ForwardKl`: $T(p_S^{(T)} - p_T^{(T)})$; `ReverseKl`: $T p_S^{(T)} [(\log p_S^{(T)} - \log p_T^{(T)}) - \mathrm{KL}]$; exakte Softmax-Jacobi-Ableitungen für `GeneralizedJsd` und `SkewKl`). Gleichzeitig wird die exakte theoretische 1-Token-Akzeptanzwahrscheinlichkeit für selbstspekulatives `loop_draft` berechnet (Leviathan et al., 2023):
  $$\alpha_{\text{accept}} = \sum_{v \in V} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v \in V} \left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$
- **Objekte**: `DepthDistillationMode` (`Ladder`, `TopTeacher`), `DepthDistillationConfig`, `DepthDistillationStepOutput`, `DepthDistillationBatchReport`, `depth_ladder_schedule`, `depth_distillation_step`, `DepthDistillationTrainer` (`step_multi_depth`, laufendes `per_depth_mean_kl` und `per_depth_mean_accept_prob`).
- **Warum `distill::`**: Reine modellinterne Tiefe-zu-Tiefe-Wissensdestillation mit Stop-Gradient auf tieferen Teacher-Schleifen.
- **FFI-Freigabe**: `synop_distill_depth_step` (`SynopDepthDistillationResult`, `SYNOP_DISTILL_MODE_*`, `SYNOP_DISTILL_DIV_*`).

### Trainer 8 — `DmdTrainer` (`crates/synop-framework/src/distill/dmd.rs`)

- **Paper-Zitationen**: **Yin et al. (MIT / Adobe, CVPR 2024)** — *One-step Diffusion with Distribution Matching Distillation* (`arXiv:2311.18828`); **Yin et al. (NeurIPS 2024)** — *Improved Distribution Matching Distillation for Fast Image Synthesis* (`arXiv:2405.14867`, DMD2); **Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`).
- **Mathematische Zielfunktion**: Implementiert die Zwei-Zeitskalen-DMD2-Schleife: (1) generiert $x_{\text{fake}} = G_\theta(z, c, 1)$ und verrauscht erneut mittels Rectified-Flow-Interpolation $x_t = (1-t)x_{\text{fake}} + t\epsilon$; (2) führt `fake_score_steps_per_gen_step` Online-Entrauschungs-Updates des `ScoreCriticBackend` aus (`fake_score_denoising_loss`); (3) führt optionale DMD2-GAN-Diskriminator-Updates (`dmd2_gan_critic_loss`/`dmd2_gan_generator_loss`) aus, sofern `real_sample` bereitgestellt wird; (4) aktualisiert `GeneratorBackend` mit `dmd_score_matching_grad` plus optionalem `dmd_regression_anchor_loss`.
- **Objekte**: `DmdBatchItem`, `DmdConfig`, `DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`.
- **Warum `distill::`**: Destilliert mehrstufige vortrainierte Diffusions-Teacher in 1-Schritt-/Few-Step-Generatoren durch Abgleich marginaler Score-Funktionen.
- **FFI-Freigabe**: `synop_rl_dmd_trainer_{new,step,free}` (`SynopDmdTrainerHandle`, `SynopRlDmdConfig`) sowie alle 5 DMD-/DMD2-Loss-Kernel.

### Trainer 9 — `ScmTrainer` (`crates/synop-framework/src/distill/scm.rs`)

- **Paper-Zitation**: **Lu & Song (OpenAI, ICLR 2025)** — *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (`arXiv:2410.11081`, sCM / TrigFlow).
- **Mathematische Zielfunktion**: Bildet sauberes Latent $x_0$ und Rauschen $\epsilon$ entlang der sphärischen TrigFlow-Trajektorie $x_t = \cos(\frac{\pi}{2} t)\,x_0 + \sin(\frac{\pi}{2} t)\,\epsilon$ ab und erzwingt Selbstkonsistenz $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \operatorname{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ (exakter $x_0$-Rand bei $t_{\text{lo}} \le 10^{-4}$) über Pseudo-Huber `scm_consistency_loss`, skaliert mit linearem Tangenten-Warmup $\min(1, (\text{step}+1)/\text{tangent\_warmup\_steps})$.
- **Objekte**: `ScmBatchItem`, `ScmConfig`, `ScmTrainer<G: GeneratorBackend>`.
- **Warum `distill::`**: Zeitkontinuierliche Konsistenzdestillation für 1-bis-2-Schritt-Sampling ohne Rewards oder MDP-Value-Funktionen.
- **FFI-Freigabe**: `synop_rl_scm_consistency_loss`, `synop_rl_scm_trainer_{new,step,free}` (`SynopScmTrainerHandle`, `SynopRlScmConfig`).

### Trainer 10 — `MeanFlowTrainer` (`crates/synop-framework/src/distill/mean_flow.rs`)

- **Paper-Zitation**: **Geng et al. (CMU / MIT, NeurIPS 2025)** — *Mean Flows for One-step Generative Modeling* (`arXiv:2505.13447`).
- **Mathematische Zielfunktion & exaktes analytisches Potenzial**:
  Konstruiert über ein beliebiges Intervall $[r, t] \subseteq [0, 1]$ das Stop-Gradient-Ziel der mittleren Geschwindigkeit (mit optionalem JVP-$L_2$-Norm-Clipping):
  $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\mathrm{JVP}\!\left(\frac{du}{dt}\right)\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2 + c)^p}\right)$$
  $$\mathcal{L} = w \cdot \frac{1}{D}\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2, \qquad \frac{\partial \Phi_p}{\partial u_{\text{pred}, i}} = w \cdot \frac{2}{D}(u_{\text{pred}, i} - u_{\text{tgt}, i})$$
  Berechnet zudem die exakte Stammfunktion als glattes Potenzial `effective_potential_loss` ($\frac{1}{D}\ln(1 + \|e\|_2^2/c)$ für $p = 1$, bzw. $\frac{1}{D}\frac{(\|e\|_2^2 + c)^{1-p} - c^{1-p}}{1-p}$ für $p \neq 1$) sowie `one_step_nfe_residual` ($\sqrt{\operatorname{MSE}}$).
- **Objekte**: `MeanFlowConfig`, `MeanFlowStepOutput`, `mean_flow_step`, `mean_flow_fixed_weight_surrogate`, `MeanFlowTrainer` (`step_mean_flow`).
- **Warum `distill::`**: Direkte 1-NFE-Destillation über die Identität mittlerer Strömungsgeschwindigkeiten.
- **FFI-Freigabe**: `synop_mean_flow_step` (`SynopMeanFlowResult`).

### Trainer 11 — `ShortcutScfmTrainer` (`crates/synop-framework/src/distill/shortcut_scfm.rs`)

- **Paper-Zitationen**: **Frans et al. (UC Berkeley, ICLR 2025)** — *One Step Diffusion via Shortcut Models* (`arXiv:2410.12557`); **Yang et al. (2024)** — *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency* (`arXiv:2407.02398`); **Lipman et al. (Meta AI, ICLR 2023)** — *Flow Matching for Generative Modeling* (`arXiv:2210.02747`).
- **Mathematische Zielfunktion**:
  Berechnet den Euler-Mittelpunkt $x_{t+d} = x_t + d\, s_1$ (`shortcut_midpoint_state`), dyadische Schrittweiten $\{2^{-K}, \dots, 2^{-1}\}$ (`shortcut_step_sizes`), das Stop-Gradient-Selbstkonsistenzziel $s_{\text{tgt}} = \frac{1}{2}(s_1 + s_2)$ und kombiniert drei exakte analytische MSE-Terme:
  $$\mathcal{L} = \frac{w_{\text{sc}}}{D}\|s_{2d} - s_{\text{tgt}}\|_2^2 + \frac{w_{\text{fm}}}{D}\|s_{\text{base}} - v_{\text{true}}\|_2^2 + \frac{4 d^2 w_{\text{cum}}}{D}\|s_{2d} - s_{\text{cum}}\|_2^2$$
  und liefert exakte analytische Gradienten `d_s_2d` sowie optionales `d_s_base`.
- **Objekte**: `ShortcutScfmConfig`, `ShortcutScfmStepOutput`, `shortcut_midpoint_state`, `cumulative_velocity_from_steps`, `shortcut_step_sizes`, `shortcut_scfm_step`, `ShortcutScfmTrainer` (`step_shortcut`).
- **Warum `distill::`**: Reine schrittweitenkonditionierte Geschwindigkeits-Selbstkonsistenz-Destillation.
- **FFI-Freigabe**: `synop_shortcut_scfm_step` (`SynopShortcutScfmResult`).

### Trainer 12 — `AudioLmOpdTrainer` (`crates/synop-framework/src/distill/audio_opd.rs`)

- **Paper-Zitationen**: GKD (`arXiv:2306.13649`), MiniLLM (`arXiv:2306.08543`).
- **Mathematische Zielfunktion**: Entflacht `AudioLmRollout` in Text- + $Q$ RVQ-Codebook-Ströme und unterstützt zwei Modi (`AudioLmOpdMode`):
  - `SpeechToSpeech`: Wendet gewichtetes `opd_divergence_loss` über Text und alle $Q$ RVQ-Codebooks gegen einen vollständigen Audio-LM-Teacher an.
  - `TextTeacherToAudioStudent`: Modalitätsübergreifendes OPD, bei dem ein reiner Text-LLM-Teacher den Text-/Semantikstrom überwacht (`text_weight`), während eine akustische `ReferencePolicy` die RVQ-Codebooks mittels Reverse-KL (`acoustic_anchor_weight`) verankert, um Stimmnatürlichkeit und Sprecheridentität zu bewahren.
- **Objekte**: `AudioLmOpdMode`, `AudioLmOpdConfig`, `AudioLmOpdTrainer<P: PolicyBackend>`.
- **Warum `distill::`**: Modalitätsübergreifende bzw. Sprach-On-Policy-Wissensdestillation, gesteuert durch Teacher-Log-Wahrscheinlichkeiten.
- **FFI-Freigabe**: `synop_rl_audio_lm_opd_trainer_{new,step,free}` (`SynopAudioLmOpdTrainerHandle`, `SynopRlAudioLmOpdConfig`).

### Trainer 13 — `OfflineStreamingConsistencyTrainer` (`crates/synop-framework/src/distill/asr_consistency.rs`)

- **Paper-Zitation**: **Yu et al. (Google, ICLR 2021)** — *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling* (`arXiv:2010.06030`).
- **Mathematische Zielfunktion**:
  Destilliert Vollkontext-Offline-ASR-Teacher-Frame-Logits $z_{T,f}$ in latenzarme Chunked-Streaming-Student-Logits $z_{S,f}$ über aktive Frames $f \in \mathcal{F}_{\text{act}}$:
  $$\mathcal{L} = w_{\text{distill}} \frac{T^2}{|\mathcal{F}_{\text{act}}|} \sum_{f \in \mathcal{F}_{\text{act}}} D\!\left(p_{T,f}^{(T)},\, p_{S,f}^{(T)}\right) + w_{\text{ce}} \frac{1}{|\mathcal{F}_{\text{lbl}}|} \sum_{f \in \mathcal{F}_{\text{lbl}}} \bigl(-\log p_{S,f}^{(1)}(y_f)\bigr)$$
  Berechnet exakte Frame-individuelle analytische Gradienten `d_student_logits[frame][vocab]`, Gesamt-`top1_agreement` sowie optionales CTC-`non_blank_top1_agreement` (unter Ausschluss von `blank_token_id`).
- **Objekte**: `AsrConsistencyConfig`, `AsrConsistencyStepOutput`, `asr_consistency_sequence_step`, `asr_consistency_frame_step`, `OfflineStreamingConsistencyTrainer` (`step_sequence`, `step_frame`).
- **Warum `distill::`**: In-Place-Offline-zu-Streaming-Akustikdestillation ganz ohne RL-Exploration.
- **FFI-Freigabe**: Rust-nativ in `synop-framework::distill` (nutzt `OpdDivergenceKind` wieder).

### Trainer 14 — `SelfForcingVideoTrainer` (`crates/synop-framework/src/distill/self_forcing.rs`)

- **Paper-Zitationen**: **Huang et al. (Adobe Research / UT Austin, NeurIPS 2025)** — *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* (`arXiv:2506.08009`); **Chen et al. (MIT, NeurIPS 2024)** — *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion* (`arXiv:2407.01392`).
- **Mathematische Zielfunktion**: Eliminiert autoregressiven Exposure-Bias durch das Ausrollen von $K$ kausalen Chunks, konditioniert auf die **zuvor vom Student selbst generierten Chunks** (`build_causal_cond`), führt Online-Entrauschung des Fake-Score-Critics auf selbst ausgerollten Chunks aus, wendet kausales `dmd_score_matching_grad` mit optionaler Gradienten-Kürzung auf den abschließenden Chunks (`grad_horizon_chunks`) an und addiert Nahtkontinuitäts-Gradienten zwischen benachbarten Chunks $2 w_{\text{seam}} (x_k - x_{k-1})/D$ zusammen mit `video_temporal_consistency_loss`.
- **Objekte**: `SelfForcingVideoItem`, `SelfForcingConfig`, `SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`.
- **Warum `distill::`**: Kausale Score-Matching-Destillation über selbst ausgerollte Videotrajektorien.
- **FFI-Freigabe**: `synop_rl_self_forcing_video_trainer_{new,step,free}` (`SynopSelfForcingVideoTrainerHandle`, `SynopRlSelfForcingConfig`).

### Trainer 15 — `CausVidWorldDistillTrainer` (`crates/synop-framework/src/distill/causvid.rs`)

- **Paper-Zitationen**: **Yin et al. (MIT / Adobe, CVPR 2025)** — *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (`arXiv:2412.07772`, CausVid); **Huang et al. (2025)** — *Vid2World: Crafting Video Diffusion Models to Interactive World Models* (`arXiv:2505.14357`).
- **Mathematische Zielfunktion**:
  Destilliert einen bidirektionalen Teacher über $T$ Frames mit normalisierten Gewichten $w_f$ (explizit oder geometrisch `frame_weight_decay^f`) in ein kausales, aktionskonditioniertes Weltmodell:
  - **Score-/DMD-Destillation**: effektives Ziel $s_{\text{eff}, f} = s_{\text{teach}, f} - w_{\text{dmd}}\frac{s_{\text{fake}, f} - s_{\text{teach}, f}}{\text{norm}_f}$, Loss $\ell_{\text{sm}}(f) = \frac{1}{D}\|s_{\text{stud}, f} - s_{\text{eff}, f}\|_2^2$.
  - **Aktionsführungs-Konsistenz** (`ActionGuidanceScores`): richtet das Aktions-Delta des Students am skalierten Aktions-Delta des Teachers aus:
    $$\ell_{\text{act}}(f) = \frac{1}{D}\left\|(s_{\text{stud}, f} - s_{\text{stud,uncond}, f}) - \gamma_a (s_{\text{teach}, f} - s_{\text{teach,uncond}, f})\right\|_2^2$$
  Liefert exakte analytische Gradienten `d_student_score` und `d_student_uncond_score`.
- **Objekte**: `CausVidConfig`, `ActionGuidanceScores<'a>`, `CausVidStepOutput`, `causvid_world_distill_step`, `CausVidWorldDistillTrainer` (`step_world_distill`).
- **Warum `distill::`**: Bidirektional-zu-kausales Score Matching sowie CFG-/Aktionsführungs-Destillation.
- **FFI-Freigabe**: Rust-nativ in `synop-framework::distill`.

### Trainer 16 — `ReflTrainer` (`crates/synop-framework/src/distill/refl.rs`)

- **Paper-Zitationen**: **Xu et al. (Tsinghua / Zhipu AI, NeurIPS 2023)** — *ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation* (`arXiv:2304.05977`, ReFL); **Clark et al. (Google DeepMind, ICLR 2024)** — *Directly Fine-Tuning Diffusion Models on Differentiable Rewards* (`arXiv:2309.17400`, DRaFT).
- **Mathematische Zielfunktion**: Propagiert analytische Reward-Gradienten über `DifferentiableReward::score_and_grad` direkt durch die letzten `trunc_backprop_steps` (DRaFT-$K$) zurück und kombiniert $-w_r \nabla_{\hat{v}} R$ mit vortrainierten Geschwindigkeits-/Rausch-Anker-MSE-Gradienten aus `refl_direct_reward_loss`.
- **Objekte**: `DifferentiableReward`-Trait, `ReflConfig`, `ReflTrainer<P: PolicyBackend>`.
- **Warum `distill::`**: Nutzt direkte analytische Differentiation durch ein differenzierbares Reward-Modell plus Anker-Regression statt stochastischer RL-Policy-Gradienten oder Importance Sampling.
- **FFI-Freigabe**: `synop_rl_refl_direct_reward_loss`, `synop_rl_refl_trainer_{new,step,free}` (`SynopReflTrainerHandle`, `SynopRlReflConfig`).

---

## 7. Modul IV: `rl::` — Reines Reinforcement Learning (15 Live-Trainer über 8 Domänen)

### 7.1 LLM On-Policy Policy-Gradienten, Agentisches RLVR & Cascade RL (4 Trainer)

#### Trainer 17 — `PpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/ppo.rs`)
- **Paper-Zitationen**: PPO (Schulman et al., 2017, `arXiv:1707.06347`); GAE (Schulman et al., ICLR 2016, `arXiv:1506.02438`); InstructGPT RLHF (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`).
- **Mathematische Zielfunktion**: Formt Token-Rewards $r_t = -\beta_{\text{kl}} \widehat{\mathrm{KL}}_t + \mathbf{1}_{t=T-1} R_{\text{seq}}$, berechnet normalisierte sequenzweise `GaeEstimator`-Advantages und Value-Ziele $R_t$ und führt `ppo_epochs` Iterationen zur Minimierung von $\mathcal{L}_{\text{PPO}} + c_{\text{vf}} \cdot \frac{1}{2T}\sum_t (V_\theta(s_t) - R_t)^2$ aus.
- **Objekte**: `PpoConfig`, `PpoTrainer<P: PolicyBackend>` (mit optionalem `ReferencePolicy`, `WeightSyncPort`, `Callback`).
- **Warum `rl::`**: Kanonisches On-Policy-Actor-Critic-RLHF mit Online-Rollouts, Critic-Value-Regression und GAE.
- **FFI-Freigabe**: `synop_rl_ppo_trainer_{new,step,free}` (`SynopPpoTrainerHandle`, `SynopRlPpoConfig`).

#### Trainer 18 — `GrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/grpo.rs`)
- **Paper-Zitationen**: DeepSeekMath (`arXiv:2402.03300`), DeepSeek-R1 (`arXiv:2501.12948`), Dr. GRPO (`arXiv:2503.20783`), DAPO (`arXiv:2503.14476`), RLOO (`arXiv:2402.14740`), CISPO / MiniMax-M1 (`arXiv:2506.13585`), GSPO (`arXiv:2507.18071`).
- **Mathematische Zielfunktion**: Generiert `group_size` Rollouts pro Prompt, verwirft optional Gruppen mit Varianz null (`drop_zero_std_groups` bei $\sigma_g < 10^{-6}$, DAPO Dynamic Sampling), berechnet gruppenrelative Advantages (`GrpoAdvantageKind::{StandardGrpo, DrGrpo, Rloo}`) und führt `ppo_epochs` maskierte Surrogat-Schritte über `surrogate_policy_loss_masked` (`PpoClip`, `Cispo` oder `Gspo`) aus. Unterstützt `Tokens`-, `Agentic`-, `Denoising`-, `Video`- und `AudioLm`-Payloads einheitlich.
- **Objekte**: `GrpoAdvantageKind`, `GrpoConfig`, `GrpoTrainer<P: PolicyBackend>` (`train_step`, `train_prompt_batches`, optional `CheckpointPort` & `WeightSyncPort`).
- **Warum `rl::`**: Critic-freie gruppenrelative Online-RLVR-Policy-Optimierung.
- **FFI-Freigabe**: `synop_rl_grpo_trainer_{new,step,free}` (`SynopGrpoTrainerHandle`, `SynopRlGrpoConfig`) sowie `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

#### Trainer 19 — `AgenticGrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/agentic_grpo.rs`)
- **Paper-Zitationen**: **Jin et al. (UIUC et al., 2025)** — *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning* (`arXiv:2503.09516`); **Feng et al. (ByteDance Seed, 2025)** — *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs* (`arXiv:2504.11536`); DAPO (`arXiv:2503.14476`); CISPO (`arXiv:2506.13585`); GSPO (`arXiv:2507.18071`).
- **Mathematische Zielfunktion**: Erweitert GRPO auf Multi-Turn-Tool-Use und Multi-Agenten-Rollengraphen (`AgenticTrajectory`):
  1. **Staleness- / Policy-Lag-Schutz**: Filtert Trajektorien, deren Generationsverzögerung $\text{gen}_{\text{policy}} - \text{gen}_{\text{traj}} > \text{max\_policy\_lag}$ überschreitet.
  2. **Strikte Umgebungs-Token-Maskierung**: Erzwingt exakt `0.0` Loss und Gradient auf `<tool_response>`-Tokens (`loss_mask[t] == 0`).
  3. **Hierarchische Prozess- + Ergebnis-Kreditzuweisung**: Berechnet rückwärts diskontierte Prozess-Returns pro Turn $G_k^{\text{turn}} = r_k^{\text{turn}} + \gamma_{\text{turn}} G_{k+1}^{\text{turn}}$ über `turn_spans()` und weist jedem aktiven Token in Turn $k$ den kombinierten Advantage $\hat{A}_{k,t} = \hat{A}_{\text{outcome}} + w_{\text{turn}} G_k^{\text{turn}}$ zu, optimiert mit DAPO Clip-Higher (`clip_low = 0.2, clip_high = 0.28`) und wählbarem `SurrogateObjective`.
- **Objekte**: `AgenticGrpoConfig`, `AgenticGrpoTrainer<P: PolicyBackend>` (`train_step`, `train_prompt_batches`), protokolliert `agentic/{active_token_fraction,masked_tokens,active_groups,dropped_zero_std_groups,dropped_stale_samples,mean_turns,max_policy_lag,unique_roles}`.
- **Warum `rl::`**: Umgebungsinteraktives Multi-Turn-Agentic-RLVR mit Off-Policy-Lag-Schutz und Prozess-Reward-Kreditzuweisung.
- **FFI-Freigabe**: Rust-nativer zustandsbehafteter Orchestrator in `synop-framework::rl`; die zugrunde liegenden maskierten Surrogat-Kernel (`synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`) sind in der C99-FFI freigegeben.

#### Trainer 20 — `CascadeRlOrchestrator` (`crates/synop-framework/src/rl/trainers/llm/cascade_rl.rs`)
- **Paper-Zitation**: **Wang et al. (Shanghai AI Laboratory, 2025)** — *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (`arXiv:2508.18265`, Cascade RL).
- **Mathematische Zielfunktion**: Orchestriert eine zweistufige Grob-zu-Fein-RL-Pipeline unter einem einzelnen kumulativen KL-Budget $B_{\text{total}}$:
  1. **Stufe 1 (`CascadeRlStage::OfflinePreference`)**: Ruft `alignment::losses::dpo_loss` auf und verbucht gleichzeitig den KL-Verbrauch pro Schritt über `kl_divergence`.
  2. **Explizite KL-Budget-Übergabe (`CascadeKlHandoff`)**: Ausgelöst durch `CascadeTransitionPolicy::{Either, Both}` anhand von `min_offline_steps`, `target_margin`, `max_offline_steps` oder dem Stufe-1-KL-Limit $B_{\text{total}} \cdot f_{\text{off}}$ (oder manuell über `force_transition_to_online`). Überträgt $B_{\text{on}} = \max(0, B_{\text{total}} - \mathrm{KL}_{\text{off}})$ und verschärft die anfängliche Stufe-2-Strafe $\beta_{\text{on}} = \min\!\bigl(\beta_{\max},\, \beta_{\text{init}} \cdot \frac{B_{\text{on,nom}}}{\max(B_{\text{on}}, 10^{-6})}\bigr)$, wann immer Stufe 1 überzieht.
  3. **Stufe 2 (`CascadeRlStage::OnlineGrpo`)**: Führt `grpo_loss_masked` (Standard oder Dr. GRPO) mit dynamischer $\beta_{\text{on}}$-Verschärfung aus, sobald das verbleibende Budget unter $0.5 B_{\text{on}}$ fällt.
- **Objekte**: `CascadeRlStage`, `CascadeTransitionPolicy`, `CascadeRlConfig`, `CascadeKlHandoff`, `CascadeOfflineStepOutput`, `CascadeOnlineStepOutput`, `CascadeRlTelemetry`, `CascadeRlOrchestrator` (`step_offline_preference`, `force_transition_to_online`, `step_online_grpo`, `telemetry`).
- **Warum `rl::`**: Steuert ein durchgängiges Online-RL-Curriculum, dessen KL-budgetierter Zustandsautomat Online-GRPO in Stufe 2 antreibt.
- **FFI-Freigabe**: Rust-nativer Orchestrator über FFI-freigegebenem `synop_rl_dpo_loss` und `synop_rl_grpo_loss_ex`.

---

### 7.2 Bild- & Video-Diffusions-/Flow-RL (2 Trainer)

#### Trainer 21 — `FlowGrpoTrainer` & GRPO-Guard (`crates/synop-framework/src/rl/trainers/diffusion/flow_grpo.rs`)
- **Paper-Zitationen**: **Black et al. (UC Berkeley, ICLR 2024)** — *Training Diffusion Models with Reinforcement Learning* (`arXiv:2305.13301`, DDPO); **Liu et al. (NeurIPS 2025)** — *Flow-GRPO: Training Flow Matching Models via Online RL* (`arXiv:2505.05470`); **Xue et al. (2025)** — *DanceGRPO: Unleashing GRPO on Visual Generation* (`arXiv:2505.07818`); **Wang et al. (2025)** — *GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping* (`arXiv:2510.22319`).
- **Mathematische Zielfunktion**: Optimiert 5D-`[B, T, C, H, W]`-`DenoisingTrajectory`-Rollouts über `ddpo_flow_grpo_loss` mit optionaler Verstärkung früher bis mittlerer Video-Schritte (`video_early_step_boost`). Ist `GrpoGuardConfig` angehängt (`with_grpo_guard`), wird pro Gruppe und Zeitschritt die gruppenübergreifende Log-Ratio-Varianz $\sigma_t = \sqrt{\operatorname{Var}_g(\delta_t) + \epsilon_v}$ berechnet, der Regulierungsskalierer $s_t = \max(1, \sigma_t / \sigma_{\text{target}})$ (oder stets $s_t = \sigma_t / \sigma_{\text{target}}$ bei `always_normalize = true`) bestimmt, das regulierte Ratio $\tilde{r}_i = \operatorname{clip}(\exp(\delta_i / s_t), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$ gebildet und die exakte Kettenregel-Gradientenskalierung $-w_t r_i \hat{A}_i / s_t$ angewendet, um implizite Reward-Überoptimierung über Rauschschritte hoher Varianz zu verhindern.
- **Objekte**: `GrpoGuardConfig`, `GrpoGuardRatioOutput`, `grpo_guard_regulated_ratio`, `FlowGrpoConfig`, `FlowGrpoTrainer<P: PolicyBackend>`.
- **Warum `rl::`**: Online-SDE-Policy-Gradient-RL über mehrstufige Entrauschungs-MDPs.
- **FFI-Freigabe**: `synop_grpo_guard_regulated_ratio` (`SynopGrpoGuardConfig`, `SynopGrpoGuardResult`), `synop_rl_ddpo_flow_grpo_loss`, `synop_rl_flow_grpo_trainer_{new,step,free}` (`SynopFlowGrpoTrainerHandle`, `SynopRlFlowGrpoConfig`).

#### Trainer 22 — `VideoGrpoTrainer` (`crates/synop-framework/src/rl/trainers/video/video_grpo.rs`)
- **Paper-Zitationen**: DanceGRPO (`arXiv:2505.07818`), Diffusion Forcing (`arXiv:2407.01392`).
- **Mathematische Zielfunktion**: Bewertet `VideoTrajectory`-Chunks mit geformtem Reward $r_{\text{shaped}} = r_{\text{raw}} - \mathcal{L}_{\text{temp}}(\text{frame\_latents}; w_{\text{smooth}}, w_{\text{flicker}})$ (`video_temporal_consistency_loss`), normalisiert Gruppen-Advantages (`StandardGrpo`/`DrGrpo`/`Rloo`) und aktualisiert Chunk-Log-Wahrscheinlichkeiten über `ddpo_flow_grpo_loss`, wobei `early_chunk_weight` frühe Layout-/Bewegungs-Chunks betont.
- **Objekte**: `VideoGrpoConfig`, `VideoGrpoTrainer<P: PolicyBackend>`.
- **Warum `rl::`**: Gruppenrelatives Online-RL mit raumzeitlichem Reward-Shaping über Videogenerierungs-Trajektorien.
- **FFI-Freigabe**: `synop_rl_video_grpo_trainer_{new,step,free}` (`SynopVideoGrpoTrainerHandle`, `SynopRlVideoGrpoConfig`).

---

### 7.3 Audio-Sprachmodell-RL (1 Trainer)

#### Trainer 23 — `AudioLmGrpoTrainer` (`crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`)
- **Paper-Zitationen**: DeepSeekMath (`arXiv:2402.03300`), SpeechAlign (`arXiv:2404.05600`).
- **Mathematische Zielfunktion**: Formt mehrachsige Sprach-Rewards mit Duplex-Sprechgeschwindigkeits-Strafe $r = r_{\text{raw}} - w_{\text{align}} \mathcal{L}_{\text{align}}(\text{alignment\_spans})$, berechnet Gruppen-Advantages und wendet `rvq_multi_codebook_grpo_loss` mit separatem `text_weight` und Codebook-individuellen `codebook_weights` an. Enthält zudem `negative_wer_reward(reference_words, hypothesis_words)`, das die exakte Levenshtein-Worteditierdistanz $-\mathrm{edit\_dist}(R, H) / \max(|R|, 1) \in (-\infty, 0]$ für verifizierbares ASR-/TTS-RLVR berechnet.
- **Objekte**: `AudioLmGrpoConfig`, `negative_wer_reward`, `AudioLmGrpoTrainer<P: PolicyBackend>`.
- **Warum `rl::`**: Gruppenrelative Online-Policy-Optimierung über gemeinsame Text- + Multi-Codebook-RVQ-Aktionsströme.
- **FFI-Freigabe**: `synop_negative_wer_reward`, `synop_rl_rvq_multi_codebook_grpo_loss`, `synop_rl_audio_text_alignment_loss`, `synop_rl_audio_lm_grpo_trainer_{new,step,free}` (`SynopAudioLmGrpoTrainerHandle`, `SynopRlAudioLmGrpoConfig`).

---

### 7.4 Allgemeines On-/Off-Policy-Regelungs-RL (3 Trainer)

#### Trainer 24 — `EnvPpoTrainer` (`crates/synop-framework/src/rl/trainers/control/env_ppo.rs`)
- **Paper-Zitationen**: PPO (`arXiv:1707.06347`), GAE (`arXiv:1506.02438`).
- **Mathematische Zielfunktion**: Sammelt `rollout_steps * num_envs` Übergänge aus einer vektorisierten `VecEnv`, bootstrappt nicht-terminale Endwerte $V(s_T)$ für exakte umgebungsindividuelle `GaeEstimator`-Advantages und Returns und führt `ppo_epochs` geclippte Surrogat- + Critic-MSE-Updates über `ControlActorCritic` aus.
- **Objekte**: `ActorCriticAction`, `ActorCriticEval`, `ControlActorCritic`-Trait, `EnvPpoConfig`, `EnvPpoTrainer<A: ControlActorCritic, E: VecEnv>`.
- **Warum `rl::`**: Klassisches vektorisiertes On-Policy-Actor-Critic-Umgebungs-RL.
- **FFI-Freigabe**: `synop_rl_env_ppo_trainer_{new,step,free}` (`SynopEnvPpoTrainerHandle`, `SynopRlEnvPpoConfig`).

#### Trainer 25 — `SacTrainer` (`crates/synop-framework/src/rl/trainers/control/sac.rs`)
- **Paper-Zitationen**: **Haarnoja et al. (UC Berkeley, ICML 2018)** — *Soft Actor-Critic* (`arXiv:1801.01290`); **Haarnoja et al. (2018)** — *Soft Actor-Critic Algorithms and Applications* (`arXiv:1812.05905`); **Fujimoto et al. (ICML 2018)** — Twin Clipped Q (`arXiv:1802.09477`); **Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`).
- **Mathematische Zielfunktion**: Off-Policy-Kontinuierliche-Regelung maximaler Entropie mit geclippten Zwillings-Ziel-Critics $y = r + \gamma (1 - d) \bigl(\min(Q_{\bar{1}}, Q_{\bar{2}})(s', a') - \alpha \log \pi(a' \mid s')\bigr)$, `sac_critic_loss` mit PER-Prioritäts-Updates, `sac_actor_loss`, automatischer dualer Temperaturaktualisierung auf $\log \alpha \in [-10, 4]$ (`sac_alpha_loss`) und Polyak-Ziel-Updates $\bar{\theta} \leftarrow \tau \theta + (1 - \tau)\bar{\theta}$.
- **Objekte**: `SacActorSample`, `SacAgentBackend`-Trait, `SacConfig`, `SacTrainer<A: SacAgentBackend, E: Env, B: ReplayBuffer>`.
- **Warum `rl::`**: Off-Policy-Maximum-Entropie-Actor-Critic-Regelung mit Replay-Speicher.
- **FFI-Freigabe**: `synop_rl_sac_{critic,actor,alpha}_loss`, `synop_rl_sac_trainer_{new,step,free}` (`SynopSacTrainerHandle`, `SynopRlSacConfig`).

#### Trainer 26 — `DqnTrainer` (`crates/synop-framework/src/rl/trainers/control/dqn.rs`)
- **Paper-Zitationen**: **van Hasselt, Guez & Silver (DeepMind, AAAI 2016)** — *Deep Reinforcement Learning with Double Q-learning* (`arXiv:1509.06461`); **Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`).
- **Mathematische Zielfunktion**: Linear annealte $\epsilon$-greedy-Exploration mit Double-DQN-Zielentkopplung (Online-Argmax-Auswahl, bewertet durch das Zielnetzwerk):
  $$y = r + \gamma (1 - d)\, Q_{\text{target}}\!\left(s',\, \arg\max_{a'} Q_{\text{online}}(s', a')\right)$$
  Minimiert IS-gewichtetes `double_dqn_huber_loss`, aktualisiert PER-Prioritäten aus TD-Fehlern und synchronisiert Zielnetzwerke alle `target_update_every` Gradientenschritte (`target_tau == 1.0` als harte Kopie oder weiches Polyak-Update).
- **Objekte**: `DqnAgentBackend`-Trait, `DqnConfig`, `DqnTrainer<A: DqnAgentBackend, E: Env, B: ReplayBuffer>`.
- **Warum `rl::`**: Diskrete wertbasierte Off-Policy-TD-Regelung.
- **FFI-Freigabe**: `synop_rl_double_dqn_huber_loss`, `synop_rl_dqn_trainer_{new,step,free}` (`SynopDqnTrainerHandle`, `SynopRlDqnConfig`).

---

### 7.5 Multi-Agenten-CTDE-RL (1 Trainer)

#### Trainer 27 — `MappoTrainer` (`crates/synop-framework/src/rl/trainers/multi_agent/mappo.rs`)
- **Paper-Zitation**: **Yu et al. (Tsinghua / UC Berkeley, NeurIPS 2022)** — *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (`arXiv:2103.01955`).
- **Mathematische Zielfunktion**: Implementiert Centralized Training, Decentralized Execution (CTDE): Jeder Agent $i$ wählt Aktionen ausschließlich anhand der lokalen Beobachtung $o_i$, während sein Critic $V_i(s_{\text{global}})$ schätzt, wenn `use_centralized_critic = true` (MAPPO), bzw. $V_i(o_i)$ bei `false` (IPPO). Unterstützt kooperative / gemischt-motivierte Reward-Mischung $r_i^{\text{blend}} = w r_i + (1 - w) r_{\text{team}}$, agentenindividuelles GAE mit zentralisiertem Value-Bootstrapping, `ppo_clip_loss_masked` und optionale Publikation über `WeightSyncPort`.
- **Objekte**: `MappoConfig`, `MappoTrainer<A: MultiAgentActorCritic, E: MultiAgentEnv>`.
- **Warum `rl::`**: On-Policy-Multi-Agenten-Actor-Critic-RL über simultane Multi-Agenten-Umgebungen.
- **FFI-Freigabe**: Rust-nativer Trainer in `synop-framework::rl`, aufgebaut über FFI-freigegebenem `ppo_clip_loss_masked` und `GaeEstimator`.

---

### 7.6 Modellbasiertes Weltmodell-RL (1 Trainer)

#### Trainer 28 — `DreamerTrainer` (`crates/synop-framework/src/rl/trainers/world/dreamer.rs`)
- **Paper-Zitationen**: **Hafner et al. (Google DeepMind, 2023 / Nature 2025)** — *Mastering Diverse Domains through World Models* (`arXiv:2301.04104`, DreamerV3); **Sutton (ACM SIGART Bulletin, 1991)** — *Dyna* (`DOI: 10.1145/122344.122377`).
- **Mathematische Zielfunktion**: Wechselt zwischen (1) Sammlung realer Umgebungsdaten über `WorldModelBackend::act_real`, (2) Weltmodell-Training auf Replay-Batches für latente Dynamik, Rekonstruktion, Reward und Fortsetzung (`WorldModelUpdateStats` mit Free-Bits-`world_dynamics_kl_loss`), (3) latenten Imaginations-Rollouts der Länge `imagination_horizon` und (4) Actor-Critic-Updates innerhalb der Imagination mittels `dreamer_lambda_returns` und Advantages $\hat{A}_t = R_t^\lambda - V(z_t)$.
- **Objekte**: `DreamerConfig`, `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`.
- **Warum `rl::`**: Modellbasiertes RL zur Optimierung von Actor-Critic-Verhalten innerhalb gelernter latenter Weltmodell-Imagination.
- **FFI-Freigabe**: `synop_rl_dreamer_lambda_returns`, `synop_rl_world_dynamics_kl_loss`, `synop_rl_symlog`, `synop_rl_symexp`, `synop_rl_dreamer_trainer_{new,step,free}` (`SynopDreamerTrainerHandle`, `SynopRlDreamerConfig`).

---

### 7.7 Robotik- & VLA-Aktions-Chunk-/Flow-RL (3 Trainer)

#### Trainer 29 — `RoboticsChunkPpoTrainer` (`crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`)
- **Paper-Zitationen**: **Zhao et al. (Stanford / UC Berkeley, RSS 2023)** — *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (`arXiv:2304.13705`, ACT Action Chunking); PPO (`arXiv:1707.06347`); Dyna (`DOI: 10.1145/122344.122377`).
- **Mathematische Zielfunktion**: Führt Receding-Horizon-`[horizon * action_dim]`-Aktions-Chunk-Rollouts mit deterministischer physikalischer Sicherheitsprojektion aus (`clamp_action_chunk_safe`: erzwingt Gelenkgrenzen $[l_d, h_d]$ sowie das aufeinanderfolgende Änderungsraten-Limit $|a_{t,d} - a_{t-1,d}| \le \Delta_{\max}$, bewertet bei Klemmung die exakte ausgeführte Log-Wahrscheinlichkeit neu und formt den Reward $r_{\text{shaped}} = r - c_{\text{safe}} \cdot N_{\text{viol}}$). Verankert Policy-Updates über `kl_beta` an einer vortrainierten VLA-/BC-Referenz-Policy und mischt optional synthetische Dyna-/World-Action-Model-Chunks (`ChunkWorldImaginer`) mit segmentiertem GAE und Gradientengewicht $w_{\text{imag}} / (1 + w_{\text{imag}})$ bei.
- **Objekte**: `clamp_action_chunk_safe`, `RoboticsChunkPpoConfig`, `RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`.
- **Warum `rl::`**: Receding-Horizon-On-Policy-Robotik-PPO mit Sicherheitsbeschränkungen und Dyna-Imaginationsmischung.
- **FFI-Freigabe**: Rust-nativer Trainer in `synop-framework::rl`, aufgebaut über FFI-freigegebenem `ppo_clip_loss_masked` und `GaeEstimator`.

#### Trainer 30 — `ReinFlowTrainer` (`crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`)
- **Paper-Zitation**: **Zhang et al. (NeurIPS 2025)** — *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* (`arXiv:2505.22094`).
- **Mathematische Zielfunktion & exakte analytische Gradienten**:
  Überführt eine deterministische $K$-stufige Flow-Matching-ODE-Policy in eine zeitdiskrete Gaußsche SDE, indem lernbares Schrittrauschen $\sigma_{k,d} = \exp(\log \sigma_{k,d})$ (begrenzt auf `min_log_sigma..=max_log_sigma`) eingespeist wird:
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \left[-\frac{1}{2}\sum_{d=0}^{D-1} \left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right)\right]$$
  $$H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1} \left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right), \qquad \mathcal{L} = -\min(r\hat{A}, \tilde{r}\hat{A}) - c_{\text{ent}} H(\pi_\theta) + \beta_{\text{kl}} \widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
  Berechnet exakte analytische Gradienten sowohl bzgl. der Flow-Mittelwerte als auch des Explorationsrauschens:
  $$\frac{\partial \mathcal{L}}{\partial \mu_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta} \cdot \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \mathcal{L}}{\partial \log \sigma_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta}\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1\right) - c_{\text{ent}}$$
- **Objekte**: `ReinFlowConfig`, `ReinFlowStepOutput`, `ReinFlowTrajectoryInput<'a>`, `ReinFlowGroupReport`, `reinflow_gaussian_log_prob`, `reinflow_step_loss`, `ReinFlowTrainer` (`step_trajectory` für PPO, `step_group` für gruppenrelatives GRPO / Dr. GRPO).
- **Warum `rl::`**: Online-SDE-Policy-Gradient-RL zur direkten Feinabstimmung mehrstufiger Flow-Matching-Robotik-/VLA-Policies.
- **FFI-Freigabe**: `synop_reinflow_step_loss` (`SynopReinFlowConfig`, `SynopReinFlowResult`).

#### Trainer 31 — `FlowQlearningTrainer` (`crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`)
- **Paper-Zitationen**: **Park, Li & Levine (UC Berkeley, ICML 2025)** — *Flow Q-Learning* (`arXiv:2502.02538`, FQL); **Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`).
- **Mathematische Zielfunktion (Zero-BPTT-3-Term-Update)**:
  Eliminiert instabile Backpropagation durch mehrstufige Flow-ODEs mittels dreier simultaner Terme:
  1. **Mehrstufiger Flow-BC-Loss** (mittels `flow_bc_interpolant` $a_t = (1-t)a_0 + t a_1$): $\mathcal{L}_{\text{bc}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2$, Gradient $\frac{2 w_{\text{bc}}}{D}(v_\theta - (a_1 - a_0))$.
  2. **Bellman-TD-Critic-Loss**: $y = r + \gamma(1-d)Q_{\bar{\psi}}(s', a')$, $\mathcal{L}_q = (Q_\psi - y)^2$, Gradient $2 w_q (Q_\psi - y)$.
  3. **Einstufiger destillierter Actor-Loss (ohne ODE-Backprop)**:
     $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{\text{1step}}) + \frac{\alpha_{\text{distill}}}{D}\|a_{\text{1step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2, \qquad \frac{\partial \mathcal{L}_{\text{tot}}}{\partial a_{\text{1step}, i}} = w_a\!\left(-\frac{\partial Q_\psi}{\partial a_i} + \frac{2\alpha_{\text{distill}}}{D}(a_{\text{1step}, i} - a_{\text{flow}, i})\right)$$
- **Objekte**: `FlowQlearningConfig`, `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `flow_bc_interpolant`, `fql_step`, `FlowQlearningTrainer` (`step_fql`, `step_fql_batch`).
- **Warum `rl::`**: Off-Policy- / Offline-zu-Online-Q-Learning-Actor-Critic zur Optimierung ausdrucksstarker Flow-Policies über Bellman-Backups.
- **FFI-Freigabe**: `synop_fql_step` (`SynopFqlConfig`, `SynopFqlResult`).

---

## 8. Kalibrierte System-1-Entscheidungen (`synop-serve::exec::decision`) & Schicht-6-RLCD (`synop-framework::rl::calibrated_decision`)

**Verifizierte Forschungspapiere**:
- **Gneiting & Raftery (Journal of the American Statistical Association, 2007)** — *Strictly Proper Scoring Rules, Prediction, and Estimation* (`DOI: 10.1198/016214506000001437`)
- **Guo, Pleiss, Sun & Weinberger (Cornell, ICML 2017)** — *On Calibration of Modern Neural Networks* (`arXiv:1706.04599`)
- **Geifman & El-Yaniv (Technion, NeurIPS 2017)** — *Selective Classification for Deep Neural Networks* (`arXiv:1705.08500`)

### 8.1 Reine Schicht-5-Inferenzlaufzeit (`crates/synop-serve/src/exec/decision.rs`)

Schicht 5 eliminiert den autoregressiven Verbalisierungsaufwand, indem begrenzte Kandidatenmengen in einen präfixfreien Trie kompiliert, Kandidaten in $O(1)$ mit null zusätzlichen Decode-Schritten (Single-Token-Fast-Path) oder einmal pro geteilter Präfixkante (Multi-Token-Pfad) bewertet, Wahrscheinlichkeiten mittels gedämpften Newton-Raphson-Temperature-Scalings kalibriert und Abstentions-Gates der selektiven Klassifikation durchgesetzt werden, bevor System-2-Deliberation aufgerufen wird. Schicht 5 importiert keinerlei Schicht-6-Module.

| Rust-Objekt | Mathematischer / algorithmischer Mechanismus | Rolle & FFI-Freigabe |
| :--- | :--- | :--- |
| `TrieNode`, `CandidateScoreVector`, `CandidateSuffixTrie` | Arena-allokierter präfixfreier Trie (`nodes[0]` = Wurzel, Elternindex stets `<` Kindindex). `from_candidates` lehnt Überlappungen ab; `from_candidates_with_eos` hängt `eos_token_id` in $O(\sum_k |c_k|)$ an strikte Präfixe an. Der Single-Token-Fast-Path (`score_single_token_logits`) berechnet exaktes `f64` $\ell_k = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$; der Multi-Token-Pfad (`score_trie_log_probs`) fragt `node_log_probs(parent, tok)` höchstens einmal pro Trie-Kante ab und summiert $\ell_k = \sum_{e \in \text{path}(k)} \log P(e)$. Gibt `probabilities`, `confidence` ($\max_k p_k$), `margin` ($p_{(1)} - p_{(2)}$), `entropy` ($-\sum_k p_k \ln p_k$) und `normalized_entropy` ($H / \ln K \in [0, 1]$) aus. | Exaktes Kandidaten-Scoring ohne Verbalisierungsaufwand. FFI: `synop_serve_score_decision_candidates`. |
| `DecisionPrimitive`, `BinaryDecision`, `ChoiceDecision`, `OrdinalScoreDecision`, `DecisionOutput`, `evaluate_from_candidate_log_scores` | Stark typisierte Schemata: `Binary` (`verdict = p_pos >= p_neg`), `Choice` ($K \ge 2$) und `OrdinalScore` ($K \ge 2$ endliche Rubrikstufen $\ell_k$ mit exaktem $\mathbb{E}[L] = \sum_k \ell_k p_k$, $\operatorname{Var}(L) = \sum_k p_k(\ell_k - \mathbb{E}[L])^2$, $\sigma_L = \sqrt{\operatorname{Var}(L)}$). | Typisierte Entscheidungsurteile & Unsicherheitsstatistiken. FFI: `synop_serve_score_decision_candidates` (`SynopServeDecisionSummary`). |
| `CalibrationMetrics` & `compute_calibration_metrics` | Gleich breite Konfidenz-Histogramm-Bins $B_b = [b/M, (b+1)/M)$ (Guo et al., 2017): $\mathrm{ECE} = \sum_b \frac{|B_b|}{N}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$, $\mathrm{MCE} = \max_{b:|B_b|>0}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$, Mehrklassen-$\mathrm{Brier} = \frac{1}{N}\sum_{i,k}(p_{i,k} - \mathbf{1}[k=y_i])^2$ und $\mathrm{NLL}$. | Held-out-Kalibrierungsdiagnostik. FFI: `synop_serve_compute_calibration_metrics` (`SynopServeCalibrationMetrics`). |
| `TemperatureScaler` (`new`, `fit_from_logits`, `apply`, `apply_batch`) | Optimiert $T = e^u$ ($\beta = e^{-u}$, $u \in [-10, 10]$) zur Minimierung der Batch-NLL via gedämpftem Newton-Raphson mit exakten analytischen Ableitungen: $g(u) = \frac{1}{N}\sum_i \beta(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i])$, Fisher-Krümmung $F(u) = \frac{\beta^2}{N}\sum_i \operatorname{Var}_{p_i}(Z_i)$, exakte Hesse-Matrix $H(u) = F(u) - g(u)$, Positiv-Definitheits-Schutz ($\kappa = H$ falls $H > 10^{-8}$, sonst $\max(F, 10^{-6})$), Schrittklemmung $[-4, 4]$ und Armijo-Backtracking-Liniensuche ($c_1 = 10^{-4}$). | Post-hoc-Kalibrierung unter Erhalt der Argmax-Genauigkeit (Guo et al., 2017). FFI: `synop_serve_fit_temperature_newton`. |
| `EscalationReason`, `EscalationDecision`, `EscalationPolicy` | Abstentions-Gate für selektive Klassifikation (Geifman & El-Yaniv, 2017), das 4 orthogonale Schranken prüft: `min_confidence` (`0.70`), `min_margin` (`0.15`), `max_normalized_entropy` (`0.65`) und optional `max_ordinal_std`. Emittiert genau dann `FastAccept`, wenn keine Schranke verletzt ist, sonst `EscalateSystem2 { reasons }`. | System-1-$\to$-System-2-Routing-Policy. FFI: `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`, `SYNOP_SERVE_ESCALATE_*`). |
| `DecisionGateTelemetry`, `DecisionGateTelemetrySnapshot`, `DecisionEvalReport`, `DecisionRuntime` | Lock-freie `AtomicU64`-Audit-Zähler (`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`), zusammengesetzt mit `TemperatureScaler` und `EscalationPolicy` hinter `evaluate_single_token`, `evaluate_trie` und `evaluate_log_scores`. | Produktions-Audit/-Telemetrie & einheitliche Schicht-5-Entscheidungsfassade. |

### 8.2 Schicht-6-RLCD: Eigentliche Bewertungsregeln & baumfaktorisierte Backpropagation (`crates/synop-framework/src/rl/calibrated_decision.rs`)

Während Post-hoc-Temperature-Scaling nur einen einzelnen Skalar $T$ anpasst, trainiert **RLCD (Reinforcement Learning for Calibrated Decisions)** die Policy-Gewichte direkt unter streng eigentlichen Bewertungsregeln (Gneiting & Raftery, 2007), sodass der erwartete Loss genau dann eindeutig minimiert wird, wenn die vorhergesagten Wahrscheinlichkeiten $p_\theta = \operatorname{softmax}(s/\tau)$ der wahren bedingten Ergebnisverteilung $q^*$ entsprechen:

1. **`ProperScoringRule` (`LogScore`, `BrierScore`, `SphericalScore`, `CalibratedHybrid`)**:
   Über skalierte Logits $u = s / \tau$, Wahrscheinlichkeiten $p = \operatorname{softmax}(u)$ und hartes oder weiches Simplex-Ziel $q \in \Delta^{K-1}$ (`DecisionTarget::{Hard, Soft}`):
   - **`LogScore`**: $\mathcal{L}_{\log} = -\sum_k q_k \log p_k$, analytischer Gradient $\frac{\partial \mathcal{L}}{\partial u_i} = p_i - q_i$.
   - **`BrierScore`**: $\mathcal{L}_{\text{Brier}} = \sum_k (p_k - q_k)^2$, exakter Softmax-Jacobi-Gradient $\frac{\partial \mathcal{L}}{\partial u_i} = p_i \bigl(2(p_i - q_i) - \sum_j 2 p_j (p_j - q_j)\bigr)$.
   - **`SphericalScore`**: $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$, exakter Gradient über $\frac{\partial \mathcal{L}}{\partial p_i} = -\frac{q_i - \alpha (p_i / \|p\|_2)}{\|p\|_2}$ ($\alpha = \langle q, p\rangle / \|p\|_2$) verkettet mit der Softmax-Jacobi-Matrix.
   - **`CalibratedHybrid`**: Nicht-negative gewichtete Kombination aller drei eigentlichen Regeln plus dem $C^\infty$-glatten Listwise-Margin-Loss (`TreeListwiseMarginLoss`).
2. **`TreeListwiseMarginLoss`**:
   Definiert den glatten maximalen Konkurrenten-Logit $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$ und wertet $\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}(m + M_{-y} - u_y)$ (sowie die erwartete Margin $\sum_y q_y \mathcal{L}_{\text{margin}}(u, y)$ für weiche Ziele) aus, mit exakten Gradienten $-\sigma(\text{viol})$ auf dem Ziel $y$ und $+\sigma(\text{viol}) \operatorname{softmax}_{k \neq y}(u_k)$ auf den Konkurrenten.
3. **Eingefrorener Referenz-KL-Anker (`CalibratedDecisionObjective`)**:
   Addiert $\beta_{\text{kl}}\,\mathrm{KL}(p_\theta \,\|\, p_{\text{ref}})$ mit $p_{\text{ref}} = \operatorname{softmax}(r / \tau)$ (identisch `0.0` wann immer $s = r + c \mathbf{1}$), mit exaktem Gradienten $\beta_{\text{kl}} p_i \bigl((\log p_i - \log p_{\text{ref}, i}) - \mathrm{KL}\bigr) / \tau$.
4. **Baumfaktorisierte Trie-Kanten-Backpropagation (`calibrated_decision_loss`, `tree_factorized_calibrated_loss`, `tree_factorized_calibrated_soft_loss`, `tree_path_calibrated_step`, `CalibratedDecisionLossOutput`, `CalibratedDecisionStepOutput`)**:
   Da Kandidaten-Pfad-Log-Scores additiv sind ($s_k = \sum_{e \in \text{path}(k)} z_e$), propagiert `tree_path_calibrated_step` exakte kantenweise Gradienten $g_e = \sum_{k:\, e \in \text{path}(k)} \frac{\partial \mathcal{L}}{\partial s_k}$ zurück. Aufgrund der Verschiebungsinvarianz von Softmax ($\sum_k \frac{\partial \mathcal{L}}{\partial s_k} = 0$) **erhält jede geteilte Wurzelpräfixkante automatisch exakt `0.0` Gradient**.
5. **Beschränkte streng eigentliche Online-RLCD-Rewards & Batch-Kalibrierungsauswertung (`rlcd_reward_from_outcome`, `evaluate_calibrated_batch`, `evaluate_calibrated_soft_batch`, `BatchCalibrationStats`)**:
   Bildet kategorische Wahrscheinlichkeiten $p$ und das beobachtete Ergebnis $y$ auf beschränkte streng eigentliche Rewards in $[0, 1]$ ab (`LogScore`: $1 + \frac{\ln\max(p_y, 10^{-12})}{-\ln(10^{-12})}$; `BrierScore`: $1 - \frac{1}{2}\|p - e_y\|_2^2$; `SphericalScore`: $p_y / \|p\|_2$; `CalibratedHybrid`: konvexe Kombination ausschließlich der eigentlichen Terme unter explizitem Ausschluss des Margin-Terms zur Wahrung strikter Eigentlichkeit!).
6. **FFI-Freigabe (`crates/synop-ffi/src/rl/calibrated_masked.rs`)**: `synop_rl_calibrated_decision_loss` (`SynopRlCalibratedLossResult`, `SYNOP_RL_SCORING_*`), `synop_rl_rlcd_reward`.

---

## 9. Gesamtmatrix aller 31 Trainer & verifizierte Bibliographie

### 9.1 Alle 31 Live-Trainer — Taxonomie, Papers & FFI-Paritätsmatrix

| # | Live-Trainer | Modul | Quelldatei | Primärpaper(s) | FFI-Freigabe (`synop-ffi`) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `SftTrainer` | `supervised::` | `supervised/sft.rs` | Ouyang et al. (2022) | RAII-Handle (`synop_rl_sft_trainer_*`) + `synop_rl_sft_masked_ce_loss` |
| 2 | `DpoTrainer` | `alignment::` | `alignment/dpo.rs` | Rafailov (2023); Azar (2024); Mitchell (2023); Meng (2024); Hong (2024); Ethayarajh (2024) | RAII-Handle (`synop_rl_dpo_trainer_{new,step,kto_step,free}`) + `dpo/kto/orpo`-Losses |
| 3 | `RewardTrainer` | `alignment::` | `alignment/reward.rs` | Bradley & Terry (1952); Ouyang et al. (2022) | RAII-Handle (`synop_rl_reward_trainer_*`) + `synop_rl_bradley_terry_reward_loss` |
| 4 | `DiffusionDpoTrainer` | `alignment::` | `alignment/diffusion_dpo.rs` | Wallace et al. (CVPR 2024) | RAII-Handle (`synop_rl_diffusion_dpo_trainer_*`) + `synop_rl_diffusion_dpo_loss` |
| 5 | `AudioLmDpoTrainer` | `alignment::` | `alignment/audio_dpo.rs` | Zhang et al. (NeurIPS 2024, SpeechAlign) | RAII-Handle (`synop_rl_audio_lm_dpo_trainer_*`) |
| 6 | `OpdTrainer` | `distill::` | `distill/opd.rs` | Agarwal (2024, GKD); Gu (2024, MiniLLM); Ko (2024, DistiLLM) | RAII-Handle (`synop_rl_opd_trainer_*`) + `opd_divergence_loss(_ex)` + `opd_hybrid_advantage` |
| 7 | `DepthDistillationTrainer` | `distill::` | `distill/depth_distillation.rs` | Hinton (2015); Elhoushi (2024, LayerSkip); Geiping (2025); Leviathan (2023) | Zustandsloser C99-Kernel (`synop_distill_depth_step`) |
| 8 | `DmdTrainer` | `distill::` | `distill/dmd.rs` | Yin et al. (CVPR 2024, DMD; NeurIPS 2024, DMD2) | RAII-Handle (`synop_rl_dmd_trainer_*`) + 5 DMD-/DMD2-Loss-Kernel |
| 9 | `ScmTrainer` | `distill::` | `distill/scm.rs` | Lu & Song (ICLR 2025, sCM / TrigFlow) | RAII-Handle (`synop_rl_scm_trainer_*`) + `synop_rl_scm_consistency_loss` |
| 10 | `MeanFlowTrainer` | `distill::` | `distill/mean_flow.rs` | Geng et al. (NeurIPS 2025, MeanFlow) | Zustandsloser C99-Kernel (`synop_mean_flow_step`) |
| 11 | `ShortcutScfmTrainer` | `distill::` | `distill/shortcut_scfm.rs` | Frans et al. (ICLR 2025, Shortcut); Yang et al. (2024, CFM) | Zustandsloser C99-Kernel (`synop_shortcut_scfm_step`) |
| 12 | `AudioLmOpdTrainer` | `distill::` | `distill/audio_opd.rs` | Agarwal et al. (2024); Gu et al. (2024) | RAII-Handle (`synop_rl_audio_lm_opd_trainer_*`) |
| 13 | `OfflineStreamingConsistencyTrainer` | `distill::` | `distill/asr_consistency.rs` | Yu et al. (ICLR 2021, Dual-mode ASR) | Rust-nativ (`synop-framework::distill`) |
| 14 | `SelfForcingVideoTrainer` | `distill::` | `distill/self_forcing.rs` | Huang et al. (NeurIPS 2025, Self Forcing); Chen et al. (2024) | RAII-Handle (`synop_rl_self_forcing_video_trainer_*`) |
| 15 | `CausVidWorldDistillTrainer` | `distill::` | `distill/causvid.rs` | Yin et al. (CVPR 2025, CausVid); Huang et al. (2025, Vid2World) | Rust-nativ (`synop-framework::distill`) |
| 16 | `ReflTrainer` | `distill::` | `distill/refl.rs` | Xu et al. (2023, ReFL); Clark et al. (2024, DRaFT) | RAII-Handle (`synop_rl_refl_trainer_*`) + `synop_rl_refl_direct_reward_loss` |
| 17 | `PpoTrainer` | `rl::` | `rl/trainers/llm/ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO); Ouyang (2022) | RAII-Handle (`synop_rl_ppo_trainer_*`) + `synop_rl_ppo_clip_loss` |
| 18 | `GrpoTrainer` | `rl::` | `rl/trainers/llm/grpo.rs` | Shao (2024); DeepSeek-R1 (2025); Liu (2025); Yu (2025); MiniMax (2025); Zheng (2025); Ahmadian (2024) | RAII-Handle (`synop_rl_grpo_trainer_*`) + `grpo/cispo/gspo`-Kernel |
| 19 | `AgenticGrpoTrainer` | `rl::` | `rl/trainers/llm/agentic_grpo.rs` | Jin (2025, Search-R1); Feng (2025, ReTool); Yu (2025); MiniMax (2025); Zheng (2025) | Rust-nativ über maskierte FFI-Kernel (`ppo/cispo/gspo_loss_masked`) |
| 20 | `CascadeRlOrchestrator` | `rl::` | `rl/trainers/llm/cascade_rl.rs` | Wang et al. (2025, InternVL3.5 Cascade RL) | Rust-nativ über FFI `dpo_loss` + `grpo_loss_ex` |
| 21 | `FlowGrpoTrainer` | `rl::` | `rl/trainers/diffusion/flow_grpo.rs` | Black (2024, DDPO); Liu (2025, Flow-GRPO); Xue (2025, DanceGRPO); Wang (2025, GRPO-Guard) | RAII-Handle (`synop_rl_flow_grpo_trainer_*`) + `synop_grpo_guard_regulated_ratio` |
| 22 | `VideoGrpoTrainer` | `rl::` | `rl/trainers/video/video_grpo.rs` | Xue et al. (2025, DanceGRPO); Chen et al. (2024) | RAII-Handle (`synop_rl_video_grpo_trainer_*`) |
| 23 | `AudioLmGrpoTrainer` | `rl::` | `rl/trainers/audio_lm/audio_grpo.rs` | Shao et al. (2024); Zhang et al. (2024) | RAII-Handle (`synop_rl_audio_lm_grpo_trainer_*`) + `synop_negative_wer_reward` |
| 24 | `EnvPpoTrainer` | `rl::` | `rl/trainers/control/env_ppo.rs` | Schulman et al. (2016 GAE; 2017 PPO) | RAII-Handle (`synop_rl_env_ppo_trainer_*`) |
| 25 | `SacTrainer` | `rl::` | `rl/trainers/control/sac.rs` | Haarnoja et al. (ICML 2018; 2018 auto-alpha); Fujimoto (2018); Schaul (2016) | RAII-Handle (`synop_rl_sac_trainer_*`) + `sac_{critic,actor,alpha}_loss` |
| 26 | `DqnTrainer` | `rl::` | `rl/trainers/control/dqn.rs` | van Hasselt et al. (AAAI 2016); Schaul et al. (ICLR 2016) | RAII-Handle (`synop_rl_dqn_trainer_*`) + `synop_rl_double_dqn_huber_loss` |
| 27 | `MappoTrainer` | `rl::` | `rl/trainers/multi_agent/mappo.rs` | Yu et al. (NeurIPS 2022, MAPPO) | Rust-nativ über FFI `ppo_clip_loss_masked` + `gae_advantages` |
| 28 | `DreamerTrainer` | `rl::` | `rl/trainers/world/dreamer.rs` | Hafner et al. (2023/2025, DreamerV3); Sutton (1991, Dyna) | RAII-Handle (`synop_rl_dreamer_trainer_*`) + `dreamer_lambda_returns` + `world_dynamics_kl_loss` |
| 29 | `RoboticsChunkPpoTrainer` | `rl::` | `rl/trainers/robotics/chunk_ppo.rs` | Zhao et al. (RSS 2023, ACT); Schulman (2017); Sutton (1991) | Rust-nativ über FFI `ppo_clip_loss_masked` + `gae_advantages` |
| 30 | `ReinFlowTrainer` | `rl::` | `rl/trainers/robotics/reinflow.rs` | Zhang et al. (NeurIPS 2025, ReinFlow) | Zustandsloser C99-Kernel (`synop_reinflow_step_loss`) |
| 31 | `FlowQlearningTrainer` | `rl::` | `rl/trainers/robotics/flow_qlearning.rs` | Park, Li & Levine (ICML 2025, FQL); Liu et al. (2023) | Zustandsloser C99-Kernel (`synop_fql_step`) |

### 9.2 Vollständige verifizierte Forschungsbibliographie (66 Primärreferenzen)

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
