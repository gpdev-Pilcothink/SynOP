# Encyclopédie des articles de recherche vers l'implémentation — Volume 5 : RL universel (les 31 entraîneurs actifs), alignement de préférences, distillation de connaissances/profondeur et décisions calibrées Système-1 (RLCD)

:::tldr
- **Taxonomie stricte en 4 branches de la Couche 6 (`synop-framework`)** | L'ensemble des **31 entraîneurs actifs** sont partitionnés en quatre modules mutuellement exclusifs sans aucun chevauchement : `supervised::` (**1** entraîneur), `alignment::` (**4** entraîneurs), `distill::` (**11** entraîneurs) et `rl::` (**15** entraîneurs), soutenus par les primitives partagées `rl::space`, `rl::spi`, `rl::advantage`, `rl::losses` et `runtime::`.
- **Décisions calibrées Système-1 en boucle fermée (`synop-serve` + `synop-framework`)** | La Couche 5 (`exec::decision`) assure l'évaluation sans étape supplémentaire sur `CandidateSuffixTrie` sans préfixe, la calibration `TemperatureScaler` par Newton-Raphson amorti et le filtrage par `EscalationPolicy` avec zéro import d'entraînement ; la Couche 6 (`rl::calibrated_decision`) entraîne directement les politiques de décision à l'aide de règles de score strictement propres, de marges lisses par liste, d'un ancrage KL de référence figé et d'une rétropropagation exacte sur les arêtes du trie.
- **Vérification ancrée dans la littérature** | Chaque entraîneur, estimateur d'avantage, noyau de perte, trait SPI, passerelle de synchronisation de poids à l'exécution, primitive de décision de la Couche 5 et symbole FFI C99 (`crates/synop-ffi/src/{rl,rl_trainers,serve/decision}`) est associé un-à-un à sa littérature de recherche primaire vérifiée (**66 références vérifiées**).
:::

---

## 1. Taxonomie stricte en 4 branches de la Couche 6 et architecture de décisions calibrées Système-1

Les pipelines de post-entraînement confondent fréquemment quatre paradigmes d'apprentissage mathématiquement distincts sous un même espace de noms « RL » indifférencié : l'imitation par maximum de vraisemblance (`SFT`), l'optimisation statique de préférences hors ligne (`DPO`/`IPO`/`SimPO`/`ORPO`/`KTO`/`RM`), l'appariement d'enseignant, de vitesse ou de récompense directe (`OPD`/`Depth`/`DMD`/`sCM`/`MeanFlow`/`Shortcut`/`Self-Forcing`/`CausVid`/`ReFL`) et le véritable apprentissage par renforcement interactif par environnement ou rollout (`PPO`/`GRPO`/`Agentic`/`Cascade`/`Flow-GRPO`/`Video-GRPO`/`AudioLM-GRPO`/`DQN`/`SAC`/`MAPPO`/`Dreamer`/`Robotics-Chunk-PPO`/`ReinFlow`/`FQL`).

`synop-framework` impose à la compilation une frontière modulaire stricte en 4 branches (`#![forbid(unsafe_code)]`) aux côtés d'un moteur d'exécution d'inférence de la Couche 5 strictement découplé (`synop-serve::exec::decision`) qui n'importe aucun code d'entraînement de la Couche 6 :

```mermaid
flowchart TD
    FOUND["Fondations partagées Couche 6 : rl::space (Payloads) | rl::spi (Traits & Rejeu) | runtime:: (Reshard, HotSwap, LoRA-Disable Ref, UnifiedHub)"]

    SUP["supervised:: (1 entraîneur actif) | MLE pur CE masqué sur complétion : SftTrainer"]
    ALIGN["alignment:: (4 entraîneurs actifs) | Préférences statiques hors ligne & RM : DpoTrainer | RewardTrainer | DiffusionDpoTrainer | AudioLmDpoTrainer"]
    DIST["distill:: (11 entraîneurs actifs) | Appariement de distribution, vitesse, profondeur & récompense directe : OpdTrainer | DepthDistillationTrainer | DmdTrainer | ScmTrainer | MeanFlowTrainer | ShortcutScfmTrainer | AudioLmOpdTrainer | OfflineStreamingConsistencyTrainer | SelfForcingVideoTrainer | CausVidWorldDistillTrainer | ReflTrainer"]
    RL["rl:: (15 entraîneurs actifs) | RL pur (PG, Cascade, hors politique, MARL, Monde, Diffusion/Audio/Robotique) : PpoTrainer | GrpoTrainer | AgenticGrpoTrainer | CascadeRlOrchestrator | FlowGrpoTrainer | VideoGrpoTrainer | AudioLmGrpoTrainer | EnvPpoTrainer | SacTrainer | DqnTrainer | MappoTrainer | DreamerTrainer | RoboticsChunkPpoTrainer | ReinFlowTrainer | FlowQlearningTrainer"]

    FOUND --> SUP
    FOUND --> ALIGN
    FOUND --> DIST
    FOUND --> RL

    TRIE["Couche 5 : CandidateSuffixTrie (Trie d'arène sans préfixe)"]
    PRIM["Couche 5 : DecisionPrimitive (Binary | Choice | OrdinalScore)"]
    TEMP["Couche 5 : TemperatureScaler (Newton-Raphson sur u = ln T) & CalibrationMetrics"]
    GATE["Couche 5 : EscalationPolicy & DecisionGateTelemetry (Audit atomique)"]
    S1["FastAccept (Verdict Système-1 sans étape supplémentaire)"]
    S2["EscalateSystem2 (Délibération complète / CoT)"]
    RLCD["Couche 6 : rl::calibrated_decision (RLCD score propre + rétroprop. trie)"]
    SYNC["runtime::HotSwapWeightSync & UnifiedHubWeightSync (Basculement atomique)"]

    TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"Toutes les bornes satisfaites"| S1
    GATE -->|"Au moins une borne violée"| S2
    S1 -->|"Issues journalisées & retour du vérificateur"| RLCD
    S2 -->|"Vérité terrain / cibles douces enseignant"| RLCD
    RLCD -->|"Mise à jour de politique calibrée"| SYNC
    RL -->|"Mise à jour de politique en ligne"| SYNC
    SYNC -->|"WeightBank / AdapterSlot mis à jour"| TRIE
```

### Pourquoi chacun des quatre modules est mutuellement exclusif

| Module Couche 6 | Nombre d'entraîneurs actifs | Signal d'apprentissage et structure stochastique | Règle explicite de frontière |
| :--- | :---: | :--- | :--- |
| **`supervised::`** | **1** | Séquences de jetons cibles de vérité terrain ; estimation pure du maximum de vraisemblance (MLE) masquée sur la complétion. | Zéro récompense, zéro paire de préférences, zéro distribution enseignant, zéro ratio d'importance. |
| **`alignment::`** | **4** | Paires de préférences statiques hors ligne $(y_w \succ y_l)$ ou indicateurs binaires non appariés de désirabilité $(y, \pm)$ ainsi que modèles de récompense par paires. | Récompenses implicites sous forme fermée ou vraisemblances de Bradley-Terry ; zéro exploration par rollout en ligne ni amorçage de valeur TD. |
| **`distill::`** | **11** | Logits/log-probabilités denses d'un enseignant, champs vectoriels de critique de score, auto-cohérence de vitesse d'EDO ou fonctions de récompense directement différentiées. | Minimise directement des divergences explicites ou des objectifs de vitesse/récompense par gradients analytiques ; aucune estimation par ratio de vraisemblance REINFORCE/PPO ni critique de valeur MDP. |
| **`rl::`** | **15** | Récompenses scalaires issues de vérificateurs, modèles de récompense ou environnements interactifs ; ratios d'importance de gradient de politique, références de groupe, sauvegardes de Bellman TD ou imagination en modèle du monde latent. | Apprentissage par renforcement pur uniquement (y compris `CascadeRlOrchestrator`, dont l'étape 1 invoque `alignment::losses::dpo_loss` uniquement comme amorçage à chaud sous budget KL vers le GRPO en ligne de l'étape 2). |

---

## 2. Espaces universels, charges utiles, SPI et infrastructure d'exécution partagée

### 2.1 Espaces et charges utiles polymorphes par domaine (`crates/synop-framework/src/rl/space.rs`)

Plutôt que de dupliquer l'infrastructure d'entraînement par modalité, `synop_framework::rl::space` définit une unique hiérarchie de charges utiles fortement typée couvrant les LLM textuels, les agents à outils multi-tours, les latents image/vidéo 5D, les LM vocaux RVQ multi-livres de codes, le contrôle classique, le contrôle multi-agents CTDE, les segments d'actions robotiques et les modèles du monde latents :

| Objet Rust | Rôle et sémantique de domaine | Champs clés / Méthodes auxiliaires |
| :--- | :--- | :--- |
| `ActionSpace` | Descripteur unifié et validé d'espace d'actions couvrant les domaines discret, continu, jetons et latent. | `Discrete(usize)`, `Box { low, high }`, `TokenSequence { vocab_size, max_len }`, `LatentTensor { shape: [usize; 5] }` ; `validate()`, `dim()`. |
| `ObservationSpace` | Descripteur unifié d'espace d'observations prenant en charge les vecteurs, images, vidéos, jetons et dictionnaires multimodaux. | `Vector(usize)`, `Image([C, H, W])`, `Video([T, C, H, W])`, `Tokens { max_len }`, `Hybrid(Vec<String>)` ; `flat_dim()`. |
| `Action` | Action concrète échantillonnée par la politique et transmise à `Env` / `VecEnv` / `MultiAgentEnv`. | `Discrete(usize)`, `Continuous(Vec<f32>)`, `Tokens(Vec<u32>)` ; accesseurs typés `as_discrete`, `as_continuous`, `as_tokens`. |
| `RolloutPrompt` | Entrée de conditionnement transmise à `RolloutBackend::generate`. | `prompt_id`, `text`, `token_ids`, `conditioning` (p. ex., plongements CLIP/T5/UMT5), `ground_truth` (pour les vérificateurs RLVR), `metadata` ; `from_tokens`, `from_conditioning`. |
| `TokenRollout` | Trajectoire mono-tour de jetons LLM / multimodaux pour PPO, GRPO, DPO, OPD, SFT et RM. | `prompt_ids`, `response_ids`, `old_log_probs`, `ref_log_probs`, `values`, `finish_reason`. |
| `AgenticTrajectory` | Trajectoire multi-tours d'utilisation d'outils et de graphe de rôles multi-agents avec masquage explicite de perte et suivi d'obsolescence. | `loss_mask: Vec<u8>` (`1` = jeton d'agent entraînable, `0` = `<tool_response>` masqué), `turn_boundaries`, `turn_rewards`, `agent_roles`, `policy_generation` ; `active_token_count()`, `masked_token_count()`, `turn_spans()`, `num_turns()`. |
| `DenoisingTrajectory` | Trajectoire de diffusion/flux 5D `[B, T, C, H, W]` pour l'image (`T = 1`) ou la vidéo (`T > 1`). | `latent_shape`, `timesteps`, `step_log_probs`, `step_ref_log_probs`, `step_weights`, `pred_velocity_or_eps`, `ref_velocity_or_eps`, `target_velocity_or_eps`, `final_sample`, `prompt_embedding` ; `is_video()`, `num_frames()`, `num_steps()`. |
| `VideoTrajectory` | Trajectoire vidéo native Diffusion Forcing / par segments causaux avec pas de temps par image et télémétrie de scintillement latent. | `latent_shape`, `per_frame_timesteps`, `chunk_boundaries`, `chunk_log_probs`, `chunk_ref_log_probs`, `frame_latents: Vec<Vec<f32>>`, `motion_magnitudes`, `conditioning`, `fps` ; `num_frames()`, `num_chunks()`. |
| `AlignmentSpan` | Intervalle d'alignement temporel texte-audio duplex `[text_start, text_end) <-> [audio_frame_start, audio_frame_end)`. | Structure Copy utilisée par `audio_text_alignment_loss` et `AudioLmGrpoTrainer`. |
| `AudioLmRollout` | Trajectoire conjointe texte + codec vocal RVQ multi-couches (`codebook 0` sémantique, `1..Q-1` acoustique fin). | `text_ids`, `text_old_log_probs`, `text_ref_log_probs`, `codebook_tokens`, `codebook_old_log_probs`, `codebook_ref_log_probs`, `alignment_spans`, `sample_rate_hz`, `frame_rate_hz`, `transcript`, `speaker_embedding` ; `flatten_old_log_probs()`, `flatten_ref_log_probs()`, `duration_sec()`. |
| `EnvTransition` | Transition MDP mono-agent standard $(s, a, r, s', \text{term}, \text{trunc}, \log \pi, V)$. | `done() -> self.terminated \|\| self.truncated`. |
| `MultiAgentStep` / `MultiAgentTransition` | Étape multi-agents CTDE synchrone et transition par agent transportant à la fois `obs` locale et `global_state` centralisé. | `obs_per_agent`, `global_state`, `rewards_per_agent`, `team_reward`, `terminated_per_agent`, `truncated` ; `all_done()`, `any_done()`. |
| `ActionChunkTransition` | Transition de segment d'actions robotique/VLA à horizon fuyant (`[horizon * action_dim]`) avec indicateurs de sûreté et d'imagination. | `action_chunk`, `horizon`, `action_dim`, `ref_log_prob`, `safety_violations`, `is_imagined`. |
| `WorldImaginationRollout` | Rollout latent imaginé au sein d'un modèle du monde (Dreamer / Dyna). | `latent_states`, `actions`, `predicted_rewards`, `predicted_continues`, `values`, `log_probs`. |
| `SamplePayload` & `RolloutSample` | Enveloppe polymorphe par domaine transportant `sample_id`, `group_id` partagé, `payload` et `metadata`. | 8 variantes de charge utile (`Tokens`, `Agentic`, `Denoising`, `Video`, `AudioLm`, `Control`, `ActionChunk`, `WorldImagination`) dotées de constructeurs typés et d'accesseurs `as_*`. |
| `PreferencePair<T>` / `KtoSample<T>` / `SftSample` | Unités de lot d'entraînement hors RL partagées avec `alignment::` et `supervised::`. | `PreferencePair { prompt_id, chosen, rejected }`, `KtoSample { prompt_id, sample, desirable }`, `SftSample { input_ids, target_ids, loss_mask }`. |

### 2.2 Interfaces de fournisseur de services ouvertes (SPI) et tampons de rejeu (`crates/synop-framework/src/rl/spi.rs`)

Tous les entraîneurs sont programmés exclusivement vis-à-vis de traits SPI sûrs pour les objets (`Send + Sync` lorsqu'ils sont partagés entre travailleurs), ce qui permet aux simulateurs externes, moteurs de rollout vLLM/SGLang distants, serveurs de vérificateurs et rappels FFI personnalisés de se brancher sans couplage aux détails internes de SynOP :

- **SPI de récompense et de rollout** :
  - `RewardOutcome` (`score: f32`, `breakdown: BTreeMap<String, f32>`), `RewardFn` (`name`, `score`), `CompositeReward` (somme pondérée avec garde automatique contre les valeurs non finies et décomposition hiérarchique par points des métriques), `FnReward<F>` (adaptateur de fermeture).
  - `RolloutBackend` (`generate(prompts, group_size)`), `ReferencePolicy` (`ref_log_probs(samples)`), `TeacherPolicy` (`teacher_log_probs(samples)`), `PolicyBackend` (`compute_log_probs`, `compute_values`, `apply_step`, `weight_generation`, `snapshot_params`).
  - `WeightSyncReceipt` (`generation`, `synced_tensors`, `backend_tag`) & `WeightSyncPort` (`sync_weights`).
- **SPI de distillation générative** :
  - `GeneratorBackend` (`generate(noise, conditioning, timestep)`, `apply_generator_step`, `weight_generation`, `snapshot_params`) pour les générateurs élèves en 1 étape ou peu d'étapes (`DmdTrainer`, `ScmTrainer`, `SelfForcingVideoTrainer`).
  - `ScoreCriticBackend` (`predict_real_score`, `predict_fake_score`, `update_fake_score`, ainsi que `gan_logit` et `update_gan_critic` optionnels pour DMD2).
- **SPI de contrôle, MARL, modèles du monde et robotique** :
  - `EnvStep`, `Env`, `VecEnv`, `SyncVecEnv` (élève `Vec<Box<dyn Env>>` en `VecEnv` avec réinitialisation automatique déterministe tout en préservant l'observation terminale `step.obs` pour un amorçage exact).
  - `WorldModelUpdateStats` (`dynamics_kl`, `recon_loss`, `reward_loss`, `continue_loss`, `grad_norm`) & `WorldModelBackend` (`update_world_model`, `imagine_rollouts`, `update_actor_critic_imagined`, `act_real`).
  - `MultiAgentEnv` (`reset_multi`, `step_multi`) & `MultiAgentActorCritic` (`act`, `central_value`, `evaluate`, `update_batch`, `update_agent` par défaut).
  - `ActionChunkEnv` (`action_bounds`, `max_action_delta`, `reset_chunk`, `step_chunk`), `ActionChunkPolicy` (`act_chunk`, `value`, `evaluate_chunk`, `update_chunk_policy`), `ChunkWorldImaginer` (`imagine_chunk_transitions`).
- **Tampons de rejeu hors politique (Schaul et al., ICLR 2016, `arXiv:1511.05952`)** :
  - `ReplayBatch` (`indices`, `transitions`, `weights`), trait `ReplayBuffer` (`capacity`, `len`, `push`, `sample`, `update_priorities`).
  - `UniformReplayBuffer` : tampon circulaire de capacité fixe piloté par le générateur déterministe de la Couche 0 `synop_dtype::PhiloxRng` (`RngDomain::DATA_SHUFFLE`).
  - `PrioritizedReplayBuffer` : rejeu d'expérience prioritaire (PER) proportionnel stratifié avec priorité $p_i = (|\delta_i| + \epsilon)^\alpha$ ($\epsilon = 10^{-5}$), probabilité d'échantillonnage $P(i) = p_i / \sum_k p_k$ et poids normalisés de correction de biais par échantillonnage préférentiel :
    $$w_i = \frac{(N \cdot P(i))^{-\beta}}{\max_{j \in \mathcal{B}} (N \cdot P(j))^{-\beta}}, \qquad \alpha, \beta \in [0, 1]$$
    Prend en charge le recuit via `set_beta(beta)`.
  - **Exposition FFI C99 (`crates/synop-ffi/src/rl/{replay,adapters}.rs`)** : `synop_rl_uniform_replay_{new,free,capacity,len,push,sample}`, `synop_rl_prioritized_replay_{new,free,capacity,len,push,sample,update_priorities,set_beta}`, `synop_rl_replay_batch_{len,item_info,copy_obs,copy_next_obs,copy_action,free}`, `synop_rl_composite_reward_{new,free,len,add_fn,score_tokens}`, `synop_rl_sync_vec_env_{new,free,num_envs,obs_dim,action_dim,reset_all,step_all}`.

### 2.3 Synchronisation de poids d'exécution partagée, référence zéro-copie et passerelles Couches 4+5 (`crates/synop-framework/src/runtime/`)

**Ancrage bibliographique — Partage des poids de base LoRA** :
- **Hu et al. (Microsoft, ICLR 2022)** — *LoRA: Low-Rank Adaptation of Large Language Models* (`arXiv:2106.09685`). Comme LoRA fige la matrice de poids de base $W_0$ et apprend des mises à jour additives de bas rang $\Delta W = B A$, l'évaluation de la politique de référence figée $\pi_{\text{ref}}$ désactive simplement la surcouche d'adaptateur active — ce qui nécessite **0 octet** de mémoire dupliquée pour le modèle de base.

| Objet Rust | Fichier source | Mécanisme et rôle | Exposition FFI |
| :--- | :--- | :--- | :--- |
| `WeightSyncResharder` | `runtime/reshard.rs` | Connecte directement la Couche 6 à `synop_dist::RolloutLearnerResharder::reshard_learner_to_rollout` en Couche 4, faisant passer les `DTensor` de l'apprenant partitionnés FSDP/TP vers des placements de rollout (p. ex., `Shard(0) -> Replicate`) sans aucune copie hôte. | Natif Rust (passerelle `synop-dist`) |
| `NoOpWeightSync` | `runtime/adapters.rs` | `WeightSyncPort` sans surcoût pour les boucles mono-processus ou hors ligne retournant `backend_tag: "noop"`. | `synop_rl_noop_weight_sync_{new,free,sync}` |
| `CachedRefPolicy` | `runtime/adapters.rs` | `ReferencePolicy` lisant les `ref_log_probs` pré-calculées directement depuis chaque variante de `SamplePayload` (avec repli sur les log-probabilités comportementales en cas d'absence), éliminant les passes avant de référence redondantes. | `synop_rl_cached_ref_policy_{new,free,insert_token_sample,len,lookup}` |
| `LoraDisableRef<F>` | `runtime/adapters.rs` | `ReferencePolicy` à 0 octet de copie de base adossée à `synop_model::AdapterBank::base_weights()`, évaluant les rollouts sur le `WeightBank` de base immuable avec LoRA/DoRA/Steering désactivés. | Natif Rust (adaptateur `synop-model`) |
| `LocalServeRollout` | `runtime/adapters.rs` | Relie `synop_serve::ServingEngine::generate_rollout_batch` à `RolloutBackend`, mappant directement les log-probabilités et drapeaux d'arrêt de `TokenStreamFrame` en échantillons `TokenRollout`. | Natif Rust (adaptateur `synop-serve`) |
| `HotSwapWeightSync` | `runtime/adapters.rs` | `WeightSyncPort` atomique mettant à jour les tenseurs canoniques via `WeightBank::cow_replace`, publiant via `WeightHotSwapCoordinator::push_weight_cutover` et validant avec retour arrière automatique en cas d'échec (`backend_tag: "synop_serve_hot_swap"`). | Natif Rust (adaptateur `synop-serve`) |
| `UnifiedHubRolloutBackend` | `runtime/l45_bridge.rs` | `RolloutBackend` adossé à `UnifiedRuntimeHub` en Couche 5 : effectue en option des appels CoW en $O(1)$ `fork_branch`/`discard_branch` sur `StateBank` par échantillon, résout automatiquement `role_tag` vers l'`AdapterSlot` actif et émet un `AgenticTrajectory` étiqueté avec `policy_epoch`. | Natif Rust (passerelle hub L4+5) |
| `UnifiedHubRefPolicy` | `runtime/l45_bridge.rs` | `ReferencePolicy` invoquant `UnifiedRuntimeHub` avec `policy_slot: None`, `role_tag: None` et `metadata["mode"] = "score_ref"` pour l'évaluation des poids de base figés à 0 octet sur les 8 variantes de `SamplePayload`. | Natif Rust (passerelle hub L4+5) |
| `UnifiedHubWeightSync<F>` | `runtime/l45_bridge.rs` | `WeightSyncPort` publiant atomiquement les paramètres `AdapterSlot` entraînés dans `AdapterBank` (Couche 4) et `WeightHotSwapCoordinator` (Couche 5) via `UnifiedRuntimeHub::hot_swap_role_policy`. | Natif Rust (passerelle hub L4+5) |
| `SynopPolicyWeightBus` | `runtime/l45_bridge.rs` | `WeightSyncPort` intra-processus sûr vis-à-vis des fils d'exécution (`RwLock`) horodaté par génération, rejetant les générations périmées (`generation < current`) et validant la finitude des tenseurs pour la synchronisation multi-travailleurs/MARL. | Natif Rust (bus intra-processus) |

---

## 3. Noyaux mathématiques RL partagés : avantages, estimateurs KL et fonctions de perte

### 3.1 Estimateurs d'avantage et de rendement (`crates/synop-framework/src/rl/advantage.rs`)

**Articles vérifiés** :
- **Schulman et al. (UC Berkeley, ICLR 2016)** — *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (`arXiv:1506.02438`)
- **Shao et al. (DeepSeek-AI, 2024)** — *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (`arXiv:2402.03300`)
- **Ahmadian et al. (Cohere For AI, ACL 2024)** — *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs* (`arXiv:2402.14740`)
- **Liu et al. (Sea AI Lab / NUS, 2025)** — *Understanding R1-Zero-Like Training: A Critical Perspective* (`arXiv:2503.20783`, Dr. GRPO)

| Objet Rust | Définition mathématique | Rôle de conception et exposition FFI |
| :--- | :--- | :--- |
| `GrpoGroupNormalizer` (`standard()`, `dr_grpo()`) | Pour chaque groupe d'invite $g$ doté des récompenses $\{r_i\}_{i \in g}$ : **GRPO standard** (`scale_by_std = true`) calcule $\hat{A}_i = \dfrac{r_i - \bar{r}_g}{\sigma_g + \epsilon}$ ($\epsilon = 10^{-6}$) ; **Dr. GRPO** (`scale_by_std = false`) calcule $\hat{A}_i = r_i - \bar{r}_g$. | Avantage relatif sans critique pour le GRPO LLM, diffusion, vidéo et audio. Dr. GRPO supprime le biais de difficulté lié à l'écart-type et évite l'inflation de longueur des réponses incorrectes. FFI : `synop_rl_grpo_advantages`, `synop_rl_grpo_normalizer_{new,compute,free}`. |
| `RlooEstimator` | Pour une taille de groupe $K \ge 2$ (et $0$ lorsque $K = 1$) : $\hat{A}_i = r_i - \dfrac{1}{K - 1} \sum_{j \in g,\, j \neq i} r_j = \dfrac{K}{K - 1}(r_i - \bar{r}_g)$ | Référence REINFORCE sans biais « leave-one-out » évitant le biais d'auto-inclusion dans les petits groupes. FFI : `synop_rl_rloo_advantages`, `synop_rl_rloo_estimator_{new,compute,free}`. |
| `GaeEstimator` & `GaeOutput` | Résidu TD $\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t)$, récursion arrière $\hat{A}_t = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}$, cible de valeur $R_t = \hat{A}_t + V(s_t)$ (normalisation de lot optionnelle $(\hat{A}_t - \mu)/(\sigma + 10^{-8})$). | Avantage à compromis biais-variance contrôlé et cible de rendement pour `PpoTrainer`, `EnvPpoTrainer`, `MappoTrainer` et `RoboticsChunkPpoTrainer`. FFI : `synop_rl_gae_advantages`, `synop_rl_gae_estimator_{new,compute,free}`. |
| `monte_carlo_returns` | $G_t = r_t + \gamma (1 - d_t) G_{t+1}$ | Rendements d'épisode actualisés exacts pour l'évaluation hors ligne et les références REINFORCE. FFI : `synop_rl_monte_carlo_returns`. |
| `n_step_td_targets` | $G_t^{(n)} = \sum_{k=0}^{m-1} \gamma^k r_{t+k} + \mathbf{1}_{\text{non-term}}\, \gamma^m V(s_{t+m})$ où $m = \min(n, T - t)$ ou l'étape de terminaison anticipée. | Cibles TD amorcées multi-étapes pour les critiques de valeur hors politique (DQN/Rainbow/SAC). FFI : `synop_rl_n_step_td_targets`. |

### 3.2 Estimateurs KL et substituts en politique masqués (`crates/synop-framework/src/rl/losses/policy.rs`)

**Articles vérifiés** :
- **Schulman et al. (OpenAI, 2017)** — *Proximal Policy Optimization Algorithms* (`arXiv:1707.06347`)
- **Schulman (2020)** — *Approximating KL Divergence* (`http://joschu.net/blog/kl-approx.html`)
- **Shao et al. (2024)** (`arXiv:2402.03300`) & **DeepSeek-AI (2025)** — *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (`arXiv:2501.12948`)
- **Yu et al. (ByteDance Seed / Tsinghua AIR, 2025)** — *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (`arXiv:2503.14476`)
- **MiniMax (2025)** — *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (`arXiv:2506.13585`, CISPO)
- **Zheng et al. (Qwen Team, Alibaba, 2025)** — *Group Sequence Policy Optimization* (`arXiv:2507.18071`, GSPO)

#### `KlEstimator` (`K1`, `K2`, `K3`) & `kl_divergence`
Soit $\Delta = \log \pi_{\text{ref}} - \log \pi_\theta$ (avec l'exponentielle bornée à $[-20, 20]$ par sûreté en arithmétique finie) :

| Variante | Formule de l'estimateur $\widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ | Gradient analytique $\frac{\partial \widehat{\mathrm{KL}}}{\partial \log \pi_\theta}$ | Propriétés statistiques |
| :--- | :--- | :--- | :--- |
| `KlEstimator::K1` | $-\Delta = \log \pi_\theta - \log \pi_{\text{ref}}$ | $1$ | Sans biais, variance élevée, peut être négatif par échantillon. |
| `KlEstimator::K2` | $\frac{1}{2} \Delta^2 = \frac{1}{2}(\log \pi_\theta - \log \pi_{\text{ref}})^2$ | $\log \pi_\theta - \log \pi_{\text{ref}}$ | Biaisé, non négatif, pénalité quadratique à faible variance au voisinage de $\pi_\theta \approx \pi_{\text{ref}}$. |
| `KlEstimator::K3` *(par défaut)* | $e^{\Delta} - \Delta - 1 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ | $1 - e^{\Delta}$ | Sans biais, strictement non négatif ($\ge 0$), faible variance par variable de contrôle. |

#### Famille de substituts de politique masqués (`SurrogateObjective`, `PolicyLossOutput`)
Soit $\mathcal{M} = \{t : \text{mask}_t \neq 0\}$ l'ensemble des jetons actifs ($|\mathcal{M}|$ jetons actifs ; les jetons masqués avec $\text{mask}_t = 0$ reçoivent exactement une perte de `0.0` et un gradient de `0.0`), avec des bornes d'écrêtage asymétriques $[1 - \epsilon_{\text{low}},\, 1 + \epsilon_{\text{high}}]$ (DAPO Clip-Higher utilise $\epsilon_{\text{low}} = 0.2, \epsilon_{\text{high}} = 0.28$ pour éviter l'effondrement d'entropie) :

1. **`ppo_clip_loss_masked` / `ppo_clip_loss` / `grpo_loss_masked` / `grpo_loss` (`SurrogateObjective::PpoClip`)** :
   Avec le ratio par jeton $\rho_t = \exp(\operatorname{clamp}(\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t), -20, 20))$ et $\tilde{\rho}_t = \operatorname{clip}(\rho_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$ :
   $$\mathcal{L}_{\text{PPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\min(\rho_t \hat{A}_t,\, \tilde{\rho}_t \hat{A}_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t - c_{\text{ent}} (-\log \pi_\theta(a_t)) \Bigr]$$
   Gradient analytique par rapport à $\log \pi_\theta(a_t)$ ($t \in \mathcal{M}$) : gradient de politique nul lorsqu'il est écrêté ($\tilde{\rho}_t \hat{A}_t < \rho_t \hat{A}_t$), sinon $-\rho_t \hat{A}_t / |\mathcal{M}|$, plus le terme d'entropie $+c_{\text{ent}}/|\mathcal{M}|$ et la dérivée KL $\frac{\beta_{\text{kl}}}{|\mathcal{M}|}\frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}$. (`grpo_loss_masked` spécialise `ppo_clip_loss_masked` avec `entropy_coef = 0.0`.)
2. **`cispo_loss_masked` (`SurrogateObjective::Cispo`, MiniMax-M1)** :
   Écrête uniquement le poids d'échantillonnage préférentiel détaché afin que les jetons écrêtés conservent un gradient non nul (critique pour les jetons rares de réflexion/branchement dans les longues chaînes de pensée) :
   $$\mathcal{L}_{\text{CISPO}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \Bigl[ -\operatorname{sg}(\tilde{\rho}_t)\, \hat{A}_t \log \pi_\theta(a_t) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t \Bigr], \qquad \frac{\partial \mathcal{L}_{\text{CISPO}}}{\partial \log \pi_\theta(a_t)} = \frac{1}{|\mathcal{M}|}\Bigl(-\tilde{\rho}_t \hat{A}_t + \beta_{\text{kl}} \frac{\partial \widehat{\mathrm{KL}}_t}{\partial \log \pi_\theta}\Bigr)$$
3. **`gspo_loss_masked` (`SurrogateObjective::Gspo`, Qwen GSPO)** :
   Remplace les ratios d'importance bruyants au niveau du jeton par le ratio d'importance géométrique de séquence normalisé par la longueur $s$ sur les jetons actifs, éliminant l'accumulation de variance dans le RL pour MoE et à long horizon :
   $$\bar{\ell} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} (\log \pi_\theta(a_t) - \log \pi_{\text{old}}(a_t)), \qquad s = e^{\operatorname{clamp}(\bar{\ell}, -20, 20)}, \qquad \hat{A}_{\text{seq}} = \frac{1}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \hat{A}_t$$
   $$\mathcal{L}_{\text{GSPO}} = -\min\!\bigl(s \hat{A}_{\text{seq}},\, \operatorname{clip}(s, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_{\text{seq}}\bigr) + \frac{\beta_{\text{kl}}}{|\mathcal{M}|} \sum_{t \in \mathcal{M}} \widehat{\mathrm{KL}}_t$$
   Chaque jeton actif reçoit exactement le gradient uniforme de politique de séquence $-s \hat{A}_{\text{seq}} / |\mathcal{M}|$ lorsqu'il n'est pas écrêté (sinon `0.0`), augmenté de sa dérivée KL par jeton.
4. **`surrogate_policy_loss_masked`** : répartiteur unifié sélectionnant `PpoClip`, `Cispo` ou `Gspo` et prenant en charge un bonus d'entropie Monte-Carlo optionnel pour les trois objectifs.
5. **Exposition FFI** : `synop_rl_kl_divergence`, `synop_rl_ppo_clip_loss`, `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

### 3.3 Noyaux de perte RL pour la diffusion, le contrôle, le hors ligne, l'audio et les modèles du monde (`crates/synop-framework/src/rl/losses/{diffusion_control,multimodal_world}.rs`)

**Articles vérifiés** : DDPO (`arXiv:2305.13301`), Flow-GRPO (`arXiv:2505.05470`), DanceGRPO (`arXiv:2505.07818`), Double DQN (`arXiv:1509.06461`), SAC (`arXiv:1801.01290`, `arXiv:1812.05905`), TD3 (`arXiv:1802.09477`), CQL (`arXiv:2006.04779`), IQL (`arXiv:2110.06169`), DreamerV3 (`arXiv:2301.04104`).

| Fonction noyau | Objectif mathématique exact et sortie | Article primaire et symbole FFI |
| :--- | :--- | :--- |
| `ddpo_flow_grpo_loss` | Substitut écrêté pondéré par étape de débruitage $\sum_t \tilde{w}_t [-\min(\rho_t \hat{A}, \tilde{\rho}_t \hat{A}) + \beta_{\text{kl}} \widehat{\mathrm{KL}}_t]$ avec poids d'étape normalisés $\tilde{w}_t = w_t / \sum_\tau w_\tau$ et `log_prob_grads` exacts. | Black et al. (2024) ; Liu et al. (2025) ; Xue et al. (2025). FFI : `synop_rl_ddpo_flow_grpo_loss`. |
| `rvq_multi_codebook_grpo_loss` | Somme pondérée de `grpo_loss` sur le canal texte (`text_weight`) et les livres de codes audio RVQ $q \in \{0,\dots,Q-1\}$ (`codebook_weights`), retournant les gradients aplatis `[text..., cb0..., cb1...]` normalisés par le poids actif total. | Shao et al. (2024) ; RL de LM à codec vocal RVQ. FFI : `synop_rl_rvq_multi_codebook_grpo_loss`. |
| `double_dqn_huber_loss` | Erreur de Bellman de Huber (smooth-$L_1$) pondérée par IS $\frac{1}{N} \sum_i w_i H_\delta(Q(s_i, a_i) - y_i)$ de seuil $\delta$, retournant `(loss, td_errors)` pour les mises à jour de priorité PER. | van Hasselt et al. (AAAI 2016, `1509.06461`). FFI : `synop_rl_double_dqn_huber_loss`. |
| `sac_critic_loss` | EQM de Bellman pondérée par IS $\frac{1}{2N}\sum_i w_i (Q(s_i, a_i) - y_i)^2$, retournant `(loss, td_errors)`. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI : `synop_rl_sac_critic_loss`. |
| `sac_actor_loss` | Objectif de politique à entropie maximale $\frac{1}{N}\sum_i \bigl(\alpha \log \pi(a_i \mid s_i) - \min(Q_1, Q_2)\bigr)$. | Haarnoja et al. (ICML 2018, `1801.01290`). FFI : `synop_rl_sac_actor_loss`. |
| `sac_alpha_loss` | Perte duale de température $\mathcal{L}(\log \alpha) = -\log \alpha \cdot \frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$ avec gradient analytique exact $-\frac{1}{N}\sum_i (\log \pi_i + \bar{\mathcal{H}})$. | Haarnoja et al. (2018, `1812.05905`). FFI : `synop_rl_sac_alpha_loss`. |
| `td3_actor_loss` | Substitut de gradient de politique déterministe $-\frac{1}{N} \sum_i Q_1(s_i, \mu_\theta(s_i))$. | Fujimoto, van Hoof & Meger (ICML 2018, `1802.09477`). FFI : `synop_rl_td3_actor_loss`. |
| `cql_conservative_penalty` | Régularisateur de borne inférieure de valeur hors distribution (OOD) hors ligne $\alpha_{\text{CQL}} \cdot \frac{1}{N} \sum_i \bigl(\operatorname{logsumexp}_a Q(s_i, a) - Q(s_i, a_i^{\text{data}})\bigr)$. | Kumar et al. (NeurIPS 2020, `2006.04779`). FFI : `synop_rl_cql_conservative_penalty`. |
| `iql_expectile_loss` | Régression d'expectile asymétrique dans l'échantillon $\frac{1}{N}\sum_i |\tau - \mathbf{1}(Q_i - V_i < 0)| (Q_i - V_i)^2$ ($\tau \in (0, 1)$), évitant les requêtes d'actions OOD. | Kostrikov, Nair & Levine (ICLR 2022, `2110.06169`). FFI : `synop_rl_iql_expectile_loss`. |
| `dreamer_lambda_returns` | $\lambda$-rendements imaginés $R_t^\lambda = \hat{r}_t + \gamma \hat{c}_t \bigl((1-\lambda) V_{t+1} + \lambda R_{t+1}^\lambda\bigr)$ avec probabilités de continuation $\hat{c}_t \in [0, 1]$. | Hafner et al. (DreamerV3, `2301.04104`). FFI : `synop_rl_dreamer_lambda_returns`. |
| `world_dynamics_kl_loss` | Divergence KL de dynamique latente équilibrée à bits libres $\max\!\bigl(\text{free\_bits},\, \sum_k p_{\text{post},k}(\log p_{\text{post},k} - \log p_{\text{prior},k})\bigr)$. | Hafner et al. (DreamerV3, `2301.04104`). FFI : `synop_rl_world_dynamics_kl_loss`. |

*(Remarque : les transformations `symlog` / `symexp` de DreamerV3 résident dans `synop_math` et sont exposées via `synop_rl_symlog` et `synop_rl_symexp` en FFI C99.)*

---

## 4. Module I : `supervised::` — Ajustement fin supervisé (1 entraîneur actif)

### Entraîneur 1 — `SftTrainer` (`crates/synop-framework/src/supervised/{sft,losses}.rs`)

- **Citation d'article** : **Ouyang et al. (OpenAI, NeurIPS 2022)** — *Training language models to follow instructions with human feedback* (`arXiv:2203.02155`, étape 1 d'ajustement fin supervisé).
- **Objectif mathématique et gradient exact** :
  Étant donné les log-probabilités cibles par jeton $\ell_t = \log \pi_\theta(y_t \mid x, y_{<t})$ et un masque booléen de complétion $m_t \in \{0, 1\}$ de décompte actif $M = \sum_t m_t > 0$ :
  $$\mathcal{L}_{\text{SFT}} = -\frac{1}{M} \sum_{t} m_t \log \pi_\theta(y_t \mid x, y_{<t}), \qquad \frac{\partial \mathcal{L}_{\text{SFT}}}{\partial \ell_t} = \begin{cases} -1/M & \text{if } m_t = 1 \\ 0 & \text{if } m_t = 0 \end{cases}$$
- **Décomposition objet par objet** :
  - `sft_masked_ce_loss` : calcule la log-vraisemblance négative exacte masquée sur la complétion ainsi que les gradients par jeton avec les gardes `ensure_finite_f32` / `ensure_finite_f64`, en rejetant les masques actifs vides.
  - `SftConfig` : enveloppe `TrainConfig` ainsi que `completion_only: bool` (`true` par défaut afin que les jetons d'invite reçoivent une perte nulle).
  - `SftTrainer<P: PolicyBackend>` : enveloppe tout `PolicyBackend`, la chaîne de cycle de vie `CallbackChain` et un `CheckpointPort` optionnel. `train_step(&[SftSample])` émet `sft/loss`, `sft/perplexity` ($\exp(\min(\mathcal{L}, 20))$), `sft/active_tokens` et `train/grad_norm` ; `train_batches` pilote des exécutions complètes multi-étapes avec gestion d'arrêt anticipé par rappel.
- **Pourquoi `supervised::`** : maximum de vraisemblance pur par forçage enseignant avec zéro paire de préférences, zéro distribution de probabilité enseignant et zéro machinerie de récompense ou d'avantage RL.
- **Exposition FFI** : `synop_rl_sft_masked_ce_loss`, `synop_rl_sft_trainer_{new,step,free}` (`SynopSftTrainerHandle`, `SynopRlSftConfig`).

---

## 5. Module II : `alignment::` — Alignement de préférences hors ligne et modélisation de récompense (4 entraîneurs actifs)

### Noyaux partagés de perte d'alignement (`crates/synop-framework/src/alignment/losses.rs`)

Les cinq noyaux statiques de préférences et de modélisation de récompense opèrent en `f64` via `synop_math::{sigmoid_f64, log_sigmoid_f64}` et retournent des gradients analytiques assortis de gardes stricts de finitude :

1. **`dpo_loss` (`DpoLossKind`, `PreferenceLossOutput`)** :
   Soit $h_i = (\log \pi_\theta(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi_\theta(y_l) - \log \pi_{\text{ref}}(y_l))$ :
   - **`DpoLossKind::Sigmoid`** (**Rafailov et al., NeurIPS 2023**, `arXiv:2305.18290`) : $\mathcal{L} = -\log \sigma(\beta h_i)$, $\frac{\partial \mathcal{L}}{\partial \log \pi_w} = -\beta (1 - \sigma(\beta h_i))/N$.
   - **`DpoLossKind::Cdpo { label_smoothing }`** (**Mitchell, 2023**, `https://ericmitchell.ai/cdpo.pdf`) : DPO conservateur sous bruit d'étiquetage $\epsilon \in [0, 0.49]$ : $\mathcal{L} = -(1-\epsilon)\log \sigma(\beta h_i) - \epsilon \log \sigma(-\beta h_i)$, gradient $\beta(\sigma(\beta h_i) - (1-\epsilon))/N$ (s'annule proprement au plafond de bruit cible).
   - **`DpoLossKind::Ipo`** (**Azar et al., AISTATS 2024**, `arXiv:2310.12036`) : perte de marge quadratique Identity Preference Optimization $\mathcal{L} = \bigl(h_i - \frac{1}{2\beta}\bigr)^2$, gradient $2(h_i - \frac{1}{2\beta})/N$ (prévient le surapprentissage sur des préférences déterministes).
   - **`DpoLossKind::SimPo { gamma }`** (**Meng, Xia & Chen, NeurIPS 2024**, `arXiv:2405.14734`) : marge sans modèle de référence normalisée par la longueur $\tilde{h}_i = \beta(\bar{\ell}_w - \bar{\ell}_l) - \gamma$, $\mathcal{L} = -\log \sigma(\tilde{h}_i)$ (les log-probabilités `ref` sont ignorées).
2. **`orpo_loss`** (**Hong, Lee & Thorne, EMNLP 2024**, `arXiv:2403.07691`) :
   SFT monolithique sans référence + ratio de log-cotes sur les log-probabilités moyennes $\bar{\ell}_w, \bar{\ell}_l < 0$ :
   $$\operatorname{log\_odds}(\bar{\ell}) = \bar{\ell} - \log(1 - e^{\bar{\ell}}), \qquad \mathcal{L}_{\text{ORPO}} = -\bar{\ell}_w - \lambda \log \sigma\bigl(\operatorname{log\_odds}(\bar{\ell}_w) - \operatorname{log\_odds}(\bar{\ell}_l)\bigr)$$
   Calcule les dérivées exactes par règle de la chaîne à l'aide de $\frac{d\,\operatorname{log\_odds}(\bar{\ell})}{d\bar{\ell}} = \frac{1}{1 - e^{\bar{\ell}}}$.
3. **`kto_loss`** (**Ethayarajh et al., ICML 2024**, `arXiv:2402.01306`) :
   Optimisation fondée sur la théorie des perspectives sur des étiquettes binaires non appariées de désirabilité $y_i \in \{\text{desirable}, \text{undesirable}\}$ utilisant le point de référence KL du lot $z_0 = \max\!\bigl(0,\, \frac{1}{N}\sum_j (\log \pi_\theta(x_j) - \log \pi_{\text{ref}}(x_j))\bigr)$ :
   $$\mathcal{L}_{\text{KTO}} = \frac{1}{N}\sum_{i=1}^N w_i \bigl(1 - \sigma(s_i \beta (\Delta_i - z_0))\bigr), \qquad (w_i, s_i) = \begin{cases} (\lambda_D, +1) & \text{desirable} \\ (\lambda_U, -1) & \text{undesirable} \end{cases}$$
4. **`bradley_terry_reward_loss`** (**Bradley & Terry, Biometrika 1952**, `DOI: 10.1093/biomet/39.3-4.324` ; **Ouyang et al., NeurIPS 2022**, `arXiv:2203.02155`) :
   $$\mathcal{L}_{\text{BT}} = -\frac{1}{N} \sum_{i=1}^N \log \sigma(r_w^{(i)} - r_l^{(i)} - m), \qquad \frac{\partial \mathcal{L}_{\text{BT}}}{\partial r_w^{(i)}} = -\frac{1 - \sigma(r_w^{(i)} - r_l^{(i)} - m)}{N}$$
5. **`diffusion_dpo_loss`** (**Wallace et al., CVPR 2024**, `arXiv:2311.12908`) :
   Marge de préférence sur l'EQM de vitesse/bruit dérivée de l'ELBO sur les prédictions latentes aplaties :
   $$m = -\frac{\beta}{2}\Bigl[(\operatorname{MSE}(\hat{v}_w, v_w^*) - \operatorname{MSE}(\hat{v}_w^{\text{ref}}, v_w^*)) - (\operatorname{MSE}(\hat{v}_l, v_l^*) - \operatorname{MSE}(\hat{v}_l^{\text{ref}}, v_l^*))\Bigr], \qquad \mathcal{L} = -\log \sigma(m)$$
   Retourne les gradients élément par élément exacts `(grad_w, grad_l)` par rapport à $\hat{v}_w$ et $\hat{v}_l$.

### Entraîneur 2 — `DpoTrainer` (`crates/synop-framework/src/alignment/dpo.rs`)

- **Citations d'articles** : DPO (`arXiv:2305.18290`), IPO (`arXiv:2310.12036`), cDPO (`ericmitchell.ai/cdpo.pdf`), SimPO (`arXiv:2405.14734`), ORPO (`arXiv:2403.07691`), KTO (`arXiv:2402.01306`).
- **Décomposition objet par objet** :
  - `PreferenceAlgorithm` : énumération unifiée répartissant `Dpo(DpoLossKind)`, `Orpo { lambda }` et `Kto { desirable_weight, undesirable_weight }`.
  - `DpoConfig` : `train`, `beta` (`0.1` par défaut), `algorithm`, `length_normalize` (automatiquement forcé à `true` pour SimPO et ORPO afin que les log-probabilités moyennes correspondent à leurs dérivations théoriques).
  - `DpoTrainer<P: PolicyBackend>` : fournit `train_step(&[PreferencePair<TokenRollout>])` pour les algorithmes par paires et `train_kto_step(&[KtoSample<TokenRollout>])` pour les lots KTO non appariés, en diffusant uniformément les gradients au niveau de la séquence sur les jetons (mis à l'échelle par `1/L` lorsque normalisés par la longueur) et en émettant `dpo/{loss,accuracy,margin,chosen_reward,rejected_reward}` ou `kto/loss`.
- **Pourquoi `alignment::`** : optimisation sur jeu de données de préférences statique hors ligne sans exploration par rollout en ligne ni amorçage de valeur.
- **Exposition FFI** : `synop_rl_dpo_loss`, `synop_rl_kto_loss`, `synop_rl_orpo_loss`, `synop_rl_dpo_trainer_{new,step,kto_step,free}` (`SynopDpoTrainerHandle`, `SynopRlDpoConfig`).

### Entraîneur 3 — `RewardTrainer` (`crates/synop-framework/src/alignment/reward.rs`)

- **Citations d'articles** : Bradley & Terry (1952, `DOI: 10.1093/biomet/39.3-4.324`) ; InstructGPT RM (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`).
- **Décomposition objet par objet** :
  - `RewardConfig` : `train`, marge de classement optionnelle `margin: f64` (`0.0` par défaut).
  - `RewardTrainer<P: PolicyBackend>` : évalue les paires `(chosen, rejected)` à l'aide de la valeur terminale issue de `compute_values` (avec repli sur la moyenne de `compute_log_probs` si aucune tête de valeur scalaire n'est attachée), applique `bradley_terry_reward_loss` et journalise `rm/{loss,accuracy,margin,chosen_mean,rejected_mean}`.
- **Pourquoi `alignment::`** : entraîne l'évaluateur statique de préférences consommé par les entraîneurs RL en aval, plutôt que d'exécuter lui-même du RL par gradient de politique.
- **Exposition FFI** : `synop_rl_bradley_terry_reward_loss`, `synop_rl_reward_trainer_{new,step,free}` (`SynopRewardTrainerHandle`, `SynopRlRewardConfig`).

### Entraîneur 4 — `DiffusionDpoTrainer` (`crates/synop-framework/src/alignment/diffusion_dpo.rs`)

- **Citation d'article** : **Wallace et al. (Salesforce AI / Stanford, CVPR 2024)** — *Diffusion Model Alignment Using Direct Preference Optimization* (`arXiv:2311.12908`).
- **Décomposition objet par objet** :
  - `DiffusionDpoConfig` : `train`, `beta` (`100.0` par défaut ; typiquement `500..5000` pour l'EQM de bruit DDPM non normalisée, `1..10` pour une vitesse de flux normalisée).
  - `DiffusionDpoTrainer<P: PolicyBackend>` : évalue `PreferencePair<DenoisingTrajectory>` aussi bien pour les latents image (`T = 1`) que vidéo (`T > 1`) via `diffusion_dpo_loss`, en journalisant `diffusion_dpo/{loss,margin,accuracy}`.
- **Pourquoi `alignment::`** : alignement hors ligne de préférences de débruitage sur des trajectoires gagnantes/perdantes appariées sans aucune exploration par gradient de politique EDS.
- **Exposition FFI** : `synop_rl_diffusion_dpo_loss`, `synop_rl_diffusion_dpo_trainer_{new,step,free}` (`SynopDiffusionDpoTrainerHandle`, `SynopRlDiffusionDpoConfig`).

### Entraîneur 5 — `AudioLmDpoTrainer` (`crates/synop-framework/src/alignment/audio_dpo.rs`)

- **Citation d'article** : **Zhang et al. (Fudan University, NeurIPS 2024)** — *SpeechAlign: Aligning Speech Generation to Human Preferences* (`arXiv:2404.05600`).
- **Décomposition objet par objet** :
  - `AudioLmDpoConfig` : `train`, `beta`, `loss_kind: DpoLossKind`, `text_weight`, `codebook_weights` (`[1.0, 0.5, 0.25, 0.25]` par défaut, privilégiant le livre de codes sémantique 0 par rapport aux couches acoustiques fines), `length_normalize`.
  - `AudioLmDpoTrainer<P: PolicyBackend>` : désaplatit les log-probabilités conjointes texte + RVQ multi-livres de codes (`AudioLmRollout`), réduit chaque flux en un score scalaire pondéré avec les facteurs exacts de règle de la chaîne par élément, applique `dpo_loss` et renvoie les gradients exacts par livre de codes.
- **Pourquoi `alignment::`** : optimisation statique de préférences sur des rollouts appariés de codec/parole.
- **Exposition FFI** : `synop_rl_audio_lm_dpo_trainer_{new,step,free}` (`SynopAudioLmDpoTrainerHandle`, `SynopRlAudioLmDpoConfig`).

---

## 6. Module III : `distill::` — Distillation de connaissances, de profondeur, de diffusion/flux, vidéo/monde, audio et par récompense directe (11 entraîneurs actifs)

### Noyaux partagés de perte de distillation (`crates/synop-framework/src/distill/losses.rs`)

| Noyau / Type | Objectif mathématique et gradient analytique | Article primaire et symbole FFI |
| :--- | :--- | :--- |
| `OpdDivergenceKind` & `OpdLossOutput` | 4 familles de divergences : `ForwardKl`, `ReverseKl`, `GeneralizedJsd { beta }`, `SkewKl { alpha }`. | Agarwal et al. (2024) ; Gu et al. (2024) ; Ko et al. (2024). |
| `opd_divergence_loss` | Divergence scalaire de log-probabilités échantillonnées adaptée au RPC (sans nécessiter les logits sur tout le vocabulaire) : KL inverse K3 $e^{\ell_t - \ell_s} - (\ell_t - \ell_s) - 1$, substitut KL directe pondéré par importance, JSD de mélange dans l'espace logarithmique et KL inverse asymétrique. | Identique ci-dessus. FFI : `synop_rl_opd_divergence_loss`, `synop_rl_opd_divergence_loss_ex`. |
| `opd_hybrid_advantage` | Avantage par jeton hybride dense+épars $A_t = w_{\text{rl}} A_{\text{rl}} + w_{\text{opd}} \operatorname{clamp}(\log \pi_T(a_t) - \log \pi_S(a_t), -10, 10)$. | Supervision hybride GKD / RLVR. FFI : `synop_rl_opd_hybrid_advantage`. |
| `dmd_score_matching_grad` | Différence de score DMD normalisée $g = w_t (s_{\text{fake}} - s_{\text{real}}) / (D \cdot \max(\operatorname{mean}|x_{\text{fake}} - s_{\text{real}}|, 10^{-4}))$ avec perte substitut $\frac{1}{2D}\|s_{\text{fake}} - s_{\text{real}}\|_2^2$. | Yin et al. (CVPR 2024 `2311.18828` ; NeurIPS 2024 `2405.14867`). FFI : `synop_rl_dmd_score_matching_grad`. |
| `fake_score_denoising_loss` | EQM pondérée $w \cdot \frac{1}{D}\|s_{\text{fake}} - x_{\text{target}}\|_2^2$ mettant à jour le critique de score synthétique en ligne. | DMD / DMD2. FFI : `synop_rl_fake_score_denoising_loss`. |
| `dmd2_gan_critic_loss` / `dmd2_gan_generator_loss` | Pertes GAN non saturantes : $\mathcal{L}_D = \operatorname{mean}(-\log\sigma(d_{\text{real}}) - \log\sigma(-d_{\text{fake}}))$, $\mathcal{L}_G = \operatorname{mean}(-\log\sigma(d_{\text{fake}}))$. | DMD2 (`2405.14867`). FFI : `synop_rl_dmd2_gan_critic_loss`, `synop_rl_dmd2_gan_generator_loss`. |
| `dmd_regression_anchor_loss` | Ancrage d'EDO enseignant apparié $\frac{w}{2D}\|x_{\text{fake}} - x_{\text{anchor}}\|_2^2$ de gradient $w(x_{\text{fake}} - x_{\text{anchor}})/D$. | DMD (`2311.18828`). FFI : `synop_rl_dmd_regression_anchor_loss`. |
| `scm_consistency_loss` | Perte de cohérence Pseudo-Huber $\frac{w}{D}\sum_i \bigl(\sqrt{(y_i - \hat{y}_i)^2 + c^2} - c\bigr)$ de gradient $\frac{w}{D}\frac{y_i - \hat{y}_i}{\sqrt{(y_i - \hat{y}_i)^2 + c^2}}$. | Lu & Song (ICLR 2025 `2410.11081`). FFI : `synop_rl_scm_consistency_loss`. |
| `refl_direct_reward_loss` | $-w_r R(\hat{x}) + \frac{w_a}{D}\|\hat{x} - \hat{x}_{\text{anchor}}\|_2^2$ retournant les gradients d'EQM d'ancrage combinés avec $-w_r \nabla_{\hat{x}} R$. | Xu et al. (2023 `2304.05977`) ; Clark et al. (2024 `2309.17400`). FFI : `synop_rl_refl_direct_reward_loss`. |
| `video_temporal_consistency_loss` | $w_1 \operatorname{mean}\|z_{t+1} - z_t\|_2^2 + w_2 \operatorname{mean}\|z_{t+1} - 2 z_t + z_{t-1}\|_2^2$ (lissage de mouvement d'ordre 1 + anti-scintillement d'ordre 2). | Distillation vidéo et façonnage de récompense RL. FFI : `synop_rl_video_temporal_consistency_loss`. |
| `audio_text_alignment_loss` | Pénalité quadratique sur les intervalles d'alignement duplex dont le ratio trames-par-jeton dérive hors de $[\rho_{\min}, \rho_{\max}]$. | Alignement de LM vocal duplex. FFI : `synop_rl_audio_text_alignment_loss`. |

### Entraîneur 6 — `OpdTrainer` (`crates/synop-framework/src/distill/opd.rs`)

- **Citations d'articles** : **Agarwal et al. (Google DeepMind, ICLR 2024)** — *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (`arXiv:2306.13649`, GKD) ; **Gu et al. (ICLR 2024)** — *MiniLLM* (`arXiv:2306.08543`) ; **Ko et al. (ICML 2024)** — *DistiLLM* (`arXiv:2402.03898`).
- **Objectif mathématique** : génère des trajectoires élève en politique via `RolloutBackend`, les évalue sous `TeacherPolicy` figée, minimise $w_{\text{distill}} D(\pi_S, \pi_T)$ (`opd_divergence_loss`) et combine optionnellement OPD + RLVR hybride via `opd_hybrid_advantage` et `grpo_loss` écrêtée lorsque `rl_weight > 0`.
- **Objets** : `OpdConfig`, `OpdTrainer<P: PolicyBackend>` (avec `RewardFn`, `WeightSyncPort` et `Callback` optionnels).
- **Pourquoi `distill::`** : le signal d'apprentissage central est la divergence de distribution enseignant-élève sur des rollouts auto-générés.
- **Exposition FFI** : `synop_rl_opd_trainer_{new,step,free}` (`SynopOpdTrainerHandle`, `SynopRlOpdConfig`).

### Entraîneur 7 — `DepthDistillationTrainer` (`crates/synop-framework/src/distill/depth_distillation.rs`)

- **Citations d'articles** : **Hinton, Vinyals & Dean (2015)** — *Distilling the Knowledge in a Neural Network* (`arXiv:1503.02531`) ; **Elhoushi et al. (Meta FAIR, ACL 2024)** — *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* (`arXiv:2404.16710`) ; **Geiping et al. (2025)** — *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach* (`arXiv:2502.05171`) ; **Leviathan, Kalman & Matias (Google Research, ICML 2023)** — *Fast Inference from Transformers via Speculative Decoding* (`arXiv:2211.17192`).
- **Objectif mathématique et gradients analytiques exacts** :
  Pour les logits élève $z_S$ à la profondeur de boucle $k$, les logits enseignant figés $z_T$ à la profondeur $k'$ ($k+1$ en mode `Ladder`, $K_{\max}$ en mode `TopTeacher`), des logits d'ancrage figés optionnels $z_A$, un jeton de vérité terrain optionnel $y$ et une température $T > 0$ :
  $$\mathcal{L} = w_{\text{kl}}\, T^2 D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}}\left(-\log p_S^{(1)}(y)\right) + w_{\text{anc}}\,\mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$
  Les gradients analytiques exacts sur l'ensemble du vocabulaire sont calculés en `f64` pour les quatre variantes de `OpdDivergenceKind` (`ForwardKl` : $T(p_S^{(T)} - p_T^{(T)})$ ; `ReverseKl` : $T p_S^{(T)} [(\log p_S^{(T)} - \log p_T^{(T)}) - \mathrm{KL}]$ ; dérivées exactes par jacobien softmax pour `GeneralizedJsd` et `SkewKl`). Calcule simultanément la probabilité théorique exacte d'acceptation auto-spéculative à 1 jeton pour `loop_draft` (Leviathan et al., 2023) :
  $$\alpha_{\text{accept}} = \sum_{v \in V} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v \in V} \left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$
- **Objets** : `DepthDistillationMode` (`Ladder`, `TopTeacher`), `DepthDistillationConfig`, `DepthDistillationStepOutput`, `DepthDistillationBatchReport`, `depth_ladder_schedule`, `depth_distillation_step`, `DepthDistillationTrainer` (`step_multi_depth`, maintenant en continu `per_depth_mean_kl` et `per_depth_mean_accept_prob`).
- **Pourquoi `distill::`** : distillation pure de connaissances profondeur-à-profondeur intra-modèle avec arrêt du gradient sur les boucles enseignant plus profondes.
- **Exposition FFI** : `synop_distill_depth_step` (`SynopDepthDistillationResult`, `SYNOP_DISTILL_MODE_*`, `SYNOP_DISTILL_DIV_*`).

### Entraîneur 8 — `DmdTrainer` (`crates/synop-framework/src/distill/dmd.rs`)

- **Citations d'articles** : **Yin et al. (MIT / Adobe, CVPR 2024)** — *One-step Diffusion with Distribution Matching Distillation* (`arXiv:2311.18828`) ; **Yin et al. (NeurIPS 2024)** — *Improved Distribution Matching Distillation for Fast Image Synthesis* (`arXiv:2405.14867`, DMD2) ; **Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`).
- **Objectif mathématique** : implémente la boucle DMD2 à deux échelles de temps : (1) génère $x_{\text{fake}} = G_\theta(z, c, 1)$ et re-bruite par interpolation Rectified Flow $x_t = (1-t)x_{\text{fake}} + t\epsilon$ ; (2) exécute `fake_score_steps_per_gen_step` mises à jour de débruitage en ligne de `ScoreCriticBackend` (`fake_score_denoising_loss`) ; (3) exécute en option les mises à jour du discriminateur GAN DMD2 (`dmd2_gan_critic_loss`/`dmd2_gan_generator_loss`) lorsque `real_sample` est fourni ; (4) met à jour `GeneratorBackend` avec `dmd_score_matching_grad` augmenté optionnellement de `dmd_regression_anchor_loss`.
- **Objets** : `DmdBatchItem`, `DmdConfig`, `DmdTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`.
- **Pourquoi `distill::`** : distille des enseignants de diffusion pré-entraînés multi-étapes vers des générateurs en 1 étape ou peu d'étapes en appariant les fonctions de score marginales.
- **Exposition FFI** : `synop_rl_dmd_trainer_{new,step,free}` (`SynopDmdTrainerHandle`, `SynopRlDmdConfig`) ainsi que les 5 noyaux de perte DMD/DMD2.

### Entraîneur 9 — `ScmTrainer` (`crates/synop-framework/src/distill/scm.rs`)

- **Citation d'article** : **Lu & Song (OpenAI, ICLR 2025)** — *Simplifying, Stabilizing and Scaling Continuous-Time Consistency Models* (`arXiv:2410.11081`, sCM / TrigFlow).
- **Objectif mathématique** : projette le latent propre $x_0$ et le bruit $\epsilon$ le long de la trajectoire sphérique TrigFlow $x_t = \cos(\frac{\pi}{2} t)\,x_0 + \sin(\frac{\pi}{2} t)\,\epsilon$, en imposant l'auto-cohérence $G_\theta(x_{t_{\text{hi}}}, c, t_{\text{hi}}) \approx \operatorname{sg}(G_\theta(x_{t_{\text{lo}}}, c, t_{\text{lo}}))$ (condition aux limites exacte $x_0$ pour $t_{\text{lo}} \le 10^{-4}$) via la perte Pseudo-Huber `scm_consistency_loss` pondérée par un préchauffage linéaire de la tangente $\min(1, (\text{step}+1)/\text{tangent\_warmup\_steps})$.
- **Objets** : `ScmBatchItem`, `ScmConfig`, `ScmTrainer<G: GeneratorBackend>`.
- **Pourquoi `distill::`** : distillation de cohérence en temps continu pour l'échantillonnage en 1 à 2 étapes sans récompenses ni fonctions de valeur MDP.
- **Exposition FFI** : `synop_rl_scm_consistency_loss`, `synop_rl_scm_trainer_{new,step,free}` (`SynopScmTrainerHandle`, `SynopRlScmConfig`).

### Entraîneur 10 — `MeanFlowTrainer` (`crates/synop-framework/src/distill/mean_flow.rs`)

- **Citation d'article** : **Geng et al. (CMU / MIT, NeurIPS 2025)** — *Mean Flows for One-step Generative Modeling* (`arXiv:2505.13447`).
- **Objectif mathématique et potentiel analytique exact** :
  Sur tout intervalle $[r, t] \subseteq [0, 1]$, construit la cible de vitesse moyenne avec arrêt du gradient (et écrêtage optionnel de la norme $L_2$ du JVP) :
  $$u_{\text{tgt}} = \operatorname{sg}\!\left(v_t - (t - r)\,\mathrm{JVP}\!\left(\frac{du}{dt}\right)\right), \qquad w = \operatorname{sg}\!\left(\frac{1}{(\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2 + c)^p}\right)$$
  $$\mathcal{L} = w \cdot \frac{1}{D}\|u_{\text{pred}} - u_{\text{tgt}}\|_2^2, \qquad \frac{\partial \Phi_p}{\partial u_{\text{pred}, i}} = w \cdot \frac{2}{D}(u_{\text{pred}, i} - u_{\text{tgt}, i})$$
  Calcule également la primitive exacte de potentiel lisse `effective_potential_loss` ($\frac{1}{D}\ln(1 + \|e\|_2^2/c)$ pour $p = 1$, ou $\frac{1}{D}\frac{(\|e\|_2^2 + c)^{1-p} - c^{1-p}}{1-p}$ pour $p \neq 1$) et `one_step_nfe_residual` ($\sqrt{\operatorname{MSE}}$).
- **Objets** : `MeanFlowConfig`, `MeanFlowStepOutput`, `mean_flow_step`, `mean_flow_fixed_weight_surrogate`, `MeanFlowTrainer` (`step_mean_flow`).
- **Pourquoi `distill::`** : distillation directe à 1 NFE par identité de vitesse moyenne du champ de flux.
- **Exposition FFI** : `synop_mean_flow_step` (`SynopMeanFlowResult`).

### Entraîneur 11 — `ShortcutScfmTrainer` (`crates/synop-framework/src/distill/shortcut_scfm.rs`)

- **Citations d'articles** : **Frans et al. (UC Berkeley, ICLR 2025)** — *One Step Diffusion via Shortcut Models* (`arXiv:2410.12557`) ; **Yang et al. (2024)** — *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency* (`arXiv:2407.02398`) ; **Lipman et al. (Meta AI, ICLR 2023)** — *Flow Matching for Generative Modeling* (`arXiv:2210.02747`).
- **Objectif mathématique** :
  Calcule le point milieu d'Euler $x_{t+d} = x_t + d\, s_1$ (`shortcut_midpoint_state`), les tailles de pas dyadiques $\{2^{-K}, \dots, 2^{-1}\}$ (`shortcut_step_sizes`), la cible d'auto-cohérence avec arrêt du gradient $s_{\text{tgt}} = \frac{1}{2}(s_1 + s_2)$ et combine trois termes EQM analytiques exacts :
  $$\mathcal{L} = \frac{w_{\text{sc}}}{D}\|s_{2d} - s_{\text{tgt}}\|_2^2 + \frac{w_{\text{fm}}}{D}\|s_{\text{base}} - v_{\text{true}}\|_2^2 + \frac{4 d^2 w_{\text{cum}}}{D}\|s_{2d} - s_{\text{cum}}\|_2^2$$
  en retournant les gradients analytiques exacts `d_s_2d` et optionnellement `d_s_base`.
- **Objets** : `ShortcutScfmConfig`, `ShortcutScfmStepOutput`, `shortcut_midpoint_state`, `cumulative_velocity_from_steps`, `shortcut_step_sizes`, `shortcut_scfm_step`, `ShortcutScfmTrainer` (`step_shortcut`).
- **Pourquoi `distill::`** : distillation pure par auto-cohérence de vitesse conditionnée par la taille de pas.
- **Exposition FFI** : `synop_shortcut_scfm_step` (`SynopShortcutScfmResult`).

### Entraîneur 12 — `AudioLmOpdTrainer` (`crates/synop-framework/src/distill/audio_opd.rs`)

- **Citations d'articles** : GKD (`arXiv:2306.13649`), MiniLLM (`arXiv:2306.08543`).
- **Objectif mathématique** : désaplatit `AudioLmRollout` en flux texte + $Q$ livres de codes RVQ et prend en charge deux régimes (`AudioLmOpdMode`) :
  - `SpeechToSpeech` : applique `opd_divergence_loss` pondérée sur le texte et l'ensemble des $Q$ livres de codes RVQ face à un enseignant Audio LM complet.
  - `TextTeacherToAudioStudent` : OPD inter-modal où un enseignant LLM purement textuel supervise le flux texte/sémantique (`text_weight`) tandis qu'une `ReferencePolicy` acoustique ancre les livres de codes RVQ par KL inverse (`acoustic_anchor_weight`) afin de préserver le naturel vocal et l'identité du locuteur.
- **Objets** : `AudioLmOpdMode`, `AudioLmOpdConfig`, `AudioLmOpdTrainer<P: PolicyBackend>`.
- **Pourquoi `distill::`** : distillation de connaissances en politique inter-modale/vocale pilotée par les log-probabilités de l'enseignant.
- **Exposition FFI** : `synop_rl_audio_lm_opd_trainer_{new,step,free}` (`SynopAudioLmOpdTrainerHandle`, `SynopRlAudioLmOpdConfig`).

### Entraîneur 13 — `OfflineStreamingConsistencyTrainer` (`crates/synop-framework/src/distill/asr_consistency.rs`)

- **Citation d'article** : **Yu et al. (Google, ICLR 2021)** — *Dual-mode ASR: Unify and Improve Streaming ASR with Full-context Modeling* (`arXiv:2010.06030`).
- **Objectif mathématique** :
  Distille les logits de trame d'un enseignant ASR hors ligne à contexte complet $z_{T,f}$ vers les logits d'un élève en flux continu par blocs à faible latence $z_{S,f}$ sur les trames actives $f \in \mathcal{F}_{\text{act}}$ :
  $$\mathcal{L} = w_{\text{distill}} \frac{T^2}{|\mathcal{F}_{\text{act}}|} \sum_{f \in \mathcal{F}_{\text{act}}} D\!\left(p_{T,f}^{(T)},\, p_{S,f}^{(T)}\right) + w_{\text{ce}} \frac{1}{|\mathcal{F}_{\text{lbl}}|} \sum_{f \in \mathcal{F}_{\text{lbl}}} \bigl(-\log p_{S,f}^{(1)}(y_f)\bigr)$$
  Calcule les gradients analytiques exacts par trame `d_student_logits[frame][vocab]`, l'accord global `top1_agreement` et l'accord CTC optionnel `non_blank_top1_agreement` (en excluant `blank_token_id`).
- **Objets** : `AsrConsistencyConfig`, `AsrConsistencyStepOutput`, `asr_consistency_sequence_step`, `asr_consistency_frame_step`, `OfflineStreamingConsistencyTrainer` (`step_sequence`, `step_frame`).
- **Pourquoi `distill::`** : distillation acoustique sur place du hors ligne vers le flux continu avec zéro exploration RL.
- **Exposition FFI** : natif Rust dans `synop-framework::distill` (réutilise `OpdDivergenceKind`).

### Entraîneur 14 — `SelfForcingVideoTrainer` (`crates/synop-framework/src/distill/self_forcing.rs`)

- **Citations d'articles** : **Huang et al. (Adobe Research / UT Austin, NeurIPS 2025)** — *Self Forcing: Bridging the Train-Test Gap in Autoregressive Video Diffusion* (`arXiv:2506.08009`) ; **Chen et al. (MIT, NeurIPS 2024)** — *Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion* (`arXiv:2407.01392`).
- **Objectif mathématique** : élimine le biais d'exposition autorégressif en déroulant $K$ segments causaux conditionnés sur **les propres segments précédemment générés par l'élève** (`build_causal_cond`), en exécutant le débruitage en ligne du critique de score synthétique sur les segments auto-déroulés, en appliquant `dmd_score_matching_grad` causal avec troncature optionnelle du gradient aux segments terminaux (`grad_horizon_chunks`) et en ajoutant les gradients de continuité inter-segments $2 w_{\text{seam}} (x_k - x_{k-1})/D$ aux côtés de `video_temporal_consistency_loss`.
- **Objets** : `SelfForcingVideoItem`, `SelfForcingConfig`, `SelfForcingVideoTrainer<G: GeneratorBackend, S: ScoreCriticBackend>`.
- **Pourquoi `distill::`** : distillation causale par appariement de score sur des trajectoires vidéo auto-déroulées.
- **Exposition FFI** : `synop_rl_self_forcing_video_trainer_{new,step,free}` (`SynopSelfForcingVideoTrainerHandle`, `SynopRlSelfForcingConfig`).

### Entraîneur 15 — `CausVidWorldDistillTrainer` (`crates/synop-framework/src/distill/causvid.rs`)

- **Citations d'articles** : **Yin et al. (MIT / Adobe, CVPR 2025)** — *From Slow Bidirectional to Fast Autoregressive Video Diffusion Models* (`arXiv:2412.07772`, CausVid) ; **Huang et al. (2025)** — *Vid2World: Crafting Video Diffusion Models to Interactive World Models* (`arXiv:2505.14357`).
- **Objectif mathématique** :
  Distille un enseignant bidirectionnel vers un modèle du monde causal conditionné par les actions sur $T$ images avec des poids normalisés $w_f$ (explicites ou géométriques `frame_weight_decay^f`) :
  - **Distillation de score / DMD** : cible effective $s_{\text{eff}, f} = s_{\text{teach}, f} - w_{\text{dmd}}\frac{s_{\text{fake}, f} - s_{\text{teach}, f}}{\text{norm}_f}$, perte $\ell_{\text{sm}}(f) = \frac{1}{D}\|s_{\text{stud}, f} - s_{\text{eff}, f}\|_2^2$.
  - **Cohérence du guidage par action** (`ActionGuidanceScores`) : aligne le delta d'action de l'élève sur le delta d'action mis à l'échelle de l'enseignant :
    $$\ell_{\text{act}}(f) = \frac{1}{D}\left\|(s_{\text{stud}, f} - s_{\text{stud,uncond}, f}) - \gamma_a (s_{\text{teach}, f} - s_{\text{teach,uncond}, f})\right\|_2^2$$
  Retourne les gradients analytiques exacts `d_student_score` et `d_student_uncond_score`.
- **Objets** : `CausVidConfig`, `ActionGuidanceScores<'a>`, `CausVidStepOutput`, `causvid_world_distill_step`, `CausVidWorldDistillTrainer` (`step_world_distill`).
- **Pourquoi `distill::`** : appariement de score bidirectionnel-vers-causal et distillation CFG/guidage par action.
- **Exposition FFI** : natif Rust dans `synop-framework::distill`.

### Entraîneur 16 — `ReflTrainer` (`crates/synop-framework/src/distill/refl.rs`)

- **Citations d'articles** : **Xu et al. (Tsinghua / Zhipu AI, NeurIPS 2023)** — *ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation* (`arXiv:2304.05977`, ReFL) ; **Clark et al. (Google DeepMind, ICLR 2024)** — *Directly Fine-Tuning Diffusion Models on Differentiable Rewards* (`arXiv:2309.17400`, DRaFT).
- **Objectif mathématique** : rétropropage les gradients analytiques de récompense directement à travers les dernières `trunc_backprop_steps` (DRaFT-$K$) via `DifferentiableReward::score_and_grad`, en combinant $-w_r \nabla_{\hat{v}} R$ avec les gradients d'EQM d'ancrage de vitesse/bruit pré-entraînés issus de `refl_direct_reward_loss`.
- **Objets** : trait `DifferentiableReward`, `ReflConfig`, `ReflTrainer<P: PolicyBackend>`.
- **Pourquoi `distill::`** : recourt à la différentiation analytique directe à travers un modèle de récompense différentiable + régression d'ancrage plutôt qu'aux gradients de politique RL stochastiques ou à l'échantillonnage préférentiel.
- **Exposition FFI** : `synop_rl_refl_direct_reward_loss`, `synop_rl_refl_trainer_{new,step,free}` (`SynopReflTrainerHandle`, `SynopRlReflConfig`).

---

## 7. Module IV : `rl::` — Apprentissage par renforcement pur (15 entraîneurs actifs couvrant 8 domaines)

### 7.1 Gradients de politique LLM en politique, RLVR agentique et Cascade RL (4 entraîneurs)

#### Entraîneur 17 — `PpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/ppo.rs`)
- **Citations d'articles** : PPO (Schulman et al., 2017, `arXiv:1707.06347`) ; GAE (Schulman et al., ICLR 2016, `arXiv:1506.02438`) ; InstructGPT RLHF (Ouyang et al., NeurIPS 2022, `arXiv:2203.02155`).
- **Objectif mathématique** : façonne les récompenses par jeton $r_t = -\beta_{\text{kl}} \widehat{\mathrm{KL}}_t + \mathbf{1}_{t=T-1} R_{\text{seq}}$, calcule les avantages `GaeEstimator` et cibles de valeur $R_t$ normalisés par séquence, et exécute `ppo_epochs` itérations minimisant $\mathcal{L}_{\text{PPO}} + c_{\text{vf}} \cdot \frac{1}{2T}\sum_t (V_\theta(s_t) - R_t)^2$.
- **Objets** : `PpoConfig`, `PpoTrainer<P: PolicyBackend>` (avec `ReferencePolicy`, `WeightSyncPort` et `Callback` optionnels).
- **Pourquoi `rl::`** : RLHF acteur-critique en politique canonique avec rollouts en ligne, régression de valeur critique et GAE.
- **Exposition FFI** : `synop_rl_ppo_trainer_{new,step,free}` (`SynopPpoTrainerHandle`, `SynopRlPpoConfig`).

#### Entraîneur 18 — `GrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/grpo.rs`)
- **Citations d'articles** : DeepSeekMath (`arXiv:2402.03300`), DeepSeek-R1 (`arXiv:2501.12948`), Dr. GRPO (`arXiv:2503.20783`), DAPO (`arXiv:2503.14476`), RLOO (`arXiv:2402.14740`), CISPO / MiniMax-M1 (`arXiv:2506.13585`), GSPO (`arXiv:2507.18071`).
- **Objectif mathématique** : génère `group_size` rollouts par invite, élimine optionnellement les groupes à variance nulle (`drop_zero_std_groups` lorsque $\sigma_g < 10^{-6}$, échantillonnage dynamique DAPO), calcule les avantages relatifs au groupe (`GrpoAdvantageKind::{StandardGrpo, DrGrpo, Rloo}`) et exécute `ppo_epochs` étapes de substitut masqué via `surrogate_policy_loss_masked` (`PpoClip`, `Cispo` ou `Gspo`). Prend uniformément en charge les charges utiles `Tokens`, `Agentic`, `Denoising`, `Video` et `AudioLm`.
- **Objets** : `GrpoAdvantageKind`, `GrpoConfig`, `GrpoTrainer<P: PolicyBackend>` (`train_step`, `train_prompt_batches`, `CheckpointPort` et `WeightSyncPort` optionnels).
- **Pourquoi `rl::`** : optimisation de politique RLVR en ligne relative au groupe sans critique.
- **Exposition FFI** : `synop_rl_grpo_trainer_{new,step,free}` (`SynopGrpoTrainerHandle`, `SynopRlGrpoConfig`) ainsi que `synop_rl_grpo_loss`, `synop_rl_grpo_loss_ex`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`.

#### Entraîneur 19 — `AgenticGrpoTrainer` (`crates/synop-framework/src/rl/trainers/llm/agentic_grpo.rs`)
- **Citations d'articles** : **Jin et al. (UIUC et al., 2025)** — *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning* (`arXiv:2503.09516`) ; **Feng et al. (ByteDance Seed, 2025)** — *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs* (`arXiv:2504.11536`) ; DAPO (`arXiv:2503.14476`) ; CISPO (`arXiv:2506.13585`) ; GSPO (`arXiv:2507.18071`).
- **Objectif mathématique** : étend GRPO à l'utilisation d'outils multi-tours et aux graphes de rôles multi-agents (`AgenticTrajectory`) :
  1. **Garde d'obsolescence / décalage de politique** : filtre les trajectoires dont le décalage de génération $\text{gen}_{\text{policy}} - \text{gen}_{\text{traj}} > \text{max\_policy\_lag}$.
  2. **Masquage strict des jetons d'environnement** : impose exactement une perte et un gradient de `0.0` sur les jetons `<tool_response>` (`loss_mask[t] == 0`).
  3. **Attribution hiérarchique de crédit processus + résultat** : calcule les rendements de processus par tour actualisés à rebours $G_k^{\text{turn}} = r_k^{\text{turn}} + \gamma_{\text{turn}} G_{k+1}^{\text{turn}}$ sur `turn_spans()` et attribue à chaque jeton actif du tour $k$ l'avantage combiné $\hat{A}_{k,t} = \hat{A}_{\text{outcome}} + w_{\text{turn}} G_k^{\text{turn}}$, optimisé avec DAPO Clip-Higher (`clip_low = 0.2, clip_high = 0.28`) et un `SurrogateObjective` sélectionnable.
- **Objets** : `AgenticGrpoConfig`, `AgenticGrpoTrainer<P: PolicyBackend>` (`train_step`, `train_prompt_batches`), journalisant `agentic/{active_token_fraction,masked_tokens,active_groups,dropped_zero_std_groups,dropped_stale_samples,mean_turns,max_policy_lag,unique_roles}`.
- **Pourquoi `rl::`** : RLVR agentique interactif multi-tours avec gardes de décalage hors politique et attribution de crédit par récompense de processus.
- **Exposition FFI** : orchestrateur avec état natif Rust dans `synop-framework::rl` ; les noyaux de substituts masqués sous-jacents (`synop_rl_ppo_clip_loss_masked`, `synop_rl_cispo_loss_masked`, `synop_rl_gspo_loss_masked`) sont exposés en FFI C99.

#### Entraîneur 20 — `CascadeRlOrchestrator` (`crates/synop-framework/src/rl/trainers/llm/cascade_rl.rs`)
- **Citation d'article** : **Wang et al. (Shanghai AI Laboratory, 2025)** — *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (`arXiv:2508.18265`, Cascade RL).
- **Objectif mathématique** : orchestre un pipeline RL grossier-à-fin en deux étapes sous un unique budget KL cumulé $B_{\text{total}}$ :
  1. **Étape 1 (`CascadeRlStage::OfflinePreference`)** : appelle `alignment::losses::dpo_loss` tout en comptabilisant la dépense KL par étape via `kl_divergence`.
  2. **Transfert explicite du budget KL (`CascadeKlHandoff`)** : déclenché par `CascadeTransitionPolicy::{Either, Both}` sur `min_offline_steps`, `target_margin`, `max_offline_steps` ou le plafond KL de l'étape 1 $B_{\text{total}} \cdot f_{\text{off}}$ (ou manuellement via `force_transition_to_online`). Transfère $B_{\text{on}} = \max(0, B_{\text{total}} - \mathrm{KL}_{\text{off}})$ et resserre la pénalité initiale de l'étape 2 $\beta_{\text{on}} = \min\!\bigl(\beta_{\max},\, \beta_{\text{init}} \cdot \frac{B_{\text{on,nom}}}{\max(B_{\text{on}}, 10^{-6})}\bigr)$ dès que l'étape 1 dépasse son allocation.
  3. **Étape 2 (`CascadeRlStage::OnlineGrpo`)** : exécute `grpo_loss_masked` (GRPO standard ou Dr. GRPO) avec resserrement dynamique de $\beta_{\text{on}}$ dès que le budget restant passe sous $0.5 B_{\text{on}}$.
- **Objets** : `CascadeRlStage`, `CascadeTransitionPolicy`, `CascadeRlConfig`, `CascadeKlHandoff`, `CascadeOfflineStepOutput`, `CascadeOnlineStepOutput`, `CascadeRlTelemetry`, `CascadeRlOrchestrator` (`step_offline_preference`, `force_transition_to_online`, `step_online_grpo`, `telemetry`).
- **Pourquoi `rl::`** : régit un cursus RL en ligne de bout en bout dont la machine à états à budget KL pilote le GRPO en ligne de l'étape 2.
- **Exposition FFI** : orchestrateur natif Rust au-dessus des fonctions exposées en FFI `synop_rl_dpo_loss` et `synop_rl_grpo_loss_ex`.

---

### 7.2 RL de diffusion / flux image et vidéo (2 entraîneurs)

#### Entraîneur 21 — `FlowGrpoTrainer` & GRPO-Guard (`crates/synop-framework/src/rl/trainers/diffusion/flow_grpo.rs`)
- **Citations d'articles** : **Black et al. (UC Berkeley, ICLR 2024)** — *Training Diffusion Models with Reinforcement Learning* (`arXiv:2305.13301`, DDPO) ; **Liu et al. (NeurIPS 2025)** — *Flow-GRPO: Training Flow Matching Models via Online RL* (`arXiv:2505.05470`) ; **Xue et al. (2025)** — *DanceGRPO: Unleashing GRPO on Visual Generation* (`arXiv:2505.07818`) ; **Wang et al. (2025)** — *GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping* (`arXiv:2510.22319`).
- **Objectif mathématique** : optimise les rollouts 5D `[B, T, C, H, W]` `DenoisingTrajectory` via `ddpo_flow_grpo_loss` avec une amplification optionnelle des étapes vidéo initiales à intermédiaires (`video_early_step_boost`). Lorsque `GrpoGuardConfig` est attachée (`with_grpo_guard`), calcule par groupe et par pas de temps la variance inter-groupe des log-ratios $\sigma_t = \sqrt{\operatorname{Var}_g(\delta_t) + \epsilon_v}$, régule l'échelle $s_t = \max(1, \sigma_t / \sigma_{\text{target}})$ (ou systématiquement $s_t = \sigma_t / \sigma_{\text{target}}$ lorsque `always_normalize = true`), forme les ratios régulés $\tilde{r}_i = \operatorname{clip}(\exp(\delta_i / s_t), 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})$ et applique la mise à l'échelle exacte du gradient par règle de la chaîne $-w_t r_i \hat{A}_i / s_t$ afin de prévenir la sur-optimisation implicite de la récompense sur les étapes de bruit à forte variance.
- **Objets** : `GrpoGuardConfig`, `GrpoGuardRatioOutput`, `grpo_guard_regulated_ratio`, `FlowGrpoConfig`, `FlowGrpoTrainer<P: PolicyBackend>`.
- **Pourquoi `rl::`** : RL en ligne par gradient de politique EDS sur des MDP de débruitage multi-étapes.
- **Exposition FFI** : `synop_grpo_guard_regulated_ratio` (`SynopGrpoGuardConfig`, `SynopGrpoGuardResult`), `synop_rl_ddpo_flow_grpo_loss`, `synop_rl_flow_grpo_trainer_{new,step,free}` (`SynopFlowGrpoTrainerHandle`, `SynopRlFlowGrpoConfig`).

#### Entraîneur 22 — `VideoGrpoTrainer` (`crates/synop-framework/src/rl/trainers/video/video_grpo.rs`)
- **Citations d'articles** : DanceGRPO (`arXiv:2505.07818`), Diffusion Forcing (`arXiv:2407.01392`).
- **Objectif mathématique** : évalue les segments de `VideoTrajectory` avec la récompense façonnée $r_{\text{shaped}} = r_{\text{raw}} - \mathcal{L}_{\text{temp}}(\text{frame\_latents}; w_{\text{smooth}}, w_{\text{flicker}})$ (`video_temporal_consistency_loss`), normalise les avantages de groupe (`StandardGrpo`/`DrGrpo`/`Rloo`) et met à jour les log-probabilités de segment via `ddpo_flow_grpo_loss` avec `early_chunk_weight` mettant l'accent sur les premiers segments de mise en page et de mouvement.
- **Objets** : `VideoGrpoConfig`, `VideoGrpoTrainer<P: PolicyBackend>`.
- **Pourquoi `rl::`** : RL en ligne relatif au groupe avec façonnage spatio-temporel de récompense sur des trajectoires de génération vidéo.
- **Exposition FFI** : `synop_rl_video_grpo_trainer_{new,step,free}` (`SynopVideoGrpoTrainerHandle`, `SynopRlVideoGrpoConfig`).

---

### 7.3 RL pour modèles de langage audio (1 entraîneur)

#### Entraîneur 23 — `AudioLmGrpoTrainer` (`crates/synop-framework/src/rl/trainers/audio_lm/audio_grpo.rs`)
- **Citations d'articles** : DeepSeekMath (`arXiv:2402.03300`), SpeechAlign (`arXiv:2404.05600`).
- **Objectif mathématique** : façonne les récompenses vocales multi-axes avec une pénalité de débit vocal duplex $r = r_{\text{raw}} - w_{\text{align}} \mathcal{L}_{\text{align}}(\text{alignment\_spans})$, calcule les avantages de groupe et applique `rvq_multi_codebook_grpo_loss` avec un `text_weight` et des `codebook_weights` distincts par livre de codes. Fournit également `negative_wer_reward(reference_words, hypothesis_words)`, calculant la distance d'édition de Levenshtein exacte au niveau des mots $-\mathrm{edit\_dist}(R, H) / \max(|R|, 1) \in (-\infty, 0]$ pour un RLVR ASR/TTS vérifiable.
- **Objets** : `AudioLmGrpoConfig`, `negative_wer_reward`, `AudioLmGrpoTrainer<P: PolicyBackend>`.
- **Pourquoi `rl::`** : optimisation de politique en ligne relative au groupe sur des flux d'actions conjoints texte + RVQ multi-livres de codes.
- **Exposition FFI** : `synop_negative_wer_reward`, `synop_rl_rvq_multi_codebook_grpo_loss`, `synop_rl_audio_text_alignment_loss`, `synop_rl_audio_lm_grpo_trainer_{new,step,free}` (`SynopAudioLmGrpoTrainerHandle`, `SynopRlAudioLmGrpoConfig`).

---

### 7.4 RL de contrôle général en politique et hors politique (3 entraîneurs)

#### Entraîneur 24 — `EnvPpoTrainer` (`crates/synop-framework/src/rl/trainers/control/env_ppo.rs`)
- **Citations d'articles** : PPO (`arXiv:1707.06347`), GAE (`arXiv:1506.02438`).
- **Objectif mathématique** : collecte `rollout_steps * num_envs` transitions depuis un `VecEnv` vectorisé, amorce les valeurs finales non terminales $V(s_T)$ pour des avantages et rendements `GaeEstimator` exacts par environnement, et exécute `ppo_epochs` mises à jour de substitut écrêté + EQM critique via `ControlActorCritic`.
- **Objets** : `ActorCriticAction`, `ActorCriticEval`, trait `ControlActorCritic`, `EnvPpoConfig`, `EnvPpoTrainer<A: ControlActorCritic, E: VecEnv>`.
- **Pourquoi `rl::`** : RL d'environnement acteur-critique en politique vectorisé classique.
- **Exposition FFI** : `synop_rl_env_ppo_trainer_{new,step,free}` (`SynopEnvPpoTrainerHandle`, `SynopRlEnvPpoConfig`).

#### Entraîneur 25 — `SacTrainer` (`crates/synop-framework/src/rl/trainers/control/sac.rs`)
- **Citations d'articles** : **Haarnoja et al. (UC Berkeley, ICML 2018)** — *Soft Actor-Critic* (`arXiv:1801.01290`) ; **Haarnoja et al. (2018)** — *Soft Actor-Critic Algorithms and Applications* (`arXiv:1812.05905`) ; **Fujimoto et al. (ICML 2018)** — double Q écrêté (`arXiv:1802.09477`) ; **Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`).
- **Objectif mathématique** : contrôle continu hors politique à entropie maximale avec critiques cibles jumeaux écrêtés $y = r + \gamma (1 - d) \bigl(\min(Q_{\bar{1}}, Q_{\bar{2}})(s', a') - \alpha \log \pi(a' \mid s')\bigr)$, `sac_critic_loss` avec mises à jour de priorité PER, `sac_actor_loss`, mise à jour duale automatique de la température sur $\log \alpha \in [-10, 4]$ (`sac_alpha_loss`) et mises à jour cibles de Polyak $\bar{\theta} \leftarrow \tau \theta + (1 - \tau)\bar{\theta}$.
- **Objets** : `SacActorSample`, trait `SacAgentBackend`, `SacConfig`, `SacTrainer<A: SacAgentBackend, E: Env, B: ReplayBuffer>`.
- **Pourquoi `rl::`** : contrôle acteur-critique hors politique à entropie maximale avec mémoire de rejeu.
- **Exposition FFI** : `synop_rl_sac_{critic,actor,alpha}_loss`, `synop_rl_sac_trainer_{new,step,free}` (`SynopSacTrainerHandle`, `SynopRlSacConfig`).

#### Entraîneur 26 — `DqnTrainer` (`crates/synop-framework/src/rl/trainers/control/dqn.rs`)
- **Citations d'articles** : **van Hasselt, Guez & Silver (DeepMind, AAAI 2016)** — *Deep Reinforcement Learning with Double Q-learning* (`arXiv:1509.06461`) ; **Schaul et al. (ICLR 2016)** — PER (`arXiv:1511.05952`).
- **Objectif mathématique** : exploration $\epsilon$-gloutonne à recuit linéaire avec découplage de cible Double-DQN (sélection argmax en ligne évaluée par le réseau cible) :
  $$y = r + \gamma (1 - d)\, Q_{\text{target}}\!\left(s',\, \arg\max_{a'} Q_{\text{online}}(s', a')\right)$$
  Minimise `double_dqn_huber_loss` pondérée par IS, met à jour les priorités PER à partir des erreurs TD et synchronise les cibles toutes les `target_update_every` étapes de gradient (copie dure pour `target_tau == 1.0` ou mise à jour douce de Polyak).
- **Objets** : trait `DqnAgentBackend`, `DqnConfig`, `DqnTrainer<A: DqnAgentBackend, E: Env, B: ReplayBuffer>`.
- **Pourquoi `rl::`** : contrôle TD discret hors politique fondé sur la valeur.
- **Exposition FFI** : `synop_rl_double_dqn_huber_loss`, `synop_rl_dqn_trainer_{new,step,free}` (`SynopDqnTrainerHandle`, `SynopRlDqnConfig`).

---

### 7.5 RL multi-agents CTDE (1 entraîneur)

#### Entraîneur 27 — `MappoTrainer` (`crates/synop-framework/src/rl/trainers/multi_agent/mappo.rs`)
- **Citation d'article** : **Yu et al. (Tsinghua / UC Berkeley, NeurIPS 2022)** — *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (`arXiv:2103.01955`).
- **Objectif mathématique** : implémente l'entraînement centralisé avec exécution décentralisée (CTDE) : chaque agent $i$ sélectionne ses actions uniquement à partir de son observation locale $o_i$, tandis que son critique estime $V_i(s_{\text{global}})$ lorsque `use_centralized_critic = true` (MAPPO) ou $V_i(o_i)$ lorsque `false` (IPPO). Prend en charge le mélange de récompenses coopératif/à motifs mixtes $r_i^{\text{blend}} = w r_i + (1 - w) r_{\text{team}}$, le GAE par agent avec amorçage de valeur centralisé, `ppo_clip_loss_masked` et la publication optionnelle via `WeightSyncPort`.
- **Objets** : `MappoConfig`, `MappoTrainer<A: MultiAgentActorCritic, E: MultiAgentEnv>`.
- **Pourquoi `rl::`** : RL acteur-critique multi-agents en politique sur des environnements multi-agents simultanés.
- **Exposition FFI** : entraîneur natif Rust dans `synop-framework::rl` construit au-dessus des composants exposés en FFI `ppo_clip_loss_masked` et `GaeEstimator`.

---

### 7.6 RL fondé sur un modèle du monde (1 entraîneur)

#### Entraîneur 28 — `DreamerTrainer` (`crates/synop-framework/src/rl/trainers/world/dreamer.rs`)
- **Citations d'articles** : **Hafner et al. (Google DeepMind, 2023 / Nature 2025)** — *Mastering Diverse Domains through World Models* (`arXiv:2301.04104`, DreamerV3) ; **Sutton (ACM SIGART Bulletin, 1991)** — *Dyna* (`DOI: 10.1145/122344.122377`).
- **Objectif mathématique** : alterne (1) la collecte dans l'environnement réel via `WorldModelBackend::act_real`, (2) l'entraînement du modèle du monde (dynamique latente + reconstruction + récompense + continuation) sur des lots de rejeu (`WorldModelUpdateStats` avec `world_dynamics_kl_loss` à bits libres), (3) des rollouts d'imagination latente de longueur `imagination_horizon` et (4) les mises à jour acteur-critique dans l'imagination à l'aide de `dreamer_lambda_returns` et des avantages $\hat{A}_t = R_t^\lambda - V(z_t)$.
- **Objets** : `DreamerConfig`, `DreamerTrainer<W: WorldModelBackend, E: Env, B: ReplayBuffer>`.
- **Pourquoi `rl::`** : RL fondé sur un modèle optimisant le comportement acteur-critique au sein de l'imagination d'un modèle du monde latent appris.
- **Exposition FFI** : `synop_rl_dreamer_lambda_returns`, `synop_rl_world_dynamics_kl_loss`, `synop_rl_symlog`, `synop_rl_symexp`, `synop_rl_dreamer_trainer_{new,step,free}` (`SynopDreamerTrainerHandle`, `SynopRlDreamerConfig`).

---

### 7.7 RL robotique et VLA par segments d'actions / politiques de flux (3 entraîneurs)

#### Entraîneur 29 — `RoboticsChunkPpoTrainer` (`crates/synop-framework/src/rl/trainers/robotics/chunk_ppo.rs`)
- **Citations d'articles** : **Zhao et al. (Stanford / UC Berkeley, RSS 2023)** — *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (`arXiv:2304.13705`, ACT Action Chunking) ; PPO (`arXiv:1707.06347`) ; Dyna (`DOI: 10.1145/122344.122377`).
- **Objectif mathématique** : exécute des rollouts de segments d'actions `[horizon * action_dim]` à horizon fuyant avec projection déterministe de sûreté physique (`clamp_action_chunk_safe` : impose les bornes articulaires $[l_d, h_d]$ et la limite de vitesse de balayage consécutive $|a_{t,d} - a_{t-1,d}| \le \Delta_{\max}$, en réévaluant la log-probabilité exacte exécutée lors d'un écrêtage et en façonnant la récompense $r_{\text{shaped}} = r - c_{\text{safe}} \cdot N_{\text{viol}}$). Ancre les mises à jour de politique sur une politique de référence VLA/BC pré-entraînée via `kl_beta` et mélange optionnellement des segments synthétiques Dyna / World-Action-Model (`ChunkWorldImaginer`) avec un GAE segmenté et un poids de gradient $w_{\text{imag}} / (1 + w_{\text{imag}})$.
- **Objets** : `clamp_action_chunk_safe`, `RoboticsChunkPpoConfig`, `RoboticsChunkPpoTrainer<P: ActionChunkPolicy, E: ActionChunkEnv>`.
- **Pourquoi `rl::`** : PPO robotique en politique à horizon fuyant avec contraintes de sûreté et mélange d'imagination Dyna.
- **Exposition FFI** : entraîneur natif Rust dans `synop-framework::rl` construit au-dessus des composants exposés en FFI `ppo_clip_loss_masked` et `GaeEstimator`.

#### Entraîneur 30 — `ReinFlowTrainer` (`crates/synop-framework/src/rl/trainers/robotics/reinflow.rs`)
- **Citation d'article** : **Zhang et al. (NeurIPS 2025)** — *ReinFlow: Fine-tuning Flow Matching Policy with Online Reinforcement Learning* (`arXiv:2505.22094`).
- **Objectif mathématique et gradients analytiques exacts** :
  Convertit une politique EDO Flow Matching déterministe en $K$ étapes en une EDS gaussienne en temps discret en injectant un bruit d'étape apprenable $\sigma_{k,d} = \exp(\log \sigma_{k,d})$ (borné dans `min_log_sigma..=max_log_sigma`) :
  $$\log \pi_\theta(\tau) = \sum_{k=0}^{K-1} \left[-\frac{1}{2}\sum_{d=0}^{D-1} \left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} + 2\log\sigma_{k,d} + \ln(2\pi)\right)\right]$$
  $$H(\pi_\theta) = \sum_{k=0}^{K-1}\sum_{d=0}^{D-1} \left(\log\sigma_{k,d} + \frac{1 + \ln(2\pi)}{2}\right), \qquad \mathcal{L} = -\min(r\hat{A}, \tilde{r}\hat{A}) - c_{\text{ent}} H(\pi_\theta) + \beta_{\text{kl}} \widehat{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$
  Calcule les gradients analytiques exacts par rapport aux moyennes de flux et au bruit d'exploration :
  $$\frac{\partial \mathcal{L}}{\partial \mu_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta} \cdot \frac{a_{k+1,d} - \mu_{k,d}}{\sigma_{k,d}^2}, \qquad \frac{\partial \mathcal{L}}{\partial \log \sigma_{k,d}} = \frac{\partial \mathcal{L}}{\partial \log \pi_\theta}\left(\frac{(a_{k+1,d} - \mu_{k,d})^2}{\sigma_{k,d}^2} - 1\right) - c_{\text{ent}}$$
- **Objets** : `ReinFlowConfig`, `ReinFlowStepOutput`, `ReinFlowTrajectoryInput<'a>`, `ReinFlowGroupReport`, `reinflow_gaussian_log_prob`, `reinflow_step_loss`, `ReinFlowTrainer` (`step_trajectory` pour PPO, `step_group` pour GRPO / Dr. GRPO relatif au groupe).
- **Pourquoi `rl::`** : RL en ligne par gradient de politique EDS ajustant directement des politiques robotiques/VLA de Flow Matching multi-étapes.
- **Exposition FFI** : `synop_reinflow_step_loss` (`SynopReinFlowConfig`, `SynopReinFlowResult`).

#### Entraîneur 31 — `FlowQlearningTrainer` (`crates/synop-framework/src/rl/trainers/robotics/flow_qlearning.rs`)
- **Citations d'articles** : **Park, Li & Levine (UC Berkeley, ICML 2025)** — *Flow Q-Learning* (`arXiv:2502.02538`, FQL) ; **Liu, Gong & Liu (ICLR 2023)** — *Rectified Flow* (`arXiv:2209.03003`).
- **Objectif mathématique (mise à jour en 3 termes sans BPTT)** :
  Élimine la rétropropagation instable à travers les EDO de flux multi-étapes grâce à trois termes simultanés :
  1. **Perte de clonage comportemental (BC) de flux multi-étapes** (utilisant `flow_bc_interpolant` $a_t = (1-t)a_0 + t a_1$) : $\mathcal{L}_{\text{bc}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2$, gradient $\frac{2 w_{\text{bc}}}{D}(v_\theta - (a_1 - a_0))$.
  2. **Perte critique TD de Bellman** : $y = r + \gamma(1-d)Q_{\bar{\psi}}(s', a')$, $\mathcal{L}_q = (Q_\psi - y)^2$, gradient $2 w_q (Q_\psi - y)$.
  3. **Perte d'acteur distillé en une étape (zéro rétropropagation dans l'EDO)** :
     $$\mathcal{L}_{\pi_1} = -Q_\psi(s, a_{\text{1step}}) + \frac{\alpha_{\text{distill}}}{D}\|a_{\text{1step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2, \qquad \frac{\partial \mathcal{L}_{\text{tot}}}{\partial a_{\text{1step}, i}} = w_a\!\left(-\frac{\partial Q_\psi}{\partial a_i} + \frac{2\alpha_{\text{distill}}}{D}(a_{\text{1step}, i} - a_{\text{flow}, i})\right)$$
- **Objets** : `FlowQlearningConfig`, `FqlStepInput<'a>`, `FqlStepOutput`, `FqlBatchReport`, `flow_bc_interpolant`, `fql_step`, `FlowQlearningTrainer` (`step_fql`, `step_fql_batch`).
- **Pourquoi `rl::`** : acteur-critique Q-learning hors politique / hors-ligne-vers-en-ligne optimisant des politiques de flux expressives par sauvegardes de Bellman.
- **Exposition FFI** : `synop_fql_step` (`SynopFqlConfig`, `SynopFqlResult`).

---

## 8. Décisions calibrées Système-1 (`synop-serve::exec::decision`) & RLCD Couche 6 (`synop-framework::rl::calibrated_decision`)

**Articles vérifiés** :
- **Gneiting & Raftery (Journal of the American Statistical Association, 2007)** — *Strictly Proper Scoring Rules, Prediction, and Estimation* (`DOI: 10.1198/016214506000001437`)
- **Guo, Pleiss, Sun & Weinberger (Cornell, ICML 2017)** — *On Calibration of Modern Neural Networks* (`arXiv:1706.04599`)
- **Geifman & El-Yaniv (Technion, NeurIPS 2017)** — *Selective Classification for Deep Neural Networks* (`arXiv:1705.08500`)

### 8.1 Moteur d'exécution d'inférence pure Couche 5 (`crates/synop-serve/src/exec/decision.rs`)

La Couche 5 élimine la taxe de verbalisation autorégressive en compilant des ensembles bornés de candidats en un trie sans préfixe, en évaluant les candidats en $O(1)$ sans étape de décodage supplémentaire (chemin rapide mono-jeton) ou une seule fois par arête de préfixe partagé (chemin multi-jetons), en calibrant les probabilités par mise à l'échelle de température de Newton-Raphson amorti et en appliquant des portes d'abstention de classification sélective avant d'invoquer la délibération Système-2. La Couche 5 n'importe aucun module de la Couche 6.

| Objet Rust | Mécanisme mathématique / algorithmique | Rôle et exposition FFI |
| :--- | :--- | :--- |
| `TrieNode`, `CandidateScoreVector`, `CandidateSuffixTrie` | Trie sans préfixe alloué en arène (`nodes[0]` = racine, indice parent toujours `<` indice enfant). `from_candidates` rejette les chevauchements ; `from_candidates_with_eos` ajoute `eos_token_id` aux préfixes stricts en $O(\sum_k |c_k|)$. Le chemin rapide mono-jeton (`score_single_token_logits`) calcule exactement en `f64` $\ell_k = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$ ; le chemin multi-jetons (`score_trie_log_probs`) interroge `node_log_probs(parent, tok)` au plus une fois par arête du trie et somme $\ell_k = \sum_{e \in \text{path}(k)} \log P(e)$. Produit `probabilities`, `confidence` ($\max_k p_k$), `margin` ($p_{(1)} - p_{(2)}$), `entropy` ($-\sum_k p_k \ln p_k$) et `normalized_entropy` ($H / \ln K \in [0, 1]$). | Évaluation exacte des candidats sans taxe de verbalisation. FFI : `synop_serve_score_decision_candidates`. |
| `DecisionPrimitive`, `BinaryDecision`, `ChoiceDecision`, `OrdinalScoreDecision`, `DecisionOutput`, `evaluate_from_candidate_log_scores` | Schémas fortement typés : `Binary` (`verdict = p_pos >= p_neg`), `Choice` ($K \ge 2$) et `OrdinalScore` ($K \ge 2$ niveaux finis de grille d'évaluation $\ell_k$ calculant exactement $\mathbb{E}[L] = \sum_k \ell_k p_k$, $\operatorname{Var}(L) = \sum_k p_k(\ell_k - \mathbb{E}[L])^2$, $\sigma_L = \sqrt{\operatorname{Var}(L)}$). | Verdicts de décision typés et statistiques d'incertitude. FFI : `synop_serve_score_decision_candidates` (`SynopServeDecisionSummary`). |
| `CalibrationMetrics` & `compute_calibration_metrics` | Classes d'histogramme de confiance de largeur égale $B_b = [b/M, (b+1)/M)$ (Guo et al., 2017) : $\mathrm{ECE} = \sum_b \frac{|B_b|}{N}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$, $\mathrm{MCE} = \max_{b:|B_b|>0}|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)|$, score multi-classe $\mathrm{Brier} = \frac{1}{N}\sum_{i,k}(p_{i,k} - \mathbf{1}[k=y_i])^2$ et $\mathrm{NLL}$. | Diagnostics de calibration sur jeu de validation. FFI : `synop_serve_compute_calibration_metrics` (`SynopServeCalibrationMetrics`). |
| `TemperatureScaler` (`new`, `fit_from_logits`, `apply`, `apply_batch`) | Optimise $T = e^u$ ($\beta = e^{-u}$, $u \in [-10, 10]$) en minimisant la NLL du lot par Newton-Raphson amorti avec dérivées analytiques exactes : $g(u) = \frac{1}{N}\sum_i \beta(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i])$, courbure de Fisher $F(u) = \frac{\beta^2}{N}\sum_i \operatorname{Var}_{p_i}(Z_i)$, hessienne exacte $H(u) = F(u) - g(u)$, garde de définie-positivité ($\kappa = H$ si $H > 10^{-8}$ sinon $\max(F, 10^{-6})$), bornage du pas $[-4, 4]$ et recherche linéaire par rebroussement d'Armijo ($c_1 = 10^{-4}$). | Calibration post-hoc préservant l'exactitude argmax (Guo et al., 2017). FFI : `synop_serve_fit_temperature_newton`. |
| `EscalationReason`, `EscalationDecision`, `EscalationPolicy` | Porte d'abstention par classification sélective (Geifman & El-Yaniv, 2017) vérifiant 4 bornes orthogonales : `min_confidence` (`0.70`), `min_margin` (`0.15`), `max_normalized_entropy` (`0.65`) et `max_ordinal_std` optionnelle. Émet `FastAccept` ssi aucune borne n'est violée, sinon `EscalateSystem2 { reasons }`. | Politique de routage Système-1 $\to$ Système-2. FFI : `synop_serve_evaluate_escalation_gate` (`SynopServeEscalationResult`, `SYNOP_SERVE_ESCALATE_*`). |
| `DecisionGateTelemetry`, `DecisionGateTelemetrySnapshot`, `DecisionEvalReport`, `DecisionRuntime` | Compteurs d'audit `AtomicU64` sans verrou (`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`) composés avec `TemperatureScaler` et `EscalationPolicy` derrière `evaluate_single_token`, `evaluate_trie` et `evaluate_log_scores`. | Audit/télémétrie de production et façade unifiée de décision Couche 5. |

### 8.2 RLCD Couche 6 : règles de score propres et rétropropagation factorisée sur l'arbre (`crates/synop-framework/src/rl/calibrated_decision.rs`)

Alors que la mise à l'échelle de température post-hoc n'ajuste qu'un unique scalaire $T$, **RLCD (Reinforcement Learning for Calibrated Decisions)** entraîne directement les poids de la politique sous des règles de score strictement propres (Gneiting & Raftery, 2007) afin que la perte espérée soit uniquement minimisée si et seulement si les probabilités prédites $p_\theta = \operatorname{softmax}(s/\tau)$ correspondent à la véritable distribution conditionnelle des issues $q^*$ :

1. **`ProperScoringRule` (`LogScore`, `BrierScore`, `SphericalScore`, `CalibratedHybrid`)** :
   Sur les logits mis à l'échelle $u = s / \tau$, les probabilités $p = \operatorname{softmax}(u)$ et une cible dure ou douce sur le simplexe $q \in \Delta^{K-1}$ (`DecisionTarget::{Hard, Soft}`) :
   - **`LogScore`** : $\mathcal{L}_{\log} = -\sum_k q_k \log p_k$, gradient analytique $\frac{\partial \mathcal{L}}{\partial u_i} = p_i - q_i$.
   - **`BrierScore`** : $\mathcal{L}_{\text{Brier}} = \sum_k (p_k - q_k)^2$, gradient exact par jacobien softmax $\frac{\partial \mathcal{L}}{\partial u_i} = p_i \bigl(2(p_i - q_i) - \sum_j 2 p_j (p_j - q_j)\bigr)$.
   - **`SphericalScore`** : $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$, gradient exact via $\frac{\partial \mathcal{L}}{\partial p_i} = -\frac{q_i - \alpha (p_i / \|p\|_2)}{\|p\|_2}$ ($\alpha = \langle q, p\rangle / \|p\|_2$) composé avec le jacobien softmax.
   - **`CalibratedHybrid`** : combinaison pondérée non négative des trois règles propres augmentée de la perte de marge par liste lisse $C^\infty$ (`TreeListwiseMarginLoss`).
2. **`TreeListwiseMarginLoss`** :
   Définit le logit maximal lisse des concurrents $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$ et évalue $\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}(m + M_{-y} - u_y)$ (et la marge espérée $\sum_y q_y \mathcal{L}_{\text{margin}}(u, y)$ pour les cibles douces), produisant les gradients exacts $-\sigma(\text{viol})$ sur la cible $y$ et $+\sigma(\text{viol}) \operatorname{softmax}_{k \neq y}(u_k)$ sur les concurrents.
3. **Ancrage KL de référence figé (`CalibratedDecisionObjective`)** :
   Ajoute $\beta_{\text{kl}}\,\mathrm{KL}(p_\theta \,\|\, p_{\text{ref}})$ où $p_{\text{ref}} = \operatorname{softmax}(r / \tau)$ (identiquement `0.0` dès que $s = r + c \mathbf{1}$), avec le gradient exact $\beta_{\text{kl}} p_i \bigl((\log p_i - \log p_{\text{ref}, i}) - \mathrm{KL}\bigr) / \tau$.
4. **Rétropropagation factorisée sur les arêtes du trie (`calibrated_decision_loss`, `tree_factorized_calibrated_loss`, `tree_factorized_calibrated_soft_loss`, `tree_path_calibrated_step`, `CalibratedDecisionLossOutput`, `CalibratedDecisionStepOutput`)** :
   Parce que les log-scores de chemin des candidats sont additifs ($s_k = \sum_{e \in \text{path}(k)} z_e$), `tree_path_calibrated_step` rétropropage les gradients exacts par arête $g_e = \sum_{k:\, e \in \text{path}(k)} \frac{\partial \mathcal{L}}{\partial s_k}$. Par invariance par translation du softmax ($\sum_k \frac{\partial \mathcal{L}}{\partial s_k} = 0$), **chaque arête de préfixe racine partagé reçoit automatiquement un gradient exactement égal à `0.0`**.
5. **Récompenses RLCD en ligne bornées strictement propres et évaluation de calibration par lot (`rlcd_reward_from_outcome`, `evaluate_calibrated_batch`, `evaluate_calibrated_soft_batch`, `BatchCalibrationStats`)** :
   Associe les probabilités catégorielles $p$ et l'issue observée $y$ à des récompenses bornées strictement propres dans $[0, 1]$ (`LogScore` : $1 + \frac{\ln\max(p_y, 10^{-12})}{-\ln(10^{-12})}$ ; `BrierScore` : $1 - \frac{1}{2}\|p - e_y\|_2^2$ ; `SphericalScore` : $p_y / \|p\|_2$ ; `CalibratedHybrid` : combinaison convexe des termes propres uniquement, omettant explicitement le terme de marge afin de préserver la propreté stricte !).
6. **Exposition FFI (`crates/synop-ffi/src/rl/calibrated_masked.rs`)** : `synop_rl_calibrated_decision_loss` (`SynopRlCalibratedLossResult`, `SYNOP_RL_SCORING_*`), `synop_rl_rlcd_reward`.

---

## 9. Matrice de référence maître des 31 entraîneurs et bibliographie vérifiée

### 9.1 Les 31 entraîneurs actifs — Matrice de taxonomie, d'articles et de parité FFI

| # | Entraîneur actif | Module | Fichier source | Article(s) primaire(s) | Exposition FFI (`synop-ffi`) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `SftTrainer` | `supervised::` | `supervised/sft.rs` | Ouyang et al. (2022) | Handle RAII (`synop_rl_sft_trainer_*`) + `synop_rl_sft_masked_ce_loss` |
| 2 | `DpoTrainer` | `alignment::` | `alignment/dpo.rs` | Rafailov (2023) ; Azar (2024) ; Mitchell (2023) ; Meng (2024) ; Hong (2024) ; Ethayarajh (2024) | Handle RAII (`synop_rl_dpo_trainer_{new,step,kto_step,free}`) + pertes `dpo/kto/orpo` |
| 3 | `RewardTrainer` | `alignment::` | `alignment/reward.rs` | Bradley & Terry (1952) ; Ouyang et al. (2022) | Handle RAII (`synop_rl_reward_trainer_*`) + `synop_rl_bradley_terry_reward_loss` |
| 4 | `DiffusionDpoTrainer` | `alignment::` | `alignment/diffusion_dpo.rs` | Wallace et al. (CVPR 2024) | Handle RAII (`synop_rl_diffusion_dpo_trainer_*`) + `synop_rl_diffusion_dpo_loss` |
| 5 | `AudioLmDpoTrainer` | `alignment::` | `alignment/audio_dpo.rs` | Zhang et al. (NeurIPS 2024, SpeechAlign) | Handle RAII (`synop_rl_audio_lm_dpo_trainer_*`) |
| 6 | `OpdTrainer` | `distill::` | `distill/opd.rs` | Agarwal (2024, GKD) ; Gu (2024, MiniLLM) ; Ko (2024, DistiLLM) | Handle RAII (`synop_rl_opd_trainer_*`) + `opd_divergence_loss(_ex)` + `opd_hybrid_advantage` |
| 7 | `DepthDistillationTrainer` | `distill::` | `distill/depth_distillation.rs` | Hinton (2015) ; Elhoushi (2024, LayerSkip) ; Geiping (2025) ; Leviathan (2023) | Noyau C99 sans état (`synop_distill_depth_step`) |
| 8 | `DmdTrainer` | `distill::` | `distill/dmd.rs` | Yin et al. (CVPR 2024, DMD ; NeurIPS 2024, DMD2) | Handle RAII (`synop_rl_dmd_trainer_*`) + 5 noyaux de perte DMD/DMD2 |
| 9 | `ScmTrainer` | `distill::` | `distill/scm.rs` | Lu & Song (ICLR 2025, sCM / TrigFlow) | Handle RAII (`synop_rl_scm_trainer_*`) + `synop_rl_scm_consistency_loss` |
| 10 | `MeanFlowTrainer` | `distill::` | `distill/mean_flow.rs` | Geng et al. (NeurIPS 2025, MeanFlow) | Noyau C99 sans état (`synop_mean_flow_step`) |
| 11 | `ShortcutScfmTrainer` | `distill::` | `distill/shortcut_scfm.rs` | Frans et al. (ICLR 2025, Shortcut) ; Yang et al. (2024, CFM) | Noyau C99 sans état (`synop_shortcut_scfm_step`) |
| 12 | `AudioLmOpdTrainer` | `distill::` | `distill/audio_opd.rs` | Agarwal et al. (2024) ; Gu et al. (2024) | Handle RAII (`synop_rl_audio_lm_opd_trainer_*`) |
| 13 | `OfflineStreamingConsistencyTrainer` | `distill::` | `distill/asr_consistency.rs` | Yu et al. (ICLR 2021, Dual-mode ASR) | Natif Rust (`synop-framework::distill`) |
| 14 | `SelfForcingVideoTrainer` | `distill::` | `distill/self_forcing.rs` | Huang et al. (NeurIPS 2025, Self Forcing) ; Chen et al. (2024) | Handle RAII (`synop_rl_self_forcing_video_trainer_*`) |
| 15 | `CausVidWorldDistillTrainer` | `distill::` | `distill/causvid.rs` | Yin et al. (CVPR 2025, CausVid) ; Huang et al. (2025, Vid2World) | Natif Rust (`synop-framework::distill`) |
| 16 | `ReflTrainer` | `distill::` | `distill/refl.rs` | Xu et al. (2023, ReFL) ; Clark et al. (2024, DRaFT) | Handle RAII (`synop_rl_refl_trainer_*`) + `synop_rl_refl_direct_reward_loss` |
| 17 | `PpoTrainer` | `rl::` | `rl/trainers/llm/ppo.rs` | Schulman et al. (2016 GAE ; 2017 PPO) ; Ouyang (2022) | Handle RAII (`synop_rl_ppo_trainer_*`) + `synop_rl_ppo_clip_loss` |
| 18 | `GrpoTrainer` | `rl::` | `rl/trainers/llm/grpo.rs` | Shao (2024) ; DeepSeek-R1 (2025) ; Liu (2025) ; Yu (2025) ; MiniMax (2025) ; Zheng (2025) ; Ahmadian (2024) | Handle RAII (`synop_rl_grpo_trainer_*`) + noyaux `grpo/cispo/gspo` |
| 19 | `AgenticGrpoTrainer` | `rl::` | `rl/trainers/llm/agentic_grpo.rs` | Jin (2025, Search-R1) ; Feng (2025, ReTool) ; Yu (2025) ; MiniMax (2025) ; Zheng (2025) | Natif Rust sur noyaux masqués FFI (`ppo/cispo/gspo_loss_masked`) |
| 20 | `CascadeRlOrchestrator` | `rl::` | `rl/trainers/llm/cascade_rl.rs` | Wang et al. (2025, InternVL3.5 Cascade RL) | Natif Rust sur FFI `dpo_loss` + `grpo_loss_ex` |
| 21 | `FlowGrpoTrainer` | `rl::` | `rl/trainers/diffusion/flow_grpo.rs` | Black (2024, DDPO) ; Liu (2025, Flow-GRPO) ; Xue (2025, DanceGRPO) ; Wang (2025, GRPO-Guard) | Handle RAII (`synop_rl_flow_grpo_trainer_*`) + `synop_grpo_guard_regulated_ratio` |
| 22 | `VideoGrpoTrainer` | `rl::` | `rl/trainers/video/video_grpo.rs` | Xue et al. (2025, DanceGRPO) ; Chen et al. (2024) | Handle RAII (`synop_rl_video_grpo_trainer_*`) |
| 23 | `AudioLmGrpoTrainer` | `rl::` | `rl/trainers/audio_lm/audio_grpo.rs` | Shao et al. (2024) ; Zhang et al. (2024) | Handle RAII (`synop_rl_audio_lm_grpo_trainer_*`) + `synop_negative_wer_reward` |
| 24 | `EnvPpoTrainer` | `rl::` | `rl/trainers/control/env_ppo.rs` | Schulman et al. (2016 GAE ; 2017 PPO) | Handle RAII (`synop_rl_env_ppo_trainer_*`) |
| 25 | `SacTrainer` | `rl::` | `rl/trainers/control/sac.rs` | Haarnoja et al. (ICML 2018 ; 2018 auto-alpha) ; Fujimoto (2018) ; Schaul (2016) | Handle RAII (`synop_rl_sac_trainer_*`) + `sac_{critic,actor,alpha}_loss` |
| 26 | `DqnTrainer` | `rl::` | `rl/trainers/control/dqn.rs` | van Hasselt et al. (AAAI 2016) ; Schaul et al. (ICLR 2016) | Handle RAII (`synop_rl_dqn_trainer_*`) + `synop_rl_double_dqn_huber_loss` |
| 27 | `MappoTrainer` | `rl::` | `rl/trainers/multi_agent/mappo.rs` | Yu et al. (NeurIPS 2022, MAPPO) | Natif Rust sur FFI `ppo_clip_loss_masked` + `gae_advantages` |
| 28 | `DreamerTrainer` | `rl::` | `rl/trainers/world/dreamer.rs` | Hafner et al. (2023/2025, DreamerV3) ; Sutton (1991, Dyna) | Handle RAII (`synop_rl_dreamer_trainer_*`) + `dreamer_lambda_returns` + `world_dynamics_kl_loss` |
| 29 | `RoboticsChunkPpoTrainer` | `rl::` | `rl/trainers/robotics/chunk_ppo.rs` | Zhao et al. (RSS 2023, ACT) ; Schulman (2017) ; Sutton (1991) | Natif Rust sur FFI `ppo_clip_loss_masked` + `gae_advantages` |
| 30 | `ReinFlowTrainer` | `rl::` | `rl/trainers/robotics/reinflow.rs` | Zhang et al. (NeurIPS 2025, ReinFlow) | Noyau C99 sans état (`synop_reinflow_step_loss`) |
| 31 | `FlowQlearningTrainer` | `rl::` | `rl/trainers/robotics/flow_qlearning.rs` | Park, Li & Levine (ICML 2025, FQL) ; Liu et al. (2023) | Noyau C99 sans état (`synop_fql_step`) |

### 9.2 Bibliographie de recherche complète vérifiée (66 références primaires)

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
