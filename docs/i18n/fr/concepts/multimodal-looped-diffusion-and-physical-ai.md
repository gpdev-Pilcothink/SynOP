# Architecture multimodale, diffusion bouclée, Intern-S2-Mobius, ASR en flux continu, vidéo/monde & IA physique

:::tldr
- **Architecture unifiée sur 6 domaines** | SynOP unifie la **diffusion d'images & Flow Matching**, la **diffusion bouclée**, la **série Shanghai AI Lab Intern & `Intern-S2-Mobius`**, l'**ASR en flux continu & la parole full-duplex**, la **génération vidéo & les modèles du monde**, ainsi que l'**IA physique / robotique VLA & WAM** sur un unique substrat en couches strict et indépendant du modèle (`L0 HAL` -> `L1 synop-compute` -> `L3 synop-nn / synop-vision / synop-audio` -> `L5 synop-serve` -> `L6 synop-framework` -> `SynOP-Serve` externe).
- **Taxonomie stricte & isolation** | Les moteurs d'inférence purs de la Couche 5 préservent `INV-5` (zéro boucle d'entraînement, zéro optimiseur, zéro branche spécifique à une famille de modèles) ; la Couche 6 sépare strictement `distill::` (11 entraîneurs hors RL de distillation / récompense directe), `rl::` (15 entraîneurs RL en ligne/hors ligne), `alignment::` (4 entraîneurs de préférence hors ligne) et `supervised::` (1 entraîneur SFT) pour **31 entraîneurs actifs**.
- **Parité polyglotte sur 7 langages** | **15 nouveaux symboles FFI C99** (`1,857` au total) et **8 POD à disposition fixe** (`193` au total) exposent des primitives sans dépendance de calcul, de diffusion bouclée, d'inpainting RTC, de distillation et de RL robotique sur **Rust, Python (zéro-NumPy), TypeScript (Node-API v9), C99/C++20, C#/.NET 8, Java 23 (Panama FFM) et Go 1.22+ (cgo)**.
:::

---

## 1. Carte stricte de responsabilité sur 6 couches couvrant les 6 domaines

Plutôt que de dupliquer des pipelines spécifiques à chaque modalité, SynOP décompose les six domaines de pointe en primitives orthogonales et indépendantes du modèle, détenues par leur couche architecturale acyclique exacte. Les checkpoints de modèles concrets et les catalogues de serving (par exemple, `intern_s2_mobius`, `internvl3_5`, `internvideo3`, `internvla_n1`, `looped_dit`, `loop_mdm`, `parakeet_tdt`, `moonshine_v2`, `wan2_2_moe`, `pi0_5_fast_rtc`, `helix`) demeurent strictement en dehors des crates du cœur, dans le projet autonome **`SynOP-Serve`** sous `INV-5`.

```mermaid
flowchart TD
    subgraph L0["Couche 0 : synop-hal (ZERO_EXT)"]
        H0["StreamL2PinGuard &amp; L2AccessPolicyWindow<br/>Épinglage L2 persistant CUDA pour FFN partagé / cœur bouclé"]:::copper
    end

    subgraph L1["Couche 1 : synop-compute (CPU + CUDA NVRTC, ZERO_EXT)"]
        C1["radial_spatiotemporal_attn &amp;<br/>svg2_semantic_block_sparse_attn"]:::teal
        C2["sage_smooth_quant_attn<br/>Attention INT8 lissée par canal"]:::teal
        C3["tdt_transducer_forward_loss &amp;<br/>tdt_greedy_decode (Jeton + Durée)"]:::teal
        C4["fast_dct_action_encode &amp;<br/>fast_dct_action_decode (FAST DCT-II)"]:::teal
    end

    subgraph L3["Couche 3 : synop-nn / synop-vision / synop-audio"]
        N1["Diffusion &amp; cœur bouclé (synop-nn)<br/>FlowMapConditioner · LoopedDiTBlock · DualLoopStateCarry<br/>TaylorSeerForecaster · LatentCycleShiftSchedule"]:::teal
        N2["Intern-S2-Mobius &amp; routeurs (synop-nn / synop-vision)<br/>SharedMemoryFfnPool · MobiusBackwardResidual · MobiusDecoupledBlock<br/>VisualResolutionRouter (ViR) · HierarchicalVideoCompressor (HiCo)"]:::teal
        N3["Parole en flux &amp; IA physique (synop-audio / synop-nn / synop-vision)<br/>TdtTransducerHead · ErgodicSlidingWindowEncoder · DelayedStreamsCodecAdapter<br/>RtcChunkStitcher · Vjepa3dPredictorBlock"]:::teal
    end

    subgraph L5["Couche 5 : synop-serve (Inférence pure, INV-5 : 0 Framework)"]
        S1["Moteurs diffusion &amp; vision<br/>DiffusionStepCacheRuntime (TeaCache + TaylorSeer)<br/>DecoupledVisionPrefillPipeline (DvD)"]:::copper
        S2["Moteurs vidéo &amp; audio en flux continu<br/>RollingVideoKvCache · FramePackContextCompressor<br/>UnifiedAsrStreamController · AsrStreamSession"]:::copper
        S3["Moteur de contrôle IA physique<br/>AsyncDualSystemCoordinator (S2 VLM + S1 200Hz RTC)<br/>ActionSafetySpec &amp; bornes CoW"]:::copper
    end

    subgraph L6["Couche 6 : synop-framework (31 entraîneurs actifs, taxonomie stricte)"]
        F1["distill:: (11 hors RL)<br/>MeanFlowTrainer · ShortcutScfmTrainer · CausVidWorldDistillTrainer<br/>OfflineStreamingConsistencyTrainer · DepthDistillation · SelfForcing"]:::slate
        F2["rl:: (15 RL pur)<br/>FlowGrpoTrainer (+ GrpoGuardConfig) · AudioLmGrpo (+ -WER)<br/>CascadeRlOrchestrator · ReinFlowTrainer · FlowQlearningTrainer (FQL)"]:::slate
        F3["alignment:: (4) &amp; supervised:: (1)<br/>DpoTrainer · DiffusionDpo · AudioLmDpo · RewardTrainer · SftTrainer"]:::slate
    end

    subgraph EXT["Externe : SynOP-Serve (Catalogue de modèles, isolé par INV-5)"]
        E1["Image / Bouclé / VideoGen<br/>FLUX · Looped-DiT · LoopMDM · Wan2.2 · FramePack"]:::warn
        E2["Catalogue Intern &amp; Parole / VLA<br/>Intern-S2-Mobius · InternVL3.5 · Parakeet-TDT · Moonshine v2<br/>pi0.5-FAST-RTC · GR00T N1 · Helix · InternVLA-N1 · V-JEPA 2-AC"]:::warn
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
    F1 -.->|"WeightHotSwap (1 voie)"| E1
    F2 -.->|"WeightHotSwap (1 voie)"| E2
```

---

## 2. Architecture technique domaine par domaine

### 2.1 Domaine 1 — Diffusion d'images & Flow Matching

SynOP sépare le conditionnement par carte de flux, la prévision de caractéristiques à l'inférence, l'attention quantifiée, la distillation de flux en quelques pas (`distill::`) et le RL en ligne à variance régulée (`rl::`) à travers les Couches 1, 3, 5 et 6 :

- **Attention quantifiée lissée par canal (L1 `synop-compute::sage_smooth_quant_attn`)** : soustrait les moyennes des clés par canal $\bar{K}_c$ avant la quantification INT8 par bloc (`block_size`, par défaut `16`) et remet proprement à l'échelle les produits scalaires $Q K^\top$, préservant l'invariance par translation du softmax même sous des valeurs aberrantes de canal de $\pm 500$ tout en maintenant des chemins CPU et CUDA NVRTC identiques.
- **Conditionnement & prévision unifiés de cartes de flux (L3 `synop-nn`)** :
  - `TransportFormulation` unifie `RectifiedFlow`, `MeanFlow { r_t_ratio }`, `ShortcutFlow { step_size_d }`, `DiffusionForcing { per_frame_t }` et `FlowSdeExploration { sigma_scale }`.
  - `FlowMapConditioner` encode le pas de temps principal $t$ associé à la borne d'intervalle secondaire $r$ (MeanFlow) ou à la taille de pas $d$ (Shortcut/SCFM) via des plongements de Fourier sinusoïdaux et des canaux de conditionnement validés.
  - `TaylorSeerForecaster` implémente `FeatureCacheForecaster`, extrapolant les activations cachées des pas de débruitage au moyen de polynômes de Taylor d'ordre $k$ par différences finies entre deux évaluations complètes du DiT.
- **Moteur de mise en cache à saut d'étapes (L5 `synop-serve::DiffusionStepCacheRuntime`)** : associe `DiffusionCachePolicy` (filtrage par dérive L1 relative des plongements TeaCache + prévision par différences finies TaylorSeer) à une télémétrie sans verrou `DiffusionCacheTelemetry` sous `INV-5`.
- **Distillation de vitesse en 1 pas et en quelques pas (L6 `synop-framework::distill`)** :
  - **`MeanFlowTrainer` (`mean_flow_step`, `MeanFlowConfig`)** : apprend la vitesse moyenne $u_\theta(z_t, r, t)$ sur $[r, t]$ via l'identité JVP MeanFlow :
    $$u_{\text{target}} = \operatorname{sg}\!\left(v_t - (t - r)\,\frac{d}{dt} u_\theta\right), \qquad \mathcal{L}_{\text{MF}} = \frac{\|u_\theta - u_{\text{target}}\|_2^2}{\big(\|u_\theta - u_{\text{target}}\|_2^2 + c\big)^{p}}$$
    avec stabilisation optionnelle par `jvp_clip_norm` et gradient analytique exact `d_u_pred`.
  - **`ShortcutScfmTrainer` (`shortcut_scfm_step`, `ShortcutScfmConfig`)** : impose l'auto-cohérence sur deux pas $s_{\text{target}} = \frac{1}{2}(s_1 + s_2)$ pour une taille de pas double $2d$ (`sc_weight = 1.0`), optionnellement ancrée par le Flow Matching de base (`fm_weight = 0.25`) et la cohérence cumulative de trajectoire (`cumulative_weight = 0.1`).
- **RL sur flux à variance régulée (L6 `synop-framework::rl::GrpoGuardConfig`)** : étend `FlowGrpoTrainer` via `grpo_guard_regulated_ratio`, normalisant la variance inter-groupe des log-ratios par pas de temps vers `target_std` (`0.2`) avant l'écrêtage asymétrique (`eps_low = 0.2`, `eps_high = 0.28`), ce qui prévient le *reward hacking* causé par la dispersion des ratios aux pas de temps fortement bruités.

### 2.2 Domaine 2 — Diffusion bouclée (`Looped-DiT` · `LoopMDM` · `dLoop` · Latent Cycle Shift)

La diffusion bouclée itère un cœur partagé selon deux axes orthogonaux : les pas de débruitage externes $t$ et les boucles de profondeur internes $k$. SynOP les intègre directement avec l'épinglage L2 de la Couche 0 et les moteurs `CrossLoop` / `CDB` / `LoopFold` de la Couche 5 :

- **`LoopedDiTBlock` (`synop-nn`)** : exécute un cœur DiT à poids partagés $K$ fois par pas de débruitage avec `zero_init_adaln`, un conditionnement AdaLN indexé par boucle (`adaln_rmsnorm`), une attention auto-modulante évitant l'effondrement des caractéristiques entre boucles, ainsi que des points d'accroche de supervision profonde sur les boucles intermédiaires (`forward_looped`, `forward_looped_with_overlay`).
- **`DualLoopStateCarry` (`synop-nn`)** : implémente la persistance d'état récurrent à double axe pour la diffusion bouclée masquée et continue (`LoopMDM`, `dLoop`, *Don't Restart the Loop*) — préservant à la fois le **report horizontal** à travers les pas de débruitage externes $t \to t - 1$ et le **report vertical** à travers les itérations de profondeur internes $k \to k + 1$, sans réinitialiser l'état latent aux jointures de boucle.
- **`LatentCycleShiftSchedule` & `latent_cycle_shift_frames` (`synop-nn`)** : applique des décalages circulaires temporels déterministes (`shift_offset = step_idx * stride % num_frames`) et leurs décalages inverses exacts sur des tenseurs 4D `[B, F, S, D]` de jetons latents vidéo au fil des pas de débruitage, produisant des vidéos en boucle sans raccord visible avec zéro paramètre d'entraînement supplémentaire.
- **Spéculation bouclée causale intra-bloc** : compose `DFlashBlockDiffusionDrafter` avec `DLoopSpeculativeDrafter<D>` pour une génération d'ébauches parallèle multi-étapes filtrée par confiance (voir [Modèles bouclés & accélération DLoop](looped-models-and-dloop-acceleration.md)).

### 2.3 Domaine 3 — Série Shanghai AI Lab Intern & `Intern-S2-Mobius`

SynOP implémente les briques indépendantes du modèle de l'écosystème Intern — dont le découplage connaissance/raisonnement d'`Intern-S2-Mobius` (`Mobius-v0`), le routage visuel dynamique / le déploiement / le Cascade RL d'`InternVL3.5` et la compression vidéo hiérarchique d'`InternVideo` — à travers les Couches 0, 3, 5 et 6 :

- **Connaissance & raisonnement découplés (`Intern-S2-Mobius` / `Mobius-v0`, L3 `synop-nn` + épinglage L2 L0/L5)** :
  - **`SharedMemoryFfnPool`** : banque de mémoire FFN centrale globalement partagée, interrogée au fil des étapes de raisonnement récurrent au lieu de dupliquer des FFN statiques par couche. S'associe directement à `StreamL2PinGuard` (Couche 0) et `LoopedL2ResidencyPlanner` (Couche 5) pour épingler les blocs de poids actifs du FFN partagé dans le cache L2 du GPU.
  - **`MobiusBackwardResidual`** : connexion résiduelle arrière indirecte permettant aux passes de raisonnement plus profondes de porter leur attention sur les représentations des couches superficielles tandis que ces dernières accèdent au contexte global partagé.
  - **`MobiusDecoupledBlock` & `MobiusAttentionReasoner`** : coordonne plusieurs raisonneurs légers à auto-attention portant les états cachés à travers des requêtes répétées dans `SharedMemoryFfnPool`, en retournant un `MobiusReasoningOutput` structuré.
- **Routage dynamique des jetons visuels & compression vidéo (L3 `synop-vision`)** :
  - **`VisualResolutionRouter` (ViR, `InternVL3.5`)** : évalue la complexité visuelle par patch afin d'orienter les patchs simples vers des budgets de jetons compressés et les patchs complexes vers des flux haute résolution (`VisualRoutingOutput`).
  - **`HierarchicalVideoCompressor` (HiCo, `InternVideo 2.5 / 3`)** : compresse hiérarchiquement les séquences de caractéristiques vidéo à long horizon autour d'images clés temporelles (`new_with_keyframe_stride`) tout en rapportant `HiCoCompressionStats`.
- **Déploiement vision-langage découplé (L5 `synop-serve::DecoupledVisionPrefillPipeline`, DvD)** : découple l'encodage visuel asynchrone (`VisionEncodeTicket`) des files de prefill/décodage textuel du LLM avec une télémétrie sans verrou `DvDTelemetry`, étendant proprement le modèle de serving désagrégé de SynOP aux entrées multimodales.
- **Cascade RL (`InternVL3.5`, L6 `synop-framework::rl::CascadeRlOrchestrator`)** : orchestre la transition sérialisée de l'**Étape 1 d'alignement de préférences hors ligne (`alignment::` MPO/DPO)** vers l'**Étape 2 de RL en ligne (`rl::` GRPO)** sous un budget KL unifié `CascadeKlHandoff` (`total_kl_budget = 1.0`, `offline_kl_budget_fraction = 0.4`, `CascadeTransitionPolicy::{MinSteps, TargetMargin, Either, Both}`), reliant proprement `alignment::` et `rl::` sans brouiller les frontières de modules.

### 2.4 Domaine 4 — Reconnaissance automatique de la parole (ASR) & audio en flux continu full-duplex

SynOP unifie les transducteurs sensibles à la durée, les encodeurs en flux continu à mémoire bornée, les flux de codecs retardés full-duplex, la distillation de cohérence hors-ligne/flux continu et le RL vocal fondé sur le WER :

- **Transducteur Token-and-Duration (L1 `synop-compute` + L3 `synop-audio`)** :
  - `tdt_transducer_forward_loss` : perte exacte avant-arrière sur treillis en demi-anneau logarithmique évaluant conjointement les logits de jetons `[B, T, U+1, V]` et les logits de saut de durée `[B, T, U+1, D]` sur des ensembles arbitraires de sauts d'images entiers (par exemple, `durations = [0, 1, 2, 4]`), en sautant nativement les trames acoustiques redondantes sur CPU et CUDA NVRTC.
  - `tdt_greedy_decode` : décodeur glouton déterministe à saut de trames retournant `(tokens, timestamps, frames_skipped)` avec sécurité bornée d'émission de durée nulle (`max_symbols_per_step`).
  - `TdtTransducerHead` (`synop-audio`) : tête conjointe encodeur-prédicteur-durée à état interne prenant en charge les énoncés en flux continu (`greedy_decode_with_pred_state`).
- **Codecs en flux continu à mémoire bornée & full-duplex (L3 `synop-audio` + L5 `synop-serve`)** :
  - `ErgodicSlidingWindowEncoder` (schéma `Moonshine v2`) : remplace l'attention d'encodeur en $O(T^2)$ sur l'énoncé complet par une auto-attention 1D-RoPE à fenêtre glissante et un état borné `ErgodicEncoderState` pour des tronçons en flux continu à mémoire constante (`forward_streaming_chunk`).
  - `DelayedStreamsCodecAdapter` (schéma `Moshi` / `Kyutai STT`) : aligne des trames acoustiques multi-dictionnaires avec des jetons textuels décalés selon `text_delay_frames` et `acoustic_delay` configurables (`AlignedDuplexStreams`, `pack_joint_frame_tokens`).
  - `UnifiedAsrStreamController` & `AsrStreamSession` (`synop-serve`) : fait basculer proprement un même checkpoint entre les modes hors ligne et tronçons en flux continu via `AsrExecutionMode`, en gérant `AsrVadState`, les émissions en flux continu `TdtEmittedToken` et le retour arrière CoW en cas d'interruption (*barge-in*).
- **Distillation en flux continu & RL vocal (L6 `synop-framework`)** :
  - `distill::OfflineStreamingConsistencyTrainer` (`AsrConsistencyConfig`, par défaut `streaming_chunk_ms = 160.0`, `temperature = 2.0`, `ForwardKl`) : distille les distributions acoustique-texte hors ligne à contexte complet vers des tronçons causaux en flux continu à faible latence (`asr_consistency_frame_step`, `asr_consistency_sequence_step`).
  - `rl::negative_wer_reward` : distance d'édition de Levenshtein au niveau des mots par programmation dynamique exacte retournant $-\text{WER} \in (-\infty, 0.0]$ pour `AudioLmGrpoTrainer`.

### 2.5 Domaine 5 — Génération vidéo & modèles du monde interactifs

La génération vidéo à long horizon et la simulation interactive du monde exigent une attention spatio-temporelle sous-quadratique, une compression de contexte glissant à budget constant et une distillation causale exempte de biais d'exposition :

- **Attention spatio-temporelle sous-quadratique (L1 `synop-compute`)** :
  - `radial_spatiotemporal_attn` (schéma `Radial Attention`) : applique un masque de bande hiérarchique statique en $O(n \log n)$ à décroissance d'énergie spatio-temporelle sur `(frames, spatial_tokens, base_band_width)` avec application optionnelle de `causal_temporal` (zéro fuite stricte d'images futures) et retourne `(output, active_density)`.
  - `svg2_semantic_block_sparse_attn` (schéma `Sparse VideoGen 2`) : exécute un partitionnement $k$-moyennes déterministe (`num_clusters`, `kmeans_iters`) pour permuter et porter l'attention strictement sur les $K$ meilleurs clusters sémantiquement pertinents de clés/valeurs (`top_k_clusters`), retournant `(output, active_density)` et se réduisant de manière identique à une SDPA dense lorsque `top_k_clusters == num_clusters`.
- **KV vidéo glissant à budget constant & empilement d'images (L5 `synop-serve`)** :
  - `FramePackContextCompressor` (`FramePackConfig`) : compresse les images vidéo historiques le long d'une pyramide d'importance géométrique (`tokens_at_level`) afin que le nombre total de jetons de contexte reste en $O(1)$ quelle que soit la durée de la vidéo (`pack_middle_frames`).
  - `RollingVideoKvCache` : suit les niveaux de bruit par image (`Diffusion Forcing` via `update_frame_noise`), gère des fenêtres `VideoFrameSlot`, prend en charge le retour atomique `rewind_to_frame(frame_idx)` pour les retours arrière interactifs et expose `RollingVideoContextStats`.
- **Distillation causale de modèles du monde (L6 `synop-framework::distill::CausVidWorldDistillTrainer`)** : combine l'appariement de score (`score_matching_weight = 1.0`), l'appariement de distribution DMD (`dmd_weight = 0.5`, `normalize_dmd = true`) et `ActionGuidanceScores` (`action_guidance_weight = 0.25`) avec décroissance temporelle `frame_weight_decay` pour distiller des DiT vidéo bidirectionnels en modèles du monde causaux conditionnés par l'action (`causvid_world_distill_step`).

### 2.6 Domaine 6 — IA physique, robotique VLA & modèles monde-action (WAM)

Le contrôle robotique temps réel relie une planification sémantique multimodale lente (VLM Système 2 à 7–9 Hz) à une exécution motrice continue haute fréquence (politique de flux/diffusion Système 1 à 50–200 Hz) tout en appliquant des limites déterministes de sûreté d'action :

- **Codec d'actions continues haute fréquence (L1 `synop-compute::fast_dct_action_encode` / `decode`)** : implémente le tokéniseur d'actions DCT-II orthonormé $\pi_0$-FAST — transformant des tronçons moteurs continus `[..., horizon, action_dim]` en jetons spectraux quantifiés mis à l'échelle `I32` (`fast_dct_action_encode(actions, scale)`) et reconstruisant des trajectoires motrices continues lisses via la DCT-III inverse (`fast_dct_action_decode(tokens, scale)`).
- **Inpainting de préfixe Real-Time Chunking (RTC) (L3 `synop-nn::RtcChunkStitcher` & `rtc_blend_prefix_inpaint`)** : fige le préfixe d'actions engagé de longueur `committed_prefix_len` durant le délai d'inférence `delay_steps`, puis fond progressivement le nouveau tronçon proposé sur le reste de l'horizon à l'aide d'un masque souple exponentiel (`soft_mask_decay`), éliminant les discontinuités d'à-coup aux frontières de tronçons.
- **Prédicteur de monde latent 3D-RoPE (L3 `synop-vision::Vjepa3dPredictorBlock`)** : prédit les représentations latentes spatio-temporelles 3D futures conditionnées sur des actions continues (`forward_predict`, `rollout_latent_plan`) et évalue les trajectoires MPC à objectif image (`mpc_goal_l1_energy`).
- **Moteur de contrôle asynchrone double système (L5 `synop-serve::AsyncDualSystemCoordinator`)** : coordonne la publication lente de plans latents Système 2 (`System2LatentPlan`, vérifications d'échéance de fraîcheur) avec l'inpainting de préfixe RTC haute fréquence Système 1 (`RtcChunkConfig`) et les bornes de sûreté CoW `F32` de `GATE-07` (`ActionSafetySpec` : limites articulaires + écrêtage de vitesse de variation consécutive + arrêt d'urgence sur NaN), unifiant `GR00T N1`, `Helix`, `SmolVLA`, `InternVLA-N1 (DualVLN)` et `pi0.5 + RTC` sur un seul moteur d'exécution `INV-5`.
- **RL de politiques de flux en ligne & hors ligne (L6 `synop-framework::rl`)** :
  - **`ReinFlowTrainer` (`reinflow_step_loss`, `ReinFlowConfig`)** : injecte un bruit gaussien d'exploration borné apprenable ($\log\sigma \in [\text{min\_log\_sigma}, \text{max\_log\_sigma}]$) le long des trajectoires de débruitage par flux et calcule la perte de substitution PPO/GRPO écrêtée, le bonus d'entropie, la régularisation KL K3 et les gradients analytiques exacts `(d_mu, d_log_sigma)`.
  - **`FlowQlearningTrainer` (FQL, `fql_step`, `FlowQlearningConfig`)** : élimine la rétropropagation dans le temps (BPTT) instable à travers les EDO de flux multi-étapes grâce à une mise à jour en 3 termes :
    $$\mathcal{L}_{\text{BC}} = \frac{1}{D}\|v_\theta - (a_1 - a_0)\|_2^2, \quad \mathcal{L}_Q = \big(Q_\phi - (r + \gamma(1-d)Q_{\text{targ}})\big)^2, \quad \mathcal{L}_{\pi_1} = -Q(s, a_{1\text{step}}) + \frac{\alpha}{D}\|a_{1\text{step}} - \operatorname{sg}(a_{\text{flow}})\|_2^2$$
    retournant les gradients exacts `d_v_pred`, `d_q_pred` et `d_a_1step` sans aucun déroulement d'EDO.

---

## 3. Protocole d'exécution asynchrone double système S2 VLM <-> S1 200 Hz RTC

Le diagramme ci-dessous montre comment `AsyncDualSystemCoordinator` (Couche 5), `RtcChunkStitcher` (Couche 3), `fast_dct_action_decode` (Couche 1) et `ActionSafetySpec` coordonnent la planification latente VLM non bloquante à 7–9 Hz avec des pas moteurs déterministes à 200 Hz :

```mermaid
sequenceDiagram
    autonumber
    participant Cam as Capteurs &amp; État
    participant S2 as Système 2 VLM (7-9 Hz)
    participant Coord as AsyncDualSystemCoordinator
    participant S1 as Politique Système 1 (200 Hz)
    participant RTC as RtcChunkStitcher + Bornes
    participant Motor as Actionneurs du robot

    Cam->>S2: Image RGB-D + consigne de tâche
    S2-->>Coord: Publie System2LatentPlan (époque e, budget d'obsolescence)
    Note over Coord,S1: S1 s'exécute de manière asynchrone à 200 Hz sans attendre S2
    Cam->>S1: État proprioceptif à l'instant t
    Coord->>S1: Lit le dernier System2LatentPlan valide (instantané CoW)
    S1-->>RTC: Tronçon d'actions proposé (ou fast_dct_action_decode)
    RTC->>RTC: Fige le préfixe engagé (délai d) + fondu d'inpainting par masque souple
    RTC->>RTC: Écrêtage ActionSafetySpec (limites articulaires + delta max + garde fini)
    RTC-->>Motor: Commande moteur sûre 5 ms + DualSystemTelemetry
    Note over Coord,Motor: Si le plan S2 dépasse max_stale_ms ou si un NaN survient, déclenche un maintien borné / arrêt d'urgence
```

---

## 4. Référence complète de l'API polyglotte à 15 symboles & 8 POD C99 à disposition fixe

Chaque nouvelle primitive inter-domaines est exportée via `crates/synop-ffi` (`libsynop_ffi`, **1,857** symboles C99, **193** POD à taille verrouillée) avec zéro dépendance d'exécution externe sur l'ensemble des 7 langages hôtes.

### 4.1 15 symboles polyglottes exportés (tous les 7 langages hôtes)

| # | Domaine / Couche | Rust & Python (`synop.*`) | TypeScript (`@synop-rs/synop`) | ABI C99 (`synop_c_*.h`) & C++20 | C# / .NET 8 (`SynOP.*`) | Java 23 Panama FFM (`rs.synop.*`) | Go 1.22+ cgo (`synop.*`) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Vidéo / L1 | `radial_spatiotemporal_attn` | `compute.radialSpatiotemporalAttn` | `synop_radial_spatiotemporal_attn` | `SynopCompute.RadialSpatiotemporalAttn` | `Compute.radialSpatiotemporalAttn` | `synop.RadialSpatiotemporalAttn` |
| 2 | Vidéo / L1 | `svg2_semantic_block_sparse_attn` | `compute.svg2SemanticBlockSparseAttn` | `synop_svg2_semantic_block_sparse_attn` | `SynopCompute.Svg2SemanticBlockSparseAttn` | `Compute.svg2SemanticBlockSparseAttn` | `synop.Svg2SemanticBlockSparseAttn` |
| 3 | Diffusion / L1 | `sage_smooth_quant_attn` | `compute.sageSmoothQuantAttn` | `synop_sage_smooth_quant_attn` | `SynopCompute.SageSmoothQuantAttn` | `Compute.sageSmoothQuantAttn` | `synop.SageSmoothQuantAttn` |
| 4 | ASR / L1 | `tdt_transducer_forward_loss` | `compute.tdtTransducerForwardLoss` | `synop_tdt_transducer_forward_loss` | `SynopCompute.TdtTransducerForwardLoss` | `Compute.tdtTransducerForwardLoss` | `synop.TdtTransducerForwardLoss` |
| 5 | ASR / L1 | `tdt_greedy_decode` | `compute.tdtGreedyDecode` | `synop_tdt_greedy_decode` | `SynopCompute.TdtGreedyDecode` | `Compute.tdtGreedyDecode` | `synop.TdtGreedyDecode` |
| 6 | Robotique / L1 | `fast_dct_action_encode` | `compute.fastDctActionEncode` | `synop_fast_dct_action_encode` | `SynopCompute.FastDctActionEncode` | `Compute.fastDctActionEncode` | `synop.FastDctActionEncode` |
| 7 | Robotique / L1 | `fast_dct_action_decode` | `compute.fastDctActionDecode` | `synop_fast_dct_action_decode` | `SynopCompute.FastDctActionDecode` | `Compute.fastDctActionDecode` | `synop.FastDctActionDecode` |
| 8 | Robotique / L3 | `rtc_blend_prefix_inpaint` | `nn.rtcBlendPrefixInpaint` | `synop_rtc_blend_prefix_inpaint` | `NnUtils.RtcBlendPrefixInpaint` | `Nn.rtcBlendPrefixInpaint` | `synop.RtcBlendPrefixInpaint` |
| 9 | Vidéo bouclée / L3 | `latent_cycle_shift_frames` | `nn.latentCycleShiftFrames` | `synop_latent_cycle_shift_frames` | `NnUtils.LatentCycleShiftFrames` | `Nn.latentCycleShiftFrames` | `synop.LatentCycleShiftFrames` |
| 10 | Distill / L6 | `mean_flow_step` | `framework.meanFlowStep` | `synop_mean_flow_step` | `RlOps.MeanFlowStep` | `Rl.meanFlowStep` | `synop.MeanFlowStep` |
| 11 | Distill / L6 | `shortcut_scfm_step` | `framework.shortcutScfmStep` | `synop_shortcut_scfm_step` | `RlOps.ShortcutScfmStep` | `Rl.shortcutScfmStep` | `synop.ShortcutScfmStep` |
| 12 | RL Diffusion / L6 | `grpo_guard_regulated_ratio` | `rl.grpoGuardRegulatedRatio` | `synop_grpo_guard_regulated_ratio` | `RlOps.GrpoGuardRegulatedRatio` | `Rl.grpoGuardRegulatedRatio` | `synop.GrpoGuardRegulatedRatio` |
| 13 | RL Audio / L6 | `negative_wer_reward` | `rl.negativeWerReward` | `synop_negative_wer_reward` | `RlOps.NegativeWerReward` | `Rl.negativeWerReward` | `synop.NegativeWerReward` |
| 14 | RL Robotique / L6 | `reinflow_step_loss` | `rl.reinflowStepLoss` | `synop_reinflow_step_loss` | `RlOps.ReinFlowStepLoss` | `Rl.reinFlowStepLoss` | `synop.ReinFlowStepLoss` |
| 15 | RL Robotique / L6 | `fql_step` | `rl.fqlStep` | `synop_fql_step` | `RlOps.FqlStep` | `Rl.fqlStep` | `synop.FqlStep` |

### 4.2 8 nouveaux POD de l'ABI C99 à disposition fixe (`synop_c_rl.h`)

| Structure POD | Taille verrouillée | Champs clés |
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

## 5. Utilisation multi-langage sur les 7 langages hôtes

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

@tab [py] Python (zéro-NumPy)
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

Script complet exécutable zéro-NumPy : [`examples/python/multimodal_6domains_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/multimodal_6domains_quickstart.py).

@tab [ts] TypeScript (Node-API v9)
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

@tab [java] Java 23 (Panama FFM)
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

@tab [go] Go 1.22+ (cgo)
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

**Guides associés** : [04 — Modèles & inférence haut débit](../guides/04-models-and-serving.md) · [05 — RL universel & post-entraînement](../guides/05-universal-rl-and-post-training.md) · [08 — Interop native polyglotte & moteurs de jeu / mobile](../guides/08-polyglot-interop-and-engines.md) · [Modèles bouclés & accélération DLoop](looped-models-and-dloop-acceleration.md) · [Décisions calibrées Système-1 & RLCD](calibrated-decisions-and-rlcd.md)
