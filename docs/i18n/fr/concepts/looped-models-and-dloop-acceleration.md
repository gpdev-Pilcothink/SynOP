# Architectures bouclées, spéculation NAVER DLoop & accélération TPS consciente du matériel

:::tldr
- **Problème résolu** | Les transformers bouclés (à profondeur récurrente) à poids partagés augmentent la profondeur de raisonnement sans accroître le nombre de paramètres, mais un décodage naïf à $K$ boucles multiplie la bande passante HBM des poids par $K\times$, fait croître la VRAM du cache KV d'attention en $O(K)$ et bloque le décodage spéculatif derrière de fréquentes vérifications du modèle cible.
- **Pile unifiée** | La Couche 0 (`synop-hal`) expose l'épinglage de persistance du cache L2 CUDA (`L2CacheCapabilities`, `L2AccessPolicyWindow`, `StreamL2PinGuard`) ; la Couche 1 (`synop-compute`) fournit des noyaux de boucle hybrides CPU + CUDA NVRTC (`gated_deltaproduct_recurrence`, `adaln_rmsnorm`, `adaptive_delta_state_update`) ; la Couche 3 (`synop-nn`) implémente **DLoop** de NAVER AI Lab (`arXiv:2610.07659`, ICLR 2027), un générateur d'ébauches spéculatives bouclées filtré par confiance à zéro paramètre supplémentaire (`DLoopSpeculativeDrafter<D>`) ; la Couche 5 (`synop-serve`) apporte `RecurrentKvCacheMode::{PerLoop, LastLoop}`, le rembobinage KV par couche et le moteur d'ordonnancement bouclé conscient du matériel (`LoopedL2ResidencyPlanner`, `CrossLoopBatchScheduler`, `ContinuousDepthBatcher`, `LoopFoldPlanner`, `LoopCacheCycleBatcher`, `LoopedTpsRooflineEstimator`) ; la Couche 6 (`synop-framework::distill`) fournit `DepthDistillationTrainer` (24e entraîneur actif, strictement hors RL).
- **Séparation des plateformes et parité** | Le cœur `SynOP` reste 100 % indépendant du modèle (`INV-5`). La plateforme externe `SynOP-Serve` héberge NVIDIA Nemotron Dory 2.0 (`dory2` / `Dory2ForCausalLM`) au-dessus de ces primitives, et les 7 langages hôtes (**Rust · Python zéro-NumPy · TypeScript Node-API v9 · C99/C++20 · C#/.NET 8 · Java 23 Panama FFM · Go 1.22+ cgo**) exposent une parité vérifiée.
:::

---

## 1. Le goulot d'étranglement de bande passante des transformers bouclés

Répéter un bloc central à poids partagés $K$ fois par jeton échange l'empreinte en paramètres contre une profondeur de calcul récurrente. Lors d'un décodage naïf mono-séquence, l'exécution de $K$ boucles relit le tenseur de poids central $W$ depuis la HBM $K$ fois par jeton émis ($K \cdot |W|$ octets/jeton), alloue $K$ couches indépendantes de cache KV par bloc d'attention récurrent et contraint les drafters spéculatifs à se synchroniser avec le modèle cible complet à $K$ boucles après chaque rafale d'ébauche.

SynOP traite chaque goulot d'étranglement à sa couche architecturale exacte tout en préservant des frontières acycliques strictes entre crates :

```mermaid
flowchart LR
    L0["L0 synop-hal<br/>Épinglage L2 CUDA<br/>StreamL2PinGuard"]:::copper
    L1["L1 synop-compute<br/>GDP · AdaLN-RMSNorm<br/>Adaptive-Delta"]:::teal
    L3["L3 synop-nn<br/>DLoopSpeculativeDrafter<br/>Perte sensible aux boucles"]:::teal
    L5["L5 synop-serve<br/>KV LastLoop · CDB<br/>LoopFold · LoopCache"]:::copper
    L6["L6 synop-framework<br/>distill::DepthDistillation<br/>Ladder / TopTeacher"]:::slate

    L0 --> L1 --> L3 --> L5
    L3 --> L6
    L5 --> L6
```

:::compare
@col a Exécution autorégressive naïve à K boucles
- Lit en continu les poids centraux depuis la HBM $K$ fois par jeton ($T \cdot K$ passes pour $T$ jetons).
- Alloue $O(K)$ couches de cache KV distinctes à travers les itérations récurrentes (`PerLoop` uniquement).
- Les jetons arrêtés créent des bulles de warp et de lot jusqu'à ce que la séquence la plus lente achève $K_{\max}$ boucles.
- Le drafting spéculatif standard déclenche une vérification complète du modèle cible après chaque étape d'ébauche.

@col b Accélération bouclée consciente du matériel + DLoop
- **Persistance L2 + pliage** : épingle les petits cœurs ou micro-boucles de 1 à 2 couches dans la SRAM L2 du GPU (`StreamL2PinGuard`) et plie les vagues diagonales `(t, k)` (`LoopFoldPlanner`) de $T \cdot K$ à $T + K - 1$ passes.
- **KV récurrent en $O(1)$ (`LastLoop`)** : réutilise un seul emplacement KV par couche récurrente via `ComposableKvCache::rewind_layer_sequence`.
- **Remplissage par pas de boucle & compactage** : `ContinuousDepthBatcher` et `DynamicHaltingCompactor` compactent les sorties ACT/Engram et réallouent les emplacements libérés à `loop = 0`.
- **DLoop filtré par confiance** : `DLoopSpeculativeDrafter<D>` enchaîne des étapes consécutives non vérifiées via des états auto-cachés $\tilde{h}$ avant une unique vérification cible conjointe.
:::

---

## 2. Épinglage réel de persistance L2 CUDA de la Couche 0 (`synop-hal`)

Les couches récurrentes à poids partagés réutilisent le même tampon de paramètres aux boucles $2, \dots, K$. La Couche 0 (`crates/synop-hal/src/core/{types,device}.rs`, `crates/synop-hal/src/accel/cuda/driver/backend.rs`) expose des primitives de persistance du cache L2 indépendantes du matériel, reliées directement à l'API Driver CUDA 11+ par distribution dynamique sur `libcuda` :

- **Découverte des capacités (`L2CacheCapabilities`)** : sondée par périphérique CUDA à partir de `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` (`108`) et `CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE`. Rapporte `l2_cache_bytes`, `max_persisting_l2_bytes`, `max_access_policy_window_bytes` et `supports_l2_pinning`. Les backends non pris en charge (CPU, Metal, GPU pré-Ampere) retournent proprement `L2CacheCapabilities::unsupported_with_l2(...)` avec `supports_l2_pinning = false`.
- **Fenêtre de flux validée (`L2AccessPolicyWindow` & `L2AccessProperty`)** : correspond directement à `CUaccessPolicyWindow` et `CUaccessProperty` (`Normal = 0`, `Streaming = 1`, `Persisting = 2`). `L2AccessPolicyWindow::persisting(base_ptr, num_bytes, hit_ratio)` définit `hit_prop = Persisting` et `miss_prop = Streaming`, en rejetant `base_ptr == 0` lorsque `num_bytes > 0` (`HalError::NullPointer`) ainsi que tout `hit_ratio` non fini ou hors de `[0.0, 1.0]`.
- **Opérations Driver de contexte et de flux (`HardwareDevice`)** :
  - `set_persisting_l2_cache_size(bytes)` borne `bytes` à `max_persisting_l2_bytes` et invoque `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, clamped)`.
  - `reset_persisting_l2_cache()` invoque `cuCtxResetPersistingL2Cache()`.
  - `set_stream_l2_access_window(stream, window)` / `clear_stream_l2_access_window(stream)` invoquent `cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW)`.
- **Garde de portée RAII (`StreamL2PinGuard<'a>`)** : `StreamL2PinGuard::pin(device, stream, window)` attache une fenêtre L2 persistante à `stream` et la nettoie automatiquement (`num_bytes = 0`, `Normal`) lors du `Drop` ou d'un appel explicite à `release()`.

---

## 3. Primitives hybrides récurrentes & de conditionnement de boucle de la Couche 1 (`synop-compute`)

La Couche 1 (`crates/synop-compute/src/hybrid_ops.rs`) fournit trois primitives de calcul denses `F32` indépendantes du modèle, dotées de chemins d'exécution CPU et CUDA NVRTC fusionnés identiques ainsi que de la parité FFI C99 (`synop_c_compute.h`) :

### 3.1 Gated DeltaProduct de Householder généralisé (`gated_deltaproduct_recurrence`)

Étend Gated DeltaNet de rang 1 à $n_h \ge 1$ micro-étapes séquentielles de Householder de rang 1 par jeton pour le prefill ($S \ge 1$) et le décodage en $O(1)$ ($S = 1$) avec Grouped-Value Attention (`H_v % H_k == 0`, `hk = hv / (H_v / H_k)`), en mettant à jour `state: [B, H_v, D_k, D_v]` en place :

- **Entrées** : `q: [B, S, H_k, D_k]`, `k: [B, S, n_h, H_k, D_k]`, `v: [B, S, n_h, H_v, D_v]`, `a: [B, S, H_v]`, `b: [B, S, n_h, H_v]`, `a_log: [H_v]`, `dt_bias: [H_v]`, `allow_neg_eigval: bool`, `&mut state: [B, H_v, D_k, D_v]`.
- **Récurrence par jeton** ($t = 0 \dots S-1$) :

$$g_t = -\exp(a_{\log}) \cdot \operatorname{softplus}(a_t + b_{\Delta t}), \qquad S \leftarrow \exp(g_t)\, S$$

Pour chaque étape de Householder $j = 0 \dots n_h - 1$ :

$$\hat{k}_{t,j} = \frac{k_{t,j}}{\sqrt{\|k_{t,j}\|_2^2 + \varepsilon}}, \qquad \beta_{t,j} = \sigma(b_{t,j}) \cdot \begin{cases} 2.0 & \text{if } \texttt{allow\_neg\_eigval} \\ 1.0 & \text{otherwise} \end{cases}$$

$$S \leftarrow S + \hat{k}_{t,j}\!\left(\beta_{t,j}\left(v_{t,j} - S^\top \hat{k}_{t,j}\right)\right)^\top, \qquad y_t = S^\top\!\left(\frac{q_t}{\sqrt{\|q_t\|_2^2 + \varepsilon}\,\sqrt{D_k}}\right)$$

Avec `allow_neg_eigval = true`, $\beta_{t,j} \in (0, 2)$ autorise des valeurs propres négatives dans l'opérateur de transition $I - \beta_{t,j}\hat{k}_{t,j}\hat{k}_{t,j}^\top$ (réflexions de Householder lorsque $\beta_{t,j} \to 2$), produisant des mises à jour orthogonales de l'état de rang $n_h$ par jeton.

### 3.2 Adaptive LayerNorm RMSNorm (`adaln_rmsnorm`)

Module les sorties RMSNorm à l'aide de vecteurs de conditionnement par boucle ou par jeton (`x: [..., D]`, `weight: [D]`, `scale` et `shift` diffusables par broadcast, `eps >= 0` fini) :

$$y = \left(\frac{x}{\sqrt{\operatorname{mean}(x^2) + \varepsilon}} \odot w\right) \odot (1 + \text{scale}) + \text{shift}$$

### 3.3 Mise à jour d'état Adaptive-Delta aux jointures de boucle (`adaptive_delta_state_update`)

Interpole l'état récurrent aux frontières de boucle (`state`, `proposal: [..., D]`, `gate_logits: [..., 1 | D]`, `base_alpha_raw: [1 | D]`) :

$$\text{out} = \text{state} + \sigma(\text{gate\_logits}) \cdot \operatorname{softplus}(\text{base\_alpha\_raw}) \cdot (\text{proposal} - \text{state})$$

en utilisant une fonction $\operatorname{softplus}(u)$ numériquement stabilisée ($u$ pour $u > 20$, $e^u$ pour $u < -20$, $\ln(1 + e^u)$ sinon).

---

## 4. Drafting spéculatif de la Couche 3 : NAVER AI Lab DLoop (`arXiv:2610.07659`, ICLR 2027)

`crates/synop-nn/src/speculative_draft.rs` implémente **DLoop: Looped Speculative Decoding** sous la forme d'un wrapper d'ordre supérieur à zéro paramètre supplémentaire `DLoopSpeculativeDrafter<D: SpeculativeDrafter>` qui se compose directement au-dessus de `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter` ou de tout `SpeculativeDrafter` personnalisé.

### 4.1 Propagation d'états auto-cachés non vérifiés & filtrage par confiance

Chaque `DraftProposal` transporte `final_hidden: Option<DenseTensor>` ($\tilde{h} \in \mathbb{R}^{B \times D}$) — le dernier état caché non vérifié propre au drafter pour le dernier jeton proposé à l'étape $s$. Dans `DLoopSpeculativeDrafter::propose_looped_draft` :

1. Exécute l'étape $s$ du drafter interne et plafonne sa sortie à `remaining = max_total_draft_tokens - total_tokens`.
2. Évalue chaque élément du lot via `dloop_stage_confidence(&probs[..take_k], config.metric)` et synchronise le lot en toute sécurité à l'aide du minimum sur le lot $c_s = \min_b c_{s,b}$.
3. Ajoute les jetons ébauchés, probabilités, confiances et logits optionnels ; enregistre un `DLoopStageRecord { stage_index, tokens_proposed, confidence_score, continued_loop }`.
4. Si `stage_idx + 1 < max_draft_loops`, `total_tokens < max_total_draft_tokens`, `final_hidden` est présent et $c_s \ge \tau$ (`config.confidence_threshold`, par défaut `-0.5`), affecte `cur_ctx.last_hidden = self_hidden` et `cur_ctx.anchor_tokens = last_drafted_tokens` tout en préservant les `DraftContext.target_layer_contexts` vérifiés — passant ainsi à l'étape $s + 1$ avec **zéro appel au modèle cible**.
5. Retourne `DLoopLoopedProposal`, rapportant `stages_executed`, `saved_target_verifies = stages_executed.saturating_sub(1)` et `stopped_by_confidence_gate`.

| Variante `DLoopConfidenceMetric` | Formule ($\varepsilon = 10^{-7}$, somme `f64`) | Interprétation du seuil par défaut | Étiquette C99 (`synop_c_nn.h`) |
| :--- | :--- | :--- | :---: |
| **`SumLogProb`** *(par défaut)* | $c_s = \sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | $\tau = -0.5 \iff \prod_i q_i \ge e^{-0.5} \approx 0.6065$ | `SYNOP_NN_DLOOP_SUM_LOG_PROB` (`0`) |
| **`MeanLogProb`** | $c_s = \frac{1}{K_s}\sum_{i=1}^{K_s} \ln(\max(q_i, \varepsilon)) \le 0$ | Plancher de log-probabilité par jeton invariant à la longueur | `SYNOP_NN_DLOOP_MEAN_LOG_PROB` (`1`) |
| **`ProductProb`** | $c_s = \prod_{i=1}^{K_s} \operatorname{clamp}(q_i, 0, 1) \in [0, 1]$ | Plancher de probabilité conjointe d'acceptation de l'étape | `SYNOP_NN_DLOOP_PRODUCT_PROB` (`2`) |

### 4.2 Entraînement sensible aux boucles à zéro paramètre supplémentaire (`compute_dloop_loop_aware_loss`)

Les drafters standard entraînés exclusivement sur des états cachés cibles vérifiés subissent un décalage de distribution lorsqu'ils sont conditionnés sur des états cachés auto-générés $\tilde{h}$ aux étapes $s \ge 1$. `DLoopSpeculativeDrafter::run_loop_aware_training_rollout` exécute `num_stages` étapes chaînées non vérifiées (en contournant la porte de confiance d'inférence) et délègue à `compute_dloop_loop_aware_loss(ctx, stage_logits, stage_targets, stage_weights)` :

$$\mathcal{L}_{\text{DLoop}} = \frac{\sum_{s=0}^{S-1} w_s \, \mathcal{L}_{\text{CE}}^{(s)}}{\sum_{s=0}^{S-1} w_s}$$

retournant `DLoopLoopAwareLossReport` (`per_stage_ce_loss`, `weighted_total_loss`, `per_stage_mean_confidence`, `stages_trained`) sans aucun paramètre entraînable supplémentaire.

---

## 5. Allocation KV bouclée de la Couche 5 & accélération TPS consciente du matériel (`synop-serve`)

### 5.1 Double mode de cache KV récurrent (`RecurrentKvCacheMode`) & rembobinage par couche

`crates/synop-serve/src/exec/composable_kv/{spec,cache}.rs` sépare la politique d'allocation KV récurrente des dispositions d'attention (`Flash`, `Paged`, `AttentionSink`, `PagedAttentionSink`, `CascadePrefixPaged`) et des codecs de compression (`F32`, `INT8`, `FP8`, `TurboQuant 2/3/4-bit`) :

- **`RecurrentKvCacheMode::PerLoop`** (`effective_loop_slots(K) = max(K, 1)`) : alloue un emplacement de couche KV indépendant par itération de boucle récurrente (VRAM KV d'attention en $O(K)$).
- **`RecurrentKvCacheMode::LastLoop`** (`effective_loop_slots(K) = 1`) : partage un unique emplacement de couche KV par couche d'attention récurrente sur l'ensemble des $K$ passes (VRAM KV d'attention en $O(1)$ indépendante de `max_loops`). Lors des itérations intermédiaires, l'appelant invoque `ComposableKvCache::rewind_layer_sequence(&ctx, seq_id, layer_idx, new_len)` pour rembobiner et écraser uniquement les entrées de jetons actives de `layer_idx` tout en laissant intactes les couches non récurrentes et `seen_len`.

### 5.2 Stratégies spéculatives bouclées (`SpecDraftStrategy`)

`crates/synop-serve/src/exec/spec_and_lora.rs` étend `SpecDraftStrategy` (10 stratégies intégrées) avec deux variantes bouclées :

- **`SpecDraftStrategy::SelfLoopDraft { draft_loops, target_loops, max_draft_tokens }`** : décodage auto-spéculatif à checkpoint unique (`loop_draft`) ébauchant à faible coût à `draft_loops` et vérifiant en parallèle à `target_loops` (`1 <= draft_loops < target_loops`).
- **`SpecDraftStrategy::DLoopConfidenceGated { max_draft_loops, max_total_draft_tokens, log_prob_threshold_milli }`** : drafting DLoop multi-étapes filtré par confiance utilisant des millinats signés (`-500` millinats $= -0.5$ nats `SumLogProb`).

#### Protocole de vérification spéculative filtrée par confiance `loop_draft` × NAVER `DLoop`

```mermaid
sequenceDiagram
    autonumber
    participant SCH as Ordonnanceur Serve
    participant DRF as Drafter DLoop (k=1)
    participant KV as État KV & GDP
    participant TGT as Vérification cible (k=4)

    SCH->>KV: Instantané longueur KV & GDP pré-draft
    SCH->>DRF: Ébauche étape 1 (h vérifié, k=1)
    DRF-->>SCH: Jetons t_1..t_a + probs + h_tilde
    Note over SCH,DRF: Porte d'étape : sum ln(q_i) >= tau (-0.5 nats) -> continuer
    SCH->>DRF: Étapes 2..M (propagation h_tilde, k=1)
    DRF-->>SCH: Jetons chaînés + h_tilde_M
    Note over SCH,DRF: Arrêt si sum ln(q_i) < tau ou M atteint (M-1 vérifications économisées)
    SCH->>KV: Rembobiner KV de draft & restaurer GDP
    SCH->>TGT: Vérification groupée unique (t_1..t_N, k=4)
    TGT-->>SCH: Logits vérifiés & préfixe accepté L
    SCH->>KV: Valider L acceptés + jeton bonus
    Note over SCH,TGT: Sortie strictement sans perte bit à bit vs décodage complet k=4
```

### 5.3 Moteur d'accélération bouclée conscient du matériel (`synop-serve::exec::cross_loop`)

`crates/synop-serve/src/exec/cross_loop.rs` (`#![forbid(unsafe_code)]`) combine planification de résidence L2, compactage à arrêt dynamique, remplissage par pas de boucle, pliage de front d'onde diagonal, batching KV aligné par cycle et estimation roofline analytique sur sept axes d'accélération coopérants :

```mermaid
flowchart TD
    subgraph MEM["Axes 1-2 : Résidence et épinglage du cache L2"]
        L2CAP["1. Épinglage L2 CUDA L0<br/>L2AccessPolicyWindow<br/>StreamL2PinGuard"]:::copper
        L2PLN["2. LoopedL2ResidencyPlanner<br/>WholeBlock · MicroLoop<br/>ou repli limité par HBM"]:::teal
    end

    subgraph BATCH["Axes 3-5 : Pliage de front d'onde, CDB & compactage"]
        CDB["3. ContinuousDepthBatcher<br/>Remplissage par pas de boucle à k=0<br/>Zéro bulle de pipeline"]:::teal
        FOLD["4. LoopFoldPlanner<br/>Diagonale causale t+k=d<br/>T*K -> T+K-1 passes"]:::teal
        HALT["5. DynamicHaltingCompactor<br/>Arrêt ACT + saut Engram<br/>GEMM CrossLoopWave"]:::teal
    end

    subgraph SPEC["Axes 6-7 : KV aligné par cycle & spéculation bouclée"]
        LCYC["6. LoopCacheCycleBatcher<br/>loop_idx % cycle_period<br/>LastLoop=1 · PerLoop=K"]:::teal
        DLOOP["7. loop_draft x NAVER DLoop<br/>Chaîne auto-cachée k=1<br/>Vérification filtrée par confiance"]:::copper
    end

    ROOF["LoopedTpsRooflineEstimator<br/>Accélération trafic HBM · TPS décodage<br/>Accélération temps-de-solution"]:::safe

    L2CAP --> L2PLN
    L2PLN -->|"Plan épinglé / HBM"| CDB
    L2PLN -->|"MicroLoop / Pliage"| FOLD
    CDB --> HALT
    FOLD --> HALT
    HALT -->|"Lot aligné par cycle"| LCYC
    HALT -->|"Largeur de draft (4/6/8)"| DLOOP
    LCYC --> ROOF
    DLOOP --> ROOF
```

#### Profils de résidence L2 GPU & `LoopedL2ResidencyPlanner`

| Préréglage `GpuL2HardwareProfile` | L2 total | L2 persistant max | Budget sûr ($\min(\text{persisting}, 0.9 \cdot \text{L2})$) | Bande passante HBM | Bande passante L2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`h100_sxm()`** (NVIDIA H100 SXM) | `50 MiB` | `38 MiB` | `38 MiB` | `3,350 GB/s` | `12,000 GB/s` |
| **`rtx_4090()`** (NVIDIA RTX 4090) | `72 MiB` | `54 MiB` | `54 MiB` | `1,008 GB/s` | `4,800 GB/s` |
| **`rtx_5090()`** (NVIDIA RTX 5090) | `96 MiB` | `72 MiB` | `72 MiB` | `1,792 GB/s` | `6,500 GB/s` |
| **`rtx_a6000_ada()`** (RTX 6000 Ada) | `96 MiB` | `72 MiB` | `72 MiB` | `960 GB/s` | `5,000 GB/s` |
| **`blackwell_b200()`** (Blackwell B200) | `126 MiB` | `96 MiB` | `96 MiB` | `8,000 GB/s` | `24,000 GB/s` |

Les GPU personnalisés ou sondés en direct utilisent `GpuL2HardwareProfile::from_hal_capabilities(&caps, hbm_gbps, l2_gbps)`. À partir de `(hw, LoopedWorkingSetSpec)`, `LoopedL2ResidencyPlanner::plan` sélectionne :

1. `LoopedExecutionStrategy::L2PinnedWholeBlock` : l'ensemble du cœur quantifié + experts actifs tient dans `safe_persisting_l2_budget()` ; les boucles $2 \dots K$ tapent dans la SRAM L2.
2. `LoopedExecutionStrategy::L2PinnedMicroLoop` : des blocs de micro-boucles de 1 à 2 couches sont épinglés en L2 lorsque `supports_micro_loop == true`.
3. `LoopedExecutionStrategy::HbmBoundCrossLoopAndSelfSpec` : le jeu de travail dépasse la L2 ; recommande `draft_loops = 1` et `recommended_verify_tokens` (`4`, `6` ou `8` selon `l2_overflow_ratio`).

L'appel à `LoopedL2Plan::try_pin_buffer(&ctx, buffer)` convertit directement un plan épinglé en un `Option<StreamL2PinGuard>` actif de la Couche 0.

#### Composants d'ordonnancement, de compactage, de pliage & de roofline

- **`DynamicHaltingCompactor` & `CrossLoopBatchScheduler`** : fusionnent des jetons actifs situés à des indices de boucle hétérogènes au sein d'une unique vague GEMM à poids partagés (`CrossLoopWave`), en évaluant `HaltDecision::{Continue, HaltedByAct, HaltedByBudget, SkippedByEngram}`. Les recherches Engram N-gram à haute confiance (`engram_confidence >= engram_skip_threshold`) plafonnent immédiatement `target_loops = min_loops` avant l'entrée dans la boucle.
- **`ContinuousDepthBatcher` (CDB)** : remplit les emplacements d'exécution libérés à la **granularité du pas de boucle** (`step_cdb_wave` → `CdbStepReport`, `CdbStats`) directement depuis `waiting_queue` à `loop = 0`, éliminant les bulles de pipeline au niveau de l'itération tandis que les jetons survivants avancent vers `loop + 1` dans la même vague GEMM.
- **`LoopFoldPlanner`** : ordonnance des fronts d'onde diagonaux causaux `(token_idx = t, loop_idx = k)` vérifiant $t + k = d$ (avec `max_fold_width` optionnel), en préservant à la fois l'ordre causal des jetons $(t - 1, k) < (t, k)$ et l'ordre des boucles $(t, k - 1) < (t, k)$ tout en réduisant les passes séquentielles de poids HBM de $T \cdot K$ à $T + K - 1$, même pour une taille de lot égale à 1.
- **`LoopCacheCycleBatcher`** : aligne les jetons en attente `LoopCacheTokenRole::{Draft, Verify}` via `nearest_matching_cycle(loop_idx, cycle_period) = loop_idx % cycle_period` (ou `from_recurrent_kv_mode(mode, max_loops)` donnant `cycle_period = 1` pour `LastLoop` et `K` pour `PerLoop`) dans des passes co-exécutées `LoopCacheAlignedBatch` partageant une seule lecture de poids HBM.
- **`LoopedTpsRooflineEstimator`** : estimateur roofline matériel analytique (`estimate(&LoopedRooflineInput)` → `LoopedRooflineReport`) calculant `naive_hbm_bytes_per_tok`, `optimized_hbm_bytes_per_tok`, `hbm_traffic_speedup`, `estimated_decode_tps` et `time_to_solution_speedup` à travers l'épinglage L2, le batching inter-boucles, l'auto-spéculation et la réduction de jetons par CoT latent.

---

## 6. Distillation de profondeur élastique de la Couche 6 (`synop-framework::distill::depth_distillation`)

La distillation de profondeur élastique réside strictement dans le module **hors RL** `distill::` de la Couche 6 (`crates/synop-framework/src/distill/depth_distillation.rs`), constituant le **24e entraîneur actif** de `synop-framework` sans mélanger la distillation hors RL dans `rl::trainers`.

### 6.1 Calendriers (`DepthDistillationMode`) & configuration (`DepthDistillationConfig`)

`depth_ladder_schedule(max_loops, mode)` génère les paires canoniques `(student_depth, teacher_depth)` pour $K_{\max} \ge 2$ :

- **`DepthDistillationMode::Ladder`** *(par défaut)* : apparie `(k, k + 1)` pour $k \in \{1, \dots, K_{\max} - 1\}$ afin que chaque profondeur moindre se distille depuis sa voisine immédiatement plus profonde, tandis que la profondeur $K_{\max}$ est régularisée par rapport à un ancrage de référence figé optionnel (`anchor_kl_weight`, par défaut `0.05`).
- **`DepthDistillationMode::TopTeacher`** : apparie `(k, K_max)` pour chaque profondeur moindre $k \in \{1, \dots, K_{\max} - 1\}$.

Configuration `DepthDistillationConfig` par défaut : `max_loops = 4`, `temperature = 1.0`, `mode = Ladder`, `divergence = OpdDivergenceKind::ForwardKl` (prenant également en charge `ReverseKl`, `GeneralizedJsd { beta }` et `SkewKl { alpha }`), `kl_weight = 1.0`, `ce_weight = 0.0`, `anchor_kl_weight = 0.05`.

### 6.2 Objectif exact en `f64`, gradients & métrique d'acceptation `loop_draft`

Pour des logits étudiant $z_S$, des logits enseignant figés $z_T$, des logits d'ancrage figés optionnels $z_A$, un jeton de vérité terrain optionnel $y$ et une température $T > 0$, `depth_distillation_step` calcule les pertes exactes en `f64` et les gradients analytiques $\partial \mathcal{L}_{\text{total}} / \partial z_S$ :

$$\mathcal{L}_{\text{total}} = w_{\text{kl}} \cdot T^2 \, D\!\left(p_T^{(T)},\, p_S^{(T)}\right) + w_{\text{ce}} \left(-\ln p_S^{(1)}(y)\right) + w_{\text{anc}} \, \mathrm{KL}\!\left(p_A^{(1)} \,\|\, p_S^{(1)}\right)$$

En plus de la perte et de `d_student_logits`, chaque `DepthDistillationStepOutput` rapporte la probabilité théorique exacte d'acceptation auto-spéculative sur 1 jeton pour `loop_draft` :

$$p_{\text{accept}} = \sum_{v} \min\!\left(p_T^{(1)}(v),\, p_S^{(1)}(v)\right) = 1 - \frac{1}{2}\sum_{v}\left|p_T^{(1)}(v) - p_S^{(1)}(v)\right| \in [0, 1]$$

`DepthDistillationTrainer::step_multi_depth` évalue l'ensemble des $K_{\max} - 1$ paires avec stop-gradient sur les profondeurs enseignant ainsi que la régularisation d'ancrage/CE sur la profondeur $K_{\max}$, retournant `DepthDistillationBatchReport` (`per_depth_grads`, `mean_self_spec_accept_prob`, `top1_match_rate`, métriques `depth_distill/*`) et mettant à jour les accumulateurs courants `per_depth_mean_kl()` et `per_depth_mean_accept_prob()`.

---

## 7. Plateforme externe `SynOP-Serve` : NVIDIA Nemotron Dory 2.0 (`dory2`)

Conformément à la frontière architecturale `INV-5` de SynOP, les moteurs de serving spécifiques aux modèles vivent en dehors de `SynOP/crates/` dans **`SynOP-Serve`** autonome (`synop-llm-serve`), en consommant les primitives indépendantes du modèle ci-dessus :

```mermaid
flowchart LR
    IN["14 couches d'entrée<br/>Embed + préfixe hybride<br/>H=3072 · I=12288"]:::slate
    COND["Dory2LoopConditioner<br/>Boucle k=1..K (cond=256)<br/>Dory2LoopSeam + AdaLN"]:::copper

    subgraph CORE["24 couches récurrentes partagées (x K boucles)"]
        GDP["Gated DeltaProduct<br/>Conv1d -> GDP (n_h=3)<br/>allow_neg_eigval=true"]:::teal
        GQA["FullAttention (NoPE GQA)<br/>Hq=24 · Hkv=8 · D=128<br/>ComposableKvCache"]:::teal
        MLP["MLP Squared-ReLU<br/>down(relu(up(x))^2)<br/>Modulé par AdaLN"]:::teal
    end

    UPD["Adaptive-Delta StateUpdate<br/>Jointure Dory2StateUpdate<br/>Répétition K=4 (ou arrêt ACT)"]:::copper
    KV["RecurrentKvCacheMode<br/>PerLoop O(K) vs<br/>LastLoop O(1) rembobinage"]:::safe
    OUT["14 couches de sortie<br/>Norme finale + tête LM<br/>Vocab = 131,072"]:::slate

    IN --> COND
    COND -->|"AdaLN-RMSNorm"| GDP
    COND -->|"AdaLN-RMSNorm"| GQA
    COND -->|"AdaLN-RMSNorm"| MLP
    GDP --> UPD
    GQA --> UPD
    MLP --> UPD
    GQA <-->|"rewind_layer_seq"| KV
    UPD -->|"loop == K"| OUT
```

- **Architecture (`dory2` / `Dory2ForCausalLM`, disposition officielle 4B)** : trois sections séquentielles partageant un indice de couche plat — **14 couches d'entrée**, **24 couches récurrentes partagées** (`n_recurrent_loops = 4`, conditionnées via `Dory2LoopConditioner`, `Dory2AdaLn`, `Dory2LoopSeam` et `Dory2StateUpdate` au-dessus de `adaln_rmsnorm` + `adaptive_delta_state_update`), et **14 couches de sortie** (`vocab = 131,072`, `H = 3072`, `I = 12,288`, `cond_dim = 256`).
- **Mélange hybride de couches (`Dory2LayerKind`)** :
  - `LinearAttention` : RNN linéaire Gated DeltaProduct (GDP) (`causal_conv1d_silu` noyau 4 → `gated_deltaproduct_recurrence` avec $n_h = 3$, `allow_neg_eigval = true`, `H_k = 8`, `H_v = 96`, `D_k = 64`, `D_v = 32` → `rmsnorm_gated`).
  - `FullAttention` : Grouped-Query Attention (NoPE par défaut, RoPE optionnel, `H_q = 24`, `H_kv = 8`, `D = 128`) fonctionnant sur l'ensemble des modes et codecs `ComposableKvCache`.
  - `Mlp` : MLP Squared-ReLU autonome (`down_proj(relu(up_proj(x))^2)`).
- **Accélération du serving** : prend en charge aussi bien `RecurrentKvCacheMode::PerLoop` que `RecurrentKvCacheMode::LastLoop` (en rembobinant le KV récurrent intermédiaire via `ComposableKvCache::rewind_layer_sequence` et en restaurant les instantanés GDP pré-étape afin que seule la boucle finale soit validée), le décodage auto-spéculatif sans perte bit à bit à checkpoint unique `loop_draft` × NAVER `DLoop`, ainsi que l'ordonnancement CDB / LoopFold / épinglage L2.

---

## 8. Flux d'exécution de bout en bout & parité polyglotte sur 7 langages

```mermaid
sequenceDiagram
    autonumber
    participant HAL as L0 synop-hal
    participant CMP as L1 synop-compute
    participant NN as L3 Drafter DLoop
    participant SRV as L5 synop-serve
    participant DST as L6 DepthDistill

    HAL->>CMP: StreamL2PinGuard épingle les poids du cœur récurrent
    SRV->>CMP: Vague CDB / LoopFold -> GDP + AdaLN + Adaptive-Delta
    CMP-->>NN: États cachés & DraftProposal.final_hidden
    NN->>NN: dloop_stage_confidence >= tau -> enchaîner étape s+1
    NN-->>SRV: DLoopLoopedProposal -> vérifier & rembobinage LastLoop
    SRV-->>DST: Logits multi-profondeurs (profondeurs 1..K_max)
    DST-->>HAL: d_student_logits & self_spec_accept_prob
```

| Langage | Calcul boucle hybride L1 (`GDP` / `AdaLN` / `Adaptive-Delta`) | Politique `DLoop` & KV récurrent L3/L5 | Distillation de profondeur élastique L6 |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop_nn::{DLoopSpeculativeDrafter, dloop_stage_confidence, compute_dloop_loop_aware_loss}`, `synop_serve::{RecurrentKvCacheMode, LoopedL2ResidencyPlanner, ContinuousDepthBatcher, LoopFoldPlanner, LoopCacheCycleBatcher, LoopedTpsRooflineEstimator}` | `synop_framework::distill::{DepthDistillationTrainer, DepthDistillationConfig, DepthDistillationMode, depth_distillation_step, depth_ladder_schedule}` |
| **Python** *(zéro-NumPy)* | `synop.compute.{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop.nn.dloop_stage_confidence`, `synop.serve.recurrent_kv_effective_slots` | `synop.distill.depth_distillation_step` |
| **TypeScript** *(Node-API v9)* | `compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `nn.dloopStageConfidence`, `serve.recurrentKvEffectiveSlots` | `framework.depthDistillationStep` |
| **C99** (`synop_c_*.h`) | `synop_compute_gated_deltaproduct_recurrence`, `synop_compute_adaln_rmsnorm`, `synop_compute_adaptive_delta_state_update` | `synop_nn_dloop_stage_confidence`, `synop_serve_recurrent_kv_effective_slots` | `synop_distill_depth_step` (`SynopDepthDistillationResult`) |
| **C++20** (`synop/*.hpp`) | `synop::compute::{gated_deltaproduct_recurrence, adaln_rmsnorm, adaptive_delta_state_update}` | `synop::nn::dloop_stage_confidence`, `synop::serve::recurrent_kv_effective_slots` | `synop::rl::depth_distillation_step` |
| **C# / .NET 8** | `Compute.{GatedDeltaProductRecurrence, AdaLnRmsNorm, AdaptiveDeltaStateUpdate}` | `Nn.DLoopStageConfidence`, `Serve.RecurrentKvEffectiveSlots` | `Rl.DistillDepthStep` |
| **Java 23** *(Panama FFM)* | `Compute.{gatedDeltaProductRecurrence, adalnRmsnorm, adaptiveDeltaStateUpdate}` | `Nn.dloopStageConfidence`, `Serve.recurrentKvEffectiveSlots` | `Rl.distillDepthStep` |
| **Go 1.22+** *(cgo, 101 symboles C99)* | `synop.{GatedDeltaProductRecurrence, AdalnRmsnorm, AdaptiveDeltaStateUpdate}` | `synop.DLoopStageConfidence`, `synop.RecurrentKvEffectiveSlots` | `synop.DepthDistillationStep` |

:::details POD à disposition fixe de l'ABI C99, fonctions & constantes d'étiquettes d'énumération
| Symbole / Constante | Taille / Valeur exacte | En-tête | Sémantique |
| :--- | :---: | :--- | :--- |
| `SynopDepthDistillationResult` | `56 B` (`align 8`) | `synop_c_rl.h` | `kl_loss`, `ce_loss`, `anchor_kl_loss`, `total_loss`, `self_spec_accept_prob`, `student_depth`, `teacher_depth`, `teacher_student_top1_match`, `_pad[7]` |
| `SYNOP_NN_DLOOP_*` | `0..2` (`SUM_LOG_PROB`, `MEAN_LOG_PROB`, `PRODUCT_PROB`) | `synop_c_nn.h` | Étiquette de métrique `uint32_t` pour `synop_nn_dloop_stage_confidence` |
| `SYNOP_SERVE_RECURRENT_KV_*` | `0..1` (`PER_LOOP`, `LAST_LOOP`) | `synop_c_serve.h` | Étiquette de mode `uint32_t` pour `synop_serve_recurrent_kv_effective_slots` |
| `SYNOP_DISTILL_MODE_*` | `0..1` (`LADDER`, `TOP_TEACHER`) | `synop_c_rl.h` | Mode d'appariement de profondeur `uint32_t` pour `synop_distill_depth_step` |
| `SYNOP_DISTILL_DIV_*` | `0..3` (`FORWARD_KL`, `REVERSE_KL`, `JENSEN_SHANNON`, `SKEW_KL`) | `synop_c_rl.h` | Étiquette de divergence `uint32_t` pour `synop_distill_depth_step` |
| `synop_compute_gated_deltaproduct_recurrence` | Fonction C99 | `synop_c_compute.h` | Récurrence GDP de Householder (drapeau `allow_neg_eigval` + `state_inout` en place) |
| `synop_compute_adaln_rmsnorm` | Fonction C99 | `synop_c_compute.h` | RMSNorm modulé par AdaLN avec `scale` / `shift` diffusables par broadcast |
| `synop_compute_adaptive_delta_state_update` | Fonction C99 | `synop_c_compute.h` | Interpolation d'état aux jointures de boucle adaptive-delta à porte |
| `synop_nn_dloop_stage_confidence` | Fonction C99 | `synop_c_nn.h` | Score de confiance d'étape DLoop exact accumulé en `f64` |
| `synop_serve_recurrent_kv_effective_slots` | Fonction C99 | `synop_c_serve.h` | Résout le nombre d'emplacements KV `PerLoop` (`max_loops`) vs `LastLoop` (`1`) |
| `synop_distill_depth_step` | Fonction C99 | `synop_c_rl.h` | Perte de distillation pour une paire `(student_depth, teacher_depth)`, `d_student_logits` et `self_spec_accept_prob` |
:::

---

**Guides associés** : [03 — Pile centrale : HAL, Calcul, NN & Domaines](../guides/03-core-stack-compute-nn-domains.md) · [04 — Modèles & inférence haut débit](../guides/04-models-and-serving.md) · [05 — RL universel & post-entraînement](../guides/05-universal-rl-and-post-training.md) · [08 — Interop native polyglotte & moteurs de jeu / mobile](../guides/08-polyglot-interop-and-engines.md) · [Décisions calibrées Système-1 & RLCD](../concepts/calibrated-decisions-and-rlcd.md)
