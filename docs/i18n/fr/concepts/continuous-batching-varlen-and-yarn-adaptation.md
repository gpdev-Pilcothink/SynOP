# Batching continu, empaquetage varlen sans remplissage & adaptation long contexte YaRN

:::tldr
- **Objectif** | Éliminer le gaspillage dû au remplissage (*padding*) en service d'inférence et la mémoire quadratique $[T, T]$ de masque/attention lors de l'entraînement long contexte (`32K–128K`) à travers le calcul L1, l'autograd L3, le service d'inférence pur L5, l'entraînement par extension de contexte L6 et le `SynOP-Serve` externe.
- **4 piliers fondamentaux** | (1) **Empaquetage de séquences varlen sans remplissage** (`varlen_pack`, `VarlenBatchPacker`, chemin rapide à noyau unique `ComposableKvCache::attend_varlen_packed_layer` avec `max_abs_err < 1e-5`) ; (2) **Batching continu en ligne au niveau de l'itération** dans le `SynOP-Serve` externe (`LlmModel::forward_varlen_packed`, `UniversalLlmEngine::step_continuous_varlen` + liaisons PyO3, 100% de parité gloutonne sur les jetons) ; (3) **Mise à l'échelle RoPE long contexte / YaRN en 7 variantes** (`RopeScalingConfig`, `rope_scaled_varlen_{fwd,bwd}`, chargement automatique via `UniversalHfConfig::parse_rope_scaling()`) ; (4) **Entraînement par documents empaquetés en mémoire $O(T)$** (`flash_attn_varlen_bwd` CPU + pipeline CUDA NVRTC en 3 étapes sans condition de course, `Tape::{rope_scaled_varlen, flash_attn_varlen}`, `ContextExtensionTrainer`).
- **Périmètre de vérification** | Tous les chemins CPU, gradients par différences finies, parité de service glouton et invariants d'empaquetage en $O(T)$ sur `32,768` jetons sont vérifiés sous `CUDA_VISIBLE_DEVICES=`. Les noyaux CUDA NVRTC (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`) sont compilés et contrôlés statiquement, en attente d'exécution sur GPU réel.
:::

---

## 1. Architecture inter-couches (`L1` → `L3` → `L5` → `L6` → `SynOP-Serve` externe)

SynOP maintient les crates cœur strictement indépendants des modèles (`INV-5`, aucune boucle d'entraînement dans `synop-serve`, zéro crate Rust tiers) tout en unifiant l'empaquetage de séquences irrégulières, la mise à l'échelle RoPE long contexte et l'attention varlen en mémoire $O(T)$ pour l'inférence comme pour l'entraînement.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (Empaquetage irrégulier, RoPE 7 variantes & FlashAttn varlen O(T))"]
        VP["varlen_pack.rs : VarlenCuSeqlensMeta | pack_varlen_f32 | unpack_varlen_f32 | pack_varlen_slices | gather_varlen_{indices,last_tokens}"]:::teal
        RS["rope_scaling.rs : RopeScalingConfig (7 variantes) | RopeFreqTable::build | yarn_get_mscale | rope_scaled_varlen_{fwd,bwd}"]:::teal
        FA["flash_attn_varlen_bwd : CPU en flux O(T) + CUDA NVRTC 3 étapes sans condition de course (delta -> dq -> dkv, 0 atomicAdd)"]:::copper
        VP --> RS
        RS --> FA
    end

    subgraph L3["L3 synop-math (Autograd en mode inverse)"]
        TAPE["Tape::rope_scaled_varlen (OpRecord::RopeScaledVarlen) | Tape::flash_attn_varlen (OpRecord::FlashAttnVarlen)"]:::teal
    end

    subgraph L5["L5 synop-serve (Empaquetage varlen en inférence pure & chemin rapide KV, INV-5)"]
        PACK["VarlenBatchPacker : pack_step_plan | pack_mixed_inputs -> VarlenPackedBatch (VarlenSeqSlot / VarlenSlotKind)"]:::copper
        CKV["ComposableKvCache::attend_varlen_packed_layer : Chemin rapide noyau unique + repli sûr"]:::teal
        PACK --> CKV
    end

    subgraph L6["L6 synop-framework (Adaptation de longueur 32K-128K par documents empaquetés)"]
        DOC["pack_documents_for_length_adaptation : DocumentPackedBatch (reset pos=0, masque frontière -100, O(T))"]:::slate
        TRN["ContextExtensionCurriculum (4K->128K ABF+YaRN) -> ContextExtensionTrainer"]:::copper
        DOC --> TRN
    end

    subgraph EXT["SynOP-Serve externe (Frontière unidirectionnelle INV-5)"]
        LLM["LlmModel::forward_varlen_packed | StandardDecoderLlm GEMM irrégulier natif | UniversalHfConfig::parse_rope_scaling()"]:::warn
        ENG["UniversalLlmEngine : ContinuousBatchConfig | step_continuous_varlen | generate_continuous_varlen_batch (+ PyO3)"]:::warn
        LLM --> ENG
    end

    VP --> PACK
    RS --> TAPE
    FA --> TAPE
    TAPE --> TRN
    CKV -.->|"API publique INV-5 uniquement"| LLM
    RS -.->|"API publique INV-5 uniquement"| LLM
```

:::cards
@card [VARLEN PACK] Empaquetage irrégulier sans remplissage
`synop_compute::varlen_pack` + `synop_serve::VarlenBatchPacker` suppriment les jetons de remplissage pour produire `[total_tokens, H]` avec des décalages cumulés `cu_seqlens`, alimentant le chemin rapide à noyau unique de `ComposableKvCache::attend_varlen_packed_layer` (`max_abs_err < 1e-5` face au séquentiel).

@card [CONT BATCH] Batching continu en ligne (`INV-5`)
Le `SynOP-Serve` externe co-exécute le prefill par morceaux (*chunked prefill*) et le décodage dans un unique GEMM irrégulier via `LlmModel::forward_varlen_packed` et `UniversalLlmEngine::step_continuous_varlen` (+ liaisons PyO3) avec 100% de parité gloutonne et des succès `AutoPrefixCache`.

@card [YARN ROPE] RoPE long contexte en 7 variantes
`RopeScalingConfig` (`Standard`, `Linear`, `NtkAware`, `DynamicNtk`, `YaRN`, `Llama3`, `LongRoPE`) fournit des passes avant/arrière exactes (`5.65e-5 < 1e-4` sur 36 combinaisons) et charge automatiquement `rope_scaling` de HF dans les LLM Standard, MoE et DeepSeek MLA.

@card [O(T) TRAIN] Entraînement 32K–128K par documents empaquetés
`flash_attn_varlen_bwd` (CPU + CUDA NVRTC en 3 étapes sans condition de course, zéro `atomicAdd`), `Tape::{rope_scaled_varlen, flash_attn_varlen}` et `ContextExtensionTrainer` éliminent l'allocation `[T, T]` avec `0.000e0` de fuite inter-documents.
:::

:::compare
@col a Batching dense rempli & masquage en $O(T^2)$
- Complète chaque séquence d'un lot jusqu'à `max_seqlen`, gaspillant des FLOPs linéaires/FFN et de la bande passante HBM sur des jetons de remplissage.
- Sépare les phases de prefill et de décodage ou bloque les décodages actifs derrière de longs prompts entrants.
- Alloue avidement des masques d'attention causaux/documents `[T, T]` (à $T = 32{,}768$, un seul masque `F32` consomme `4 GiB` par micro-lot).
- L'extrapolation naïve du contexte fait effondrer la perplexité au-delà de `orig_max_pos` sans mise à l'échelle par bandes de fréquences.

@col b Empaquetage varlen SynOP, batching continu & YaRN
- **Zéro remplissage** : empaquette les morceaux de prefill actifs et les jetons de décodage dans `[total_tokens, H]` avec les métadonnées `cu_seqlens` (`padding_tokens_saved > 0`).
- **Étapes d'itération mixtes** : co-exécute le prefill par morceaux et le décodage en un unique GEMM irrégulier et un unique appel `flash_attn_varlen`.
- **Mémoire strictement $O(T)$** : ne matérialise jamais de masques ni de matrices de scores `[T, T]` ; `cu_seqlens` garantit `0.000e0` de fuite inter-documents.
- **RoPE 7 variantes + curriculum** : charge automatiquement `rope_scaling` HF en inférence et adapte les modèles de `4K` à `128K` via un programme échelonné ABF + YaRN.
:::

---

## 2. Pilier 1 : Empaquetage de séquences varlen sans remplissage (`L1` & `L5`)

### 2.1 Primitives d'empaquetage irrégulier de la Couche 1 (`synop_compute::varlen_pack`)

`synop_compute::varlen_pack` fournit des primitives `#![forbid(unsafe_code)]` d'empaquetage, de dépaquetage et d'extraction sélective de jetons pour séquences irrégulières, partagées entre l'entraînement et le service d'inférence :

- **`VarlenCuSeqlensMeta`** : valide les longueurs par séquence, construit les décalages cumulés `cu_seqlens: Vec<i32>` (`length = num_seqs + 1`), suit `max_seqlen`, `total_tokens` et `padding_tokens_saved = num_seqs * max_seqlen - total_tokens`, matérialise les tenseurs périphérique `I32` (`to_i32_tensor`) et extrait `last_token_indices()`.
- **`pack_varlen_f32` / `unpack_varlen_f32`** : supprime le remplissage de tenseurs F32 `[B, max_S, D]` ou `[B, max_S, H, D]` vers des dispositions irrégulières `[total_tokens, D]` / `[total_tokens, H, D]`, et restaure les dispositions denses remplies avec un `pad_value` fourni par l'appelant.
- **`pack_varlen_slices`** : concatène des tranches hétérogènes `[S_i, ...]` le long de l'axe `0` en `[total_tokens, ...]` tout en préservant le type de données (*dtype*) et le placement sur périphérique.
- **`gather_varlen_indices` & `gather_varlen_last_tokens`** : extrait sélectivement les seules lignes de jetons nécessitant des logits de tête LM (par exemple les jetons de décodage et les jetons finaux de morceaux de prefill) avant la projection vers `[active_outputs, vocab_size]`.

### 2.2 Empaquetage de lots de la Couche 5 & chemin rapide à noyau unique `ComposableKvCache` (`synop_serve`)

En Couche 5 (`synop_serve`), `VarlenBatchPacker` relie directement le `StepSchedulePlan` de `ContinuousBatchScheduler` à l'exécution irrégulière :

- **Descripteurs** : `VarlenSlotKind` distingue les morceaux de prefill des étapes de décodage ; chaque séquence occupe un `VarlenSeqSlot` dans un `VarlenPackedBatch` construit à partir de `VarlenSequenceInput` via `VarlenBatchPacker::pack_step_plan` ou `VarlenBatchPacker::pack_mixed_inputs`.
- **`ComposableKvCache::attend_varlen_packed_layer`** :
  1. **Chemin rapide à noyau unique** : lorsque la couche utilise une attention dense contiguë ou paginée standard sans politiques d'éviction hétérogènes, ajoute les nouveaux jetons K/V et lance **un seul** appel `flash_attn_varlen` sur l'ensemble des requêtes empaquetées et des clés/valeurs en cache selon un **alignement causal en bas à droite** :
     $$\text{local\_k} \le \text{local\_q} + (k_{\text{len}} - q_{\text{len}})$$
     Cette règle d'alignement unique traite simultanément, en un seul lancement de noyau, les prefills initiaux ($k_{\text{len}} = q_{\text{len}}$), les poursuites de prefill par morceaux ($k_{\text{len}} > q_{\text{len}} > 1$) et les jetons de décodage ($q_{\text{len}} = 1$).
  2. **Repli sûr par politique** : lorsqu'un lot mixte active des politiques KV spécialisées (`DuoAttention`, `AttentionSink`, `SnapKV`, `FastKV` ou codecs quantifiés), `attend_varlen_packed_layer` bascule automatiquement sur un chemin de repli par emplacement sans corrompre silencieusement les caches évincés ou quantifiés.
  3. **Parité vérifiée** : les lots mixtes prefill par morceaux + décodage concordent avec l'attention séquentielle par requête à **`max_abs_err < 1e-5`**.

---

## 3. Pilier 2 : Batching continu en ligne au niveau de l'itération dans `SynOP-Serve` externe (`INV-5`)

Conformément à `INV-5` (maintien des boucles de service spécifiques aux modèles hors du cœur `SynOP/crates/`), le **`SynOP-Serve`** externe branche directement l'empaquetage varlen des Couches 1/5 dans le service LLM multi-requêtes en ligne :

- **`LlmModel::forward_varlen_packed`** : point d'entrée de trait universel doté d'une implémentation séquentielle par défaut sûre pour chaque architecture, complété par une implémentation native **GEMM unique irrégulier `[total_tokens, H]`** dans **`StandardDecoderLlm`** qui exécute QKV, RoPE, `ComposableKvCache::attend_varlen_packed_layer`, la projection de sortie et le MLP SwiGLU sur le flux de jetons empaqueté sans remplissage, en ne rassemblant que les lignes productrices de logits au niveau de la tête LM.
- **Boucle en ligne `UniversalLlmEngine`** :
  - **Configuration & télémétrie** : `ContinuousBatchConfig` régit les budgets de jetons et la concurrence de lot ; `ContinuousBatchTelemetry` comptabilise les cumuls `padding_tokens_saved`, `mixed_prefill_decode_steps` et les compteurs de débit ; chaque itération renvoie un `ContinuousStepOutcome`.
  - **API de cycle de vie (+ liaisons Python PyO3)** : `submit_continuous_request` met les prompts en file (y compris les arrivées en cours de vol pendant que des requêtes précédentes sont en décodage), `step_continuous_varlen` exécute une étape d'itération mixte prefill par morceaux + décodage, `take_continuous_output` récupère les séquences achevées et `generate_continuous_varlen_batch` conduit un lot complet jusqu'à son terme.
- **Parité en ligne vérifiée** : sur des prompts de longueurs hétérogènes `(3, 11, 5, 17)`, des arrivées dynamiques en cours de vol et des succès `AutoPrefixCache`, le service varlen continu atteint **100% de parité gloutonne exacte sur les jetons** face à `generate()` mono-séquence tout en confirmant **`padding_tokens_saved > 0`** et **`mixed_prefill_decode_steps > 0`**.

:::tabs group=varlen-api
@tab [py] Python (Lot varlen continu PyO3 `SynOP-Serve`)
```python
# Submit heterogeneous prompts (3, 11, 5, 17 tokens) with zero-padding continuous batching
cfg = ContinuousBatchConfig(max_batch_tokens=256, max_active_seqs=16)
req_ids = [engine.submit_continuous_request(p, max_new_tokens=32) for p in prompts]

# Drive iteration-level mixed prefill + decode steps (new requests can arrive mid-flight)
while True:
    outcome = engine.step_continuous_varlen()
    if outcome.active_seqs == 0:
        break

outputs = [engine.take_continuous_output(rid) for rid in req_ids]
assert telemetry.padding_tokens_saved > 0 and telemetry.mixed_prefill_decode_steps > 0
```

@tab [rs] Rust (`synop_compute` YaRN + `synop_framework` `ContextExtensionTrainer`)
```rust
use synop_compute::{RopeFreqTable, RopeScalingConfig};
use synop_framework::supervised::context_extension::{
    pack_documents_for_length_adaptation, ContextExtensionCurriculum, ContextExtensionTrainer,
};

// 1. Pack variable-length docs into O(T) batch (position_ids reset to 0, -100 doc-end mask)
let batch = pack_documents_for_length_adaptation(&docs, 32_768)?;
assert_eq!(batch.position_ids[batch.cu_seqlens[1] as usize], 0);

// 2. Build YaRN frequency table (4K -> 128K, factor = 32.0) and staged 4K->128K curriculum
let yarn = RopeScalingConfig::yarn(32.0, 4_096);
let freq_table = RopeFreqTable::build(500_000.0, 128, &yarn, 131_072)?;
let curriculum = ContextExtensionCurriculum::standard_yarn_4k_to_128k(128, 1_000)?;
let _ = (freq_table.mscale, curriculum.total_steps(), core::any::type_name::<ContextExtensionTrainer>());
```
:::

---

## 4. Pilier 3 : Mise à l'échelle RoPE long contexte & YaRN (7 variantes + passe arrière exacte + chargement auto HF)

`synop_compute::rope_scaling` implémente les sept familles de production de mise à l'échelle fréquentielle RoPE long contexte derrière une unique énumération `RopeScalingConfig` et `RopeFreqTable::build` :

| Variante (`RopeScalingConfig`) | Paramètres | Mécanisme de fréquence et de température |
| :--- | :--- | :--- |
| **`Standard`** | *(aucun)* | Référence $\omega_i = \theta^{-2i/d}$, `mscale = 1.0`. |
| **`Linear`** | `factor` | Interpolation de position (Chen et al., 2023) : $\omega_i' = \omega_i / s$. |
| **`NtkAware`** | `factor` | Mise à l'échelle statique de la base $\theta' = \theta \cdot s^{d/(d-2)}$. |
| **`DynamicNtk`** | `factor`, `orig_max_pos` | Active dynamiquement la mise à l'échelle de base NTK lorsque `active_seq_len > orig_max_pos`. |
| **`YaRN`** | `factor`, `orig_max_pos`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim` | Rampe linéaire NTK par bandes entre basses et hautes longueurs d'onde (`beta_fast = 32`, `beta_slow = 1`) plus température d'attention `yarn_get_mscale` (prend en charge YaRN standard et `mscale_all_dim` de DeepSeek-V3). |
| **`Llama3`** | `factor`, `low_freq_factor`, `high_freq_factor`, `orig_max_pos` | Interpolation lisse à trois régions par seuils de longueur d'onde utilisée par Llama-3.1/3.2/3.3. |
| **`LongRoPE`** | `short_factor`, `long_factor`, `orig_max_pos`, `factor` | Facteurs évolutifs par dimension (`short_factor` vs `long_factor`) + `mscale` (Microsoft LongRoPE / Phi-3). |

### Température YaRN & rotation arrière exacte

`yarn_get_mscale(scale, mscale)` calcule le multiplicateur de température d'attention appliqué symétriquement aux normes des requêtes et clés pivotées :

$$\mathrm{mscale}(s, m) = \begin{cases} 1.0 & \text{if } s \le 1.0 \text{ or } m = 0.0 \\ 0.1 \cdot m \cdot \ln(s) + 1.0 & \text{otherwise} \end{cases}$$

Pour toute paire rotative $(x_a, x_b)$ pivotée d'un angle $\phi = p \cdot \omega_i'$ et mise à l'échelle par $m_{\text{attn}}$, l'opérateur avant `rope_scaled_varlen_fwd` applique $m_{\text{attn}} R(\phi)$, si bien que son adjoint exact dans `rope_scaled_varlen_bwd` applique la rotation transposée $m_{\text{attn}} R(-\phi)$ — tout en préservant un passage direct de facteur `1.0` sur les dimensions non modifiées `rotary_dim..D` en RoPE partiel :

$$\begin{bmatrix} g_a \\ g_b \end{bmatrix} = m_{\text{attn}} \begin{bmatrix} \cos\phi & \sin\phi \\ -\sin\phi & \cos\phi \end{bmatrix} \begin{bmatrix} dy_a \\ dy_b \end{bmatrix}$$

- **Couverture de dispositions et formes** : prend en charge à la fois le **3D irrégulier `[T, H, D]`** (`position_ids` arbitraires par jeton pour les réinitialisations aux frontières de documents et le batching continu) et le **4D par lots `[B, H, S, D]`**, le RoPE partiel (`rotary_dim <= D`), ainsi que les deux dispositions **NeoX par moitiés** et **entrelacée pair/impair**.
- **Précision des gradients** : vérifiée sur **36 combinaisons disposition/variante/forme** par rapport aux différences finies centrées avec une erreur absolue maximale de **`5.65e-5 < 1e-4`**.
- **Chargement automatique HF dans `SynOP-Serve` externe** : `UniversalHfConfig::parse_rope_scaling()` analyse automatiquement les dictionnaires `rope_scaling` de HuggingFace `config.json` et injecte la configuration `RopeScalingConfig` active dans **`StandardDecoderLlm`**, **`MoeDecoderLlm`** et **`DeepSeekMlaLlm`**.

---

## 5. Pilier 4 : Entraînement long contexte par documents empaquetés en mémoire $O(T)$ (`32K–128K`)

### 5.1 `flash_attn_varlen_bwd` en $O(T)$ (CPU + CUDA NVRTC en 3 étapes sans condition de course)

La passe arrière d'attention standard matérialise des matrices de scores/probabilités `[T, T]` et sature la HBM à `32K–128K`. `synop_compute::flash_attn_varlen_bwd` recalcule les tuiles d'attention à la volée à partir du log-sum-exp sauvegardé (`lse`) en mémoire strictement **$O(T)$** :

- **Noyau CPU en flux** : traite chaque séquence empaquetée `[cu_q[s]..cu_q[s+1])` indépendamment, sans aucune lecture inter-documents ni aucune allocation `[T, T]`.
- **Pipeline CUDA NVRTC en 3 étapes sans condition de course** (**zéro `atomicAdd`**, **zéro allocation `[T, T]`**) :
  1. `synop_flash_attn_varlen_bwd_delta` : calcule $D_i = \sum_d dO_{i,d} \cdot O_{i,d}$ par jeton de requête et par tête.
  2. `synop_flash_attn_varlen_bwd_dq` : parallélise sur les lignes de requête `i`, en accumulant $dQ_i$ strictement dans les registres locaux au thread.
  3. `synop_flash_attn_varlen_bwd_dkv` : parallélise sur les lignes KV `j` (en réduisant sur les groupes de têtes de requête GQA sans contention), écrivant directement $dK_j, dV_j$ sans opération atomique.
- **Précision numérique vérifiée** : sur **10 combinaisons** (MHA/GQA, causal/non causal, `cu_seqlens` hétérogènes, alignement en bas à droite), l'erreur par différences finies centrées s'étend de **`5.75e-6` à `4.12e-5`**, avec une **isolation des gradients inter-documents = `0.000e0`**.

### 5.2 Autograd en mode inverse (`synop_math`)

`synop_math::Tape` expose les deux opérateurs varlen comme primitives différentiables de première classe (`OpRecord::RopeScaledVarlen`, `OpRecord::FlashAttnVarlen`) via **`Tape::rope_scaled_varlen`** et **`Tape::flash_attn_varlen`** :

- Les vérifications par différences finies de bout en bout sur l'autograd confirment **`dq = 2.87e-5`**, **`dk = 5.65e-5`** et **`dv = 1.25e-5`**.
- Le balayage inverse complet **`Tape::backward`** concorde bit à bit avec le sélectif **`Tape::grad`** sur les graphes composés `rope_scaled_varlen` → `flash_attn_varlen`.

### 5.3 Adaptation de longueur de la Couche 6 (`synop_framework::supervised::context_extension`)

La Couche 6 assemble ces primitives en un entraîneur de pré-entraînement continu `32K–128K` de bout en bout :

- **`pack_documents_for_length_adaptation`** : construit `DocumentPackedBatch` en **mémoire hôte strictement $O(T)$** (vérifié à **`max_seq_len = 32_768`** sans allouer aucun masque `[T, T]`), en réinitialisant `position_ids` à `0` à chaque frontière de document et en plaçant **`-100` (`IGNORE_INDEX`)** sur chaque cible de fin de document afin que la perte de prédiction du jeton suivant ne fuie jamais entre documents empaquetés.
- **`ContextExtensionCurriculum`** : orchestre l'extension progressive de longueur (`4K → 128K`) en combinant les augmentations ABF de `rope_theta` avec YaRN (ou n'importe laquelle des 7 variantes de `RopeScalingConfig`), le facteur `lr_scale` par étape et les budgets de pas.
- **`ContextExtensionTrainer`** : exécute une véritable étape `synop_math::Tape` (`Tape::rope_scaled_varlen` → `Tape::flash_attn_varlen` → entropie croisée masquée aux frontières → `VerifiedGrads` → `AdamW`/`Sgd`). Les tests d'entraînement réels convergent proprement de **`loss 3.6987 → 0.3051`** tout en prouvant une **perturbation des logits inter-documents de `0.00e0`** lorsque les documents empaquetés suivants sont mutés.

---

## 6. Matrice de vérification & frontière de périmètre matériel

| Composant / Sous-système | Métrique mesurée / Invariant | Statut de vérification |
| :--- | :--- | :--- |
| **`varlen_pack` + `ComposableKvCache::attend_varlen_packed_layer`** | Prefill + décodage mixtes vs séquentiel `max_abs_err < 1e-5` ; repli sûr par politique | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **Batching continu `UniversalLlmEngine` dans `SynOP-Serve` externe** | 100% de parité gloutonne sur prompts `(3, 11, 5, 17)`, arrivées en cours de vol, `AutoPrefixCache` ; `padding_tokens_saved > 0`, `mixed_prefill_decode_steps > 0` | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`rope_scaled_varlen_{fwd,bwd}` (7 variantes) & HF `parse_rope_scaling`** | Erreur max par différences finies centrées sur 36 combinaisons `5.65e-5 < 1e-4` ; chargement auto dans LLM Standard/MoE/MLA | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`flash_attn_varlen_bwd` (CPU) & `Tape::{rope_scaled_varlen, flash_attn_varlen}`** | Différences finies sur 10 combinaisons `5.75e-6 ~ 4.12e-5` ; gradient inter-doc `0.000e0` ; Autograd `dq=2.87e-5`, `dk=5.65e-5`, `dv=1.25e-5`, `backward == grad` | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`ContextExtensionTrainer` + `pack_documents_for_length_adaptation`** | Strictement $O(T)$ vérifié à `max_seq_len = 32_768` ; perte `3.6987 -> 0.3051` ; écart logits inter-doc `0.00e0` | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **Noyaux CUDA NVRTC (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`)** | Sources shader `delta`/`dq`/`dkv` en 3 étapes sans condition de course & liaisons de lancement Rust compilées sans erreur avec zéro `atomicAdd` | **Compilé & contrôlé statiquement ; exécution GPU réel en attente** |

**Documentation complémentaire** :
- [03 — Pile centrale : HAL, Calcul, Autograd, NN & Domaines](../guides/03-core-stack-compute-nn-domains.md)
- [04 — Modèles & inférence haut débit](../guides/04-models-and-serving.md)
- [Moteur natif CUTLASS 3.x (CuTe + PVT/EVT) & SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
- [Modèles en boucle & accélération DLoop](looped-models-and-dloop-acceleration.md)
