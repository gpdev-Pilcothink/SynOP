# MegaMoE : MoE fusionné persistant, quantification par blocs FP8/NVFP4 et chevauchement calcul-communication EP

:::tldr
- **Objectif** | Éliminer les allers-retours HBM intermédiaires dans les couches FFN Mixture-of-Experts et masquer la latence All-to-All du parallélisme d'experts (EP) à travers le calcul L1, l'EP distribué L1.5, l'autograd L2/L3 et le serveur externe `SynOP-Serve`.
- **4 piliers fondamentaux** | (1) **MoE fusionné persistant L1 et quantification par blocs** (`synop-compute::megamoe` : `megamoe_fused_{fwd,bwd}`, `MegaMoePersistentPlan` économisant `9,984 B` de HBM sur le test de référence avec `max_abs_err = 7.451e-9`, `MXFP8 W8A8` `3.556x` et `NVFP4 W4A4` `5.333x`, plus le mégakernel CUDA NVRTC `megamoe.cu`) ; (2) **Chevauchement EP en 3 étapes L1.5** (`synop-dist::megamoe_ep` : `EpSymmetricBuffer`, `MegaMoeEpOverlapScheduler` avec accélération par vagues de `2.250x` / taux de chevauchement `0.750`, `megamoe_ep_overlapped_all_ranks` `EP=2/4` vs `EP=1` `max_abs_err = 1.863e-9`) ; (3) **Autograd en mode inverse** (`synop-math` `Tape::megamoe_fused` / `OpRecord::MegaMoeFused`, `Tape::backward == Tape::grad`) ; (4) **Intégration externe `SynOP-Serve` `MoeDecoderLlm` (`INV-5`)** (`set_megamoe_fused`, `F32` `max_err = 1.79e-7`, `MXFP8` `cos_sim = 0.999993`).
- **Portée de la vérification** | Tous les chemins CPU, les vérifications par différences finies centrées, la parité `EP=2/4` et les tests d'intégration `SynOP-Serve` sont vérifiés sous `CUDA_VISIBLE_DEVICES=`. L'exécution réelle sur GPU du mégakernel NVRTC et les benchmarks matériels NVSHMEM multi-GPU restent en attente de disponibilité GPU.
:::

---

## 1. Architecture inter-couches (`L1` → `L1.5` → `L2` → `SynOP-Serve` externe)

SynOP maintient les noyaux MoE fondamentaux strictement indépendants des modèles (`INV-5`, zéro crate Rust tierce, `#![forbid(unsafe_code)]` dans `synop-dist::megamoe_ep`) tout en fusionnant `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU → Down Grouped GEMM → Weighted Combine` (+ expert partagé optionnel) pour l'entraînement mono-rang, le parallélisme d'experts multi-rangs et le serving LLM en production.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute::megamoe (MoE fusionné persistant &amp; Quant. par blocs)"]
        PLAN["MegaMoePersistentPlan : Liste de travail CTA MegaMoeTileWorkItem &amp; Économie HBM exacte"]:::teal
        QUANT["MegaMoeQuantMode : F32 | MXFP8 W8A8 (bs=32, 3.556x) | NVFP4 W4A4 (bs=16, 5.333x)"]:::teal
        FWD["megamoe_fused_fwd / megamoe_fused_bwd (Scratch O(I)) + CUDA NVRTC megamoe.cu"]:::copper
        PLAN --> FWD
        QUANT --> FWD
    end

    subgraph L15["L1.5 synop-dist::megamoe_ep (Chevauchement calcul-comm EP en 3 étapes)"]
        SYM["EpSymmetricBuffer : Tampon circulaire de blocs style NVSHMEM + Compression réseau MXFP8"]:::slate
        SCHED["MegaMoeEpOverlapScheduler : Dispatch(w) | Compute(w-1) | Combine(w-2) (Accélération 2.250x)"]:::copper
        ALL["megamoe_ep_overlapped_all_ranks : Exécution partitionnée EP=2/4 (max_abs_err = 1.863e-9 vs EP=1)"]:::teal
        SYM --> ALL
        SCHED --> ALL
    end

    subgraph L2["L2 synop-math (Autograd en mode inverse)"]
        TAPE["Tape::megamoe_fused (OpRecord::MegaMoeFused) -> VJP via megamoe_fused_bwd"]:::teal
    end

    subgraph EXT["SynOP-Serve externe (Frontière unidirectionnelle INV-5)"]
        MOE["MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode) | false par défaut préserve les replis"]:::warn
    end

    FWD --> ALL
    FWD --> TAPE
    FWD -.->|"API publique INV-5 uniquement"| MOE
```

:::cards
@card [L1 MOE FUSIONNÉ] Fusion persistante en une passe
`synop_compute::megamoe` regroupe la permutation, le GEMM groupé Gate/Up, SwiGLU, le GEMM groupé Down et la combinaison pondérée dans `megamoe_fused_fwd` + `megamoe_fused_bwd`, économisant `9,984 B` de HBM sur les formes de référence avec une parité de `7.451e-9` par rapport au chemin non fusionné.

@card [QUANT. PAR BLOCS] GEMM groupé `MXFP8` & `NVFP4`
`MegaMoeQuantizedWeights` et `quantize_dequantize_block_scaled` compactent les poids et les activations en `MXFP8 (W8A8, block_size=32, 3.556x, rel_l2=0.01027)` et `NVFP4 (W4A4, block_size=16, 5.333x, rel_l2=0.03604)`.

@card [L1.5 CHEVAUCHEMENT EP] Pipeline logiciel en 3 étapes
`EpSymmetricBuffer` + `MegaMoeEpOverlapScheduler` font se chevaucher `Dispatch(w)`, `Compute(w-1)` et `Combine(w-2)` (`8` vagues vs `18` séquentielles = accélération `2.250x`, taux de chevauchement `0.750`) avec compression réseau `MXFP8` (`3,680 B` économisés).

@card [AUTOGRAD + SERVING] VJP `Tape` & `MoeDecoderLlm`
`Tape::megamoe_fused` câble un VJP exact en mode inverse (`Tape::backward == Tape::grad`), tandis que `SynOP-Serve` externe expose `MoeDecoderLlm::set_megamoe_fused` (`F32` `1.79e-7`, `MXFP8` `cos_sim = 0.999993`) sans rompre les chemins de repli.
:::

:::compare
@col a MoE multi-lancements non fusionné & EP synchrone
- Lance des noyaux distincts pour la permutation des tokens, le GEMM Gate/Up, SwiGLU, le GEMM Down et la dépermutation/combinaison.
- Matérialise les tenseurs intermédiaires F32 `[M, H]`, `[M, 2*I]`, `[M, I]` et `[M, H]` en HBM (écriture + lecture par étape), saturant la bande passante mémoire.
- Exécute le parallélisme d'experts `All-to-All Dispatch → Experts locaux → All-to-All Combine` de manière séquentielle (`3 * C` vagues pour `C` blocs), bloquant le calcul sur la latence réseau.
- Transfère des vecteurs cachés de tokens FP32 complets non compressés sur les liaisons inter-rangs.

@col b SynOP MegaMoE : fusion persistante & chevauchement EP en 3 étapes
- **Zéro HBM intermédiaire** : Le plan de tuiles CTA persistant (`MegaMoePersistentPlan`) conserve les résultats intermédiaires Gate/Up/SwiGLU/Down dans les registres ou la mémoire partagée (`hbm_bytes_saved_vs_unfused = 2 * 4 * M * (2H + 3I)`).
- **Basse précision à mise à l'échelle par blocs** : Prend en charge `MXFP8 W8A8` (`3.556x`) et `NVFP4 W4A4` (`5.333x`) à la fois pour les poids/activations et pour les charges utiles réseau du dispatch EP.
- **Pipelining EP en 3 étapes** : Fait se chevaucher `Dispatch(w)`, `Compute(w-1)` et `Combine(w-2)` en `C + 2` vagues (accélération `2.250x` pour `6` blocs).
- **Différentiable et conforme à `INV-5`** : Passe arrière fusionnée exacte à mémoire auxiliaire $O(I)$ reliée à `synop-math::Tape`, plus option activable `MoeDecoderLlm::set_megamoe_fused` dans `SynOP-Serve` externe.
:::

---

## 2. Pilier 1 : MoE fusionné persistant couche 1 et quantification par blocs (`synop_compute::megamoe`)

### 2.1 Planificateur de tuiles CTA persistant et élimination exacte du trafic HBM

Une couche FFN MoE non fusionnée avec $M = T \cdot K$ affectations token-expert routées, une dimension cachée $H$ et une dimension intermédiaire $I$ écrit puis relit quatre tenseurs FP32 globaux (`permuted_x [M, H]`, `gate_up [M, 2I]`, `swiglu [M, I]`, `expert_out [M, H]`). `MegaMoePersistentPlan::build(topk_ids, &cfg)` partitionne les tokens routés par expert en tuiles `MegaMoeTileWorkItem` (`expert_id`, `token_start`, `token_len`, `cta_slot`) sur `persistent_cta_count` emplacements et calcule le volume exact de trafic HBM éliminé :

$$\text{hbm\_bytes\_saved\_vs\_unfused} = 2 \times 4 \times M \times (2H + 3I)$$

- **`megamoe_fused_fwd`** : Exécute `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU (silu(gate) * up) → Down Grouped GEMM → Weighted Combine` (plus un expert partagé toujours actif optionnel `(shared_w_gate_up, shared_w_down)` avec porte sigmoïde optionnelle via `MegaMoeConfig::shared_gate_sigmoid`) et renvoie `MegaMoeFwdOutput { out, plan }`.
- **Parité fusionnée vérifiée** : Sur la charge de validation de référence, `megamoe_fused_fwd` élimine **`hbm_bytes_saved_vs_unfused = 9,984 B`** tout en correspondant au chemin de référence non fusionné à **`max_abs_err = 7.451e-9`** près.

### 2.2 Quantification par blocs `MXFP8 (W8A8)` & `NVFP4 (W4A4)`

`MegaMoeQuantMode`, `quantize_dequantize_block_scaled` et `MegaMoeQuantizedWeights` implémentent la mise à l'échelle par micro-blocs à la fois pour les poids (`w_gate_up`, `w_down`) et les activations routées :

| `MegaMoeQuantMode` | Format et table de codage | `block_size` par défaut | Compression mesurée vs FP32 | Erreur `rel_l2` mesurée |
| :--- | :--- | :---: | :---: | :---: |
| **`F32`** | Poids et activations complets IEEE 754 `F32` | — | `1.000x` | `0.0` (référence) |
| **`Mxfp8W8A8`** | OCP FP8 `E4M3FN` (`MXFP8_E4M3FN_MAX = 448.0`) + facteur d'échelle FP32 par bloc | `32` | **`3.556x`** | **`0.01027`** |
| **`Nvfp4W4A4`** | NVIDIA `NVFP4 E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, 2 élém./octet) + facteur d'échelle FP32 par bloc | `16` | **`5.333x`** | **`0.03604`** |

### 2.3 Passe arrière fusionnée analytique exacte & mégakernel CUDA NVRTC

- **`megamoe_fused_bwd`** : Recalcule à la volée les états cachés `(gate, up, swiglu)` par affectation dans une mémoire auxiliaire strictement **$O(I)$** (zéro matérialisation globale `[M, 2*I]` ou `[M, I]`) et accumule les gradients analytiques exacts `MegaMoeBwdOutput { dx, d_topk_weights, dw_gate_up, dw_down }` en précision `f64`. La vérification par différences finies centrées confirme :
  - **`dx = 2.579e-7`** · **`d_topk_weights = 1.393e-7`** · **`dw_gate_up = 2.551e-7`** · **`dw_down = 1.581e-7`**.
- **Mégakernel persistant CUDA NVRTC (`crates/synop-compute/src/kernels/shaders/megamoe.cu`)** :
  - `synop_megamoe_persistent_fwd_f32` : Grille persistante en un seul lancement exécutant `Gate/Up → SwiGLU → Down → Weighted Combine` par élément de travail de tuile CTA.
  - `synop_megamoe_shared_expert_add_f32` : Fusionne directement la branche résiduelle optionnelle de l'expert partagé toujours actif dans le tenseur de sortie.

---

## 3. Pilier 2 : Chevauchement calcul-communication EP couche 1.5 (`synop_dist::megamoe_ep`)

`synop-dist::megamoe_ep` (`#![forbid(unsafe_code)]`) étend MegaMoE fusionné persistant sur `ep_world_size` (`1..=64`) rangs en parallélisme d'experts, chacun détenant `E_local = num_experts / ep_world_size` experts partitionnés (`[E_local, 2*I, H]` et `[E_local, H, I]`) :

- **`EpSymmetricBuffer` de style NVSHMEM** : Modélise `ep_world_size` emplacements pairs symétriques par bloc en vol (`max_inflight_chunks`, par défaut `3`), suit l'arrivée des pairs via `ready_mask` (masque de bits `u64`) et comptabilise `dispatched_bytes`, `combined_bytes` et `wire_bytes_saved_by_quant` à travers les transferts `EpDispatchedToken` et `EpCombinedToken`.
- **Ordonnanceur de chevauchement en pipeline 3 étapes (`MegaMoeEpOverlapScheduler`)** : Découpe les tokens en micro-blocs de taille `chunk_tokens` et planifie des vagues concurrentes (`EpOverlapOp`) de `EpOverlapStage::{DispatchChunk, ComputeExpertChunk, CombineChunk}` :
  - En régime permanent, la vague $w$ exécute simultanément **`Dispatch(w)`**, **`Compute(w - 1)`** et **`Combine(w - 2)`**.
  - Pour $C$ blocs avec une profondeur d'anneau $\ge 3$, le nombre total de vagues passe de $3C$ vagues séquentielles à $C + 2$ vagues chevauchées. Sur la charge de référence à 6 blocs : **`8` vagues chevauchées contre `18` vagues séquentielles** → **`wave_speedup_ratio = 2.250x`** et **`compute_comm_overlap_ratio = 0.750`**.
- **Parité multi-rangs et compression réseau (`megamoe_ep_overlapped_all_ranks`)** :
  - L'exécution partitionnée `EP=2` et `EP=4` correspond à `megamoe_fused_fwd` mono-rang (`EP=1`) à **`max_abs_err = 1.863e-9`** près.
  - L'activation de `MegaMoeQuantMode::Mxfp8W8A8` compresse sur le réseau les vecteurs de tokens distribués avant le transfert dans le tampon symétrique, enregistrant **`wire_bytes_saved_by_quant = 3,680 B`** avec un **`rel_l2 = 0.0124`** de bout en bout.

:::tabs group=megamoe-api
@tab [rs-core] Rust (`synop_compute` + `synop_dist` + `synop_math::Tape`)
```rust
use synop_compute::{megamoe_fused_fwd, MegaMoeConfig, MegaMoeQuantMode};
use synop_dist::{megamoe_ep_overlapped_all_ranks, MegaMoeEpConfig, MegaMoeEpOverlapScheduler};
use synop_math::Tape;

// 1. MoE fusionné persistant L1 avec quantification par blocs MXFP8 W8A8
let mut cfg = MegaMoeConfig::new(8, 2, 128, 256);
cfg.quant_mode = MegaMoeQuantMode::mxfp8_default();
let fwd = megamoe_fused_fwd(&ctx, &x, &topk_ids, &topk_weights, &w_gu, &w_dn, None, None, &cfg)?;
assert!(fwd.plan.hbm_bytes_saved_vs_unfused > 0);

// 2. Chevauchement EP en 3 étapes L1.5 (6 blocs -> 8 vagues vs 18 séquentielles, accélération 2.250x)
let ep_cfg = MegaMoeEpConfig::new(4, 8, 2, 128, 256, 4);
let sched = MegaMoeEpOverlapScheduler::build_schedule(24, &ep_cfg)?;
assert_eq!((sched.telemetry.total_waves, sched.telemetry.naive_sequential_waves), (8, 18));
let ep_out = megamoe_ep_overlapped_all_ranks(&ctx, &xs, &ids, &ws, &w_gus, &w_dns, &ep_cfg)?;

// 3. Autograd en mode inverse L2 via Tape::megamoe_fused
let y = tape.megamoe_fused(&tx, &topk_ids, &ttw, &tw_gu, &tw_dn, &MegaMoeConfig::new(8, 2, 128, 256))?;
let _ = (ep_out.wire_bytes_saved_by_quant, y.id);
```

@tab [rs-serve] Rust (`SynOP-Serve` externe `MoeDecoderLlm`)
```rust
use synop_compute::MegaMoeQuantMode;

// false par défaut : préserve les chemins de repli non fusionnés et quantifiés existants
assert!(!moe_model.is_megamoe_fused());

// Activer le MoE fusionné persistant F32 (max_err = 1.79e-7 vs non fusionné)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::F32);
let logits_f32 = moe_model.forward(&tokens, &mut kv_cache)?;

// Basculer vers le MoE fusionné à mise à l'échelle par blocs MXFP8 W8A8 (cos_sim = 0.999993 vs F32)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::mxfp8_default());
let logits_mxfp8 = moe_model.forward(&tokens, &mut kv_cache)?;
```
:::

---

## 4. Pilier 3 : Autograd en mode inverse (`synop_math::Tape::megamoe_fused`)

`synop-math` expose MegaMoE fusionné persistant comme opérateur différentiable de première classe sur `Tape` :

- **`Tape::megamoe_fused(&x, &topk_ids, &topk_weights, &w_gate_up, &w_down, &cfg)`** : Exécute `synop_compute::megamoe_fused_fwd` lors de l'enregistrement de la passe avant et empile **`OpRecord::MegaMoeFused`** sur le ruban dès qu'une entrée différentiable (`x`, `topk_weights`, `w_gate_up` ou `w_down`) requiert des gradients.
- **VJP exact en mode inverse** : Lors de la rétropropagation, `OpRecord::MegaMoeFused` délègue directement à `synop_compute::megamoe_fused_bwd`, évitant tout gonflement du ruban d'activations `[M, 2*I]` / `[M, I]` tout en propageant les gradients vers les quatre feuilles différentiables.
- **Précision numérique vérifiée** :
  - Les vérifications par différences finies centrées sur l'ensemble du graphe `Tape` confirment : **`dx = 5.42e-6`**, **`d_topk_weights = 7.91e-6`**, **`dw_gate_up = 5.10e-6`** et **`dw_down = 2.43e-6`** (tous `< 1e-4`).
  - Le balayage inverse complet **`Tape::backward`** correspond bit à bit au calcul sélectif **`Tape::grad`** sur les quatre tenseurs de gradients.

---

## 5. Pilier 4 : Intégration externe `SynOP-Serve` `MoeDecoderLlm` (`INV-5`)

Dans le respect de `INV-5` (maintenir les boucles de serving spécifiques aux modèles hors du cœur `SynOP/crates/`), le module externe **`SynOP-Serve`** intègre `synop_compute::megamoe_fused_fwd` dans **`MoeDecoderLlm`** :

- **Bascule d'exécution activable à la demande** : `MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode)` (associé à `is_megamoe_fused()` et `megamoe_quant_mode()`) active le MoE fusionné persistant en une passe pour les couches dotées de poids d'experts SwiGLU denses en F32.
- **Zéro régression sur les chemins existants** : L'indicateur vaut **`false`** par défaut, préservant les chemins de repli MoE denses non fusionnés et d'experts quantifiés dès qu'il est désactivé ou qu'une couche utilise un stockage d'experts non F32 / quantifié.
- **Parité de serving vérifiée** :
  - **`MegaMoeQuantMode::F32`** : Les logits de bout en bout de `MoeDecoderLlm` correspondent au chemin MoE non fusionné à **`max_err = 1.79e-7`** près.
  - **`MegaMoeQuantMode::Mxfp8W8A8 { block_size: 32 }`** : Les logits de bout en bout de `MoeDecoderLlm` atteignent **`cos_sim = 0.999993`** par rapport à la référence FP32.

---

## 6. Matrice de vérification et périmètre matériel

| Composant / Sous-système | Métrique / Invariant mesuré | Statut de vérification |
| :--- | :--- | :--- |
| **L1 `megamoe_fused_fwd` & `MegaMoePersistentPlan`** | `hbm_bytes_saved_vs_unfused = 9,984 B` ; `max_abs_err = 7.451e-9` vs non fusionné | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 Quantification par blocs `MXFP8` & `NVFP4`** | `MXFP8 (bs=32)` : `3.556x`, `rel_l2 = 0.01027` ; `NVFP4 (bs=16)` : `5.333x`, `rel_l2 = 0.03604` | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 Gradients analytiques `megamoe_fused_bwd`** | Différences finies centrées : `dx = 2.579e-7`, `d_topk_weights = 1.393e-7`, `dw_gate_up = 2.551e-7`, `dw_down = 1.581e-7` | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1.5 `MegaMoeEpOverlapScheduler` & `megamoe_ep_overlapped_all_ranks`** | 6 blocs → `8` vs `18` vagues (`2.250x`, chevauchement `0.750`) ; `EP=2/4` vs `EP=1` `max_abs_err = 1.863e-9` ; économie réseau `MXFP8` `3,680 B` (`rel_l2 = 0.0124`) | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L2 `synop-math` `Tape::megamoe_fused` (`OpRecord::MegaMoeFused`)** | Différences finies centrées : `dx = 5.42e-6`, `d_topk_weights = 7.91e-6`, `dw_gate_up = 5.10e-6`, `dw_down = 2.43e-6` ; `Tape::backward == Tape::grad` | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`SynOP-Serve` externe `MoeDecoderLlm::set_megamoe_fused`** | `false` par défaut préserve les replis ; `F32` `max_err = 1.79e-7` ; `MXFP8 W8A8` `cos_sim = 0.999993` | **Vérifié (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **CUDA NVRTC `megamoe.cu` & matériel NVSHMEM multi-GPU** | `synop_megamoe_persistent_fwd_f32` & `synop_megamoe_shared_expert_add_f32` compilés statiquement | **Benchmarks GPU NVRTC en direct & NVSHMEM multi-GPU en attente de disponibilité GPU** |

:::note Portée de la vérification
Tous les chemins d'exécution CPU, les vérifications de gradients analytiques par différences finies, les tests de parité multi-rangs `EP=2/4`, les vérifications d'autograd `Tape::megamoe_fused` et les tests d'intégration externes `SynOP-Serve` `MoeDecoderLlm` sont vérifiés sous `CUDA_VISIBLE_DEVICES=`. L'exécution réelle sur GPU du mégakernel persistant NVRTC (`crates/synop-compute/src/kernels/shaders/megamoe.cu`) et les benchmarks matériels NVSHMEM multi-GPU restent en attente de disponibilité GPU.
:::

**Documentation complémentaire** :
- [03 — Pile centrale : HAL, Calcul, Autograd, NN et Domaines](../guides/03-core-stack-compute-nn-domains.md)
- [04 — Modèles et Serving haute performance](../guides/04-models-and-serving.md)
- [Batching continu, empaquetage Varlen sans remplissage et adaptation YaRN](continuous-batching-varlen-and-yarn-adaptation.md)
- [Moteur natif CUTLASS 3.x (CuTe + PVT/EVT) et SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
