# Moteur natif CUTLASS 3.x (CuTe + PVT/EVT) & SubCubic-LLM (`arXiv:2612.40290`)

:::tldr
- **Objectif** | Fournir un moteur d'algèbre linéaire CUTLASS 3.x en Rust pur et sans crate externe (`CuteLayout` + `SwizzleAtom` + `TiledMmaAtom` + `MainloopSchedule` + arbre de visiteurs PVT/EVT composable + PTX CUDA NVRTC) propulsant la multiplication matricielle de Strassen–Winograd **SubCubic-LLM** (`arXiv:2612.40290`) à travers le calcul L1, le parallélisme de tenseurs L1.5 et le service d'inférence pur L5.
- **4 piliers algorithmiques et systèmes** | (1) Algèbre exacte de Strassen–Winograd à 8 sommes d'entrée / 7 produits / 7 sommes de sortie ($7/8 = 0.875\times$ FLOPs au niveau 1 ; $49/64 = 0.765625\times$ au niveau 2) avec permutation BF16/FP8/FP4 équilibrée contre les valeurs aberrantes (*outliers*) et préservation de la sortie en BF16 ; (2) fusion de noyaux EVT $\mathcal{K}_1 + 6\times\mathcal{K}_4$ et SwiGLU entrelacé par colonnes ; (3) entrelacement de tuiles adjacentes `SwOutputDependencyGraph` ($\le 1$ vague inactive contre 2) et `AllReduce` TP recouvert (`SubCubicCommQueue`) ; (4) `PrecomputedWeightInputSums` ($I^W$), automate fini KV↔$I^W$ à 4 états `SubCubicKvIwState`, ordre d'éviction dyadique, seuil de bascule cubique en décodage (modèle *roofline*) et amortissement des poids des modèles en boucle.
- **Frontières strictes et parité sur 7 langages** | Zéro crate Rust tiers (`ZERO_EXT`), `#![forbid(unsafe_code)]` sur L1.5/L5 et les API Rust publiques, zéro import de la Couche 6 dans `synop-serve` (`INV-5`), et parité native complète sur **7 langages hôtes** via **6 symboles FFI C99 purs** et **2 POD à disposition fixe** (`SynopSubCubicConfig` 40B, `SynopSubCubicPlanResult` 32B).
:::

---

## 1. Architecture inter-couches (`L1` → `L1.5` → `L5` → `SynOP-Serve` externe)

SynOP implémente nativement l'algèbre de disposition/épilogue CUTLASS 3.x et la pile d'exécution SubCubic-LLM à travers trois crates cœur acycliques complétés par la frontière ABI C99 pure, en maintenant les boucles de service spécifiques aux modèles strictement à l'extérieur des crates cœur conformément à `INV-5`.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (Moteur natif CUTLASS 3.x & algèbre SubCubic)"]
        CUTE["cute.rs : CuteLayout | SwizzleAtom | TiledMmaAtom | MainloopSchedule | quadrant_views_2x2"]:::teal
        EVT["evt.rs : PrologueVisitor (PVT) | EpilogueNode (EVT) | EvtPlan | evt_matmul"]:::teal
        SW["subcubic.rs : SubCubicPlan | SubCubicPermutationPlan | PrecomputedWeightInputSums | subcubic_matmul | subcubic_matmul_swiglu_fused"]:::copper
        CU["kernels/shaders/subcubic_sw.cu : Sommes d'entrée K1 | Sommes d'entrée W | Combinaison de sortie K4 + SwiGLU | GEMM tuilé EVT (PTX NVRTC)"]:::slate
        CUTE --> EVT
        EVT --> SW
        SW --> CU
    end

    subgraph L15["L1.5 synop-dist (Recouvrement calcul-communication TP)"]
        DEP["SwOutputDependencyGraph : 7 sous-produits M0..M6 vers 4 quadrants C00..C11"]:::teal
        INTL["SubCubicTileInterleaver : Entrelacement de vagues par tuiles adjacentes (vagues inactives max <= 1)"]:::teal
        COMMQ["SubCubicCommQueue & subcubic_tp_allreduce_overlapped : CommWarpDescriptor -> NcclCollectiveBackend"]:::copper
        DEP --> INTL
        INTL --> COMMQ
    end

    subgraph L5["L5 synop-serve (Cogestion KV <-> Iw en inférence pure, INV-5 zéro entraînement)"]
        FSM["SubCubicWeightKvController : Automate SubCubicKvIwState à 4 états + intégration PagedKvPool"]:::copper
        DYAD["dyadic_eviction_order : Éviction de groupes de couches par milieu BFS & restauration dyadique inverse"]:::teal
        ROOF["SubCubicRooflineParams : Point de crête Ada / H100 / B200 & seuil cubique de décodage"]:::slate
        DYAD --> FSM
        ROOF --> FSM
    end

    subgraph ABI["Interop (synop-ffi, 6 symboles C99 purs, 2 POD à disposition fixe)"]
        FFI["synop_cute_swizzle_offset | synop_evt_matmul | synop_subcubic_select_plan | synop_subcubic_matmul | synop_subcubic_matmul_swiglu_fused | synop_subcubic_dyadic_eviction_order"]:::safe
    end

    subgraph EXT["SynOP-Serve externe (Frontière unidirectionnelle INV-5)"]
        SERVE["Moteurs externes LLM / Looped / Mobius (consomment uniquement les API publiques L1/L1.5/L5)"]:::warn
    end

    SW --> DEP
    SW --> FSM
    COMMQ --> FFI
    FSM --> FFI
    FSM -.->|"API publique INV-5 uniquement"| SERVE
```

---

## 2. Moteur natif CUTLASS 3.x à trois piliers (`cute.rs`, `evt.rs`, `subcubic_sw.cu`)

Inspiré de **NVIDIA CUTLASS 3.x** (algèbre de disposition CuTe et *Epilogue Visitor Trees* de Chen et al., ASPLOS '24), SynOP remplace l'arithmétique de pas ad hoc et les post-opérations GEMM codées en dur par trois primitives orthogonales et composables dans `crates/synop-compute/src/`.

### 2.1 Algèbre de disposition CuTe, swizzle sans conflit de banques & boucle principale collective (`cute.rs`)

- **`CuteLayout`** : représente les projections tensorielles hiérarchiques sous forme de paires `(shape, stride)` dotées d'une algèbre exacte de coordonnées : `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce` (fusionne les modes contigus), `complement` (construit les dispositions orthogonales couvrant les pas), `composition` ($A \circ B$) et `logical_divide` (tuilage hiérarchique).
- **`quadrant_views_2x2` & `CuteQuadrantSlice` (`QuadrantId::{Q00, Q01, Q10, Q11}`)** : partitionnement logique zéro-copie en blocs $2\times 2$ sur toute matrice dense `[rows, cols]`, enregistrant les besoins de remplissage pour dimensions impaires (`needs_padding()`) sans copier physiquement les quadrants au préalable.
- **`SwizzleAtom(B, M, S)`** : calcule le swizzle exact par XOR binaire des banques de mémoire partagée :
  $$\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right)$$
  Imposer $S \ge B$ garantit une **involution** mathématique exacte ($\mathrm{Swizzle}(\mathrm{Swizzle}(x)) = x$) de sorte que les écritures et lectures en mémoire partagée s'annulent proprement sans stocker de tables inverses. Les préréglages intégrés couvrent `smem_bank_conflict_free_f16()` (`<3,3,3>`), `smem_bank_conflict_free_fp8()` (`<3,4,3>`) et `smem_bank_conflict_free_f32()` (`<3,2,3>`).
- **`TiledMmaAtom` & `MainloopSchedule`** : associe proprement les cibles actives `GpuArchProfile` de la Couche 0 aux atomes Tensor Core propres à chaque architecture et aux pipelines de boucle principale collective :

| Architecture cible | `TiledMmaAtom` (`tile_mnk`) | `MainloopSchedule` |
| :--- | :--- | :--- |
| **Ampere (`SM80`)** | `Sm80Mma16x8x16F16` `(16, 8, 16)` | `MultiStageCpAsync { stages }` |
| **Ada Lovelace (`SM89`)** | `Sm89Fp8Mma16x8x32` `(16, 8, 32)` | `MultiStageCpAsync { stages }` |
| **Hopper (`SM90`)** | `Sm90Wgmma64x128x16` `(64, 128, 16)` | `WarpSpecializedTmaWgmma { producer_warps, consumer_warps, comm_warps }` |
| **Blackwell DC (`SM100`)** | `Sm100Tcgen05Mma128x256` `(128, 256, 32)` | `Tcgen05Tmem { comm_warps }` |
| **Blackwell WS (`SM120`)** | `Sm120BlockScaledFp4Mma` `(16, 8, 64)` | `BlockScaledMma { comm_warps }` |
| **CPU parallèle** | `CpuAvx2Fma8x8` `(8, 8, 1)` | `CpuTiled { tile_m, tile_n, tile_k }` |

### 2.2 Arbre de visiteurs PVT / EVT composable (`evt.rs`)

`evt.rs` implémente un DAG de visiteurs validé à profondeur bornée (`MAX_EVT_DEPTH = 32`) qui fusionne le prétraitement des entrées (*Prologue Visitor Tree*) et le post-traitement de l'accumulateur (*Epilogue Visitor Tree*) en une unique passe GEMM — éliminant les allers-retours intermédiaires en HBM (`EvtPlan::eliminated_hbm_roundtrips()`) :

- **`PrologueVisitor` (PVT)** : `Identity`, `RowColPermute { row_perm, col_perm }`, `ScaleAndBias { scale, bias }`, `DequantFp8E4m3ToBf16 { scale }` et `SubCubicInputSumPrep { linear_weights: [i8; 4] }`.
- **`EpilogueNode` (EVT)** : arbre algébrique composable sur `AccumLoad`, `AuxLoad { slot }`, `RowBiasBroadcast { slot }`, `ScalarConst(f32)`, `Add`, `Sub`, `Mul`, `LinearComb { alpha, beta, left, right }`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3 { inv_scale, inner }` et `RoundBf16`.
- **`EvtPlan` & `evt_matmul`** : valide la profondeur de l'arbre, les bornes des emplacements de tenseurs auxiliaires et les invariants de parité des colonnes pour `SwiGluInterleaved` ; émet des expressions CUDA en ligne (`emit_cuda_epilogue_expr`) et s'exécute à l'identique sur CPU et sur CUDA NVRTC (`synop_evt_tiled_gemm_f32`).

### 2.3 Suite de shaders PTX CUDA NVRTC (`kernels/shaders/subcubic_sw.cu`)

Aucune liaison statique au SDK CUDA (`GATE-03`) : quatre noyaux `extern "C" __global__` compilés à l'exécution assurent l'ensemble des chemins CUDA natifs via `kernels/subcubic_cuda.rs` :
1. `synop_subcubic_k1_input_sums_f32` : lecture fusionnée des quadrants en une passe + sommes de Winograd $S_0 \dots S_3$ + permutation optionnelle ligne/K + quantification BF16/FP8/FP4.
2. `synop_subcubic_w_input_sums_f32` : précalcul en une passe des quadrants de poids + $T_0 \dots T_3$ pour `PrecomputedWeightInputSums`.
3. `synop_subcubic_k4_output_combine_evt_f32` : fusionne les 7 sommes de sortie de Winograd $U_1 \dots U_7 \to C_{00} \dots C_{11}$ avec mise en tampon SMEM par `SwizzleAtom` CuTe, ReLU/GeLU/SiLU, arrondi BF16 et `SwiGluInterleaved` au niveau des registres.
4. `synop_evt_tiled_gemm_f32` : GEMM tuilé SMEM `16×16` `Swizzle<2,2,2>` + biais/résidu/activation fusionnés + `SwiGluInterleaved` par *warp-shuffle* (`__shfl_xor_sync`) + quantification de sortie BF16/FP8.

---

## 3. Les quatre piliers de SubCubic-LLM (`arXiv:2612.40290`)

### 3.1 Pilier 1 : algèbre exacte de Strassen–Winograd & contrôle d'erreur en basse précision (`subcubic.rs`)

Un GEMM cubique standard de $A \in \mathbb{R}^{M \times K}$ et $B \in \mathbb{R}^{K \times N}$ requiert $8$ sous-multiplications de demi-taille (2 FLOPs par MAC : $2MNK$). En partitionnant $A, B, C$ en $2\times 2$ quadrants via `quadrant_views_2x2`, la **variante à 15 additions de Winograd** (Winograd 1971, s'appuyant sur Strassen 1969) calcule $C = AB$ avec **8 additions/soustractions d'entrée, 7 sous-GEMM et 7 additions/soustractions de sortie** :

$$
\begin{aligned}
S_0 &= A_{10} + A_{11}, & S_1 &= S_0 - A_{00}, & S_2 &= A_{00} - A_{10}, & S_3 &= A_{01} - S_1 \\
T_0 &= B_{01} - B_{00}, & T_1 &= B_{11} - T_0, & T_2 &= B_{11} - B_{01}, & T_3 &= B_{10} - T_1
\end{aligned}
$$

$$
\begin{aligned}
M_0 &= A_{00} B_{00}, & M_1 &= A_{01} B_{10}, & M_2 &= S_0 T_0, & M_3 &= S_1 T_1, \\
M_4 &= S_2 T_2, & M_5 &= S_3 B_{11}, & M_6 &= A_{11} T_3
\end{aligned}
$$

$$
\begin{aligned}
U_1 &= M_0 + M_3, & U_2 &= U_1 + M_4, & U_3 &= U_1 + M_2, \\
C_{00} &= M_0 + M_1, & C_{01} &= U_3 + M_5, & C_{10} &= U_2 + M_6, & C_{11} &= U_2 + M_2
\end{aligned}
$$

- **Réduction asymptotique des FLOPs** : un niveau de récursion (`SubCubicRecursion::SwLevel1`) réduit les FLOPs de multiplication-addition à un facteur $7/8 = 0.875$ (réduction théorique de 12.5 % des FLOPs) ; deux niveaux (`SubCubicRecursion::SwLevel2`, 49 sous-GEMM) ramènent les FLOPs à $(7/8)^2 = 49/64 = 0.765625$ (réduction théorique de 23.4375 % des FLOPs).
- **Permutation équilibrée contre les valeurs aberrantes (`SubCubicPermutationPlan`)** : un algorithme de Strassen–Winograd naïf se dégrade en BF16/FP8/FP4 lorsque des canaux aberrants (*outliers*) d'activation LLM tombent dans la même différence de quadrants ($S_i$ ou $T_i$), dilatant la plage dynamique et provoquant une annulation catastrophique. `SubCubicPermutationPlan::build_balanced` mesure l'énergie par ligne, par axe $K$ et par colonne ($\max |x| + \mathrm{RMS}$) et apparie symétriquement les indices à forte énergie entre quadrants opposés — préservant l'équivalence algébrique exacte $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$ tout en bornant l'erreur d'arrondi en basse précision.
- **Préservation de la sortie en BF16 (`SubCubicPrecisionMode`)** : en modes `Fp8E4m3Bf16Out` et `Fp4E2m1Bf16Out` (`preserves_bf16_output() == true`), les sommes d'entrée sont quantifiées pour maximiser le débit des sous-GEMM tandis que les 7 accumulations de sommes de sortie ($U_1 \dots U_7 \to C_{ij}$) restent en FP32 puis sont arrondies en **BF16**, évitant l'effondrement par double quantification sur l'arbre de recombinaison de Winograd.

### 3.2 Pilier 2 : fusion de noyaux $\mathcal{K}_1 + 6\times\mathcal{K}_4$ & SwiGLU entrelacé par colonnes (`subcubic.rs` + `evt.rs`)

Exécuter 8 sommes d'entrée + 7 sous-GEMM + 7 sommes de sortie sous forme de 22 noyaux distincts sature la bande passante HBM. SubCubic-LLM contracte l'ordonnancement en **`1 × K1 + 6 × K4`** au niveau SW-Level 1 (et **`8 × K1 + 48 × K4`** au niveau SW-Level 2), rapportés à l'identique par `SubCubicPlan::{k1_count, k4_count}` :
- **$\mathcal{K}_1$ (fusion des sommes d'entrée)** : noyau en une seule passe calculant $S_0 \dots S_3$ conjointement avec $A_{00}, A_{01}, A_{11}$ (tandis que $T_0 \dots T_3$ proviennent de `PrecomputedWeightInputSums` en inférence).
- **$6 \times \mathcal{K}_4$ (fusion EVT des sommes de sortie)** : fusionne directement les additions de sortie de Winograd dans l'accumulateur d'épilogue GEMM via `EpilogueNode` (`Add`/`Sub`/`LinearComb`), supprimant les réécritures intermédiaires des $M_i$.
- **SwiGLU entrelacé par colonnes (`pack_swiglu_interleaved_weights` + `subcubic_matmul_swiglu_fused`)** : compacte $W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{K \times D_{\text{ff}}}$ en une unique matrice entrelacée $W_{\text{interleaved}} \in \mathbb{R}^{K \times 2D_{\text{ff}}}$ dont les paires de colonnes adjacentes `[2j, 2j+1]` contiennent `(up_j, gate_j)`. Grâce à une permutation d'énergie préservant les paires (`build_balanced_swiglu_pairs`), un seul GEMM SubCubic calcule les deux projections et évalue $\mathrm{SiLU}(\text{gate}_j) \cdot \text{up}_j$ dans l'épilogue EVT `SwiGluInterleaved` (via *warp shuffle* `__shfl_xor_sync` sur CUDA) — sans jamais matérialiser le tenseur intermédiaire `[M, 2*D_ff]` en HBM.

### 3.3 Pilier 3 : graphe de dépendances de sortie, entrelacement de tuiles & recouvrement `AllReduce` TP (`synop-dist::subcubic_comm`)

En parallélisme de tenseurs (TP), attendre l'achèvement des 7 sous-produits $M_0 \dots M_6$ avant de démarrer `AllReduce` sérialise la communication après le calcul. `crates/synop-dist/src/subcubic_comm.rs` modélise le graphe exact de disponibilité des quadrants :

| Quadrant de sortie | Sous-produits requis (`SwOutputDependencyGraph`) | Achèvement déclencheur |
| :--- | :--- | :--- |
| **`C00`** | `{M0, M1}` | Prêt après seulement 2 sous-produits |
| **`C01`** | `{M0, M2, M3, M5}` | Prêt dès l'achèvement de `M5` |
| **`C11`** | `{M0, M2, M3, M4}` | Prêt dès l'achèvement de `M4` |
| **`C10`** | `{M0, M2, M3, M4, M6}` | Prêt dès l'achèvement de `M6` |

- **`SubCubicTileInterleaver`** : un ordonnancement naïf mono-tuile (`build_naive_schedule`) laisse jusqu'à **2 vagues de communication inactives consécutives** entre les émissions de quadrants. `build_interleaved_schedule` pipeline deux tuiles adjacentes `(t-1, t)` selon la cadence en 7 vagues `(t-1, M1)->C00, (t, M0), (t-1, M5)->C01, (t, M3), (t-1, M4)->C11, (t, M2), (t-1, M6)->C10`, garantissant `max_idle_waves_between_emits <= 1` tout en maintenant au plus 2 tuiles actives en mémoire (`TileInterleaveStats`).
- **`SubCubicCommQueue` & `subcubic_tp_allreduce_overlapped`** : place chaque quadrant nouvellement prêt dans un anneau borné `CommWarpDescriptor` et soumet de façon asynchrone des collectives `AllReduce` à la granularité du quadrant vers `NcclCollectiveBackend` (avec suivi de l'efficacité de recouvrement via `CommOverlapTelemetry`).

### 3.4 Pilier 4 : mise en cache des sommes d'entrée des poids, automate KV↔$I^W$ à 4 états, éviction dyadique & seuil de décodage (`synop-serve::exec::subcubic_kv`)

Pour des poids d'inférence figés, `PrecomputedWeightInputSums` ($I^W = \{B_{00}, B_{10}, B_{11}, T_0, T_1, T_2, T_3\}$) supprime les additions côté poids à l'exécution moyennant un surcoût fixe en HBM. Sous des charges de service dynamiques, la mémoire GPU doit être partagée de manière élastique entre les pages de cache KV ($K_t$ dans `PagedKvPool`) et les groupes de couches $I^W$ mis en cache ($T_G$ couches par groupe). `SubCubicWeightKvController` implémente un **automate fini de mémoire dynamique à 4 états** exact, avec hystérésis et conservation stricte des octets HBM (`#![forbid(unsafe_code)]`, zéro import de la Couche 6) :

```mermaid
stateDiagram-v2
    direction LR
    state "LowKtFullIw (Tout Iw en HBM GPU | Exécution SubCubic en cache GPU)" as LowKtFullIw
    state "HighKtFullIw (KV > seuil haut | Éviction d'un groupe Tg en ordre dyadique)" as HighKtFullIw
    state "LargeKtPartialIw (Iw partiel sur CPU | Flux Prefill vs bascule cubique Decode)" as LargeKtPartialIw
    state "FreeKtPartialIw (KV < seuil bas | Restauration d'Iw en ordre dyadique inverse)" as FreeKtPartialIw

    [*] --> LowKtFullIw : Init (Tout Iw résident sur GPU)
    LowKtFullIw --> HighKtFullIw : Pression KV >= high_kv_watermark_ratio
    HighKtFullIw --> LargeKtPartialIw : Éviction du groupe dyadique suivant vers RAM CPU
    LargeKtPartialIw --> LargeKtPartialIw : Croissance KV continue -> éviction du groupe dyadique suivant
    LargeKtPartialIw --> FreeKtPartialIw : Fin de requêtes & KV <= low_kv_restore_ratio
    FreeKtPartialIw --> LargeKtPartialIw : Pic KV avant restauration complète
    FreeKtPartialIw --> LowKtFullIw : Tous les groupes Iw évincés restaurés (dyadique inverse)
```

- **Ordre d'éviction dyadique (`dyadic_eviction_order`)** : plutôt que d'évincer des préfixes contigus de couches (ce qui engendre des blocages PCIe consécutifs), l'ordonnancement par points milieux de bipartition binaire en parcours BFS espace au maximum les groupes évincés sur CPU le long de la profondeur afin que les couches résidentes sur GPU recouvrent les transferts PCIe H2D. Pour `num_groups = 8` :
  $$\mathrm{dyadic\_eviction\_order}(8) = [4,\; 2,\; 6,\; 1,\; 3,\; 5,\; 7,\; 0]$$
  La restauration s'effectue dans l'ordre **dyadique inverse** exact lorsque la pression KV retombe sous `low_kv_restore_ratio`.
- **Seuil de bascule cubique en décodage fondé sur le modèle roofline (`SubCubicRooflineParams`)** : les profils matériels intégrés (`rtx_a6000_ada()`, `h100_pcie_gen5()`, `blackwell_b200()`) comparent la latence de transfert PCIe par couche $T_{\text{stream}}(I^W)$ à la latence de calcul Strassen–Winograd $T_{\text{compute}}(\text{S-W})$. Pendant la phase de **Prefill** limitée par le calcul, $T_{\text{stream}} \le T_{\text{compute}}$ sélectionne `SubCubicExecutionChoice::SubCubicCpuStreamed` ; pendant la phase de **Decode** sensible à la latence, dès que $T_{\text{stream}}(I^W) > T_{\text{compute}}(\text{S-W})$ ou `min(m, n, k) < min_subcubic_dim`, le contrôleur retourne immédiatement `SubCubicExecutionChoice::CubicFallback { reason: StreamExceedsComputeDecodeCutoff | BelowDimensionThreshold }`.
- **Synergie avec les modèles en boucle & `Intern-S2-Mobius`** : dans les architectures en boucle à poids partagés (`LoopedTransformerBlock`, `SharedMemoryFfnPool`, moteurs externes `Dory 2.0` / `Intern-S2-Mobius`), le même tenseur `PrecomputedWeightInputSums` est réutilisé sur l'ensemble des $K$ itérations récurrentes, amortissant l'empreinte HBM de $I^W$ par un facteur $1/K$ et se combinant naturellement avec l'épinglage de persistance L2 CUDA de la Couche 0 (`StreamL2PinGuard`) et `RecurrentKvCacheMode::LastLoop` en Couche 5.

---

## 4. Surface d'API native sur 7 langages (`6` symboles C99 purs + `2` POD à disposition fixe)

Chaque langage hôte se lie exactement au même cœur Rust (zéro duplication mathématique, zéro NumPy, zéro paquet d'exécution externe) et verrouille la taille des deux nouveaux POD à disposition fixe : `SynopSubCubicConfig` (**40 octets**, `align(8)`) et `SynopSubCubicPlanResult` (**32 octets**, `align(8)`).

| Capacité | ABI C99 (`libsynop_ffi`) | Rust (`synop_compute` / `synop_serve`) | Python (`synop`, 0 NumPy) | TypeScript (`@synop-rs/synop`) | C++20 (`synop::*`) | C# / .NET 8 / Unity | Java 23 Panama FFM | Go 1.22+ (`go/synop`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Swizzle CuTe** | `synop_cute_swizzle_offset` | `SwizzleAtom::apply` | `compute.cute_swizzle_offset` | `compute.cuteSwizzleOffset` | `compute::cute_swizzle_offset` | `Compute.CuteSwizzleOffset` | `Compute.cuteSwizzleOffset` | `synop.CuteSwizzleOffset` |
| **GEMM EVT composable** | `synop_evt_matmul` | `evt_matmul` | `compute.evt_matmul` | `compute.evtMatmul` | `compute::evt_matmul` | `Compute.EvtMatmul` | `Compute.evtMatmul` | `synop.EvtMatmul` |
| **Sélection de plan SubCubic** | `synop_subcubic_select_plan` | `SubCubicPlan::select` | `compute.subcubic_select_plan` | `compute.subcubicSelectPlan` | `compute::subcubic_select_plan` | `Compute.SubCubicSelectPlan` | `Compute.subCubicSelectPlan` | `synop.SubCubicSelectPlan` |
| **GEMM S–W SubCubic** | `synop_subcubic_matmul` | `subcubic_matmul` | `compute.subcubic_matmul` | `compute.subcubicMatmul` | `compute::subcubic_matmul` | `Compute.SubCubicMatmul` | `Compute.subCubicMatmul` | `synop.SubCubicMatmul` |
| **SwiGLU S–W fusionné** | `synop_subcubic_matmul_swiglu_fused` | `subcubic_matmul_swiglu_fused` | `compute.subcubic_matmul_swiglu_fused` | `compute.subcubicMatmulSwigluFused` | `compute::subcubic_matmul_swiglu_fused` | `Compute.SubCubicMatmulSwiGluFused` | `Compute.subCubicMatmulSwiGluFused` | `synop.SubCubicMatmulSwigluFused` |
| **Ordre d'éviction dyadique** | `synop_subcubic_dyadic_eviction_order` | `dyadic_eviction_order` | `serve.subcubic_dyadic_eviction_order` | `serve.subcubicDyadicEvictionOrder` | `serve::subcubic_dyadic_eviction_order` | `Serve.SubCubicDyadicEvictionOrder` | `Serve.subCubicDyadicEvictionOrder` | `synop.SubCubicDyadicEvictionOrder` |

### Exemple Python exécutable sans NumPy

Consultez [`examples/python/cutlass_evt_subcubic_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/cutlass_evt_subcubic_quickstart.py) pour un script exécutable de bout en bout qui bloque `numpy` (`sys.modules["numpy"] = None`) et vérifie l'involution CuTe, la multiplication matricielle EVT fusionnée biais+résidu+SiLU, la parité plan/exécution SW-Level 1 & SW-Level 2, la permutation équilibrée contre les valeurs aberrantes en BF16/FP8, SwiGLU fusionné entrelacé par colonnes et `dyadic_eviction_order(8)` / `(16)`.

---

## 5. Références de recherche vérifiées & liens croisés

1. **Volker Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
2. **Shmuel Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
3. **Zhaodong Chen, Andrew Kerr, Richard Cai, Jack Kosaian, Haicheng Wu, Yufei Ding & Yuan Xie (2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` & **NVIDIA CUTLASS 3.x CuTe Architecture Documentation**.
4. **Abhinav Jangda (2026)**, **SubCuber** : *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
5. **Abhinav Jangda (2026)**, **SubCubic-LLM** : *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**Documentation complémentaire** :
- [Articles Vol. 6 : Calcul numérique cœur, quantification, CUTLASS 3.x CuTe/EVT & SubCubic-LLM](papers-numerics-quant-distributed-and-domains.md)
- [Encyclopédie articles de recherche → objets — Catalogue principal](papers-research-catalog.md)
- [Modèles en boucle & accélération DLoop](looped-models-and-dloop-acceleration.md)
- [Diagrammes d'architecture UML formels (Composants 26 · Objets 73 · Séquences 71 · Classes 219)](../architecture/README.md)
