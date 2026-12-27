# Native CUTLASS-3.x-Engine (CuTe + PVT/EVT) & SubCubic-LLM (`arXiv:2612.40290`)

:::tldr
- **Ziel** | Bereitstellung einer reinen Rust-Engine für lineare Algebra nach CUTLASS 3.x ohne externe Crates (`CuteLayout` + `SwizzleAtom` + `TiledMmaAtom` + `MainloopSchedule` + komponierbarer PVT/EVT-Visitor-Baum + NVRTC-CUDA-PTX), die **SubCubic-LLM** (`arXiv:2612.40290`) Strassen–Winograd-Matrixmultiplikation über L1-Compute, L1.5-Tensor-Parallelism und reines L5-Inferenz-Serving hinweg antreibt.
- **4 algorithmische & systemische Säulen** | (1) Exakte 8-Eingangs- / 7-Produkt- / 7-Ausgangs-Strassen–Winograd-Algebra ($7/8 = 0.875\times$ FLOPs auf Stufe 1; $49/64 = 0.765625\times$ auf Stufe 2) mit ausreißerbalancierter BF16/FP8/FP4-Permutation und BF16-Ausgabeerhaltung; (2) $\mathcal{K}_1 + 6\times\mathcal{K}_4$-EVT-Kernel-Fusion und spaltenverschachteltes SwiGLU; (3) `SwOutputDependencyGraph`-Verschachtelung benachbarter Kacheln ($\le 1$ Leerlaufwelle vs. 2) und überlapptes TP-`AllReduce` (`SubCubicCommQueue`); (4) `PrecomputedWeightInputSums` ($I^W$), 4-Zustands-`SubCubicKvIwState`-KV↔$I^W$-FSM, dyadische Verdrängungsreihenfolge, Roofline-Decode-Cubic-Cut-Off und Gewichtsamortisierung bei Looped-Modellen.
- **Strikte Grenzen & 7-Sprachen-Parität** | Null Rust-Crates von Drittanbietern (`ZERO_EXT`), `#![forbid(unsafe_code)]` in L1.5/L5/öffentlichen Rust-APIs, null Schicht-6-Importe in `synop-serve` (`INV-5`) sowie volle native Parität über **7 Host-Sprachen** hinweg mittels **6 reiner C99-FFI-Symbole** und **2 Fixed-Layout-PODs** (`SynopSubCubicConfig` 40B, `SynopSubCubicPlanResult` 32B).
:::

---

## 1. Schichtenübergreifende Architektur (`L1` → `L1.5` → `L5` → Externes `SynOP-Serve`)

SynOP implementiert die CUTLASS-3.x-Layout-/Epilog-Algebra und den SubCubic-LLM-Ausführungsstack nativ über drei azyklische Kern-Crates sowie die reine C99-ABI-Grenze hinweg und hält modellspezifische Serving-Schleifen gemäß `INV-5` strikt außerhalb der Kern-Crates.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (Native CUTLASS-3.x-Engine & SubCubic-Algebra)"]
        CUTE["cute.rs: CuteLayout | SwizzleAtom | TiledMmaAtom | MainloopSchedule | quadrant_views_2x2"]:::teal
        EVT["evt.rs: PrologueVisitor (PVT) | EpilogueNode (EVT) | EvtPlan | evt_matmul"]:::teal
        SW["subcubic.rs: SubCubicPlan | SubCubicPermutationPlan | PrecomputedWeightInputSums | subcubic_matmul | subcubic_matmul_swiglu_fused"]:::copper
        CU["kernels/shaders/subcubic_sw.cu: K1-Eingangssummen | W-Eingangssummen | K4-Ausgangskombination + SwiGLU | EVT-Tiled-GEMM (NVRTC PTX)"]:::slate
        CUTE --> EVT
        EVT --> SW
        SW --> CU
    end

    subgraph L15["L1.5 synop-dist (TP-Kommunikations-/Rechenüberlappung)"]
        DEP["SwOutputDependencyGraph: 7 Teilprodukte M0..M6 auf 4 Quadranten C00..C11"]:::teal
        INTL["SubCubicTileInterleaver: Wellenverschachtelung benachbarter Kacheln (max. Leerlaufwellen <= 1)"]:::teal
        COMMQ["SubCubicCommQueue & subcubic_tp_allreduce_overlapped: CommWarpDescriptor -> NcclCollectiveBackend"]:::copper
        DEP --> INTL
        INTL --> COMMQ
    end

    subgraph L5["L5 synop-serve (Reine Inferenz-KV <-> Iw-Ko-Verwaltung, INV-5 Null Training)"]
        FSM["SubCubicWeightKvController: 4-Zustands-SubCubicKvIwState-FSM + PagedKvPool-Integration"]:::copper
        DYAD["dyadic_eviction_order: BFS-Mittelpunkt-Schichtgruppen-Verdrängung & invers-dyadische Wiederherstellung"]:::teal
        ROOF["SubCubicRooflineParams: Ada / H100 / B200 Ridge Point & Decode Cubic Cut-Off"]:::slate
        DYAD --> FSM
        ROOF --> FSM
    end

    subgraph ABI["Interop (synop-ffi, 6 reine C99-Symbole, 2 Fixed-Layout-PODs)"]
        FFI["synop_cute_swizzle_offset | synop_evt_matmul | synop_subcubic_select_plan | synop_subcubic_matmul | synop_subcubic_matmul_swiglu_fused | synop_subcubic_dyadic_eviction_order"]:::safe
    end

    subgraph EXT["Externes SynOP-Serve (Einseitige INV-5-Grenze)"]
        SERVE["Externe LLM- / Looped- / Mobius-Engines (nutzen nur öffentliche L1/L1.5/L5-APIs)"]:::warn
    end

    SW --> DEP
    SW --> FSM
    COMMQ --> FFI
    FSM --> FFI
    FSM -.->|"Nur öffentliche INV-5-API"| SERVE
```

---

## 2. Native CUTLASS-3.x-Drei-Säulen-Engine (`cute.rs`, `evt.rs`, `subcubic_sw.cu`)

Inspiriert von **NVIDIA CUTLASS 3.x** (CuTe-Layout-Algebra sowie Chen et al., ASPLOS '24 Epilogue Visitor Trees) ersetzt SynOP Ad-hoc-Stride-Arithmetik und fest kodierte GEMM-Nachoperationen durch drei orthogonale, komponierbare Primitive in `crates/synop-compute/src/`.

### 2.1 CuTe-Layout-Algebra, bankkonfliktfreies Swizzling & Collective Mainloop (`cute.rs`)

- **`CuteLayout`**: Repräsentiert hierarchische Tensorabbildungen als gepaarte `(shape, stride)`-Tupel mit exakter Koordinatenalgebra: `coord_to_offset`, `linear_to_coord`, `linear_to_offset`, `coalesce` (verschmilzt zusammenhängende Modi), `complement` (konstruiert orthogonale, Stride-abdeckende Layouts), `composition` ($A \circ B$) und `logical_divide` (hierarchisches Tiling).
- **`quadrant_views_2x2` & `CuteQuadrantSlice` (`QuadrantId::{Q00, Q01, Q10, Q11}`)**: Logische Zero-Copy-$2\times 2$-Blockpartitionierung über jede dichte Matrix `[rows, cols]`, die Padding-Anforderungen bei ungeraden Dimensionen (`needs_padding()`) erfasst, ohne Quadranten vorab physisch zu kopieren.
- **`SwizzleAtom(B, M, S)`**: Berechnet das exakte Bit-XOR-Bank-Swizzling im Shared Memory:
  $$\mathrm{Swizzle}(B, M, S)(x) = x \oplus \left(\left(\frac{x}{2^{M+S}} \bmod 2^B\right) \cdot 2^M\right)$$
  Die Bedingung $S \ge B$ garantiert eine exakte mathematische **Involution** ($\mathrm{Swizzle}(\mathrm{Swizzle}(x)) = x$), sodass Shared-Memory-Schreib- und Lesezugriffe einander ohne gespeicherte Inversionstabellen sauber aufheben. Eingebaute Voreinstellungen umfassen `smem_bank_conflict_free_f16()` (`<3,3,3>`), `smem_bank_conflict_free_fp8()` (`<3,4,3>`) und `smem_bank_conflict_free_f32()` (`<3,2,3>`).
- **`TiledMmaAtom` & `MainloopSchedule`**: Bildet aktive `GpuArchProfile`-Ziele aus Schicht 0 sauber auf architekturspezifische Tensor-Core-Atome und Collective-Mainloop-Pipelines ab:

| Zielarchitektur | `TiledMmaAtom` (`tile_mnk`) | `MainloopSchedule` |
| :--- | :--- | :--- |
| **Ampere (`SM80`)** | `Sm80Mma16x8x16F16` `(16, 8, 16)` | `MultiStageCpAsync { stages }` |
| **Ada Lovelace (`SM89`)** | `Sm89Fp8Mma16x8x32` `(16, 8, 32)` | `MultiStageCpAsync { stages }` |
| **Hopper (`SM90`)** | `Sm90Wgmma64x128x16` `(64, 128, 16)` | `WarpSpecializedTmaWgmma { producer_warps, consumer_warps, comm_warps }` |
| **Blackwell DC (`SM100`)** | `Sm100Tcgen05Mma128x256` `(128, 256, 32)` | `Tcgen05Tmem { comm_warps }` |
| **Blackwell WS (`SM120`)** | `Sm120BlockScaledFp4Mma` `(16, 8, 64)` | `BlockScaledMma { comm_warps }` |
| **Parallele CPU** | `CpuAvx2Fma8x8` `(8, 8, 1)` | `CpuTiled { tile_m, tile_n, tile_k }` |

### 2.2 Komponierbarer PVT-/EVT-Visitor-Baum (`evt.rs`)

`evt.rs` implementiert einen validierten Visitor-DAG mit beschränkter Tiefe (`MAX_EVT_DEPTH = 32`), der Eingangs-Vorverarbeitung (Prologue Visitor Tree) und Akkumulator-Nachverarbeitung (Epilogue Visitor Tree) in einem einzigen GEMM-Durchlauf verschmilzt — und damit zwischenzeitliche HBM-Roundtrips eliminiert (`EvtPlan::eliminated_hbm_roundtrips()`):

- **`PrologueVisitor` (PVT)**: `Identity`, `RowColPermute { row_perm, col_perm }`, `ScaleAndBias { scale, bias }`, `DequantFp8E4m3ToBf16 { scale }` sowie `SubCubicInputSumPrep { linear_weights: [i8; 4] }`.
- **`EpilogueNode` (EVT)**: Komponierbarer algebraischer Baum über `AccumLoad`, `AuxLoad { slot }`, `RowBiasBroadcast { slot }`, `ScalarConst(f32)`, `Add`, `Sub`, `Mul`, `LinearComb { alpha, beta, left, right }`, `Relu`, `Gelu`, `Silu`, `SwiGluInterleaved`, `QuantizeFp8E4m3 { inv_scale, inner }` und `RoundBf16`.
- **`EvtPlan` & `evt_matmul`**: Validiert Baumtiefe, Slot-Grenzen der Hilfstensoren sowie Invarianten für gerade Spaltenanzahlen bei `SwiGluInterleaved`; erzeugt Inline-CUDA-Ausdrücke (`emit_cuda_epilogue_expr`) und führt diese identisch auf CPU und über CUDA-NVRTC (`synop_evt_tiled_gemm_f32`) aus.

### 2.3 NVRTC-CUDA-PTX-Shader-Suite (`kernels/shaders/subcubic_sw.cu`)

Null statische Verknüpfung mit dem CUDA-SDK (`GATE-03`): Vier zur Laufzeit kompilierte `extern "C" __global__`-Kernel führen alle nativen CUDA-Pfade über `kernels/subcubic_cuda.rs` aus:
1. `synop_subcubic_k1_input_sums_f32`: Verschmolzenes Ein-Pass-Quadrantenlesen + Winograd-$S_0 \dots S_3$ + optionale Zeilen-/K-Permutation + BF16/FP8/FP4-Quantisierung.
2. `synop_subcubic_w_input_sums_f32`: Ein-Pass-Vorberechnung der Gewichtsquadranten + $T_0 \dots T_3$ für `PrecomputedWeightInputSums`.
3. `synop_subcubic_k4_output_combine_evt_f32`: Verschmilzt die 7 Winograd-Ausgangssummen $U_1 \dots U_7 \to C_{00} \dots C_{11}$ mit CuTe-`SwizzleAtom`-SMEM-Staging, ReLU/GeLU/SiLU, BF16-Rundung und `SwiGluInterleaved` auf Registerebene.
4. `synop_evt_tiled_gemm_f32`: `16×16`-`Swizzle<2,2,2>`-SMEM-Tiled-GEMM + verschmolzener Bias/Residual/Aktivierung + Warp-Shuffle (`__shfl_xor_sync`) `SwiGluInterleaved` + BF16/FP8-Ausgangsquantisierung.

---

## 3. Die vier Säulen von SubCubic-LLM (`arXiv:2612.40290`)

### 3.1 Säule 1: Exakte Strassen–Winograd-Algebra & Fehlerkontrolle bei niedriger Präzision (`subcubic.rs`)

Eine kubische Standard-GEMM von $A \in \mathbb{R}^{M \times K}$ und $B \in \mathbb{R}^{K \times N}$ erfordert $8$ halbdimensionale Teilmultiplikationen (2 FLOPs pro MAC: $2MNK$). Nach Partitionierung von $A, B, C$ in $2\times 2$-Quadranten über `quadrant_views_2x2` berechnet **Winograds 15-Additionen-Variante** (Winograd 1971, aufbauend auf Strassen 1969) das Produkt $C = AB$ mit **8 Eingangsadditionen/-subtraktionen, 7 Teil-GEMMs und 7 Ausgangsadditionen/-subtraktionen**:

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

- **Asymptotische FLOP-Reduktion**: Eine Rekursionsstufe (`SubCubicRecursion::SwLevel1`) reduziert die Multiply-Add-FLOPs auf den Faktor $7/8 = 0.875$ (12.5% theoretische FLOP-Einsparung); zwei Stufen (`SubCubicRecursion::SwLevel2`, 49 Teil-GEMMs) senken die FLOPs auf $(7/8)^2 = 49/64 = 0.765625$ (23.4375% theoretische FLOP-Einsparung).
- **Ausreißerbalancierte Permutation (`SubCubicPermutationPlan`)**: Naives Strassen–Winograd verliert in BF16/FP8/FP4 an Genauigkeit, sobald Ausreißerkanäle von LLM-Aktivierungen in derselben Quadrantendifferenz ($S_i$ oder $T_i$) landen, wodurch der Dynamikbereich aufgebläht und Auslöschung ausgelöst wird. `SubCubicPermutationPlan::build_balanced` misst die Energie pro Zeile, pro $K$-Dimension und pro Spalte ($\max |x| + \mathrm{RMS}$) und paart energiereiche Indizes symmetrisch über gegenüberliegende Quadranten — das bewahrt die exakte algebraische Äquivalenz $C = P_r^\top (P_r A P_k^\top)(P_k B P_c^\top) P_c$ und begrenzt zugleich den Rundungsfehler bei niedriger Präzision.
- **BF16-Ausgabeerhaltung (`SubCubicPrecisionMode`)**: In `Fp8E4m3Bf16Out` und `Fp4E2m1Bf16Out` (`preserves_bf16_output() == true`) werden die Eingangssummen für maximalen Teil-GEMM-Durchsatz quantisiert, während die 7 Ausgangssummen-Akkumulationen ($U_1 \dots U_7 \to C_{ij}$) in FP32 verbleiben und nach **BF16** gerundet werden — dies verhindert einen Doppelquantisierungs-Kollaps im Winograd-Rekombinationsbaum.

### 3.2 Säule 2: $\mathcal{K}_1 + 6\times\mathcal{K}_4$-Kernel-Fusion & spaltenverschachteltes SwiGLU (`subcubic.rs` + `evt.rs`)

Die Ausführung von 8 Eingangssummen + 7 Teil-GEMMs + 7 Ausgangssummen als 22 getrennte Kernel sättigt die HBM-Bandbreite. SubCubic-LLM verdichtet den Ablaufplan auf **`1 × K1 + 6 × K4`** bei SW-Level 1 (und **`8 × K1 + 48 × K4`** bei SW-Level 2), exakt ausgewiesen über `SubCubicPlan::{k1_count, k4_count}`:
- **$\mathcal{K}_1$ (Eingangssummen-Fusion)**: Ein-Pass-Kernel, der $S_0 \dots S_3$ zusammen mit $A_{00}, A_{01}, A_{11}$ berechnet (während $T_0 \dots T_3$ bei der Inferenz aus `PrecomputedWeightInputSums` stammen).
- **$6 \times \mathcal{K}_4$ (EVT-Ausgangssummen-Fusion)**: Verschmilzt die Winograd-Ausgangsadditionen über `EpilogueNode` (`Add`/`Sub`/`LinearComb`) direkt in den GEMM-Epilog-Akkumulator und eliminiert zwischenzeitliche $M_i$-Rückschreibungen.
- **Spaltenverschachteltes SwiGLU (`pack_swiglu_interleaved_weights` + `subcubic_matmul_swiglu_fused`)**: Packt $W_{\text{up}}, W_{\text{gate}} \in \mathbb{R}^{K \times D_{\text{ff}}}$ in eine einzige verschachtelte Matrix $W_{\text{interleaved}} \in \mathbb{R}^{K \times 2D_{\text{ff}}}$, bei der benachbarte Spaltenpaare `[2j, 2j+1]` jeweils `(up_j, gate_j)` aufnehmen. Mithilfe paarerhaltender Energiepermutation (`build_balanced_swiglu_pairs`) berechnet eine einzige SubCubic-GEMM beide Projektionen und wertet $\mathrm{SiLU}(\text{gate}_j) \cdot \text{up}_j$ direkt im `SwiGluInterleaved`-EVT-Epilog (auf CUDA per Warp-Shuffle `__shfl_xor_sync`) aus — der Zwischentensor `[M, 2*D_ff]` wird niemals im HBM materialisiert.

### 3.3 Säule 3: Ausgangs-Abhängigkeitsgraph, Kachelverschachtelung & TP-`AllReduce`-Überlappung (`synop-dist::subcubic_comm`)

Beim Tensor Parallelism (TP) serialisiert das Warten auf die Fertigstellung aller 7 Teilprodukte $M_0 \dots M_6$ vor dem Start von `AllReduce` die Kommunikation hinter der Berechnung. `crates/synop-dist/src/subcubic_comm.rs` modelliert den exakten Quadranten-Bereitschaftsgraphen:

| Ausgangsquadrant | Benötigte Teilprodukte (`SwOutputDependencyGraph`) | Auslösender Abschluss |
| :--- | :--- | :--- |
| **`C00`** | `{M0, M1}` | Bereits nach nur 2 Teilprodukten bereit |
| **`C01`** | `{M0, M2, M3, M5}` | Bereit, sobald `M5` abgeschlossen ist |
| **`C11`** | `{M0, M2, M3, M4}` | Bereit, sobald `M4` abgeschlossen ist |
| **`C10`** | `{M0, M2, M3, M4, M6}` | Bereit, sobald `M6` abgeschlossen ist |

- **`SubCubicTileInterleaver`**: Ein naiver Einzelkachel-Ablaufplan (`build_naive_schedule`) lässt bis zu **2 aufeinanderfolgende Kommunikations-Leerlaufwellen** zwischen Quadrantenausgaben entstehen. `build_interleaved_schedule` verschachtelt benachbarte Kacheln `(t-1, t)` im 7-Wellen-Takt `(t-1, M1)->C00, (t, M0), (t-1, M5)->C01, (t, M3), (t-1, M4)->C11, (t, M2), (t-1, M6)->C10`, garantiert `max_idle_waves_between_emits <= 1` und hält dabei höchstens 2 Kacheln gleichzeitig aktiv im Speicher (`TileInterleaveStats`).
- **`SubCubicCommQueue` & `subcubic_tp_allreduce_overlapped`**: Reiht jeden neu bereitstehenden Quadranten in einen begrenzten `CommWarpDescriptor`-Ring ein und setzt `AllReduce`-Kollektivoperationen auf Quadrantenebene asynchron an `NcclCollectiveBackend` ab (mit Messung der Überlappungseffizienz über `CommOverlapTelemetry`).

### 3.4 Säule 4: Caching der Gewichts-Eingangssummen, 4-Zustands-KV↔$I^W$-FSM, dyadische Verdrängung & Decode-Cut-Off (`synop-serve::exec::subcubic_kv`)

Bei eingefrorenen Inferenzgewichten eliminiert `PrecomputedWeightInputSums` ($I^W = \{B_{00}, B_{10}, B_{11}, T_0, T_1, T_2, T_3\}$) gewichtsseitige Laufzeitadditionen gegen einen festen zusätzlichen HBM-Speicherbedarf. Unter dynamischen Serving-Lasten muss der GPU-Speicher elastisch zwischen KV-Cache-Seiten ($K_t$ in `PagedKvPool`) und gecachten $I^W$-Schichtgruppen ($T_G$ Schichten pro Gruppe) aufgeteilt werden. `SubCubicWeightKvController` implementiert eine exakte **dynamische 4-Zustands-Speicher-FSM** mit Hysterese und strikter HBM-Byte-Erhaltung (`#![forbid(unsafe_code)]`, null Schicht-6-Importe):

```mermaid
stateDiagram-v2
    direction LR
    state "LowKtFullIw (Alle Iw im GPU-HBM | SubCubic GPU-gecacht ausführen)" as LowKtFullIw
    state "HighKtFullIw (KV > obere Marke | Tg-Gruppe dyadisch verdrängen)" as HighKtFullIw
    state "LargeKtPartialIw (Teilweise Iw im CPU-RAM | Prefill-Stream vs. Decode Cubic Cut-Off)" as LargeKtPartialIw
    state "FreeKtPartialIw (KV < untere Marke | Iw invers-dyadisch wiederherstellen)" as FreeKtPartialIw

    [*] --> LowKtFullIw : Init (Alle Iw GPU-resident)
    LowKtFullIw --> HighKtFullIw : KV-Druck >= high_kv_watermark_ratio
    HighKtFullIw --> LargeKtPartialIw : Nächste dyadische Gruppe ins CPU-RAM verdrängen
    LargeKtPartialIw --> LargeKtPartialIw : Weiteres KV-Wachstum -> nächste dyadische Gruppe verdrängen
    LargeKtPartialIw --> FreeKtPartialIw : Anfragen beendet & KV <= low_kv_restore_ratio
    FreeKtPartialIw --> LargeKtPartialIw : KV-Spitze vor vollständiger Wiederherstellung
    FreeKtPartialIw --> LowKtFullIw : Alle verdrängten Iw-Gruppen wiederhergestellt (invers-dyadisch)
```

- **Dyadische Verdrängungsreihenfolge (`dyadic_eviction_order`)**: Statt zusammenhängende Schichtpräfixe zu verdrängen (was unmittelbar aufeinanderfolgende PCIe-Stalls auslöst), verteilt eine BFS-Binärpartitions-Mittelpunktordnung die in die CPU ausgelagerten Gruppen maximal über die Modelltiefe, sodass GPU-residente Schichten PCIe-H2D-Transfers überlappen können. Für `num_groups = 8` gilt:
  $$\mathrm{dyadic\_eviction\_order}(8) = [4,\; 2,\; 6,\; 1,\; 3,\; 5,\; 7,\; 0]$$
  Die Wiederherstellung erfolgt in exakt **invers-dyadischer** Reihenfolge, sobald der KV-Druck unter `low_kv_restore_ratio` fällt.
- **Roofline-Decode-Cubic-Cut-Off (`SubCubicRooflineParams`)**: Integrierte Hardwareprofile (`rtx_a6000_ada()`, `h100_pcie_gen5()`, `blackwell_b200()`) vergleichen die schichtweise PCIe-Streaming-Latenz $T_{\text{stream}}(I^W)$ mit der Strassen–Winograd-Rechenlatenz $T_{\text{compute}}(\text{S-W})$. Während rechenbegrenztem **Prefill** wählt $T_{\text{stream}} \le T_{\text{compute}}$ den Pfad `SubCubicExecutionChoice::SubCubicCpuStreamed`; während latenzkritischem **Decode** liefert der Controller bei $T_{\text{stream}}(I^W) > T_{\text{compute}}(\text{S-W})$ oder `min(m, n, k) < min_subcubic_dim` unmittelbar `SubCubicExecutionChoice::CubicFallback { reason: StreamExceedsComputeDecodeCutoff | BelowDimensionThreshold }` zurück.
- **Synergie mit Looped- & `Intern-S2-Mobius`-Modellen**: In gewichtsgekoppelten Looped-Backbones (`LoopedTransformerBlock`, `SharedMemoryFfnPool`, externes `Dory 2.0` / `Intern-S2-Mobius`) wird derselbe `PrecomputedWeightInputSums`-Tensor über alle $K$ rekurrenten Iterationen hinweg wiederverwendet, wodurch der HBM-Bedarf von $I^W$ um den Faktor $1/K$ amortisiert wird und nahtlos mit L0-CUDA-L2-Persistenz-Pinning (`StreamL2PinGuard`) und L5-`RecurrentKvCacheMode::LastLoop` zusammenspielt.

---

## 4. Native 7-Sprachen-API-Oberfläche (`6` reine C99-Symbole + `2` Fixed-Layout-PODs)

Jede Host-Sprache bindet exakt denselben Rust-Kern ein (keine duplizierte Mathematik, kein NumPy, keine externen Laufzeitpakete) und fixiert das Speicherlayout beider neuen Fixed-Layout-PODs: `SynopSubCubicConfig` (**40 Bytes**, `align(8)`) und `SynopSubCubicPlanResult` (**32 Bytes**, `align(8)`).

| Funktion | C99-ABI (`libsynop_ffi`) | Rust (`synop_compute` / `synop_serve`) | Python (`synop`, 0 NumPy) | TypeScript (`@synop-rs/synop`) | C++20 (`synop::*`) | C# / .NET 8 / Unity | Java 23 Panama FFM | Go 1.22+ (`go/synop`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CuTe-Swizzle** | `synop_cute_swizzle_offset` | `SwizzleAtom::apply` | `compute.cute_swizzle_offset` | `compute.cuteSwizzleOffset` | `compute::cute_swizzle_offset` | `Compute.CuteSwizzleOffset` | `Compute.cuteSwizzleOffset` | `synop.CuteSwizzleOffset` |
| **Komponierbare EVT-GEMM** | `synop_evt_matmul` | `evt_matmul` | `compute.evt_matmul` | `compute.evtMatmul` | `compute::evt_matmul` | `Compute.EvtMatmul` | `Compute.evtMatmul` | `synop.EvtMatmul` |
| **SubCubic-Planauswahl** | `synop_subcubic_select_plan` | `SubCubicPlan::select` | `compute.subcubic_select_plan` | `compute.subcubicSelectPlan` | `compute::subcubic_select_plan` | `Compute.SubCubicSelectPlan` | `Compute.subCubicSelectPlan` | `synop.SubCubicSelectPlan` |
| **SubCubic-S–W-GEMM** | `synop_subcubic_matmul` | `subcubic_matmul` | `compute.subcubic_matmul` | `compute.subcubicMatmul` | `compute::subcubic_matmul` | `Compute.SubCubicMatmul` | `Compute.subCubicMatmul` | `synop.SubCubicMatmul` |
| **Verschmolzenes SwiGLU S–W** | `synop_subcubic_matmul_swiglu_fused` | `subcubic_matmul_swiglu_fused` | `compute.subcubic_matmul_swiglu_fused` | `compute.subcubicMatmulSwigluFused` | `compute::subcubic_matmul_swiglu_fused` | `Compute.SubCubicMatmulSwiGluFused` | `Compute.subCubicMatmulSwiGluFused` | `synop.SubCubicMatmulSwigluFused` |
| **Dyadische Verdrängungsreihenfolge** | `synop_subcubic_dyadic_eviction_order` | `dyadic_eviction_order` | `serve.subcubic_dyadic_eviction_order` | `serve.subcubicDyadicEvictionOrder` | `serve::subcubic_dyadic_eviction_order` | `Serve.SubCubicDyadicEvictionOrder` | `Serve.subCubicDyadicEvictionOrder` | `synop.SubCubicDyadicEvictionOrder` |

### Ausführbares Python-Beispiel ohne NumPy

Siehe [`examples/python/cutlass_evt_subcubic_quickstart.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/cutlass_evt_subcubic_quickstart.py) für ein durchgängig ausführbares Skript, das `numpy` blockiert (`sys.modules["numpy"] = None`) und die CuTe-Involution, die verschmolzene EVT-Bias+Residual+SiLU-Matrixmultiplikation, die Plan- und Ausführungsparität von SW-Level 1 & SW-Level 2, die ausreißerbalancierte Permutation in BF16/FP8, das spaltenverschachtelte verschmolzene SwiGLU sowie `dyadic_eviction_order(8)` / `(16)` verifiziert.

---

## 5. Verifizierte Forschungsreferenzen & Querverweise

1. **Volker Strassen (1969)**, *"Gaussian Elimination is not Optimal"*, *Numerische Mathematik*, 13(4):354–356.
2. **Shmuel Winograd (1971)**, *"On Multiplication of 2×2 Matrices"*, *Linear Algebra and its Applications*, 4(4):381–388.
3. **Zhaodong Chen, Andrew Kerr, Richard Cai, Jack Kosaian, Haicheng Wu, Yufei Ding & Yuan Xie (2024)**, *"EVT: Accelerating Deep Learning Training with Epilogue Visitor Tree"*, *ASPLOS '24*, Vol. 3, DOI `10.1145/3620666.3651369` & **NVIDIA CUTLASS 3.x CuTe Architecture Documentation**.
4. **Abhinav Jangda (2026)**, **SubCuber**: *"Compiling Strassen-like Matrix Multiplication Algorithms to Fast CUDA Kernels"*, *PACMPL / PLDI 2026*.
5. **Abhinav Jangda (2026)**, **SubCubic-LLM**: *"Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms"*, `arXiv:2612.40290`.

**Begleitdokumentation**:
- [Papers Vol. 6: Kernnumerik, Quantisierung, CUTLASS 3.x CuTe/EVT & SubCubic-LLM](papers-numerics-quant-distributed-and-domains.md)
- [Forschungspapier-zu-Objekt-Enzyklopädie — Gesamtkatalog](papers-research-catalog.md)
- [Looped-Modelle & DLoop-Beschleunigung](looped-models-and-dloop-acceleration.md)
- [Formale UML-Architekturdiagramme (Component 26 · Object 73 · Sequence 71 · Class 219)](../architecture/README.md)
