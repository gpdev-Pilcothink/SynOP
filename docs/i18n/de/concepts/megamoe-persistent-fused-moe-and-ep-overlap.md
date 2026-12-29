# MegaMoE: Persistentes Fused-MoE, blockskaliertes FP8/NVFP4 & EP Compute-Communication-Overlap

:::tldr
- **Ziel** | Beseitigung von Zwischen-HBM-Roundtrips in Mixture-of-Experts-FFN-Schichten und Verbergen der Expert-Parallel-(EP)-All-to-All-Latenz über L1-Compute, verteiltes L1.5-EP, L2/L3-Autograd und das externe `SynOP-Serve`.
- **4 Kernpfeiler** | (1) **Persistentes L1-Fused-MoE & blockskalierte Quantisierung** (`synop-compute::megamoe`: `megamoe_fused_{fwd,bwd}`, `MegaMoePersistentPlan` mit `9,984 B` HBM-Einsparung im Referenztest bei `max_abs_err = 7.451e-9`, `MXFP8 W8A8` `3.556x` & `NVFP4 W4A4` `5.333x`, sowie CUDA-NVRTC-Megakernel `megamoe.cu`); (2) **3-stufiges L1.5-EP-Overlap** (`synop-dist::megamoe_ep`: `EpSymmetricBuffer`, `MegaMoeEpOverlapScheduler` mit `2.250x` Wave-Speedup / `0.750` Overlap-Verhältnis, `megamoe_ep_overlapped_all_ranks` `EP=2/4` vs. `EP=1` `max_abs_err = 1.863e-9`); (3) **Reverse-Mode-Autograd** (`synop-math` `Tape::megamoe_fused` / `OpRecord::MegaMoeFused`, `Tape::backward == Tape::grad`); (4) **Externe `SynOP-Serve`-`MoeDecoderLlm`-Integration (`INV-5`)** (`set_megamoe_fused`, `F32` `max_err = 1.79e-7`, `MXFP8` `cos_sim = 0.999993`).
- **Verifizierungsumfang** | Sämtliche CPU-Pfade, zentrale Finite-Differenzen-Prüfungen, `EP=2/4`-Parität und `SynOP-Serve`-Integrationstests sind unter `CUDA_VISIBLE_DEVICES=` verifiziert. Live-GPU-Ausführung des NVRTC-Megakernels sowie Multi-GPU-NVSHMEM-Hardware-Benchmarks stehen bis zur GPU-Verfügbarkeit noch aus.
:::

---

## 1. Schichtenübergreifende Architektur (`L1` → `L1.5` → `L2` → Externes `SynOP-Serve`)

SynOP hält die Kern-MoE-Kernel strikt modellagnostisch (`INV-5`, null Drittanbieter-Rust-Crates, `#![forbid(unsafe_code)]` in `synop-dist::megamoe_ep`) und fusioniert zugleich `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU → Down Grouped GEMM → Weighted Combine` (+ optionaler Shared Expert) über Single-Rank-Training, Multi-Rank-Expert-Parallelism und produktives LLM-Serving hinweg.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute::megamoe (Persistentes Fused-MoE &amp; blockskalierte Quantisierung)"]
        PLAN["MegaMoePersistentPlan: MegaMoeTileWorkItem CTA-Arbeitsliste &amp; exakte HBM-Einsparung"]:::teal
        QUANT["MegaMoeQuantMode: F32 | MXFP8 W8A8 (bs=32, 3.556x) | NVFP4 W4A4 (bs=16, 5.333x)"]:::teal
        FWD["megamoe_fused_fwd / megamoe_fused_bwd (O(I)-Scratch) + CUDA NVRTC megamoe.cu"]:::copper
        PLAN --> FWD
        QUANT --> FWD
    end

    subgraph L15["L1.5 synop-dist::megamoe_ep (3-stufiges EP-Compute-Comm-Overlap)"]
        SYM["EpSymmetricBuffer: NVSHMEM-artiger Chunk-Ringpuffer + MXFP8-Wire-Kompression"]:::slate
        SCHED["MegaMoeEpOverlapScheduler: Dispatch(w) | Compute(w-1) | Combine(w-2) (2.250x Wave-Speedup)"]:::copper
        ALL["megamoe_ep_overlapped_all_ranks: Geschardete EP=2/4-Ausführung (max_abs_err = 1.863e-9 vs EP=1)"]:::teal
        SYM --> ALL
        SCHED --> ALL
    end

    subgraph L2["L2 synop-math (Reverse-Mode-Autograd)"]
        TAPE["Tape::megamoe_fused (OpRecord::MegaMoeFused) -> VJP über megamoe_fused_bwd"]:::teal
    end

    subgraph EXT["Externes SynOP-Serve (INV-5 Einweg-Grenze)"]
        MOE["MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode) | Standard false erhält Fallbacks"]:::warn
    end

    FWD --> ALL
    FWD --> TAPE
    FWD -.->|"Nur öffentliche INV-5-API"| MOE
```

:::cards
@card [L1 FUSED MOE] Persistente Single-Pass-Fusion
`synop_compute::megamoe` fasst Permute, Gate/Up-Grouped-GEMM, SwiGLU, Down-Grouped-GEMM und gewichtetes Combine in `megamoe_fused_fwd` + `megamoe_fused_bwd` zusammen und spart `9,984 B` HBM auf Referenzformen bei `7.451e-9` Parität gegenüber nicht-fusionierter Ausführung.

@card [BLOCK QUANT] `MXFP8` & `NVFP4` Grouped GEMM
`MegaMoeQuantizedWeights` und `quantize_dequantize_block_scaled` packen Gewichte und Aktivierungen in `MXFP8 (W8A8, block_size=32, 3.556x, rel_l2=0.01027)` und `NVFP4 (W4A4, block_size=16, 5.333x, rel_l2=0.03604)`.

@card [L1.5 EP OVERLAP] 3-stufige Software-Pipeline
`EpSymmetricBuffer` + `MegaMoeEpOverlapScheduler` überlappen `Dispatch(w)`, `Compute(w-1)` und `Combine(w-2)` (`8` Waves vs. `18` sequenziell = `2.250x` Speedup, `0.750` Overlap-Verhältnis) mit `MXFP8`-Wire-Kompression (`3,680 B` eingespart).

@card [AUTOGRAD + SERVE] `Tape`-VJP & `MoeDecoderLlm`
`Tape::megamoe_fused` verdrahtet eine exakte Reverse-Mode-VJP (`Tape::backward == Tape::grad`), während das externe `SynOP-Serve` `MoeDecoderLlm::set_megamoe_fused` (`F32` `1.79e-7`, `MXFP8` `cos_sim = 0.999993`) bereitstellt, ohne Fallback-Pfade zu beeinträchtigen.
:::

:::compare
@col a Nicht-fusioniertes Multi-Launch-MoE & synchrones EP
- Startet separate Kernel für Token-Permutation, Gate/Up-GEMM, SwiGLU, Down-GEMM und Unpermute/Combine.
- Materialisiert `[M, H]`-, `[M, 2*I]`-, `[M, I]`- und `[M, H]`-F32-Zwischentensoren im HBM (Schreiben + Lesen pro Stufe) und sättigt so die Speicherbandbreite.
- Führt Expert-Parallel `All-to-All Dispatch → Local Experts → All-to-All Combine` sequenziell aus (`3 * C` Waves für `C` Chunks), wodurch die Berechnung auf Übertragungslatenzen wartet.
- Überträgt vollständige, unkomprimierte FP32-Token-Hidden-Vektoren über Inter-Rank-Verbindungen.

@col b SynOP MegaMoE Persistente Fusion & 3-stufiges EP-Overlap
- **Kein Zwischen-HBM**: Der persistente CTA-Tile-Plan (`MegaMoePersistentPlan`) hält Gate/Up/SwiGLU/Down-Zwischenergebnisse in Registern bzw. Shared-Scratch (`hbm_bytes_saved_vs_unfused = 2 * 4 * M * (2H + 3I)`).
- **Blockskalierte Niedrigpräzision**: Unterstützt `MXFP8 W8A8` (`3.556x`) und `NVFP4 W4A4` (`5.333x`) sowohl für Gewichte/Aktivierungen als auch für EP-Dispatch-Wire-Payloads.
- **3-stufiges EP-Pipelining**: Überlappt `Dispatch(w)`, `Compute(w-1)` und `Combine(w-2)` in `C + 2` Waves (`2.250x` Speedup bei `6` Chunks).
- **Differenzierbar & `INV-5`-konform**: Exakter fusionierter Backward-Pass mit $O(I)$-Scratch in `synop-math::Tape`, plus Opt-in-`MoeDecoderLlm::set_megamoe_fused` im externen `SynOP-Serve`.
:::

---

## 2. Pfeiler 1: Persistentes Layer-1-Fused-MoE & blockskalierte Quantisierung (`synop_compute::megamoe`)

### 2.1 Persistenter CTA-Tile-Planer & exakte Eliminierung des HBM-Verkehrs

Eine nicht-fusionierte MoE-FFN mit $M = T \cdot K$ gerouteten Token-Experten-Zuordnungen, Hidden-Dimension $H$ und Intermediate-Dimension $I$ schreibt und liest vier globale FP32-Tensoren (`permuted_x [M, H]`, `gate_up [M, 2I]`, `swiglu [M, I]`, `expert_out [M, H]`). `MegaMoePersistentPlan::build(topk_ids, &cfg)` partitioniert die gerouteten Tokens pro Experte in `MegaMoeTileWorkItem`-Tiles (`expert_id`, `token_start`, `token_len`, `cta_slot`) über `persistent_cta_count` Slots hinweg und berechnet den exakt eingesparten HBM-Verkehr:

$$\text{hbm\_bytes\_saved\_vs\_unfused} = 2 \times 4 \times M \times (2H + 3I)$$

- **`megamoe_fused_fwd`**: Führt `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU (silu(gate) * up) → Down Grouped GEMM → Weighted Combine` aus (zuzüglich eines optionalen, stets aktiven Shared Expert `(shared_w_gate_up, shared_w_down)` mit optionalem Sigmoid-Gating über `MegaMoeConfig::shared_gate_sigmoid`) und liefert `MegaMoeFwdOutput { out, plan }` zurück.
- **Verifizierte Fused-Parität**: Auf der Referenz-Validierungslast eliminiert `megamoe_fused_fwd` **`hbm_bytes_saved_vs_unfused = 9,984 B`** und stimmt dabei mit dem nicht-fusionierten Referenzpfad bis auf **`max_abs_err = 7.451e-9`** überein.

### 2.2 Blockskalierte `MXFP8 (W8A8)`- & `NVFP4 (W4A4)`-Quantisierung

`MegaMoeQuantMode`, `quantize_dequantize_block_scaled` und `MegaMoeQuantizedWeights` implementieren blockweises Microscaling sowohl für Gewichte (`w_gate_up`, `w_down`) als auch für geroutete Aktivierungen:

| `MegaMoeQuantMode` | Format & Codebook | Standard-`block_size` | Gemessene Kompression vs. FP32 | Gemessener `rel_l2`-Fehler |
| :--- | :--- | :---: | :---: | :---: |
| **`F32`** | Vollständige IEEE-754-`F32`-Gewichte & -Aktivierungen | — | `1.000x` | `0.0` (Baseline) |
| **`Mxfp8W8A8`** | OCP FP8 `E4M3FN` (`MXFP8_E4M3FN_MAX = 448.0`) + blockweiser FP32-Skalenfaktor | `32` | **`3.556x`** | **`0.01027`** |
| **`Nvfp4W4A4`** | NVIDIA `NVFP4 E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, 2 Elemente/Byte) + blockweiser FP32-Skalenfaktor | `16` | **`5.333x`** | **`0.03604`** |

### 2.3 Exakter analytischer Fused-Backward & CUDA-NVRTC-Megakernel

- **`megamoe_fused_bwd`**: Berechnet die verborgenen Zustände `(gate, up, swiglu)` pro Zuordnung on-the-fly in strikt **$O(I)$-Scratch-Speicher** neu (keine globale `[M, 2*I]`- oder `[M, I]`-Materialisierung) und akkumuliert exakte analytische Gradienten `MegaMoeBwdOutput { dx, d_topk_weights, dw_gate_up, dw_down }` in `f64`-Präzision. Die Verifizierung mittels zentraler finiter Differenzen bestätigt:
  - **`dx = 2.579e-7`** · **`d_topk_weights = 1.393e-7`** · **`dw_gate_up = 2.551e-7`** · **`dw_down = 1.581e-7`**.
- **Persistenter CUDA-NVRTC-Megakernel (`crates/synop-compute/src/kernels/shaders/megamoe.cu`)**:
  - `synop_megamoe_persistent_fwd_f32`: Persistentes Single-Launch-Grid, das `Gate/Up → SwiGLU → Down → Weighted Combine` pro CTA-Tile-Work-Item ausführt.
  - `synop_megamoe_shared_expert_add_f32`: Fusioniert den optionalen, stets aktiven Shared-Expert-Residualzweig direkt in den Ausgabetensor.

---

## 3. Pfeiler 2: Layer-1.5 Expert-Parallel Compute-Communication-Overlap (`synop_dist::megamoe_ep`)

`synop-dist::megamoe_ep` (`#![forbid(unsafe_code)]`) erweitert das persistente Fused-MegaMoE auf `ep_world_size` (`1..=64`) Expert-Parallel-Ranks, die jeweils `E_local = num_experts / ep_world_size` geshardete Experten (`[E_local, 2*I, H]` und `[E_local, H, I]`) besitzen:

- **NVSHMEM-artiger `EpSymmetricBuffer`**: Modelliert `ep_world_size` symmetrische Peer-Slots pro In-Flight-Chunk (`max_inflight_chunks`, Standard `3`), verfolgt die Ankunft von Peers über `ready_mask` (`u64`-Bitmaske) und verbucht `dispatched_bytes`, `combined_bytes` sowie `wire_bytes_saved_by_quant` über `EpDispatchedToken`- und `EpCombinedToken`-Transfers hinweg.
- **3-stufiger Pipeline-Overlap-Scheduler (`MegaMoeEpOverlapScheduler`)**: Partitioniert Tokens in Mikro-Chunks der Größe `chunk_tokens` und plant nebenläufige Waves (`EpOverlapOp`) aus `EpOverlapStage::{DispatchChunk, ComputeExpertChunk, CombineChunk}`:
  - Im eingeschwungenen Zustand führt Wave $w$ gleichzeitig **`Dispatch(w)`**, **`Compute(w - 1)`** und **`Combine(w - 2)`** aus.
  - Für $C$ Chunks bei einer Ringtiefe $\ge 3$ sinkt die Gesamtzahl der Waves von $3C$ sequenziellen Waves auf $C + 2$ überlappte Waves. Auf der 6-Chunk-Referenzlast: **`8` überlappte Waves vs. `18` sequenzielle Waves** → **`wave_speedup_ratio = 2.250x`** und **`compute_comm_overlap_ratio = 0.750`**.
- **Multi-Rank-Parität & Wire-Kompression (`megamoe_ep_overlapped_all_ranks`)**:
  - Die geshardete `EP=2`- und `EP=4`-Ausführung stimmt mit dem Single-Rank-(`EP=1`)-`megamoe_fused_fwd` bis auf **`max_abs_err = 1.863e-9`** überein.
  - Durch Aktivieren von `MegaMoeQuantMode::Mxfp8W8A8` werden versendete Token-Vektoren vor dem Transfer über den symmetrischen Puffer auf der Leitung komprimiert, was **`wire_bytes_saved_by_quant = 3,680 B`** bei einem Ende-zu-Ende-Fehler von **`rel_l2 = 0.0124`** einspart.

:::tabs group=megamoe-api
@tab [rs-core] Rust (`synop_compute` + `synop_dist` + `synop_math::Tape`)
```rust
use synop_compute::{megamoe_fused_fwd, MegaMoeConfig, MegaMoeQuantMode};
use synop_dist::{megamoe_ep_overlapped_all_ranks, MegaMoeEpConfig, MegaMoeEpOverlapScheduler};
use synop_math::Tape;

// 1. Persistentes L1-Fused-MoE mit blockskalierter MXFP8-W8A8-Quantisierung
let mut cfg = MegaMoeConfig::new(8, 2, 128, 256);
cfg.quant_mode = MegaMoeQuantMode::mxfp8_default();
let fwd = megamoe_fused_fwd(&ctx, &x, &topk_ids, &topk_weights, &w_gu, &w_dn, None, None, &cfg)?;
assert!(fwd.plan.hbm_bytes_saved_vs_unfused > 0);

// 2. 3-stufiges L1.5-EP-Overlap (6 Chunks -> 8 Waves vs. 18 sequenziell, 2.250x Speedup)
let ep_cfg = MegaMoeEpConfig::new(4, 8, 2, 128, 256, 4);
let sched = MegaMoeEpOverlapScheduler::build_schedule(24, &ep_cfg)?;
assert_eq!((sched.telemetry.total_waves, sched.telemetry.naive_sequential_waves), (8, 18));
let ep_out = megamoe_ep_overlapped_all_ranks(&ctx, &xs, &ids, &ws, &w_gus, &w_dns, &ep_cfg)?;

// 3. L2 Reverse-Mode-Autograd über Tape::megamoe_fused
let y = tape.megamoe_fused(&tx, &topk_ids, &ttw, &tw_gu, &tw_dn, &MegaMoeConfig::new(8, 2, 128, 256))?;
let _ = (ep_out.wire_bytes_saved_by_quant, y.id);
```

@tab [rs-serve] Rust (Externes `SynOP-Serve` `MoeDecoderLlm`)
```rust
use synop_compute::MegaMoeQuantMode;

// Standard ist false: erhält bestehende nicht-fusionierte und quantisierte Fallback-Pfade
assert!(!moe_model.is_megamoe_fused());

// Persistentes F32-Fused-MoE aktivieren (max_err = 1.79e-7 vs. nicht-fusioniert)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::F32);
let logits_f32 = moe_model.forward(&tokens, &mut kv_cache)?;

// Auf blockskaliertes MXFP8-W8A8-Fused-MoE umschalten (cos_sim = 0.999993 vs. F32)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::mxfp8_default());
let logits_mxfp8 = moe_model.forward(&tokens, &mut kv_cache)?;
```
:::

---

## 4. Pfeiler 3: Reverse-Mode-Autograd (`synop_math::Tape::megamoe_fused`)

`synop-math` stellt persistentes Fused-MegaMoE als erstklassigen differenzierbaren Operator auf `Tape` bereit:

- **`Tape::megamoe_fused(&x, &topk_ids, &topk_weights, &w_gate_up, &w_down, &cfg)`**: Führt während der Forward-Aufzeichnung `synop_compute::megamoe_fused_fwd` aus und legt **`OpRecord::MegaMoeFused`** auf dem Tape ab, sobald mindestens eine differenzierbare Eingabe (`x`, `topk_weights`, `w_gate_up` oder `w_down`) Gradienten erfordert.
- **Exakte Reverse-Mode-VJP**: Während der Backpropagation delegiert `OpRecord::MegaMoeFused` direkt an `synop_compute::megamoe_fused_bwd`, vermeidet jedes Aufblähen des Aktivierungstapes durch `[M, 2*I]` / `[M, I]` und propagiert Gradienten an alle vier differenzierbaren Blätter.
- **Verifizierte numerische Präzision**:
  - Zentrale Finite-Differenzen-Prüfungen über den gesamten `Tape`-Graphen bestätigen: **`dx = 5.42e-6`**, **`d_topk_weights = 7.91e-6`**, **`dw_gate_up = 5.10e-6`** und **`dw_down = 2.43e-6`** (alle `< 1e-4`).
  - Ein vollständiger Rückwärtsdurchlauf **`Tape::backward`** stimmt über alle vier Gradiententensoren hinweg Bit für Bit mit dem selektiven **`Tape::grad`** überein.

---

## 5. Pfeiler 4: Externe `SynOP-Serve`-`MoeDecoderLlm`-Integration (`INV-5`)

Unter Einhaltung von `INV-5` (modellspezifische Serving-Schleifen bleiben außerhalb von `SynOP/crates/`) integriert das externe **`SynOP-Serve`** `synop_compute::megamoe_fused_fwd` in **`MoeDecoderLlm`**:

- **Opt-in-Laufzeitschalter**: `MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode)` (ergänzt durch `is_megamoe_fused()` und `megamoe_quant_mode()`) aktiviert persistentes Single-Pass-Fused-MoE für Schichten mit dichten F32-SwiGLU-Expertengewichten.
- **Null Regression auf bestehenden Pfaden**: Das Flag ist standardmäßig **`false`** und erhält bestehende nicht-fusionierte dichte MoE- sowie quantisierte Experten-Fallback-Pfade, wann immer es deaktiviert ist oder eine Schicht nicht-F32-/quantisierte Expertenspeicherung nutzt.
- **Verifizierte Serving-Parität**:
  - **`MegaMoeQuantMode::F32`**: Ende-zu-Ende-`MoeDecoderLlm`-Logits stimmen mit dem nicht-fusionierten MoE-Pfad bis auf **`max_err = 1.79e-7`** überein.
  - **`MegaMoeQuantMode::Mxfp8W8A8 { block_size: 32 }`**: Ende-zu-Ende-`MoeDecoderLlm`-Logits erreichen **`cos_sim = 0.999993`** gegenüber der FP32-Baseline.

---

## 6. Verifizierungsmatrix & Hardware-Grenzen

| Komponente / Subsystem | Gemessene Metrik / Invariante | Verifizierungsstatus |
| :--- | :--- | :--- |
| **L1 `megamoe_fused_fwd` & `MegaMoePersistentPlan`** | `hbm_bytes_saved_vs_unfused = 9,984 B`; `max_abs_err = 7.451e-9` vs. nicht-fusioniert | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 Blockskalierte `MXFP8`- & `NVFP4`-Quantisierung** | `MXFP8 (bs=32)`: `3.556x`, `rel_l2 = 0.01027`; `NVFP4 (bs=16)`: `5.333x`, `rel_l2 = 0.03604` | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 `megamoe_fused_bwd` Analytische Gradienten** | Zentrale FD: `dx = 2.579e-7`, `d_topk_weights = 1.393e-7`, `dw_gate_up = 2.551e-7`, `dw_down = 1.581e-7` | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1.5 `MegaMoeEpOverlapScheduler` & `megamoe_ep_overlapped_all_ranks`** | 6 Chunks → `8` vs. `18` Waves (`2.250x`, `0.750` Overlap); `EP=2/4` vs. `EP=1` `max_abs_err = 1.863e-9`; `MXFP8`-Wire-Einsparung `3,680 B` (`rel_l2 = 0.0124`) | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L2 `synop-math` `Tape::megamoe_fused` (`OpRecord::MegaMoeFused`)** | Zentrale FD: `dx = 5.42e-6`, `d_topk_weights = 7.91e-6`, `dw_gate_up = 5.10e-6`, `dw_down = 2.43e-6`; `Tape::backward == Tape::grad` | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **Externes `SynOP-Serve` `MoeDecoderLlm::set_megamoe_fused`** | Standard `false` erhält Fallbacks; `F32` `max_err = 1.79e-7`; `MXFP8 W8A8` `cos_sim = 0.999993` | **Verifiziert (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **CUDA NVRTC `megamoe.cu` & Multi-GPU-NVSHMEM-Hardware** | `synop_megamoe_persistent_fwd_f32` & `synop_megamoe_shared_expert_add_f32` statisch kompiliert | **Live-GPU-NVRTC- & Multi-GPU-NVSHMEM-Benchmarks bis zur GPU-Verfügbarkeit ausstehend** |

:::note Verifizierungsumfang
Alle CPU-Ausführungspfade, analytischen Finite-Differenzen-Gradientenprüfungen, Multi-Rank-`EP=2/4`-Paritätstests, `Tape::megamoe_fused`-Autograd-Prüfungen und externen `SynOP-Serve`-`MoeDecoderLlm`-Integrationstests sind unter `CUDA_VISIBLE_DEVICES=` verifiziert. Die Live-GPU-Ausführung des persistenten NVRTC-Megakernels (`crates/synop-compute/src/kernels/shaders/megamoe.cu`) sowie Multi-GPU-NVSHMEM-Hardware-Benchmarks stehen bis zur GPU-Verfügbarkeit noch aus.
:::

**Begleitende Dokumentation**:
- [03 — Core Stack: HAL, Compute, Autograd, NN & Domains](../guides/03-core-stack-compute-nn-domains.md)
- [04 — Modelle & High-Throughput-Serving](../guides/04-models-and-serving.md)
- [Continuous Batching, Zero-Padding-Varlen-Packing & YaRN-Adaption](continuous-batching-varlen-and-yarn-adaptation.md)
- [Native CUTLASS-3.x-Engine (CuTe + PVT/EVT) & SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
