# MegaMoE: Persistent Fused MoE, Block-Scaled FP8/NVFP4 & EP Compute-Communication Overlap

:::tldr
- **Goal** | Eliminate intermediate HBM round-trips in Mixture-of-Experts FFN layers and hide Expert-Parallel (EP) All-to-All latency across L1 compute, L1.5 distributed EP, L2/L3 autograd, and external `SynOP-Serve`.
- **4 Core Pillars** | (1) **L1 Persistent Fused MoE & Block-Scaled Quantization** (`synop-compute::megamoe`: `megamoe_fused_{fwd,bwd}`, `MegaMoePersistentPlan` saving `9,984 B` HBM on reference test with `max_abs_err = 7.451e-9`, `MXFP8 W8A8` `3.556x` & `NVFP4 W4A4` `5.333x`, plus CUDA NVRTC megakernel `megamoe.cu`); (2) **L1.5 3-Stage EP Overlap** (`synop-dist::megamoe_ep`: `EpSymmetricBuffer`, `MegaMoeEpOverlapScheduler` `2.250x` wave speedup / `0.750` overlap ratio, `megamoe_ep_overlapped_all_ranks` `EP=2/4` vs. `EP=1` `max_abs_err = 1.863e-9`); (3) **Reverse-Mode Autograd** (`synop-math` `Tape::megamoe_fused` / `OpRecord::MegaMoeFused`, `Tape::backward == Tape::grad`); (4) **External `SynOP-Serve` `MoeDecoderLlm` Integration (`INV-5`)** (`set_megamoe_fused`, `F32` `max_err = 1.79e-7`, `MXFP8` `cos_sim = 0.999993`).
- **Verification Scope** | All CPU paths, central finite-difference checks, `EP=2/4` parity, and `SynOP-Serve` integration tests are verified under `CUDA_VISIBLE_DEVICES=`. Live GPU NVRTC megakernel execution and multi-GPU NVSHMEM hardware benchmarks remain pending GPU availability.
:::

---

## 1. Cross-Layer Architecture (`L1` → `L1.5` → `L2` → External `SynOP-Serve`)

SynOP keeps core MoE kernels strictly model-agnostic (`INV-5`, zero third-party Rust crates, `#![forbid(unsafe_code)]` in `synop-dist::megamoe_ep`) while fusing `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU → Down Grouped GEMM → Weighted Combine` (+ optional shared expert) across single-rank training, multi-rank Expert Parallelism, and production LLM serving.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute::megamoe (Persistent Fused MoE &amp; Block-Scaled Quant)"]
        PLAN["MegaMoePersistentPlan: MegaMoeTileWorkItem CTA Worklist &amp; Exact HBM Savings"]:::teal
        QUANT["MegaMoeQuantMode: F32 | MXFP8 W8A8 (bs=32, 3.556x) | NVFP4 W4A4 (bs=16, 5.333x)"]:::teal
        FWD["megamoe_fused_fwd / megamoe_fused_bwd (O(I) Scratch) + CUDA NVRTC megamoe.cu"]:::copper
        PLAN --> FWD
        QUANT --> FWD
    end

    subgraph L15["L1.5 synop-dist::megamoe_ep (3-Stage EP Compute-Comm Overlap)"]
        SYM["EpSymmetricBuffer: NVSHMEM-Style Chunk Ring Buffer + MXFP8 Wire Compression"]:::slate
        SCHED["MegaMoeEpOverlapScheduler: Dispatch(w) | Compute(w-1) | Combine(w-2) (2.250x Wave Speedup)"]:::copper
        ALL["megamoe_ep_overlapped_all_ranks: Sharded EP=2/4 Execution (max_abs_err = 1.863e-9 vs EP=1)"]:::teal
        SYM --> ALL
        SCHED --> ALL
    end

    subgraph L2["L2 synop-math (Reverse-Mode Autograd)"]
        TAPE["Tape::megamoe_fused (OpRecord::MegaMoeFused) -> VJP via megamoe_fused_bwd"]:::teal
    end

    subgraph EXT["External SynOP-Serve (INV-5 One-Way Boundary)"]
        MOE["MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode) | Default false Preserves Fallbacks"]:::warn
    end

    FWD --> ALL
    FWD --> TAPE
    FWD -.->|"INV-5 Public API Only"| MOE
```

:::cards
@card [L1 FUSED MOE] Single-Pass Persistent Fusion
`synop_compute::megamoe` collapses permute, Gate/Up grouped GEMM, SwiGLU, Down grouped GEMM, and weighted combine into `megamoe_fused_fwd` + `megamoe_fused_bwd`, saving `9,984 B` HBM on reference shapes with `7.451e-9` parity vs. unfused.

@card [BLOCK QUANT] `MXFP8` & `NVFP4` Grouped GEMM
`MegaMoeQuantizedWeights` and `quantize_dequantize_block_scaled` pack weights and activations into `MXFP8 (W8A8, block_size=32, 3.556x, rel_l2=0.01027)` and `NVFP4 (W4A4, block_size=16, 5.333x, rel_l2=0.03604)`.

@card [L1.5 EP OVERLAP] 3-Stage Software Pipeline
`EpSymmetricBuffer` + `MegaMoeEpOverlapScheduler` overlap `Dispatch(w)`, `Compute(w-1)`, and `Combine(w-2)` (`8` waves vs. `18` sequential = `2.250x` speedup, `0.750` overlap ratio) with `MXFP8` wire compression (`3,680 B` saved).

@card [AUTOGRAD + SERVE] `Tape` VJP & `MoeDecoderLlm`
`Tape::megamoe_fused` wires exact reverse-mode VJP (`Tape::backward == Tape::grad`), while external `SynOP-Serve` exposes `MoeDecoderLlm::set_megamoe_fused` (`F32` `1.79e-7`, `MXFP8` `cos_sim = 0.999993`) without breaking fallback paths.
:::

:::compare
@col a Unfused Multi-Launch MoE & Synchronous EP
- Launches separate kernels for token permutation, Gate/Up GEMM, SwiGLU, Down GEMM, and unpermute/combine.
- Materializes `[M, H]`, `[M, 2*I]`, `[M, I]`, and `[M, H]` F32 intermediates in HBM (write + read per stage), saturating memory bandwidth.
- Runs Expert-Parallel `All-to-All Dispatch → Local Experts → All-to-All Combine` sequentially (`3 * C` waves for `C` chunks), stalling compute on wire latency.
- Transfers full uncompressed FP32 token hidden vectors over inter-rank links.

@col b SynOP MegaMoE Persistent Fusion & 3-Stage EP Overlap
- **Zero Intermediate HBM**: Persistent CTA tile plan (`MegaMoePersistentPlan`) keeps Gate/Up/SwiGLU/Down intermediates in registers/shared scratch (`hbm_bytes_saved_vs_unfused = 2 * 4 * M * (2H + 3I)`).
- **Block-Scaled Low Precision**: Supports `MXFP8 W8A8` (`3.556x`) and `NVFP4 W4A4` (`5.333x`) for both weights/activations and EP dispatch wire payloads.
- **3-Stage EP Pipelining**: Overlaps `Dispatch(w)`, `Compute(w-1)`, and `Combine(w-2)` into `C + 2` waves (`2.250x` speedup for `6` chunks).
- **Differentiable & `INV-5` Clean**: Exact $O(I)$-scratch fused backward wired to `synop-math::Tape`, plus opt-in `MoeDecoderLlm::set_megamoe_fused` in external `SynOP-Serve`.
:::

---

## 2. Pillar 1: Layer 1 Persistent Fused MoE & Block-Scaled Quantization (`synop_compute::megamoe`)

### 2.1 Persistent CTA Tile Planner & Exact HBM Traffic Elimination

An unfused MoE FFN with $M = T \cdot K$ routed token-expert assignments, hidden dimension $H$, and intermediate dimension $I$ writes and re-reads four global FP32 tensors (`permuted_x [M, H]`, `gate_up [M, 2I]`, `swiglu [M, I]`, `expert_out [M, H]`). `MegaMoePersistentPlan::build(topk_ids, &cfg)` partitions routed tokens per expert into `MegaMoeTileWorkItem` tiles (`expert_id`, `token_start`, `token_len`, `cta_slot`) across `persistent_cta_count` slots and computes the exact HBM traffic eliminated:

$$\text{hbm\_bytes\_saved\_vs\_unfused} = 2 \times 4 \times M \times (2H + 3I)$$

- **`megamoe_fused_fwd`**: Executes `Route/Dispatch → Gate/Up Grouped GEMM → SwiGLU (silu(gate) * up) → Down Grouped GEMM → Weighted Combine` (plus an optional always-active shared expert `(shared_w_gate_up, shared_w_down)` with optional sigmoid gating via `MegaMoeConfig::shared_gate_sigmoid`) and returns `MegaMoeFwdOutput { out, plan }`.
- **Verified Fused Parity**: On the reference validation workload, `megamoe_fused_fwd` eliminates **`hbm_bytes_saved_vs_unfused = 9,984 B`** while matching the unfused reference path to **`max_abs_err = 7.451e-9`**.

### 2.2 Block-Scaled `MXFP8 (W8A8)` & `NVFP4 (W4A4)` Quantization

`MegaMoeQuantMode`, `quantize_dequantize_block_scaled`, and `MegaMoeQuantizedWeights` implement per-block microscaling for both weights (`w_gate_up`, `w_down`) and routed activations:

| `MegaMoeQuantMode` | Format & Codebook | Default `block_size` | Measured Compression vs. FP32 | Measured `rel_l2` Error |
| :--- | :--- | :---: | :---: | :---: |
| **`F32`** | Full IEEE 754 `F32` weights & activations | — | `1.000x` | `0.0` (baseline) |
| **`Mxfp8W8A8`** | OCP FP8 `E4M3FN` (`MXFP8_E4M3FN_MAX = 448.0`) + per-block FP32 scale | `32` | **`3.556x`** | **`0.01027`** |
| **`Nvfp4W4A4`** | NVIDIA `NVFP4 E2M1` (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, 2 elems/byte) + per-block FP32 scale | `16` | **`5.333x`** | **`0.03604`** |

### 2.3 Exact Analytical Fused Backward & CUDA NVRTC Megakernel

- **`megamoe_fused_bwd`**: Recomputes per-assignment `(gate, up, swiglu)` hidden states on the fly in strictly **$O(I)$ scratch memory** (zero `[M, 2*I]` or `[M, I]` global materialization) and accumulates exact analytical gradients `MegaMoeBwdOutput { dx, d_topk_weights, dw_gate_up, dw_down }` in `f64` precision. Central finite-difference verification confirms:
  - **`dx = 2.579e-7`** · **`d_topk_weights = 1.393e-7`** · **`dw_gate_up = 2.551e-7`** · **`dw_down = 1.581e-7`**.
- **CUDA NVRTC Persistent Megakernel (`crates/synop-compute/src/kernels/shaders/megamoe.cu`)**:
  - `synop_megamoe_persistent_fwd_f32`: Single-launch persistent grid executing `Gate/Up → SwiGLU → Down → Weighted Combine` per CTA tile work item.
  - `synop_megamoe_shared_expert_add_f32`: Fuses the optional always-active shared expert residual branch directly into the output tensor.

---

## 3. Pillar 2: Layer 1.5 Expert-Parallel Compute-Communication Overlap (`synop_dist::megamoe_ep`)

`synop-dist::megamoe_ep` (`#![forbid(unsafe_code)]`) extends persistent fused MegaMoE across `ep_world_size` (`1..=64`) Expert-Parallel ranks, each owning `E_local = num_experts / ep_world_size` sharded experts (`[E_local, 2*I, H]` and `[E_local, H, I]`):

- **NVSHMEM-Style `EpSymmetricBuffer`**: Models `ep_world_size` symmetric peer slots per in-flight chunk (`max_inflight_chunks`, default `3`), tracking peer arrival via `ready_mask` (`u64` bitmask) and accounting for `dispatched_bytes`, `combined_bytes`, and `wire_bytes_saved_by_quant` across `EpDispatchedToken` and `EpCombinedToken` transfers.
- **3-Stage Pipeline Overlap Scheduler (`MegaMoeEpOverlapScheduler`)**: Partitions tokens into `chunk_tokens`-sized micro-chunks and schedules concurrent waves (`EpOverlapOp`) of `EpOverlapStage::{DispatchChunk, ComputeExpertChunk, CombineChunk}`:
  - At steady state, wave $w$ concurrently executes **`Dispatch(w)`**, **`Compute(w - 1)`**, and **`Combine(w - 2)`**.
  - For $C$ chunks with ring depth $\ge 3$, total waves shrink from $3C$ sequential waves to $C + 2$ overlapped waves. On the 6-chunk reference workload: **`8` overlapped waves vs. `18` sequential waves** → **`wave_speedup_ratio = 2.250x`** and **`compute_comm_overlap_ratio = 0.750`**.
- **Multi-Rank Parity & Wire Compression (`megamoe_ep_overlapped_all_ranks`)**:
  - `EP=2` and `EP=4` sharded execution matches single-rank (`EP=1`) `megamoe_fused_fwd` within **`max_abs_err = 1.863e-9`**.
  - Enabling `MegaMoeQuantMode::Mxfp8W8A8` compresses dispatched token vectors on the wire before symmetric-buffer transfer, recording **`wire_bytes_saved_by_quant = 3,680 B`** with end-to-end **`rel_l2 = 0.0124`**.

:::tabs group=megamoe-api
@tab [rs-core] Rust (`synop_compute` + `synop_dist` + `synop_math::Tape`)
```rust
use synop_compute::{megamoe_fused_fwd, MegaMoeConfig, MegaMoeQuantMode};
use synop_dist::{megamoe_ep_overlapped_all_ranks, MegaMoeEpConfig, MegaMoeEpOverlapScheduler};
use synop_math::Tape;

// 1. L1 Persistent Fused MoE with MXFP8 W8A8 block-scaled quantization
let mut cfg = MegaMoeConfig::new(8, 2, 128, 256);
cfg.quant_mode = MegaMoeQuantMode::mxfp8_default();
let fwd = megamoe_fused_fwd(&ctx, &x, &topk_ids, &topk_weights, &w_gu, &w_dn, None, None, &cfg)?;
assert!(fwd.plan.hbm_bytes_saved_vs_unfused > 0);

// 2. L1.5 3-Stage EP Overlap (6 chunks -> 8 waves vs 18 sequential, 2.250x speedup)
let ep_cfg = MegaMoeEpConfig::new(4, 8, 2, 128, 256, 4);
let sched = MegaMoeEpOverlapScheduler::build_schedule(24, &ep_cfg)?;
assert_eq!((sched.telemetry.total_waves, sched.telemetry.naive_sequential_waves), (8, 18));
let ep_out = megamoe_ep_overlapped_all_ranks(&ctx, &xs, &ids, &ws, &w_gus, &w_dns, &ep_cfg)?;

// 3. L2 Reverse-Mode Autograd via Tape::megamoe_fused
let y = tape.megamoe_fused(&tx, &topk_ids, &ttw, &tw_gu, &tw_dn, &MegaMoeConfig::new(8, 2, 128, 256))?;
let _ = (ep_out.wire_bytes_saved_by_quant, y.id);
```

@tab [rs-serve] Rust (External `SynOP-Serve` `MoeDecoderLlm`)
```rust
use synop_compute::MegaMoeQuantMode;

// Default is false: preserves existing non-fused and quantized fallback paths
assert!(!moe_model.is_megamoe_fused());

// Enable F32 persistent fused MoE (max_err = 1.79e-7 vs unfused)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::F32);
let logits_f32 = moe_model.forward(&tokens, &mut kv_cache)?;

// Switch to MXFP8 W8A8 block-scaled fused MoE (cos_sim = 0.999993 vs F32)
moe_model.set_megamoe_fused(true, MegaMoeQuantMode::mxfp8_default());
let logits_mxfp8 = moe_model.forward(&tokens, &mut kv_cache)?;
```
:::

---

## 4. Pillar 3: Reverse-Mode Autograd (`synop_math::Tape::megamoe_fused`)

`synop-math` exposes persistent fused MegaMoE as a first-class differentiable operator on `Tape`:

- **`Tape::megamoe_fused(&x, &topk_ids, &topk_weights, &w_gate_up, &w_down, &cfg)`**: Runs `synop_compute::megamoe_fused_fwd` during forward recording and pushes **`OpRecord::MegaMoeFused`** onto the tape whenever any differentiable input (`x`, `topk_weights`, `w_gate_up`, or `w_down`) requires gradients.
- **Exact Reverse-Mode VJP**: During backpropagation, `OpRecord::MegaMoeFused` delegates directly to `synop_compute::megamoe_fused_bwd`, avoiding any `[M, 2*I]` / `[M, I]` activation tape bloat while propagating gradients to all four differentiable leaves.
- **Verified Numerical Precision**:
  - Central finite-difference checks across the full `Tape` graph confirm: **`dx = 5.42e-6`**, **`d_topk_weights = 7.91e-6`**, **`dw_gate_up = 5.10e-6`**, and **`dw_down = 2.43e-6`** (all `< 1e-4`).
  - Full reverse sweep **`Tape::backward`** matches selective **`Tape::grad`** bit-for-bit across all four gradient tensors.

---

## 5. Pillar 4: External `SynOP-Serve` `MoeDecoderLlm` Integration (`INV-5`)

Respecting `INV-5` (keeping model-specific serving loops outside core `SynOP/crates/`), external **`SynOP-Serve`** integrates `synop_compute::megamoe_fused_fwd` into **`MoeDecoderLlm`**:

- **Opt-In Runtime Toggle**: `MoeDecoderLlm::set_megamoe_fused(enabled, quant_mode)` (paired with `is_megamoe_fused()` and `megamoe_quant_mode()`) activates single-pass persistent fused MoE for layers with dense F32 SwiGLU expert weights.
- **Zero Regression on Existing Paths**: The flag defaults to **`false`**, preserving existing non-fused dense MoE and quantized expert fallback paths whenever disabled or whenever a layer uses non-F32/quantized expert storage.
- **Verified Serving Parity**:
  - **`MegaMoeQuantMode::F32`**: End-to-end `MoeDecoderLlm` logits match the unfused MoE path within **`max_err = 1.79e-7`**.
  - **`MegaMoeQuantMode::Mxfp8W8A8 { block_size: 32 }`**: End-to-end `MoeDecoderLlm` logits achieve **`cos_sim = 0.999993`** against the FP32 baseline.

---

## 6. Verification Matrix & Hardware Scope Boundary

| Component / Subsystem | Measured Metric / Invariant | Verification Status |
| :--- | :--- | :--- |
| **L1 `megamoe_fused_fwd` & `MegaMoePersistentPlan`** | `hbm_bytes_saved_vs_unfused = 9,984 B`; `max_abs_err = 7.451e-9` vs. unfused | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 Block-Scaled `MXFP8` & `NVFP4` Quantization** | `MXFP8 (bs=32)`: `3.556x`, `rel_l2 = 0.01027`; `NVFP4 (bs=16)`: `5.333x`, `rel_l2 = 0.03604` | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1 `megamoe_fused_bwd` Analytical Gradients** | Central FD: `dx = 2.579e-7`, `d_topk_weights = 1.393e-7`, `dw_gate_up = 2.551e-7`, `dw_down = 1.581e-7` | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L1.5 `MegaMoeEpOverlapScheduler` & `megamoe_ep_overlapped_all_ranks`** | 6 chunks → `8` vs. `18` waves (`2.250x`, `0.750` overlap); `EP=2/4` vs. `EP=1` `max_abs_err = 1.863e-9`; `MXFP8` wire save `3,680 B` (`rel_l2 = 0.0124`) | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **L2 `synop-math` `Tape::megamoe_fused` (`OpRecord::MegaMoeFused`)** | Central FD: `dx = 5.42e-6`, `d_topk_weights = 7.91e-6`, `dw_gate_up = 5.10e-6`, `dw_down = 2.43e-6`; `Tape::backward == Tape::grad` | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **External `SynOP-Serve` `MoeDecoderLlm::set_megamoe_fused`** | Default `false` preserves fallbacks; `F32` `max_err = 1.79e-7`; `MXFP8 W8A8` `cos_sim = 0.999993` | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **CUDA NVRTC `megamoe.cu` & Multi-GPU NVSHMEM Hardware** | `synop_megamoe_persistent_fwd_f32` & `synop_megamoe_shared_expert_add_f32` statically compiled | **Live GPU NVRTC & Multi-GPU NVSHMEM Benchmarks Pending GPU Availability** |

:::note Verification Scope
All CPU execution paths, analytical finite-difference gradient checks, multi-rank `EP=2/4` parity tests, `Tape::megamoe_fused` autograd checks, and external `SynOP-Serve` `MoeDecoderLlm` integration tests are verified under `CUDA_VISIBLE_DEVICES=`. Live GPU execution of the NVRTC persistent megakernel (`crates/synop-compute/src/kernels/shaders/megamoe.cu`) and multi-GPU NVSHMEM hardware benchmarks remain pending GPU availability.
:::

**Companion Documentation**:
- [03 — Core Stack: HAL, Compute, Autograd, NN & Domains](../guides/03-core-stack-compute-nn-domains.md)
- [04 — Models & High-Throughput Serving](../guides/04-models-and-serving.md)
- [Continuous Batching, Zero-Padding Varlen Packing & YaRN Adaptation](continuous-batching-varlen-and-yarn-adaptation.md)
- [Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
