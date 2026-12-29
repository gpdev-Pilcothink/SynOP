# Continuous Batching, Zero-Padding Varlen Packing & YaRN Long-Context Adaptation

:::tldr
- **Goal** | Eliminate padding waste in serving and quadratic $[T, T]$ mask/attention memory in long-context training (`32K–128K`) across L1 compute, L3 autograd, L5 pure-inference serving, L6 context-extension training, and external `SynOP-Serve`.
- **4 Core Pillars** | (1) **Zero-Padding Varlen Sequence Packing** (`varlen_pack`, `VarlenBatchPacker`, `ComposableKvCache::attend_varlen_packed_layer` single-kernel fast path with `max_abs_err < 1e-5`); (2) **Online Iteration-Level Continuous Batching** in external `SynOP-Serve` (`LlmModel::forward_varlen_packed`, `UniversalLlmEngine::step_continuous_varlen` + PyO3 bindings, 100% greedy token parity); (3) **7-Variant YaRN / Long-Context RoPE Scaling** (`RopeScalingConfig`, `rope_scaled_varlen_{fwd,bwd}`, auto-loaded via `UniversalHfConfig::parse_rope_scaling()`); (4) **$O(T)$-Memory Document-Packed Training** (`flash_attn_varlen_bwd` CPU + race-free 3-stage CUDA NVRTC, `Tape::{rope_scaled_varlen, flash_attn_varlen}`, `ContextExtensionTrainer`).
- **Verification Scope** | All CPU paths, finite-difference gradients, greedy serving parity, and `32,768`-token $O(T)$ packing invariants are verified under `CUDA_VISIBLE_DEVICES=`. CUDA NVRTC kernels (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`) are statically compiled and checked, pending live GPU execution.
:::

---

## 1. Cross-Layer Architecture (`L1` → `L3` → `L5` → `L6` → External `SynOP-Serve`)

SynOP keeps core crates strictly model-agnostic (`INV-5`, zero training loops in `synop-serve`, zero third-party Rust crates) while unifying ragged sequence packing, long-context RoPE scaling, and $O(T)$-memory varlen attention across inference and training.

```mermaid
flowchart TD
    subgraph L1["L1 synop-compute (Ragged Packing, 7-Variant RoPE & O(T) Varlen FlashAttn)"]
        VP["varlen_pack.rs: VarlenCuSeqlensMeta | pack_varlen_f32 | unpack_varlen_f32 | pack_varlen_slices | gather_varlen_{indices,last_tokens}"]:::teal
        RS["rope_scaling.rs: RopeScalingConfig (7 Variants) | RopeFreqTable::build | yarn_get_mscale | rope_scaled_varlen_{fwd,bwd}"]:::teal
        FA["flash_attn_varlen_bwd: O(T) Streaming CPU + 3-Stage Race-Free CUDA NVRTC (delta -> dq -> dkv, 0 atomicAdd)"]:::copper
        VP --> RS
        RS --> FA
    end

    subgraph L3["L3 synop-math (Reverse-Mode Autograd)"]
        TAPE["Tape::rope_scaled_varlen (OpRecord::RopeScaledVarlen) | Tape::flash_attn_varlen (OpRecord::FlashAttnVarlen)"]:::teal
    end

    subgraph L5["L5 synop-serve (Pure-Inference Varlen Packing & KV Fast Path, INV-5)"]
        PACK["VarlenBatchPacker: pack_step_plan | pack_mixed_inputs -> VarlenPackedBatch (VarlenSeqSlot / VarlenSlotKind)"]:::copper
        CKV["ComposableKvCache::attend_varlen_packed_layer: Single-Kernel Fast Path + Safe Fallback"]:::teal
        PACK --> CKV
    end

    subgraph L6["L6 synop-framework (32K-128K Document-Packed Length Adaptation)"]
        DOC["pack_documents_for_length_adaptation: DocumentPackedBatch (pos reset=0, -100 boundary mask, O(T))"]:::slate
        TRN["ContextExtensionCurriculum (4K->128K ABF+YaRN) -> ContextExtensionTrainer"]:::copper
        DOC --> TRN
    end

    subgraph EXT["External SynOP-Serve (INV-5 One-Way Boundary)"]
        LLM["LlmModel::forward_varlen_packed | StandardDecoderLlm Native Ragged GEMM | UniversalHfConfig::parse_rope_scaling()"]:::warn
        ENG["UniversalLlmEngine: ContinuousBatchConfig | step_continuous_varlen | generate_continuous_varlen_batch (+ PyO3)"]:::warn
        LLM --> ENG
    end

    VP --> PACK
    RS --> TAPE
    FA --> TAPE
    TAPE --> TRN
    CKV -.->|"INV-5 Public API Only"| LLM
    RS -.->|"INV-5 Public API Only"| LLM
```

:::cards
@card [VARLEN PACK] Zero-Padding Ragged Packing
`synop_compute::varlen_pack` + `synop_serve::VarlenBatchPacker` strip padding tokens into `[total_tokens, H]` with cumulative `cu_seqlens`, feeding `ComposableKvCache::attend_varlen_packed_layer`'s single-kernel fast path (`max_abs_err < 1e-5` vs. sequential).

@card [CONT BATCH] Online Continuous Batching (`INV-5`)
External `SynOP-Serve` co-executes chunked prefill + decode in a single ragged GEMM via `LlmModel::forward_varlen_packed` and `UniversalLlmEngine::step_continuous_varlen` (+ PyO3 bindings) with 100% greedy parity and `AutoPrefixCache` hits.

@card [YARN ROPE] 7-Variant Long-Context RoPE
`RopeScalingConfig` (`Standard`, `Linear`, `NtkAware`, `DynamicNtk`, `YaRN`, `Llama3`, `LongRoPE`) provides exact fwd/bwd (`5.65e-5 < 1e-4` across 36 combos) and auto-loads HF `rope_scaling` into Standard, MoE, and DeepSeek MLA LLMs.

@card [O(T) TRAIN] 32K–128K Document-Packed Training
`flash_attn_varlen_bwd` (CPU + race-free 3-stage CUDA NVRTC, zero `atomicAdd`), `Tape::{rope_scaled_varlen, flash_attn_varlen}`, and `ContextExtensionTrainer` eliminate `[T, T]` allocation with `0.000e0` cross-document leakage.
:::

:::compare
@col a Dense Padded Batching & $O(T^2)$ Masking
- Pads every sequence in a batch to `max_seqlen`, wasting linear/FFN FLOPs and HBM bandwidth on pad tokens.
- Separates prefill and decode phases or stalls active decodes behind long incoming prompts.
- Eagerly allocates `[T, T]` causal/document attention masks (at $T = 32{,}768$, an `F32` mask alone consumes `4 GiB` per micro-batch).
- Naive context extrapolation collapses perplexity past `orig_max_pos` without frequency-band scaling.

@col b SynOP Varlen Packing, Continuous Batching & YaRN
- **Zero Padding**: Packs active prefill chunks and decode tokens into `[total_tokens, H]` with `cu_seqlens` metadata (`padding_tokens_saved > 0`).
- **Mixed Iteration Steps**: Co-executes chunked prefill + decode in a single ragged GEMM and single `flash_attn_varlen` call.
- **Strictly $O(T)$ Memory**: Never materializes `[T, T]` masks or score matrices; `cu_seqlens` enforces `0.000e0` cross-document leakage.
- **7-Variant RoPE + Curriculum**: Auto-loads HF `rope_scaling` for serving and adapts models from `4K` to `128K` via staged ABF + YaRN.
:::

---

## 2. Pillar 1: Zero-Padding Varlen Sequence Packing (`L1` & `L5`)

### 2.1 Layer 1 Ragged Packing Primitives (`synop_compute::varlen_pack`)

`synop_compute::varlen_pack` provides `#![forbid(unsafe_code)]` ragged sequence packing, unpacking, and selective token extraction shared across training and serving:

- **`VarlenCuSeqlensMeta`**: Validates per-sequence lengths, builds cumulative offsets `cu_seqlens: Vec<i32>` (`length = num_seqs + 1`), tracks `max_seqlen`, `total_tokens`, and `padding_tokens_saved = num_seqs * max_seqlen - total_tokens`, materializes device `I32` tensors (`to_i32_tensor`), and extracts `last_token_indices()`.
- **`pack_varlen_f32` / `unpack_varlen_f32`**: Strips padding from `[B, max_S, D]` or `[B, max_S, H, D]` F32 tensors into ragged `[total_tokens, D]` / `[total_tokens, H, D]`, and restores dense padded layouts with caller-supplied `pad_value`.
- **`pack_varlen_slices`**: Concatenates heterogeneous `[S_i, ...]` slices along axis `0` into `[total_tokens, ...]` while preserving dtype and device placement.
- **`gather_varlen_indices` & `gather_varlen_last_tokens`**: Selectively extracts only token rows requiring LM-head logits (e.g., decode tokens and final prefill-chunk tokens) before projecting to `[active_outputs, vocab_size]`.

### 2.2 Layer 5 Batch Packing & `ComposableKvCache` Single-Kernel Fast Path (`synop_serve`)

In Layer 5 (`synop_serve`), `VarlenBatchPacker` bridges `ContinuousBatchScheduler`'s `StepSchedulePlan` directly to ragged execution:

- **Descriptors**: `VarlenSlotKind` distinguishes prefill chunks from decode steps; each sequence occupies a `VarlenSeqSlot` inside a `VarlenPackedBatch` built from `VarlenSequenceInput` via `VarlenBatchPacker::pack_step_plan` or `VarlenBatchPacker::pack_mixed_inputs`.
- **`ComposableKvCache::attend_varlen_packed_layer`**:
  1. **Single-Kernel Fast Path**: When the layer uses standard contiguous/paged dense attention without heterogeneous eviction policies, appends new K/V tokens and dispatches **one** `flash_attn_varlen` call across all packed queries and cached keys/values using **bottom-right causal alignment**:
     $$\text{local\_k} \le \text{local\_q} + (k_{\text{len}} - q_{\text{len}})$$
     This single alignment rule handles fresh prefills ($k_{\text{len}} = q_{\text{len}}$), continuation chunked prefills ($k_{\text{len}} > q_{\text{len}} > 1$), and decode tokens ($q_{\text{len}} = 1$) simultaneously in one kernel launch.
  2. **Safe Policy Fallback**: When a mixed batch activates specialized KV policies (`DuoAttention`, `AttentionSink`, `SnapKV`, `FastKV`, or quantized codecs), `attend_varlen_packed_layer` automatically routes through a per-slot fallback path without silently corrupting evicted or quantized caches.
  3. **Verified Parity**: Mixed chunked-prefill + decode batches match sequential per-request attention within **`max_abs_err < 1e-5`**.

---

## 3. Pillar 2: Online Iteration-Level Continuous Batching in External `SynOP-Serve` (`INV-5`)

Respecting `INV-5` (keeping model-specific serving loops outside core `SynOP/crates/`), external **`SynOP-Serve`** wires Layer 1/5 varlen packing directly into multi-request online LLM serving:

- **`LlmModel::forward_varlen_packed`**: Universal trait entrypoint with a safe sequential default for every architecture plus a native **single-GEMM ragged `[total_tokens, H]`** implementation in **`StandardDecoderLlm`** that runs QKV, RoPE, `ComposableKvCache::attend_varlen_packed_layer`, output projection, and SwiGLU MLP over the packed token stream without padding, gathering only logit-producing rows at the LM head.
- **`UniversalLlmEngine` Online Loop**:
  - **Configuration & Telemetry**: `ContinuousBatchConfig` controls token budgets and batch concurrency; `ContinuousBatchTelemetry` records cumulative `padding_tokens_saved`, `mixed_prefill_decode_steps`, and throughput counters; each iteration emits a `ContinuousStepOutcome`.
  - **Lifecycle API (+ PyO3 Python Bindings)**: `submit_continuous_request` enqueues prompts (including mid-flight arrivals while prior requests are decoding), `step_continuous_varlen` executes one iteration-level chunked-prefill + decode step, `take_continuous_output` drains completed sequences, and `generate_continuous_varlen_batch` drives a full batch to completion.
- **Verified Online Parity**: Across heterogeneous prompt lengths `(3, 11, 5, 17)`, dynamic mid-flight request arrivals, and `AutoPrefixCache` hits, continuous varlen serving achieves **100% exact greedy token parity** against single-sequence `generate()` while confirming **`padding_tokens_saved > 0`** and **`mixed_prefill_decode_steps > 0`**.

:::tabs group=varlen-api
@tab [py] Python (`SynOP-Serve` PyO3 Continuous Varlen Batch)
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

## 4. Pillar 3: YaRN & Long-Context RoPE Scaling (7 Variants + Exact Bwd + HF Auto-Load)

`synop_compute::rope_scaling` implements all seven production long-context RoPE frequency-scaling families behind one unified `RopeScalingConfig` enum and `RopeFreqTable::build`:

| Variant (`RopeScalingConfig`) | Parameters | Frequency & Temperature Mechanism |
| :--- | :--- | :--- |
| **`Standard`** | *(none)* | Baseline $\omega_i = \theta^{-2i/d}$, `mscale = 1.0`. |
| **`Linear`** | `factor` | Position Interpolation (Chen et al., 2023): $\omega_i' = \omega_i / s$. |
| **`NtkAware`** | `factor` | Static base scaling $\theta' = \theta \cdot s^{d/(d-2)}$. |
| **`DynamicNtk`** | `factor`, `orig_max_pos` | Activates NTK base scaling dynamically when `active_seq_len > orig_max_pos`. |
| **`YaRN`** | `factor`, `orig_max_pos`, `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim` | NTK-by-parts linear ramp between low/high wavelength bands (`beta_fast = 32`, `beta_slow = 1`) plus attention temperature `yarn_get_mscale` (supports standard YaRN and DeepSeek-V3 `mscale_all_dim`). |
| **`Llama3`** | `factor`, `low_freq_factor`, `high_freq_factor`, `orig_max_pos` | Smooth three-region wavelength-threshold interpolation used by Llama-3.1/3.2/3.3. |
| **`LongRoPE`** | `short_factor`, `long_factor`, `orig_max_pos`, `factor` | Per-dimension evolutionary factors (`short_factor` vs. `long_factor`) + `mscale` (Microsoft LongRoPE / Phi-3). |

### YaRN Temperature & Exact Backward Rotation

`yarn_get_mscale(scale, mscale)` computes the attention temperature multiplier applied symmetrically to rotated query/key magnitudes:

$$\mathrm{mscale}(s, m) = \begin{cases} 1.0 & \text{if } s \le 1.0 \text{ or } m = 0.0 \\ 0.1 \cdot m \cdot \ln(s) + 1.0 & \text{otherwise} \end{cases}$$

For any rotary pair $(x_a, x_b)$ rotated by angle $\phi = p \cdot \omega_i'$ and scaled by $m_{\text{attn}}$, the forward operator `rope_scaled_varlen_fwd` applies $m_{\text{attn}} R(\phi)$, so its exact adjoint in `rope_scaled_varlen_bwd` applies the transpose rotation $m_{\text{attn}} R(-\phi)$—preserving `1.0` pass-through scaling on untouched dimensions `rotary_dim..D` under Partial RoPE:

$$\begin{bmatrix} g_a \\ g_b \end{bmatrix} = m_{\text{attn}} \begin{bmatrix} \cos\phi & \sin\phi \\ -\sin\phi & \cos\phi \end{bmatrix} \begin{bmatrix} dy_a \\ dy_b \end{bmatrix}$$

- **Layout & Shape Coverage**: Supports both **3D ragged `[T, H, D]`** (arbitrary per-token `position_ids` for document boundary resets and continuous batching) and **4D batched `[B, H, S, D]`**, Partial RoPE (`rotary_dim <= D`), and both **NeoX half-split** and **even/odd interleaved** layouts.
- **Gradient Accuracy**: Verified across **36 layout/variant/shape combinations** against central finite differences with max absolute error **`5.65e-5 < 1e-4`**.
- **External `SynOP-Serve` HF Auto-Load**: `UniversalHfConfig::parse_rope_scaling()` parses HuggingFace `config.json` `rope_scaling` dictionaries automatically and injects the active `RopeScalingConfig` into **`StandardDecoderLlm`**, **`MoeDecoderLlm`**, and **`DeepSeekMlaLlm`**.

---

## 5. Pillar 4: $O(T)$-Memory Long-Context Document-Packed Training (`32K–128K`)

### 5.1 $O(T)$ `flash_attn_varlen_bwd` (CPU + Race-Free 3-Stage CUDA NVRTC)

Standard attention backward materializes `[T, T]` score/probability matrices and overflows HBM at `32K–128K`. `synop_compute::flash_attn_varlen_bwd` recomputes attention tiles on the fly from saved log-sum-exp (`lse`) in strictly **$O(T)$ memory**:

- **Streaming CPU Kernel**: Processes each packed sequence `[cu_q[s]..cu_q[s+1])` independently with zero cross-document reads and zero `[T, T]` allocation.
- **Race-Free 3-Stage CUDA NVRTC Pipeline** (**zero `atomicAdd`**, **zero `[T, T]` allocation**):
  1. `synop_flash_attn_varlen_bwd_delta`: Computes $D_i = \sum_d dO_{i,d} \cdot O_{i,d}$ per query token and head.
  2. `synop_flash_attn_varlen_bwd_dq`: Parallelizes over query rows `i`, accumulating $dQ_i$ strictly in thread-local registers.
  3. `synop_flash_attn_varlen_bwd_dkv`: Parallelizes over KV rows `j` (reducing across GQA query-head groups without contention), writing $dK_j, dV_j$ directly with zero atomics.
- **Verified Numerical Precision**: Across **10 combinations** (MHA/GQA, causal/non-causal, heterogeneous `cu_seqlens`, bottom-right alignment), central finite-difference error spans **`5.75e-6` to `4.12e-5`**, with **cross-document gradient isolation = `0.000e0`**.

### 5.2 Reverse-Mode Autograd (`synop_math`)

`synop_math::Tape` exposes both varlen operators as first-class differentiable primitives (`OpRecord::RopeScaledVarlen`, `OpRecord::FlashAttnVarlen`) via **`Tape::rope_scaled_varlen`** and **`Tape::flash_attn_varlen`**:

- End-to-end autograd finite-difference checks confirm **`dq = 2.87e-5`**, **`dk = 5.65e-5`**, and **`dv = 1.25e-5`**.
- Full reverse sweep **`Tape::backward`** matches selective **`Tape::grad`** bit-for-bit across composed `rope_scaled_varlen` → `flash_attn_varlen` graphs.

### 5.3 Layer 6 Length Adaptation (`synop_framework::supervised::context_extension`)

Layer 6 assembles these primitives into an end-to-end `32K–128K` continued-pretraining trainer:

- **`pack_documents_for_length_adaptation`**: Builds `DocumentPackedBatch` in strictly **$O(T)$ host memory** (verified at **`max_seq_len = 32_768`** without allocating any `[T, T]` mask), resetting `position_ids` to `0` at every document boundary and placing **`-100` (`IGNORE_INDEX`)** on every document-end target so next-token loss never bleeds across packed documents.
- **`ContextExtensionCurriculum`**: Manages staged length extension (`4K → 128K`) combining ABF `rope_theta` increases with YaRN (or any of the 7 `RopeScalingConfig` variants), per-stage `lr_scale`, and step budgets.
- **`ContextExtensionTrainer`**: Executes a real `synop_math::Tape` step (`Tape::rope_scaled_varlen` → `Tape::flash_attn_varlen` → boundary-masked cross-entropy → `VerifiedGrads` → `AdamW`/`Sgd`). Live training tests converge cleanly from **`loss 3.6987 → 0.3051`** while proving **`0.00e0` cross-document logit perturbation** when trailing packed documents are mutated.

---

## 6. Verification Matrix & Hardware Scope Boundary

| Component / Subsystem | Measured Metric / Invariant | Verification Status |
| :--- | :--- | :--- |
| **`varlen_pack` + `ComposableKvCache::attend_varlen_packed_layer`** | Mixed prefill + decode vs. sequential `max_abs_err < 1e-5`; safe policy fallback | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **External `SynOP-Serve` `UniversalLlmEngine` Continuous Batching** | 100% greedy token parity on prompts `(3, 11, 5, 17)`, mid-flight arrivals, `AutoPrefixCache`; `padding_tokens_saved > 0`, `mixed_prefill_decode_steps > 0` | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`rope_scaled_varlen_{fwd,bwd}` (7 Variants) & HF `parse_rope_scaling`** | 36-combo central finite-diff max error `5.65e-5 < 1e-4`; auto-load into Standard/MoE/MLA LLMs | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`flash_attn_varlen_bwd` (CPU) & `Tape::{rope_scaled_varlen, flash_attn_varlen}`** | 10-combo finite-diff `5.75e-6 ~ 4.12e-5`; cross-doc grad `0.000e0`; Autograd `dq=2.87e-5`, `dk=5.65e-5`, `dv=1.25e-5`, `backward == grad` | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **`ContextExtensionTrainer` + `pack_documents_for_length_adaptation`** | Strictly $O(T)$ verified at `max_seq_len = 32_768`; loss `3.6987 -> 0.3051`; cross-doc logit diff `0.00e0` | **Verified (CPU, `CUDA_VISIBLE_DEVICES=`)** |
| **CUDA NVRTC Kernels (`rope_scaled_varlen_*`, `synop_flash_attn_varlen_bwd_*`)** | Race-free 3-stage `delta`/`dq`/`dkv` shader sources & Rust launch bindings compile cleanly with zero `atomicAdd` | **Statically Compiled & Checked; Live GPU Execution Pending** |

**Companion Documentation**:
- [03 — Core Stack: HAL, Compute, Autograd, NN & Domains](../guides/03-core-stack-compute-nn-domains.md)
- [04 — Models & High-Throughput Serving](../guides/04-models-and-serving.md)
- [Native CUTLASS 3.x Engine (CuTe + PVT/EVT) & SubCubic-LLM](cutlass-cute-evt-and-subcubic-llm.md)
- [Looped Models & DLoop Acceleration](looped-models-and-dloop-acceleration.md)
