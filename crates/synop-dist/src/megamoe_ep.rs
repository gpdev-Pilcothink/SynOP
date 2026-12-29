#![forbid(unsafe_code)]

//! MegaMoE Expert Parallelism (EP) Compute-Communication Overlap.
//!
//! Overlaps All-to-All token dispatch, persistent fused local expert GEMM
//! ([`synop_compute::megamoe_fused_fwd`]), and weighted combine across `ep_world_size`
//! Expert-Parallel ranks using micro-chunked 3-stage software pipelining:
//! - [`MegaMoeEpConfig`]: EP sharding, chunking, pipeline depth, and block-scaled wire/compute
//!   quantization configuration (`F32`, `MXFP8 W8A8`, `NVFP4 W4A4`).
//! - [`EpSymmetricBuffer`]: NVSHMEM / symmetric-heap style chunked ring buffer modeling
//!   `ep_world_size` peer slots per chunk with `ready_mask`, byte accounting, and optional
//!   low-precision wire compression.
//! - [`MegaMoeEpOverlapScheduler`]: 3-stage wave scheduler overlapping `Dispatch(w)`,
//!   `Compute(w - 1)`, and `Combine(w - 2)` with exact wave speedup and overlap telemetry.
//! - [`megamoe_ep_overlapped_all_ranks`]: Full multi-rank EP execution across sharded
//!   `[E_local, 2*I, H]` / `[E_local, H, I]` expert weights, matching single-rank (`EP=1`)
//!   `megamoe_fused_fwd` numerically.

use synop_compute::{
    i32_tensor_from_slice, megamoe_fused_fwd, quantize_dequantize_block_scaled, ComputeContext,
    ComputeError, ComputeResult, DenseTensor, MegaMoeConfig, MegaMoeQuantMode,
};
use synop_dtype::ScalarDType;

// ============================================================================
// 1. Expert Parallel Configuration
// ============================================================================

/// Configuration for MegaMoE Expert Parallelism (EP) compute-communication overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MegaMoeEpConfig {
    /// Number of Expert-Parallel ranks (`1..=64`).
    pub ep_world_size: usize,
    /// Total global experts `E` across all EP ranks (`E % ep_world_size == 0`).
    pub num_experts: usize,
    /// Number of routed experts selected per token (`1..=num_experts`).
    pub top_k: usize,
    /// Model hidden dimension `H`.
    pub hidden_dim: usize,
    /// Expert SwiGLU intermediate dimension `I`.
    pub inter_dim: usize,
    /// Micro-chunk size (tokens per rank per pipeline wave) for Dispatch/Compute/Combine overlap.
    pub chunk_tokens: usize,
    /// Ring depth of concurrently in-flight chunks in [`EpSymmetricBuffer`].
    pub max_inflight_chunks: usize,
    /// Precision mode used both for local `megamoe_fused_fwd` and optional FP8/NVFP4 token
    /// wire compression during All-to-All dispatch.
    pub quant_mode: MegaMoeQuantMode,
}

impl MegaMoeEpConfig {
    /// Creates a `MegaMoeEpConfig` with default 3-stage pipeline ring depth (`max_inflight_chunks = 3`)
    /// and `MegaMoeQuantMode::F32`.
    pub const fn new(
        ep_world_size: usize,
        num_experts: usize,
        top_k: usize,
        hidden_dim: usize,
        inter_dim: usize,
        chunk_tokens: usize,
    ) -> Self {
        Self {
            ep_world_size,
            num_experts,
            top_k,
            hidden_dim,
            inter_dim,
            chunk_tokens,
            max_inflight_chunks: 3,
            quant_mode: MegaMoeQuantMode::F32,
        }
    }

    /// Validates all EP topology, sharding, chunking, and quantization invariants.
    pub fn validate(&self) -> ComputeResult<()> {
        if self.ep_world_size == 0 || self.ep_world_size > 64 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeEpConfig::ep_world_size must be in 1..=64",
            ));
        }
        if self.num_experts == 0 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeEpConfig::num_experts must be > 0",
            ));
        }
        if self.num_experts % self.ep_world_size != 0 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeEpConfig::num_experts must be divisible by ep_world_size",
            ));
        }
        if self.top_k == 0 || self.top_k > self.num_experts {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeEpConfig::top_k must be in 1..=num_experts",
            ));
        }
        if self.hidden_dim == 0 || self.inter_dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeEpConfig::hidden_dim and inter_dim must be > 0",
            ));
        }
        if self.chunk_tokens == 0 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeEpConfig::chunk_tokens must be > 0",
            ));
        }
        if self.max_inflight_chunks == 0 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeEpConfig::max_inflight_chunks must be > 0",
            ));
        }
        match self.quant_mode {
            MegaMoeQuantMode::F32 => Ok(()),
            MegaMoeQuantMode::Mxfp8W8A8 { block_size }
            | MegaMoeQuantMode::Nvfp4W4A4 { block_size } => {
                if block_size == 0 {
                    Err(ComputeError::InvalidArgument(
                        "MegaMoeEpConfig::quant_mode block_size must be > 0",
                    ))
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Number of local experts owned by each EP rank (`num_experts / ep_world_size`).
    #[inline]
    pub const fn experts_per_rank(&self) -> usize {
        self.num_experts / self.ep_world_size
    }

    /// EP rank that owns `expert_id` (`expert_id / experts_per_rank()`).
    #[inline]
    pub const fn owner_rank_of_expert(&self, expert_id: usize) -> usize {
        expert_id / self.experts_per_rank()
    }

    /// Local expert index (`0..experts_per_rank()`) within the owning EP rank.
    #[inline]
    pub const fn local_expert_id(&self, expert_id: usize) -> usize {
        expert_id % self.experts_per_rank()
    }

    /// Uncompressed FP32 wire payload bytes for one token hidden vector (`hidden_dim * 4`).
    #[inline]
    pub const fn f32_bytes_per_token(&self) -> u64 {
        (self.hidden_dim as u64) * 4
    }

    /// Actual wire payload bytes per dispatched token under `self.quant_mode`
    /// (packed low-precision elements + per-block FP32 scales).
    #[inline]
    pub const fn wire_bytes_per_token(&self) -> u64 {
        let h = self.hidden_dim;
        match self.quant_mode {
            MegaMoeQuantMode::F32 => (h as u64) * 4,
            MegaMoeQuantMode::Mxfp8W8A8 { block_size } => {
                let bs = if block_size == 0 { 1 } else { block_size };
                let num_blocks = h.div_ceil(bs);
                (h as u64) + (num_blocks as u64) * 4
            }
            MegaMoeQuantMode::Nvfp4W4A4 { block_size } => {
                let bs = if block_size == 0 { 1 } else { block_size };
                let num_blocks = h.div_ceil(bs);
                (h.div_ceil(2) as u64) + (num_blocks as u64) * 4
            }
        }
    }
}

// ============================================================================
// 2. NVSHMEM / Symmetric-Heap Style Chunked Ring Buffer
// ============================================================================

/// Single routed token assignment dispatched across EP ranks through [`EpSymmetricBuffer`].
#[derive(Debug, Clone)]
pub struct EpDispatchedToken {
    pub src_rank: usize,
    pub src_token_idx: usize,
    pub local_expert_id: usize,
    pub weight: f32,
    pub hidden: Vec<f32>,
}

/// Weighted expert output packet returned to the originating rank during EP Combine.
#[derive(Debug, Clone)]
pub struct EpCombinedToken {
    pub src_rank: usize,
    pub src_token_idx: usize,
    pub hidden: Vec<f32>,
}

#[derive(Debug, Clone)]
struct EpRingChunkSlot {
    chunk_id: Option<usize>,
    peer_ready_mask: u64,
    dispatch_inbox: Vec<Vec<EpDispatchedToken>>,
    combine_inbox: Vec<Vec<EpCombinedToken>>,
}

impl EpRingChunkSlot {
    fn new(ep_world_size: usize) -> Self {
        Self {
            chunk_id: None,
            peer_ready_mask: 0,
            dispatch_inbox: vec![Vec::new(); ep_world_size],
            combine_inbox: vec![Vec::new(); ep_world_size],
        }
    }

    fn reset_for_chunk(&mut self, chunk_id: usize) {
        self.chunk_id = Some(chunk_id);
        self.peer_ready_mask = 0;
        for q in &mut self.dispatch_inbox {
            q.clear();
        }
        for q in &mut self.combine_inbox {
            q.clear();
        }
    }
}

/// NVSHMEM / symmetric-heap style chunked ring buffer for Expert-Parallel All-to-All.
///
/// Models `ep_world_size` symmetric peer slots per in-flight chunk, tracking peer arrival
/// completion via `ready_mask`, wire traffic in `dispatched_bytes` / `combined_bytes`,
/// and bandwidth savings in `wire_bytes_saved_by_quant` when block-scaled FP8/NVFP4 token
/// compression is active.
#[derive(Debug, Clone)]
pub struct EpSymmetricBuffer {
    ep_world_size: usize,
    hidden_dim: usize,
    quant_mode: MegaMoeQuantMode,
    f32_bytes_per_tok: u64,
    wire_bytes_per_tok: u64,
    full_world_mask: u64,
    slots: Vec<EpRingChunkSlot>,
    /// Peer arrival completion bitmask for the most recently posted dispatch chunk.
    pub ready_mask: u64,
    /// Cumulative wire bytes transmitted during All-to-All Dispatch.
    pub dispatched_bytes: u64,
    /// Cumulative wire bytes transmitted during All-to-All Combine.
    pub combined_bytes: u64,
    /// Cumulative dispatch wire bytes saved vs FP32 by block-scaled FP8/NVFP4 quantization.
    pub wire_bytes_saved_by_quant: u64,
}

impl EpSymmetricBuffer {
    /// Allocates a symmetric chunked ring buffer sized for `cfg.max_inflight_chunks` chunks.
    pub fn new(cfg: &MegaMoeEpConfig) -> ComputeResult<Self> {
        cfg.validate()?;
        let full_world_mask = if cfg.ep_world_size == 64 {
            u64::MAX
        } else {
            (1u64 << cfg.ep_world_size) - 1
        };
        let slots = (0..cfg.max_inflight_chunks)
            .map(|_| EpRingChunkSlot::new(cfg.ep_world_size))
            .collect();
        Ok(Self {
            ep_world_size: cfg.ep_world_size,
            hidden_dim: cfg.hidden_dim,
            quant_mode: cfg.quant_mode,
            f32_bytes_per_tok: cfg.f32_bytes_per_token(),
            wire_bytes_per_tok: cfg.wire_bytes_per_token(),
            full_world_mask,
            slots,
            ready_mask: 0,
            dispatched_bytes: 0,
            combined_bytes: 0,
            wire_bytes_saved_by_quant: 0,
        })
    }

    #[inline]
    fn slot_index(&self, chunk_id: usize) -> usize {
        chunk_id % self.slots.len()
    }

    /// Posts all outgoing routed tokens from `src_rank` for `chunk_id` into destination peer
    /// symmetric slots, simulating block-scaled FP8/NVFP4 wire compression when enabled.
    pub fn post_dispatch_chunk(
        &mut self,
        chunk_id: usize,
        src_rank: usize,
        outgoing: Vec<(usize, EpDispatchedToken)>,
    ) -> ComputeResult<()> {
        if src_rank >= self.ep_world_size {
            return Err(ComputeError::InvalidArgument(
                "EpSymmetricBuffer::post_dispatch_chunk: src_rank out of range",
            ));
        }

        let slot_idx = self.slot_index(chunk_id);
        let slot = &mut self.slots[slot_idx];
        if slot.chunk_id != Some(chunk_id) {
            slot.reset_for_chunk(chunk_id);
        }

        let f32_per_tok = self.f32_bytes_per_tok;
        let wire_per_tok = self.wire_bytes_per_tok;
        let saved_per_tok = f32_per_tok.saturating_sub(wire_per_tok);
        let quant_mode = self.quant_mode;
        let hidden_dim = self.hidden_dim;
        let ep_world_size = self.ep_world_size;

        for (dst_rank, mut pkt) in outgoing {
            if dst_rank >= ep_world_size {
                return Err(ComputeError::InvalidArgument(
                    "EpSymmetricBuffer::post_dispatch_chunk: dst_rank out of range",
                ));
            }
            if pkt.hidden.len() != hidden_dim {
                return Err(ComputeError::InvalidArgument(
                    "EpSymmetricBuffer::post_dispatch_chunk: token hidden_dim mismatch",
                ));
            }
            if quant_mode != MegaMoeQuantMode::F32 {
                pkt.hidden = quantize_dequantize_block_scaled(&pkt.hidden, quant_mode);
            }
            slot.dispatch_inbox[dst_rank].push(pkt);
            self.dispatched_bytes = self.dispatched_bytes.saturating_add(wire_per_tok);
            self.wire_bytes_saved_by_quant =
                self.wire_bytes_saved_by_quant.saturating_add(saved_per_tok);
        }

        slot.peer_ready_mask |= 1u64 << src_rank;
        self.ready_mask = slot.peer_ready_mask;
        Ok(())
    }

    /// Returns `true` once all `ep_world_size` peer ranks have completed dispatching `chunk_id`.
    #[inline]
    pub fn poll_chunk_ready(&self, chunk_id: usize) -> bool {
        let slot = &self.slots[self.slot_index(chunk_id)];
        slot.chunk_id == Some(chunk_id) && slot.peer_ready_mask == self.full_world_mask
    }

    /// Drains all dispatched tokens addressed to `dst_rank` for `chunk_id`.
    pub fn take_dispatched_for_rank(
        &mut self,
        chunk_id: usize,
        dst_rank: usize,
    ) -> ComputeResult<Vec<EpDispatchedToken>> {
        if dst_rank >= self.ep_world_size {
            return Err(ComputeError::InvalidArgument(
                "EpSymmetricBuffer::take_dispatched_for_rank: dst_rank out of range",
            ));
        }
        let slot_idx = self.slot_index(chunk_id);
        let slot = &mut self.slots[slot_idx];
        if slot.chunk_id != Some(chunk_id) {
            return Err(ComputeError::InvalidArgument(
                "EpSymmetricBuffer::take_dispatched_for_rank: chunk_id not resident in ring slot",
            ));
        }
        Ok(std::mem::take(&mut slot.dispatch_inbox[dst_rank]))
    }

    /// Posts computed weighted expert outputs from `compute_rank` for `chunk_id` back to each
    /// packet's originating `src_rank` combine slot.
    pub fn post_combine_chunk(
        &mut self,
        chunk_id: usize,
        compute_rank: usize,
        outputs: Vec<EpCombinedToken>,
    ) -> ComputeResult<()> {
        if compute_rank >= self.ep_world_size {
            return Err(ComputeError::InvalidArgument(
                "EpSymmetricBuffer::post_combine_chunk: compute_rank out of range",
            ));
        }
        let slot_idx = self.slot_index(chunk_id);
        let slot = &mut self.slots[slot_idx];
        if slot.chunk_id != Some(chunk_id) {
            return Err(ComputeError::InvalidArgument(
                "EpSymmetricBuffer::post_combine_chunk: chunk_id not resident in ring slot",
            ));
        }

        let f32_per_tok = self.f32_bytes_per_tok;
        let hidden_dim = self.hidden_dim;
        let ep_world_size = self.ep_world_size;

        for pkt in outputs {
            if pkt.src_rank >= ep_world_size {
                return Err(ComputeError::InvalidArgument(
                    "EpSymmetricBuffer::post_combine_chunk: packet src_rank out of range",
                ));
            }
            if pkt.hidden.len() != hidden_dim {
                return Err(ComputeError::InvalidArgument(
                    "EpSymmetricBuffer::post_combine_chunk: packet hidden_dim mismatch",
                ));
            }
            slot.combine_inbox[pkt.src_rank].push(pkt);
            self.combined_bytes = self.combined_bytes.saturating_add(f32_per_tok);
        }
        Ok(())
    }

    /// Drains all combined expert output packets destined for `src_rank` in `chunk_id`.
    pub fn drain_combined_for_rank(
        &mut self,
        chunk_id: usize,
        src_rank: usize,
    ) -> ComputeResult<Vec<EpCombinedToken>> {
        if src_rank >= self.ep_world_size {
            return Err(ComputeError::InvalidArgument(
                "EpSymmetricBuffer::drain_combined_for_rank: src_rank out of range",
            ));
        }
        let slot_idx = self.slot_index(chunk_id);
        let slot = &mut self.slots[slot_idx];
        if slot.chunk_id != Some(chunk_id) {
            return Err(ComputeError::InvalidArgument(
                "EpSymmetricBuffer::drain_combined_for_rank: chunk_id not resident in ring slot",
            ));
        }
        Ok(std::mem::take(&mut slot.combine_inbox[src_rank]))
    }
}

// ============================================================================
// 3. 3-Stage Pipeline Overlap Scheduler
// ============================================================================

/// Individual stage executed for a micro-chunk within an overlapped EP wave.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EpOverlapStage {
    DispatchChunk { chunk_id: usize },
    ComputeExpertChunk { chunk_id: usize },
    CombineChunk { chunk_id: usize },
}

/// Concurrent operations scheduled in a single pipeline wave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpOverlapOp {
    pub wave_idx: usize,
    pub stages: Vec<EpOverlapStage>,
}

/// Wave-level compute-communication overlap telemetry compared against naive sequential EP.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpOverlapTelemetry {
    pub num_chunks: usize,
    pub total_waves: usize,
    pub overlapped_waves: usize,
    pub compute_comm_overlap_ratio: f64,
    pub naive_sequential_waves: usize,
    pub wave_speedup_ratio: f64,
}

/// Complete 3-stage software-pipelined schedule and telemetry for MegaMoE EP execution.
#[derive(Debug, Clone, PartialEq)]
pub struct EpOverlapSchedule {
    pub ops: Vec<EpOverlapOp>,
    pub telemetry: EpOverlapTelemetry,
}

/// 3-stage software-pipelined scheduler overlapping `Dispatch(w)`, `Compute(w - 1)`, and
/// `Combine(w - 2)` across micro-chunks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MegaMoeEpOverlapScheduler;

impl MegaMoeEpOverlapScheduler {
    /// Builds an overlapped wave schedule for `total_tokens` partitioned into `chunk_tokens`-sized
    /// micro-chunks, respecting `cfg.max_inflight_chunks`.
    pub fn build_schedule(
        total_tokens: usize,
        cfg: &MegaMoeEpConfig,
    ) -> ComputeResult<EpOverlapSchedule> {
        cfg.validate()?;
        let num_chunks = total_tokens.div_ceil(cfg.chunk_tokens);
        if num_chunks == 0 {
            return Ok(EpOverlapSchedule {
                ops: Vec::new(),
                telemetry: EpOverlapTelemetry {
                    num_chunks: 0,
                    total_waves: 0,
                    overlapped_waves: 0,
                    compute_comm_overlap_ratio: 0.0,
                    naive_sequential_waves: 0,
                    wave_speedup_ratio: 1.0,
                },
            });
        }

        let mut ops = Vec::new();
        match cfg.max_inflight_chunks {
            1 => {
                // Ring depth 1: sequential Dispatch -> Compute -> Combine per chunk.
                for chunk_id in 0..num_chunks {
                    let base = ops.len();
                    ops.push(EpOverlapOp {
                        wave_idx: base,
                        stages: vec![EpOverlapStage::DispatchChunk { chunk_id }],
                    });
                    ops.push(EpOverlapOp {
                        wave_idx: base + 1,
                        stages: vec![EpOverlapStage::ComputeExpertChunk { chunk_id }],
                    });
                    ops.push(EpOverlapOp {
                        wave_idx: base + 2,
                        stages: vec![EpOverlapStage::CombineChunk { chunk_id }],
                    });
                }
            }
            2 => {
                // Ring depth 2: at most 2 chunks live simultaneously; start chunk c at wave 2*c.
                let total_waves = 2 * num_chunks + 1;
                ops.reserve(total_waves);
                for w in 0..total_waves {
                    let mut stages = Vec::with_capacity(2);
                    if w % 2 == 0 && (w / 2) < num_chunks {
                        stages.push(EpOverlapStage::DispatchChunk { chunk_id: w / 2 });
                    }
                    if w >= 1 && (w - 1) % 2 == 0 && ((w - 1) / 2) < num_chunks {
                        stages.push(EpOverlapStage::ComputeExpertChunk {
                            chunk_id: (w - 1) / 2,
                        });
                    }
                    if w >= 2 && (w - 2) % 2 == 0 && ((w - 2) / 2) < num_chunks {
                        stages.push(EpOverlapStage::CombineChunk {
                            chunk_id: (w - 2) / 2,
                        });
                    }
                    if !stages.is_empty() {
                        ops.push(EpOverlapOp {
                            wave_idx: ops.len(),
                            stages,
                        });
                    }
                }
            }
            _ => {
                // Full 3-stage software pipeline:
                // wave w concurrently executes Dispatch(w), Compute(w - 1), Combine(w - 2).
                let total_waves = num_chunks + 2;
                ops.reserve(total_waves);
                for w in 0..total_waves {
                    let mut stages = Vec::with_capacity(3);
                    if w < num_chunks {
                        stages.push(EpOverlapStage::DispatchChunk { chunk_id: w });
                    }
                    if w >= 1 && (w - 1) < num_chunks {
                        stages.push(EpOverlapStage::ComputeExpertChunk { chunk_id: w - 1 });
                    }
                    if w >= 2 && (w - 2) < num_chunks {
                        stages.push(EpOverlapStage::CombineChunk { chunk_id: w - 2 });
                    }
                    ops.push(EpOverlapOp {
                        wave_idx: w,
                        stages,
                    });
                }
            }
        }

        let total_waves = ops.len();
        let overlapped_waves = ops.iter().filter(|op| op.stages.len() >= 2).count();
        let naive_sequential_waves = 3 * num_chunks;
        let compute_comm_overlap_ratio = (overlapped_waves as f64) / (total_waves as f64);
        let wave_speedup_ratio = (naive_sequential_waves as f64) / (total_waves as f64);

        Ok(EpOverlapSchedule {
            ops,
            telemetry: EpOverlapTelemetry {
                num_chunks,
                total_waves,
                overlapped_waves,
                compute_comm_overlap_ratio,
                naive_sequential_waves,
                wave_speedup_ratio,
            },
        })
    }
}

// ============================================================================
// 4. Live Multi-Rank Expert-Parallel Execution
// ============================================================================

/// Output of [`megamoe_ep_overlapped_all_ranks`], containing per-rank outputs, the executed
/// 3-stage overlap schedule, and dispatch/compression telemetry.
pub struct MegaMoeEpAllRanksOutput {
    /// Per-rank output tensors (length = `ep_world_size`, each `[T_r, H]` F32).
    pub rank_outputs: Vec<DenseTensor>,
    /// Executed 3-stage compute-communication overlap schedule and telemetry.
    pub schedule: EpOverlapSchedule,
    /// Total routed `(rank, token, k)` assignments dispatched across all chunks.
    pub total_dispatched_tokens: usize,
    /// Total dispatch wire bytes saved vs FP32 by block-scaled FP8/NVFP4 quantization.
    pub wire_bytes_saved_by_quant: u64,
}

fn read_i32_vec(ctx: &ComputeContext, t: &DenseTensor) -> ComputeResult<Vec<i32>> {
    let raw = t.to_raw_bytes(ctx)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Executes full multi-rank Expert Parallel MegaMoE with chunked symmetric-buffer
/// `Dispatch -> local megamoe_fused_fwd -> Combine` overlap across all `ep_world_size` ranks.
///
/// - `rank_inputs`: length `ep_world_size`, each `[T_r, H]` (`F32`)
/// - `rank_topk_ids`: length `ep_world_size`, each `[T_r, K]` (`I32`, global expert IDs `0..E`)
/// - `rank_topk_weights`: length `ep_world_size`, each `[T_r, K]` (`F32`)
/// - `rank_w_gate_up`: length `ep_world_size`, each `[E_local, 2*I, H]` (`F32`, sharded experts)
/// - `rank_w_down`: length `ep_world_size`, each `[E_local, H, I]` (`F32`, sharded experts)
pub fn megamoe_ep_overlapped_all_ranks(
    ctx: &ComputeContext,
    rank_inputs: &[&DenseTensor],
    rank_topk_ids: &[&DenseTensor],
    rank_topk_weights: &[&DenseTensor],
    rank_w_gate_up: &[&DenseTensor],
    rank_w_down: &[&DenseTensor],
    cfg: &MegaMoeEpConfig,
) -> ComputeResult<MegaMoeEpAllRanksOutput> {
    cfg.validate()?;

    let world = cfg.ep_world_size;
    let e_local = cfg.experts_per_rank();
    let h = cfg.hidden_dim;
    let inter = cfg.inter_dim;
    let k = cfg.top_k;

    if rank_inputs.len() != world
        || rank_topk_ids.len() != world
        || rank_topk_weights.len() != world
        || rank_w_gate_up.len() != world
        || rank_w_down.len() != world
    {
        return Err(ComputeError::InvalidArgument(
            "megamoe_ep_overlapped_all_ranks: all rank slices must have length == ep_world_size",
        ));
    }

    let mut rank_token_counts = Vec::with_capacity(world);
    let mut host_inputs: Vec<Vec<f32>> = Vec::with_capacity(world);
    let mut host_ids: Vec<Vec<i32>> = Vec::with_capacity(world);
    let mut host_weights: Vec<Vec<f32>> = Vec::with_capacity(world);

    for r in 0..world {
        let x = rank_inputs[r];
        let ids = rank_topk_ids[r];
        let weights = rank_topk_weights[r];
        let w_gu = rank_w_gate_up[r];
        let w_dn = rank_w_down[r];

        if x.rank() != 2 || x.dtype() != ScalarDType::F32 || x.dims()[1] != h {
            return Err(ComputeError::InvalidArgument(
                "megamoe_ep_overlapped_all_ranks: rank_inputs[r] must be [T_r, H] F32",
            ));
        }
        let t_r = x.dims()[0];
        if ids.rank() != 2
            || ids.dtype() != ScalarDType::I32
            || ids.dims()[0] != t_r
            || ids.dims()[1] != k
        {
            return Err(ComputeError::InvalidArgument(
                "megamoe_ep_overlapped_all_ranks: rank_topk_ids[r] must be [T_r, K] I32",
            ));
        }
        if weights.rank() != 2
            || weights.dtype() != ScalarDType::F32
            || weights.dims()[0] != t_r
            || weights.dims()[1] != k
        {
            return Err(ComputeError::InvalidArgument(
                "megamoe_ep_overlapped_all_ranks: rank_topk_weights[r] must be [T_r, K] F32",
            ));
        }
        if w_gu.rank() != 3
            || w_gu.dtype() != ScalarDType::F32
            || w_gu.dims()[0] != e_local
            || w_gu.dims()[1] != 2 * inter
            || w_gu.dims()[2] != h
        {
            return Err(ComputeError::InvalidArgument(
                "megamoe_ep_overlapped_all_ranks: rank_w_gate_up[r] must be [E_local, 2*I, H] F32",
            ));
        }
        if w_dn.rank() != 3
            || w_dn.dtype() != ScalarDType::F32
            || w_dn.dims()[0] != e_local
            || w_dn.dims()[1] != h
            || w_dn.dims()[2] != inter
        {
            return Err(ComputeError::InvalidArgument(
                "megamoe_ep_overlapped_all_ranks: rank_w_down[r] must be [E_local, H, I] F32",
            ));
        }

        let x_vec = x.to_f32_vec(ctx)?;
        let ids_vec = read_i32_vec(ctx, ids)?;
        let w_vec = weights.to_f32_vec(ctx)?;

        for &eid in &ids_vec {
            if eid < 0 || (eid as usize) >= cfg.num_experts {
                return Err(ComputeError::InvalidArgument(
                    "megamoe_ep_overlapped_all_ranks: global expert id out of range 0..num_experts",
                ));
            }
        }

        rank_token_counts.push(t_r);
        host_inputs.push(x_vec);
        host_ids.push(ids_vec);
        host_weights.push(w_vec);
    }

    let max_rank_tokens = rank_token_counts.iter().copied().max().unwrap_or(0);
    let schedule = MegaMoeEpOverlapScheduler::build_schedule(max_rank_tokens, cfg)?;
    let mut sym_buf = EpSymmetricBuffer::new(cfg)?;
    let mut rank_accum: Vec<Vec<f32>> = rank_token_counts
        .iter()
        .map(|&t_r| vec![0.0f32; t_r * h])
        .collect();
    let mut total_dispatched_tokens: usize = 0;

    // Each arrived dispatched token represents a single `(local_expert_id, weight)` assignment,
    // so local execution invokes `megamoe_fused_fwd` with `num_experts = E_local` and `top_k = 1`.
    let local_cfg = MegaMoeConfig {
        quant_mode: cfg.quant_mode,
        ..MegaMoeConfig::new(e_local, 1, h, inter)
    };

    for op in &schedule.ops {
        // Execute Combine -> Compute -> Dispatch within the wave so ring slots drained by
        // Combine(w - 2) are cleanly freed before Dispatch(w) writes into its slot.
        for &stage in op.stages.iter().rev() {
            match stage {
                EpOverlapStage::CombineChunk { chunk_id } => {
                    for (src_rank, accum) in rank_accum.iter_mut().enumerate() {
                        let combined = sym_buf.drain_combined_for_rank(chunk_id, src_rank)?;
                        for pkt in combined {
                            let dst_base = pkt.src_token_idx * h;
                            for (dst, &val) in accum[dst_base..dst_base + h]
                                .iter_mut()
                                .zip(pkt.hidden.iter())
                            {
                                *dst += val;
                            }
                        }
                    }
                }
                EpOverlapStage::ComputeExpertChunk { chunk_id } => {
                    if !sym_buf.poll_chunk_ready(chunk_id) {
                        return Err(ComputeError::InvalidArgument(
                            "megamoe_ep_overlapped_all_ranks: chunk not ready before compute stage",
                        ));
                    }
                    for rank in 0..world {
                        let arrived = sym_buf.take_dispatched_for_rank(chunk_id, rank)?;
                        if arrived.is_empty() {
                            sym_buf.post_combine_chunk(chunk_id, rank, Vec::new())?;
                            continue;
                        }

                        let m = arrived.len();
                        let mut local_x_vec = Vec::with_capacity(m * h);
                        let mut local_ids_vec = Vec::with_capacity(m);
                        let mut local_w_vec = Vec::with_capacity(m);
                        for pkt in &arrived {
                            local_x_vec.extend_from_slice(&pkt.hidden);
                            local_ids_vec.push(pkt.local_expert_id as i32);
                            local_w_vec.push(pkt.weight);
                        }

                        let local_x =
                            DenseTensor::from_f32_slice(ctx, &[m as i64, h as i64], &local_x_vec)?;
                        let local_ids =
                            i32_tensor_from_slice(ctx, &[m as i64, 1], &local_ids_vec)?;
                        let local_w =
                            DenseTensor::from_f32_slice(ctx, &[m as i64, 1], &local_w_vec)?;

                        let fwd = megamoe_fused_fwd(
                            ctx,
                            &local_x,
                            &local_ids,
                            &local_w,
                            rank_w_gate_up[rank],
                            rank_w_down[rank],
                            None,
                            None,
                            &local_cfg,
                        )?;
                        let out_f32 = fwd.out.to_f32_vec(ctx)?;

                        let mut combined = Vec::with_capacity(m);
                        for (idx, pkt) in arrived.into_iter().enumerate() {
                            let base = idx * h;
                            combined.push(EpCombinedToken {
                                src_rank: pkt.src_rank,
                                src_token_idx: pkt.src_token_idx,
                                hidden: out_f32[base..base + h].to_vec(),
                            });
                        }
                        sym_buf.post_combine_chunk(chunk_id, rank, combined)?;
                    }
                }
                EpOverlapStage::DispatchChunk { chunk_id } => {
                    let tok_start = chunk_id * cfg.chunk_tokens;
                    for src_rank in 0..world {
                        let t_r = rank_token_counts[src_rank];
                        let tok_end = (tok_start + cfg.chunk_tokens).min(t_r);
                        let mut outgoing = Vec::new();
                        if tok_start < tok_end {
                            outgoing.reserve((tok_end - tok_start) * k);
                            for tok_t in tok_start..tok_end {
                                let x_slice = &host_inputs[src_rank][tok_t * h..(tok_t + 1) * h];
                                for slot_k in 0..k {
                                    let flat_idx = tok_t * k + slot_k;
                                    let global_e = host_ids[src_rank][flat_idx] as usize;
                                    let weight = host_weights[src_rank][flat_idx];
                                    let dst_rank = cfg.owner_rank_of_expert(global_e);
                                    let local_expert_id = cfg.local_expert_id(global_e);
                                    outgoing.push((
                                        dst_rank,
                                        EpDispatchedToken {
                                            src_rank,
                                            src_token_idx: tok_t,
                                            local_expert_id,
                                            weight,
                                            hidden: x_slice.to_vec(),
                                        },
                                    ));
                                }
                            }
                        }
                        total_dispatched_tokens += outgoing.len();
                        sym_buf.post_dispatch_chunk(chunk_id, src_rank, outgoing)?;
                    }
                }
            }
        }
    }

    let mut rank_outputs = Vec::with_capacity(world);
    for (r, accum) in rank_accum.into_iter().enumerate() {
        let t_r = rank_token_counts[r];
        rank_outputs.push(DenseTensor::from_f32_slice(
            ctx,
            &[t_r as i64, h as i64],
            &accum,
        )?);
    }

    Ok(MegaMoeEpAllRanksOutput {
        rank_outputs,
        schedule,
        total_dispatched_tokens,
        wire_bytes_saved_by_quant: sym_buf.wire_bytes_saved_by_quant,
    })
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    #[test]
    fn test_ep_overlap_schedule_reduces_waves_vs_naive() {
        let cfg = MegaMoeEpConfig::new(4, 8, 2, 16, 24, 4);
        // 24 tokens / chunk_tokens=4 -> 6 chunks
        let sched = MegaMoeEpOverlapScheduler::build_schedule(24, &cfg).expect("schedule");
        let t = sched.telemetry;

        println!(
            "[MegaMoE EP Overlap] chunks={}, total_waves={}, naive_waves={}, overlapped_waves={}, overlap_ratio={:.3}, wave_speedup={:.3}x",
            t.num_chunks,
            t.total_waves,
            t.naive_sequential_waves,
            t.overlapped_waves,
            t.compute_comm_overlap_ratio,
            t.wave_speedup_ratio,
        );

        assert_eq!(t.num_chunks, 6);
        assert_eq!(t.total_waves, 8);
        assert_eq!(t.naive_sequential_waves, 18);
        assert!(t.overlapped_waves >= 4, "overlapped_waves = {}", t.overlapped_waves);
        assert!(
            t.wave_speedup_ratio > 2.0,
            "wave_speedup_ratio = {}",
            t.wave_speedup_ratio
        );
        assert!(t.compute_comm_overlap_ratio > 0.5);

        // Verify steady-state wave 2 concurrently overlaps Dispatch(2), Compute(1), Combine(0).
        assert_eq!(
            sched.ops[2].stages,
            vec![
                EpOverlapStage::DispatchChunk { chunk_id: 2 },
                EpOverlapStage::ComputeExpertChunk { chunk_id: 1 },
                EpOverlapStage::CombineChunk { chunk_id: 0 },
            ]
        );
    }

    #[test]
    fn test_megamoe_ep_all_ranks_matches_single_rank_exact() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let (e, k, h, i) = (8usize, 2usize, 16usize, 24usize);

        let w_gu_full_vec = det_vec(e * 2 * i * h, 101, 0.25);
        let w_dn_full_vec = det_vec(e * h * i, 202, 0.25);
        let w_gu_full = DenseTensor::from_f32_slice(
            &ctx,
            &[e as i64, (2 * i) as i64, h as i64],
            &w_gu_full_vec,
        )
        .unwrap();
        let w_dn_full =
            DenseTensor::from_f32_slice(&ctx, &[e as i64, h as i64, i as i64], &w_dn_full_vec)
                .unwrap();

        for (ep_world, rank_tokens) in [(2usize, vec![5usize, 7usize]), (4usize, vec![3usize, 5usize, 2usize, 6usize])] {
            let e_local = e / ep_world;
            let ep_cfg = MegaMoeEpConfig::new(ep_world, e, k, h, i, 2);

            let mut x_tensors = Vec::with_capacity(ep_world);
            let mut id_tensors = Vec::with_capacity(ep_world);
            let mut w_tensors = Vec::with_capacity(ep_world);
            let mut w_gu_shards = Vec::with_capacity(ep_world);
            let mut w_dn_shards = Vec::with_capacity(ep_world);

            let mut all_x = Vec::new();
            let mut all_ids = Vec::new();
            let mut all_w = Vec::new();
            let total_t: usize = rank_tokens.iter().sum();

            for (r, &t_r) in rank_tokens.iter().enumerate() {
                let x_r = det_vec(t_r * h, 300 + (r as u64) * 17, 0.6);
                let mut ids_r = Vec::with_capacity(t_r * k);
                let mut w_r = Vec::with_capacity(t_r * k);
                for tok in 0..t_r {
                    let e0 = ((r * 3 + tok * 5) % e) as i32;
                    let e1 = ((e0 as usize + 3) % e) as i32;
                    ids_r.push(e0);
                    ids_r.push(e1);
                    let p0 = 0.35 + 0.1 * ((tok % 4) as f32);
                    w_r.push(p0);
                    w_r.push(1.0 - p0);
                }

                all_x.extend_from_slice(&x_r);
                all_ids.extend_from_slice(&ids_r);
                all_w.extend_from_slice(&w_r);

                x_tensors.push(
                    DenseTensor::from_f32_slice(&ctx, &[t_r as i64, h as i64], &x_r).unwrap(),
                );
                id_tensors.push(
                    i32_tensor_from_slice(&ctx, &[t_r as i64, k as i64], &ids_r).unwrap(),
                );
                w_tensors.push(
                    DenseTensor::from_f32_slice(&ctx, &[t_r as i64, k as i64], &w_r).unwrap(),
                );

                let gu_stride = 2 * i * h;
                let dn_stride = h * i;
                let gu_slice = &w_gu_full_vec[r * e_local * gu_stride..(r + 1) * e_local * gu_stride];
                let dn_slice = &w_dn_full_vec[r * e_local * dn_stride..(r + 1) * e_local * dn_stride];
                w_gu_shards.push(
                    DenseTensor::from_f32_slice(
                        &ctx,
                        &[e_local as i64, (2 * i) as i64, h as i64],
                        gu_slice,
                    )
                    .unwrap(),
                );
                w_dn_shards.push(
                    DenseTensor::from_f32_slice(
                        &ctx,
                        &[e_local as i64, h as i64, i as i64],
                        dn_slice,
                    )
                    .unwrap(),
                );
            }

            // Single-rank (EP=1) reference via megamoe_fused_fwd
            let x_all_t =
                DenseTensor::from_f32_slice(&ctx, &[total_t as i64, h as i64], &all_x).unwrap();
            let ids_all_t =
                i32_tensor_from_slice(&ctx, &[total_t as i64, k as i64], &all_ids).unwrap();
            let w_all_t =
                DenseTensor::from_f32_slice(&ctx, &[total_t as i64, k as i64], &all_w).unwrap();
            let ref_cfg = MegaMoeConfig::new(e, k, h, i);
            let ref_out = megamoe_fused_fwd(
                &ctx, &x_all_t, &ids_all_t, &w_all_t, &w_gu_full, &w_dn_full, None, None, &ref_cfg,
            )
            .unwrap()
            .out
            .to_f32_vec(&ctx)
            .unwrap();

            // Multi-rank overlapped EP execution
            let x_refs: Vec<&DenseTensor> = x_tensors.iter().collect();
            let id_refs: Vec<&DenseTensor> = id_tensors.iter().collect();
            let w_refs: Vec<&DenseTensor> = w_tensors.iter().collect();
            let gu_refs: Vec<&DenseTensor> = w_gu_shards.iter().collect();
            let dn_refs: Vec<&DenseTensor> = w_dn_shards.iter().collect();

            let ep_out = megamoe_ep_overlapped_all_ranks(
                &ctx, &x_refs, &id_refs, &w_refs, &gu_refs, &dn_refs, &ep_cfg,
            )
            .unwrap();

            assert_eq!(ep_out.rank_outputs.len(), ep_world);
            assert_eq!(ep_out.total_dispatched_tokens, total_t * k);
            assert_eq!(ep_out.wire_bytes_saved_by_quant, 0);

            let mut offset = 0usize;
            let mut max_abs_err = 0.0f32;
            for (r, &t_r) in rank_tokens.iter().enumerate() {
                let got = ep_out.rank_outputs[r].to_f32_vec(&ctx).unwrap();
                let expected = &ref_out[offset * h..(offset + t_r) * h];
                for (&a, &b) in got.iter().zip(expected.iter()) {
                    max_abs_err = max_abs_err.max((a - b).abs());
                }
                offset += t_r;
            }
            println!(
                "[MegaMoE EP={ep_world} exact vs EP=1] total_tokens={total_t}, dispatched={}, waves={}, max_abs_err={max_abs_err:.3e}",
                ep_out.total_dispatched_tokens,
                ep_out.schedule.telemetry.total_waves,
            );
            assert!(
                max_abs_err < 1e-5,
                "EP={ep_world} max_abs_err = {max_abs_err} >= 1e-5"
            );
        }
    }

    #[test]
    fn test_megamoe_ep_quantized_mxfp8_wire_compression() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let (ep_world, e, k, h, i) = (4usize, 8usize, 2usize, 32usize, 32usize);
        let e_local = e / ep_world;
        let rank_tokens = [4usize, 6usize, 4usize, 6usize];
        let total_t: usize = rank_tokens.iter().sum();

        let w_gu_full_vec: Vec<f32> = det_vec(e * 2 * i * h, 501, 0.2)
            .into_iter()
            .map(|v| v + 0.1)
            .collect();
        let w_dn_full_vec: Vec<f32> = det_vec(e * h * i, 602, 0.2)
            .into_iter()
            .map(|v| v + 0.1)
            .collect();
        let w_gu_full = DenseTensor::from_f32_slice(
            &ctx,
            &[e as i64, (2 * i) as i64, h as i64],
            &w_gu_full_vec,
        )
        .unwrap();
        let w_dn_full =
            DenseTensor::from_f32_slice(&ctx, &[e as i64, h as i64, i as i64], &w_dn_full_vec)
                .unwrap();

        let mut x_tensors = Vec::with_capacity(ep_world);
        let mut id_tensors = Vec::with_capacity(ep_world);
        let mut w_tensors = Vec::with_capacity(ep_world);
        let mut w_gu_shards = Vec::with_capacity(ep_world);
        let mut w_dn_shards = Vec::with_capacity(ep_world);

        let mut all_x = Vec::new();
        let mut all_ids = Vec::new();
        let mut all_w = Vec::new();

        for (r, &t_r) in rank_tokens.iter().enumerate() {
            let x_r: Vec<f32> = det_vec(t_r * h, 700 + (r as u64) * 31, 0.5)
                .into_iter()
                .enumerate()
                .map(|(idx, v)| v + 0.4 * ((idx as f32) * 0.17).cos() + 0.35)
                .collect();
            let mut ids_r = Vec::with_capacity(t_r * k);
            let mut w_r = Vec::with_capacity(t_r * k);
            for tok in 0..t_r {
                let e0 = ((r * 2 + tok * 3) % e) as i32;
                let e1 = ((e0 as usize + 5) % e) as i32;
                ids_r.push(e0);
                ids_r.push(e1);
                w_r.push(0.65);
                w_r.push(0.35);
            }

            all_x.extend_from_slice(&x_r);
            all_ids.extend_from_slice(&ids_r);
            all_w.extend_from_slice(&w_r);

            x_tensors.push(
                DenseTensor::from_f32_slice(&ctx, &[t_r as i64, h as i64], &x_r).unwrap(),
            );
            id_tensors.push(
                i32_tensor_from_slice(&ctx, &[t_r as i64, k as i64], &ids_r).unwrap(),
            );
            w_tensors.push(
                DenseTensor::from_f32_slice(&ctx, &[t_r as i64, k as i64], &w_r).unwrap(),
            );

            let gu_stride = 2 * i * h;
            let dn_stride = h * i;
            let gu_slice = &w_gu_full_vec[r * e_local * gu_stride..(r + 1) * e_local * gu_stride];
            let dn_slice = &w_dn_full_vec[r * e_local * dn_stride..(r + 1) * e_local * dn_stride];
            w_gu_shards.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[e_local as i64, (2 * i) as i64, h as i64],
                    gu_slice,
                )
                .unwrap(),
            );
            w_dn_shards.push(
                DenseTensor::from_f32_slice(
                    &ctx,
                    &[e_local as i64, h as i64, i as i64],
                    dn_slice,
                )
                .unwrap(),
            );
        }

        // F32 reference
        let x_all_t =
            DenseTensor::from_f32_slice(&ctx, &[total_t as i64, h as i64], &all_x).unwrap();
        let ids_all_t =
            i32_tensor_from_slice(&ctx, &[total_t as i64, k as i64], &all_ids).unwrap();
        let w_all_t =
            DenseTensor::from_f32_slice(&ctx, &[total_t as i64, k as i64], &all_w).unwrap();
        let ref_cfg = MegaMoeConfig::new(e, k, h, i);
        let ref_out = megamoe_fused_fwd(
            &ctx, &x_all_t, &ids_all_t, &w_all_t, &w_gu_full, &w_dn_full, None, None, &ref_cfg,
        )
        .unwrap()
        .out
        .to_f32_vec(&ctx)
        .unwrap();

        // MXFP8 W8A8 EP execution with wire compression
        let ep_cfg = MegaMoeEpConfig {
            quant_mode: MegaMoeQuantMode::mxfp8_default(),
            ..MegaMoeEpConfig::new(ep_world, e, k, h, i, 2)
        };
        let x_refs: Vec<&DenseTensor> = x_tensors.iter().collect();
        let id_refs: Vec<&DenseTensor> = id_tensors.iter().collect();
        let w_refs: Vec<&DenseTensor> = w_tensors.iter().collect();
        let gu_refs: Vec<&DenseTensor> = w_gu_shards.iter().collect();
        let dn_refs: Vec<&DenseTensor> = w_dn_shards.iter().collect();

        let ep_out = megamoe_ep_overlapped_all_ranks(
            &ctx, &x_refs, &id_refs, &w_refs, &gu_refs, &dn_refs, &ep_cfg,
        )
        .unwrap();

        assert!(
            ep_out.wire_bytes_saved_by_quant > 0,
            "expected positive wire_bytes_saved_by_quant"
        );

        let mut ep_flat = Vec::with_capacity(total_t * h);
        for t in &ep_out.rank_outputs {
            ep_flat.extend(t.to_f32_vec(&ctx).unwrap());
        }
        assert!(ep_flat.iter().all(|v| v.is_finite()));

        let diff_l2 = ep_flat
            .iter()
            .zip(ref_out.iter())
            .map(|(&a, &b)| {
                let d = (a as f64) - (b as f64);
                d * d
            })
            .sum::<f64>()
            .sqrt();
        let ref_l2 = ref_out
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();
        let rel_l2 = diff_l2 / ref_l2.max(1e-12);

        println!(
            "[MegaMoE EP MXFP8 wire compression] wire_bytes_saved_by_quant={} B, rel_l2={:.4}",
            ep_out.wire_bytes_saved_by_quant, rel_l2
        );
        assert!(rel_l2 < 0.05, "MXFP8 EP rel_l2 = {rel_l2} >= 0.05");
    }
}
