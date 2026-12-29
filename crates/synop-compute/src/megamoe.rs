//! Layer 1 Persistent Fused MegaMoE & Low-Precision Block-Scaled Grouped GEMM Engine.
//!
//! Fuses the entire Mixture-of-Experts FFN pipeline into a single persistent pass:
//! `Route/Dispatch -> Gate/Up Grouped GEMM -> SwiGLU (silu(gate) * up) -> Down Grouped GEMM -> Weighted Combine`
//! (+ optional always-active shared expert), avoiding `[M, H]`, `[M, 2*I]`, `[M, I]`, `[M, H]`
//! intermediate HBM materializations.
//!
//! Includes:
//! - [`MegaMoePersistentPlan`]: persistent CTA tile worklist & exact HBM traffic savings estimator
//! - [`MegaMoeQuantMode`] / [`MegaMoeQuantizedWeights`] / [`quantize_dequantize_block_scaled`]:
//!   block-scaled OCP `MXFP8 (E4M3FN, W8A8)` and NVIDIA `NVFP4 (E2M1, W4A4)` quantization
//! - [`megamoe_fused_fwd`]: CPU persistent tile engine + single-launch CUDA NVRTC megakernel
//! - [`megamoe_fused_bwd`]: exact analytical fused backward with on-the-fly hidden recomputation

use std::sync::OnceLock;

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, LaunchGrid};

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::kernels::cuda_common::{compile_cuda_with_common, launch_grid};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// CUDA NVRTC source for the persistent MegaMoE fused forward megakernel.
pub const MEGAMOE_CUDA_SRC: &str = include_str!("kernels/shaders/megamoe.cu");

/// Maximum finite representable magnitude of OCP FP8 E4M3FN (`(1 + 6/8) * 2^8 = 448.0`).
pub const MXFP8_E4M3FN_MAX: f32 = 448.0;

/// Non-negative representable magnitude codebook for NVFP4 E2M1 (`0..=7`).
pub const NVFP4_E2M1_CODEBOOK: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Maximum finite representable magnitude of NVFP4 E2M1 (`6.0`).
pub const NVFP4_E2M1_MAX: f32 = 6.0;

/// Precision & block-scaling quantization mode for MegaMoE grouped GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MegaMoeQuantMode {
    /// Full FP32 activations and weights.
    F32,
    /// OCP Microscaling FP8 E4M3FN (W8A8), default `block_size = 32`, max = 448.0.
    Mxfp8W8A8 { block_size: usize },
    /// NVIDIA Blackwell NVFP4 E2M1 (W4A4), default `block_size = 16`, codebook `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
    Nvfp4W4A4 { block_size: usize },
}

impl Default for MegaMoeQuantMode {
    fn default() -> Self {
        Self::F32
    }
}

impl MegaMoeQuantMode {
    /// Standard OCP MXFP8 configuration (`block_size = 32`).
    pub const fn mxfp8_default() -> Self {
        Self::Mxfp8W8A8 { block_size: 32 }
    }

    /// Standard NVFP4 configuration (`block_size = 16`).
    pub const fn nvfp4_default() -> Self {
        Self::Nvfp4W4A4 { block_size: 16 }
    }
}

/// Configuration for persistent fused MegaMoE forward/backward execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MegaMoeConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub quant_mode: MegaMoeQuantMode,
    pub persistent_cta_count: usize,
    pub tile_m: usize,
    pub tile_n: usize,
    pub tile_k: usize,
    pub shared_gate_sigmoid: bool,
}

impl MegaMoeConfig {
    /// Creates a `MegaMoeConfig` with standard persistent CTA and tile defaults.
    pub const fn new(
        num_experts: usize,
        top_k: usize,
        hidden_dim: usize,
        inter_dim: usize,
    ) -> Self {
        Self {
            num_experts,
            top_k,
            hidden_dim,
            inter_dim,
            quant_mode: MegaMoeQuantMode::F32,
            persistent_cta_count: 132,
            tile_m: 64,
            tile_n: 64,
            tile_k: 32,
            shared_gate_sigmoid: false,
        }
    }

    /// Validates all shape, routing, tiling, and quantization parameters.
    pub fn validate(&self) -> ComputeResult<()> {
        if self.num_experts == 0 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeConfig::num_experts must be > 0",
            ));
        }
        if self.top_k == 0 || self.top_k > self.num_experts {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeConfig::top_k must be in 1..=num_experts",
            ));
        }
        if self.hidden_dim == 0 || self.inter_dim == 0 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeConfig::hidden_dim and inter_dim must be > 0",
            ));
        }
        if self.persistent_cta_count == 0
            || self.tile_m == 0
            || self.tile_n == 0
            || self.tile_k == 0
        {
            return Err(ComputeError::InvalidArgument(
                "MegaMoeConfig persistent_cta_count and tile dimensions must be > 0",
            ));
        }
        match self.quant_mode {
            MegaMoeQuantMode::F32 => Ok(()),
            MegaMoeQuantMode::Mxfp8W8A8 { block_size }
            | MegaMoeQuantMode::Nvfp4W4A4 { block_size } => {
                if block_size == 0 {
                    Err(ComputeError::InvalidArgument(
                        "MegaMoeQuantMode::block_size must be > 0",
                    ))
                } else {
                    Ok(())
                }
            }
        }
    }
}

/// A single expert-grouped tile work item assigned to a persistent CTA slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MegaMoeTileWorkItem {
    pub expert_id: usize,
    pub token_start: usize,
    pub token_len: usize,
    pub cta_slot: usize,
}

/// Persistent CTA tile schedule and HBM traffic savings summary for MegaMoE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MegaMoePersistentPlan {
    pub expert_counts: Vec<usize>,
    pub expert_offsets: Vec<usize>,
    pub work_items: Vec<MegaMoeTileWorkItem>,
    pub total_assignments: usize,
    /// Exact HBM bytes avoided (write + read) by fusing permute + gate/up + SwiGLU + down + combine
    /// without materializing `[M, H]`, `[M, 2*I]`, `[M, I]`, and `[M, H]` F32 intermediates.
    pub hbm_bytes_saved_vs_unfused: u64,
}

impl MegaMoePersistentPlan {
    /// Builds a persistent CTA tile plan from flattened `[T * K]` routed expert IDs.
    pub fn build(topk_ids: &[i32], cfg: &MegaMoeConfig) -> ComputeResult<Self> {
        cfg.validate()?;
        if topk_ids.len() % cfg.top_k != 0 {
            return Err(ComputeError::InvalidArgument(
                "MegaMoePersistentPlan::build: topk_ids length must be a multiple of top_k",
            ));
        }

        let mut expert_counts = vec![0usize; cfg.num_experts];
        for &eid in topk_ids {
            if eid < 0 || (eid as usize) >= cfg.num_experts {
                return Err(ComputeError::InvalidArgument(
                    "MegaMoePersistentPlan::build: expert id out of range 0..num_experts",
                ));
            }
            expert_counts[eid as usize] += 1;
        }

        let mut expert_offsets = Vec::with_capacity(cfg.num_experts + 1);
        let mut acc = 0usize;
        expert_offsets.push(0);
        for &c in &expert_counts {
            acc += c;
            expert_offsets.push(acc);
        }

        let mut work_items = Vec::new();
        for (expert_id, &count) in expert_counts.iter().enumerate() {
            let mut token_start = 0usize;
            while token_start < count {
                let token_len = (count - token_start).min(cfg.tile_m);
                let cta_slot = work_items.len() % cfg.persistent_cta_count;
                work_items.push(MegaMoeTileWorkItem {
                    expert_id,
                    token_start,
                    token_len,
                    cta_slot,
                });
                token_start += token_len;
            }
        }

        let total_assignments = topk_ids.len();
        // Intermediate F32 tensors avoided:
        //   permuted_x [M, H] + gate_up [M, 2*I] + swiglu [M, I] + expert_out [M, H]
        // = M * (2*H + 3*I) elements; each materialized tensor incurs 1 write + 1 read (2x) in HBM.
        let per_assignment_elems = 2u64 * (cfg.hidden_dim as u64) + 3u64 * (cfg.inter_dim as u64);
        let hbm_bytes_saved_vs_unfused = (total_assignments as u64)
            .saturating_mul(per_assignment_elems)
            .saturating_mul(4u64)
            .saturating_mul(2u64);

        Ok(Self {
            expert_counts,
            expert_offsets,
            work_items,
            total_assignments,
            hbm_bytes_saved_vs_unfused,
        })
    }
}

// ---------------------------------------------------------------------------
// Block-Scaled Quantization Helpers (MXFP8 E4M3FN & NVFP4 E2M1)
// ---------------------------------------------------------------------------

/// Decodes an 8-bit OCP FP8 E4M3FN code into `f32`.
#[inline]
fn e4m3fn_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (mant as f32) * (1.0f32 / 512.0f32) // mant * 2^-9
    } else {
        let shift = (exp as i32) - 7;
        let scale = if shift >= 0 {
            (1u32 << (shift as u32)) as f32
        } else {
            1.0f32 / ((1u32 << ((-shift) as u32)) as f32)
        };
        (1.0f32 + (mant as f32) * 0.125f32) * scale
    };
    sign * mag
}

/// Precomputed sorted non-negative finite magnitudes for E4M3FN codes `0x00..=0x7E`.
fn e4m3fn_mag_table() -> &'static [f32; 127] {
    static TABLE: OnceLock<[f32; 127]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut arr = [0.0f32; 127];
        for (i, slot) in arr.iter_mut().enumerate() {
            *slot = e4m3fn_to_f32(i as u8);
        }
        arr
    })
}

/// Encodes `f32` to the nearest representable finite OCP FP8 E4M3FN byte (round-to-nearest-even).
#[inline]
fn f32_to_e4m3fn(v: f32) -> u8 {
    let sign_bit = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let mag = v.abs();
    if !mag.is_finite() || mag >= MXFP8_E4M3FN_MAX {
        return sign_bit | 0x7Eu8;
    }
    if mag == 0.0 {
        return sign_bit;
    }
    let table = e4m3fn_mag_table();
    let mut lo = 0usize;
    let mut hi = 126usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if table[mid] < mag {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let best = if lo == 0 {
        0
    } else {
        let d_hi = table[lo] - mag;
        let d_lo = mag - table[lo - 1];
        if d_lo < d_hi || (d_lo == d_hi && ((lo - 1) & 1) == 0) {
            lo - 1
        } else {
            lo
        }
    };
    sign_bit | (best as u8)
}

/// Encodes `f32` to a 4-bit NVFP4 E2M1 nibble (`bit 3 = sign`, `bits 2..0 = codebook index`).
#[inline]
fn f32_to_e2m1(v: f32) -> u8 {
    let sign_bit = if v.is_sign_negative() { 0x08u8 } else { 0u8 };
    let mag = v.abs();
    let idx: u8 = if mag <= 0.25 {
        0
    } else if mag < 0.75 {
        1
    } else if mag <= 1.25 {
        2
    } else if mag < 1.75 {
        3
    } else if mag <= 2.5 {
        4
    } else if mag < 3.5 {
        5
    } else if mag <= 5.0 {
        6
    } else {
        7
    };
    sign_bit | idx
}

/// Decodes a 4-bit NVFP4 E2M1 nibble into `f32`.
#[inline]
fn e2m1_to_f32(nibble: u8) -> f32 {
    let sign = if (nibble & 0x08) != 0 { -1.0f32 } else { 1.0f32 };
    sign * NVFP4_E2M1_CODEBOOK[(nibble & 0x07) as usize]
}

/// Applies true block-wise absmax scaling + nearest-representable quantization and dequantization
/// for `F32`, `MXFP8 (E4M3FN)`, or `NVFP4 (E2M1)`.
pub fn quantize_dequantize_block_scaled(vals: &[f32], mode: MegaMoeQuantMode) -> Vec<f32> {
    match mode {
        MegaMoeQuantMode::F32 => vals.to_vec(),
        MegaMoeQuantMode::Mxfp8W8A8 { block_size } => {
            let bs = block_size.max(1);
            let mut out = vec![0.0f32; vals.len()];
            for (src_blk, dst_blk) in vals.chunks(bs).zip(out.chunks_mut(bs)) {
                let mut amax = 0.0f32;
                for &v in src_blk {
                    amax = amax.max(v.abs());
                }
                let scale = if amax > 1e-12 {
                    amax / MXFP8_E4M3FN_MAX
                } else {
                    1.0f32
                };
                let inv_scale = 1.0f32 / scale;
                for (&v, dst) in src_blk.iter().zip(dst_blk.iter_mut()) {
                    let q = f32_to_e4m3fn(v * inv_scale);
                    *dst = e4m3fn_to_f32(q) * scale;
                }
            }
            out
        }
        MegaMoeQuantMode::Nvfp4W4A4 { block_size } => {
            let bs = block_size.max(1);
            let mut out = vec![0.0f32; vals.len()];
            for (src_blk, dst_blk) in vals.chunks(bs).zip(out.chunks_mut(bs)) {
                let mut amax = 0.0f32;
                for &v in src_blk {
                    amax = amax.max(v.abs());
                }
                let scale = if amax > 1e-12 {
                    amax / NVFP4_E2M1_MAX
                } else {
                    1.0f32
                };
                let inv_scale = 1.0f32 / scale;
                for (&v, dst) in src_blk.iter().zip(dst_blk.iter_mut()) {
                    let q = f32_to_e2m1(v * inv_scale);
                    *dst = e2m1_to_f32(q) * scale;
                }
            }
            out
        }
    }
}

fn pack_block_scaled(vals: &[f32], mode: MegaMoeQuantMode) -> ComputeResult<(Vec<u8>, Vec<f32>)> {
    match mode {
        MegaMoeQuantMode::F32 => {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok((bytes, Vec::new()))
        }
        MegaMoeQuantMode::Mxfp8W8A8 { block_size } => {
            if block_size == 0 {
                return Err(ComputeError::InvalidArgument(
                    "Mxfp8W8A8 block_size must be > 0",
                ));
            }
            let num_blocks = vals.len().div_ceil(block_size);
            let mut packed = Vec::with_capacity(vals.len());
            let mut scales = Vec::with_capacity(num_blocks);
            for blk in vals.chunks(block_size) {
                let mut amax = 0.0f32;
                for &v in blk {
                    amax = amax.max(v.abs());
                }
                let scale = if amax > 1e-12 {
                    amax / MXFP8_E4M3FN_MAX
                } else {
                    1.0f32
                };
                let inv_scale = 1.0f32 / scale;
                scales.push(scale);
                for &v in blk {
                    packed.push(f32_to_e4m3fn(v * inv_scale));
                }
            }
            Ok((packed, scales))
        }
        MegaMoeQuantMode::Nvfp4W4A4 { block_size } => {
            if block_size == 0 {
                return Err(ComputeError::InvalidArgument(
                    "Nvfp4W4A4 block_size must be > 0",
                ));
            }
            let num_blocks = vals.len().div_ceil(block_size);
            let mut packed = vec![0u8; vals.len().div_ceil(2)];
            let mut scales = Vec::with_capacity(num_blocks);
            let mut elem_idx = 0usize;
            for blk in vals.chunks(block_size) {
                let mut amax = 0.0f32;
                for &v in blk {
                    amax = amax.max(v.abs());
                }
                let scale = if amax > 1e-12 {
                    amax / NVFP4_E2M1_MAX
                } else {
                    1.0f32
                };
                let inv_scale = 1.0f32 / scale;
                scales.push(scale);
                for &v in blk {
                    let nib = f32_to_e2m1(v * inv_scale) & 0x0F;
                    let byte_idx = elem_idx >> 1;
                    if (elem_idx & 1) == 0 {
                        packed[byte_idx] = nib;
                    } else {
                        packed[byte_idx] |= nib << 4;
                    }
                    elem_idx += 1;
                }
            }
            Ok((packed, scales))
        }
    }
}

fn unpack_block_scaled(
    packed: &[u8],
    scales: &[f32],
    len: usize,
    mode: MegaMoeQuantMode,
) -> Vec<f32> {
    match mode {
        MegaMoeQuantMode::F32 => packed
            .chunks_exact(4)
            .take(len)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        MegaMoeQuantMode::Mxfp8W8A8 { block_size } => {
            let bs = block_size.max(1);
            let mut out = Vec::with_capacity(len);
            for (idx, &q) in packed.iter().take(len).enumerate() {
                let sc = scales[idx / bs];
                out.push(e4m3fn_to_f32(q) * sc);
            }
            out
        }
        MegaMoeQuantMode::Nvfp4W4A4 { block_size } => {
            let bs = block_size.max(1);
            let mut out = Vec::with_capacity(len);
            for idx in 0..len {
                let byte = packed[idx >> 1];
                let nib = if (idx & 1) == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                let sc = scales[idx / bs];
                out.push(e2m1_to_f32(nib) * sc);
            }
            out
        }
    }
}

/// Packed block-scaled expert weights (`w_gate_up` and `w_down`) with per-block F32 scales.
#[derive(Debug, Clone)]
pub struct MegaMoeQuantizedWeights {
    pub mode: MegaMoeQuantMode,
    pub w_gate_up_packed: Vec<u8>,
    pub w_gate_up_scales: Vec<f32>,
    pub w_gate_up_len: usize,
    pub w_down_packed: Vec<u8>,
    pub w_down_scales: Vec<f32>,
    pub w_down_len: usize,
}

impl MegaMoeQuantizedWeights {
    /// Quantizes FP32 expert weights `w_gate_up` and `w_down` into packed low-precision storage.
    pub fn quantize_from_f32(
        w_gate_up: &[f32],
        w_down: &[f32],
        mode: MegaMoeQuantMode,
    ) -> ComputeResult<Self> {
        let (w_gate_up_packed, w_gate_up_scales) = pack_block_scaled(w_gate_up, mode)?;
        let (w_down_packed, w_down_scales) = pack_block_scaled(w_down, mode)?;
        Ok(Self {
            mode,
            w_gate_up_packed,
            w_gate_up_scales,
            w_gate_up_len: w_gate_up.len(),
            w_down_packed,
            w_down_scales,
            w_down_len: w_down.len(),
        })
    }

    /// Returns the total storage compression ratio relative to uncompressed FP32 weights.
    pub fn compression_ratio_vs_f32(&self) -> f64 {
        let f32_bytes = ((self.w_gate_up_len + self.w_down_len) * 4) as f64;
        let stored_bytes = (self.w_gate_up_packed.len()
            + self.w_down_packed.len()
            + (self.w_gate_up_scales.len() + self.w_down_scales.len()) * 4)
            as f64;
        if stored_bytes == 0.0 {
            1.0
        } else {
            f32_bytes / stored_bytes
        }
    }

    /// Dequantizes packed `w_gate_up` back to `Vec<f32>`.
    pub fn dequantize_w_gate_up(&self) -> Vec<f32> {
        unpack_block_scaled(
            &self.w_gate_up_packed,
            &self.w_gate_up_scales,
            self.w_gate_up_len,
            self.mode,
        )
    }

    /// Dequantizes packed `w_down` back to `Vec<f32>`.
    pub fn dequantize_w_down(&self) -> Vec<f32> {
        unpack_block_scaled(
            &self.w_down_packed,
            &self.w_down_scales,
            self.w_down_len,
            self.mode,
        )
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers & CUDA Compilation
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

fn read_i32_vec(ctx: &ComputeContext, t: &DenseTensor) -> ComputeResult<Vec<i32>> {
    let raw = t.to_raw_bytes(ctx)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn compile_megamoe_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, MEGAMOE_CUDA_SRC, entry)
}

fn validate_common_inputs(
    x: &DenseTensor,
    topk_ids: &DenseTensor,
    topk_weights: &DenseTensor,
    w_gate_up: &DenseTensor,
    w_down: &DenseTensor,
    cfg: &MegaMoeConfig,
) -> ComputeResult<usize> {
    cfg.validate()?;
    if x.rank() != 2 || x.dtype() != ScalarDType::F32 {
        return Err(ComputeError::InvalidArgument(
            "MegaMoE expects x[T, H] with dtype F32",
        ));
    }
    let num_tokens = x.dims()[0];
    if x.dims()[1] != cfg.hidden_dim {
        return Err(ComputeError::InvalidArgument(
            "MegaMoE x hidden_dim mismatch with MegaMoeConfig",
        ));
    }
    if topk_ids.rank() != 2
        || topk_ids.dtype() != ScalarDType::I32
        || topk_ids.dims()[0] != num_tokens
        || topk_ids.dims()[1] != cfg.top_k
    {
        return Err(ComputeError::InvalidArgument(
            "MegaMoE expects topk_ids[T, K] with dtype I32",
        ));
    }
    if topk_weights.rank() != 2
        || topk_weights.dtype() != ScalarDType::F32
        || topk_weights.dims()[0] != num_tokens
        || topk_weights.dims()[1] != cfg.top_k
    {
        return Err(ComputeError::InvalidArgument(
            "MegaMoE expects topk_weights[T, K] with dtype F32",
        ));
    }
    if w_gate_up.rank() != 3
        || w_gate_up.dtype() != ScalarDType::F32
        || w_gate_up.dims()[0] != cfg.num_experts
        || w_gate_up.dims()[1] != 2 * cfg.inter_dim
        || w_gate_up.dims()[2] != cfg.hidden_dim
    {
        return Err(ComputeError::InvalidArgument(
            "MegaMoE expects w_gate_up[E, 2*I, H] with dtype F32",
        ));
    }
    if w_down.rank() != 3
        || w_down.dtype() != ScalarDType::F32
        || w_down.dims()[0] != cfg.num_experts
        || w_down.dims()[1] != cfg.hidden_dim
        || w_down.dims()[2] != cfg.inter_dim
    {
        return Err(ComputeError::InvalidArgument(
            "MegaMoE expects w_down[E, H, I] with dtype F32",
        ));
    }
    Ok(num_tokens)
}

// ---------------------------------------------------------------------------
// Single-Pass Persistent Fused Forward
// ---------------------------------------------------------------------------

/// Output of [`megamoe_fused_fwd`], including the fused output tensor and persistent CTA plan.
pub struct MegaMoeFwdOutput {
    pub out: DenseTensor, // [T, H] (F32)
    pub plan: MegaMoePersistentPlan,
}

/// Single-pass MegaMoE fused forward:
/// `Route/Dispatch -> Gate/Up Grouped GEMM -> SwiGLU (silu(gate) * up) -> Down Grouped GEMM -> Weighted Combine`
/// (+ optional always-active shared expert branch).
///
/// - `x`: `[T, H]` (F32)
/// - `topk_ids`: `[T, K]` (I32, values in `0..E`)
/// - `topk_weights`: `[T, K]` (F32)
/// - `w_gate_up`: `[E, 2 * I, H]` (F32; first `I` rows = gate, next `I` rows = up)
/// - `w_down`: `[E, H, I]` (F32)
/// - `shared_w_gate_up`: optional `[2 * I, H]`, `shared_w_down`: optional `[H, I]`
#[allow(clippy::too_many_arguments)]
pub fn megamoe_fused_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    topk_ids: &DenseTensor,
    topk_weights: &DenseTensor,
    w_gate_up: &DenseTensor,
    w_down: &DenseTensor,
    shared_w_gate_up: Option<&DenseTensor>,
    shared_w_down: Option<&DenseTensor>,
    cfg: &MegaMoeConfig,
) -> ComputeResult<MegaMoeFwdOutput> {
    ensure_contiguous!(ctx, x, topk_ids, topk_weights, w_gate_up, w_down);
    ensure_contiguous_opt!(ctx, shared_w_gate_up, shared_w_down);

    let num_tokens = validate_common_inputs(x, topk_ids, topk_weights, w_gate_up, w_down, cfg)?;

    let shared_pair = match (shared_w_gate_up, shared_w_down) {
        (Some(sw_gu), Some(sw_dn)) => {
            if sw_gu.rank() != 2
                || sw_gu.dtype() != ScalarDType::F32
                || sw_gu.dims()[0] != 2 * cfg.inter_dim
                || sw_gu.dims()[1] != cfg.hidden_dim
            {
                return Err(ComputeError::InvalidArgument(
                    "MegaMoE expects shared_w_gate_up[2*I, H] with dtype F32",
                ));
            }
            if sw_dn.rank() != 2
                || sw_dn.dtype() != ScalarDType::F32
                || sw_dn.dims()[0] != cfg.hidden_dim
                || sw_dn.dims()[1] != cfg.inter_dim
            {
                return Err(ComputeError::InvalidArgument(
                    "MegaMoE expects shared_w_down[H, I] with dtype F32",
                ));
            }
            Some((sw_gu, sw_dn))
        }
        (None, None) => None,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "MegaMoE requires both shared_w_gate_up and shared_w_down or neither",
            ));
        }
    };

    let ids_vec = read_i32_vec(ctx, topk_ids)?;
    let plan = MegaMoePersistentPlan::build(&ids_vec, cfg)?;

    if num_tokens == 0 {
        let out = DenseTensor::zeros_f32(ctx, &[0, cfg.hidden_dim as i64])?;
        return Ok(MegaMoeFwdOutput { out, plan });
    }

    // Native CUDA single-launch persistent megakernel path for F32.
    if resolve_dispatch_mode(ctx)? == DomainDispatchMode::NativeCuda
        && cfg.quant_mode == MegaMoeQuantMode::F32
    {
        let out = DenseTensor::zeros_f32(ctx, &[num_tokens as i64, cfg.hidden_dim as i64])?;
        let kern = compile_megamoe_fn(ctx, "synop_megamoe_persistent_fwd_f32")?;
        let grid_x = cfg
            .persistent_cta_count
            .min(plan.total_assignments.max(1)) as u32;
        let bufs: [&dyn DeviceBuffer; 6] = [
            x.buffer(),
            topk_ids.buffer(),
            topk_weights.buffer(),
            w_gate_up.buffer(),
            w_down.buffer(),
            out.buffer(),
        ];
        let scalars = [
            num_tokens as u64,
            cfg.top_k as u64,
            cfg.num_experts as u64,
            cfg.hidden_dim as u64,
            cfg.inter_dim as u64,
        ];
        launch_grid(ctx, &kern, LaunchGrid::new_1d(grid_x, 128), &bufs, &scalars)?;

        if let Some((sw_gu, sw_dn)) = shared_pair {
            let shared_kern = compile_megamoe_fn(ctx, "synop_megamoe_shared_expert_add_f32")?;
            let s_grid_x = cfg.persistent_cta_count.min(num_tokens) as u32;
            let s_bufs: [&dyn DeviceBuffer; 4] = [
                x.buffer(),
                sw_gu.buffer(),
                sw_dn.buffer(),
                out.buffer(),
            ];
            let s_scalars = [
                num_tokens as u64,
                cfg.hidden_dim as u64,
                cfg.inter_dim as u64,
                if cfg.shared_gate_sigmoid { 1u64 } else { 0u64 },
            ];
            launch_grid(
                ctx,
                &shared_kern,
                LaunchGrid::new_1d(s_grid_x, 128),
                &s_bufs,
                &s_scalars,
            )?;
        }

        return Ok(MegaMoeFwdOutput { out, plan });
    }

    // CPU persistent-tile fused forward path (F32, MXFP8 W8A8, NVFP4 W4A4).
    let h_dim = cfg.hidden_dim;
    let i_dim = cfg.inter_dim;
    let top_k = cfg.top_k;
    let x_vec = x.to_f32_vec(ctx)?;
    let w_vec = topk_weights.to_f32_vec(ctx)?;
    let w_gu_raw = w_gate_up.to_f32_vec(ctx)?;
    let w_dn_raw = w_down.to_f32_vec(ctx)?;

    // Build compact expert-grouped index table (no [M, H] / [M, 2*I] / [M, I] materialization).
    let mut write_cursors = plan.expert_offsets[..cfg.num_experts].to_vec();
    let mut grouped_tok = vec![0usize; plan.total_assignments];
    let mut grouped_k = vec![0usize; plan.total_assignments];
    for t in 0..num_tokens {
        for k in 0..top_k {
            let eid = ids_vec[t * top_k + k] as usize;
            let pos = write_cursors[eid];
            grouped_tok[pos] = t;
            grouped_k[pos] = k;
            write_cursors[eid] += 1;
        }
    }

    // Quantize-dequantize weights block-wise when running W8A8 / W4A4.
    let w_gu_eff = if cfg.quant_mode == MegaMoeQuantMode::F32 {
        w_gu_raw
    } else {
        quantize_dequantize_block_scaled(&w_gu_raw, cfg.quant_mode)
    };
    let w_dn_eff = if cfg.quant_mode == MegaMoeQuantMode::F32 {
        w_dn_raw
    } else {
        quantize_dequantize_block_scaled(&w_dn_raw, cfg.quant_mode)
    };

    let mut out_acc = vec![0.0f64; num_tokens * h_dim];
    // Reused O(I) & O(H) scratch buffers (never [M, 2*I] or [M, I]).
    let mut h_scratch_f64 = vec![0.0f64; i_dim];
    let mut h_scratch_f32 = vec![0.0f32; i_dim];
    let mut x_row_q = vec![0.0f32; h_dim];

    let expert_gu_stride = 2 * i_dim * h_dim;
    let expert_dn_stride = h_dim * i_dim;

    for item in &plan.work_items {
        let e = item.expert_id;
        let base_slot = plan.expert_offsets[e] + item.token_start;
        let w_gate = &w_gu_eff[e * expert_gu_stride..e * expert_gu_stride + i_dim * h_dim];
        let w_up = &w_gu_eff
            [e * expert_gu_stride + i_dim * h_dim..(e + 1) * expert_gu_stride];
        let w_dn = &w_dn_eff[e * expert_dn_stride..(e + 1) * expert_dn_stride];

        for local in 0..item.token_len {
            let slot = base_slot + local;
            let tok = grouped_tok[slot];
            let k = grouped_k[slot];
            let route_w = w_vec[tok * top_k + k] as f64;
            let x_src = &x_vec[tok * h_dim..(tok + 1) * h_dim];

            let x_row: &[f32] = if cfg.quant_mode == MegaMoeQuantMode::F32 {
                x_src
            } else {
                let qx = quantize_dequantize_block_scaled(x_src, cfg.quant_mode);
                x_row_q.copy_from_slice(&qx);
                &x_row_q
            };

            // Fused Gate/Up + SwiGLU into O(I) scratch.
            for i in 0..i_dim {
                let wg_row = &w_gate[i * h_dim..(i + 1) * h_dim];
                let wu_row = &w_up[i * h_dim..(i + 1) * h_dim];
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for d in 0..h_dim {
                    let xv = x_row[d] as f64;
                    g_acc += xv * (wg_row[d] as f64);
                    u_acc += xv * (wu_row[d] as f64);
                }
                let h_val = silu_f64(g_acc) * u_acc;
                h_scratch_f64[i] = h_val;
                h_scratch_f32[i] = h_val as f32;
            }

            // Optional W8A8 / W4A4 activation quantization before Down GEMM.
            if cfg.quant_mode != MegaMoeQuantMode::F32 {
                let qh = quantize_dequantize_block_scaled(&h_scratch_f32, cfg.quant_mode);
                for i in 0..i_dim {
                    h_scratch_f64[i] = qh[i] as f64;
                }
            }

            // Fused Down projection + weighted combine into out_acc[tok, :].
            let out_row = &mut out_acc[tok * h_dim..(tok + 1) * h_dim];
            for d in 0..h_dim {
                let wd_row = &w_dn[d * i_dim..(d + 1) * i_dim];
                let mut y_acc = 0.0f64;
                for i in 0..i_dim {
                    y_acc += h_scratch_f64[i] * (wd_row[i] as f64);
                }
                out_row[d] += route_w * y_acc;
            }
        }
    }

    // Optional always-active shared expert branch.
    if let Some((sw_gu_t, sw_dn_t)) = shared_pair {
        let sw_gu_raw = sw_gu_t.to_f32_vec(ctx)?;
        let sw_dn_raw = sw_dn_t.to_f32_vec(ctx)?;
        let sw_gu = if cfg.quant_mode == MegaMoeQuantMode::F32 {
            sw_gu_raw
        } else {
            quantize_dequantize_block_scaled(&sw_gu_raw, cfg.quant_mode)
        };
        let sw_dn = if cfg.quant_mode == MegaMoeQuantMode::F32 {
            sw_dn_raw
        } else {
            quantize_dequantize_block_scaled(&sw_dn_raw, cfg.quant_mode)
        };
        let w_gate = &sw_gu[0..i_dim * h_dim];
        let w_up = &sw_gu[i_dim * h_dim..2 * i_dim * h_dim];

        for tok in 0..num_tokens {
            let x_src = &x_vec[tok * h_dim..(tok + 1) * h_dim];
            let x_row: &[f32] = if cfg.quant_mode == MegaMoeQuantMode::F32 {
                x_src
            } else {
                let qx = quantize_dequantize_block_scaled(x_src, cfg.quant_mode);
                x_row_q.copy_from_slice(&qx);
                &x_row_q
            };
            let gate_scale = if cfg.shared_gate_sigmoid {
                let mean_x: f64 =
                    x_row.iter().map(|&v| v as f64).sum::<f64>() / (h_dim as f64);
                sigmoid_f64(mean_x)
            } else {
                1.0f64
            };

            for i in 0..i_dim {
                let wg_row = &w_gate[i * h_dim..(i + 1) * h_dim];
                let wu_row = &w_up[i * h_dim..(i + 1) * h_dim];
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for d in 0..h_dim {
                    let xv = x_row[d] as f64;
                    g_acc += xv * (wg_row[d] as f64);
                    u_acc += xv * (wu_row[d] as f64);
                }
                let h_val = silu_f64(g_acc) * u_acc;
                h_scratch_f64[i] = h_val;
                h_scratch_f32[i] = h_val as f32;
            }

            if cfg.quant_mode != MegaMoeQuantMode::F32 {
                let qh = quantize_dequantize_block_scaled(&h_scratch_f32, cfg.quant_mode);
                for i in 0..i_dim {
                    h_scratch_f64[i] = qh[i] as f64;
                }
            }

            let out_row = &mut out_acc[tok * h_dim..(tok + 1) * h_dim];
            for d in 0..h_dim {
                let wd_row = &sw_dn[d * i_dim..(d + 1) * i_dim];
                let mut y_acc = 0.0f64;
                for i in 0..i_dim {
                    y_acc += h_scratch_f64[i] * (wd_row[i] as f64);
                }
                out_row[d] += gate_scale * y_acc;
            }
        }
    }

    let out_f32: Vec<f32> = out_acc.into_iter().map(|v| v as f32).collect();
    let out = DenseTensor::from_f32_slice(
        ctx,
        &[num_tokens as i64, h_dim as i64],
        &out_f32,
    )?;
    Ok(MegaMoeFwdOutput { out, plan })
}

// ---------------------------------------------------------------------------
// Exact Fused Backward (Zero [M, 2*I] Global Materialization)
// ---------------------------------------------------------------------------

/// Analytical gradient outputs of [`megamoe_fused_bwd`].
pub struct MegaMoeBwdOutput {
    pub dx: DenseTensor,             // [T, H]
    pub d_topk_weights: DenseTensor, // [T, K]
    pub dw_gate_up: DenseTensor,     // [E, 2 * I, H]
    pub dw_down: DenseTensor,        // [E, H, I]
}

/// Exact analytical fused backward pass for MegaMoE.
///
/// Recomputes per-assignment `(gate, up, swiglu)` hidden states on the fly in `O(I)` scratch
/// memory (zero `[M, 2*I]` / `[M, I]` global materialization) and computes exact gradients
/// `(dx, d_topk_weights, dw_gate_up, dw_down)` in `f64` accumulators.
#[allow(clippy::too_many_arguments)]
pub fn megamoe_fused_bwd(
    ctx: &ComputeContext,
    dout: &DenseTensor,
    x: &DenseTensor,
    topk_ids: &DenseTensor,
    topk_weights: &DenseTensor,
    w_gate_up: &DenseTensor,
    w_down: &DenseTensor,
    cfg: &MegaMoeConfig,
) -> ComputeResult<MegaMoeBwdOutput> {
    ensure_contiguous!(ctx, dout, x, topk_ids, topk_weights, w_gate_up, w_down);

    let num_tokens = validate_common_inputs(x, topk_ids, topk_weights, w_gate_up, w_down, cfg)?;
    if dout.rank() != 2
        || dout.dtype() != ScalarDType::F32
        || dout.dims()[0] != num_tokens
        || dout.dims()[1] != cfg.hidden_dim
    {
        return Err(ComputeError::InvalidArgument(
            "MegaMoE backward expects dout[T, H] with dtype F32",
        ));
    }

    let h_dim = cfg.hidden_dim;
    let i_dim = cfg.inter_dim;
    let top_k = cfg.top_k;
    let num_experts = cfg.num_experts;

    let ids_vec = read_i32_vec(ctx, topk_ids)?;
    // Validate expert IDs via persistent plan builder.
    let _plan = MegaMoePersistentPlan::build(&ids_vec, cfg)?;

    let dout_vec = dout.to_f32_vec(ctx)?;
    let x_vec = x.to_f32_vec(ctx)?;
    let w_vec = topk_weights.to_f32_vec(ctx)?;
    let w_gu_vec = w_gate_up.to_f32_vec(ctx)?;
    let w_dn_vec = w_down.to_f32_vec(ctx)?;

    let mut dx_acc = vec![0.0f64; num_tokens * h_dim];
    let mut d_topk_w_acc = vec![0.0f64; num_tokens * top_k];
    let mut dw_gu_acc = vec![0.0f64; num_experts * 2 * i_dim * h_dim];
    let mut dw_dn_acc = vec![0.0f64; num_experts * h_dim * i_dim];

    // Reused O(I) & O(H) on-the-fly recomputation scratch buffers.
    let mut g_buf = vec![0.0f64; i_dim];
    let mut u_buf = vec![0.0f64; i_dim];
    let mut sig_buf = vec![0.0f64; i_dim];
    let mut silu_buf = vec![0.0f64; i_dim];
    let mut h_buf = vec![0.0f64; i_dim];
    let mut dy_buf = vec![0.0f64; h_dim];

    let expert_gu_stride = 2 * i_dim * h_dim;
    let expert_dn_stride = h_dim * i_dim;

    for tok in 0..num_tokens {
        let x_row = &x_vec[tok * h_dim..(tok + 1) * h_dim];
        let dout_row = &dout_vec[tok * h_dim..(tok + 1) * h_dim];

        for k in 0..top_k {
            let slot = tok * top_k + k;
            let e = ids_vec[slot] as usize;
            let route_w = w_vec[slot] as f64;

            let gu_base = e * expert_gu_stride;
            let w_gate = &w_gu_vec[gu_base..gu_base + i_dim * h_dim];
            let w_up = &w_gu_vec[gu_base + i_dim * h_dim..gu_base + expert_gu_stride];
            let dn_base = e * expert_dn_stride;
            let w_dn = &w_dn_vec[dn_base..dn_base + expert_dn_stride];

            // 1. Recompute gate, up, silu(gate), and h = silu(gate) * up in O(I) scratch.
            for i in 0..i_dim {
                let wg_row = &w_gate[i * h_dim..(i + 1) * h_dim];
                let wu_row = &w_up[i * h_dim..(i + 1) * h_dim];
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for d in 0..h_dim {
                    let xv = x_row[d] as f64;
                    g += xv * (wg_row[d] as f64);
                    u += xv * (wu_row[d] as f64);
                }
                let sig = sigmoid_f64(g);
                let sg = g * sig;
                g_buf[i] = g;
                u_buf[i] = u;
                sig_buf[i] = sig;
                silu_buf[i] = sg;
                h_buf[i] = sg * u;
            }

            // 2. d_topk_weights[tok, k] = dot(dout[tok], y_ek) and dy = route_w * dout[tok].
            let mut dw_route = 0.0f64;
            for d in 0..h_dim {
                let wd_row = &w_dn[d * i_dim..(d + 1) * i_dim];
                let mut y_d = 0.0f64;
                for i in 0..i_dim {
                    y_d += h_buf[i] * (wd_row[i] as f64);
                }
                let dout_d = dout_row[d] as f64;
                dw_route += dout_d * y_d;
                dy_buf[d] = route_w * dout_d;
            }
            d_topk_w_acc[slot] = dw_route;

            // 3. dw_down[e, d, i] += dy[d] * h[i]
            let dw_dn_e = &mut dw_dn_acc[dn_base..dn_base + expert_dn_stride];
            for d in 0..h_dim {
                let dy_d = dy_buf[d];
                let row = &mut dw_dn_e[d * i_dim..(d + 1) * i_dim];
                for i in 0..i_dim {
                    row[i] += dy_d * h_buf[i];
                }
            }

            // 4. dh[i] -> (dg[i], du[i]) -> dw_gate_up and dx.
            let dx_row = &mut dx_acc[tok * h_dim..(tok + 1) * h_dim];
            for i in 0..i_dim {
                let mut dh_i = 0.0f64;
                for d in 0..h_dim {
                    dh_i += dy_buf[d] * (w_dn[d * i_dim + i] as f64);
                }
                let sig = sig_buf[i];
                let g = g_buf[i];
                let dsilu = sig * (1.0 + g * (1.0 - sig));
                let dg = dh_i * u_buf[i] * dsilu;
                let du = dh_i * silu_buf[i];

                let wg_off = gu_base + i * h_dim;
                let wu_off = gu_base + (i_dim + i) * h_dim;
                for d in 0..h_dim {
                    let xv = x_row[d] as f64;
                    dw_gu_acc[wg_off + d] += dg * xv;
                    dw_gu_acc[wu_off + d] += du * xv;
                    dx_row[d] +=
                        dg * (w_gu_vec[wg_off + d] as f64) + du * (w_gu_vec[wu_off + d] as f64);
                }
            }
        }
    }

    let dx_f32: Vec<f32> = dx_acc.into_iter().map(|v| v as f32).collect();
    let d_topk_w_f32: Vec<f32> = d_topk_w_acc.into_iter().map(|v| v as f32).collect();
    let dw_gu_f32: Vec<f32> = dw_gu_acc.into_iter().map(|v| v as f32).collect();
    let dw_dn_f32: Vec<f32> = dw_dn_acc.into_iter().map(|v| v as f32).collect();

    Ok(MegaMoeBwdOutput {
        dx: DenseTensor::from_f32_slice(ctx, &[num_tokens as i64, h_dim as i64], &dx_f32)?,
        d_topk_weights: DenseTensor::from_f32_slice(
            ctx,
            &[num_tokens as i64, top_k as i64],
            &d_topk_w_f32,
        )?,
        dw_gate_up: DenseTensor::from_f32_slice(
            ctx,
            &[num_experts as i64, (2 * i_dim) as i64, h_dim as i64],
            &dw_gu_f32,
        )?,
        dw_down: DenseTensor::from_f32_slice(
            ctx,
            &[num_experts as i64, h_dim as i64, i_dim as i64],
            &dw_dn_f32,
        )?,
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving_attn::i32_tensor_from_slice;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
            out.push(u * scale);
        }
        out
    }

    /// Explicit unfused reference: permute -> gate/up GEMM -> SwiGLU -> down GEMM -> combine
    /// (+ optional shared expert).
    #[allow(clippy::too_many_arguments)]
    fn unfused_moe_reference(
        x: &[f32],
        topk_ids: &[i32],
        topk_weights: &[f32],
        w_gate_up: &[f32],
        w_down: &[f32],
        shared_w_gate_up: Option<&[f32]>,
        shared_w_down: Option<&[f32]>,
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
        inter_dim: usize,
    ) -> Vec<f32> {
        let m = num_tokens * top_k;
        // 1. Materialize permuted_x [M, H]
        let mut perm_x = vec![0.0f32; m * hidden_dim];
        for t in 0..num_tokens {
            for k in 0..top_k {
                let slot = t * top_k + k;
                perm_x[slot * hidden_dim..(slot + 1) * hidden_dim]
                    .copy_from_slice(&x[t * hidden_dim..(t + 1) * hidden_dim]);
            }
        }
        // 2. Materialize gate_up_out [M, 2*I]
        let mut gate_up_out = vec![0.0f32; m * 2 * inter_dim];
        for slot in 0..m {
            let e = topk_ids[slot] as usize;
            let w_e = &w_gate_up[e * 2 * inter_dim * hidden_dim..(e + 1) * 2 * inter_dim * hidden_dim];
            for r in 0..(2 * inter_dim) {
                let mut acc = 0.0f64;
                for d in 0..hidden_dim {
                    acc += (perm_x[slot * hidden_dim + d] as f64) * (w_e[r * hidden_dim + d] as f64);
                }
                gate_up_out[slot * 2 * inter_dim + r] = acc as f32;
            }
        }
        // 3. Materialize swiglu_out [M, I]
        let mut swiglu_out = vec![0.0f32; m * inter_dim];
        for slot in 0..m {
            for i in 0..inter_dim {
                let g = gate_up_out[slot * 2 * inter_dim + i] as f64;
                let u = gate_up_out[slot * 2 * inter_dim + inter_dim + i] as f64;
                swiglu_out[slot * inter_dim + i] = (silu_f64(g) * u) as f32;
            }
        }
        // 4. Materialize expert_out [M, H]
        let mut expert_out = vec![0.0f32; m * hidden_dim];
        for slot in 0..m {
            let e = topk_ids[slot] as usize;
            let wd_e = &w_down[e * hidden_dim * inter_dim..(e + 1) * hidden_dim * inter_dim];
            for d in 0..hidden_dim {
                let mut acc = 0.0f64;
                for i in 0..inter_dim {
                    acc += (swiglu_out[slot * inter_dim + i] as f64)
                        * (wd_e[d * inter_dim + i] as f64);
                }
                expert_out[slot * hidden_dim + d] = acc as f32;
            }
        }
        // 5. Weighted unpermute-combine -> [T, H]
        let mut out = vec![0.0f64; num_tokens * hidden_dim];
        for t in 0..num_tokens {
            for k in 0..top_k {
                let slot = t * top_k + k;
                let w = topk_weights[slot] as f64;
                for d in 0..hidden_dim {
                    out[t * hidden_dim + d] += w * (expert_out[slot * hidden_dim + d] as f64);
                }
            }
        }
        // 6. Optional shared expert
        if let (Some(sw_gu), Some(sw_dn)) = (shared_w_gate_up, shared_w_down) {
            for t in 0..num_tokens {
                let mut h = vec![0.0f64; inter_dim];
                for i in 0..inter_dim {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    for d in 0..hidden_dim {
                        let xv = x[t * hidden_dim + d] as f64;
                        g += xv * (sw_gu[i * hidden_dim + d] as f64);
                        u += xv * (sw_gu[(inter_dim + i) * hidden_dim + d] as f64);
                    }
                    h[i] = silu_f64(g) * u;
                }
                for d in 0..hidden_dim {
                    let mut acc = 0.0f64;
                    for i in 0..inter_dim {
                        acc += h[i] * (sw_dn[d * inter_dim + i] as f64);
                    }
                    out[t * hidden_dim + d] += acc;
                }
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }

    #[test]
    fn test_megamoe_fused_fwd_matches_unfused_reference() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let (t, e, k, h, i) = (6usize, 4usize, 2usize, 16usize, 24usize);
        let cfg = MegaMoeConfig {
            tile_m: 2,
            ..MegaMoeConfig::new(e, k, h, i)
        };

        let x_vec = det_vec(t * h, 101, 0.7);
        let ids_vec: Vec<i32> = vec![0, 2, 1, 3, 2, 0, 3, 1, 0, 1, 2, 3];
        let weights_vec: Vec<f32> = vec![
            0.65, 0.35, 0.80, 0.20, 0.55, 0.45, 0.70, 0.30, 0.60, 0.40, 0.50, 0.50,
        ];
        let w_gu_vec = det_vec(e * 2 * i * h, 202, 0.3);
        let w_dn_vec = det_vec(e * h * i, 303, 0.3);
        let sw_gu_vec = det_vec(2 * i * h, 404, 0.25);
        let sw_dn_vec = det_vec(h * i, 505, 0.25);

        let x = DenseTensor::from_f32_slice(&ctx, &[t as i64, h as i64], &x_vec).unwrap();
        let topk_ids = i32_tensor_from_slice(&ctx, &[t as i64, k as i64], &ids_vec).unwrap();
        let topk_w =
            DenseTensor::from_f32_slice(&ctx, &[t as i64, k as i64], &weights_vec).unwrap();
        let w_gu = DenseTensor::from_f32_slice(
            &ctx,
            &[e as i64, (2 * i) as i64, h as i64],
            &w_gu_vec,
        )
        .unwrap();
        let w_dn =
            DenseTensor::from_f32_slice(&ctx, &[e as i64, h as i64, i as i64], &w_dn_vec).unwrap();
        let sw_gu =
            DenseTensor::from_f32_slice(&ctx, &[(2 * i) as i64, h as i64], &sw_gu_vec).unwrap();
        let sw_dn =
            DenseTensor::from_f32_slice(&ctx, &[h as i64, i as i64], &sw_dn_vec).unwrap();

        let res = megamoe_fused_fwd(
            &ctx,
            &x,
            &topk_ids,
            &topk_w,
            &w_gu,
            &w_dn,
            Some(&sw_gu),
            Some(&sw_dn),
            &cfg,
        )
        .unwrap();

        let fused = res.out.to_f32_vec(&ctx).unwrap();
        let reference = unfused_moe_reference(
            &x_vec,
            &ids_vec,
            &weights_vec,
            &w_gu_vec,
            &w_dn_vec,
            Some(&sw_gu_vec),
            Some(&sw_dn_vec),
            t,
            k,
            h,
            i,
        );

        let mut max_abs_err = 0.0f32;
        for (&a, &b) in fused.iter().zip(reference.iter()) {
            max_abs_err = max_abs_err.max((a - b).abs());
        }
        println!(
            "[MegaMoE fwd vs unfused] max_abs_err = {:.3e}, hbm_bytes_saved_vs_unfused = {} B, work_items = {}",
            max_abs_err,
            res.plan.hbm_bytes_saved_vs_unfused,
            res.plan.work_items.len()
        );
        assert!(max_abs_err < 1e-5, "max_abs_err = {max_abs_err}");
        assert!(res.plan.hbm_bytes_saved_vs_unfused > 0);
        assert_eq!(res.plan.total_assignments, t * k);
        assert_eq!(res.plan.expert_offsets[e], t * k);
    }

    #[test]
    fn test_megamoe_quantized_mxfp8_and_nvfp4_accuracy_and_compression() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let (t, e, k, h, i) = (8usize, 4usize, 2usize, 64usize, 64usize);

        let x_vec: Vec<f32> = det_vec(t * h, 1001, 0.5)
            .into_iter()
            .enumerate()
            .map(|(idx, v)| v + 0.6 * ((idx as f32) * 0.13).cos() + 0.5)
            .collect();
        let ids_vec: Vec<i32> = (0..(t * k)).map(|idx| (idx % e) as i32).collect();
        let weights_vec: Vec<f32> = (0..(t * k))
            .map(|idx| if idx % 2 == 0 { 0.65 } else { 0.35 })
            .collect();
        let w_gu_vec: Vec<f32> = det_vec(e * 2 * i * h, 2002, 0.15)
            .into_iter()
            .map(|v| v + 0.12)
            .collect();
        let w_dn_vec: Vec<f32> = det_vec(e * h * i, 3003, 0.15)
            .into_iter()
            .map(|v| v + 0.12)
            .collect();

        let x = DenseTensor::from_f32_slice(&ctx, &[t as i64, h as i64], &x_vec).unwrap();
        let topk_ids = i32_tensor_from_slice(&ctx, &[t as i64, k as i64], &ids_vec).unwrap();
        let topk_w =
            DenseTensor::from_f32_slice(&ctx, &[t as i64, k as i64], &weights_vec).unwrap();
        let w_gu = DenseTensor::from_f32_slice(
            &ctx,
            &[e as i64, (2 * i) as i64, h as i64],
            &w_gu_vec,
        )
        .unwrap();
        let w_dn =
            DenseTensor::from_f32_slice(&ctx, &[e as i64, h as i64, i as i64], &w_dn_vec).unwrap();

        let cfg_f32 = MegaMoeConfig::new(e, k, h, i);
        let ref_out = megamoe_fused_fwd(
            &ctx, &x, &topk_ids, &topk_w, &w_gu, &w_dn, None, None, &cfg_f32,
        )
        .unwrap()
        .out
        .to_f32_vec(&ctx)
        .unwrap();
        let ref_norm: f64 = ref_out
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt();

        // 1. MXFP8 (W8A8, block_size=32)
        let mode_fp8 = MegaMoeQuantMode::mxfp8_default();
        let qw_fp8 = MegaMoeQuantizedWeights::quantize_from_f32(&w_gu_vec, &w_dn_vec, mode_fp8)
            .unwrap();
        let comp_fp8 = qw_fp8.compression_ratio_vs_f32();
        let cfg_fp8 = MegaMoeConfig {
            quant_mode: mode_fp8,
            ..cfg_f32
        };
        let out_fp8 = megamoe_fused_fwd(
            &ctx, &x, &topk_ids, &topk_w, &w_gu, &w_dn, None, None, &cfg_fp8,
        )
        .unwrap()
        .out
        .to_f32_vec(&ctx)
        .unwrap();
        assert!(out_fp8.iter().all(|v| v.is_finite()));
        let rel_l2_fp8 = out_fp8
            .iter()
            .zip(ref_out.iter())
            .map(|(&a, &b)| {
                let d = (a as f64) - (b as f64);
                d * d
            })
            .sum::<f64>()
            .sqrt()
            / ref_norm;

        // 2. NVFP4 (W4A4, block_size=16)
        let mode_fp4 = MegaMoeQuantMode::nvfp4_default();
        let qw_fp4 = MegaMoeQuantizedWeights::quantize_from_f32(&w_gu_vec, &w_dn_vec, mode_fp4)
            .unwrap();
        let comp_fp4 = qw_fp4.compression_ratio_vs_f32();
        let cfg_fp4 = MegaMoeConfig {
            quant_mode: mode_fp4,
            ..cfg_f32
        };
        let out_fp4 = megamoe_fused_fwd(
            &ctx, &x, &topk_ids, &topk_w, &w_gu, &w_dn, None, None, &cfg_fp4,
        )
        .unwrap()
        .out
        .to_f32_vec(&ctx)
        .unwrap();
        assert!(out_fp4.iter().all(|v| v.is_finite()));
        let rel_l2_fp4 = out_fp4
            .iter()
            .zip(ref_out.iter())
            .map(|(&a, &b)| {
                let d = (a as f64) - (b as f64);
                d * d
            })
            .sum::<f64>()
            .sqrt()
            / ref_norm;

        println!(
            "[MegaMoE Quant] MXFP8: compression={:.3}x, rel_l2={:.5} | NVFP4: compression={:.3}x, rel_l2={:.5}",
            comp_fp8, rel_l2_fp8, comp_fp4, rel_l2_fp4
        );
        assert!(comp_fp8 > 3.5, "MXFP8 compression = {comp_fp8}");
        assert!(rel_l2_fp8 < 0.03, "MXFP8 rel_l2 = {rel_l2_fp8}");
        assert!(comp_fp4 > 5.0, "NVFP4 compression = {comp_fp4}");
        assert!(rel_l2_fp4 < 0.15, "NVFP4 rel_l2 = {rel_l2_fp4}");
    }

    #[test]
    fn test_megamoe_fused_bwd_central_finite_diff() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let (t, e, k, h, i) = (4usize, 3usize, 2usize, 8usize, 10usize);
        let cfg = MegaMoeConfig::new(e, k, h, i);

        let x_vec = det_vec(t * h, 11, 0.5);
        let ids_vec: Vec<i32> = vec![0, 1, 1, 2, 2, 0, 0, 2];
        let weights_vec: Vec<f32> = vec![0.6, 0.4, 0.7, 0.3, 0.55, 0.45, 0.8, 0.2];
        let w_gu_vec = det_vec(e * 2 * i * h, 22, 0.35);
        let w_dn_vec = det_vec(e * h * i, 33, 0.35);
        let dout_vec = det_vec(t * h, 44, 0.5);

        let x = DenseTensor::from_f32_slice(&ctx, &[t as i64, h as i64], &x_vec).unwrap();
        let topk_ids = i32_tensor_from_slice(&ctx, &[t as i64, k as i64], &ids_vec).unwrap();
        let topk_w =
            DenseTensor::from_f32_slice(&ctx, &[t as i64, k as i64], &weights_vec).unwrap();
        let w_gu = DenseTensor::from_f32_slice(
            &ctx,
            &[e as i64, (2 * i) as i64, h as i64],
            &w_gu_vec,
        )
        .unwrap();
        let w_dn =
            DenseTensor::from_f32_slice(&ctx, &[e as i64, h as i64, i as i64], &w_dn_vec).unwrap();
        let dout = DenseTensor::from_f32_slice(&ctx, &[t as i64, h as i64], &dout_vec).unwrap();

        let bwd = megamoe_fused_bwd(
            &ctx, &dout, &x, &topk_ids, &topk_w, &w_gu, &w_dn, &cfg,
        )
        .unwrap();
        let dx_ana = bwd.dx.to_f32_vec(&ctx).unwrap();
        let dw_route_ana = bwd.d_topk_weights.to_f32_vec(&ctx).unwrap();
        let dw_gu_ana = bwd.dw_gate_up.to_f32_vec(&ctx).unwrap();
        let dw_dn_ana = bwd.dw_down.to_f32_vec(&ctx).unwrap();

        let loss_fn = |xv: &[f32], wv: &[f32], guv: &[f32], dnv: &[f32]| -> f64 {
            let xt = DenseTensor::from_f32_slice(&ctx, &[t as i64, h as i64], xv).unwrap();
            let wt = DenseTensor::from_f32_slice(&ctx, &[t as i64, k as i64], wv).unwrap();
            let gut = DenseTensor::from_f32_slice(
                &ctx,
                &[e as i64, (2 * i) as i64, h as i64],
                guv,
            )
            .unwrap();
            let dnt =
                DenseTensor::from_f32_slice(&ctx, &[e as i64, h as i64, i as i64], dnv).unwrap();
            let out = megamoe_fused_fwd(
                &ctx, &xt, &topk_ids, &wt, &gut, &dnt, None, None, &cfg,
            )
            .unwrap()
            .out
            .to_f32_vec(&ctx)
            .unwrap();
            out.iter()
                .zip(dout_vec.iter())
                .map(|(&o, &g)| (o as f64) * (g as f64))
                .sum()
        };

        let eps = 1e-3f32;
        let denom = 2.0 * (eps as f64);

        // 1. dx
        let mut max_err_dx = 0.0f64;
        for idx in 0..x_vec.len() {
            let mut xp = x_vec.clone();
            let mut xm = x_vec.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let num = (loss_fn(&xp, &weights_vec, &w_gu_vec, &w_dn_vec)
                - loss_fn(&xm, &weights_vec, &w_gu_vec, &w_dn_vec))
                / denom;
            max_err_dx = max_err_dx.max((num - dx_ana[idx] as f64).abs());
        }

        // 2. d_topk_weights
        let mut max_err_dw_route = 0.0f64;
        for idx in 0..weights_vec.len() {
            let mut wp = weights_vec.clone();
            let mut wm = weights_vec.clone();
            wp[idx] += eps;
            wm[idx] -= eps;
            let num = (loss_fn(&x_vec, &wp, &w_gu_vec, &w_dn_vec)
                - loss_fn(&x_vec, &wm, &w_gu_vec, &w_dn_vec))
                / denom;
            max_err_dw_route = max_err_dw_route.max((num - dw_route_ana[idx] as f64).abs());
        }

        // 3. dw_gate_up (check full tensor)
        let mut max_err_dw_gu = 0.0f64;
        for idx in 0..w_gu_vec.len() {
            let mut gp = w_gu_vec.clone();
            let mut gm = w_gu_vec.clone();
            gp[idx] += eps;
            gm[idx] -= eps;
            let num = (loss_fn(&x_vec, &weights_vec, &gp, &w_dn_vec)
                - loss_fn(&x_vec, &weights_vec, &gm, &w_dn_vec))
                / denom;
            max_err_dw_gu = max_err_dw_gu.max((num - dw_gu_ana[idx] as f64).abs());
        }

        // 4. dw_down (check full tensor)
        let mut max_err_dw_dn = 0.0f64;
        for idx in 0..w_dn_vec.len() {
            let mut dp = w_dn_vec.clone();
            let mut dm = w_dn_vec.clone();
            dp[idx] += eps;
            dm[idx] -= eps;
            let num = (loss_fn(&x_vec, &weights_vec, &w_gu_vec, &dp)
                - loss_fn(&x_vec, &weights_vec, &w_gu_vec, &dm))
                / denom;
            max_err_dw_dn = max_err_dw_dn.max((num - dw_dn_ana[idx] as f64).abs());
        }

        println!(
            "[MegaMoE bwd finite-diff] dx={:.3e}, d_topk_w={:.3e}, dw_gate_up={:.3e}, dw_down={:.3e}",
            max_err_dx, max_err_dw_route, max_err_dw_gu, max_err_dw_dn
        );
        assert!(max_err_dx < 1e-4, "max_err_dx = {max_err_dx}");
        assert!(
            max_err_dw_route < 1e-4,
            "max_err_dw_route = {max_err_dw_route}"
        );
        assert!(max_err_dw_gu < 1e-4, "max_err_dw_gu = {max_err_dw_gu}");
        assert!(max_err_dw_dn < 1e-4, "max_err_dw_dn = {max_err_dw_dn}");
    }
}
