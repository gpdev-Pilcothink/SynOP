#![forbid(unsafe_code)]
//! Long-Context Rotary Positional Embedding (RoPE) Scaling & Varlen Forward/Backward Operators.
//!
//! Supports all major long-context RoPE frequency-scaling families:
//! - [`RopeScalingConfig::Standard`]: unscaled RoPE (`1 / theta^(2i / d)`)
//! - [`RopeScalingConfig::Linear`]: Linear Position Interpolation (Chen et al., 2023)
//! - [`RopeScalingConfig::NtkAware`]: Static NTK-Aware base scaling
//! - [`RopeScalingConfig::DynamicNtk`]: Dynamic NTK base scaling for `active_seq_len > orig_max_pos`
//! - [`RopeScalingConfig::YaRN`]: YaRN NTK-by-parts frequency ramp + attention temperature `mscale`
//!   (Peng et al., 2023; supports both standard YaRN and DeepSeek-V3 `mscale_all_dim`)
//! - [`RopeScalingConfig::Llama3`]: Llama-3.1 smooth wavelength-threshold scaling
//! - [`RopeScalingConfig::LongRoPE`]: Microsoft LongRoPE per-dimension short/long factors + `mscale`
//!
//! Both [`rope_scaled_varlen_fwd`] and [`rope_scaled_varlen_bwd`] support:
//! - 3D packed ragged `[total_tokens, H, D]` with arbitrary `position_ids` (length `total_tokens`),
//!   enabling document-boundary position resets in packed training and continuous-batch serving
//! - 4D batched `[B, H, S, D]` with broadcast `position_ids` (length `S`) or per-batch
//!   `position_ids` (length `B * S`)
//! - Partial RoPE (`rotary_dim <= D`, dimensions `rotary_dim..D` passed through with scale `1.0`)
//! - NeoX half-split (`interleaved == false`) and even/odd interleaved (`interleaved == true`) layouts.

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::serving_attn::i32_tensor_from_slice;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Long-context RoPE frequency & temperature scaling configuration.
#[derive(Debug, Clone, PartialEq)]
pub enum RopeScalingConfig {
    /// Standard unscaled RoPE (`inv_freq[i] = base_theta^(-2i / d)`, `mscale = 1.0`).
    Standard,
    /// Linear Position Interpolation (`inv_freq[i] /= factor`).
    Linear { factor: f32 },
    /// NTK-Aware RoPE scaling (`base' = base * factor^(d / (d - 2))`).
    NtkAware { factor: f32 },
    /// Dynamic NTK scaling: applies NTK base scaling when `active_seq_len > orig_max_pos`.
    DynamicNtk { factor: f32, orig_max_pos: usize },
    /// YaRN (Peng et al., 2023) & DeepSeek-V3 NTK-by-parts frequency ramp + attention `mscale`.
    YaRN {
        factor: f32,
        orig_max_pos: usize,
        beta_fast: f32,
        beta_slow: f32,
        mscale: f32,
        mscale_all_dim: f32,
    },
    /// Llama-3.1 smooth wavelength-threshold RoPE scaling.
    Llama3 {
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        orig_max_pos: usize,
    },
    /// Microsoft LongRoPE / Phi-3 per-dimension short/long frequency factors + `mscale`.
    LongRoPE {
        short_factor: Vec<f32>,
        long_factor: Vec<f32>,
        orig_max_pos: usize,
        factor: f32,
    },
}

impl RopeScalingConfig {
    /// Constructs a standard YaRN scaling config with canonical defaults
    /// (`beta_fast = 32.0`, `beta_slow = 1.0`, `mscale = 1.0`, `mscale_all_dim = 0.0`).
    pub fn yarn(factor: f32, orig_max_pos: usize) -> Self {
        Self::YaRN {
            factor,
            orig_max_pos,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 0.0,
        }
    }
}

/// Computes YaRN attention temperature scaling helper:
/// `if scale <= 1.0 || mscale == 0.0 { 1.0 } else { 0.1 * mscale * scale.ln() + 1.0 }`.
#[inline]
pub fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 || mscale == 0.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

#[inline]
fn yarn_find_correction_dim(
    num_rotations: f64,
    rotary_dim: usize,
    base_theta: f64,
    orig_max_pos: usize,
) -> f64 {
    let d = rotary_dim as f64;
    let l = orig_max_pos as f64;
    (d * (l / (num_rotations * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base_theta.ln())
}

#[inline]
fn yarn_find_correction_range(
    beta_fast: f64,
    beta_slow: f64,
    rotary_dim: usize,
    base_theta: f64,
    orig_max_pos: usize,
) -> (f64, f64) {
    let max_idx = (rotary_dim / 2 - 1) as f64;
    let low = yarn_find_correction_dim(beta_fast, rotary_dim, base_theta, orig_max_pos)
        .floor()
        .clamp(0.0, max_idx);
    let high = yarn_find_correction_dim(beta_slow, rotary_dim, base_theta, orig_max_pos)
        .ceil()
        .clamp(0.0, max_idx);
    (low, high)
}

/// Precomputed RoPE inverse-frequency table and attention temperature multiplier (`mscale`).
#[derive(Debug, Clone, PartialEq)]
pub struct RopeFreqTable {
    /// Base RoPE rotary theta (e.g., `10_000.0` or `500_000.0`).
    pub base_theta: f32,
    /// Number of leading head dimensions rotated (must be even and `>= 2`).
    pub rotary_dim: usize,
    /// Scaled inverse angular frequencies of length `rotary_dim / 2`.
    pub inv_freq: Vec<f32>,
    /// Attention temperature scaling factor applied to rotated `0..rotary_dim` coordinates so that
    /// `dot(m * q, m * k) = m^2 * dot(q, k)`.
    pub mscale: f32,
}

impl RopeFreqTable {
    /// Builds a [`RopeFreqTable`] for the requested `base_theta`, `rotary_dim`, scaling policy,
    /// and `active_seq_len` (used by `DynamicNtk` and `LongRoPE`).
    pub fn build(
        base_theta: f32,
        rotary_dim: usize,
        scaling: &RopeScalingConfig,
        active_seq_len: usize,
    ) -> ComputeResult<Self> {
        if !base_theta.is_finite() || base_theta <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "RopeFreqTable::build requires finite positive base_theta",
            ));
        }
        if rotary_dim < 2 || rotary_dim % 2 != 0 {
            return Err(ComputeError::InvalidArgument(
                "RopeFreqTable::build requires even rotary_dim >= 2",
            ));
        }

        let half = rotary_dim / 2;
        let d_f64 = rotary_dim as f64;
        let base_f64 = base_theta as f64;

        let mut inv_freq = Vec::with_capacity(half);
        let mscale: f32;

        match scaling {
            RopeScalingConfig::Standard => {
                for i in 0..half {
                    let f = 1.0 / base_f64.powf((2 * i) as f64 / d_f64);
                    inv_freq.push(f as f32);
                }
                mscale = 1.0;
            }
            RopeScalingConfig::Linear { factor } => {
                if !factor.is_finite() || *factor <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::Linear requires finite positive factor",
                    ));
                }
                let factor_f64 = *factor as f64;
                for i in 0..half {
                    let f = 1.0 / (base_f64.powf((2 * i) as f64 / d_f64) * factor_f64);
                    inv_freq.push(f as f32);
                }
                mscale = 1.0;
            }
            RopeScalingConfig::NtkAware { factor } => {
                if !factor.is_finite() || *factor <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::NtkAware requires finite positive factor",
                    ));
                }
                let base_scaled = if rotary_dim > 2 {
                    base_f64 * (*factor as f64).powf(d_f64 / (d_f64 - 2.0))
                } else {
                    base_f64
                };
                for i in 0..half {
                    let f = 1.0 / base_scaled.powf((2 * i) as f64 / d_f64);
                    inv_freq.push(f as f32);
                }
                mscale = 1.0;
            }
            RopeScalingConfig::DynamicNtk {
                factor,
                orig_max_pos,
            } => {
                if !factor.is_finite() || *factor <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::DynamicNtk requires finite positive factor",
                    ));
                }
                if *orig_max_pos == 0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::DynamicNtk requires orig_max_pos > 0",
                    ));
                }
                let base_scaled = if active_seq_len > *orig_max_pos && rotary_dim > 2 {
                    let ratio = (active_seq_len as f64) / (*orig_max_pos as f64);
                    let f_f64 = *factor as f64;
                    let alpha = (f_f64 * ratio) - (f_f64 - 1.0);
                    base_f64 * alpha.powf(d_f64 / (d_f64 - 2.0))
                } else {
                    base_f64
                };
                for i in 0..half {
                    let f = 1.0 / base_scaled.powf((2 * i) as f64 / d_f64);
                    inv_freq.push(f as f32);
                }
                mscale = 1.0;
            }
            RopeScalingConfig::YaRN {
                factor,
                orig_max_pos,
                beta_fast,
                beta_slow,
                mscale: yarn_mscale,
                mscale_all_dim,
            } => {
                if !factor.is_finite() || *factor <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::YaRN requires finite positive factor",
                    ));
                }
                if *orig_max_pos == 0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::YaRN requires orig_max_pos > 0",
                    ));
                }
                if !beta_fast.is_finite()
                    || !beta_slow.is_finite()
                    || *beta_fast <= 0.0
                    || *beta_slow <= 0.0
                    || *beta_fast < *beta_slow
                {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::YaRN requires finite 0 < beta_slow <= beta_fast",
                    ));
                }
                if !yarn_mscale.is_finite()
                    || !mscale_all_dim.is_finite()
                    || *yarn_mscale < 0.0
                    || *mscale_all_dim < 0.0
                {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::YaRN requires finite non-negative mscale and mscale_all_dim",
                    ));
                }
                if (base_f64 - 1.0).abs() < 1e-9 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::YaRN requires base_theta != 1.0",
                    ));
                }

                let (low, mut high) = yarn_find_correction_range(
                    *beta_fast as f64,
                    *beta_slow as f64,
                    rotary_dim,
                    base_f64,
                    *orig_max_pos,
                );
                if (high - low).abs() < 1e-6 {
                    high = low + 0.001;
                }
                let factor_f64 = *factor as f64;
                for i in 0..half {
                    let freq_extra = 1.0 / base_f64.powf((2 * i) as f64 / d_f64);
                    let freq_inter = freq_extra / factor_f64;
                    let ramp = (((i as f64) - low) / (high - low)).clamp(0.0, 1.0);
                    let gamma = 1.0 - ramp;
                    let f = freq_inter * (1.0 - gamma) + freq_extra * gamma;
                    inv_freq.push(f as f32);
                }
                mscale = yarn_get_mscale(*factor, *yarn_mscale)
                    / yarn_get_mscale(*factor, *mscale_all_dim);
            }
            RopeScalingConfig::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                orig_max_pos,
            } => {
                if !factor.is_finite() || *factor <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::Llama3 requires finite positive factor",
                    ));
                }
                if !low_freq_factor.is_finite()
                    || !high_freq_factor.is_finite()
                    || *low_freq_factor <= 0.0
                    || *high_freq_factor <= *low_freq_factor
                {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::Llama3 requires finite 0 < low_freq_factor < high_freq_factor",
                    ));
                }
                if *orig_max_pos == 0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::Llama3 requires orig_max_pos > 0",
                    ));
                }

                let orig_l = *orig_max_pos as f64;
                let low_f = *low_freq_factor as f64;
                let high_f = *high_freq_factor as f64;
                let factor_f64 = *factor as f64;
                let low_freq_wavelen = orig_l / low_f;
                let high_freq_wavelen = orig_l / high_f;

                for i in 0..half {
                    let base_f = 1.0 / base_f64.powf((2 * i) as f64 / d_f64);
                    let wavelen = 2.0 * std::f64::consts::PI / base_f;
                    let scaled = if wavelen < high_freq_wavelen {
                        base_f
                    } else if wavelen > low_freq_wavelen {
                        base_f / factor_f64
                    } else {
                        let smooth = (orig_l / wavelen - low_f) / (high_f - low_f);
                        (1.0 - smooth) * (base_f / factor_f64) + smooth * base_f
                    };
                    inv_freq.push(scaled as f32);
                }
                mscale = 1.0;
            }
            RopeScalingConfig::LongRoPE {
                short_factor,
                long_factor,
                orig_max_pos,
                factor,
            } => {
                if *orig_max_pos == 0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::LongRoPE requires orig_max_pos > 0",
                    ));
                }
                if !factor.is_finite() || *factor <= 0.0 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::LongRoPE requires finite positive factor",
                    ));
                }
                if *factor > 1.0 && *orig_max_pos <= 1 {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::LongRoPE requires orig_max_pos > 1 when factor > 1.0",
                    ));
                }
                if short_factor.len() != half || long_factor.len() != half {
                    return Err(ComputeError::InvalidArgument(
                        "RopeScalingConfig::LongRoPE short_factor and long_factor lengths must equal rotary_dim / 2",
                    ));
                }
                let ext_factors = if active_seq_len > *orig_max_pos {
                    long_factor
                } else {
                    short_factor
                };
                for &ef in ext_factors {
                    if !ef.is_finite() || ef <= 0.0 {
                        return Err(ComputeError::InvalidArgument(
                            "RopeScalingConfig::LongRoPE scaling factors must be finite and positive",
                        ));
                    }
                }
                for (i, &ef) in ext_factors.iter().enumerate() {
                    let base_f = 1.0 / base_f64.powf((2 * i) as f64 / d_f64);
                    inv_freq.push((base_f / (ef as f64)) as f32);
                }
                mscale = if *factor > 1.0 {
                    (1.0_f64 + (*factor as f64).ln() / (*orig_max_pos as f64).ln()).sqrt() as f32
                } else {
                    1.0
                };
            }
        }

        Ok(Self {
            base_theta,
            rotary_dim,
            inv_freq,
            mscale,
        })
    }
}

#[derive(Clone, Copy)]
enum RopeLayout {
    Varlen3D {
        total_tokens: usize,
        heads: usize,
        head_dim: usize,
    },
    Batched4D {
        batch: usize,
        heads: usize,
        seq_len: usize,
        head_dim: usize,
        pos_batched: bool,
    },
}

impl RopeLayout {
    #[inline]
    fn total_rows(&self) -> usize {
        match *self {
            RopeLayout::Varlen3D {
                total_tokens,
                heads,
                ..
            } => total_tokens * heads,
            RopeLayout::Batched4D {
                batch,
                heads,
                seq_len,
                ..
            } => batch * heads * seq_len,
        }
    }

    #[inline]
    fn head_dim(&self) -> usize {
        match *self {
            RopeLayout::Varlen3D { head_dim, .. } | RopeLayout::Batched4D { head_dim, .. } => {
                head_dim
            }
        }
    }

    #[inline]
    fn pos_index_for_row(&self, row: usize) -> usize {
        match *self {
            RopeLayout::Varlen3D { heads, .. } => row / heads,
            RopeLayout::Batched4D {
                heads,
                seq_len,
                pos_batched,
                ..
            } => {
                let si = row % seq_len;
                if pos_batched {
                    let bi = (row / seq_len) / heads;
                    bi * seq_len + si
                } else {
                    si
                }
            }
        }
    }
}

fn validate_freq_table_and_layout(
    x: &DenseTensor,
    position_ids: &[i32],
    freq_table: &RopeFreqTable,
) -> ComputeResult<(RopeLayout, Vec<i64>)> {
    if freq_table.rotary_dim < 2 || freq_table.rotary_dim % 2 != 0 {
        return Err(ComputeError::InvalidArgument(
            "RopeFreqTable rotary_dim must be even and >= 2",
        ));
    }
    let half = freq_table.rotary_dim / 2;
    if freq_table.inv_freq.len() != half {
        return Err(ComputeError::InvalidArgument(
            "RopeFreqTable inv_freq length must equal rotary_dim / 2",
        ));
    }
    if !freq_table.mscale.is_finite() {
        return Err(ComputeError::InvalidArgument(
            "RopeFreqTable mscale must be finite",
        ));
    }
    if freq_table.inv_freq.iter().any(|f| !f.is_finite()) {
        return Err(ComputeError::InvalidArgument(
            "RopeFreqTable inv_freq entries must be finite",
        ));
    }

    let rank = x.rank();
    let dims = x.dims();
    let (layout, shape_i64) = match rank {
        3 => {
            let (total_tokens, heads, head_dim) = (dims[0], dims[1], dims[2]);
            if position_ids.len() != total_tokens {
                return Err(ComputeError::InvalidArgument(
                    "3D rope_scaled_varlen requires position_ids.len() == total_tokens",
                ));
            }
            (
                RopeLayout::Varlen3D {
                    total_tokens,
                    heads,
                    head_dim,
                },
                vec![total_tokens as i64, heads as i64, head_dim as i64],
            )
        }
        4 => {
            let (batch, heads, seq_len, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
            let pos_batched = if position_ids.len() == seq_len {
                false
            } else if position_ids.len() == batch * seq_len {
                true
            } else {
                return Err(ComputeError::InvalidArgument(
                    "4D rope_scaled_varlen requires position_ids.len() == S or B * S",
                ));
            };
            (
                RopeLayout::Batched4D {
                    batch,
                    heads,
                    seq_len,
                    head_dim,
                    pos_batched,
                },
                vec![batch as i64, heads as i64, seq_len as i64, head_dim as i64],
            )
        }
        _ => {
            return Err(ComputeError::InvalidArgument(
                "rope_scaled_varlen expects 3D [total_tokens, H, D] or 4D [B, H, S, D] tensor",
            ));
        }
    };

    if freq_table.rotary_dim > layout.head_dim() {
        return Err(ComputeError::InvalidArgument(
            "RopeFreqTable rotary_dim cannot exceed tensor head_dim D",
        ));
    }
    Ok((layout, shape_i64))
}

const ROPE_SCALED_VARLEN_CUDA_SRC: &str = r#"
extern "C" {

__global__ void synop_rope_scaled_varlen_f32(
    const float* __restrict__ x,
    const int* __restrict__ pos_ids,
    const float* __restrict__ inv_freq,
    float* __restrict__ out,
    unsigned long long total_rows,
    unsigned long long heads,
    unsigned long long seq_len,
    unsigned long long head_dim,
    unsigned long long rotary_dim,
    unsigned long long flags,
    unsigned long long mscale_bits
) {
    unsigned long long half = rotary_dim >> 1;
    unsigned long long tail = head_dim - rotary_dim;
    unsigned long long n_work = half + tail;
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_rows * n_work) return;

    unsigned long long row = idx / n_work;
    unsigned long long k = idx - row * n_work;
    unsigned long long row_off = row * head_dim;

    if (k >= half) {
        unsigned long long col = rotary_dim + (k - half);
        out[row_off + col] = x[row_off + col];
        return;
    }

    int is_3d = (int)(flags & 1ULL);
    int pos_batched = (int)((flags >> 1) & 1ULL);
    int interleaved = (int)((flags >> 2) & 1ULL);
    int is_bwd = (int)((flags >> 3) & 1ULL);

    unsigned long long pos_idx;
    if (is_3d) {
        pos_idx = row / heads;
    } else {
        unsigned long long si = row % seq_len;
        if (pos_batched) {
            unsigned long long bi = (row / seq_len) / heads;
            pos_idx = bi * seq_len + si;
        } else {
            pos_idx = si;
        }
    }

    double angle = (double)pos_ids[pos_idx] * (double)inv_freq[k];
    float mscale = __uint_as_float((unsigned int)mscale_bits);
    float cs = (float)cos(angle) * mscale;
    float sn = (float)sin(angle) * (is_bwd ? -mscale : mscale);

    unsigned long long i0 = interleaved ? (2ULL * k) : k;
    unsigned long long i1 = interleaved ? (2ULL * k + 1ULL) : (k + half);
    float x0 = x[row_off + i0];
    float x1 = x[row_off + i1];
    out[row_off + i0] = x0 * cs - x1 * sn;
    out[row_off + i1] = x0 * sn + x1 * cs;
}

}
"#;

fn rope_scaled_varlen_impl(
    ctx: &ComputeContext,
    x: &DenseTensor,
    position_ids: &[i32],
    freq_table: &RopeFreqTable,
    interleaved: bool,
    is_backward: bool,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    let (layout, shape_i64) = validate_freq_table_and_layout(x, position_ids, freq_table)?;

    let orig_dtype = x.dtype();
    if x.numel() == 0 {
        return DenseTensor::allocate(ctx, &shape_i64, orig_dtype);
    }

    if orig_dtype != ScalarDType::F32 {
        if matches!(
            orig_dtype,
            ScalarDType::BF16 | ScalarDType::F16 | ScalarDType::F64
        ) {
            let x_f32 = x.cast(ctx, ScalarDType::F32)?;
            let y_f32 = rope_scaled_varlen_impl(
                ctx,
                &x_f32,
                position_ids,
                freq_table,
                interleaved,
                is_backward,
            )?;
            return y_f32.cast(ctx, orig_dtype);
        }
        return Err(ComputeError::InvalidArgument(
            "rope_scaled_varlen requires floating-point tensor (F32/BF16/F16/F64)",
        ));
    }

    let head_dim = layout.head_dim();
    let rotary_dim = freq_table.rotary_dim;
    let half = rotary_dim / 2;
    let total_rows = layout.total_rows();

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => {
            let mscale_f64 = freq_table.mscale as f64;
            let sin_sign = if is_backward { -mscale_f64 } else { mscale_f64 };
            let n_pos = position_ids.len();
            let mut cos_m = vec![0.0f32; n_pos * half];
            let mut sin_m = vec![0.0f32; n_pos * half];
            for (pi, &pos) in position_ids.iter().enumerate() {
                let p_f64 = pos as f64;
                let base = pi * half;
                for f in 0..half {
                    let (sn, cs) = (p_f64 * (freq_table.inv_freq[f] as f64)).sin_cos();
                    cos_m[base + f] = (cs * mscale_f64) as f32;
                    sin_m[base + f] = (sn * sin_sign) as f32;
                }
            }

            let mut out = DenseTensor::allocate(ctx, &shape_i64, ScalarDType::F32)?;
            let xs = x.as_host_f32()?;
            let ys = out.as_host_f32_mut()?;
            let cpu = ctx.require_cpu_device()?;

            cpu.pool()
                .parallel_for_chunks_mut(&mut ys[..total_rows * head_dim], head_dim, 16, |row, out_row| {
                    let pos_idx = layout.pos_index_for_row(row);
                    let cs_base = pos_idx * half;
                    let in_row = &xs[row * head_dim..(row + 1) * head_dim];
                    if interleaved {
                        for p in 0..half {
                            let c = cos_m[cs_base + p];
                            let s = sin_m[cs_base + p];
                            let x0 = in_row[2 * p];
                            let x1 = in_row[2 * p + 1];
                            out_row[2 * p] = x0 * c - x1 * s;
                            out_row[2 * p + 1] = x0 * s + x1 * c;
                        }
                    } else {
                        for p in 0..half {
                            let c = cos_m[cs_base + p];
                            let s = sin_m[cs_base + p];
                            let x0 = in_row[p];
                            let x1 = in_row[p + half];
                            out_row[p] = x0 * c - x1 * s;
                            out_row[p + half] = x0 * s + x1 * c;
                        }
                    }
                    if rotary_dim < head_dim {
                        out_row[rotary_dim..head_dim]
                            .copy_from_slice(&in_row[rotary_dim..head_dim]);
                    }
                });
            Ok(out)
        }
        DomainDispatchMode::NativeCuda => {
            let pos_t = i32_tensor_from_slice(ctx, &[position_ids.len() as i64], position_ids)?;
            let inv_freq_t =
                DenseTensor::from_f32_slice(ctx, &[half as i64], &freq_table.inv_freq)?;
            let out = DenseTensor::allocate(ctx, &shape_i64, ScalarDType::F32)?;
            let kern = ctx.get_or_compile_source(
                "synop_rope_scaled_varlen_f32",
                "synop_rope_scaled_varlen_f32",
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                ROPE_SCALED_VARLEN_CUDA_SRC.as_bytes(),
            )?;

            let (is_3d, heads, seq_len, pos_batched) = match layout {
                RopeLayout::Varlen3D { heads, .. } => (1u64, heads as u64, 1u64, 0u64),
                RopeLayout::Batched4D {
                    heads,
                    seq_len,
                    pos_batched,
                    ..
                } => (0u64, heads as u64, seq_len as u64, u64::from(pos_batched)),
            };
            let flags = is_3d
                | (pos_batched << 1)
                | (u64::from(interleaved) << 2)
                | (u64::from(is_backward) << 3);

            let n_work = half + (head_dim - rotary_dim);
            let total_threads = total_rows * n_work;
            let block = 256u32;
            let grid = LaunchGrid::new_1d(total_threads.div_ceil(block as usize) as u32, block);
            let bufs: [&dyn DeviceBuffer; 4] = [
                x.buffer(),
                pos_t.buffer(),
                inv_freq_t.buffer(),
                out.buffer(),
            ];
            let scalars = [
                total_rows as u64,
                heads,
                seq_len,
                head_dim as u64,
                rotary_dim as u64,
                flags,
                freq_table.mscale.to_bits() as u64,
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern.as_ref(),
                &KernelArgs::new(grid, &bufs, &scalars),
                &ctx.exec_ctx(),
            )?;
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            rope_scaled_varlen_impl(
                &cpu,
                &xh,
                position_ids,
                freq_table,
                interleaved,
                is_backward,
            )?
            .to_device(&cpu, ctx)
        }
    }
}

/// Applies scaled Rotary Positional Embedding with arbitrary `position_ids` on either:
/// - 3D packed ragged `[total_tokens, H, D]` (`position_ids.len() == total_tokens`), or
/// - 4D batched `[B, H, S, D]` (`position_ids.len() == S` broadcast across `B`, or `B * S` per-batch).
///
/// Leading `0..freq_table.rotary_dim` coordinates are rotated by `pos * inv_freq[i]` and scaled
/// by `freq_table.mscale`; trailing `rotary_dim..D` coordinates are passed through untouched (`1.0`).
pub fn rope_scaled_varlen_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    position_ids: &[i32],
    freq_table: &RopeFreqTable,
    interleaved: bool,
) -> ComputeResult<DenseTensor> {
    rope_scaled_varlen_impl(ctx, x, position_ids, freq_table, interleaved, false)
}

/// Exact adjoint (backward pass) of [`rope_scaled_varlen_fwd`].
///
/// Applies the transpose orthogonal rotation `R(theta)^T = R(-theta)` multiplied by
/// `freq_table.mscale` on `0..freq_table.rotary_dim` and identity on `rotary_dim..D`.
pub fn rope_scaled_varlen_bwd(
    ctx: &ComputeContext,
    dy: &DenseTensor,
    position_ids: &[i32],
    freq_table: &RopeFreqTable,
    interleaved: bool,
) -> ComputeResult<DenseTensor> {
    rope_scaled_varlen_impl(ctx, dy, position_ids, freq_table, interleaved, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{rope, rope_bwd};

    fn make_deterministic_data(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as u32) as f32 / (u32::MAX as f32);
            out.push(u * 2.0 - 1.0);
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn check_finite_diff(
        ctx: &ComputeContext,
        shape: &[i64],
        position_ids: &[i32],
        freq_table: &RopeFreqTable,
        interleaved: bool,
        seed: u64,
    ) -> f32 {
        let numel: usize = shape.iter().map(|&d| d as usize).product();
        let x_data = make_deterministic_data(numel, seed);
        let dy_data = make_deterministic_data(numel, seed.wrapping_add(12345));

        let dy_t = DenseTensor::from_f32_slice(ctx, shape, &dy_data).unwrap();
        let dx_analytic = rope_scaled_varlen_bwd(ctx, &dy_t, position_ids, freq_table, interleaved)
            .unwrap()
            .to_f32_vec(ctx)
            .unwrap();

        let eps = 1e-3_f32;
        let mut max_err = 0.0_f32;
        for i in 0..numel {
            let mut xp = x_data.clone();
            let mut xm = x_data.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let tp = DenseTensor::from_f32_slice(ctx, shape, &xp).unwrap();
            let tm = DenseTensor::from_f32_slice(ctx, shape, &xm).unwrap();
            let yp = rope_scaled_varlen_fwd(ctx, &tp, position_ids, freq_table, interleaved)
                .unwrap()
                .to_f32_vec(ctx)
                .unwrap();
            let ym = rope_scaled_varlen_fwd(ctx, &tm, position_ids, freq_table, interleaved)
                .unwrap()
                .to_f32_vec(ctx)
                .unwrap();
            let lp: f64 = yp
                .iter()
                .zip(dy_data.iter())
                .map(|(&y, &g)| (y as f64) * (g as f64))
                .sum();
            let lm: f64 = ym
                .iter()
                .zip(dy_data.iter())
                .map(|(&y, &g)| (y as f64) * (g as f64))
                .sum();
            let num_grad = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (dx_analytic[i] - num_grad).abs();
            if err > max_err {
                max_err = err;
            }
        }
        max_err
    }

    #[test]
    fn rope_scaling_freq_table_formulas_all_variants() {
        let base = 10_000.0_f32;
        let dim = 16;
        let half = dim / 2;

        // 1. Standard
        let std_tbl = RopeFreqTable::build(base, dim, &RopeScalingConfig::Standard, 2048).unwrap();
        assert_eq!(std_tbl.inv_freq.len(), half);
        assert_eq!(std_tbl.mscale, 1.0);
        for i in 0..half {
            let expected = 1.0_f32 / base.powf((2 * i) as f32 / dim as f32);
            assert!((std_tbl.inv_freq[i] - expected).abs() < 1e-6);
        }

        // 2. Linear
        let lin_tbl =
            RopeFreqTable::build(base, dim, &RopeScalingConfig::Linear { factor: 4.0 }, 2048)
                .unwrap();
        assert_eq!(lin_tbl.mscale, 1.0);
        for i in 0..half {
            assert!((lin_tbl.inv_freq[i] - std_tbl.inv_freq[i] / 4.0).abs() < 1e-7);
        }

        // 3. NtkAware
        let ntk_tbl =
            RopeFreqTable::build(base, dim, &RopeScalingConfig::NtkAware { factor: 4.0 }, 2048)
                .unwrap();
        assert_eq!(ntk_tbl.mscale, 1.0);
        // High-freq index 0 stays 1.0, lowest-freq index (half-1) scales by 1/factor
        assert!((ntk_tbl.inv_freq[0] - 1.0).abs() < 1e-6);
        assert!(
            (ntk_tbl.inv_freq[half - 1] - std_tbl.inv_freq[half - 1] / 4.0).abs() < 1e-6
        );

        // 4. DynamicNtk (below vs above orig_max_pos)
        let dyn_cfg = RopeScalingConfig::DynamicNtk {
            factor: 2.0,
            orig_max_pos: 4096,
        };
        let dyn_short = RopeFreqTable::build(base, dim, &dyn_cfg, 2048).unwrap();
        assert_eq!(dyn_short.inv_freq, std_tbl.inv_freq);
        let dyn_long = RopeFreqTable::build(base, dim, &dyn_cfg, 8192).unwrap();
        // alpha = 2.0 * (8192/4096) - (2.0 - 1.0) = 3.0
        let alpha = 3.0_f64;
        let base_dyn = (base as f64) * alpha.powf(16.0 / 14.0);
        for i in 0..half {
            let expected = (1.0 / base_dyn.powf((2 * i) as f64 / 16.0)) as f32;
            assert!((dyn_long.inv_freq[i] - expected).abs() < 1e-6);
        }

        // 5. YaRN (standard & DeepSeek-V3 mscale_all_dim)
        let yarn_cfg = RopeScalingConfig::yarn(4.0, 4096);
        let yarn_tbl = RopeFreqTable::build(base, 64, &yarn_cfg, 16384).unwrap();
        let expected_mscale = 0.1 * 4.0_f32.ln() + 1.0;
        assert!((yarn_tbl.mscale - expected_mscale).abs() < 1e-6);
        // Highest freq untouched, lowest freq interpolated by 1/4
        let std64 = RopeFreqTable::build(base, 64, &RopeScalingConfig::Standard, 4096).unwrap();
        assert!((yarn_tbl.inv_freq[0] - std64.inv_freq[0]).abs() < 1e-6);
        assert!((yarn_tbl.inv_freq[31] - std64.inv_freq[31] / 4.0).abs() < 1e-6);

        let ds_cfg = RopeScalingConfig::YaRN {
            factor: 40.0,
            orig_max_pos: 4096,
            beta_fast: 32.0,
            beta_slow: 1.0,
            mscale: 1.0,
            mscale_all_dim: 0.707,
        };
        let ds_tbl = RopeFreqTable::build(base, 64, &ds_cfg, 163840).unwrap();
        let expected_ds =
            yarn_get_mscale(40.0, 1.0) / yarn_get_mscale(40.0, 0.707);
        assert!((ds_tbl.mscale - expected_ds).abs() < 1e-6);

        // 6. Llama3
        let l3_cfg = RopeScalingConfig::Llama3 {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            orig_max_pos: 8192,
        };
        let l3_tbl = RopeFreqTable::build(500_000.0, 64, &l3_cfg, 65536).unwrap();
        assert_eq!(l3_tbl.mscale, 1.0);
        let l3_std =
            RopeFreqTable::build(500_000.0, 64, &RopeScalingConfig::Standard, 8192).unwrap();
        assert!((l3_tbl.inv_freq[0] - l3_std.inv_freq[0]).abs() < 1e-6);
        assert!((l3_tbl.inv_freq[31] - l3_std.inv_freq[31] / 8.0).abs() < 1e-7);

        // 7. LongRoPE (short vs long)
        let short_f: Vec<f32> = (0..half).map(|i| 1.0 + 0.1 * i as f32).collect();
        let long_f: Vec<f32> = (0..half).map(|i| 2.0 + 0.5 * i as f32).collect();
        let lr_cfg = RopeScalingConfig::LongRoPE {
            short_factor: short_f.clone(),
            long_factor: long_f.clone(),
            orig_max_pos: 4096,
            factor: 32.0,
        };
        let lr_short = RopeFreqTable::build(base, dim, &lr_cfg, 2048).unwrap();
        let lr_long = RopeFreqTable::build(base, dim, &lr_cfg, 16384).unwrap();
        let expected_lr_mscale = (1.0 + 32.0_f32.ln() / 4096.0_f32.ln()).sqrt();
        assert!((lr_short.mscale - expected_lr_mscale).abs() < 1e-6);
        assert!((lr_long.mscale - expected_lr_mscale).abs() < 1e-6);
        for i in 0..half {
            assert!((lr_short.inv_freq[i] - std_tbl.inv_freq[i] / short_f[i]).abs() < 1e-6);
            assert!((lr_long.inv_freq[i] - std_tbl.inv_freq[i] / long_f[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_scaling_standard_matches_ops_rope_and_document_reset_invariance() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let (b, h, s, d) = (2usize, 3usize, 5usize, 8usize);
        let theta = 10_000.0_f32;
        let pos_offset = 7usize;

        let x_data = make_deterministic_data(b * h * s * d, 42);
        let x = DenseTensor::from_f32_slice(&ctx, &[b as i64, h as i64, s as i64, d as i64], &x_data)
            .unwrap();
        let tbl = RopeFreqTable::build(theta, d, &RopeScalingConfig::Standard, s + pos_offset)
            .unwrap();
        let pos_ids: Vec<i32> = (pos_offset..pos_offset + s).map(|p| p as i32).collect();

        let y_ref = rope(&ctx, &x, theta, pos_offset).unwrap().to_f32_vec(&ctx).unwrap();
        let y_new = rope_scaled_varlen_fwd(&ctx, &x, &pos_ids, &tbl, false)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert!(max_abs_diff(&y_ref, &y_new) < 1e-5);

        let dy_ref = rope_bwd(&ctx, &x, theta, pos_offset).unwrap().to_f32_vec(&ctx).unwrap();
        let dy_new = rope_scaled_varlen_bwd(&ctx, &x, &pos_ids, &tbl, false)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert!(max_abs_diff(&dy_ref, &dy_new) < 1e-5);

        // Document-boundary reset invariance on 3D packed ragged [total_tokens=5, H=2, D=8]:
        // doc1 has positions [0, 1, 2], doc2 resets to [0, 1].
        let yarn_tbl =
            RopeFreqTable::build(theta, 6, &RopeScalingConfig::yarn(4.0, 4096), 8192).unwrap();
        let packed_data = make_deterministic_data(5 * 2 * 8, 99);
        let packed = DenseTensor::from_f32_slice(&ctx, &[5, 2, 8], &packed_data).unwrap();
        let y_packed =
            rope_scaled_varlen_fwd(&ctx, &packed, &[0, 1, 2, 0, 1], &yarn_tbl, false)
                .unwrap()
                .to_f32_vec(&ctx)
                .unwrap();

        // Run doc2 alone at [0, 1] and verify exact bitwise equality + untouched tail dims 6..8
        let doc2_data = packed_data[3 * 2 * 8..].to_vec();
        let doc2 = DenseTensor::from_f32_slice(&ctx, &[2, 2, 8], &doc2_data).unwrap();
        let y_doc2 = rope_scaled_varlen_fwd(&ctx, &doc2, &[0, 1], &yarn_tbl, false)
            .unwrap()
            .to_f32_vec(&ctx)
            .unwrap();
        assert_eq!(&y_packed[3 * 2 * 8..], &y_doc2[..]);
        for t in 0..5 {
            for hi in 0..2 {
                let off = (t * 2 + hi) * 8;
                assert_eq!(y_packed[off + 6], packed_data[off + 6]);
                assert_eq!(y_packed[off + 7], packed_data[off + 7]);
            }
        }
    }

    #[test]
    fn rope_scaling_finite_diff_all_variants_and_layouts() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let base = 10_000.0_f32;

        let configs: Vec<(&str, usize, usize, RopeScalingConfig, usize)> = vec![
            ("Standard", 8, 8, RopeScalingConfig::Standard, 1024),
            ("Linear", 8, 8, RopeScalingConfig::Linear { factor: 4.0 }, 4096),
            ("NtkAware", 8, 8, RopeScalingConfig::NtkAware { factor: 4.0 }, 4096),
            (
                "DynamicNtk",
                8,
                8,
                RopeScalingConfig::DynamicNtk {
                    factor: 2.0,
                    orig_max_pos: 1024,
                },
                4096,
            ),
            ("YaRN", 8, 8, RopeScalingConfig::yarn(4.0, 4096), 16384),
            (
                "YaRN_DeepSeekV3",
                8,
                8,
                RopeScalingConfig::YaRN {
                    factor: 40.0,
                    orig_max_pos: 4096,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    mscale: 1.0,
                    mscale_all_dim: 0.707,
                },
                163840,
            ),
            (
                "Llama3",
                8,
                8,
                RopeScalingConfig::Llama3 {
                    factor: 8.0,
                    low_freq_factor: 1.0,
                    high_freq_factor: 4.0,
                    orig_max_pos: 8192,
                },
                32768,
            ),
            (
                "LongRoPE_long",
                8,
                8,
                RopeScalingConfig::LongRoPE {
                    short_factor: vec![1.0, 1.1, 1.2, 1.4],
                    long_factor: vec![1.5, 2.0, 3.0, 4.0],
                    orig_max_pos: 4096,
                    factor: 16.0,
                },
                32768,
            ),
            (
                "PartialRoPE_YaRN",
                4,
                8,
                RopeScalingConfig::yarn(4.0, 4096),
                16384,
            ),
        ];

        let mut worst_err = 0.0_f32;
        for (idx, (name, rotary_dim, head_dim, cfg, active_seq)) in configs.iter().enumerate() {
            let tbl = RopeFreqTable::build(base, *rotary_dim, cfg, *active_seq).unwrap();
            let d_i64 = *head_dim as i64;

            // 1. 3D packed varlen with doc boundary resets, NeoX half-split
            let err_3d_neox = check_finite_diff(
                &ctx,
                &[5, 2, d_i64],
                &[0, 1, 2, 0, 1],
                &tbl,
                false,
                100 + idx as u64,
            );
            // 2. 3D packed varlen, interleaved
            let err_3d_inter = check_finite_diff(
                &ctx,
                &[5, 2, d_i64],
                &[0, 1, 2, 0, 1],
                &tbl,
                true,
                200 + idx as u64,
            );
            // 3. 4D batched with broadcast position_ids [S]
            let err_4d_bcast = check_finite_diff(
                &ctx,
                &[2, 2, 3, d_i64],
                &[0, 5, 12],
                &tbl,
                false,
                300 + idx as u64,
            );
            // 4. 4D batched with per-batch position_ids [B * S], interleaved
            let err_4d_per_batch = check_finite_diff(
                &ctx,
                &[2, 2, 3, d_i64],
                &[0, 1, 2, 10, 11, 0],
                &tbl,
                true,
                400 + idx as u64,
            );

            println!(
                "[rope_scaling FD] {:18} | 3D_neox={:.2e} | 3D_inter={:.2e} | 4D_bcast={:.2e} | 4D_batch={:.2e}",
                name, err_3d_neox, err_3d_inter, err_4d_bcast, err_4d_per_batch
            );
            for err in [err_3d_neox, err_3d_inter, err_4d_bcast, err_4d_per_batch] {
                assert!(
                    err < 1e-4,
                    "{} finite diff error {} >= 1e-4",
                    name,
                    err
                );
                if err > worst_err {
                    worst_err = err;
                }
            }
        }
        println!("[rope_scaling FD] worst_err across all 36 configs/layouts = {:.2e}", worst_err);
    }
}
