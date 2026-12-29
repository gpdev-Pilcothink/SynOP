//! Layer 1 Public Production Serving Attention Primitives (CPU + Fused CUDA NVRTC):
//! - [`paged_kv_scatter`]: Scatters new K/V tokens directly into physical KV pages (F32 / INT8 / FP8_E4M3FN)
//! - [`paged_attention_splitk`]: Non-contiguous PagedAttention + FlashDecoding Split-K exact LSE reduction
//!   with GQA, sliding window, Gemma logit soft-capping, and on-the-fly INT8/FP8 KV dequantization
//! - [`flash_attn_varlen`]: Zero-padding ragged `cu_seqlens_q`/`cu_seqlens_k` FlashAttention for
//!   Continuous Batching, Mixed Chunked Prefill+Decode, and H-Net dynamic chunks
//! - [`flash_attn_varlen_bwd`]: $O(T)$-memory FlashAttention-2 variable-length backward pass
//!   returning `(dq, dk, dv)` with GQA, bottom-right causal alignment, sliding window, and softcap
//! - [`cascade_merge_lse`]: Exact 2-stage FlashAttention-2 Shared-Prefix / Cascade LSE merge
//! - [`absorbed_mla_paged_attention`]: DeepSeek Absorbed MLA directly over compressed `c_KV` pages

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::kernels::{serving_attn_cpu as scpu, serving_attn_cuda as scuda};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Storage precision of physical paged KV-cache blocks for [`paged_kv_scatter`] and
/// [`paged_attention_splitk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvCacheStorageMode {
    F32,
    /// Symmetric per-(page, offset, head) INT8 quantization (`k_cache`/`v_cache` as `I8`/`U8`, scales as `F32`).
    Int8PerToken,
    /// OCP FP8 E4M3FN per-(page, offset, head) quantization (`k_cache`/`v_cache` as `F8E4M3FN`/`U8`, scales as `F32`).
    Fp8E4M3PerToken,
}

/// Parameters for [`paged_attention_splitk`].
#[derive(Clone, Copy, Debug)]
pub struct PagedAttentionParams {
    pub scale: f32,
    /// Number of Split-K partitions for FlashDecoding parallel reduction (`1` = single-pass, `>1` = Split-K).
    pub num_splits: usize,
    pub kv_mode: KvCacheStorageMode,
    pub sliding_window: Option<usize>,
    /// Number of initial sink tokens (`0..num_sink_tokens`) permanently kept visible alongside `sliding_window`
    /// (StreamingLLM / PagedAttentionSink: attends iff `t < num_sink_tokens || t >= ctx_len - window`).
    pub num_sink_tokens: usize,
    pub logit_softcap: Option<f32>,
}

impl PagedAttentionParams {
    pub fn default_for_head_dim(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim.max(1) as f32).sqrt(),
            num_splits: 1,
            kv_mode: KvCacheStorageMode::F32,
            sliding_window: None,
            num_sink_tokens: 0,
            logit_softcap: None,
        }
    }
}

/// Parameters for [`flash_attn_varlen`].
#[derive(Clone, Copy, Debug)]
pub struct VarlenFlashAttnParams {
    pub scale: f32,
    pub is_causal: bool,
    pub sliding_window: Option<usize>,
    pub logit_softcap: Option<f32>,
}

impl VarlenFlashAttnParams {
    pub fn causal(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim.max(1) as f32).sqrt(),
            is_causal: true,
            sliding_window: None,
            logit_softcap: None,
        }
    }

    pub fn bidirectional(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim.max(1) as f32).sqrt(),
            is_causal: false,
            sliding_window: None,
            logit_softcap: None,
        }
    }
}

/// Helper: constructs an `I32` 1D or 2D `DenseTensor` from host `&[i32]` (for `block_tables`,
/// `context_lens`, `slot_mapping`, `cu_seqlens_*`).
pub fn i32_tensor_from_slice(
    ctx: &ComputeContext,
    shape: &[i64],
    data: &[i32],
) -> ComputeResult<DenseTensor> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    DenseTensor::from_raw_bytes(
        ctx,
        shape,
        synop_dtype::StorageFormat::Dense(ScalarDType::I32),
        &bytes,
    )
}

/// Scatters new K/V tokens `[num_tokens, H_kv, D]` directly into physical KV pages
/// `[num_blocks, block_size, H_kv, D]` via `slot_mapping[num_tokens]`, with optional
/// on-the-fly INT8 or FP8 E4M3FN quantization.
#[allow(clippy::too_many_arguments)]
pub fn paged_kv_scatter(
    ctx: &ComputeContext,
    k_new: &DenseTensor,
    v_new: &DenseTensor,
    slot_mapping: &DenseTensor,
    k_cache: &mut DenseTensor,
    v_cache: &mut DenseTensor,
    k_scales: Option<&mut DenseTensor>,
    v_scales: Option<&mut DenseTensor>,
    mode: KvCacheStorageMode,
) -> ComputeResult<()> {
    ensure_contiguous!(ctx, k_new, v_new, slot_mapping);
    ensure_contiguous_mut!(k_cache, v_cache);
    ensure_contiguous_opt_mut!(k_scales, v_scales);
    if k_new.rank() != 3 || v_new.rank() != 3 || k_cache.rank() != 4 || v_cache.rank() != 4 {
        return Err(ComputeError::InvalidArgument(
            "paged_kv_scatter expects k/v_new [N,H_kv,D] and k/v_cache [B_phys,blk,H_kv,D]",
        ));
    }
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_paged_kv_scatter(
            ctx.require_cpu_device()?,
            k_new,
            v_new,
            slot_mapping,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            mode,
        ),
        DomainDispatchMode::NativeCuda => scuda::cuda_paged_kv_scatter(
            ctx,
            k_new,
            v_new,
            slot_mapping,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            mode,
        ),
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument(
            "unsupported device for paged_kv_scatter",
        )),
    }
}

/// Non-contiguous PagedAttention + FlashDecoding Split-K with exact FP32 online-softmax & LSE merge,
/// supporting GQA, sliding window, Gemma soft-capping, and on-the-fly INT8/FP8 KV dequantization.
/// Returns `(out: [B, H_q, D], lse: [B, H_q])`.
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_splitk(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_cache: &DenseTensor,
    v_cache: &DenseTensor,
    k_scales: Option<&DenseTensor>,
    v_scales: Option<&DenseTensor>,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    params: &PagedAttentionParams,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k_cache, v_cache, block_tables, context_lens);
    ensure_contiguous_opt!(ctx, k_scales, v_scales);
    if q.rank() != 3 || k_cache.rank() != 4 || v_cache.rank() != 4 || block_tables.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "paged_attention_splitk shape mismatch",
        ));
    }
    let qd = q.dims();
    let (b, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let h_kv = k_cache.dims()[2];
    if head_dim == 0 || head_dim > 256 || h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "paged_attention_splitk requires 1 <= head_dim <= 256 and h_q % h_kv == 0",
        ));
    }
    let mut out = DenseTensor::allocate(ctx, &[b as i64, h_q as i64, head_dim as i64], ScalarDType::F32)?;
    let mut lse = DenseTensor::allocate(ctx, &[b as i64, h_q as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_paged_attn_splitk(
            ctx.require_cpu_device()?,
            q,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            block_tables,
            context_lens,
            params,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_paged_attn_splitk(
            ctx,
            q,
            k_cache,
            v_cache,
            k_scales,
            v_scales,
            block_tables,
            context_lens,
            params,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for paged_attention_splitk",
            ))
        }
    }
    Ok((out, lse))
}

/// Zero-padding Ragged / Varlen FlashAttention (`q[total_q, H_q, D]`, `k/v[total_k, H_kv, D]`,
/// `cu_seqlens_q[B+1]`, `cu_seqlens_k[B+1]`). Returns `(out: [total_q, H_q, D], lse: [total_q, H_q])`.
pub fn flash_attn_varlen(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    cu_seqlens_q: &DenseTensor,
    cu_seqlens_k: &DenseTensor,
    params: &VarlenFlashAttnParams,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k, v, cu_seqlens_q, cu_seqlens_k);
    if q.rank() != 3 || k.rank() != 3 || v.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen expects 3D packed ragged [total_tok, H, D] tensors",
        ));
    }
    let qd = q.dims();
    let (total_q, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let h_kv = k.dims()[1];
    if head_dim == 0 || head_dim > 256 || h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen requires 1 <= head_dim <= 256 and h_q % h_kv == 0",
        ));
    }
    let mut out = DenseTensor::allocate(
        ctx,
        &[total_q as i64, h_q as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let mut lse = DenseTensor::allocate(ctx, &[total_q as i64, h_q as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_flash_attn_varlen(
            ctx.require_cpu_device()?,
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            params,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_flash_attn_varlen(
            ctx,
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            params,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for flash_attn_varlen",
            ))
        }
    }
    Ok((out, lse))
}

/// $O(T)$-memory FlashAttention-2 variable-length backward pass returning `(dq, dk, dv)`
/// with the exact same shapes as `(q, k, v)`:
/// - `q`, `out`, `dout`: `[total_q, H_q, D]` (F32)
/// - `k`, `v`: `[total_k, H_kv, D]` (F32)
/// - `lse`: `[total_q, H_q]` (F32, returned by [`flash_attn_varlen`])
/// - `cu_seqlens_q`, `cu_seqlens_k`: `[B + 1]` (I32)
#[allow(clippy::too_many_arguments)]
pub fn flash_attn_varlen_bwd(
    ctx: &ComputeContext,
    dout: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    out: &DenseTensor,
    lse: &DenseTensor,
    cu_seqlens_q: &DenseTensor,
    cu_seqlens_k: &DenseTensor,
    params: &VarlenFlashAttnParams,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, dout, q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k);
    if q.rank() != 3
        || k.rank() != 3
        || v.rank() != 3
        || out.rank() != 3
        || dout.rank() != 3
        || lse.rank() != 2
        || cu_seqlens_q.rank() != 1
        || cu_seqlens_k.rank() != 1
    {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen_bwd expects 3D q/k/v/out/dout, 2D lse, and 1D cu_seqlens_q/k",
        ));
    }
    if q.dtype() != ScalarDType::F32
        || k.dtype() != ScalarDType::F32
        || v.dtype() != ScalarDType::F32
        || out.dtype() != ScalarDType::F32
        || dout.dtype() != ScalarDType::F32
        || lse.dtype() != ScalarDType::F32
        || cu_seqlens_q.dtype() != ScalarDType::I32
        || cu_seqlens_k.dtype() != ScalarDType::I32
    {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen_bwd expects F32 q/k/v/out/dout/lse and I32 cu_seqlens",
        ));
    }
    let qd = q.dims();
    let (total_q, h_q, head_dim) = (qd[0], qd[1], qd[2]);
    let kd = k.dims();
    let (total_k, h_kv, k_head_dim) = (kd[0], kd[1], kd[2]);
    let vd = v.dims();
    let od = out.dims();
    let dod = dout.dims();
    let ld = lse.dims();
    if head_dim == 0 || head_dim > 256 || h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen_bwd requires 1 <= head_dim <= 256 and h_q % h_kv == 0",
        ));
    }
    if k_head_dim != head_dim
        || vd[0] != total_k
        || vd[1] != h_kv
        || vd[2] != head_dim
        || od[0] != total_q
        || od[1] != h_q
        || od[2] != head_dim
        || dod[0] != total_q
        || dod[1] != h_q
        || dod[2] != head_dim
        || ld[0] != total_q
        || ld[1] != h_q
    {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen_bwd tensor shape mismatch",
        ));
    }
    if cu_seqlens_q.dims()[0] < 2 || cu_seqlens_q.dims()[0] != cu_seqlens_k.dims()[0] {
        return Err(ComputeError::InvalidArgument(
            "flash_attn_varlen_bwd requires matching cu_seqlens_q/k with length >= 2",
        ));
    }

    let mut dq = DenseTensor::allocate(
        ctx,
        &[total_q as i64, h_q as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let mut dk = DenseTensor::allocate(
        ctx,
        &[total_k as i64, h_kv as i64, head_dim as i64],
        ScalarDType::F32,
    )?;
    let mut dv = DenseTensor::allocate(
        ctx,
        &[total_k as i64, h_kv as i64, head_dim as i64],
        ScalarDType::F32,
    )?;

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_flash_attn_varlen_bwd(
            ctx.require_cpu_device()?,
            dout,
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            params,
            &mut dq,
            &mut dk,
            &mut dv,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_flash_attn_varlen_bwd(
            ctx,
            dout,
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            params,
            &mut dq,
            &mut dk,
            &mut dv,
        )?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for flash_attn_varlen_bwd",
            ))
        }
    }
    Ok((dq, dk, dv))
}

/// Exact FlashAttention-2 Cascade / Shared-Prefix 2-stage LSE merge:
/// combines `(o1, lse1)` + `(o2, lse2)` into exact `(o_merged, lse_merged)`.
pub fn cascade_merge_lse(
    ctx: &ComputeContext,
    o1: &DenseTensor,
    lse1: &DenseTensor,
    o2: &DenseTensor,
    lse2: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, o1, lse1, o2, lse2);
    if o1.numel() != o2.numel() || lse1.numel() != lse2.numel() {
        return Err(ComputeError::InvalidArgument(
            "cascade_merge_lse shape mismatch between stage 1 and stage 2",
        ));
    }
    let orig_dtype = o1.dtype();
    let o_shape: Vec<i64> = o1.dims()[..o1.rank()].iter().map(|&d| d as i64).collect();
    let l_shape: Vec<i64> = lse1.dims()[..lse1.rank()].iter().map(|&d| d as i64).collect();
    let (o1_f32, o2_f32);
    let (o1_ref, o2_ref) = if orig_dtype != ScalarDType::F32 {
        o1_f32 = o1.cast(ctx, ScalarDType::F32)?;
        o2_f32 = o2.cast(ctx, ScalarDType::F32)?;
        (&o1_f32, &o2_f32)
    } else {
        (o1, o2)
    };
    let mut o_out = DenseTensor::allocate(ctx, &o_shape, ScalarDType::F32)?;
    let mut l_out = DenseTensor::allocate(ctx, &l_shape, ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_cascade_merge_lse(
            ctx.require_cpu_device()?,
            o1_ref,
            lse1,
            o2_ref,
            lse2,
            &mut o_out,
            &mut l_out,
        )?,
        DomainDispatchMode::NativeCuda => {
            scuda::cuda_cascade_merge_lse(ctx, o1_ref, lse1, o2_ref, lse2, &mut o_out, &mut l_out)?
        }
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for cascade_merge_lse",
            ))
        }
    }
    let o_final = if orig_dtype != ScalarDType::F32 {
        o_out.cast(ctx, orig_dtype)?
    } else {
        o_out
    };
    Ok((o_final, l_out))
}

/// DeepSeek Absorbed MLA PagedAttention over compressed latent pages
/// `c_kv_cache[num_blocks, block_size, kv_lora_rank]` (`kv_lora_rank <= 512`).
/// Returns `(out_latent: [B, H, kv_lora_rank], lse: [B, H])`.
pub fn absorbed_mla_paged_attention(
    ctx: &ComputeContext,
    q_absorbed: &DenseTensor,
    c_kv_cache: &DenseTensor,
    block_tables: &DenseTensor,
    context_lens: &DenseTensor,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q_absorbed, c_kv_cache, block_tables, context_lens);
    if q_absorbed.rank() != 3 || c_kv_cache.rank() != 3 || block_tables.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "absorbed_mla_paged_attention shape mismatch",
        ));
    }
    let qd = q_absorbed.dims();
    let (b, h, r) = (qd[0], qd[1], qd[2]);
    if r == 0 || r > 512 || c_kv_cache.dims()[2] != r {
        return Err(ComputeError::InvalidArgument(
            "absorbed_mla_paged_attention requires 1 <= kv_lora_rank <= 512 matching c_kv_cache",
        ));
    }
    let mut out = DenseTensor::allocate(ctx, &[b as i64, h as i64, r as i64], ScalarDType::F32)?;
    let mut lse = DenseTensor::allocate(ctx, &[b as i64, h as i64], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu => scpu::cpu_absorbed_mla_paged(
            ctx.require_cpu_device()?,
            q_absorbed,
            c_kv_cache,
            block_tables,
            context_lens,
            scale,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::NativeCuda => scuda::cuda_absorbed_mla_paged(
            ctx,
            q_absorbed,
            c_kv_cache,
            block_tables,
            context_lens,
            scale,
            &mut out,
            &mut lse,
        )?,
        DomainDispatchMode::HostBridged => {
            return Err(ComputeError::InvalidArgument(
                "unsupported device for absorbed_mla_paged_attention",
            ))
        }
    }
    Ok((out, lse))
}

/// Decoupled Attention Sink (StreamingLLM) decode over separate pinned sink KV (`[S_sink, H_kv, D]`)
/// and sliding-window KV (`[S_win, H_kv, D]`) tensors using exact FlashAttention + `cascade_merge_lse`.
///
/// Works for both single-sequence decode (`q: [1, H_q, D]`) and multi-query verification (`q: [K, H_q, D]`).
/// Returns `(out: [B, H_q, D], lse: [B, H_q])`.
#[allow(clippy::too_many_arguments)]
pub fn attention_sink_decode(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_sink: &DenseTensor,
    v_sink: &DenseTensor,
    k_win: &DenseTensor,
    v_win: &DenseTensor,
    scale: f32,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    attention_sink_decode_ex(ctx, q, k_sink, v_sink, k_win, v_win, scale, None)
}

/// Extended StreamingLLM Attention Sink decode supporting `logit_softcap`.
#[allow(clippy::too_many_arguments)]
pub fn attention_sink_decode_ex(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k_sink: &DenseTensor,
    v_sink: &DenseTensor,
    k_win: &DenseTensor,
    v_win: &DenseTensor,
    scale: f32,
    logit_softcap: Option<f32>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    ensure_contiguous!(ctx, q, k_sink, v_sink, k_win, v_win);
    if q.rank() != 3 || k_sink.rank() != 3 || k_win.rank() != 3 {
        return Err(ComputeError::InvalidArgument(
            "attention_sink_decode_ex expects q [B,H_q,D] and k/v [S,H_kv,D]",
        ));
    }
    let b = q.dims()[0];
    let s_sink = k_sink.dims()[0];
    let s_win = k_win.dims()[0];
    let params = VarlenFlashAttnParams {
        scale,
        is_causal: false,
        sliding_window: None,
        logit_softcap,
    };
    let cu_q = i32_tensor_from_slice(ctx, &[2], &[0, b as i32])?;
    if s_sink == 0 && s_win == 0 {
        return Err(ComputeError::InvalidArgument(
            "attention_sink_decode_ex requires non-empty sink or window KV",
        ));
    }
    if s_sink == 0 {
        let cu_w = i32_tensor_from_slice(ctx, &[2], &[0, s_win as i32])?;
        return flash_attn_varlen(ctx, q, k_win, v_win, &cu_q, &cu_w, &params);
    }
    if s_win == 0 {
        let cu_s = i32_tensor_from_slice(ctx, &[2], &[0, s_sink as i32])?;
        return flash_attn_varlen(ctx, q, k_sink, v_sink, &cu_q, &cu_s, &params);
    }
    let cu_s = i32_tensor_from_slice(ctx, &[2], &[0, s_sink as i32])?;
    let cu_w = i32_tensor_from_slice(ctx, &[2], &[0, s_win as i32])?;
    let (o_sink, lse_sink) = flash_attn_varlen(ctx, q, k_sink, v_sink, &cu_q, &cu_s, &params)?;
    let (o_win, lse_win) = flash_attn_varlen(ctx, q, k_win, v_win, &cu_q, &cu_w, &params)?;
    cascade_merge_lse(ctx, &o_sink, &lse_sink, &o_win, &lse_win)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn varlen_loss(
        ctx: &ComputeContext,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        dout: &[f32],
        total_q: usize,
        total_k: usize,
        h_q: usize,
        h_kv: usize,
        d: usize,
        cu_q: &DenseTensor,
        cu_k: &DenseTensor,
        params: &VarlenFlashAttnParams,
    ) -> f64 {
        let qt = DenseTensor::from_f32_slice(ctx, &[total_q as i64, h_q as i64, d as i64], q).unwrap();
        let kt = DenseTensor::from_f32_slice(ctx, &[total_k as i64, h_kv as i64, d as i64], k).unwrap();
        let vt = DenseTensor::from_f32_slice(ctx, &[total_k as i64, h_kv as i64, d as i64], v).unwrap();
        let (out, _) = flash_attn_varlen(ctx, &qt, &kt, &vt, cu_q, cu_k, params).unwrap();
        let os = out.as_host_f32().unwrap();
        let mut loss = 0.0f64;
        for (&g, &o) in dout.iter().zip(os.iter()) {
            loss += (g as f64) * (o as f64);
        }
        loss
    }

    #[allow(clippy::too_many_arguments)]
    fn check_varlen_bwd_fd(
        name: &str,
        cu_q_data: &[i32],
        cu_k_data: &[i32],
        h_q: usize,
        h_kv: usize,
        d: usize,
        params: VarlenFlashAttnParams,
        seed: u64,
    ) -> (f32, f32, f32) {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let total_q = *cu_q_data.last().unwrap() as usize;
        let total_k = *cu_k_data.last().unwrap() as usize;

        let mut q_data = det_vec(total_q * h_q * d, seed, 0.5);
        let mut k_data = det_vec(total_k * h_kv * d, seed + 1, 0.5);
        let mut v_data = det_vec(total_k * h_kv * d, seed + 2, 0.5);
        let dout_data = det_vec(total_q * h_q * d, seed + 3, 0.25);

        let cu_q = i32_tensor_from_slice(&ctx, &[cu_q_data.len() as i64], cu_q_data).unwrap();
        let cu_k = i32_tensor_from_slice(&ctx, &[cu_k_data.len() as i64], cu_k_data).unwrap();

        let qt = DenseTensor::from_f32_slice(&ctx, &[total_q as i64, h_q as i64, d as i64], &q_data).unwrap();
        let kt = DenseTensor::from_f32_slice(&ctx, &[total_k as i64, h_kv as i64, d as i64], &k_data).unwrap();
        let vt = DenseTensor::from_f32_slice(&ctx, &[total_k as i64, h_kv as i64, d as i64], &v_data).unwrap();
        let dout_t = DenseTensor::from_f32_slice(&ctx, &[total_q as i64, h_q as i64, d as i64], &dout_data).unwrap();

        let (out, lse) = flash_attn_varlen(&ctx, &qt, &kt, &vt, &cu_q, &cu_k, &params).unwrap();
        let (dq, dk, dv) =
            flash_attn_varlen_bwd(&ctx, &dout_t, &qt, &kt, &vt, &out, &lse, &cu_q, &cu_k, &params)
                .unwrap();

        let dq_s = dq.as_host_f32().unwrap().to_vec();
        let dk_s = dk.as_host_f32().unwrap().to_vec();
        let dv_s = dv.as_host_f32().unwrap().to_vec();

        let eps = 1.0e-3f32;
        let denom = 2.0f64 * (eps as f64);

        let mut max_err_q = 0.0f32;
        for i in 0..q_data.len() {
            let orig = q_data[i];
            q_data[i] = orig + eps;
            let lp = varlen_loss(&ctx, &q_data, &k_data, &v_data, &dout_data, total_q, total_k, h_q, h_kv, d, &cu_q, &cu_k, &params);
            q_data[i] = orig - eps;
            let lm = varlen_loss(&ctx, &q_data, &k_data, &v_data, &dout_data, total_q, total_k, h_q, h_kv, d, &cu_q, &cu_k, &params);
            q_data[i] = orig;
            let fd = ((lp - lm) / denom) as f32;
            max_err_q = max_err_q.max((dq_s[i] - fd).abs());
        }

        let mut max_err_k = 0.0f32;
        for i in 0..k_data.len() {
            let orig = k_data[i];
            k_data[i] = orig + eps;
            let lp = varlen_loss(&ctx, &q_data, &k_data, &v_data, &dout_data, total_q, total_k, h_q, h_kv, d, &cu_q, &cu_k, &params);
            k_data[i] = orig - eps;
            let lm = varlen_loss(&ctx, &q_data, &k_data, &v_data, &dout_data, total_q, total_k, h_q, h_kv, d, &cu_q, &cu_k, &params);
            k_data[i] = orig;
            let fd = ((lp - lm) / denom) as f32;
            max_err_k = max_err_k.max((dk_s[i] - fd).abs());
        }

        let mut max_err_v = 0.0f32;
        for i in 0..v_data.len() {
            let orig = v_data[i];
            v_data[i] = orig + eps;
            let lp = varlen_loss(&ctx, &q_data, &k_data, &v_data, &dout_data, total_q, total_k, h_q, h_kv, d, &cu_q, &cu_k, &params);
            v_data[i] = orig - eps;
            let lm = varlen_loss(&ctx, &q_data, &k_data, &v_data, &dout_data, total_q, total_k, h_q, h_kv, d, &cu_q, &cu_k, &params);
            v_data[i] = orig;
            let fd = ((lp - lm) / denom) as f32;
            max_err_v = max_err_v.max((dv_s[i] - fd).abs());
        }

        println!(
            "[flash_attn_varlen_bwd FD] {name}: max_err_dq={max_err_q:.3e}, max_err_dk={max_err_k:.3e}, max_err_dv={max_err_v:.3e}"
        );
        assert!(max_err_q < 1.0e-4, "{name}: dq err {max_err_q} >= 1e-4");
        assert!(max_err_k < 1.0e-4, "{name}: dk err {max_err_k} >= 1e-4");
        assert!(max_err_v < 1.0e-4, "{name}: dv err {max_err_v} >= 1e-4");
        (max_err_q, max_err_k, max_err_v)
    }

    #[test]
    fn test_flash_attn_varlen_bwd_packed_causal_gqa() {
        let params = VarlenFlashAttnParams::causal(16);
        check_varlen_bwd_fd(
            "packed_causal_gqa",
            &[0, 3, 8, 10],
            &[0, 3, 8, 10],
            4,
            2,
            16,
            params,
            101,
        );
    }

    #[test]
    fn test_flash_attn_varlen_bwd_asymmetric_chunked_prefill() {
        let params = VarlenFlashAttnParams::causal(16);
        check_varlen_bwd_fd(
            "asymmetric_q_lt_k_causal",
            &[0, 2, 5, 6],
            &[0, 5, 11, 14],
            4,
            2,
            16,
            params,
            202,
        );
    }

    #[test]
    fn test_flash_attn_varlen_bwd_sliding_window() {
        let mut params = VarlenFlashAttnParams::causal(16);
        params.sliding_window = Some(3);
        check_varlen_bwd_fd(
            "sliding_window_3_causal",
            &[0, 3, 8, 10],
            &[0, 3, 8, 10],
            4,
            2,
            16,
            params,
            303,
        );
        check_varlen_bwd_fd(
            "sliding_window_3_asymmetric",
            &[0, 2, 5, 6],
            &[0, 5, 11, 14],
            4,
            2,
            16,
            params,
            304,
        );
        check_varlen_bwd_fd(
            "sliding_window_3_q_gt_k",
            &[0, 5, 9],
            &[0, 3, 6],
            4,
            2,
            16,
            params,
            305,
        );
    }

    #[test]
    fn test_flash_attn_varlen_bwd_logit_softcap() {
        let mut params = VarlenFlashAttnParams::causal(16);
        params.logit_softcap = Some(10.0);
        check_varlen_bwd_fd(
            "logit_softcap_10_causal",
            &[0, 3, 8, 10],
            &[0, 3, 8, 10],
            4,
            2,
            16,
            params,
            404,
        );
        params.sliding_window = Some(3);
        check_varlen_bwd_fd(
            "logit_softcap_10_sw3_asymmetric",
            &[0, 2, 5, 6],
            &[0, 5, 11, 14],
            4,
            2,
            16,
            params,
            405,
        );
        // Strong nonlinearity regime: scale=2.0 with softcap=1.5 exercises ds_draw = 1 - tanh^2
        let mut params_strong = VarlenFlashAttnParams::causal(16);
        params_strong.scale = 2.0;
        params_strong.logit_softcap = Some(1.5);
        check_varlen_bwd_fd(
            "logit_softcap_1.5_strong_nonlinear",
            &[0, 3, 8, 10],
            &[0, 3, 8, 10],
            4,
            2,
            16,
            params_strong,
            406,
        );
    }

    #[test]
    fn test_flash_attn_varlen_bwd_bidirectional() {
        let params = VarlenFlashAttnParams::bidirectional(16);
        check_varlen_bwd_fd(
            "bidirectional_gqa",
            &[0, 3, 8, 10],
            &[0, 3, 8, 10],
            4,
            2,
            16,
            params,
            505,
        );
        let mut params_sw = VarlenFlashAttnParams::bidirectional(16);
        params_sw.sliding_window = Some(3);
        params_sw.logit_softcap = Some(10.0);
        check_varlen_bwd_fd(
            "bidirectional_sw3_softcap10",
            &[0, 3, 8, 10],
            &[0, 4, 10, 12],
            4,
            2,
            16,
            params_sw,
            506,
        );
    }

    #[test]
    fn test_flash_attn_varlen_bwd_document_isolation_and_empty_kv() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let cu_q_data = [0i32, 3, 8, 10];
        let cu_k_data = [0i32, 3, 8, 10];
        let total_q = 10usize;
        let total_k = 10usize;
        let h_q = 4usize;
        let h_kv = 2usize;
        let d = 16usize;
        let mut params = VarlenFlashAttnParams::causal(d);
        params.sliding_window = Some(3);
        params.logit_softcap = Some(10.0);

        let q_data = det_vec(total_q * h_q * d, 601, 0.6);
        let k_data = det_vec(total_k * h_kv * d, 602, 0.6);
        let v_data = det_vec(total_k * h_kv * d, 603, 0.6);
        let dout_data = det_vec(total_q * h_q * d, 604, 0.5);

        let cu_q = i32_tensor_from_slice(&ctx, &[4], &cu_q_data).unwrap();
        let cu_k = i32_tensor_from_slice(&ctx, &[4], &cu_k_data).unwrap();

        let qt = DenseTensor::from_f32_slice(&ctx, &[total_q as i64, h_q as i64, d as i64], &q_data).unwrap();
        let kt = DenseTensor::from_f32_slice(&ctx, &[total_k as i64, h_kv as i64, d as i64], &k_data).unwrap();
        let vt = DenseTensor::from_f32_slice(&ctx, &[total_k as i64, h_kv as i64, d as i64], &v_data).unwrap();
        let dot = DenseTensor::from_f32_slice(&ctx, &[total_q as i64, h_q as i64, d as i64], &dout_data).unwrap();

        let (out1, lse1) = flash_attn_varlen(&ctx, &qt, &kt, &vt, &cu_q, &cu_k, &params).unwrap();
        let (dq1, dk1, dv1) =
            flash_attn_varlen_bwd(&ctx, &dot, &qt, &kt, &vt, &out1, &lse1, &cu_q, &cu_k, &params).unwrap();

        // Perturb doc 0 (tokens 0..3) massively in Q, K, V, and dOut
        let mut q2 = q_data.clone();
        let mut k2 = k_data.clone();
        let mut v2 = v_data.clone();
        let mut do2 = dout_data.clone();
        for x in &mut q2[0..3 * h_q * d] {
            *x += 5.0;
        }
        for x in &mut k2[0..3 * h_kv * d] {
            *x -= 4.0;
        }
        for x in &mut v2[0..3 * h_kv * d] {
            *x += 3.0;
        }
        for x in &mut do2[0..3 * h_q * d] {
            *x -= 2.0;
        }

        let qt2 = DenseTensor::from_f32_slice(&ctx, &[total_q as i64, h_q as i64, d as i64], &q2).unwrap();
        let kt2 = DenseTensor::from_f32_slice(&ctx, &[total_k as i64, h_kv as i64, d as i64], &k2).unwrap();
        let vt2 = DenseTensor::from_f32_slice(&ctx, &[total_k as i64, h_kv as i64, d as i64], &v2).unwrap();
        let dot2 = DenseTensor::from_f32_slice(&ctx, &[total_q as i64, h_q as i64, d as i64], &do2).unwrap();

        let (out2, lse2) = flash_attn_varlen(&ctx, &qt2, &kt2, &vt2, &cu_q, &cu_k, &params).unwrap();
        let (dq2, dk2, dv2) =
            flash_attn_varlen_bwd(&ctx, &dot2, &qt2, &kt2, &vt2, &out2, &lse2, &cu_q, &cu_k, &params)
                .unwrap();

        // Docs 1 and 2 (tokens 3..10) must have bit-exact 0.0 gradient difference!
        let dq1s = dq1.as_host_f32().unwrap();
        let dq2s = dq2.as_host_f32().unwrap();
        let dk1s = dk1.as_host_f32().unwrap();
        let dk2s = dk2.as_host_f32().unwrap();
        let dv1s = dv1.as_host_f32().unwrap();
        let dv2s = dv2.as_host_f32().unwrap();

        let mut max_iso_dq = 0.0f32;
        for i in (3 * h_q * d)..(total_q * h_q * d) {
            max_iso_dq = max_iso_dq.max((dq1s[i] - dq2s[i]).abs());
        }
        let mut max_iso_dk = 0.0f32;
        let mut max_iso_dv = 0.0f32;
        for i in (3 * h_kv * d)..(total_k * h_kv * d) {
            max_iso_dk = max_iso_dk.max((dk1s[i] - dk2s[i]).abs());
            max_iso_dv = max_iso_dv.max((dv1s[i] - dv2s[i]).abs());
        }
        println!(
            "[flash_attn_varlen_bwd isolation] doc1+2 diff: dq={max_iso_dq:.3e}, dk={max_iso_dk:.3e}, dv={max_iso_dv:.3e}"
        );
        assert_eq!(max_iso_dq, 0.0);
        assert_eq!(max_iso_dk, 0.0);
        assert_eq!(max_iso_dv, 0.0);

        // Edge case: doc 1 has 0 valid keys (k_len = 0 -> lse = -inf)
        let cu_q_e = i32_tensor_from_slice(&ctx, &[4], &[0, 2, 4, 6]).unwrap();
        let cu_k_e = i32_tensor_from_slice(&ctx, &[4], &[0, 2, 2, 5]).unwrap();
        let qe = DenseTensor::from_f32_slice(&ctx, &[6, h_q as i64, d as i64], &det_vec(6 * h_q * d, 701, 0.5)).unwrap();
        let ke = DenseTensor::from_f32_slice(&ctx, &[5, h_kv as i64, d as i64], &det_vec(5 * h_kv * d, 702, 0.5)).unwrap();
        let ve = DenseTensor::from_f32_slice(&ctx, &[5, h_kv as i64, d as i64], &det_vec(5 * h_kv * d, 703, 0.5)).unwrap();
        let doe = DenseTensor::from_f32_slice(&ctx, &[6, h_q as i64, d as i64], &det_vec(6 * h_q * d, 704, 0.5)).unwrap();
        let (oe, lsee) = flash_attn_varlen(&ctx, &qe, &ke, &ve, &cu_q_e, &cu_k_e, &params).unwrap();
        let (dqe, dke, dve) =
            flash_attn_varlen_bwd(&ctx, &doe, &qe, &ke, &ve, &oe, &lsee, &cu_q_e, &cu_k_e, &params).unwrap();
        let dqes = dqe.as_host_f32().unwrap();
        for &val in &dqes[2 * h_q * d..4 * h_q * d] {
            assert_eq!(val, 0.0, "doc with 0 valid keys must have exact 0.0 dq");
        }
        assert!(dqes.iter().all(|v| v.is_finite()));
        assert!(dke.as_host_f32().unwrap().iter().all(|v| v.is_finite()));
        assert!(dve.as_host_f32().unwrap().iter().all(|v| v.is_finite()));
    }
}
