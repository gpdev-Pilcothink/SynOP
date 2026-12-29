#![forbid(unsafe_code)]
//! Zero-padding Variable-Length (Varlen / Ragged) Sequence Packing, Unpacking,
//! and Selective Token Gather primitives for Continuous Batching + Varlen FlashAttention.
//!
//! - [`VarlenCuSeqlensMeta`]: Cumulative sequence length metadata (`cu_seqlens`), token totals,
//!   padding savings accounting, and last-token index extraction.
//! - [`pack_varlen_f32`]: Strips padding from `[B, max_S, D]` or `[B, max_S, H, D]` F32 tensors
//!   into ragged `[total_tokens, D]` or `[total_tokens, H, D]`.
//! - [`unpack_varlen_f32`]: Restores padded `[B, max_seqlen, D]` or `[B, max_seqlen, H, D]`
//!   from ragged F32 tensors with caller-specified `pad_value`.
//! - [`pack_varlen_slices`]: Concatenates variable-length `[S_i, ...]` tensors along axis 0
//!   into ragged `[total_tokens, ...]` while preserving dtype and device placement.
//! - [`gather_varlen_indices`]: Selectively gathers specific token rows from ragged
//!   `[total_tokens, ...]` (e.g., decode + final prefill chunk tokens before LM head projection).
//! - [`gather_varlen_last_tokens`]: Extracts the final token of each sequence `[B, ...]`.

use synop_dtype::{ScalarDType, StorageFormat};
use synop_hal::DeviceKind;

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::serving_attn::i32_tensor_from_slice;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use crate::tensor_core_ops::{cat_dim, index_select};

/// Cumulative sequence-length metadata for zero-padding ragged / varlen batches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VarlenCuSeqlensMeta {
    /// Cumulative sequence offsets of length `num_seqs + 1`, starting at `0` and
    /// monotonically non-decreasing.
    pub cu_seqlens: Vec<i32>,
    /// Maximum single-sequence length across the batch.
    pub max_seqlen: usize,
    /// Sum of all sequence lengths (`cu_seqlens[num_seqs] as usize`).
    pub total_tokens: usize,
    /// Number of sequences in the batch (`cu_seqlens.len() - 1`).
    pub num_seqs: usize,
    /// Padding tokens eliminated relative to a dense `[num_seqs, max_seqlen]` batch:
    /// `(num_seqs * max_seqlen).saturating_sub(total_tokens) as u64`.
    pub padding_tokens_saved: u64,
}

impl VarlenCuSeqlensMeta {
    /// Builds [`VarlenCuSeqlensMeta`] from per-sequence token counts.
    ///
    /// Rejects empty batches and cumulative token counts exceeding `i32::MAX`.
    pub fn build(seq_lens: &[usize]) -> ComputeResult<Self> {
        if seq_lens.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "VarlenCuSeqlensMeta::build requires at least one sequence",
            ));
        }
        let num_seqs = seq_lens.len();
        let mut cu_seqlens = Vec::with_capacity(num_seqs + 1);
        cu_seqlens.push(0i32);

        let mut total_tokens = 0usize;
        let mut max_seqlen = 0usize;
        for &len in seq_lens {
            if len > max_seqlen {
                max_seqlen = len;
            }
            total_tokens = total_tokens
                .checked_add(len)
                .ok_or(ComputeError::InvalidArgument(
                    "VarlenCuSeqlensMeta::build total_tokens overflow",
                ))?;
            let cu_i32 = i32::try_from(total_tokens).map_err(|_| {
                ComputeError::InvalidArgument(
                    "VarlenCuSeqlensMeta::build total_tokens exceeds i32::MAX",
                )
            })?;
            cu_seqlens.push(cu_i32);
        }

        let padded_tokens = (num_seqs as u64).saturating_mul(max_seqlen as u64);
        let padding_tokens_saved = padded_tokens.saturating_sub(total_tokens as u64);

        Ok(Self {
            cu_seqlens,
            max_seqlen,
            total_tokens,
            num_seqs,
            padding_tokens_saved,
        })
    }

    /// Materializes `cu_seqlens` as a 1D `I32` [`DenseTensor`] of shape `[num_seqs + 1]` on `ctx`.
    pub fn to_i32_tensor(&self, ctx: &ComputeContext) -> ComputeResult<DenseTensor> {
        i32_tensor_from_slice(ctx, &[self.cu_seqlens.len() as i64], &self.cu_seqlens)
    }

    /// Returns the packed token index (`cu_seqlens[i + 1] - 1`) of the final token
    /// for each sequence `i` with length > 0.
    pub fn last_token_indices(&self) -> Vec<i32> {
        let mut out = Vec::with_capacity(self.num_seqs);
        for w in self.cu_seqlens.windows(2) {
            if w[1] > w[0] {
                out.push(w[1] - 1);
            }
        }
        out
    }
}

/// Validates a host `cu_seqlens` slice against `total_tokens` and returns `num_seqs`.
fn validate_cu_seqlens(cu_seqlens: &[i32], total_tokens: usize) -> ComputeResult<usize> {
    if cu_seqlens.len() < 2 {
        return Err(ComputeError::InvalidArgument(
            "cu_seqlens must have length >= 2 (num_seqs + 1)",
        ));
    }
    if cu_seqlens[0] != 0 {
        return Err(ComputeError::InvalidArgument(
            "cu_seqlens must start at 0",
        ));
    }
    for w in cu_seqlens.windows(2) {
        if w[1] < w[0] {
            return Err(ComputeError::InvalidArgument(
                "cu_seqlens must be monotonically non-decreasing",
            ));
        }
    }
    let last = *cu_seqlens
        .last()
        .ok_or(ComputeError::InvalidArgument("cu_seqlens is empty"))?;
    if last < 0 || (last as usize) != total_tokens {
        return Err(ComputeError::InvalidArgument(
            "cu_seqlens final offset must match packed total_tokens",
        ));
    }
    Ok(cu_seqlens.len() - 1)
}

/// Removes padding from a 3D `[B, max_S, D]` or 4D `[B, max_S, H, D]` `F32` tensor into a
/// contiguous ragged `[total_tokens, D]` or `[total_tokens, H, D]` `F32` tensor on `ctx`.
pub fn pack_varlen_f32(
    ctx: &ComputeContext,
    padded: &DenseTensor,
    seq_lens: &[usize],
) -> ComputeResult<(DenseTensor, VarlenCuSeqlensMeta)> {
    ensure_contiguous!(ctx, padded);
    if padded.storage_format() != StorageFormat::Dense(ScalarDType::F32) {
        return Err(ComputeError::InvalidArgument(
            "pack_varlen_f32 requires a dense F32 tensor",
        ));
    }
    let rank = padded.rank();
    if rank != 3 && rank != 4 {
        return Err(ComputeError::InvalidArgument(
            "pack_varlen_f32 expects 3D [B, max_S, D] or 4D [B, max_S, H, D] tensor",
        ));
    }
    let dims = padded.dims();
    let b = dims[0];
    let max_s = dims[1];
    if seq_lens.len() != b {
        return Err(ComputeError::InvalidArgument(
            "pack_varlen_f32 seq_lens length must match batch dimension B",
        ));
    }
    for &len in seq_lens {
        if len > max_s {
            return Err(ComputeError::InvalidArgument(
                "pack_varlen_f32 seq_len exceeds padded max_S",
            ));
        }
    }

    let meta = VarlenCuSeqlensMeta::build(seq_lens)?;
    let (out_dims, row_elems): (Vec<i64>, usize) = if rank == 3 {
        let d = dims[2];
        (vec![meta.total_tokens as i64, d as i64], d)
    } else {
        let h = dims[2];
        let d = dims[3];
        (
            vec![meta.total_tokens as i64, h as i64, d as i64],
            h.checked_mul(d).ok_or(ComputeError::InvalidArgument(
                "pack_varlen_f32 trailing dim overflow",
            ))?,
        )
    };

    if meta.total_tokens == 0 || row_elems == 0 {
        let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
        return Ok((out, meta));
    }

    // Native CPU zero-extra-copy path.
    if ctx.device_kind() == DeviceKind::CPU {
        let src = padded.as_host_f32()?;
        let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
        let dst = out.as_host_f32_mut()?;
        let mut dst_tok = 0usize;
        for (bi, &len) in seq_lens.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let src_start = bi * max_s * row_elems;
            let dst_start = dst_tok * row_elems;
            let count = len * row_elems;
            dst[dst_start..dst_start + count].copy_from_slice(&src[src_start..src_start + count]);
            dst_tok += len;
        }
        return Ok((out, meta));
    }

    // Native CUDA device-resident gather path (single GPU kernel, no D2H copy of tensor data).
    if matches!(resolve_dispatch_mode(ctx)?, DomainDispatchMode::NativeCuda) {
        if let Some(flat_tokens) = b.checked_mul(max_s) {
            if u32::try_from(flat_tokens).is_ok() {
                let mut flat_dims = Vec::with_capacity(rank - 1);
                flat_dims.push(flat_tokens as i64);
                for &td in &dims[2..rank] {
                    flat_dims.push(td as i64);
                }
                let flat = padded.reshape(&flat_dims)?;
                let mut flat_indices = Vec::with_capacity(meta.total_tokens);
                for (bi, &len) in seq_lens.iter().enumerate() {
                    let base = bi * max_s;
                    for t in 0..len {
                        flat_indices.push((base + t) as u32);
                    }
                }
                let idx_tensor = DenseTensor::from_u32_slice(
                    ctx,
                    &[flat_indices.len() as i64],
                    &flat_indices,
                )?;
                let out = index_select(ctx, &flat, 0, &idx_tensor)?;
                return Ok((out, meta));
            }
        }
    }

    // Generic device-preserving host-bridged fallback.
    let src = padded.to_f32_vec(ctx)?;
    let mut packed_host = vec![0.0f32; meta.total_tokens * row_elems];
    let mut dst_tok = 0usize;
    for (bi, &len) in seq_lens.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let src_start = bi * max_s * row_elems;
        let dst_start = dst_tok * row_elems;
        let count = len * row_elems;
        packed_host[dst_start..dst_start + count]
            .copy_from_slice(&src[src_start..src_start + count]);
        dst_tok += len;
    }
    let out = DenseTensor::from_f32_slice(ctx, &out_dims, &packed_host)?;
    Ok((out, meta))
}

/// Inverse of [`pack_varlen_f32`]: restores a padded 3D `[B, max_seqlen, D]` or
/// 4D `[B, max_seqlen, H, D]` `F32` tensor from a ragged `[total_tokens, D]` or
/// `[total_tokens, H, D]` `F32` tensor, filling unused slots with `pad_value`.
pub fn unpack_varlen_f32(
    ctx: &ComputeContext,
    packed: &DenseTensor,
    cu_seqlens: &[i32],
    max_seqlen: usize,
    pad_value: f32,
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, packed);
    if packed.storage_format() != StorageFormat::Dense(ScalarDType::F32) {
        return Err(ComputeError::InvalidArgument(
            "unpack_varlen_f32 requires a dense F32 tensor",
        ));
    }
    let rank = packed.rank();
    if rank != 2 && rank != 3 {
        return Err(ComputeError::InvalidArgument(
            "unpack_varlen_f32 expects 2D [total_tokens, D] or 3D [total_tokens, H, D] tensor",
        ));
    }
    let dims = packed.dims();
    let total_tokens = dims[0];
    let b = validate_cu_seqlens(cu_seqlens, total_tokens)?;

    for w in cu_seqlens.windows(2) {
        let seq_len = (w[1] - w[0]) as usize;
        if seq_len > max_seqlen {
            return Err(ComputeError::InvalidArgument(
                "unpack_varlen_f32 sequence length exceeds max_seqlen",
            ));
        }
    }

    let (out_dims, pad_row_dims, row_elems): (Vec<i64>, Vec<i64>, usize) = if rank == 2 {
        let d = dims[1];
        (
            vec![b as i64, max_seqlen as i64, d as i64],
            vec![1, d as i64],
            d,
        )
    } else {
        let h = dims[1];
        let d = dims[2];
        (
            vec![b as i64, max_seqlen as i64, h as i64, d as i64],
            vec![1, h as i64, d as i64],
            h.checked_mul(d).ok_or(ComputeError::InvalidArgument(
                "unpack_varlen_f32 trailing dim overflow",
            ))?,
        )
    };

    let out_tokens = b
        .checked_mul(max_seqlen)
        .ok_or(ComputeError::InvalidArgument(
            "unpack_varlen_f32 output token count overflow",
        ))?;
    let out_numel = out_tokens
        .checked_mul(row_elems)
        .ok_or(ComputeError::InvalidArgument(
            "unpack_varlen_f32 output numel overflow",
        ))?;

    if out_numel == 0 {
        return DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32);
    }

    // Native CPU direct-write path.
    if ctx.device_kind() == DeviceKind::CPU {
        let mut out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
        let dst = out.as_host_f32_mut()?;
        dst.fill(pad_value);
        if total_tokens > 0 {
            let src = packed.as_host_f32()?;
            for (bi, w) in cu_seqlens.windows(2).enumerate() {
                let start = w[0] as usize;
                let len = (w[1] - w[0]) as usize;
                if len == 0 {
                    continue;
                }
                let src_off = start * row_elems;
                let dst_off = bi * max_seqlen * row_elems;
                let count = len * row_elems;
                dst[dst_off..dst_off + count].copy_from_slice(&src[src_off..src_off + count]);
            }
        }
        return Ok(out);
    }

    // Native CUDA device-resident unpack via sentinel pad row + index_select (zero D2H copy).
    if matches!(resolve_dispatch_mode(ctx)?, DomainDispatchMode::NativeCuda)
        && u32::try_from(total_tokens).is_ok()
    {
        let pad_row = DenseTensor::from_f32_slice(ctx, &pad_row_dims, &vec![pad_value; row_elems])?;
        if total_tokens == 0 {
            let zeros = vec![0u32; out_tokens];
            let idx_t = DenseTensor::from_u32_slice(ctx, &[out_tokens as i64], &zeros)?;
            let flat = index_select(ctx, &pad_row, 0, &idx_t)?;
            return flat.reshape(&out_dims);
        }
        let extended = cat_dim(ctx, &[packed, &pad_row], 0)?;
        let pad_idx = total_tokens as u32;
        let mut indices = vec![pad_idx; out_tokens];
        for (bi, w) in cu_seqlens.windows(2).enumerate() {
            let start = w[0] as usize;
            let len = (w[1] - w[0]) as usize;
            let dst_base = bi * max_seqlen;
            for t in 0..len {
                indices[dst_base + t] = (start + t) as u32;
            }
        }
        let idx_t = DenseTensor::from_u32_slice(ctx, &[out_tokens as i64], &indices)?;
        let flat = index_select(ctx, &extended, 0, &idx_t)?;
        return flat.reshape(&out_dims);
    }

    // Generic device-preserving host-bridged fallback.
    let mut out_host = vec![pad_value; out_numel];
    if total_tokens > 0 {
        let src = packed.to_f32_vec(ctx)?;
        for (bi, w) in cu_seqlens.windows(2).enumerate() {
            let start = w[0] as usize;
            let len = (w[1] - w[0]) as usize;
            if len == 0 {
                continue;
            }
            let src_off = start * row_elems;
            let dst_off = bi * max_seqlen * row_elems;
            let count = len * row_elems;
            out_host[dst_off..dst_off + count].copy_from_slice(&src[src_off..src_off + count]);
        }
    }
    DenseTensor::from_f32_slice(ctx, &out_dims, &out_host)
}

/// Concatenates variable-length tensors each shaped `[S_i, ...]` (matching trailing dims and
/// dense dtype) along axis 0 into `[total_tokens, ...]` plus [`VarlenCuSeqlensMeta`].
pub fn pack_varlen_slices(
    ctx: &ComputeContext,
    slices: &[&DenseTensor],
) -> ComputeResult<(DenseTensor, VarlenCuSeqlensMeta)> {
    if slices.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "pack_varlen_slices requires at least one tensor slice",
        ));
    }
    ensure_contiguous_slice!(ctx, slices);

    let first = slices[0];
    let rank = first.rank();
    if rank == 0 {
        return Err(ComputeError::InvalidArgument(
            "pack_varlen_slices requires tensors with rank >= 1",
        ));
    }
    let dtype = match first.storage_format() {
        StorageFormat::Dense(dt) => dt,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "pack_varlen_slices requires dense tensors",
            ))
        }
    };
    let first_dims = first.dims();
    let trailing = &first_dims[1..rank];

    let mut seq_lens = Vec::with_capacity(slices.len());
    for &s in slices {
        if s.rank() != rank {
            return Err(ComputeError::InvalidArgument(
                "pack_varlen_slices rank mismatch across slices",
            ));
        }
        if s.storage_format() != StorageFormat::Dense(dtype) {
            return Err(ComputeError::InvalidArgument(
                "pack_varlen_slices dtype mismatch across slices",
            ));
        }
        let sd = s.dims();
        if &sd[1..rank] != trailing {
            return Err(ComputeError::InvalidArgument(
                "pack_varlen_slices trailing shape mismatch across slices",
            ));
        }
        seq_lens.push(sd[0]);
    }

    let meta = VarlenCuSeqlensMeta::build(&seq_lens)?;
    let mut out_dims = Vec::with_capacity(rank);
    out_dims.push(meta.total_tokens as i64);
    for &td in trailing {
        out_dims.push(td as i64);
    }

    let non_empty: Vec<&DenseTensor> = slices
        .iter()
        .copied()
        .filter(|s| s.dims()[0] > 0)
        .collect();
    if non_empty.is_empty() || trailing.contains(&0) {
        let out = DenseTensor::allocate(ctx, &out_dims, dtype)?;
        return Ok((out, meta));
    }

    // Use device-native `cat_dim` whenever supported (all dense dtypes on CPU; 4-byte dtypes on CUDA).
    let dispatch = resolve_dispatch_mode(ctx)?;
    let can_use_cat_dim = match dispatch {
        DomainDispatchMode::NativeCpu => true,
        DomainDispatchMode::NativeCuda => dtype.byte_size() == 4,
        DomainDispatchMode::HostBridged => false,
    };
    if can_use_cat_dim {
        let packed = cat_dim(ctx, &non_empty, 0)?;
        return Ok((packed, meta));
    }

    // Exact dtype- and device-preserving raw-byte concatenation fallback (e.g., BF16/F16 on CUDA or HostBridged).
    let total_bytes = meta
        .total_tokens
        .checked_mul(trailing.iter().product::<usize>())
        .and_then(|n| n.checked_mul(dtype.byte_size()))
        .ok_or(ComputeError::InvalidArgument(
            "pack_varlen_slices byte size overflow",
        ))?;
    let mut raw = Vec::with_capacity(total_bytes);
    for &s in &non_empty {
        raw.extend_from_slice(&s.to_raw_bytes(ctx)?);
    }
    let packed = DenseTensor::from_raw_bytes(ctx, &out_dims, StorageFormat::Dense(dtype), &raw)?;
    Ok((packed, meta))
}

/// Selectively gathers rows `indices` (`0 <= idx < total_tokens`) from a ragged
/// `[total_tokens, ...]` tensor into `[indices.len(), ...]`.
///
/// Primarily used to project the LM head ONLY on decode tokens and final prefill chunk tokens.
pub fn gather_varlen_indices(
    ctx: &ComputeContext,
    packed: &DenseTensor,
    indices: &[i32],
) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, packed);
    let rank = packed.rank();
    if rank == 0 {
        return Err(ComputeError::InvalidArgument(
            "gather_varlen_indices requires tensor with rank >= 1",
        ));
    }
    let dtype = match packed.storage_format() {
        StorageFormat::Dense(dt) => dt,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "gather_varlen_indices requires a dense tensor",
            ))
        }
    };
    let dims = packed.dims();
    let total_tokens = dims[0];
    let mut u32_indices = Vec::with_capacity(indices.len());
    for &idx in indices {
        if idx < 0 || (idx as usize) >= total_tokens {
            return Err(ComputeError::InvalidArgument(
                "gather_varlen_indices index out of bounds",
            ));
        }
        u32_indices.push(idx as u32);
    }

    let mut out_dims = Vec::with_capacity(rank);
    out_dims.push(indices.len() as i64);
    for &td in &dims[1..rank] {
        out_dims.push(td as i64);
    }

    if indices.is_empty() || dims[1..rank].contains(&0) {
        return DenseTensor::allocate(ctx, &out_dims, dtype);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCpu | DomainDispatchMode::NativeCuda => {
            let idx_t = DenseTensor::from_u32_slice(ctx, &[u32_indices.len() as i64], &u32_indices)?;
            index_select(ctx, packed, 0, &idx_t)
        }
        DomainDispatchMode::HostBridged => {
            let row_elems: usize = dims[1..rank].iter().product::<usize>().max(1);
            let row_bytes = row_elems
                .checked_mul(dtype.byte_size())
                .ok_or(ComputeError::InvalidArgument(
                    "gather_varlen_indices row byte size overflow",
                ))?;
            let src = packed.to_raw_bytes(ctx)?;
            let mut dst = Vec::with_capacity(indices.len() * row_bytes);
            for &idx in &u32_indices {
                let start = (idx as usize) * row_bytes;
                dst.extend_from_slice(&src[start..start + row_bytes]);
            }
            DenseTensor::from_raw_bytes(ctx, &out_dims, StorageFormat::Dense(dtype), &dst)
        }
    }
}

/// Convenience wrapper extracting the final token of each sequence `[B, ...]` from a
/// packed ragged tensor `[total_tokens, ...]` given `cu_seqlens[B + 1]`.
///
/// Sequences with length 0 have no tokens and are skipped, matching
/// [`VarlenCuSeqlensMeta::last_token_indices`].
pub fn gather_varlen_last_tokens(
    ctx: &ComputeContext,
    packed: &DenseTensor,
    cu_seqlens: &[i32],
) -> ComputeResult<DenseTensor> {
    if packed.rank() == 0 {
        return Err(ComputeError::InvalidArgument(
            "gather_varlen_last_tokens requires tensor with rank >= 1",
        ));
    }
    let total_tokens = packed.dims()[0];
    let num_seqs = validate_cu_seqlens(cu_seqlens, total_tokens)?;
    let mut last_indices = Vec::with_capacity(num_seqs);
    for w in cu_seqlens.windows(2) {
        if w[1] > w[0] {
            last_indices.push(w[1] - 1);
        }
    }
    gather_varlen_indices(ctx, packed, &last_indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving_attn::{flash_attn_varlen, VarlenFlashAttnParams};

    fn det_val(seed: usize) -> f32 {
        // Deterministic pseudo-random float in [-0.75, 0.75] without external RNG crates.
        let x = ((seed as u64).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)
            >> 33) as u32;
        ((x as f32) / (u32::MAX as f32 / 2.0) - 0.5) * 1.5
    }

    #[test]
    fn test_varlen_meta_build_and_helpers() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let meta = VarlenCuSeqlensMeta::build(&[3, 1, 5, 2]).expect("build meta");
        assert_eq!(meta.cu_seqlens, vec![0, 3, 4, 9, 11]);
        assert_eq!(meta.max_seqlen, 5);
        assert_eq!(meta.total_tokens, 11);
        assert_eq!(meta.num_seqs, 4);
        assert_eq!(meta.padding_tokens_saved, 9); // 4*5 - 11 = 9
        assert_eq!(meta.last_token_indices(), vec![2, 3, 8, 10]);

        let cu_t = meta.to_i32_tensor(&ctx).expect("to_i32_tensor");
        assert_eq!(cu_t.rank(), 1);
        assert_eq!(cu_t.dims()[0], 5);
        assert_eq!(cu_t.dtype(), ScalarDType::I32);
        let raw = cu_t.to_raw_bytes(&ctx).expect("raw bytes");
        let decoded: Vec<i32> = raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(decoded, vec![0, 3, 4, 9, 11]);

        // Zero-length sequence in batch
        let meta_zero = VarlenCuSeqlensMeta::build(&[3, 0, 2]).expect("meta with zero seq");
        assert_eq!(meta_zero.cu_seqlens, vec![0, 3, 3, 5]);
        assert_eq!(meta_zero.last_token_indices(), vec![2, 4]);
        assert_eq!(meta_zero.padding_tokens_saved, 4); // 3*3 - 5 = 4

        // Error cases
        assert!(VarlenCuSeqlensMeta::build(&[]).is_err());
        assert!(VarlenCuSeqlensMeta::build(&[i32::MAX as usize, 1]).is_err());
    }

    #[test]
    fn test_pack_unpack_roundtrip_3d_and_4d() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");

        // 3D: [B=3, max_S=5, D=4]
        let (b, max_s, d) = (3usize, 5usize, 4usize);
        let seq_lens = [5usize, 2, 3];
        let mut padded_data = vec![999.0f32; b * max_s * d];
        for bi in 0..b {
            for t in 0..seq_lens[bi] {
                for di in 0..d {
                    padded_data[(bi * max_s + t) * d + di] = (bi * 100 + t * 10 + di) as f32;
                }
            }
        }
        let padded = DenseTensor::from_f32_slice(&ctx, &[b as i64, max_s as i64, d as i64], &padded_data)
            .expect("padded 3d");
        let (packed, meta) = pack_varlen_f32(&ctx, &padded, &seq_lens).expect("pack 3d");
        assert_eq!(packed.rank(), 2);
        assert_eq!(&packed.dims()[..2], &[10, 4]);
        assert_eq!(meta.cu_seqlens, vec![0, 5, 7, 10]);
        assert_eq!(meta.padding_tokens_saved, 5);

        let unpacked = unpack_varlen_f32(&ctx, &packed, &meta.cu_seqlens, max_s, -7.5)
            .expect("unpack 3d");
        assert_eq!(unpacked.rank(), 3);
        assert_eq!(&unpacked.dims()[..3], &[3, 5, 4]);
        let unpacked_v = unpacked.to_f32_vec(&ctx).expect("unpacked 3d vec");
        for bi in 0..b {
            for t in 0..max_s {
                for di in 0..d {
                    let got = unpacked_v[(bi * max_s + t) * d + di];
                    let expected = if t < seq_lens[bi] {
                        (bi * 100 + t * 10 + di) as f32
                    } else {
                        -7.5
                    };
                    assert_eq!(got, expected, "3d mismatch at b={bi}, t={t}, d={di}");
                }
            }
        }

        // 4D: [B=3, max_S=4, H=2, D=3] with a zero-length sequence in the middle
        let (b4, max_s4, h4, d4) = (3usize, 4usize, 2usize, 3usize);
        let seq_lens4 = [4usize, 0, 2];
        let mut pad4_data = vec![-123.0f32; b4 * max_s4 * h4 * d4];
        for bi in 0..b4 {
            for t in 0..seq_lens4[bi] {
                for hi in 0..h4 {
                    for di in 0..d4 {
                        pad4_data[((bi * max_s4 + t) * h4 + hi) * d4 + di] =
                            (bi * 1000 + t * 100 + hi * 10 + di) as f32;
                    }
                }
            }
        }
        let pad4 = DenseTensor::from_f32_slice(
            &ctx,
            &[b4 as i64, max_s4 as i64, h4 as i64, d4 as i64],
            &pad4_data,
        )
        .expect("padded 4d");
        let (packed4, meta4) = pack_varlen_f32(&ctx, &pad4, &seq_lens4).expect("pack 4d");
        assert_eq!(packed4.rank(), 3);
        assert_eq!(&packed4.dims()[..3], &[6, 2, 3]);
        assert_eq!(meta4.cu_seqlens, vec![0, 4, 4, 6]);
        assert_eq!(meta4.padding_tokens_saved, 6);

        let unp4 = unpack_varlen_f32(&ctx, &packed4, &meta4.cu_seqlens, max_s4, 0.0)
            .expect("unpack 4d");
        assert_eq!(unp4.rank(), 4);
        assert_eq!(&unp4.dims()[..4], &[3, 4, 2, 3]);
        let unp4_v = unp4.to_f32_vec(&ctx).expect("unp4 vec");
        for bi in 0..b4 {
            for t in 0..max_s4 {
                for hi in 0..h4 {
                    for di in 0..d4 {
                        let got = unp4_v[((bi * max_s4 + t) * h4 + hi) * d4 + di];
                        let expected = if t < seq_lens4[bi] {
                            (bi * 1000 + t * 100 + hi * 10 + di) as f32
                        } else {
                            0.0
                        };
                        assert_eq!(got, expected, "4d mismatch at b={bi}, t={t}, h={hi}, d={di}");
                    }
                }
            }
        }

        // Validation error checks
        assert!(pack_varlen_f32(&ctx, &padded, &[1, 2]).is_err());
        assert!(pack_varlen_f32(&ctx, &padded, &[6, 1, 1]).is_err());
        assert!(unpack_varlen_f32(&ctx, &packed, &[0, 5, 7, 9], max_s, 0.0).is_err());
        assert!(unpack_varlen_f32(&ctx, &packed, &[0, 5, 7, 10], 4, 0.0).is_err());
        assert!(unpack_varlen_f32(&ctx, &packed, &[1, 5, 7, 10], max_s, 0.0).is_err());
    }

    #[test]
    fn test_pack_varlen_slices() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let s0_data: Vec<f32> = (0..3 * 2 * 4).map(|i| i as f32).collect();
        let s1_data: Vec<f32> = (0..1 * 2 * 4).map(|i| 100.0 + i as f32).collect();
        let s2_data: Vec<f32> = (0..5 * 2 * 4).map(|i| 200.0 + i as f32).collect();

        let s0 = DenseTensor::from_f32_slice(&ctx, &[3, 2, 4], &s0_data).expect("s0");
        let s_empty = DenseTensor::allocate(&ctx, &[0, 2, 4], ScalarDType::F32).expect("s_empty");
        let s1 = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4], &s1_data).expect("s1");
        let s2 = DenseTensor::from_f32_slice(&ctx, &[5, 2, 4], &s2_data).expect("s2");

        let (packed, meta) =
            pack_varlen_slices(&ctx, &[&s0, &s_empty, &s1, &s2]).expect("pack slices");
        assert_eq!(packed.rank(), 3);
        assert_eq!(&packed.dims()[..3], &[9, 2, 4]);
        assert_eq!(meta.cu_seqlens, vec![0, 3, 3, 4, 9]);
        assert_eq!(meta.max_seqlen, 5);
        assert_eq!(meta.total_tokens, 9);
        assert_eq!(meta.num_seqs, 4);
        assert_eq!(meta.padding_tokens_saved, 11); // 4*5 - 9 = 11

        let mut expected = Vec::new();
        expected.extend_from_slice(&s0_data);
        expected.extend_from_slice(&s1_data);
        expected.extend_from_slice(&s2_data);
        assert_eq!(packed.to_f32_vec(&ctx).expect("packed vec"), expected);

        // Non-F32 (I32) dtype preservation
        let i0 = i32_tensor_from_slice(&ctx, &[2, 2], &[1, 2, 3, 4]).expect("i0");
        let i1 = i32_tensor_from_slice(&ctx, &[1, 2], &[5, 6]).expect("i1");
        let (i_packed, i_meta) = pack_varlen_slices(&ctx, &[&i0, &i1]).expect("pack i32");
        assert_eq!(i_packed.dtype(), ScalarDType::I32);
        assert_eq!(&i_packed.dims()[..2], &[3, 2]);
        assert_eq!(i_meta.cu_seqlens, vec![0, 2, 3]);

        // Error checks
        let bad_trailing = DenseTensor::zeros_f32(&ctx, &[2, 3, 4]).expect("bad");
        assert!(pack_varlen_slices(&ctx, &[]).is_err());
        assert!(pack_varlen_slices(&ctx, &[&s0, &bad_trailing]).is_err());
        assert!(pack_varlen_slices(&ctx, &[&s0, &i0]).is_err());
    }

    #[test]
    fn test_gather_varlen_indices_and_last_tokens() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let (total, d) = (9usize, 4usize);
        let data: Vec<f32> = (0..total * d).map(|i| i as f32).collect();
        let packed = DenseTensor::from_f32_slice(&ctx, &[total as i64, d as i64], &data)
            .expect("packed 2d");

        // Selective gather (e.g., decode + final prefill tokens, including duplicates)
        let sel = gather_varlen_indices(&ctx, &packed, &[2, 3, 8, 3]).expect("gather");
        assert_eq!(&sel.dims()[..2], &[4, 4]);
        let sel_v = sel.to_f32_vec(&ctx).expect("sel vec");
        for (out_row, &src_row) in [2usize, 3, 8, 3].iter().enumerate() {
            for c in 0..d {
                assert_eq!(sel_v[out_row * d + c], data[src_row * d + c]);
            }
        }

        // Empty indices gather
        let empty = gather_varlen_indices(&ctx, &packed, &[]).expect("gather empty");
        assert_eq!(&empty.dims()[..2], &[0, 4]);

        // Last token gather: cu_seqlens = [0, 3, 4, 9] -> rows [2, 3, 8]
        let last = gather_varlen_last_tokens(&ctx, &packed, &[0, 3, 4, 9]).expect("last tokens");
        assert_eq!(&last.dims()[..2], &[3, 4]);
        let last_v = last.to_f32_vec(&ctx).expect("last vec");
        for (bi, &src_row) in [2usize, 3, 8].iter().enumerate() {
            for c in 0..d {
                assert_eq!(last_v[bi * d + c], data[src_row * d + c]);
            }
        }

        // 3D packed tensor [total, H, D]
        let packed_3d = packed.reshape(&[9, 2, 2]).expect("reshape 3d");
        let last_3d =
            gather_varlen_last_tokens(&ctx, &packed_3d, &[0, 3, 3, 9]).expect("last 3d with zero");
        assert_eq!(&last_3d.dims()[..3], &[2, 2, 2]);
        assert_eq!(
            last_3d.to_f32_vec(&ctx).expect("last 3d vec"),
            [&data[2 * 4..3 * 4], &data[8 * 4..9 * 4]].concat()
        );

        // Out-of-bounds / negative indices rejected
        assert!(gather_varlen_indices(&ctx, &packed, &[-1]).is_err());
        assert!(gather_varlen_indices(&ctx, &packed, &[9]).is_err());
        assert!(gather_varlen_last_tokens(&ctx, &packed, &[0, 3, 8]).is_err());
    }

    #[test]
    fn test_varlen_pack_flash_attn_varlen_numerical_equivalence() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let seq_lens = [7usize, 1, 5, 3];
        let b = seq_lens.len();
        let max_s = 7usize;
        let h_q = 4usize;
        let h_kv = 2usize; // GQA 2:1
        let d = 16usize;

        // Fill padding positions with huge sentinel values (1e4) to verify zero padding leakage.
        let mut q_pad_data = vec![1.0e4f32; b * max_s * h_q * d];
        let mut k_pad_data = vec![1.0e4f32; b * max_s * h_kv * d];
        let mut v_pad_data = vec![1.0e4f32; b * max_s * h_kv * d];

        let mut seed = 1usize;
        for bi in 0..b {
            for t in 0..seq_lens[bi] {
                for hi in 0..h_q {
                    for di in 0..d {
                        q_pad_data[((bi * max_s + t) * h_q + hi) * d + di] = det_val(seed);
                        seed += 1;
                    }
                }
                for hi in 0..h_kv {
                    for di in 0..d {
                        k_pad_data[((bi * max_s + t) * h_kv + hi) * d + di] = det_val(seed);
                        seed += 1;
                        v_pad_data[((bi * max_s + t) * h_kv + hi) * d + di] = det_val(seed);
                        seed += 1;
                    }
                }
            }
        }

        let q_pad = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, max_s as i64, h_q as i64, d as i64],
            &q_pad_data,
        )
        .expect("q_pad");
        let k_pad = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, max_s as i64, h_kv as i64, d as i64],
            &k_pad_data,
        )
        .expect("k_pad");
        let v_pad = DenseTensor::from_f32_slice(
            &ctx,
            &[b as i64, max_s as i64, h_kv as i64, d as i64],
            &v_pad_data,
        )
        .expect("v_pad");

        let (q_packed, meta) = pack_varlen_f32(&ctx, &q_pad, &seq_lens).expect("pack q");
        let (k_packed, meta_k) = pack_varlen_f32(&ctx, &k_pad, &seq_lens).expect("pack k");
        let (v_packed, _) = pack_varlen_f32(&ctx, &v_pad, &seq_lens).expect("pack v");
        assert_eq!(meta, meta_k);
        assert_eq!(meta.padding_tokens_saved, (b * max_s - 16) as u64);

        let cu_t = meta.to_i32_tensor(&ctx).expect("cu tensor");

        for is_causal in [true, false] {
            let params = if is_causal {
                VarlenFlashAttnParams::causal(d)
            } else {
                VarlenFlashAttnParams::bidirectional(d)
            };

            let (out_packed, _lse_packed) =
                flash_attn_varlen(&ctx, &q_packed, &k_packed, &v_packed, &cu_t, &cu_t, &params)
                    .expect("packed flash_attn_varlen");
            let out_unpacked =
                unpack_varlen_f32(&ctx, &out_packed, &meta.cu_seqlens, max_s, 0.0)
                    .expect("unpack out");
            let out_unpacked_v = out_unpacked.to_f32_vec(&ctx).expect("unpacked out vec");

            let last_tok_out = gather_varlen_last_tokens(&ctx, &out_packed, &meta.cu_seqlens)
                .expect("gather last tokens");
            let last_tok_v = last_tok_out.to_f32_vec(&ctx).expect("last tok vec");

            let mut max_abs_err = 0.0f32;
            let mut max_last_err = 0.0f32;

            for (bi, &sl) in seq_lens.iter().enumerate() {
                let mut q_single = Vec::with_capacity(sl * h_q * d);
                let mut k_single = Vec::with_capacity(sl * h_kv * d);
                let mut v_single = Vec::with_capacity(sl * h_kv * d);
                for t in 0..sl {
                    let qb = (bi * max_s + t) * h_q * d;
                    q_single.extend_from_slice(&q_pad_data[qb..qb + h_q * d]);
                    let kb = (bi * max_s + t) * h_kv * d;
                    k_single.extend_from_slice(&k_pad_data[kb..kb + h_kv * d]);
                    v_single.extend_from_slice(&v_pad_data[kb..kb + h_kv * d]);
                }
                let qt = DenseTensor::from_f32_slice(&ctx, &[sl as i64, h_q as i64, d as i64], &q_single)
                    .expect("qt");
                let kt = DenseTensor::from_f32_slice(&ctx, &[sl as i64, h_kv as i64, d as i64], &k_single)
                    .expect("kt");
                let vt = DenseTensor::from_f32_slice(&ctx, &[sl as i64, h_kv as i64, d as i64], &v_single)
                    .expect("vt");
                let cu_single = i32_tensor_from_slice(&ctx, &[2], &[0, sl as i32]).expect("cu_s");

                let (ref_out, _) =
                    flash_attn_varlen(&ctx, &qt, &kt, &vt, &cu_single, &cu_single, &params)
                        .expect("single flash_attn_varlen");
                let ref_v = ref_out.to_f32_vec(&ctx).expect("ref vec");

                for t in 0..sl {
                    for hi in 0..h_q {
                        for di in 0..d {
                            let ref_val = ref_v[(t * h_q + hi) * d + di];
                            let got_val =
                                out_unpacked_v[((bi * max_s + t) * h_q + hi) * d + di];
                            max_abs_err = max_abs_err.max((ref_val - got_val).abs());
                        }
                    }
                }
                // Check final token gather matches sequential final token
                for hi in 0..h_q {
                    for di in 0..d {
                        let ref_last = ref_v[((sl - 1) * h_q + hi) * d + di];
                        let got_last = last_tok_v[(bi * h_q + hi) * d + di];
                        max_last_err = max_last_err.max((ref_last - got_last).abs());
                    }
                }
                // Check padding slots are cleanly zeroed
                for t in sl..max_s {
                    for hi in 0..h_q {
                        for di in 0..d {
                            assert_eq!(
                                out_unpacked_v[((bi * max_s + t) * h_q + hi) * d + di],
                                0.0
                            );
                        }
                    }
                }
            }

            assert!(
                max_abs_err < 1e-5,
                "is_causal={is_causal}: max_abs_err={max_abs_err} >= 1e-5"
            );
            assert!(
                max_last_err < 1e-5,
                "is_causal={is_causal}: max_last_err={max_last_err} >= 1e-5"
            );
        }

        // Mixed chunked prefill + decode equivalence using `pack_varlen_slices`
        let q_lens = [4usize, 1, 3, 1];
        let k_lens = [4usize, 6, 5, 3];
        let mut q_slices = Vec::new();
        let mut k_slices = Vec::new();
        let mut v_slices = Vec::new();
        for (&ql, &kl) in q_lens.iter().zip(k_lens.iter()) {
            let qd: Vec<f32> = (0..ql * h_q * d)
                .map(|_| {
                    seed += 1;
                    det_val(seed)
                })
                .collect();
            let kd: Vec<f32> = (0..kl * h_kv * d)
                .map(|_| {
                    seed += 1;
                    det_val(seed)
                })
                .collect();
            let vd: Vec<f32> = (0..kl * h_kv * d)
                .map(|_| {
                    seed += 1;
                    det_val(seed)
                })
                .collect();
            q_slices.push(
                DenseTensor::from_f32_slice(&ctx, &[ql as i64, h_q as i64, d as i64], &qd)
                    .expect("qs"),
            );
            k_slices.push(
                DenseTensor::from_f32_slice(&ctx, &[kl as i64, h_kv as i64, d as i64], &kd)
                    .expect("ks"),
            );
            v_slices.push(
                DenseTensor::from_f32_slice(&ctx, &[kl as i64, h_kv as i64, d as i64], &vd)
                    .expect("vs"),
            );
        }
        let q_refs: Vec<&DenseTensor> = q_slices.iter().collect();
        let k_refs: Vec<&DenseTensor> = k_slices.iter().collect();
        let v_refs: Vec<&DenseTensor> = v_slices.iter().collect();

        let (qp, mq) = pack_varlen_slices(&ctx, &q_refs).expect("pack q slices");
        let (kp, mk) = pack_varlen_slices(&ctx, &k_refs).expect("pack k slices");
        let (vp, _) = pack_varlen_slices(&ctx, &v_refs).expect("pack v slices");
        let cu_q_t = mq.to_i32_tensor(&ctx).expect("cu_q");
        let cu_k_t = mk.to_i32_tensor(&ctx).expect("cu_k");

        let params = VarlenFlashAttnParams::causal(d);
        let (mixed_out, _) =
            flash_attn_varlen(&ctx, &qp, &kp, &vp, &cu_q_t, &cu_k_t, &params).expect("mixed attn");
        let mixed_v = mixed_out.to_f32_vec(&ctx).expect("mixed vec");

        let mut mixed_max_err = 0.0f32;
        for bi in 0..q_lens.len() {
            let cu_qs = i32_tensor_from_slice(&ctx, &[2], &[0, q_lens[bi] as i32]).expect("cu_qs");
            let cu_ks = i32_tensor_from_slice(&ctx, &[2], &[0, k_lens[bi] as i32]).expect("cu_ks");
            let (ref_o, _) = flash_attn_varlen(
                &ctx,
                &q_slices[bi],
                &k_slices[bi],
                &v_slices[bi],
                &cu_qs,
                &cu_ks,
                &params,
            )
            .expect("single mixed");
            let ref_ov = ref_o.to_f32_vec(&ctx).expect("ref ov");
            let tok_start = mq.cu_seqlens[bi] as usize;
            let tok_end = mq.cu_seqlens[bi + 1] as usize;
            let got_slice = &mixed_v[tok_start * h_q * d..tok_end * h_q * d];
            for (&a, &b_val) in ref_ov.iter().zip(got_slice.iter()) {
                mixed_max_err = mixed_max_err.max((a - b_val).abs());
            }
        }
        assert!(
            mixed_max_err < 1e-5,
            "mixed prefill+decode max_abs_err={mixed_max_err} >= 1e-5"
        );
    }
}
