//! Continuous Batching Varlen Sequence Packaging (`161` leaf):
//! Translates `StepSchedulePlan` (or raw mixed decode + chunked-prefill inputs)
//! into a zero-padding ragged 1D `VarlenPackedBatch` ready for `flash_attn_varlen`
//! and selective LM-head logits projection.

use std::collections::HashSet;

use super::{SeqId, ServeError, ServeResult, StepSchedulePlan};

const I32_MAX_U32: u32 = i32::MAX as u32;

/// Execution role of a single sequence slot packed into a varlen iteration batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarlenSlotKind {
    PrefillChunk {
        start_pos: u32,
        chunk_len: u32,
        is_final_chunk: bool,
    },
    Decode {
        pos: u32,
        num_new_tokens: u32,
    },
}

/// Per-sequence slice descriptor inside a zero-padding ragged 1D [`VarlenPackedBatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarlenSeqSlot {
    pub seq_id: SeqId,
    pub kind: VarlenSlotKind,
    /// Start index inside `packed_token_ids` and `position_ids`.
    pub q_offset: u32,
    /// Number of query tokens scheduled for this sequence in this iteration.
    pub q_len: u32,
    /// Existing KV cache length prior to this iteration.
    pub kv_len_before: u32,
    /// Total KV cache length after appending this iteration's tokens (`kv_len_before + q_len`).
    pub kv_len_after: u32,
    /// Token index in `0..total_tokens` whose hidden state must be projected by the LM head.
    /// `Some(q_offset + q_len - 1)` for `Decode` or final `PrefillChunk`; `None` for intermediate
    /// prefill chunks so the LM head skips unnecessary vocabulary projections.
    pub logits_token_index: Option<u32>,
}

impl VarlenSeqSlot {
    pub const fn is_decode(&self) -> bool {
        matches!(self.kind, VarlenSlotKind::Decode { .. })
    }

    pub const fn is_prefill(&self) -> bool {
        matches!(self.kind, VarlenSlotKind::PrefillChunk { .. })
    }

    pub const fn needs_logits(&self) -> bool {
        self.logits_token_index.is_some()
    }
}

/// Borrowed per-sequence token and KV state input for [`VarlenBatchPacker::pack_mixed_inputs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarlenSequenceInput<'a> {
    pub seq_id: SeqId,
    pub token_ids: &'a [u32],
    pub start_pos: u32,
    pub kv_len_before: u32,
    pub is_decode: bool,
    pub is_final_chunk: bool,
}

/// Zero-padding ragged 1D token batch ready for `flash_attn_varlen` and mixed prefill+decode execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarlenPackedBatch {
    pub iteration_id: u64,
    pub slots: Vec<VarlenSeqSlot>,
    pub seq_ids_u64: Vec<u64>,
    /// Ragged 1D packed token IDs (`[total_tokens]`, zero padding).
    pub packed_token_ids: Vec<u32>,
    /// Exact per-token RoPE position IDs (`[total_tokens]`).
    pub position_ids: Vec<i32>,
    /// Cumulative query sequence lengths (`[num_seqs + 1]`).
    pub cu_seqlens_q: Vec<i32>,
    /// Cumulative post-step KV lengths (`[num_seqs + 1]`, accumulating `kv_len_after`).
    pub cu_seqlens_k: Vec<i32>,
    pub max_seqlen_q: u32,
    pub max_seqlen_k: u32,
    pub total_tokens: u32,
    pub total_kv_tokens: u32,
    pub num_decode_seqs: u32,
    pub num_prefill_seqs: u32,
    /// Sorted token indices in `0..total_tokens` whose logits must be projected.
    pub logits_gather_indices: Vec<i32>,
    /// Matching indices into `slots` corresponding to each entry in `logits_gather_indices`.
    pub logits_slot_indices: Vec<usize>,
    /// Number of pad tokens eliminated relative to a dense `[num_seqs, max_seqlen_q]` batch.
    pub padding_tokens_saved: u64,
    /// Packing efficiency in parts-per-million (`total_tokens / padded_tokens * 1_000_000`, or `1_000_000` if empty).
    pub packing_efficiency_ppm: u32,
}

impl VarlenPackedBatch {
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn num_seqs(&self) -> usize {
        self.slots.len()
    }

    pub fn is_mixed_prefill_decode(&self) -> bool {
        self.num_decode_seqs > 0 && self.num_prefill_seqs > 0
    }

    pub fn is_pure_decode(&self) -> bool {
        self.num_decode_seqs > 0 && self.num_prefill_seqs == 0
    }

    pub fn is_pure_prefill(&self) -> bool {
        self.num_prefill_seqs > 0 && self.num_decode_seqs == 0
    }

    /// Verifies every structural, indexing, monotonicity, and efficiency invariant of this batch.
    pub fn validate(&self) -> ServeResult<()> {
        let num_seqs = self.slots.len();
        if self.seq_ids_u64.len() != num_seqs {
            return Err(ServeError::InvalidConfig {
                reason: "seq_ids_u64 length does not match slots length",
            });
        }
        if self.packed_token_ids.len() != self.total_tokens as usize {
            return Err(ServeError::InvalidConfig {
                reason: "packed_token_ids length does not match total_tokens",
            });
        }
        if self.position_ids.len() != self.total_tokens as usize {
            return Err(ServeError::InvalidConfig {
                reason: "position_ids length does not match total_tokens",
            });
        }
        if self.cu_seqlens_q.len() != num_seqs + 1 || self.cu_seqlens_k.len() != num_seqs + 1 {
            return Err(ServeError::InvalidConfig {
                reason: "cu_seqlens_q/cu_seqlens_k length must equal num_seqs + 1",
            });
        }
        if self.cu_seqlens_q[0] != 0 || self.cu_seqlens_k[0] != 0 {
            return Err(ServeError::InvalidConfig {
                reason: "cu_seqlens_q[0] and cu_seqlens_k[0] must be 0",
            });
        }
        if self.logits_gather_indices.len() != self.logits_slot_indices.len() {
            return Err(ServeError::InvalidConfig {
                reason: "logits_gather_indices length does not match logits_slot_indices length",
            });
        }

        let mut seen_seqs = HashSet::with_capacity(num_seqs);
        let mut running_q = 0u32;
        let mut running_k = 0u32;
        let mut max_q = 0u32;
        let mut max_k = 0u32;
        let mut decode_cnt = 0u32;
        let mut prefill_cnt = 0u32;
        let mut logits_cursor = 0usize;

        for (slot_idx, slot) in self.slots.iter().enumerate() {
            if !seen_seqs.insert(slot.seq_id) {
                return Err(ServeError::InvalidConfig {
                    reason: "duplicate seq_id found in VarlenPackedBatch",
                });
            }
            if self.seq_ids_u64[slot_idx] != slot.seq_id.raw() {
                return Err(ServeError::InvalidConfig {
                    reason: "seq_ids_u64 entry does not match slot.seq_id",
                });
            }
            if slot.q_len == 0 {
                return Err(ServeError::InvalidConfig {
                    reason: "slot.q_len must be > 0",
                });
            }
            if slot.q_offset != running_q {
                return Err(ServeError::InvalidConfig {
                    reason: "slot.q_offset is not contiguous with previous slots",
                });
            }
            let expected_kv_after = slot
                .kv_len_before
                .checked_add(slot.q_len)
                .ok_or(ServeError::InvalidConfig {
                    reason: "slot kv_len_before + q_len overflow",
                })?;
            if slot.kv_len_after != expected_kv_after || slot.kv_len_after > I32_MAX_U32 {
                return Err(ServeError::InvalidConfig {
                    reason: "slot.kv_len_after mismatch or exceeds i32::MAX",
                });
            }

            let (start_pos, expects_logits) = match slot.kind {
                VarlenSlotKind::Decode {
                    pos,
                    num_new_tokens,
                } => {
                    if num_new_tokens != slot.q_len {
                        return Err(ServeError::InvalidConfig {
                            reason: "Decode slot num_new_tokens does not match q_len",
                        });
                    }
                    decode_cnt += 1;
                    (pos, true)
                }
                VarlenSlotKind::PrefillChunk {
                    start_pos,
                    chunk_len,
                    is_final_chunk,
                } => {
                    if chunk_len != slot.q_len {
                        return Err(ServeError::InvalidConfig {
                            reason: "PrefillChunk slot chunk_len does not match q_len",
                        });
                    }
                    prefill_cnt += 1;
                    (start_pos, is_final_chunk)
                }
            };

            let next_q = running_q
                .checked_add(slot.q_len)
                .filter(|&v| v <= I32_MAX_U32)
                .ok_or(ServeError::InvalidConfig {
                    reason: "cu_seqlens_q overflow beyond i32::MAX",
                })?;
            let next_k = running_k
                .checked_add(slot.kv_len_after)
                .filter(|&v| v <= I32_MAX_U32)
                .ok_or(ServeError::InvalidConfig {
                    reason: "cu_seqlens_k overflow beyond i32::MAX",
                })?;

            if self.cu_seqlens_q[slot_idx + 1] != next_q as i32 {
                return Err(ServeError::InvalidConfig {
                    reason: "cu_seqlens_q does not match cumulative slot q_len",
                });
            }
            if self.cu_seqlens_k[slot_idx + 1] != next_k as i32 {
                return Err(ServeError::InvalidConfig {
                    reason: "cu_seqlens_k does not match cumulative slot kv_len_after",
                });
            }

            // Validate RoPE position_ids monotonicity & exact values for this slot.
            let last_pos = start_pos
                .checked_add(slot.q_len - 1)
                .filter(|&v| v <= I32_MAX_U32)
                .ok_or(ServeError::InvalidConfig {
                    reason: "slot position_ids overflow beyond i32::MAX",
                })?;
            let _ = last_pos;
            for tok_offset in 0..slot.q_len {
                let idx = (slot.q_offset + tok_offset) as usize;
                let expected_pos = (start_pos + tok_offset) as i32;
                if self.position_ids[idx] != expected_pos {
                    return Err(ServeError::InvalidConfig {
                        reason: "position_ids mismatch for packed slot token",
                    });
                }
            }

            let expected_logits_idx = if expects_logits {
                Some(slot.q_offset + slot.q_len - 1)
            } else {
                None
            };
            if slot.logits_token_index != expected_logits_idx {
                return Err(ServeError::InvalidConfig {
                    reason: "slot.logits_token_index does not match slot kind",
                });
            }
            if let Some(tok_idx) = expected_logits_idx {
                if logits_cursor >= self.logits_gather_indices.len()
                    || self.logits_gather_indices[logits_cursor] != tok_idx as i32
                    || self.logits_slot_indices[logits_cursor] != slot_idx
                {
                    return Err(ServeError::InvalidConfig {
                        reason: "logits_gather_indices/logits_slot_indices out of sync with slots",
                    });
                }
                logits_cursor += 1;
            }

            running_q = next_q;
            running_k = next_k;
            if slot.q_len > max_q {
                max_q = slot.q_len;
            }
            if slot.kv_len_after > max_k {
                max_k = slot.kv_len_after;
            }
        }

        if logits_cursor != self.logits_gather_indices.len() {
            return Err(ServeError::InvalidConfig {
                reason: "trailing unmatched entries in logits_gather_indices",
            });
        }
        if running_q != self.total_tokens || running_k != self.total_kv_tokens {
            return Err(ServeError::InvalidConfig {
                reason: "total_tokens/total_kv_tokens mismatch with cumulative slot lengths",
            });
        }
        if max_q != self.max_seqlen_q || max_k != self.max_seqlen_k {
            return Err(ServeError::InvalidConfig {
                reason: "max_seqlen_q/max_seqlen_k mismatch with slot lengths",
            });
        }
        if decode_cnt != self.num_decode_seqs || prefill_cnt != self.num_prefill_seqs {
            return Err(ServeError::InvalidConfig {
                reason: "num_decode_seqs/num_prefill_seqs mismatch with slot kinds",
            });
        }

        let (expected_saved, expected_ppm) =
            compute_packing_stats(num_seqs, self.max_seqlen_q, self.total_tokens);
        if self.padding_tokens_saved != expected_saved
            || self.packing_efficiency_ppm != expected_ppm
        {
            return Err(ServeError::InvalidConfig {
                reason: "padding_tokens_saved or packing_efficiency_ppm mismatch",
            });
        }

        Ok(())
    }
}

/// Stateless packer converting scheduled decode & chunked-prefill sequences into a
/// zero-padding ragged 1D [`VarlenPackedBatch`].
pub struct VarlenBatchPacker;

impl VarlenBatchPacker {
    /// Packs mixed decode and prefill sequence inputs into a single zero-padding ragged 1D batch.
    pub fn pack_mixed_inputs(
        iteration_id: u64,
        inputs: &[VarlenSequenceInput<'_>],
    ) -> ServeResult<VarlenPackedBatch> {
        let num_seqs = inputs.len();
        let total_hint: usize = inputs.iter().map(|inp| inp.token_ids.len()).sum();

        let mut slots = Vec::with_capacity(num_seqs);
        let mut seq_ids_u64 = Vec::with_capacity(num_seqs);
        let mut packed_token_ids = Vec::with_capacity(total_hint);
        let mut position_ids = Vec::with_capacity(total_hint);
        let mut cu_seqlens_q = Vec::with_capacity(num_seqs + 1);
        let mut cu_seqlens_k = Vec::with_capacity(num_seqs + 1);
        let mut logits_gather_indices = Vec::with_capacity(num_seqs);
        let mut logits_slot_indices = Vec::with_capacity(num_seqs);

        cu_seqlens_q.push(0);
        cu_seqlens_k.push(0);

        let mut seen_seqs = HashSet::with_capacity(num_seqs);
        let mut total_tokens = 0u32;
        let mut total_kv_tokens = 0u32;
        let mut max_seqlen_q = 0u32;
        let mut max_seqlen_k = 0u32;
        let mut num_decode_seqs = 0u32;
        let mut num_prefill_seqs = 0u32;

        for (slot_idx, inp) in inputs.iter().enumerate() {
            if inp.token_ids.is_empty() {
                return Err(ServeError::InvalidConfig {
                    reason: "varlen sequence input token_ids must be non-empty",
                });
            }
            if !seen_seqs.insert(inp.seq_id) {
                return Err(ServeError::InvalidConfig {
                    reason: "duplicate seq_id in varlen batch iteration",
                });
            }

            let q_len = u32::try_from(inp.token_ids.len())
                .ok()
                .filter(|&v| v <= I32_MAX_U32)
                .ok_or(ServeError::InvalidConfig {
                    reason: "sequence token_ids length exceeds i32::MAX",
                })?;

            let q_offset = total_tokens;
            let next_total_tokens = total_tokens
                .checked_add(q_len)
                .filter(|&v| v <= I32_MAX_U32)
                .ok_or(ServeError::InvalidConfig {
                    reason: "packed total_tokens exceeds i32::MAX",
                })?;

            let kv_len_after = inp
                .kv_len_before
                .checked_add(q_len)
                .filter(|&v| v <= I32_MAX_U32)
                .ok_or(ServeError::InvalidConfig {
                    reason: "sequence kv_len_after exceeds i32::MAX",
                })?;

            let next_total_kv_tokens = total_kv_tokens
                .checked_add(kv_len_after)
                .filter(|&v| v <= I32_MAX_U32)
                .ok_or(ServeError::InvalidConfig {
                    reason: "packed total_kv_tokens exceeds i32::MAX",
                })?;

            // Validate highest RoPE position ID fits cleanly in i32.
            inp.start_pos
                .checked_add(q_len - 1)
                .filter(|&v| v <= I32_MAX_U32)
                .ok_or(ServeError::InvalidConfig {
                    reason: "sequence position_id exceeds i32::MAX",
                })?;

            packed_token_ids.extend_from_slice(inp.token_ids);
            for offset in 0..q_len {
                position_ids.push((inp.start_pos + offset) as i32);
            }

            let (kind, needs_logits) = if inp.is_decode {
                num_decode_seqs += 1;
                (
                    VarlenSlotKind::Decode {
                        pos: inp.start_pos,
                        num_new_tokens: q_len,
                    },
                    true,
                )
            } else {
                num_prefill_seqs += 1;
                (
                    VarlenSlotKind::PrefillChunk {
                        start_pos: inp.start_pos,
                        chunk_len: q_len,
                        is_final_chunk: inp.is_final_chunk,
                    },
                    inp.is_final_chunk,
                )
            };

            let logits_token_index = if needs_logits {
                let tok_idx = q_offset + q_len - 1;
                logits_gather_indices.push(tok_idx as i32);
                logits_slot_indices.push(slot_idx);
                Some(tok_idx)
            } else {
                None
            };

            slots.push(VarlenSeqSlot {
                seq_id: inp.seq_id,
                kind,
                q_offset,
                q_len,
                kv_len_before: inp.kv_len_before,
                kv_len_after,
                logits_token_index,
            });
            seq_ids_u64.push(inp.seq_id.raw());

            total_tokens = next_total_tokens;
            total_kv_tokens = next_total_kv_tokens;
            cu_seqlens_q.push(total_tokens as i32);
            cu_seqlens_k.push(total_kv_tokens as i32);

            if q_len > max_seqlen_q {
                max_seqlen_q = q_len;
            }
            if kv_len_after > max_seqlen_k {
                max_seqlen_k = kv_len_after;
            }
        }

        let (padding_tokens_saved, packing_efficiency_ppm) =
            compute_packing_stats(slots.len(), max_seqlen_q, total_tokens);

        Ok(VarlenPackedBatch {
            iteration_id,
            slots,
            seq_ids_u64,
            packed_token_ids,
            position_ids,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            total_tokens,
            total_kv_tokens,
            num_decode_seqs,
            num_prefill_seqs,
            logits_gather_indices,
            logits_slot_indices,
            padding_tokens_saved,
            packing_efficiency_ppm,
        })
    }

    /// Translates a [`StepSchedulePlan`] into one unified [`VarlenPackedBatch`], placing
    /// `plan.decode_seqs` first and `plan.prefill_chunks` second (matching
    /// `ContinuousBatchScheduler`'s decode-priority ordering).
    ///
    /// - `fetch_tokens(seq_id, start_pos, len, is_decode) -> ServeResult<Vec<u32>>`
    /// - `fetch_seq_state(seq_id) -> ServeResult<(kv_len_before, total_prompt_len)>`
    pub fn pack_step_plan<FToken, FKv>(
        plan: &StepSchedulePlan,
        mut fetch_tokens: FToken,
        mut fetch_seq_state: FKv,
    ) -> ServeResult<VarlenPackedBatch>
    where
        FToken: FnMut(SeqId, u32, u32, bool) -> ServeResult<Vec<u32>>,
        FKv: FnMut(SeqId) -> ServeResult<(u32, u32)>,
    {
        struct OwnedEntry {
            seq_id: SeqId,
            token_ids: Vec<u32>,
            start_pos: u32,
            kv_len_before: u32,
            is_decode: bool,
            is_final_chunk: bool,
        }

        let total_seqs = plan.decode_seqs.len() + plan.prefill_chunks.len();
        let mut owned = Vec::with_capacity(total_seqs);

        // 1. Decode slots first (matches ContinuousBatchScheduler decode-priority ordering).
        for dec in &plan.decode_seqs {
            if dec.num_new_tokens == 0 {
                return Err(ServeError::InvalidConfig {
                    reason: "DecodeStepItem num_new_tokens must be > 0",
                });
            }
            let (kv_len_before, _total_prompt_len) = fetch_seq_state(dec.seq_id)?;
            let start_pos = kv_len_before;
            let token_ids = fetch_tokens(dec.seq_id, start_pos, dec.num_new_tokens, true)?;
            if token_ids.len() != dec.num_new_tokens as usize {
                return Err(ServeError::InvalidConfig {
                    reason: "fetched decode token count does not match DecodeStepItem::num_new_tokens",
                });
            }
            owned.push(OwnedEntry {
                seq_id: dec.seq_id,
                token_ids,
                start_pos,
                kv_len_before,
                is_decode: true,
                is_final_chunk: true,
            });
        }

        // 2. Chunked prefill slots second, auto-computing is_final_chunk.
        for pf in &plan.prefill_chunks {
            if pf.chunk_len == 0 {
                return Err(ServeError::InvalidConfig {
                    reason: "PrefillChunkItem chunk_len must be > 0",
                });
            }
            let (kv_len_before, total_prompt_len) = fetch_seq_state(pf.seq_id)?;
            let end_pos = pf
                .start_pos
                .checked_add(pf.chunk_len)
                .ok_or(ServeError::InvalidConfig {
                    reason: "PrefillChunkItem start_pos + chunk_len overflow",
                })?;
            let is_final_chunk = end_pos >= total_prompt_len;
            let token_ids = fetch_tokens(pf.seq_id, pf.start_pos, pf.chunk_len, false)?;
            if token_ids.len() != pf.chunk_len as usize {
                return Err(ServeError::InvalidConfig {
                    reason: "fetched prefill token count does not match PrefillChunkItem::chunk_len",
                });
            }
            owned.push(OwnedEntry {
                seq_id: pf.seq_id,
                token_ids,
                start_pos: pf.start_pos,
                kv_len_before,
                is_decode: false,
                is_final_chunk,
            });
        }

        let inputs: Vec<VarlenSequenceInput<'_>> = owned
            .iter()
            .map(|entry| VarlenSequenceInput {
                seq_id: entry.seq_id,
                token_ids: &entry.token_ids,
                start_pos: entry.start_pos,
                kv_len_before: entry.kv_len_before,
                is_decode: entry.is_decode,
                is_final_chunk: entry.is_final_chunk,
            })
            .collect();

        Self::pack_mixed_inputs(plan.iteration_id, &inputs)
    }
}

#[inline]
fn compute_packing_stats(num_seqs: usize, max_seqlen_q: u32, total_tokens: u32) -> (u64, u32) {
    let padded_tokens = (num_seqs as u64).saturating_mul(max_seqlen_q as u64);
    let padding_tokens_saved = padded_tokens.saturating_sub(total_tokens as u64);
    let packing_efficiency_ppm = if padded_tokens == 0 {
        1_000_000
    } else {
        (((total_tokens as u128) * 1_000_000) / (padded_tokens as u128)) as u32
    };
    (padding_tokens_saved, packing_efficiency_ppm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::sched::{
        AdmissionRequest, AsyncWakeHandle, ContinuousBatchScheduler, DecodeStepItem,
        EngineCoreQueue, PrefillChunkItem, TokenBudgetPlanner,
    };
    use std::collections::HashMap;
    use std::sync::Arc;
    use synop_model::ModalityHash;

    fn make_req(
        queue: &EngineCoreQueue,
        prompt: Vec<u32>,
        priority: u8,
        arrival_ns: u64,
    ) -> AdmissionRequest {
        let (req_id, seq_id) = queue.alloc_request_and_seq_id();
        AdmissionRequest {
            req_id,
            seq_id,
            tenant_id: 1,
            priority,
            prompt_tokens: Arc::from(prompt),
            max_new_tokens: 16,
            adapter_slot_id: None,
            mm_hash: ModalityHash::NONE,
            disagg_peer_id: None,
            total_kv_layers: 0,
            arrival_ns,
            requires_hybrid_state: false,
            has_guided_grammar: false,
        }
    }

    #[test]
    fn test_scheduler_mixed_decode_and_chunked_prefill_varlen_pack() {
        let planner = TokenBudgetPlanner {
            step_token_budget: 64,
            max_prefill_chunk_tokens: 8,
            max_running_seqs: 8,
            max_num_batched_prefills: 4,
            kv_page_size: 16,
            ..TokenBudgetPlanner::default()
        };
        let wake = Arc::new(AsyncWakeHandle::new());
        let queue = EngineCoreQueue::new(32, 32, wake).expect("queue init");
        let sched = ContinuousBatchScheduler::new(planner, Arc::clone(&queue)).expect("sched init");

        // Track simulated per-sequence tokens & KV lengths across iterations.
        struct SimSeq {
            prompt: Vec<u32>,
            last_decoded_token: u32,
            kv_len: u32,
        }
        let mut sim: HashMap<SeqId, SimSeq> = HashMap::new();

        // Seq A: short prompt of 6 tokens; run step 1 so it finishes prefill and enters Decoding.
        let prompt_a: Vec<u32> = (100..106).collect();
        let req_a = make_req(&queue, prompt_a.clone(), 10, 1);
        let seq_a = req_a.seq_id;
        sim.insert(
            seq_a,
            SimSeq {
                prompt: prompt_a,
                last_decoded_token: 9001,
                kv_len: 0,
            },
        );
        queue.submit(req_a).expect("submit A");

        let plan1 = sched.plan_next_step(100, 100, 16).expect("plan1");
        assert_eq!(plan1.prefill_chunks.len(), 1);
        assert!(plan1.decode_seqs.is_empty());
        let batch1 = VarlenBatchPacker::pack_step_plan(
            &plan1,
            |sid, start, len, is_decode| {
                assert!(!is_decode);
                let s = &sim[&sid];
                Ok(s.prompt[start as usize..(start + len) as usize].to_vec())
            },
            |sid| {
                let s = &sim[&sid];
                Ok((s.kv_len, s.prompt.len() as u32))
            },
        )
        .expect("pack batch1");
        batch1.validate().expect("batch1 valid");
        assert!(batch1.is_pure_prefill());
        assert_eq!(batch1.logits_gather_indices, vec![5]);
        assert_eq!(batch1.logits_slot_indices, vec![0]);

        // Commit Seq A prefill -> transitions to Decoding with kv_len = 6.
        sim.get_mut(&seq_a).unwrap().kv_len = 6;
        sched
            .commit_step_progress(seq_a, 6, 0, 1, false)
            .expect("commit A");

        // Now submit Seq B (long prompt = 20 tokens -> 3 chunks: 8, 8, 4) and Seq C (short prompt = 5 tokens -> 1 final chunk).
        let prompt_b: Vec<u32> = (200..220).collect();
        let req_b = make_req(&queue, prompt_b.clone(), 8, 2);
        let seq_b = req_b.seq_id;
        sim.insert(
            seq_b,
            SimSeq {
                prompt: prompt_b,
                last_decoded_token: 9002,
                kv_len: 0,
            },
        );
        queue.submit(req_b).expect("submit B");

        let prompt_c: Vec<u32> = (300..305).collect();
        let req_c = make_req(&queue, prompt_c.clone(), 5, 3);
        let seq_c = req_c.seq_id;
        sim.insert(
            seq_c,
            SimSeq {
                prompt: prompt_c,
                last_decoded_token: 9003,
                kv_len: 0,
            },
        );
        queue.submit(req_c).expect("submit C");

        // Step 2: Mixed Decode (Seq A: 1 tok) + Non-final Prefill (Seq B: 8 toks) + Final Prefill (Seq C: 5 toks).
        let plan2 = sched.plan_next_step(100, 100, 16).expect("plan2");
        assert_eq!(plan2.decode_seqs.len(), 1);
        assert_eq!(plan2.prefill_chunks.len(), 2);

        let batch2 = VarlenBatchPacker::pack_step_plan(
            &plan2,
            |sid, start, len, is_decode| {
                let s = &sim[&sid];
                if is_decode {
                    assert_eq!(len, 1);
                    assert_eq!(start, s.kv_len);
                    Ok(vec![s.last_decoded_token])
                } else {
                    Ok(s.prompt[start as usize..(start + len) as usize].to_vec())
                }
            },
            |sid| {
                let s = &sim[&sid];
                Ok((s.kv_len, s.prompt.len() as u32))
            },
        )
        .expect("pack batch2");

        batch2.validate().expect("batch2 valid");
        assert_eq!(batch2.iteration_id, plan2.iteration_id);
        assert!(batch2.is_mixed_prefill_decode());
        assert!(!batch2.is_pure_decode());
        assert!(!batch2.is_pure_prefill());
        assert!(!batch2.is_empty());
        assert_eq!(batch2.num_seqs(), 3);
        assert_eq!(batch2.num_decode_seqs, 1);
        assert_eq!(batch2.num_prefill_seqs, 2);

        // Decode-first ordering: [Seq A (decode), Seq B (prefill chunk 0..8), Seq C (prefill chunk 0..5)].
        assert_eq!(
            batch2.seq_ids_u64,
            vec![seq_a.raw(), seq_b.raw(), seq_c.raw()]
        );
        assert!(batch2.slots[0].is_decode());
        assert!(batch2.slots[0].needs_logits());
        assert_eq!(batch2.slots[0].logits_token_index, Some(0));
        assert_eq!(
            batch2.slots[0].kind,
            VarlenSlotKind::Decode {
                pos: 6,
                num_new_tokens: 1,
            }
        );

        assert!(batch2.slots[1].is_prefill());
        assert!(!batch2.slots[1].needs_logits()); // Non-final chunk: LM head projection skipped!
        assert_eq!(batch2.slots[1].logits_token_index, None);
        assert_eq!(
            batch2.slots[1].kind,
            VarlenSlotKind::PrefillChunk {
                start_pos: 0,
                chunk_len: 8,
                is_final_chunk: false,
            }
        );

        assert!(batch2.slots[2].is_prefill());
        assert!(batch2.slots[2].needs_logits()); // Final chunk: projects last prompt token!
        assert_eq!(batch2.slots[2].logits_token_index, Some(13));
        assert_eq!(
            batch2.slots[2].kind,
            VarlenSlotKind::PrefillChunk {
                start_pos: 0,
                chunk_len: 5,
                is_final_chunk: true,
            }
        );

        // Verify ragged 1D arrays, cu_seqlens, RoPE position_ids, and logits gather indices.
        assert_eq!(batch2.total_tokens, 14);
        assert_eq!(batch2.total_kv_tokens, 20); // 7 + 8 + 5
        assert_eq!(batch2.max_seqlen_q, 8);
        assert_eq!(batch2.max_seqlen_k, 8);
        assert_eq!(batch2.cu_seqlens_q, vec![0, 1, 9, 14]);
        assert_eq!(batch2.cu_seqlens_k, vec![0, 7, 15, 20]);
        assert_eq!(
            batch2.packed_token_ids,
            vec![9001, 200, 201, 202, 203, 204, 205, 206, 207, 300, 301, 302, 303, 304]
        );
        assert_eq!(
            batch2.position_ids,
            vec![6, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4]
        );
        assert_eq!(batch2.logits_gather_indices, vec![0, 13]);
        assert_eq!(batch2.logits_slot_indices, vec![0, 2]);
        assert_eq!(batch2.padding_tokens_saved, 10); // 3 * 8 - 14
        assert!(batch2.padding_tokens_saved > 0);
        assert_eq!(batch2.packing_efficiency_ppm, 583_333);

        // Commit step 2 and advance Seq B through its intermediate (8..16) and final (16..20) chunks.
        sim.get_mut(&seq_a).unwrap().kv_len = 7;
        sim.get_mut(&seq_b).unwrap().kv_len = 8;
        sim.get_mut(&seq_c).unwrap().kv_len = 5;
        sched.commit_step_progress(seq_a, 0, 1, 1, false).unwrap();
        sched.commit_step_progress(seq_b, 8, 0, 1, false).unwrap();
        sched.commit_step_progress(seq_c, 5, 0, 1, false).unwrap();

        // Step 3: Seq A & C decode; Seq B runs chunk 8..16 (still non-final).
        let plan3 = sched.plan_next_step(100, 100, 16).expect("plan3");
        let batch3 = VarlenBatchPacker::pack_step_plan(
            &plan3,
            |sid, start, len, is_decode| {
                let s = &sim[&sid];
                if is_decode {
                    Ok(vec![s.last_decoded_token])
                } else {
                    Ok(s.prompt[start as usize..(start + len) as usize].to_vec())
                }
            },
            |sid| {
                let s = &sim[&sid];
                Ok((s.kv_len, s.prompt.len() as u32))
            },
        )
        .expect("pack batch3");
        batch3.validate().expect("batch3 valid");
        assert!(batch3.is_mixed_prefill_decode());
        assert_eq!(batch3.logits_gather_indices, vec![0, 1]); // Seq B 8..16 skipped
        assert_eq!(batch3.logits_slot_indices, vec![0, 1]);
        assert_eq!(batch3.slots[2].kv_len_before, 8);
        assert_eq!(batch3.slots[2].kv_len_after, 16);
        assert_eq!(batch3.position_ids[2..10], [8, 9, 10, 11, 12, 13, 14, 15]);

        // Commit step 3 and run step 4 where Seq B reaches its final chunk (16..20).
        sim.get_mut(&seq_a).unwrap().kv_len = 8;
        sim.get_mut(&seq_b).unwrap().kv_len = 16;
        sim.get_mut(&seq_c).unwrap().kv_len = 6;
        sched.commit_step_progress(seq_a, 0, 1, 1, false).unwrap();
        sched.commit_step_progress(seq_b, 8, 0, 1, false).unwrap();
        sched.commit_step_progress(seq_c, 0, 1, 1, false).unwrap();

        let plan4 = sched.plan_next_step(100, 100, 16).expect("plan4");
        let batch4 = VarlenBatchPacker::pack_step_plan(
            &plan4,
            |sid, start, len, is_decode| {
                let s = &sim[&sid];
                if is_decode {
                    Ok(vec![s.last_decoded_token])
                } else {
                    Ok(s.prompt[start as usize..(start + len) as usize].to_vec())
                }
            },
            |sid| {
                let s = &sim[&sid];
                Ok((s.kv_len, s.prompt.len() as u32))
            },
        )
        .expect("pack batch4");
        batch4.validate().expect("batch4 valid");
        assert!(batch4.slots[2].needs_logits());
        assert_eq!(
            batch4.slots[2].kind,
            VarlenSlotKind::PrefillChunk {
                start_pos: 16,
                chunk_len: 4,
                is_final_chunk: true,
            }
        );
        assert_eq!(batch4.logits_gather_indices, vec![0, 1, 5]);
        assert_eq!(batch4.logits_slot_indices, vec![0, 1, 2]);
        assert_eq!(batch4.cu_seqlens_q, vec![0, 1, 2, 6]);
        assert_eq!(batch4.cu_seqlens_k, vec![0, 9, 16, 36]); // 9 + 7 + 20
        assert_eq!(batch4.max_seqlen_k, 20);
    }

    #[test]
    fn test_duplicate_seq_id_rejected() {
        let s1 = SeqId::new(1).unwrap();
        let inputs = [
            VarlenSequenceInput {
                seq_id: s1,
                token_ids: &[10, 11],
                start_pos: 0,
                kv_len_before: 0,
                is_decode: false,
                is_final_chunk: true,
            },
            VarlenSequenceInput {
                seq_id: s1,
                token_ids: &[12],
                start_pos: 2,
                kv_len_before: 2,
                is_decode: true,
                is_final_chunk: true,
            },
        ];
        let err = VarlenBatchPacker::pack_mixed_inputs(7, &inputs).unwrap_err();
        assert!(matches!(err, ServeError::InvalidConfig { .. }));

        // Also rejected when a StepSchedulePlan lists the same SeqId in both decode and prefill.
        let plan = StepSchedulePlan {
            iteration_id: 8,
            prefill_chunks: vec![PrefillChunkItem {
                seq_id: s1,
                start_pos: 0,
                chunk_len: 2,
            }],
            decode_seqs: vec![DecodeStepItem {
                seq_id: s1,
                num_new_tokens: 1,
            }],
            admitted_from_remote_kv: Vec::new(),
            preemptions: Vec::new(),
            total_scheduled_tokens: 3,
            estimated_new_kv_pages: 1,
            estimated_new_state_slots: 0,
            budget_utilization_ppm: 100_000,
        };
        let err = VarlenBatchPacker::pack_step_plan(
            &plan,
            |_sid, _start, len, _is_dec| Ok(vec![42; len as usize]),
            |_sid| Ok((0, 4)),
        )
        .unwrap_err();
        assert!(matches!(err, ServeError::InvalidConfig { .. }));
    }

    #[test]
    fn test_empty_token_slice_and_mismatched_fetch_rejected() {
        let s1 = SeqId::new(11).unwrap();
        let empty_inputs = [VarlenSequenceInput {
            seq_id: s1,
            token_ids: &[],
            start_pos: 0,
            kv_len_before: 0,
            is_decode: false,
            is_final_chunk: true,
        }];
        assert!(matches!(
            VarlenBatchPacker::pack_mixed_inputs(1, &empty_inputs),
            Err(ServeError::InvalidConfig { .. })
        ));

        let plan = StepSchedulePlan {
            iteration_id: 2,
            prefill_chunks: vec![PrefillChunkItem {
                seq_id: s1,
                start_pos: 0,
                chunk_len: 4,
            }],
            decode_seqs: Vec::new(),
            admitted_from_remote_kv: Vec::new(),
            preemptions: Vec::new(),
            total_scheduled_tokens: 4,
            estimated_new_kv_pages: 1,
            estimated_new_state_slots: 0,
            budget_utilization_ppm: 100_000,
        };
        // Returning 3 tokens instead of 4 must be rejected.
        assert!(matches!(
            VarlenBatchPacker::pack_step_plan(&plan, |_, _, _, _| Ok(vec![1, 2, 3]), |_| Ok((0, 4))),
            Err(ServeError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn test_i32_overflow_rejected() {
        let s1 = SeqId::new(21).unwrap();
        let s2 = SeqId::new(22).unwrap();

        // Position ID overflow: i32::MAX + 1.
        let pos_overflow = [VarlenSequenceInput {
            seq_id: s1,
            token_ids: &[1, 2],
            start_pos: i32::MAX as u32,
            kv_len_before: 0,
            is_decode: false,
            is_final_chunk: true,
        }];
        assert!(matches!(
            VarlenBatchPacker::pack_mixed_inputs(1, &pos_overflow),
            Err(ServeError::InvalidConfig { .. })
        ));

        // Cumulative cu_seqlens_k overflow across two sequences.
        let kv_overflow = [
            VarlenSequenceInput {
                seq_id: s1,
                token_ids: &[1],
                start_pos: 0,
                kv_len_before: (i32::MAX as u32) - 2,
                is_decode: true,
                is_final_chunk: true,
            },
            VarlenSequenceInput {
                seq_id: s2,
                token_ids: &[2],
                start_pos: 0,
                kv_len_before: 5,
                is_decode: true,
                is_final_chunk: true,
            },
        ];
        assert!(matches!(
            VarlenBatchPacker::pack_mixed_inputs(2, &kv_overflow),
            Err(ServeError::InvalidConfig { .. })
        ));
    }

    #[test]
    fn test_pure_decode_pure_prefill_and_empty_invariants() {
        // 1. Empty batch
        let empty = VarlenBatchPacker::pack_mixed_inputs(0, &[]).expect("empty batch");
        empty.validate().expect("empty valid");
        assert!(empty.is_empty());
        assert_eq!(empty.num_seqs(), 0);
        assert!(!empty.is_mixed_prefill_decode());
        assert!(!empty.is_pure_decode());
        assert!(!empty.is_pure_prefill());
        assert_eq!(empty.cu_seqlens_q, vec![0]);
        assert_eq!(empty.cu_seqlens_k, vec![0]);
        assert_eq!(empty.padding_tokens_saved, 0);
        assert_eq!(empty.packing_efficiency_ppm, 1_000_000);

        let s1 = SeqId::new(101).unwrap();
        let s2 = SeqId::new(102).unwrap();

        // 2. Pure decode batch (uniform 1-token decode -> 100% packing efficiency, 0 padding saved)
        let decode_inputs = [
            VarlenSequenceInput {
                seq_id: s1,
                token_ids: &[77],
                start_pos: 32,
                kv_len_before: 32,
                is_decode: true,
                is_final_chunk: false, // Decode always projects logits even if flag is false.
            },
            VarlenSequenceInput {
                seq_id: s2,
                token_ids: &[88],
                start_pos: 128,
                kv_len_before: 128,
                is_decode: true,
                is_final_chunk: true,
            },
        ];
        let pure_dec = VarlenBatchPacker::pack_mixed_inputs(10, &decode_inputs).expect("pure dec");
        pure_dec.validate().expect("pure dec valid");
        assert!(pure_dec.is_pure_decode());
        assert!(!pure_dec.is_pure_prefill());
        assert!(!pure_dec.is_mixed_prefill_decode());
        assert_eq!(pure_dec.cu_seqlens_q, vec![0, 1, 2]);
        assert_eq!(pure_dec.cu_seqlens_k, vec![0, 33, 162]);
        assert_eq!(pure_dec.position_ids, vec![32, 128]);
        assert_eq!(pure_dec.logits_gather_indices, vec![0, 1]);
        assert_eq!(pure_dec.logits_slot_indices, vec![0, 1]);
        assert_eq!(pure_dec.padding_tokens_saved, 0);
        assert_eq!(pure_dec.packing_efficiency_ppm, 1_000_000);

        // 3. Pure prefill batch (ragged lengths 12 non-final + 3 final -> saves 9 pad tokens)
        let p1: Vec<u32> = (0..12).collect();
        let p2: Vec<u32> = (100..103).collect();
        let prefill_inputs = [
            VarlenSequenceInput {
                seq_id: s1,
                token_ids: &p1,
                start_pos: 0,
                kv_len_before: 0,
                is_decode: false,
                is_final_chunk: false,
            },
            VarlenSequenceInput {
                seq_id: s2,
                token_ids: &p2,
                start_pos: 4,
                kv_len_before: 4,
                is_decode: false,
                is_final_chunk: true,
            },
        ];
        let pure_pf = VarlenBatchPacker::pack_mixed_inputs(11, &prefill_inputs).expect("pure pf");
        pure_pf.validate().expect("pure pf valid");
        assert!(pure_pf.is_pure_prefill());
        assert!(!pure_pf.is_pure_decode());
        assert!(!pure_pf.is_mixed_prefill_decode());
        assert_eq!(pure_pf.cu_seqlens_q, vec![0, 12, 15]);
        assert_eq!(pure_pf.cu_seqlens_k, vec![0, 12, 19]); // 12 + (4 + 3)
        assert_eq!(pure_pf.logits_gather_indices, vec![14]);
        assert_eq!(pure_pf.logits_slot_indices, vec![1]);
        assert_eq!(pure_pf.padding_tokens_saved, 9); // 2 * 12 - 15
        assert_eq!(pure_pf.packing_efficiency_ppm, 625_000); // 15 / 24
    }

    #[test]
    fn test_validate_catches_inconsistencies() {
        let s1 = SeqId::new(1).unwrap();
        let base = VarlenBatchPacker::pack_mixed_inputs(
            5,
            &[VarlenSequenceInput {
                seq_id: s1,
                token_ids: &[10, 20, 30],
                start_pos: 4,
                kv_len_before: 4,
                is_decode: false,
                is_final_chunk: true,
            }],
        )
        .expect("base pack");
        base.validate().expect("base valid");

        let mut bad_cu = base.clone();
        bad_cu.cu_seqlens_q[1] = 2;
        assert!(bad_cu.validate().is_err());

        let mut bad_pos = base.clone();
        bad_pos.position_ids[1] = 99;
        assert!(bad_pos.validate().is_err());

        let mut bad_logits = base.clone();
        bad_logits.logits_gather_indices[0] = 0;
        assert!(bad_logits.validate().is_err());
    }
}
