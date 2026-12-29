//! Long-Context Length Adaptation Trainer (`ContextExtensionCurriculum`, `DocumentPackedBatch`,
//! `ContextExtensionTrainer`).
//!
//! Combines three pillars of long-context continued pretraining & length adaptation on top of
//! `synop-compute` and `synop-math` reverse-mode autograd (`Tape`):
//! 1. **Varlen Document Packing with Position-ID Boundary Reset ($O(T)$ memory)**
//!    ([`pack_documents_for_length_adaptation`]): packs variable-length token documents into
//!    fixed-budget sequences with exact `cu_seqlens[B + 1]`, per-document `position_ids` resetting
//!    to `0` at every document boundary, $O(1)$ mask queries / lazy [`DocumentPackedBatch::build_block_causal_mask`]
//!    without eagerly allocating an $O(T^2)$ `[T, T]` mask buffer, and next-token targets masked
//!    with [`IGNORE_INDEX`] (`-100`) at every document end so cross-entropy loss never bleeds
//!    across packed documents.
//! 2. **Progressive Context Extension Curriculum** ([`ContextExtensionStage`],
//!    [`ContextExtensionCurriculum`]): stages length extension (e.g., `4K -> 16K -> 64K -> 128K`)
//!    with per-stage `target_seq_len`, ABF `rope_theta`, [`RopeScalingConfig`] (`Standard`, `YaRN`,
//!    `DynamicNtk`, `Llama3`, `LongRoPE`, `Linear`, `NtkAware`), `lr_scale`, and `num_steps`,
//!    building the active [`RopeFreqTable`] via [`RopeFreqTable::build`].
//! 3. **Real $O(T)$-Memory Autograd Training Step** ([`ContextExtensionTrainer`]): executes real
//!    `synop_math::Tape` forward + backward through `Tape::rope_scaled_varlen`,
//!    `Tape::flash_attn_varlen` (true $O(T)$-memory ragged FlashAttention-2 forward/backward with
//!    strict `cu_seqlens` document isolation), boundary-masked cross-entropy
//!    (`Tape::cross_entropy_loss_ex`), fused gradient finiteness verification (`VerifiedGrads`),
//!    and fused `AdamW`/`Sgd` parameter updates.

use std::sync::Arc;

use synop_compute::{
    ComputeContext, ComputeError, DenseTensor, LossReduction, RopeFreqTable, RopeScalingConfig,
    VarlenFlashAttnParams, i32_tensor_from_slice,
};
use synop_dtype::PositiveF32;
use synop_math::{AdamW, AdamWConfig, Optimizer, Sgd, SgdConfig, Tape, VerifiedGrads};

use crate::core::config::{FrameworkError, FrameworkResult};
use crate::core::numeric::ensure_finite_f64;

/// Canonical ignore label placed at every packed document-end boundary so next-token loss
/// never predicts the first token of a subsequent packed document.
pub const IGNORE_INDEX: i64 = -100;

/// Unsigned 32-bit sentinel corresponding to [`IGNORE_INDEX`] for device `U32` target tensors
/// passed to `Tape::cross_entropy_loss_ex`.
pub const IGNORE_INDEX_U32: u32 = u32::MAX;

/// Additive attention bias applied to masked positions (future tokens and cross-document pairs).
pub const ATTENTION_MASK_BLOCKED: f32 = -1.0e9;

fn map_compute_err(context: &str, err: ComputeError) -> FrameworkError {
    match err {
        ComputeError::NonFinite { op, index, kind } => FrameworkError::NumericalError(format!(
            "{context}: non-finite value in {op} at index {index}: {kind:?}"
        )),
        other => FrameworkError::PolicyError(format!("{context}: {other}")),
    }
}

// ============================================================================
// 1. Varlen Document Packing with Position-ID Reset & Block-Diagonal Isolation
// ============================================================================

/// A single fixed-budget varlen-packed sequence of variable-length token documents using strictly
/// $O(T)$ host memory (no eager $O(T^2)$ `[T, T]` attention mask allocation).
///
/// Invariants:
/// - `input_ids.len() == target_ids.len() == loss_mask.len() == position_ids.len() == doc_ids.len() == packed_tokens`
/// - `cu_seqlens.len() == num_documents + 1`, starting at `0` and ending at `packed_tokens`
/// - `position_ids` resets to `0` at every `cu_seqlens[d]` document start
/// - Block-diagonal causal mask is evaluated lazily via [`Self::mask_value`] ($O(1)$) or
///   [`Self::build_block_causal_mask`] (explicit diagnostic materialization), while training
///   dispatches directly to $O(T)$-memory `Tape::flash_attn_varlen` via `cu_seqlens`
/// - `target_ids[cu_seqlens[d + 1] - 1] == IGNORE_INDEX` (`-100`) and `loss_mask[..] == false`
///   at every document-end boundary
/// - `padding_tokens_saved = num_documents * max_seq_len - packed_tokens` (savings relative to
///   fixed-budget padded batching with one document per `max_seq_len` row).
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentPackedBatch {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<i64>,
    pub loss_mask: Vec<bool>,
    pub position_ids: Vec<i32>,
    pub doc_ids: Vec<u32>,
    pub cu_seqlens: Vec<u32>,
    pub max_seq_len: usize,
    pub num_documents: usize,
    pub packed_tokens: usize,
    pub padding_tokens_saved: usize,
}

impl DocumentPackedBatch {
    /// Total packed tokens `T` in this batch.
    #[inline]
    pub const fn total_tokens(&self) -> usize {
        self.packed_tokens
    }

    /// Number of tokens participating in next-token cross-entropy loss (excluding doc boundaries).
    #[inline]
    pub fn active_target_tokens(&self) -> usize {
        self.loss_mask.iter().filter(|&&m| m).count()
    }

    /// Evaluates the block-diagonal causal attention mask bias at query `q` and key `k` in $O(1)$
    /// without allocating an $O(T^2)$ mask buffer (`0.0` iff same document and `k <= q`, else
    /// [`ATTENTION_MASK_BLOCKED`]).
    #[inline]
    pub fn mask_value(&self, q: usize, k: usize) -> f32 {
        if self.doc_ids[q] == self.doc_ids[k] && k <= q {
            0.0f32
        } else {
            ATTENTION_MASK_BLOCKED
        }
    }

    /// Lazily materializes the dense `[T, T]` row-major block-diagonal causal attention mask
    /// (`0.0` iff `doc_ids[q] == doc_ids[k] && k <= q`, [`ATTENTION_MASK_BLOCKED`] otherwise)
    /// for diagnostics or small-sequence inspection.
    ///
    /// Production $O(T)$-memory training passes [`Self::cu_seqlens`] directly to
    /// `Tape::flash_attn_varlen` and never allocates this `[T, T]` buffer.
    pub fn build_block_causal_mask(&self) -> Vec<f32> {
        let t = self.packed_tokens;
        let mut mask = vec![ATTENTION_MASK_BLOCKED; t * t];
        for q in 0..t {
            let q_doc = self.doc_ids[q];
            let row = q * t;
            for k in 0..=q {
                if self.doc_ids[k] == q_doc {
                    mask[row + k] = 0.0f32;
                }
            }
        }
        mask
    }

    /// Converts signed [`Self::target_ids`] (`-100` for ignored boundaries) into `U32` targets
    /// using [`IGNORE_INDEX_U32`] for `Tape::cross_entropy_loss_ex`.
    pub fn target_ids_u32_with_ignore(&self) -> Vec<u32> {
        self.target_ids
            .iter()
            .map(|&t| {
                if t == IGNORE_INDEX || t < 0 {
                    IGNORE_INDEX_U32
                } else {
                    t as u32
                }
            })
            .collect()
    }

    /// Validates all structural and boundary-isolation invariants of the packed batch in $O(T)$.
    pub fn validate(&self) -> FrameworkResult<()> {
        let t = self.packed_tokens;
        if t == 0 || self.num_documents == 0 {
            return Err(FrameworkError::EmptyBatch("DocumentPackedBatch::validate"));
        }
        if t > i32::MAX as usize {
            return Err(FrameworkError::InvalidConfig(format!(
                "packed_tokens ({t}) exceeds i32::MAX for cu_seqlens"
            )));
        }
        if self.input_ids.len() != t
            || self.target_ids.len() != t
            || self.loss_mask.len() != t
            || self.position_ids.len() != t
            || self.doc_ids.len() != t
        {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("all per-token vectors of length {t}"),
                actual: format!(
                    "input={}, target={}, mask={}, pos={}, doc={}",
                    self.input_ids.len(),
                    self.target_ids.len(),
                    self.loss_mask.len(),
                    self.position_ids.len(),
                    self.doc_ids.len()
                ),
            });
        }
        if self.cu_seqlens.len() != self.num_documents + 1 {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("cu_seqlens length {}", self.num_documents + 1),
                actual: format!("{}", self.cu_seqlens.len()),
            });
        }
        if self.cu_seqlens[0] != 0 || self.cu_seqlens[self.num_documents] as usize != t {
            return Err(FrameworkError::InvalidConfig(format!(
                "cu_seqlens must start at 0 and end at {t}, got {:?}",
                self.cu_seqlens
            )));
        }
        for d in 0..self.num_documents {
            let start = self.cu_seqlens[d] as usize;
            let end = self.cu_seqlens[d + 1] as usize;
            if end <= start {
                return Err(FrameworkError::InvalidConfig(format!(
                    "non-positive document span [{start}, {end}) at document {d}"
                )));
            }
            if self.position_ids[start] != 0 {
                return Err(FrameworkError::InvalidConfig(format!(
                    "position_ids must reset to 0 at doc {d} boundary (token {start}), got {}",
                    self.position_ids[start]
                )));
            }
            if self.target_ids[end - 1] != IGNORE_INDEX || self.loss_mask[end - 1] {
                return Err(FrameworkError::InvalidConfig(format!(
                    "document-end token {} must be masked with IGNORE_INDEX ({IGNORE_INDEX})",
                    end - 1
                )));
            }
        }
        Ok(())
    }

    fn from_segments(segments: &[&[u32]], max_seq_len: usize) -> FrameworkResult<Self> {
        if segments.is_empty() {
            return Err(FrameworkError::EmptyBatch(
                "DocumentPackedBatch::from_segments",
            ));
        }
        let packed_tokens: usize = segments.iter().map(|s| s.len()).sum();
        if packed_tokens == 0 {
            return Err(FrameworkError::EmptyBatch(
                "DocumentPackedBatch::from_segments (0 tokens)",
            ));
        }
        let num_documents = segments.len();
        let mut input_ids = Vec::with_capacity(packed_tokens);
        let mut target_ids = Vec::with_capacity(packed_tokens);
        let mut loss_mask = Vec::with_capacity(packed_tokens);
        let mut position_ids = Vec::with_capacity(packed_tokens);
        let mut doc_ids = Vec::with_capacity(packed_tokens);
        let mut cu_seqlens = Vec::with_capacity(num_documents + 1);
        cu_seqlens.push(0u32);

        let mut offset = 0usize;
        for (doc_idx, seg) in segments.iter().enumerate() {
            let doc_len = seg.len();
            for (pos, &tok) in seg.iter().enumerate() {
                input_ids.push(tok);
                position_ids.push(pos as i32);
                doc_ids.push(doc_idx as u32);
                if pos + 1 < doc_len {
                    target_ids.push(seg[pos + 1] as i64);
                    loss_mask.push(true);
                } else {
                    target_ids.push(IGNORE_INDEX);
                    loss_mask.push(false);
                }
            }
            offset += doc_len;
            cu_seqlens.push(offset as u32);
        }

        let unpacked_budget_slots = num_documents.saturating_mul(max_seq_len);
        let padding_tokens_saved = unpacked_budget_slots.saturating_sub(packed_tokens);

        let batch = Self {
            input_ids,
            target_ids,
            loss_mask,
            position_ids,
            doc_ids,
            cu_seqlens,
            max_seq_len,
            num_documents,
            packed_tokens,
            padding_tokens_saved,
        };
        batch.validate()?;
        Ok(batch)
    }
}

/// Packs variable-length token documents into fixed-budget [`DocumentPackedBatch`] sequences
/// with per-document `position_ids` resetting to `0`, exact `cu_seqlens[B + 1]`, block-diagonal
/// causal attention masks, and `IGNORE_INDEX` (`-100`) labels at every document-end boundary.
///
/// Documents longer than `max_seq_len` are split into contiguous non-overlapping segments of at
/// most `max_seq_len` tokens. Empty documents are skipped; returns [`FrameworkError::EmptyBatch`]
/// if no non-empty documents remain.
pub fn pack_documents_for_length_adaptation<S: AsRef<[u32]>>(
    documents: &[S],
    max_seq_len: usize,
) -> FrameworkResult<Vec<DocumentPackedBatch>> {
    if max_seq_len < 2 {
        return Err(FrameworkError::InvalidConfig(format!(
            "pack_documents_for_length_adaptation requires max_seq_len >= 2, got {max_seq_len}"
        )));
    }

    let mut segments: Vec<&[u32]> = Vec::new();
    for doc in documents {
        let slice = doc.as_ref();
        if slice.is_empty() {
            continue;
        }
        for chunk in slice.chunks(max_seq_len) {
            segments.push(chunk);
        }
    }

    if segments.is_empty() {
        return Err(FrameworkError::EmptyBatch(
            "pack_documents_for_length_adaptation",
        ));
    }

    let mut batches = Vec::new();
    let mut current: Vec<&[u32]> = Vec::new();
    let mut current_tokens = 0usize;

    for seg in segments {
        if !current.is_empty() && current_tokens + seg.len() > max_seq_len {
            batches.push(DocumentPackedBatch::from_segments(&current, max_seq_len)?);
            current.clear();
            current_tokens = 0;
        }
        current_tokens += seg.len();
        current.push(seg);
    }

    if !current.is_empty() {
        batches.push(DocumentPackedBatch::from_segments(&current, max_seq_len)?);
    }

    Ok(batches)
}

// ============================================================================
// 2. Progressive Context Extension Schedule (`ContextExtensionCurriculum`)
// ============================================================================

/// A single stage in a progressive long-context length-adaptation curriculum.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextExtensionStage {
    /// Human-readable stage identifier (e.g., `"stage0_4k_standard"`, `"stage1_16k_yarn_4x"`).
    pub name: String,
    /// Target sequence length budget for this stage (e.g., `4096`, `16384`, `65536`, `131072`).
    pub target_seq_len: usize,
    /// RoPE base theta (ABF / Adjusted Base Frequency, e.g., `10_000.0` or `500_000.0`).
    pub rope_theta: f32,
    /// RoPE frequency & temperature scaling policy (`Standard`, `YaRN`, `DynamicNtk`, `Llama3`, `LongRoPE`).
    pub rope_scaling: RopeScalingConfig,
    /// Learning-rate multiplier applied to `base_lr` during this stage.
    pub lr_scale: f32,
    /// Number of optimization steps allocated to this stage (`>= 1`).
    pub num_steps: usize,
}

impl ContextExtensionStage {
    pub fn new(
        name: impl Into<String>,
        target_seq_len: usize,
        rope_theta: f32,
        rope_scaling: RopeScalingConfig,
        lr_scale: f32,
        num_steps: usize,
    ) -> Self {
        Self {
            name: name.into(),
            target_seq_len,
            rope_theta,
            rope_scaling,
            lr_scale,
            num_steps,
        }
    }

    /// Validates stage hyperparameters.
    pub fn validate(&self) -> FrameworkResult<()> {
        if self.target_seq_len < 2 {
            return Err(FrameworkError::InvalidConfig(format!(
                "stage '{}' target_seq_len must be >= 2, got {}",
                self.name, self.target_seq_len
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "stage '{}' rope_theta must be finite and > 0, got {}",
                self.name, self.rope_theta
            )));
        }
        if !self.lr_scale.is_finite() || self.lr_scale <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "stage '{}' lr_scale must be finite and > 0, got {}",
                self.name, self.lr_scale
            )));
        }
        if self.num_steps == 0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "stage '{}' num_steps must be >= 1",
                self.name
            )));
        }
        Ok(())
    }

    /// Builds the active [`RopeFreqTable`] for this stage via [`RopeFreqTable::build`].
    pub fn build_freq_table(&self, rotary_dim: usize) -> FrameworkResult<RopeFreqTable> {
        self.validate()?;
        RopeFreqTable::build(
            self.rope_theta,
            rotary_dim,
            &self.rope_scaling,
            self.target_seq_len,
        )
        .map_err(|e| {
            map_compute_err(
                &format!("ContextExtensionStage('{}')::build_freq_table", self.name),
                e,
            )
        })
    }
}

/// Multi-stage progressive context-extension schedule (e.g., `4K -> 16K -> 64K -> 128K`) that
/// transitions `target_seq_len`, ABF `rope_theta`, [`RopeScalingConfig`], `lr_scale`, and
/// precomputed [`RopeFreqTable`] across training steps.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextExtensionCurriculum {
    stages: Vec<ContextExtensionStage>,
    rotary_dim: usize,
    global_step: usize,
}

impl ContextExtensionCurriculum {
    /// Creates and validates a progressive context-extension curriculum.
    ///
    /// Proactively validates every stage and tests [`RopeFreqTable::build`] for all stages so
    /// misconfigured scaling policies fail immediately before training starts.
    pub fn new(stages: Vec<ContextExtensionStage>, rotary_dim: usize) -> FrameworkResult<Self> {
        if stages.is_empty() {
            return Err(FrameworkError::InvalidConfig(
                "ContextExtensionCurriculum requires at least 1 stage".to_owned(),
            ));
        }
        if rotary_dim < 2 || rotary_dim % 2 != 0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "ContextExtensionCurriculum requires even rotary_dim >= 2, got {rotary_dim}"
            )));
        }
        for stage in &stages {
            stage.build_freq_table(rotary_dim)?;
        }
        Ok(Self {
            stages,
            rotary_dim,
            global_step: 0,
        })
    }

    /// Builds a canonical 4-stage YaRN progression:
    /// `4K (Standard) -> 16K (YaRN 4x) -> 64K (YaRN 16x) -> 128K (YaRN 32x)`.
    pub fn standard_yarn_4k_to_128k(
        rotary_dim: usize,
        steps_per_stage: usize,
    ) -> FrameworkResult<Self> {
        let orig_max_pos = 4096usize;
        let stages = vec![
            ContextExtensionStage::new(
                "4k_standard",
                4096,
                10_000.0,
                RopeScalingConfig::Standard,
                1.0,
                steps_per_stage,
            ),
            ContextExtensionStage::new(
                "16k_yarn_4x",
                16_384,
                10_000.0,
                RopeScalingConfig::yarn(4.0, orig_max_pos),
                0.7,
                steps_per_stage,
            ),
            ContextExtensionStage::new(
                "64k_yarn_16x",
                65_536,
                10_000.0,
                RopeScalingConfig::yarn(16.0, orig_max_pos),
                0.5,
                steps_per_stage,
            ),
            ContextExtensionStage::new(
                "128k_yarn_32x",
                131_072,
                10_000.0,
                RopeScalingConfig::yarn(32.0, orig_max_pos),
                0.35,
                steps_per_stage,
            ),
        ];
        Self::new(stages, rotary_dim)
    }

    pub fn stages(&self) -> &[ContextExtensionStage] {
        &self.stages
    }

    #[inline]
    pub const fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }

    #[inline]
    pub const fn global_step(&self) -> usize {
        self.global_step
    }

    /// Total planned steps summed across all curriculum stages.
    pub fn total_steps(&self) -> usize {
        self.stages.iter().map(|s| s.num_steps).sum()
    }

    /// Resolves the active stage index for a 0-based `step` (clamped to the final stage once
    /// `step >= total_steps()`).
    pub fn stage_index_for_step(&self, step: usize) -> usize {
        let mut cursor = 0usize;
        for (idx, stage) in self.stages.iter().enumerate() {
            cursor += stage.num_steps;
            if step < cursor {
                return idx;
            }
        }
        self.stages.len() - 1
    }

    #[inline]
    pub fn current_stage_index(&self) -> usize {
        self.stage_index_for_step(self.global_step)
    }

    #[inline]
    pub fn current_stage(&self) -> &ContextExtensionStage {
        &self.stages[self.current_stage_index()]
    }

    /// Builds the active [`RopeFreqTable`] for the current curriculum stage.
    pub fn active_freq_table(&self) -> FrameworkResult<RopeFreqTable> {
        self.current_stage().build_freq_table(self.rotary_dim)
    }

    /// Builds the [`RopeFreqTable`] for an explicit stage index.
    pub fn freq_table_for_stage(&self, stage_index: usize) -> FrameworkResult<RopeFreqTable> {
        let stage = self.stages.get(stage_index).ok_or_else(|| {
            FrameworkError::InvalidConfig(format!(
                "stage_index {stage_index} out of bounds for {} stages",
                self.stages.len()
            ))
        })?;
        stage.build_freq_table(self.rotary_dim)
    }

    /// Advances the global curriculum step counter by 1 and returns the newly active stage index.
    pub fn advance_step(&mut self) -> usize {
        self.global_step += 1;
        self.current_stage_index()
    }

    /// Explicitly sets the global curriculum step counter.
    pub fn set_step(&mut self, step: usize) {
        self.global_step = step;
    }

    /// Returns `true` once `global_step >= total_steps()`.
    pub fn is_complete(&self) -> bool {
        self.global_step >= self.total_steps()
    }
}

// ============================================================================
// 3. Real Autograd Long-Context Length Adaptation Trainer
// ============================================================================

/// Optimizer backend supported by [`ContextExtensionTrainer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ContextExtensionOptimizerKind {
    AdamW {
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    },
    Sgd {
        momentum: f32,
        weight_decay: f32,
        nesterov: bool,
    },
}

impl Default for ContextExtensionOptimizerKind {
    fn default() -> Self {
        Self::AdamW {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

/// Configuration for [`ContextExtensionTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct ContextExtensionConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub interleaved_rope: bool,
    pub sliding_window: Option<usize>,
    pub logit_softcap: Option<f32>,
    pub rms_norm_eps: f32,
    pub base_lr: f32,
    pub max_grad_norm: Option<f32>,
    pub optimizer: ContextExtensionOptimizerKind,
    pub seed: u64,
}

impl Default for ContextExtensionConfig {
    fn default() -> Self {
        Self {
            vocab_size: 256,
            hidden_dim: 32,
            num_heads: 4,
            head_dim: 8,
            rotary_dim: 8,
            interleaved_rope: false,
            sliding_window: None,
            logit_softcap: None,
            rms_norm_eps: 1e-5,
            base_lr: 1e-2,
            max_grad_norm: Some(1.0),
            optimizer: ContextExtensionOptimizerKind::default(),
            seed: 42,
        }
    }
}

impl ContextExtensionConfig {
    pub fn validate(&self) -> FrameworkResult<()> {
        if self.vocab_size < 2 {
            return Err(FrameworkError::InvalidConfig(format!(
                "vocab_size must be >= 2, got {}",
                self.vocab_size
            )));
        }
        if self.num_heads == 0 || self.head_dim < 2 {
            return Err(FrameworkError::InvalidConfig(format!(
                "num_heads ({}) must be >= 1 and head_dim ({}) must be >= 2",
                self.num_heads, self.head_dim
            )));
        }
        if self.num_heads * self.head_dim != self.hidden_dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!(
                    "hidden_dim == num_heads * head_dim ({})",
                    self.num_heads * self.head_dim
                ),
                actual: format!("hidden_dim = {}", self.hidden_dim),
            });
        }
        if self.rotary_dim < 2 || self.rotary_dim % 2 != 0 || self.rotary_dim > self.head_dim {
            return Err(FrameworkError::InvalidConfig(format!(
                "rotary_dim ({}) must be even, >= 2, and <= head_dim ({})",
                self.rotary_dim, self.head_dim
            )));
        }
        if let Some(window) = self.sliding_window {
            if window == 0 {
                return Err(FrameworkError::InvalidConfig(
                    "sliding_window must be >= 1 when specified".to_owned(),
                ));
            }
        }
        if let Some(cap) = self.logit_softcap {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(FrameworkError::InvalidConfig(format!(
                    "logit_softcap must be finite and > 0, got {cap}"
                )));
            }
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "rms_norm_eps must be finite and > 0, got {}",
                self.rms_norm_eps
            )));
        }
        if !self.base_lr.is_finite() || self.base_lr <= 0.0 {
            return Err(FrameworkError::InvalidConfig(format!(
                "base_lr must be finite and > 0, got {}",
                self.base_lr
            )));
        }
        if let Some(clip) = self.max_grad_norm {
            if !clip.is_finite() || clip <= 0.0 {
                return Err(FrameworkError::InvalidConfig(format!(
                    "max_grad_norm must be finite and > 0, got {clip}"
                )));
            }
        }
        Ok(())
    }
}

/// Telemetry emitted after every real autograd step of [`ContextExtensionTrainer`].
#[derive(Debug, Clone, PartialEq)]
pub struct ContextExtensionStepMetrics {
    pub step: usize,
    pub stage_index: usize,
    pub active_seq_len: usize,
    pub rope_theta: f32,
    pub mscale: f32,
    pub learning_rate: f32,
    pub loss: f64,
    pub grad_norm: f64,
    pub packed_tokens: usize,
    pub active_target_tokens: usize,
    pub padding_tokens_saved: usize,
    pub num_documents: usize,
}

enum TrainerOptimizer {
    AdamW(AdamW),
    Sgd(Sgd),
}

impl TrainerOptimizer {
    fn set_lr(&mut self, lr: f32) {
        match self {
            Self::AdamW(opt) => opt.set_lr(lr),
            Self::Sgd(opt) => opt.set_lr(lr),
        }
    }

    fn step_verified(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: VerifiedGrads<'_>,
    ) -> Result<(), ComputeError> {
        match self {
            Self::AdamW(opt) => opt.step_verified(params, grads),
            Self::Sgd(opt) => opt.step_verified(params, grads),
        }
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_f32_centered(&mut self, scale: f32) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn init_matrix(
    ctx: &ComputeContext,
    rows: usize,
    cols: usize,
    rng: &mut SplitMix64,
) -> FrameworkResult<DenseTensor> {
    let scale = (1.0f32 / (rows.max(1) as f32).sqrt()).min(0.25);
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        data.push(rng.next_f32_centered(scale));
    }
    DenseTensor::from_f32_slice_finite(ctx, &[rows as i64, cols as i64], &data)
        .map_err(|e| map_compute_err("ContextExtensionTrainer::init_matrix", e))
}

/// Real autograd-backed Long-Context Length Adaptation Trainer.
///
/// Owns a full differentiable attention language-model block (`token_emb`, `attn_norm`,
/// `w_q`, `w_k`, `w_v`, `w_o`, `out_norm`, `lm_head`) on `Arc<ComputeContext>`, executes
/// reverse-mode autodiff through `Tape::rope_scaled_varlen`, block-diagonal causal attention,
/// and boundary-masked cross-entropy (`Tape::cross_entropy_loss_ex`), verifies gradient
/// finiteness via [`VerifiedGrads`], and updates parameters with fused `AdamW` or `Sgd`.
pub struct ContextExtensionTrainer {
    ctx: Arc<ComputeContext>,
    config: ContextExtensionConfig,
    curriculum: ContextExtensionCurriculum,
    token_emb: DenseTensor,
    attn_norm: DenseTensor,
    w_q: DenseTensor,
    w_k: DenseTensor,
    w_v: DenseTensor,
    w_o: DenseTensor,
    out_norm: DenseTensor,
    lm_head: DenseTensor,
    optimizer: TrainerOptimizer,
}

impl ContextExtensionTrainer {
    /// Constructs a new [`ContextExtensionTrainer`] with deterministically initialized
    /// parameters and a fused `AdamW` or `Sgd` optimizer.
    pub fn new(
        ctx: Arc<ComputeContext>,
        config: ContextExtensionConfig,
        curriculum: ContextExtensionCurriculum,
    ) -> FrameworkResult<Self> {
        config.validate()?;
        if curriculum.rotary_dim() != config.rotary_dim {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("curriculum rotary_dim == {}", config.rotary_dim),
                actual: format!("curriculum rotary_dim == {}", curriculum.rotary_dim()),
            });
        }

        let mut rng = SplitMix64::new(config.seed);
        let d = config.hidden_dim;
        let v = config.vocab_size;

        let token_emb = init_matrix(&ctx, v, d, &mut rng)?;
        let attn_norm = DenseTensor::from_f32_slice_finite(&ctx, &[d as i64], &vec![1.0f32; d])
            .map_err(|e| map_compute_err("ContextExtensionTrainer::init_attn_norm", e))?;
        let w_q = init_matrix(&ctx, d, d, &mut rng)?;
        let w_k = init_matrix(&ctx, d, d, &mut rng)?;
        let w_v = init_matrix(&ctx, d, d, &mut rng)?;
        let w_o = init_matrix(&ctx, d, d, &mut rng)?;
        let out_norm = DenseTensor::from_f32_slice_finite(&ctx, &[d as i64], &vec![1.0f32; d])
            .map_err(|e| map_compute_err("ContextExtensionTrainer::init_out_norm", e))?;
        let lm_head = init_matrix(&ctx, d, v, &mut rng)?;

        let param_refs: [&DenseTensor; 8] = [
            &token_emb, &attn_norm, &w_q, &w_k, &w_v, &w_o, &out_norm, &lm_head,
        ];
        let initial_lr = config.base_lr * curriculum.current_stage().lr_scale;
        let optimizer = match config.optimizer {
            ContextExtensionOptimizerKind::AdamW {
                beta1,
                beta2,
                eps,
                weight_decay,
            } => {
                let opt = AdamW::new(
                    ctx.clone(),
                    &param_refs,
                    AdamWConfig {
                        lr: initial_lr,
                        beta1,
                        beta2,
                        eps,
                        weight_decay,
                    },
                )
                .map_err(|e| map_compute_err("ContextExtensionTrainer::AdamW::new", e))?;
                TrainerOptimizer::AdamW(opt)
            }
            ContextExtensionOptimizerKind::Sgd {
                momentum,
                weight_decay,
                nesterov,
            } => {
                let opt = Sgd::new(
                    ctx.clone(),
                    &param_refs,
                    SgdConfig {
                        lr: initial_lr,
                        momentum,
                        weight_decay,
                        nesterov,
                    },
                )
                .map_err(|e| map_compute_err("ContextExtensionTrainer::Sgd::new", e))?;
                TrainerOptimizer::Sgd(opt)
            }
        };

        Ok(Self {
            ctx,
            config,
            curriculum,
            token_emb,
            attn_norm,
            w_q,
            w_k,
            w_v,
            w_o,
            out_norm,
            lm_head,
            optimizer,
        })
    }

    pub fn config(&self) -> &ContextExtensionConfig {
        &self.config
    }

    pub fn curriculum(&self) -> &ContextExtensionCurriculum {
        &self.curriculum
    }

    pub fn curriculum_mut(&mut self) -> &mut ContextExtensionCurriculum {
        &mut self.curriculum
    }

    /// Returns the currently active [`RopeFreqTable`] from the curriculum.
    pub fn active_freq_table(&self) -> FrameworkResult<RopeFreqTable> {
        self.curriculum.active_freq_table()
    }

    fn validate_batch_for_model(
        &self,
        batch: &DocumentPackedBatch,
        active_seq_len: usize,
    ) -> FrameworkResult<()> {
        batch.validate()?;
        if batch.active_target_tokens() == 0 {
            return Err(FrameworkError::EmptyBatch(
                "ContextExtensionTrainer::train_step (0 active target tokens)",
            ));
        }
        if batch.packed_tokens > active_seq_len {
            return Err(FrameworkError::ShapeMismatch {
                expected: format!("packed_tokens <= active_seq_len ({active_seq_len})"),
                actual: format!("packed_tokens = {}", batch.packed_tokens),
            });
        }
        let vocab = self.config.vocab_size as u32;
        for (idx, &tok) in batch.input_ids.iter().enumerate() {
            if tok >= vocab {
                return Err(FrameworkError::InvalidConfig(format!(
                    "input_ids[{idx}] = {tok} >= vocab_size ({vocab})"
                )));
            }
        }
        for (idx, &tgt) in batch.target_ids.iter().enumerate() {
            if tgt != IGNORE_INDEX && (tgt < 0 || (tgt as u64) >= vocab as u64) {
                return Err(FrameworkError::InvalidConfig(format!(
                    "target_ids[{idx}] = {tgt} out of bounds for vocab_size ({vocab})"
                )));
            }
        }
        Ok(())
    }

    fn forward_on_tape(
        &self,
        tape: &mut Tape,
        batch: &DocumentPackedBatch,
        freq_table: &RopeFreqTable,
        requires_grad: bool,
    ) -> FrameworkResult<([synop_math::TrackedTensor; 8], synop_math::TrackedTensor)> {
        let t = batch.packed_tokens;
        let h = self.config.num_heads;
        let d = self.config.head_dim;
        let hidden = self.config.hidden_dim;

        let p_emb = tape.leaf(self.token_emb.clone(), requires_grad);
        let p_attn_norm = tape.leaf(self.attn_norm.clone(), requires_grad);
        let p_wq = tape.leaf(self.w_q.clone(), requires_grad);
        let p_wk = tape.leaf(self.w_k.clone(), requires_grad);
        let p_wv = tape.leaf(self.w_v.clone(), requires_grad);
        let p_wo = tape.leaf(self.w_o.clone(), requires_grad);
        let p_out_norm = tape.leaf(self.out_norm.clone(), requires_grad);
        let p_lm_head = tape.leaf(self.lm_head.clone(), requires_grad);

        let input_ids_t = DenseTensor::from_u32_slice(&self.ctx, &[t as i64], &batch.input_ids)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::input_ids", e))?;
        let cu_seqlens_i32: Vec<i32> = batch
            .cu_seqlens
            .iter()
            .map(|&v| {
                i32::try_from(v).map_err(|_| {
                    FrameworkError::InvalidConfig(format!("cu_seqlens entry {v} exceeds i32::MAX"))
                })
            })
            .collect::<FrameworkResult<Vec<i32>>>()?;
        let cu_seqlens_t = i32_tensor_from_slice(
            &self.ctx,
            &[cu_seqlens_i32.len() as i64],
            &cu_seqlens_i32,
        )
        .map_err(|e| map_compute_err("ContextExtensionTrainer::cu_seqlens", e))?;

        // 1. Token embedding + Pre-attention RMSNorm
        let x = tape
            .embedding(&p_emb, &input_ids_t)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::embedding", e))?;
        let norm_x = tape
            .rmsnorm(&x, &p_attn_norm, self.config.rms_norm_eps)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::attn_rmsnorm", e))?;

        // 2. Q/K/V projections -> packed varlen [T, H, D]
        let q_proj = tape
            .matmul(&norm_x, &p_wq, false)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::w_q", e))?;
        let k_proj = tape
            .matmul(&norm_x, &p_wk, false)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::w_k", e))?;
        let v_proj = tape
            .matmul(&norm_x, &p_wv, false)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::w_v", e))?;

        let shape_thd = [t as i64, h as i64, d as i64];
        let q_3d = tape
            .reshape(&q_proj, &shape_thd)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::reshape_q", e))?;
        let k_3d = tape
            .reshape(&k_proj, &shape_thd)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::reshape_k", e))?;
        let v_thd = tape
            .reshape(&v_proj, &shape_thd)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::reshape_v", e))?;

        // 3. Scaled Varlen RoPE (YaRN / DynamicNTK / Llama3 / LongRoPE) with doc-boundary resets
        let q_rope = tape
            .rope_scaled_varlen(
                &q_3d,
                &batch.position_ids,
                freq_table,
                self.config.interleaved_rope,
            )
            .map_err(|e| map_compute_err("ContextExtensionTrainer::rope_q", e))?;
        let k_rope = tape
            .rope_scaled_varlen(
                &k_3d,
                &batch.position_ids,
                freq_table,
                self.config.interleaved_rope,
            )
            .map_err(|e| map_compute_err("ContextExtensionTrainer::rope_k", e))?;

        // 4. True O(T)-memory Varlen FlashAttention-2 directly on packed [T, H, D]
        let attn_params = VarlenFlashAttnParams {
            scale: 1.0f32 / (d as f32).sqrt(),
            is_causal: true,
            sliding_window: self.config.sliding_window,
            logit_softcap: self.config.logit_softcap,
        };
        let attn_out_thd = tape
            .flash_attn_varlen(
                &q_rope,
                &k_rope,
                &v_thd,
                &cu_seqlens_t,
                &cu_seqlens_t,
                &attn_params,
            )
            .map_err(|e| map_compute_err("ContextExtensionTrainer::flash_attn_varlen", e))?;

        // 5. Merge heads + residual + output RMSNorm + LM head
        let attn_flat = tape
            .reshape(&attn_out_thd, &[t as i64, hidden as i64])
            .map_err(|e| map_compute_err("ContextExtensionTrainer::reshape_out", e))?;
        let attn_proj = tape
            .matmul(&attn_flat, &p_wo, false)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::w_o", e))?;
        let resid = tape
            .add(&x, &attn_proj)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::residual_add", e))?;
        let normed = tape
            .rmsnorm(&resid, &p_out_norm, self.config.rms_norm_eps)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::out_rmsnorm", e))?;
        let logits = tape
            .matmul(&normed, &p_lm_head, false)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::lm_head", e))?;

        Ok((
            [
                p_emb,
                p_attn_norm,
                p_wq,
                p_wk,
                p_wv,
                p_wo,
                p_out_norm,
                p_lm_head,
            ],
            logits,
        ))
    }

    /// Runs a pure forward pass (no backward / no parameter mutation) returning logits `[T, vocab_size]`.
    pub fn forward_logits(&self, batch: &DocumentPackedBatch) -> FrameworkResult<DenseTensor> {
        let stage = self.curriculum.current_stage();
        self.validate_batch_for_model(batch, stage.target_seq_len)?;
        let freq_table = self.curriculum.active_freq_table()?;
        let mut tape = Tape::new(self.ctx.clone());
        let (_leaves, logits) = self.forward_on_tape(&mut tape, batch, &freq_table, false)?;
        Ok(logits.data().clone())
    }

    /// Executes one full autograd training step on a [`DocumentPackedBatch`]:
    /// forward (`Tape::rope_scaled_varlen` + block-diagonal packed attention) ->
    /// boundary-masked cross-entropy (`IGNORE_INDEX` ignored) -> reverse-mode backward ->
    /// finite gradient verification (`VerifiedGrads`) -> `AdamW`/`Sgd` parameter update ->
    /// curriculum advancement.
    pub fn train_step(
        &mut self,
        batch: &DocumentPackedBatch,
    ) -> FrameworkResult<ContextExtensionStepMetrics> {
        let stage_index = self.curriculum.current_stage_index();
        let stage = self.curriculum.current_stage().clone();
        self.validate_batch_for_model(batch, stage.target_seq_len)?;
        let freq_table = self.curriculum.active_freq_table()?;

        let mut tape = Tape::new(self.ctx.clone());
        let (param_leaves, logits) = self.forward_on_tape(&mut tape, batch, &freq_table, true)?;

        let targets_u32 = batch.target_ids_u32_with_ignore();
        let targets_t =
            DenseTensor::from_u32_slice(&self.ctx, &[batch.packed_tokens as i64], &targets_u32)
                .map_err(|e| map_compute_err("ContextExtensionTrainer::targets", e))?;
        let (loss_f32, loss_id) = tape
            .cross_entropy_loss_ex(
                &logits,
                &targets_t,
                Some(IGNORE_INDEX_U32),
                0.0,
                LossReduction::Mean,
            )
            .map_err(|e| map_compute_err("ContextExtensionTrainer::cross_entropy_loss_ex", e))?;
        let loss = ensure_finite_f64("ContextExtensionTrainer::loss", loss_f32 as f64)?;

        let grad_store = tape
            .into_backward_from_loss(loss_id)
            .map_err(|e| map_compute_err("ContextExtensionTrainer::backward", e))?;

        let mut grads = Vec::with_capacity(param_leaves.len());
        for (idx, leaf) in param_leaves.iter().enumerate() {
            let g = grad_store.get(leaf).cloned().ok_or_else(|| {
                FrameworkError::NumericalError(format!(
                    "ContextExtensionTrainer::train_step: missing gradient for parameter {idx}"
                ))
            })?;
            grads.push(g);
        }

        let verified = if let Some(clip) = self.config.max_grad_norm {
            let max_norm = PositiveF32::try_new(clip).map_err(|_| {
                FrameworkError::InvalidConfig(format!("invalid max_grad_norm: {clip}"))
            })?;
            VerifiedGrads::clip_and_verify(&self.ctx, &mut grads, max_norm)
                .map_err(|e| map_compute_err("ContextExtensionTrainer::clip_and_verify", e))?
        } else {
            VerifiedGrads::verify(&self.ctx, &grads)
                .map_err(|e| map_compute_err("ContextExtensionTrainer::verify_grads", e))?
        };
        let grad_norm = ensure_finite_f64(
            "ContextExtensionTrainer::grad_norm",
            verified.total_norm().get() as f64,
        )?;

        let active_lr = self.config.base_lr * stage.lr_scale;
        self.optimizer.set_lr(active_lr);
        {
            let mut param_refs: [&mut DenseTensor; 8] = [
                &mut self.token_emb,
                &mut self.attn_norm,
                &mut self.w_q,
                &mut self.w_k,
                &mut self.w_v,
                &mut self.w_o,
                &mut self.out_norm,
                &mut self.lm_head,
            ];
            self.optimizer
                .step_verified(&mut param_refs, verified)
                .map_err(|e| map_compute_err("ContextExtensionTrainer::optimizer_step", e))?;
        }

        self.curriculum.advance_step();

        Ok(ContextExtensionStepMetrics {
            step: self.curriculum.global_step(),
            stage_index,
            active_seq_len: stage.target_seq_len,
            rope_theta: stage.rope_theta,
            mscale: freq_table.mscale,
            learning_rate: active_lr,
            loss,
            grad_norm,
            packed_tokens: batch.packed_tokens,
            active_target_tokens: batch.active_target_tokens(),
            padding_tokens_saved: batch.padding_tokens_saved,
            num_documents: batch.num_documents,
        })
    }

    /// Packs raw variable-length documents using the active stage's `target_seq_len` budget and
    /// executes one autograd training step per resulting [`DocumentPackedBatch`].
    pub fn train_documents<S: AsRef<[u32]>>(
        &mut self,
        documents: &[S],
    ) -> FrameworkResult<Vec<ContextExtensionStepMetrics>> {
        let budget = self.curriculum.current_stage().target_seq_len;
        let batches = pack_documents_for_length_adaptation(documents, budget)?;
        let mut out = Vec::with_capacity(batches.len());
        for batch in &batches {
            out.push(self.train_step(batch)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_document_packing_resets_positions_and_isolates_doc_boundaries() {
        let docs: Vec<Vec<u32>> = vec![vec![10, 11, 12, 13], vec![20, 21, 22], vec![30, 31]];
        let max_seq_len = 16;

        let batches = pack_documents_for_length_adaptation(&docs, max_seq_len).unwrap();
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];

        assert_eq!(batch.num_documents, 3);
        assert_eq!(batch.packed_tokens, 9);
        assert_eq!(batch.cu_seqlens, vec![0, 4, 7, 9]);
        assert_eq!(batch.position_ids, vec![0, 1, 2, 3, 0, 1, 2, 0, 1]);
        assert_eq!(batch.doc_ids, vec![0, 0, 0, 0, 1, 1, 1, 2, 2]);
        assert_eq!(
            batch.target_ids,
            vec![11, 12, 13, IGNORE_INDEX, 21, 22, IGNORE_INDEX, 31, IGNORE_INDEX]
        );
        assert_eq!(
            batch.loss_mask,
            vec![true, true, true, false, true, true, false, true, false]
        );
        assert_eq!(batch.active_target_tokens(), 6);
        assert_eq!(batch.padding_tokens_saved, 3 * max_seq_len - 9);

        // Verify exact block-diagonal causal mask via both O(1) mask_value and lazy build_block_causal_mask:
        // 0.0 iff same document AND k <= q; -1e9 across document boundaries or future tokens.
        let dense_mask = batch.build_block_causal_mask();
        assert_eq!(dense_mask.len(), batch.packed_tokens * batch.packed_tokens);
        for q in 0..batch.packed_tokens {
            for k in 0..batch.packed_tokens {
                let expected = if batch.doc_ids[q] == batch.doc_ids[k] && k <= q {
                    0.0f32
                } else {
                    ATTENTION_MASK_BLOCKED
                };
                assert_eq!(
                    batch.mask_value(q, k),
                    expected,
                    "mask_value mismatch at (q={q}, k={k})"
                );
                assert_eq!(
                    dense_mask[q * batch.packed_tokens + k],
                    expected,
                    "build_block_causal_mask mismatch at (q={q}, k={k})"
                );
            }
        }

        // Explicit cross-document boundary checks: doc1 token 4 must NOT attend to doc0 tokens 0..4
        for k in 0..4 {
            assert_eq!(batch.mask_value(4, k), ATTENTION_MASK_BLOCKED);
        }
        // And doc2 token 8 attends only to doc2 tokens 7 and 8
        for k in 0..7 {
            assert_eq!(batch.mask_value(8, k), ATTENTION_MASK_BLOCKED);
        }
        assert_eq!(batch.mask_value(8, 7), 0.0);
        assert_eq!(batch.mask_value(8, 8), 0.0);

        // Verify multi-bin splitting when budget is tight (max_seq_len = 7 -> [doc0+doc1], [doc2])
        let multi = pack_documents_for_length_adaptation(&docs, 7).unwrap();
        assert_eq!(multi.len(), 2);
        assert_eq!(multi[0].cu_seqlens, vec![0, 4, 7]);
        assert_eq!(multi[1].cu_seqlens, vec![0, 2]);
        assert_eq!(multi[1].position_ids, vec![0, 1]);
    }

    #[test]
    fn test_progressive_yarn_curriculum_transitions_freq_table_and_mscale() {
        let orig_max_pos = 4096usize;
        let rotary_dim = 64usize;
        let stages = vec![
            ContextExtensionStage::new(
                "stage0_4k_standard",
                4096,
                10_000.0,
                RopeScalingConfig::Standard,
                1.0,
                2,
            ),
            ContextExtensionStage::new(
                "stage1_16k_yarn_4x",
                16_384,
                10_000.0,
                RopeScalingConfig::yarn(4.0, orig_max_pos),
                0.5,
                2,
            ),
            ContextExtensionStage::new(
                "stage2_64k_yarn_16x",
                65_536,
                10_000.0,
                RopeScalingConfig::yarn(16.0, orig_max_pos),
                0.25,
                2,
            ),
        ];
        let mut curriculum = ContextExtensionCurriculum::new(stages, rotary_dim).unwrap();
        assert_eq!(curriculum.total_steps(), 6);

        // Stage 0 (Standard 4K): mscale == 1.0
        assert_eq!(curriculum.current_stage_index(), 0);
        assert_eq!(curriculum.current_stage().target_seq_len, 4096);
        let tbl_0 = curriculum.active_freq_table().unwrap();
        assert!((tbl_0.mscale - 1.0).abs() < 1e-6);

        // Advance 2 steps -> Stage 1 (YaRN 4x 16K): mscale > 1.13
        curriculum.advance_step();
        assert_eq!(curriculum.current_stage_index(), 0);
        curriculum.advance_step();
        assert_eq!(curriculum.current_stage_index(), 1);
        assert_eq!(curriculum.current_stage().target_seq_len, 16_384);
        let tbl_1 = curriculum.active_freq_table().unwrap();
        assert!(
            tbl_1.mscale > 1.13 && tbl_1.mscale < 1.15,
            "expected YaRN 4x mscale > 1.13, got {}",
            tbl_1.mscale
        );

        // Advance 2 more steps -> Stage 2 (YaRN 16x 64K): mscale > 1.27
        curriculum.advance_step();
        curriculum.advance_step();
        assert_eq!(curriculum.current_stage_index(), 2);
        assert_eq!(curriculum.current_stage().target_seq_len, 65_536);
        let tbl_2 = curriculum.active_freq_table().unwrap();
        assert!(
            tbl_2.mscale > 1.27 && tbl_2.mscale < 1.29,
            "expected YaRN 16x mscale > 1.27, got {}",
            tbl_2.mscale
        );

        // Strict mscale monotonicity: 1.0 -> >1.13 -> >1.27
        assert!(tbl_0.mscale < tbl_1.mscale && tbl_1.mscale < tbl_2.mscale);

        // Low-frequency inv_freq (last rotary pair) strictly shrinks as YaRN stretches wavelengths
        let last = rotary_dim / 2 - 1;
        assert!(
            tbl_1.inv_freq[last] < tbl_0.inv_freq[last],
            "YaRN 4x should lower low-frequency inv_freq: {} vs {}",
            tbl_1.inv_freq[last],
            tbl_0.inv_freq[last]
        );
        assert!(
            tbl_2.inv_freq[last] < tbl_1.inv_freq[last],
            "YaRN 16x should lower low-frequency inv_freq further: {} vs {}",
            tbl_2.inv_freq[last],
            tbl_1.inv_freq[last]
        );
        // High-frequency inv_freq (index 0) stays anchored near unscaled 1.0
        assert!((tbl_0.inv_freq[0] - 1.0).abs() < 1e-6);
        assert!((tbl_1.inv_freq[0] - 1.0).abs() < 1e-6);
        assert!((tbl_2.inv_freq[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_context_extension_trainer_real_autograd_loss_decreases() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let rotary_dim = 8usize;
        let stages = vec![
            // Stage 0: ABF (Adjusted Base Frequency) at 4K
            ContextExtensionStage::new(
                "stage0_4k_abf",
                4096,
                50_000.0,
                RopeScalingConfig::Standard,
                1.0,
                4,
            ),
            // Stage 1: YaRN 4x extension to 16K
            ContextExtensionStage::new(
                "stage1_16k_yarn_4x",
                16_384,
                50_000.0,
                RopeScalingConfig::yarn(4.0, 4096),
                0.8,
                6,
            ),
        ];
        let curriculum = ContextExtensionCurriculum::new(stages, rotary_dim).unwrap();
        let config = ContextExtensionConfig {
            vocab_size: 32,
            hidden_dim: 16,
            num_heads: 2,
            head_dim: 8,
            rotary_dim,
            interleaved_rope: false,
            sliding_window: None,
            logit_softcap: None,
            rms_norm_eps: 1e-5,
            base_lr: 3e-2,
            max_grad_norm: Some(2.0),
            optimizer: ContextExtensionOptimizerKind::AdamW {
                beta1: 0.9,
                beta2: 0.999,
                eps: 1e-8,
                weight_decay: 0.0,
            },
            seed: 2026,
        };
        let mut trainer = ContextExtensionTrainer::new(ctx, config, curriculum).unwrap();

        // Three distinct variable-length documents packed together with doc-boundary isolation
        let docs: Vec<Vec<u32>> = vec![
            vec![1, 2, 3, 4, 5, 6],
            vec![10, 11, 12, 13, 14],
            vec![20, 21, 22, 23],
        ];
        let packed_batches = pack_documents_for_length_adaptation(&docs, 32).unwrap();
        assert_eq!(packed_batches.len(), 1);
        let batch = &packed_batches[0];

        let mut history = Vec::new();
        for _ in 0..10 {
            let m = trainer.train_step(batch).unwrap();
            assert!(m.loss.is_finite(), "non-finite loss at step {}", m.step);
            assert!(
                m.grad_norm.is_finite() && m.grad_norm > 0.0,
                "expected positive finite grad_norm at step {}, got {}",
                m.step,
                m.grad_norm
            );
            assert_eq!(m.packed_tokens, 15);
            assert_eq!(m.num_documents, 3);
            assert_eq!(m.active_target_tokens, 12);
            assert_eq!(m.padding_tokens_saved, 3 * 32 - 15);
            history.push(m);
        }

        // Verify stage 0 (steps 1..=4, ABF) -> stage 1 (steps 5..=10, YaRN 4x) transition
        assert_eq!(history[0].stage_index, 0);
        assert_eq!(history[0].active_seq_len, 4096);
        assert!((history[0].mscale - 1.0).abs() < 1e-6);

        assert_eq!(history[4].stage_index, 1);
        assert_eq!(history[4].active_seq_len, 16_384);
        assert!(history[4].mscale > 1.13);

        let initial_loss = history.first().unwrap().loss;
        let final_loss = history.last().unwrap().loss;
        println!(
            "[ContextExtensionTrainer] initial_loss={initial_loss:.4} -> final_loss={final_loss:.4} | stage0_mscale={:.4} -> stage1_mscale={:.4}",
            history[0].mscale, history[4].mscale
        );
        assert!(
            final_loss < initial_loss,
            "expected strict loss decrease across ABF + YaRN 4x stages: final={final_loss:.4} >= initial={initial_loss:.4}"
        );
    }

    #[test]
    fn test_packed_forward_strictly_isolates_documents_and_sgd_step() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let rotary_dim = 8usize;
        let curriculum = ContextExtensionCurriculum::new(
            vec![ContextExtensionStage::new(
                "stage0_yarn_4x",
                16_384,
                10_000.0,
                RopeScalingConfig::yarn(4.0, 4096),
                1.0,
                4,
            )],
            rotary_dim,
        )
        .unwrap();
        let config = ContextExtensionConfig {
            vocab_size: 24,
            hidden_dim: 16,
            num_heads: 2,
            head_dim: 8,
            rotary_dim,
            base_lr: 5e-2,
            optimizer: ContextExtensionOptimizerKind::Sgd {
                momentum: 0.9,
                weight_decay: 0.0,
                nesterov: false,
            },
            seed: 99,
            ..ContextExtensionConfig::default()
        };
        let mut trainer = ContextExtensionTrainer::new(ctx.clone(), config, curriculum).unwrap();

        let batch_a = &pack_documents_for_length_adaptation(&[vec![1, 2, 3], vec![10, 11, 12]], 16)
            .unwrap()[0];
        let batch_b = &pack_documents_for_length_adaptation(&[vec![7, 8, 9], vec![10, 11, 12]], 16)
            .unwrap()[0];
        let logits_a = trainer.forward_logits(batch_a).unwrap().to_f32_vec(&ctx).unwrap();
        let logits_b = trainer.forward_logits(batch_b).unwrap().to_f32_vec(&ctx).unwrap();

        // Doc 1 (tokens 3..6) must produce bit-identical logits despite completely different Doc 0
        let vocab = 24usize;
        let max_doc1_diff = logits_a[3 * vocab..6 * vocab]
            .iter()
            .zip(logits_b[3 * vocab..6 * vocab].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            max_doc1_diff, 0.0,
            "cross-document leakage detected in doc 1 logits: max_diff={max_doc1_diff:.2e}"
        );

        // Verify SGD optimizer path also converges cleanly
        let m0 = trainer.train_step(batch_a).unwrap();
        let mut last = m0.clone();
        for _ in 0..5 {
            last = trainer.train_step(batch_a).unwrap();
        }
        println!(
            "[ContextExtensionTrainer isolation+SGD] max_doc1_diff={max_doc1_diff:.2e} | sgd_loss={:.4} -> {:.4}",
            m0.loss, last.loss
        );
        assert!(last.loss.is_finite() && last.grad_norm > 0.0);
        assert!(
            last.loss < m0.loss,
            "SGD step loss did not decrease: {} -> {}",
            m0.loss,
            last.loss
        );
    }

    #[test]
    fn test_pack_32k_sequence_is_strictly_o_t_memory() {
        let max_seq_len = 32_768usize;
        let doc_lens = [4_096usize, 8_192, 6_000, 10_000, 4_480];
        assert_eq!(doc_lens.iter().sum::<usize>(), max_seq_len);

        let docs: Vec<Vec<u32>> = doc_lens
            .iter()
            .enumerate()
            .map(|(d, &len)| {
                (0..len)
                    .map(|i| ((d * 100 + i) % 1024) as u32)
                    .collect()
            })
            .collect();

        // Must complete instantaneously in strictly O(T) memory without allocating a 32768^2 (4 GB) mask
        let batches = pack_documents_for_length_adaptation(&docs, max_seq_len).unwrap();
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];

        assert_eq!(batch.packed_tokens, max_seq_len);
        assert_eq!(batch.num_documents, doc_lens.len());
        assert_eq!(
            batch.cu_seqlens,
            vec![0, 4_096, 12_288, 18_288, 28_288, 32_768]
        );
        assert_eq!(batch.active_target_tokens(), max_seq_len - doc_lens.len());
        assert_eq!(
            batch.padding_tokens_saved,
            doc_lens.len() * max_seq_len - max_seq_len
        );

        for d in 0..batch.num_documents {
            let start = batch.cu_seqlens[d] as usize;
            let end = batch.cu_seqlens[d + 1] as usize;
            assert_eq!(batch.position_ids[start], 0);
            assert_eq!(batch.position_ids[end - 1], (end - start - 1) as i32);
            assert_eq!(batch.target_ids[end - 1], IGNORE_INDEX);
            assert!(!batch.loss_mask[end - 1]);
            assert_eq!(batch.mask_value(end - 1, start), 0.0);
            if start > 0 {
                assert_eq!(batch.mask_value(start, start - 1), ATTENTION_MASK_BLOCKED);
            }
        }
        println!(
            "[ContextExtension O(T) 32K pack] packed_tokens={} | num_docs={} | padding_saved={}",
            batch.packed_tokens, batch.num_documents, batch.padding_tokens_saved
        );
    }
}
