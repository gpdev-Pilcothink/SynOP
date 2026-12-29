//! Supervised Fine-Tuning (SFT) & Long-Context Length Adaptation — pure masked cross-entropy training (non-RL).

pub mod context_extension;
pub mod losses;
pub mod sft;

pub use crate::rl::space::SftSample;
pub use context_extension::{
    pack_documents_for_length_adaptation, ContextExtensionConfig, ContextExtensionCurriculum,
    ContextExtensionOptimizerKind, ContextExtensionStage, ContextExtensionStepMetrics,
    ContextExtensionTrainer, DocumentPackedBatch, ATTENTION_MASK_BLOCKED, IGNORE_INDEX,
    IGNORE_INDEX_U32,
};
pub use losses::sft_masked_ce_loss;
pub use sft::{SftConfig, SftTrainer};
