//! The airun runtime: model configuration, memory planning and execution.

pub mod config;
pub mod cpu;
pub mod disk;
mod drive_awake;
pub mod error;
mod expert_cache;
mod expert_ram;
mod gather_pool;
pub mod expert_profile;
pub mod grammar;
mod expert_reader;
pub mod loader;
pub mod model;
pub mod moe_cpu;
pub mod plan;
pub mod runtime;
pub mod sample;
mod span_plan;
pub mod tokenizer;
pub mod vision;

pub use config::{Architecture, Config};
pub use error::{CoreError, Result};
pub use loader::{LoadOptions, LoadReport, Prefer, apply_chat_template, load};
pub use model::{Model, mtp_supported};
pub use plan::{AllocMode, Placement, PlacementRequest, Shard, SplitMode, WeightSizes};
pub use runtime::{GenerationStats, Runtime, StopReason};
pub use sample::{ProbsSink, ReasoningBudget, Sampler, SamplingParams, TokenProbs};
pub use tokenizer::Tokenizer;

