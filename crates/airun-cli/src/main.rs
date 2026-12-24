#![recursion_limit = "256"]
//! airun -- multi-modal LLM runtime for NVIDIA GPUs.

mod bench;
mod convert;
mod document;
mod gpu;
mod hide;
mod inspect;
mod perplexity;
mod media;
mod progress;
mod reasoning;
mod sched;
mod quantize;
mod replay;
mod rows_tuner;
mod run;
mod selftest;
mod tokenize;
mod chat;
mod serve;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "airun",
    version,
    about = "Multi-modal LLM runtime for NVIDIA GPUs",
    long_about = "airun runs GGUF models on NVIDIA GPUs with its own CUDA kernels, \
                  converts and quantizes checkpoints, and serves an OpenAI-compatible API.",
    after_long_help = "Common options (full list for each command: `airun <COMMAND> --help`):
  run, serve, bench, perplexity
      -c, --ctx-size <N>          context length in tokens (run/serve default: the most
                                  the GPUs hold with every weight in VRAM, at least 4096)
          --kv-type <f16|q8_0|q4_0>  KV cache format; q4_0 fits ~3.6x more context
      -b, --batch-size <N>        prompt tokens per forward pass (default: 512 to 2048, from free VRAM)
          --gpus <0,1>            CUDA ordinals to use
          --alloc <auto|gpu|memory>  where the weights live
          --main-gpu <N>          GPU filled first (and running the RAM layers)
  any command
          --hide-gpu <0|5060|GPU-uuid>  GPUs airun never touches (AIRUN_HIDE_GPUS
                                  hides them for good); the rest are numbered from 0
  run, serve
          --draft <N>             MTP speculative decoding, drafts per step
                                  (run: 3 on dense models, off on MoE; serve: 0)
          --temp <T>              sampling temperature; 0 is greedy
  run
      -p, --prompt <TEXT>         the prompt (reads stdin when omitted)
      -n, --predict <N>           maximum tokens to generate (default 256)
  serve
          --port <PORT>           HTTP port (default 8080)
          --alias <NAME>          name advertised by /v1/models (default: the
                                  model's general.name metadata)
  convert <DIR> -o <FILE>         safetensors checkpoint to GGUF (--type F16, Q8_0, ...)
  quantize <IN> <OUT>             rewrite a GGUF at another precision (--type Q4_K, ...)

Examples:
  airun run model.gguf -p \"Hello\" -n 128
  airun serve model.gguf --port 8080 --draft 3 --kv-type q4_0
  airun bench model.gguf --decode 128 --decode-at 512
  airun perplexity model.gguf --worst 10"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,

    /// GPUs airun never touches, comma separated: CUDA ordinals (as `airun gpu`
    /// lists them with nothing hidden), UUIDs, or part of a name (`5060`). The
    /// rest are numbered from 0. AIRUN_HIDE_GPUS does the same, for good.
    #[arg(long = "hide-gpu", global = true, value_delimiter = ',', value_name = "GPUS")]
    hide_gpu: Vec<String>,
}

#[derive(Subcommand)]
enum Command {
    /// Generate text from a GGUF model.
    Run(run::RunArgs),

    /// Describe a GGUF model: metadata, tensors and quantization mix.
    Inspect(inspect::InspectArgs),

    /// Serve an OpenAI-compatible HTTP API.
    Serve(serve::ServeArgs),

    /// Convert a HuggingFace safetensors checkpoint into GGUF.
    Convert(convert::ConvertArgs),

    /// Rewrite a GGUF file at a different precision.
    Quantize(quantize::QuantizeArgs),

    /// Measure prefill and decode throughput.
    Bench(bench::BenchArgs),

    /// Score a text to measure how well a model predicts it.
    Perplexity(perplexity::PerplexityArgs),

    /// Show how a model's tokenizer splits text.
    Tokenize(tokenize::TokenizeArgs),

    /// Report the CUDA devices airun can see.
    Gpu(gpu::GpuArgs),

    /// Check every GPU kernel against the CPU reference implementation.
    Selftest(selftest::SelftestArgs),
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    // Windows throttles a console process in the background within seconds
    // (see airun_core::cpu::keep_full_speed); every command here is one.
    airun_core::cpu::keep_full_speed();
    hide::apply(&cli.hide_gpu)?;
    cuda_settings();
    match cli.command {
        Command::Run(args) => run::run(args),
        Command::Inspect(args) => inspect::run(args),
        Command::Serve(args) => serve::run(args),
        Command::Convert(args) => convert::run(args),
        Command::Quantize(args) => quantize::run(args),
        Command::Bench(args) => bench::run(args),
        Command::Perplexity(args) => perplexity::run(args),
        Command::Tokenize(args) => tokenize::run(args),
        Command::Gpu(args) => gpu::run(args),
        Command::Selftest(args) => selftest::run(args),
    }
}

/// What CUDA reads from the environment when it starts, unless the user set it.
/// Must run before any CUDA call.
///
/// Every kernel is loaded when a GPU is opened, not each at its first launch.
/// That first launch waits for the GPU to go idle, and a kernel that is itself
/// waiting for another GPU's rows (airun_core's expert pool) never lets it: the
/// first request after a load ran into the wait's time limit and failed.
///
/// A GPU gets as many hardware queues as there can be, not 8: the streams
/// beyond them share one with another, and wait behind whatever waits there.
fn cuda_settings() {
    for (name, value) in [("CUDA_MODULE_LOADING", "EAGER"), ("CUDA_DEVICE_MAX_CONNECTIONS", "32")] {
        if std::env::var_os(name).is_none() {
            // SAFETY: called from main before any thread that reads the
            // environment is spawned.
            unsafe { std::env::set_var(name, value) };
        }
    }
}
