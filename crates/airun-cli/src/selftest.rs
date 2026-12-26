//! `airun selftest` -- check every GPU kernel against the CPU reference.
//!
//! The CPU decoders in airun-gguf are the oracle. A quantization layout that is
//! subtly wrong produces text that looks almost right, which is far worse than a
//! crash, so this runs the two implementations against the same bytes and
//! compares numerically.

use airun_cuda::{DeviceBuffer, Stream, ops};
use airun_gguf::{GgmlType, dequant};
use anyhow::{Result, bail};
use clap::Args;

#[derive(Args)]
pub struct SelftestArgs {
    /// CUDA device to test on.
    #[arg(long, default_value_t = 0)]
    pub device: i32,

    /// Print per-case detail even when the case passes.
    #[arg(long)]
    pub verbose: bool,
}

/// Deterministic PRNG, so a failure reproduces exactly.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn byte(&mut self) -> u8 {
        (self.next_u64() >> 13) as u8
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() % 20001) as f32 / 10000.0 - 1.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.byte()).collect()
    }
    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
}

struct Report {
    passed: usize,
    failed: usize,
    verbose: bool,
}

impl Report {
    fn case(&mut self, name: &str, detail: String, ok: bool) {
        if ok {
            self.passed += 1;
            if self.verbose {
                println!("  PASS  {name:<34} {detail}");
            }
        } else {
            self.failed += 1;
            println!("  FAIL  {name:<34} {detail}");
        }
    }
}

/// Largest absolute and relative deviation between two vectors.
///
/// Non-finite values are counted separately and reported as infinite error.
/// `f32::max` silently returns the other operand when one is NaN, so a naive
/// maximum over differences reads two NaN-filled arrays as a perfect match --
/// a comparison that cannot fail is worse than no comparison at all.
fn compare(a: &[f32], b: &[f32]) -> (f32, f32) {
    let (abs, rel, bad) = compare_detailed(a, b);
    if bad > 0 {
        return (f32::INFINITY, f32::INFINITY);
    }
    (abs, rel)
}

/// Returns (max absolute error, max relative error, count of non-finite values).
fn compare_detailed(a: &[f32], b: &[f32]) -> (f32, f32, usize) {
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut non_finite = 0usize;
    for (x, y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            non_finite += 1;
            continue;
        }
        let abs = (x - y).abs();
        max_abs = max_abs.max(abs);
        let scale = x.abs().max(y.abs());
        if scale > 1e-6 {
            max_rel = max_rel.max(abs / scale);
        }
    }
    (max_abs, max_rel, non_finite)
}

pub fn run(args: SelftestArgs) -> Result<()> {
    if !airun_cuda::device::built_with_cuda() {
        bail!("this airun binary was built without CUDA kernels; nothing to test");
    }
    let dev = airun_cuda::device::device(args.device)?;
    println!(
        "airun selftest on GPU {} - {} ({}, {})",
        dev.ordinal,
        dev.name,
        dev.sm_arch(),
        dev.generation().name()
    );

    airun_cuda::device::set_device(args.device)?;
    let stream = Stream::new(args.device)?;
    let mut report = Report {
        passed: 0,
        failed: 0,
        verbose: args.verbose,
    };

    println!("\n== block decoders (GPU vs CPU reference) ==");
    test_dequant(args.device, &stream, &mut report)?;

    println!("\n== matvec ==");
    test_matvec(args.device, &stream, &mut report)?;
    test_matvec_q8(args.device, &stream, &mut report)?;
    test_mmq_glu(args.device, &stream, &mut report)?;
    test_q6k_group(args.device, &stream, &mut report)?;
    test_wide_group(args.device, &stream, &mut report)?;
    test_head_look(args.device, &stream, &mut report)?;
    test_matmul_fp4(args.device, &stream, &mut report)?;
    test_matmul_fp4_glu(args.device, &stream, &mut report)?;
    test_matvec_batch(args.device, &stream, &mut report)?;
    test_matvec_few_tokens(args.device, &stream, &mut report)?;
    test_half_glu(args.device, &stream, &mut report)?;

    println!("\n== elementwise and norms ==");
    test_rmsnorm(args.device, &stream, &mut report)?;
    test_swiglu(args.device, &stream, &mut report)?;
    test_rope(args.device, &stream, &mut report)?;
    test_copy_to_mapped(args.device, &stream, &mut report)?;
    test_copy_rows(args.device, &stream, &mut report)?;
    test_relay(args.device, &stream, &mut report)?;

    println!("\n== attention ==");
    test_attention(args.device, &stream, &mut report)?;

    println!("\n== vision encoder and image positions ==");
    test_layernorm(args.device, &stream, &mut report)?;
    test_vision_attention(args.device, &stream, &mut report)?;
    test_mrope(args.device, &stream, &mut report)?;

    println!("\n== gated delta net (hybrid layers) ==");
    test_causal_conv1d(args.device, &stream, &mut report)?;
    test_l2norm(args.device, &stream, &mut report)?;
    test_delta_gates(args.device, &stream, &mut report)?;
    test_delta_rule(args.device, &stream, &mut report)?;
    test_delta_chunk(args.device, &stream, &mut report)?;
    test_delta_defer(args.device, &stream, &mut report)?;
    test_conv_oop(args.device, &stream, &mut report)?;
    test_delta_head_broadcast(args.device, &stream, &mut report)?;
    test_rows_batched(args.device, &stream, &mut report)?;
    test_kv_in_ram(args.device, &stream, &mut report)?;
    test_split_multi(args.device, &stream, &mut report)?;
    test_rmsnorm_gated(args.device, &stream, &mut report)?;
    test_rmsnorm_grouped(args.device, &stream, &mut report)?;
    test_hc_fused(args.device, &stream, &mut report)?;
    test_hc_mix(args.device, &stream, &mut report)?;
    test_delta_verify(args.device, &stream, &mut report)?;
    test_delta_late(args.device, &stream, &mut report)?;
    test_split_head_gate(args.device, &stream, &mut report)?;
    test_sigmoid_gate_q8(args.device, &stream, &mut report)?;

    println!("\n== mixture of experts ==");
    test_moe_router(args.device, &stream, &mut report)?;
    test_moe_ffn(args.device, &stream, &mut report)?;
    test_moe_mmq(args.device, &stream, &mut report)?;
    test_moe_decode_types(args.device, &stream, &mut report)?;
    test_moe_few(args.device, &stream, &mut report)?;

    println!(
        "\n{} passed, {} failed",
        report.passed, report.failed
    );
    if report.failed > 0 {
        bail!("{} selftest case(s) failed", report.failed);
    }
    println!("all kernels agree with the CPU reference");
    Ok(())
}

/// Types with both a CPU decoder and a GPU kernel.
const TYPES: &[GgmlType] = &[
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::BF16,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Q2_K,
    GgmlType::Q3_K,
    GgmlType::Q4_K,
    GgmlType::Q5_K,
    GgmlType::Q6_K,
    GgmlType::IQ4_NL,
    GgmlType::IQ4_XS,
    GgmlType::IQ2_S,
    GgmlType::IQ3_XXS,
    GgmlType::IQ3_S,
    GgmlType::Q2_0,
    GgmlType::MXFP4,
    GgmlType::NVFP4,
];

/// Builds `n_blocks` of random packed data.
///
/// Two types need their scale field constrained. f16/bf16 built from arbitrary
/// bits can be inf or NaN, and MXFP4's E8M0 byte spans 2^-127..2^128 -- a
/// uniform draw there produces scales no quantizer would ever emit and overflows
/// any f32 accumulation downstream. The payload bits stay fully random in both
/// cases, so the decode path is still exercised end to end.
///
/// NVFP4 needs no such guard even though its scale is also an exponent field:
/// UE4M3 tops out at 224, so random bytes stay inside f32 and additionally hit
/// the zero and 0x7F encodings that a well-behaved quantizer rarely emits.
fn random_blocks(rng: &mut Rng, ty: GgmlType, n_blocks: usize) -> Vec<u8> {
    let layout = ty.layout().unwrap();
    let total = n_blocks * layout.bytes as usize;
    match ty {
        GgmlType::F32 => (0..total / 4)
            .flat_map(|_| rng.unit().to_le_bytes())
            .collect(),
        GgmlType::F16 => (0..total / 2)
            .flat_map(|_| half::f16::from_f32(rng.unit()).to_le_bytes())
            .collect(),
        GgmlType::BF16 => (0..total / 2)
            .flat_map(|_| {
                // Round-to-nearest-even down to bf16, then keep the top 16 bits.
                let bits = rng.unit().to_bits();
                let rounded = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
                ((rounded >> 16) as u16).to_le_bytes()
            })
            .collect(),
        GgmlType::MXFP4 => {
            let mut out = rng.bytes(total);
            // Byte 0 of each 17-byte block is the E8M0 exponent. 121..=133 spans
            // 2^-7..2^5 after the half-scaling, the range real weights occupy.
            for block in out.chunks_mut(17) {
                block[0] = 121 + (rng.byte() % 13);
            }
            out
        }
        _ => {
            let mut out = rng.bytes(total);
            // Random bits land on an f16 NaN or infinity about 3% of the time
            // (exponent all ones). A NaN scale poisons every value in the block
            // and then every dot product that touches it, so the scale fields
            // get plausible finite values while the payload stays fully random.
            let block_bytes = layout.bytes as usize;
            for block in out.chunks_mut(block_bytes) {
                for &off in f16_scale_offsets(ty) {
                    let scale = half::f16::from_f32(rng.unit() * 0.1);
                    block[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                }
            }
            out
        }
    }
}

/// Byte offsets of the f16 scale fields within each block type.
///
/// These follow the struct layouts in `dequant.cuh`; a wrong offset here only
/// makes the test data less realistic, never incorrect.
fn f16_scale_offsets(ty: GgmlType) -> &'static [usize] {
    match ty {
        GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ4_NL => &[0],
        // d then dmin / m, both at the front.
        GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4_K | GgmlType::Q5_K => &[0, 2],
        // IQ4_XS keeps d first, followed by packed integer scales; so do the
        // lattice types and Q2_0.
        GgmlType::IQ4_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::Q2_0 => &[0],
        GgmlType::Q2_K => &[80, 82],
        GgmlType::Q3_K => &[108],
        GgmlType::Q6_K => &[208],
        _ => &[],
    }
}

fn test_dequant(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N_BLOCKS: usize = 64;

    for &ty in TYPES {
        let layout = ty.layout().unwrap();
        let n_elements = N_BLOCKS * layout.elements as usize;

        let mut rng = Rng::new(0xA1_1000 + ty.id() as u64);
        let packed = random_blocks(&mut rng, ty, N_BLOCKS);

        let mut cpu = vec![0f32; n_elements];
        dequant::dequantize(ty, &packed, n_elements, &mut cpu)?;

        let d_src = DeviceBuffer::<u8>::from_slice(device, &packed, stream)?;
        let d_dst = DeviceBuffer::<f32>::new(device, n_elements)?;
        ops::dequantize(
            ops::KernelType(ty.id() as i32),
            d_src.as_ptr(),
            d_dst.as_mut_ptr(),
            n_elements,
            stream,
        )?;
        let gpu = d_dst.to_vec(stream)?;

        let (abs, rel) = compare(&cpu, &gpu);
        // Both sides compute in f32 from identical integers, so agreement should
        // be near-exact; the tolerance only covers fused-multiply-add reassociation.
        let ok = abs <= 1e-4 * scale_of(&cpu).max(1.0) && rel <= 1e-5;
        report.case(
            &format!("dequant {ty}"),
            format!("max_abs {abs:.3e}  max_rel {rel:.3e}  ({n_elements} elements)"),
            ok,
        );
    }
    Ok(())
}

fn scale_of(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs()))
}

fn test_matvec(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const K: usize = 512;
    const N_ROWS: usize = 96;
    const N_TOKENS: usize = 3;

    for &ty in TYPES {
        let layout = ty.layout().unwrap();
        let elems = layout.elements as usize;
        let blocks_per_row = K / elems;
        let row_bytes = blocks_per_row * layout.bytes as usize;

        let mut rng = Rng::new(0xB2_2000 + ty.id() as u64);
        let mut packed = Vec::with_capacity(N_ROWS * row_bytes);
        for _ in 0..N_ROWS {
            packed.extend_from_slice(&random_blocks(&mut rng, ty, blocks_per_row));
        }
        let x = rng.floats(N_TOKENS * K);

        // CPU reference accumulates in f64. Some types (MXFP4's E8M0 exponent,
        // Q6_K's 8-bit scales) reach magnitudes of 1e30 from random bytes, and an
        // f32 reference would itself be the least accurate term in the comparison.
        let mut row = vec![0f32; K];
        let mut cpu = vec![0f32; N_TOKENS * N_ROWS];
        // Sum of |w_i * x_i| per output: the conditioning of that dot product.
        let mut magnitude = vec![0f64; N_TOKENS * N_ROWS];
        for r in 0..N_ROWS {
            dequant::dequantize(ty, &packed[r * row_bytes..(r + 1) * row_bytes], K, &mut row)?;
            for t in 0..N_TOKENS {
                let xt = &x[t * K..(t + 1) * K];
                let mut acc = 0f64;
                let mut mag = 0f64;
                for (w, v) in row.iter().zip(xt) {
                    let term = f64::from(*w) * f64::from(*v);
                    acc += term;
                    mag += term.abs();
                }
                cpu[t * N_ROWS + r] = acc as f32;
                magnitude[t * N_ROWS + r] = mag;
            }
        }

        let d_w = DeviceBuffer::<u8>::from_slice(device, &packed, stream)?;
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_y = DeviceBuffer::<f32>::new(device, N_TOKENS * N_ROWS)?;
        ops::matvec(
            ops::KernelType(ty.id() as i32),
            d_w.as_ptr(),
            d_x.as_ptr(),
            d_y.as_mut_ptr(),
            K,
            N_ROWS,
            N_TOKENS,
            row_bytes,
            stream,
        )?;
        let gpu = d_y.to_vec(stream)?;

        // Backward-error test. Comparing outputs relatively is meaningless for a
        // dot product: when terms cancel, the result can be arbitrarily small
        // next to the values that produced it, and any summation order gives a
        // different answer. The meaningful bound is against the sum of absolute
        // terms, scaled by f32 epsilon and the growth factor of a tree reduction
        // over K terms.
        const EPS_F32: f64 = 1.192_092_9e-7;
        let bound_factor = EPS_F32 * (K as f64).sqrt() * 4.0;

        let mut worst_ulps = 0f64;
        let mut worst_abs = 0f64;
        for i in 0..cpu.len() {
            let diff = (f64::from(gpu[i]) - f64::from(cpu[i])).abs();
            worst_abs = worst_abs.max(diff);
            // How many times over the acceptable error this output is.
            let allowed = magnitude[i] * bound_factor;
            if allowed > 0.0 {
                worst_ulps = worst_ulps.max(diff / allowed);
            }
        }

        report.case(
            &format!("matvec {ty}"),
            format!(
                "max_abs {worst_abs:.3e}  error/bound {worst_ulps:.2}x  (bound = {bound_factor:.1e} * sum|w*x|)"
            ),
            worst_ulps <= 1.0,
        );
    }
    Ok(())
}

/// The large-batch (tensor-core) matvec against the f32 CPU reference.
///
/// Dispatch sends 64+ tokens through the WMMA kernel, which rounds both
/// operands to fp16 before a fp32 accumulate, so the bound here is fp16's
/// epsilon, not f32's. A batch of 3 (the other matvec tests) never reaches
/// this kernel -- this case exists so the tensor-core path cannot silently
/// break while everything else stays green.
fn test_matvec_batch(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const K: usize = 512;
    const N_ROWS: usize = 80; // not a multiple of the 64-row tile: edge path runs
    const N_TOKENS: usize = 96; // >= 64, so the WMMA dispatch takes it

    for &ty in TYPES {
        let layout = ty.layout().unwrap();
        let elems = layout.elements as usize;
        let blocks_per_row = K / elems;
        let row_bytes = blocks_per_row * layout.bytes as usize;

        let mut rng = Rng::new(0xE5_5000 + ty.id() as u64);
        let mut packed = Vec::with_capacity(N_ROWS * row_bytes);
        for _ in 0..N_ROWS {
            packed.extend_from_slice(&random_blocks(&mut rng, ty, blocks_per_row));
        }
        let x = rng.floats(N_TOKENS * K);

        let mut row = vec![0f32; K];
        let mut cpu = vec![0f32; N_TOKENS * N_ROWS];
        let mut magnitude = vec![0f64; N_TOKENS * N_ROWS];
        for r in 0..N_ROWS {
            dequant::dequantize(ty, &packed[r * row_bytes..(r + 1) * row_bytes], K, &mut row)?;
            for t in 0..N_TOKENS {
                let xt = &x[t * K..(t + 1) * K];
                let mut acc = 0f64;
                let mut mag = 0f64;
                for (w, v) in row.iter().zip(xt) {
                    let term = f64::from(*w) * f64::from(*v);
                    acc += term;
                    mag += term.abs();
                }
                cpu[t * N_ROWS + r] = acc as f32;
                magnitude[t * N_ROWS + r] = mag;
            }
        }

        let d_w = DeviceBuffer::<u8>::from_slice(device, &packed, stream)?;
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_y = DeviceBuffer::<f32>::new(device, N_TOKENS * N_ROWS)?;
        ops::matvec(
            ops::KernelType(ty.id() as i32),
            d_w.as_ptr(),
            d_x.as_ptr(),
            d_y.as_mut_ptr(),
            K,
            N_ROWS,
            N_TOKENS,
            row_bytes,
            stream,
        )?;
        let gpu = d_y.to_vec(stream)?;

        // Both operands round to fp16 (relative error up to eps_f16/2 each);
        // the products then accumulate in f32.
        const EPS_F16: f64 = 9.765_625e-4;
        let bound_factor = EPS_F16 * 3.0;

        let mut worst_ulps = 0f64;
        let mut worst_abs = 0f64;
        for i in 0..cpu.len() {
            let diff = (f64::from(gpu[i]) - f64::from(cpu[i])).abs();
            worst_abs = worst_abs.max(diff);
            let allowed = magnitude[i] * bound_factor;
            if allowed > 0.0 {
                worst_ulps = worst_ulps.max(diff / allowed);
            }
        }

        report.case(
            &format!("matvec_batch {ty}"),
            format!("max_abs {worst_abs:.3e}  error/bound {worst_ulps:.2}x  (fp16 tensor-core path)"),
            worst_ulps <= 1.0,
        );
    }
    Ok(())
}

/// The MoE step of a few tokens whose experts are in several places
/// (kernels/moe_few.cu), against the f32 reference: this GPU's part, most
/// times with a shared expert, on one stream, the pool's on another as on a
/// second GPU, and a CPU that never answers, so that its experts are computed
/// by the kernel that gave up on it, and on the next pass, with the CPU left
/// to rest, among this GPU's own.
fn test_moe_few(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::{PinnedBuffer, hybrid, pool};
    const N_EXPERTS: usize = 12;
    const TOP_K: usize = 5;
    let mut rng = Rng::new(0x0F_E300);
    // (gate/up type, down type, n_embd, expert ff, the rows' size: small enough
    // for the products to fit the halves the quantized rows' scales are)
    let cases = [
        (GgmlType::IQ3_XXS, GgmlType::IQ4_NL, 512, 640, 0.1f32),
        (GgmlType::IQ2_S, GgmlType::Q2_0, 768, 320, 0.1),
        (GgmlType::IQ3_S, GgmlType::Q4_K, 256, 256, 0.01),
    ];
    // Gate, up and down of the shared expert, and whether its router is BF16.
    let shared_types = [
        Some(([GgmlType::Q4_K, GgmlType::IQ4_XS, GgmlType::IQ4_NL], true)),
        Some(([GgmlType::Q6_K, GgmlType::Q5_K, GgmlType::Q8_0], false)),
        None,
        Some(([GgmlType::IQ4_XS, GgmlType::Q6_K, GgmlType::IQ4_NL], true)),
        Some(([GgmlType::IQ3_S, GgmlType::Q8_0, GgmlType::Q2_0], false)),
    ];
    let mut turn = 0;
    let (home, side, away) = (Stream::new(device)?, Stream::new(device)?, Stream::new(device)?);
    let event = airun_cuda::Event::new;
    let (forked, rows_out, routed, answered) = (event()?, event()?, event()?, event()?);
    for (gty, dty, n_embd, ff, size) in cases {
        let kt = |t: GgmlType| ops::KernelType(t.id() as i32);
        let (gl, dl) = (gty.layout().unwrap(), dty.layout().unwrap());
        let (ge, de) = (gl.elements as usize, dl.elements as usize);
        let (g_row, d_row) = (n_embd / ge * gl.bytes as usize, ff / de * dl.bytes as usize);
        let (g_stride, d_stride) = (ff * g_row, n_embd * d_row);
        let gate_w = random_blocks(&mut rng, gty, N_EXPERTS * ff * n_embd / ge);
        let up_w = random_blocks(&mut rng, gty, N_EXPERTS * ff * n_embd / ge);
        let down_w = random_blocks(&mut rng, dty, N_EXPERTS * n_embd * ff / de);
        let row = |ty: GgmlType, packed: &[u8], base: usize, k: usize| -> Vec<f32> {
            let mut out = vec![0f32; k];
            dequant::dequantize(ty, &packed[base..], k, &mut out).unwrap();
            out
        };
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let [d_gate, d_up, d_down] = [&gate_w, &up_w, &down_w].map(|w| DeviceBuffer::<u8>::from_slice(device, w, stream));
        let (d_gate, d_up, d_down) = (d_gate?, d_up?, d_down?);
        let table = |w: &DeviceBuffer<u8>, stride: usize| DeviceBuffer::<u64>::from_slice(device,
            &(0..N_EXPERTS).map(|e| w.offset_ptr(e * stride) as u64).collect::<Vec<_>>(), stream);
        let tabs = [table(&d_gate, g_stride)?, table(&d_up, g_stride)?, table(&d_down, d_stride)?];
        let tab = tabs.each_ref().map(|t| t.as_ptr());
        // (tokens, experts here, on the pool; the CPU has the others)
        for (n, here, pooled) in [(1usize, 6usize, 6usize), (2, 12, 0), (3, 0, 12), (4, 7, 5), (4, 5, 4), (5, 6, 6), (8, 4, 5)] {
            let x: Vec<f32> = rng.floats(n * n_embd).iter().map(|v| v * size).collect();
            let ids: Vec<i32> = (0..n * TOP_K).map(|i| ((i * 7 + i / TOP_K * 3) % N_EXPERTS) as i32).collect();
            let weights: Vec<f32> = (0..n * TOP_K).map(|i| 0.1 + 0.05 * (i % TOP_K) as f32).collect();
            // Logits these come out of, the rest of the softmax on the others.
            let mut logits = vec![0f32; n * N_EXPERTS];
            for t in 0..n {
                let of = t * TOP_K..(t + 1) * TOP_K;
                let left = 1.0 - weights[of.clone()].iter().sum::<f32>();
                logits[t * N_EXPERTS..(t + 1) * N_EXPERTS].fill((left / (N_EXPERTS - TOP_K) as f32).ln());
                for i in of { logits[t * N_EXPERTS + ids[i] as usize] = weights[i].ln(); }
            }
            let mut cpu = vec![0f32; n * n_embd];
            for (i, (&e, &w)) in ids.iter().zip(&weights).enumerate() {
                let (e, t) = (e as usize, i / TOP_K);
                let xt = &x[t * n_embd..(t + 1) * n_embd];
                let h: Vec<f32> = (0..ff).map(|r| {
                    let g = dot(&row(gty, &gate_w, e * g_stride + r * g_row, n_embd), xt);
                    g / (1.0 + (-g).exp()) * dot(&row(gty, &up_w, e * g_stride + r * g_row, n_embd), xt)
                }).collect();
                for r in 0..n_embd {
                    cpu[t * n_embd + r] += w * dot(&row(dty, &down_w, e * d_stride + r * d_row, ff), &h);
                }
            }
            turn += 1;
            let along = shared_types[turn % shared_types.len()].map(|(types, bf16)| {
                let bytes_of = |ty: GgmlType, k: usize| {
                    let l = ty.layout().unwrap();
                    k / l.elements as usize * l.bytes as usize
                };
                let shapes = [(types[0], ff, n_embd), (types[1], ff, n_embd), (types[2], n_embd, ff)];
                let packed = shapes.map(|(ty, rows, k)| random_blocks(&mut rng, ty, rows * k / ty.layout().unwrap().elements as usize));
                let row_bytes = shapes.map(|(ty, _, k)| bytes_of(ty, k));
                // Cut to what a BF16 holds.
                let router: Vec<f32> = rng.floats(n_embd).iter()
                    .map(|v| f32::from_bits((v * 0.1 / size).to_bits() & 0xffff_0000)).collect();
                for t in 0..n {
                    let xt = &x[t * n_embd..(t + 1) * n_embd];
                    let w = 1.0 / (1.0 + (-dot(&router, xt)).exp());
                    let part = |m: usize, r: usize, v: &[f32]| dot(&row(types[m], &packed[m], r * row_bytes[m], shapes[m].2), v);
                    let h: Vec<f32> = (0..ff).map(|r| {
                        let g = part(0, r, xt);
                        g / (1.0 + (-g).exp()) * part(1, r, xt)
                    }).collect();
                    for r in 0..n_embd {
                        cpu[t * n_embd + r] += w * part(2, r, &h);
                    }
                }
                let raw: Vec<u8> = router.iter().flat_map(|v| {
                    let b = v.to_bits();
                    if bf16 { ((b >> 16) as u16).to_le_bytes().to_vec() } else { b.to_le_bytes().to_vec() }
                }).collect();
                (types, packed, row_bytes, raw, bf16)
            });
            let on_gpu = match &along {
                Some((_, [g, u, d], _, router, _)) => Some([DeviceBuffer::<u8>::from_slice(device, g, stream)?,
                    DeviceBuffer::<u8>::from_slice(device, u, stream)?, DeviceBuffer::<u8>::from_slice(device, d, stream)?,
                    DeviceBuffer::<u8>::from_slice(device, router, stream)?]),
                None => None,
            };
            let shared = along.as_ref().zip(on_gpu.as_ref()).map(|((types, _, row_bytes, _, bf16), at)| hybrid::MoeShared {
                at: [at[0].as_ptr(), at[1].as_ptr(), at[2].as_ptr()],
                row_bytes: row_bytes.map(|b| b as u64),
                router: at[3].as_ptr(),
                ty: types.map(|t| kt(t).0),
                router_bf16: i32::from(*bf16),
            });
            // Read, not computed with; its size has the reads end everywhere.
            let next = (turn % 3 != 0).then(|| hybrid::MoeNext {
                at: [d_gate.as_ptr(), d_down.as_ptr(), std::ptr::null()],
                bytes: [32 + 8 * turn as u64, (d_down.len() / 2) as u64, 0],
                answers: 2,
                pad: 50 | 2 << 16,
            });
            let kind = |e: usize, at: [u8; 3]| if e < here { at[0] } else if e < here + pooled { at[1] } else { at[2] };
            let res = |at: [u8; 3]| DeviceBuffer::<u8>::from_slice(device, &(0..N_EXPERTS).map(|e| kind(e, at))
                .collect::<Vec<_>>(), stream);
            let (res_home, res_pool) = (res([1, 3, 0])?, res([2, 1, 2])?);
            let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
            let d_ids = DeviceBuffer::<i32>::from_slice(device, &ids, stream)?;
            let d_w = DeviceBuffer::<f32>::from_slice(device, &weights, stream)?;
            let d_logits = DeviceBuffer::<f32>::from_slice(device, &logits, stream)?;
            let scratch = || -> Result<_> { Ok((DeviceBuffer::<u8>::zeroed(device, hybrid::moe_work_bytes(), stream)?,
                DeviceBuffer::<u8>::new(device, hybrid::moe_q8_scratch_bytes(n_embd, TOP_K, ff) + 16)?,
                DeviceBuffer::<f32>::new(device, n * (TOP_K + 1) * ff)?,
                DeviceBuffer::<u8>::new(device, n * (TOP_K + 1) * ff / 32 * 36)?,
                DeviceBuffer::<u32>::zeroed(device, hybrid::MOE_CPU_WORDS, stream)?)) };
            let (work, xq, h, hq, cpu_seq) = scratch()?;
            let (p_work, p_xq, p_h, p_hq, p_seq) = scratch()?;
            let pool_seq = DeviceBuffer::<u32>::zeroed(device, pool::HOME_WORDS, stream)?;
            let p_w = DeviceBuffer::<f32>::new(device, n * TOP_K)?;
            let far = DeviceBuffer::<f32>::new(device, 2 * n * n_embd)?;
            let y = DeviceBuffer::<f32>::new(device, n * n_embd)?;
            stream.synchronize()?;
            let mut mail = PinnedBuffer::<u8>::new(pool::mailbox_bytes(n_embd))?;
            let mut cpu_mail = PinnedBuffer::<u8>::new(8192 + 2 * 16 * n_embd * 4)?;
            mail.as_mut_slice().fill(0);
            cpu_mail.as_mut_slice().fill(0);
            let (mbox, cpu_mbox) = (mail.device_ptr(device)?.cast_mut(), cpu_mail.device_ptr(device)?.cast_mut());
            let post = hybrid::MoePost { ids: d_ids.as_ptr(), weights: d_w.as_ptr(), resident: res_home.as_ptr(), tab,
                moves: std::ptr::null_mut(), counts: std::ptr::null_mut(), gse: std::ptr::null(), here: work.as_mut_ptr(),
                cpu_seq: cpu_seq.as_mut_ptr(), cpu_mbox, pool_seq: pool_seq.as_mut_ptr(), pool_mbox: mbox,
                layer: 0, n_tokens: n as i32, top_k: TOP_K as i32, pad: 0 };
            let peak = scale_of(&cpu);
            // First with the ids and weights given, then with the logits.
            for (pass, scores) in [("", std::ptr::null()), (", from the logits", d_logits.as_ptr())] {
                forked.record(&home)?;
                side.wait_for(&forked)?;
                hybrid::moe_quantize_rows(d_x.as_ptr(), xq.as_mut_ptr(), n, n_embd, &side)?;
                hybrid::moe_ahead(&post, d_x.as_ptr(), xq.as_ptr(), n_embd, &side)?;
                rows_out.record(&side)?;
                home.wait_for(&rows_out)?;
                hybrid::moe_route_few(&post, scores, N_EXPERTS, false, &home)?;
                routed.record(&home)?;
                side.wait_for(&routed)?;
                hybrid::moe_answers(&hybrid::MoeAsk { post, far: far.as_mut_ptr(), xq: xq.as_ptr(), row_bytes: g_row as u64,
                    down_bytes: d_row as u64, scales: [1.0, 1.0], n_embd: n_embd as i32, ff: ff as i32, gate: kt(gty).0,
                    down: kt(dty).0 }, &side)?;
                answered.record(&side)?;
                pool::take_few(p_seq.as_mut_ptr(), mbox, res_pool.as_ptr(), tab, p_work.as_mut_ptr(), p_xq.as_mut_ptr(),
                    p_w.as_mut_ptr(), n, TOP_K, n_embd, &away)?;
                hybrid::moe_gate_up_few(kt(gty), p_work.as_mut_ptr(), p_xq.as_ptr(), p_h.as_mut_ptr(), n_embd, ff, n, TOP_K,
                    g_row, (1.0, 1.0), std::ptr::null(), None, &away)?;
                hybrid::moe_down_send(kt(dty), p_work.as_mut_ptr(), p_h.as_ptr(), p_hq.as_mut_ptr(), mbox, ff,
                    n_embd, n, TOP_K, d_row, &away)?;
                hybrid::moe_gate_up_few(kt(gty), work.as_mut_ptr(), xq.as_ptr(), h.as_mut_ptr(), n_embd, ff, n, TOP_K, g_row,
                    (1.0, 1.0), std::ptr::null(), shared.as_ref().map(|s| (s, d_x.as_ptr())), &home)?;
                hybrid::moe_down_few(kt(dty), work.as_ptr(), h.as_ptr(), hq.as_mut_ptr(), y.as_mut_ptr(), ff, n_embd, n,
                    TOP_K, d_row, true, shared.as_ref(), next.as_ref(), &home)?;
                home.wait_for(&answered)?;
                hybrid::moe_sum(y.as_mut_ptr(), [far.as_ptr(), far.offset_ptr(n * n_embd) as *const _, std::ptr::null()],
                    n * n_embd, &home)?;
                let gpu = y.to_vec(&home)?;
                away.synchronize()?;
                let (abs, _) = compare(&cpu, &gpu);
                report.case(
                    &format!("moe {gty}/{dty} of {n} tokens, {here} experts here, {pooled} on the pool, {} in RAM{}{pass}",
                        N_EXPERTS - here - pooled, along.as_ref().map_or(String::new(), |(t, ..)| format!(", shared {}/{}/{}",
                            t[0], t[1], t[2]))),
                    format!("max_abs {abs:.3e} ({:.3}% of the output peak {peak:.3e})", 100.0 * abs / peak),
                    abs <= 0.02 * peak && peak > 1e-3,
                );
            }
        }
    }
    Ok(())
}

/// CPU mirror of `quantize_q8a_kernel` in kernels/matmul.cu -- the two must
/// change together. Returns each 32-group's codes dequantized back to f32
/// (`half(d) * q`), which is exactly the value the integer dot's scale algebra
/// resolves to, so the f64 reference dot below prices in every rounding the
/// GPU path makes except the final combine.
fn quantize_q8a_mirror(x: &[f32]) -> Vec<f32> {
    assert!(x.len() % 32 == 0);
    let mut out = Vec::with_capacity(x.len());
    for group in x.chunks_exact(32) {
        let amax = group.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        // The GPU stores d as half and multiplies with the half-rounded value.
        let d_h = half::f16::from_f32(d).to_f32();
        for &v in group {
            let q = (v * id).round_ties_even();
            out.push(d_h * q);
        }
    }
    out
}

/// The integer (dp4a) matvec against the CPU mirror of its own algorithm.
///
/// Unlike `test_matvec` this is not a bit-for-bit check of a decoder: the
/// activation is quantized to 8 bits on both sides, so agreement within the
/// backward-error bound proves the GPU integer path computes the same product
/// the mirrored quantization defines.
fn test_matvec_q8(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    // Up to 8 tokens take the dp4a kernels; from 9 the integer tensor-core
    // kernel on sm_80+ (12 and 16 took the dp4a tile until the threshold moved
    // from 32; AIRUN_MMQ_MIN=32 runs them there again). Neither 96 rows nor 100
    // tokens fill its 128 x 64 tile, and 544 is 17 groups where it stages 4 at
    // a time, so every edge path runs.
    const N_ROWS: usize = 96;
    // (tokens, odd K): 100 tokens with K = 512 take the cp.async MMQ kernel for
    // Q8_0/Q4_K/Q5_K/Q6_K (Q6_K's 420-byte rows start 0, 4, 8 and 12 bytes past
    // a 16-byte boundary, so every row phase of its copies runs); K = 544
    // (Q8_0 only) is 17 groups, which it cannot chunk, so the synchronous one
    // runs.
    // 300 tokens take the 128-token tile, with a partial last tile.
    // K = 17408 (a 27B's ffn_down, 544 groups) for the decode-only types at 1
    // and 3 tokens: wider than matvec_iq_kernel stages at once, so its
    // chunked variant runs, with a partial last chunk.
    // Up to 8 tokens, K <= 512 takes matvec_q8_short_kernel (teams of 8 lanes
    // at 256, 16 at 512); 96 rows are too few to fill a GPU with the warp
    // kernel, so K = 2048 and 4096 take matvec_q8_narrow_kernel (64 and 128
    // threads a row) and K = 1024 keeps matvec_q8_multi_kernel.
    // Q6_K's decode kernel gives a row pair 2 lanes at K = 256, 16 at 2048 and
    // the whole block from 8192 (its shared-memory sum); 96 rows leave the
    // 64-row blocks of K = 256 half filled.
    for (n_tokens, k) in [(1usize, 512usize), (3, 512), (8, 512), (12, 512), (16, 512), (100, 512), (100, 544), (300, 512),
                          (1, 17408), (3, 17408), (3, 256), (3, 1024), (3, 2048), (5, 4096),
                          (1, 256), (1, 2048), (1, 8192)] {
    let odd_k = k == 544;
    for &ty in TYPES {
        let kty = ops::KernelType(ty.id() as i32);
        // The IQ types and Q2_0 have the integer kernel for decode-sized batches only.
        let decode_only = ops::matvec_q8_decode_only(kty) && ops::matvec_q8_takes(kty, n_tokens);
        if !ops::matvec_q8_takes(kty, n_tokens) {
            continue;
        }
        let layout = ty.layout().unwrap();
        let elems = layout.elements as usize;
        if odd_k && elems != 32 {
            continue;
        }
        if k == 17408 && !decode_only {
            continue;
        }
        let blocks_per_row = k / elems;
        let row_bytes = blocks_per_row * layout.bytes as usize;

        let mut rng = Rng::new(0xD8_4000 + ty.id() as u64);
        let mut packed = Vec::with_capacity(N_ROWS * row_bytes);
        for _ in 0..N_ROWS {
            packed.extend_from_slice(&random_blocks(&mut rng, ty, blocks_per_row));
        }
        let x = rng.floats(n_tokens * k);
        let xq = quantize_q8a_mirror(&x);

        let mut row = vec![0f32; k];
        let mut cpu = vec![0f32; n_tokens * N_ROWS];
        let mut magnitude = vec![0f64; n_tokens * N_ROWS];
        for r in 0..N_ROWS {
            dequant::dequantize(ty, &packed[r * row_bytes..(r + 1) * row_bytes], k, &mut row)?;
            for t in 0..n_tokens {
                let at = &xq[t * k..(t + 1) * k];
                let mut acc = 0f64;
                let mut mag = 0f64;
                for (w, v) in row.iter().zip(at) {
                    let term = f64::from(*w) * f64::from(*v);
                    acc += term;
                    mag += term.abs();
                }
                cpu[t * N_ROWS + r] = acc as f32;
                magnitude[t * N_ROWS + r] = mag;
            }
        }

        let d_w = DeviceBuffer::<u8>::from_slice(device, &packed, stream)?;
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_xq = DeviceBuffer::<u8>::new(device, n_tokens * k / 32 * 36)?;
        let d_y = DeviceBuffer::<f32>::new(device, n_tokens * N_ROWS)?;
        ops::quantize_act(d_x.as_ptr(), d_xq.as_mut_ptr(), n_tokens * k, stream)?;
        ops::matvec_q8(
            kty,
            d_w.as_ptr(),
            d_xq.as_ptr(),
            d_y.as_mut_ptr(),
            k,
            N_ROWS,
            n_tokens,
            row_bytes,
            stream,
        )?;
        let gpu = d_y.to_vec(stream)?;

        // Same backward-error bound as test_matvec; the mirrored quantization
        // means the 8-bit rounding is already inside `cpu` and does not need
        // headroom here. The GPU folds the group sum through a half `s`, which
        // the mirror prices per element instead, so the bound gets one extra
        // half-epsilon of slack per term.
        const EPS_F32: f64 = 1.192_092_9e-7;
        const EPS_F16: f64 = 9.765_625e-4;
        let bound_factor = EPS_F32 * (k as f64).sqrt() * 4.0 + EPS_F16 * 2.0;

        let mut worst_ulps = 0f64;
        let mut worst_abs = 0f64;
        for i in 0..cpu.len() {
            let diff = (f64::from(gpu[i]) - f64::from(cpu[i])).abs();
            worst_abs = worst_abs.max(diff);
            let allowed = magnitude[i] * bound_factor;
            if allowed > 0.0 {
                worst_ulps = worst_ulps.max(diff / allowed);
            }
        }

        // The kernels' threshold (mmq_min_tokens in matmul.cu): 9, or AIRUN_MMQ_MIN.
        let mmq_min = std::env::var("AIRUN_MMQ_MIN").ok().and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0).unwrap_or(9);
        let path = if n_tokens >= mmq_min && ops::mmq_supported() { "mmq" } else { "dp4a" };
        report.case(
            &format!("matvec_q8 {ty}, {n_tokens} tokens, K {k} ({path})"),
            format!(
                "max_abs {worst_abs:.3e}  error/bound {worst_ulps:.2}x  (activation quantized both sides)"
            ),
            worst_ulps <= 1.0,
        );
    }
    }
    Ok(())
}

/// NVFP4 x NVFP4 on the FP4 tensor cores (Blackwell only). The activation is
/// quantized on the GPU and read back, so the reference multiplies exactly the
/// values the MMA saw, in f64; the quantization itself is checked separately
/// against its rounding bound. Rows and tokens that do not fill a 128 x 128
/// tile, and 0x7F run scales (ggml's zero, the hardware's NaN), included.
/// The fused FP4 gate/up/SwiGLU launch against two FP4 matmuls and the
/// SwiGLU after them: the same tensor-core sums, so only the epilogue's exp
/// may differ. 200 rows: the last 64-row tile is partial.
fn test_matmul_fp4_glu(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    if !ops::fp4_supported() {
        return Ok(());
    }
    const ROWS: usize = 200;
    const K: usize = 512;
    let row_bytes = K / 64 * 36;
    for n_tokens in [100usize, 300] {
        let mut rng = Rng::new(0x61F4_0000 + n_tokens as u64);
        let mut wg = Vec::new();
        let mut wu = Vec::new();
        for _ in 0..ROWS {
            wg.extend_from_slice(&random_blocks(&mut rng, GgmlType::NVFP4, K / 64));
            wu.extend_from_slice(&random_blocks(&mut rng, GgmlType::NVFP4, K / 64));
        }
        let x = rng.floats(n_tokens * K);
        let d_g = DeviceBuffer::<u8>::from_slice(device, &wg, stream)?;
        let d_u = DeviceBuffer::<u8>::from_slice(device, &wu, stream)?;
        ops::nvfp4_sanitize(d_g.as_mut_ptr(), wg.len() / 36, stream)?;
        ops::nvfp4_sanitize(d_u.as_mut_ptr(), wu.len() / 36, stream)?;
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_q = DeviceBuffer::<u8>::new(device, ops::nvfp4_act_bytes(n_tokens, K))?;
        ops::quantize_act_nvfp4(d_x.as_ptr(), d_q.as_mut_ptr(), n_tokens, K, stream)?;
        let (yg, yu, yf) = (DeviceBuffer::<f32>::new(device, n_tokens * ROWS)?,
            DeviceBuffer::<f32>::new(device, n_tokens * ROWS)?, DeviceBuffer::<f32>::new(device, n_tokens * ROWS)?);
        ops::matmul_nvfp4(d_g.as_ptr(), row_bytes, d_q.as_ptr(), yg.as_mut_ptr(), K, ROWS, n_tokens, stream)?;
        ops::matmul_nvfp4(d_u.as_ptr(), row_bytes, d_q.as_ptr(), yu.as_mut_ptr(), K, ROWS, n_tokens, stream)?;
        ops::matmul_nvfp4_glu(d_g.as_ptr(), d_u.as_ptr(), row_bytes, d_q.as_ptr(), yf.as_mut_ptr(), K, ROWS,
            n_tokens, stream)?;
        let (g, u, f) = (yg.to_vec(stream)?, yu.to_vec(stream)?, yf.to_vec(stream)?);
        let want: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
        // Random scales can overflow g * u on both sides; those must agree,
        // and the error is measured over the rest.
        let same_inf = (0..f.len()).all(|i| want[i].is_finite() == f[i].is_finite());
        let ok: Vec<usize> = (0..f.len()).filter(|&i| want[i].is_finite()).collect();
        let range = ok.iter().fold(0f32, |m, &i| m.max(want[i].abs())).max(1e-12);
        let err = ok.iter().fold(0f32, |m, &i| m.max((want[i] - f[i]).abs())) / range;
        report.case(&format!("matmul NVFP4 gate/up/SwiGLU fused, {n_tokens} tokens"),
            format!("max error {err:.2e} of range, against unfused ({} finite)", ok.len()), same_inf && err <= 1e-5);
    }
    Ok(())
}

fn test_matmul_fp4(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    if !ops::fp4_supported() {
        return Ok(());
    }
    const ROWS: usize = 200;
    const K: usize = 512;
    for n_tokens in [100usize, 300] {
        let ty = GgmlType::NVFP4;
        let row_bytes = K / 64 * 36;
        let mut rng = Rng::new(0xF4F4_0000 + n_tokens as u64);
        let mut packed = Vec::with_capacity(ROWS * row_bytes);
        for _ in 0..ROWS {
            packed.extend_from_slice(&random_blocks(&mut rng, ty, K / 64));
        }
        let x = rng.floats(n_tokens * K);

        let d_w = DeviceBuffer::<u8>::from_slice(device, &packed, stream)?;
        ops::nvfp4_sanitize(d_w.as_mut_ptr(), ROWS * K / 64, stream)?;
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_xq = DeviceBuffer::<u8>::new(device, ops::nvfp4_act_bytes(n_tokens, K))?;
        let d_y = DeviceBuffer::<f32>::new(device, n_tokens * ROWS)?;
        ops::quantize_act_nvfp4(d_x.as_ptr(), d_xq.as_mut_ptr(), n_tokens, K, stream)?;
        ops::matmul_nvfp4(d_w.as_ptr(), row_bytes, d_xq.as_ptr(), d_y.as_mut_ptr(), K, ROWS, n_tokens, stream)?;
        let gpu = d_y.to_vec(stream)?;
        let xq = d_xq.to_vec(stream)?;

        // The activation as the MMA reads it: NVFP4 blocks times the row scale.
        let blocks = n_tokens * K / 64 * 36;
        let mut xd = vec![0f32; n_tokens * K];
        let mut q_over = 0usize;
        for t in 0..n_tokens {
            let s = f32::from_le_bytes(xq[blocks + 4 * t..blocks + 4 * t + 4].try_into().unwrap());
            dequant::dequantize(ty, &xq[t * K / 64 * 36..(t + 1) * K / 64 * 36], K, &mut xd[t * K..(t + 1) * K])?;
            for (i, v) in xd[t * K..(t + 1) * K].iter_mut().enumerate() {
                *v *= s;
                // Rounding to E2M1 under a UE4M3 run scale is off by at most a
                // quarter of the run's peak (the gap between 4 and 6, relative to 6,
                // plus the scale's own rounding).
                let run = &x[t * K + i / 16 * 16..t * K + i / 16 * 16 + 16];
                let peak = run.iter().fold(0f32, |m, v| m.max(v.abs()));
                if (x[t * K + i] - *v).abs() > 0.25 * peak + 1e-6 {
                    q_over += 1;
                }
            }
        }
        let mut row = vec![0f32; K];
        let (mut worst, mut worst_abs) = (0f64, 0f64);
        for r in 0..ROWS {
            dequant::dequantize(ty, &packed[r * row_bytes..(r + 1) * row_bytes], K, &mut row)?;
            for t in 0..n_tokens {
                let (mut acc, mut mag) = (0f64, 0f64);
                for (w, v) in row.iter().zip(&xd[t * K..(t + 1) * K]) {
                    let term = f64::from(*w) * f64::from(*v);
                    acc += term;
                    mag += term.abs();
                }
                let diff = (f64::from(gpu[t * ROWS + r]) - acc).abs();
                worst_abs = worst_abs.max(diff);
                if mag > 0.0 {
                    worst = worst.max(diff / (mag * 1.192_092_9e-7 * (K as f64).sqrt() * 4.0));
                }
            }
        }
        report.case(&format!("matmul NVFP4 x NVFP4 (FP4 tensor cores), {n_tokens} tokens"),
            format!("max_abs {worst_abs:.3e}  error/bound {worst:.2}x  {q_over} activations past the rounding bound"),
            worst <= 1.0 && q_over == 0);
    }

    // The vectorized quantizer runs on 16-byte aligned rows and the scalar one
    // on anything else; one float off alignment puts the same rows through
    // the scalar kernel, and the two must agree to the bit. K past the
    // vectorized kernel's register cache (20480) covers its reload tail.
    for k in [512usize, 21504] {
        let n_tokens = 7;
        let mut rng = Rng::new(0xF4F4_1000 + k as u64);
        let g = rng.floats(n_tokens * k + 1);
        let u = rng.floats(n_tokens * k + 1);
        let d_g = DeviceBuffer::<f32>::from_slice(device, &g, stream)?;
        let d_u = DeviceBuffer::<f32>::from_slice(device, &u, stream)?;
        let bytes = ops::nvfp4_act_bytes(n_tokens, k);
        let outs: Vec<DeviceBuffer<u8>> =
            (0..4).map(|_| DeviceBuffer::<u8>::new(device, bytes)).collect::<std::result::Result<_, _>>()?;
        // Aligned, then the same values one float in (the buffers hold g[1..]
        // at offset 1, so feed the aligned kernel a host copy shifted down).
        let d_g1 = DeviceBuffer::<f32>::from_slice(device, &g[1..], stream)?;
        let d_u1 = DeviceBuffer::<f32>::from_slice(device, &u[1..], stream)?;
        ops::quantize_act_nvfp4(d_g1.as_ptr(), outs[0].as_mut_ptr(), n_tokens, k, stream)?;
        ops::quantize_act_nvfp4(d_g.offset_ptr(1), outs[1].as_mut_ptr(), n_tokens, k, stream)?;
        ops::quantize_glu_nvfp4(d_g1.as_ptr(), d_u1.as_ptr(), outs[2].as_mut_ptr(), n_tokens, k, stream)?;
        ops::quantize_glu_nvfp4(d_g.offset_ptr(1), d_u.offset_ptr(1), outs[3].as_mut_ptr(), n_tokens, k, stream)?;
        let o: Vec<Vec<u8>> = outs.iter().map(|b| b.to_vec(stream)).collect::<std::result::Result<_, _>>()?;
        let diff = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
        let (dp, dg) = (diff(&o[0], &o[1]), diff(&o[2], &o[3]));
        report.case(&format!("NVFP4 activation quantizer, vectorized = scalar, K {k}"),
            format!("{dp} bytes differ (plain), {dg} (SwiGLU)"),
            dp == 0 && dg == 0);
    }
    Ok(())
}

/// The fused gate/up/SwiGLU MMQ launch against the unfused one: gate and up
/// through matvec_q8 (itself checked above against the CPU), SwiGLU applied on
/// the CPU. Same integer products and scaling, so they agree to rounding.
fn test_mmq_glu(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const K: usize = 512;
    const N_ROWS: usize = 96; // one full 64-row gate/up tile and a partial one
    for n_tokens in [100usize, 300] {
        for &ty in TYPES {
            let kty = ops::KernelType(ty.id() as i32);
            if !ops::matvec_q8_takes(kty, n_tokens) {
                continue;
            }
            let layout = ty.layout().unwrap();
            let row_bytes = K / layout.elements as usize * layout.bytes as usize;
            let mut rng = Rng::new(0x61_1000 + ty.id() as u64 + n_tokens as u64);
            let mut gate = Vec::new();
            let mut up = Vec::new();
            for _ in 0..N_ROWS {
                gate.extend_from_slice(&random_blocks(&mut rng, ty, K / layout.elements as usize));
                up.extend_from_slice(&random_blocks(&mut rng, ty, K / layout.elements as usize));
            }
            let x = rng.floats(n_tokens * K);
            let d_g = DeviceBuffer::<u8>::from_slice(device, &gate, stream)?;
            let d_u = DeviceBuffer::<u8>::from_slice(device, &up, stream)?;
            let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
            let d_xq = DeviceBuffer::<u8>::new(device, n_tokens * K / 32 * 36)?;
            ops::quantize_act(d_x.as_ptr(), d_xq.as_mut_ptr(), n_tokens * K, stream)?;
            if !ops::mmq_glu_supported(kty, d_g.as_ptr(), d_u.as_ptr(), d_xq.as_ptr(), K, N_ROWS, row_bytes, n_tokens) {
                continue;
            }
            let d_yg = DeviceBuffer::<f32>::new(device, n_tokens * N_ROWS)?;
            let d_yu = DeviceBuffer::<f32>::new(device, n_tokens * N_ROWS)?;
            let d_y = DeviceBuffer::<f32>::new(device, n_tokens * N_ROWS)?;
            ops::matvec_q8(kty, d_g.as_ptr(), d_xq.as_ptr(), d_yg.as_mut_ptr(), K, N_ROWS, n_tokens, row_bytes, stream)?;
            ops::matvec_q8(kty, d_u.as_ptr(), d_xq.as_ptr(), d_yu.as_mut_ptr(), K, N_ROWS, n_tokens, row_bytes, stream)?;
            ops::matvec_q8_glu(kty, d_g.as_ptr(), d_u.as_ptr(), d_xq.as_ptr(), d_y.as_mut_ptr(), K, N_ROWS, n_tokens, row_bytes, stream)?;
            let (g, u, y) = (d_yg.to_vec(stream)?, d_yu.to_vec(stream)?, d_y.to_vec(stream)?);
            // The unfused reference may split K on a grid this small (the fused
            // launch never does), which sums the groups in another order; with
            // random weights the dot products cancel heavily, so the error is
            // measured against the scale of the products, not entry by entry.
            let scale = g.iter().zip(&u).map(|(a, b)| f64::from((a * b).abs())).fold(1.0, f64::max);
            let mut worst = 0f64;
            for i in 0..y.len() {
                let want = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
                worst = worst.max(f64::from((y[i] - want).abs()) / scale);
            }
            report.case(&format!("mmq gate/up/SwiGLU fused {ty}, {n_tokens} tokens"),
                format!("max error {worst:.2e} of max |gate*up|, against unfused"), worst <= 1e-5);
        }
    }
    Ok(())
}
/// The best 64 logits out of a look at the matrix's high bits must be those of
/// the whole product, to the bit, and every logit when all are asked for.
fn test_head_look(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::head_look::{self, Product, FLOOR, PARTS, RANKED, TOP};
    let ty = GgmlType::Q6_K;
    let kty = ops::KernelType(ty.id() as i32);
    for (k, rows) in [(2560usize, 40_000usize), (2048, 5_003), (256, 2_050), (4096, 1_027)] {
        let mut rng = Rng::new(0x4ead_0000 + k as u64);
        let mut w = random_blocks(&mut rng, ty, rows * k / 256);
        // Rows of very different lengths, as a vocabulary's.
        for row in w.chunks_exact_mut(k / 256 * 210) {
            let d = 0.001 * (1.0 + 7.0 * rng.unit().abs().powi(4));
            for block in row.chunks_exact_mut(210) {
                block[208..].copy_from_slice(&half::f16::from_f32(d * (1.0 + 0.2 * rng.unit())).to_le_bytes());
            }
        }
        let Some((hb, lb)) = head_look::row_bytes(k) else {
            report.case(&format!("Q6_K head in two parts, k {k}"), "the kernels refused the width".into(), false);
            continue;
        };
        let (mut hi, mut lo) = (vec![0u8; rows * hb], vec![0u8; rows * lb]);
        head_look::split_rows(&w, k, &mut hi, &mut lo);
        let d_w = DeviceBuffer::<u8>::from_slice(device, &w, stream)?;
        let (c_hi, c_lo) = (hi, lo);
        let (hi, lo) = (DeviceBuffer::<u8>::from_slice(device, &c_hi, stream)?, DeviceBuffer::<u8>::from_slice(device, &c_lo, stream)?);
        // The GPU's own split, of the first rows and then of some to other places.
        let (g_hi, g_lo) = (DeviceBuffer::<u8>::new(device, rows * hb)?, DeviceBuffer::<u8>::new(device, rows * lb)?);
        let parts = [g_hi.as_mut_ptr().cast(), g_lo.as_mut_ptr().cast()];
        head_look::split_first(d_w.as_ptr().cast(), k, rows, parts, stream)?;
        let wrong = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(p, q)| p != q).count();
        let first = wrong(&g_hi.to_vec(stream)?, &c_hi) + wrong(&g_lo.to_vec(stream)?, &c_lo);
        let pairs: Vec<(u32, u32)> = (0..ops::ROW_COPIES as u32).map(|j| (7 * j + 3, rows as u32 - 1 - 5 * j)).collect();
        head_look::split_listed(d_w.as_ptr().cast(), k, &pairs, parts, stream)?;
        let (mut m_hi, mut m_lo) = (c_hi.clone(), c_lo.clone());
        for &(to, from) in &pairs {
            let (to, from) = (to as usize, from as usize);
            m_hi[to * hb..][..hb].copy_from_slice(&c_hi[from * hb..][..hb]);
            m_lo[to * lb..][..lb].copy_from_slice(&c_lo[from * lb..][..lb]);
        }
        let listed = wrong(&g_hi.to_vec(stream)?, &m_hi) + wrong(&g_lo.to_vec(stream)?, &m_lo);
        report.case(&format!("Q6_K rows split into two parts by the GPU, k {k}, {rows} rows"),
            format!("{first} bytes of all rows and {listed} of listed ones differ"), first + listed == 0);
        for tokens in [1usize, 2, 3, 7, 8] {
            let d_x = DeviceBuffer::<f32>::from_slice(device, &rng.floats(tokens * k), stream)?;
            let d_xq = DeviceBuffer::<u8>::new(device, tokens * k / 32 * 36)?;
            ops::quantize_act(d_x.as_ptr(), d_xq.as_mut_ptr(), tokens * k, stream)?;
            let floats = |n: usize| DeviceBuffer::<f32>::new(device, n);
            let (whole, upper, out) = (floats(tokens * rows)?, floats(tokens * rows)?, floats(tokens * rows)?);
            let (top, want, first) = (floats(2 * tokens * TOP)?, floats(2 * tokens * TOP)?, floats(tokens * RANKED)?);
            let floor = floats(tokens * FLOOR)?;
            let scratch = floats(ops::topk_scratch(tokens, rows, TOP).expect("fits")
                .max(ops::topk_scratch(tokens * PARTS, rows / PARTS, TOP).expect("fits")))?;
            ops::matvec_q8(kty, d_w.as_ptr(), d_xq.as_ptr(), whole.as_mut_ptr(), k, rows, tokens, k / 256 * 210, stream)?;
            ops::topk_rows(whole.as_ptr(), tokens, rows, TOP, want.as_mut_ptr(), scratch.as_mut_ptr(), stream)?;
            let p = Product { hi: hi.as_ptr().cast(), lo: lo.as_ptr().cast(), xq: d_xq.as_ptr().cast(), k, rows, tokens };
            head_look::look(&p, out.as_mut_ptr(), upper.as_mut_ptr(), stream)?;
            // The parts need not reach the last rows.
            let about = floats(tokens * PARTS * (rows / PARTS))?;
            let part = rows / PARTS * PARTS;
            ops::copy_words(about.as_mut_ptr(), part, out.as_ptr(), rows, part, tokens, stream)?;
            ops::topk_rows(about.as_ptr(), tokens * PARTS, rows / PARTS, TOP, first.as_mut_ptr(), scratch.as_mut_ptr(), stream)?;
            head_look::exact(&p, Some((upper.as_ptr(), first.as_ptr(), floor.as_mut_ptr())), out.as_mut_ptr(), stream)?;
            let (all, bound, some) = (whole.to_vec(stream)?, upper.to_vec(stream)?, out.to_vec(stream)?);
            ops::topk_rows(out.as_ptr(), tokens, rows, TOP, top.as_mut_ptr(), scratch.as_mut_ptr(), stream)?;
            let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            let best = differ(&top.to_vec(stream)?, &want.to_vec(stream)?);
            let above = all.iter().zip(&bound).filter(|(l, b)| l > b).count();
            let read = some.iter().filter(|v| **v > f32::NEG_INFINITY).count();
            let wrong = some.iter().zip(&all).filter(|(s, a)| **s > f32::NEG_INFINITY && s.to_bits() != a.to_bits()).count();
            head_look::exact(&p, None, out.as_mut_ptr(), stream)?;
            let every = differ(&out.to_vec(stream)?, &all);
            report.case(&format!("Q6_K head in two parts, k {k}, {rows} rows, {tokens} tokens"),
                format!("{best} of the best differ, {above} above their bound, {wrong} of {read} logits and {every} of all wrong"),
                best + above + wrong + every == 0);
        }
    }
    Ok(())
}

/// Several Q6_K matrices against the same activations in one launch
/// (`matvec_q6k_group`): every matrix's rows must be the ones-by-one launches'
/// bit for bit, row counts that leave a block part empty included.
fn test_q6k_group(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    let ty = GgmlType::Q6_K;
    let kty = ops::KernelType(ty.id() as i32);
    let layout = ty.layout().unwrap();
    for (k, rows) in [(2048usize, vec![512usize, 4, 66, 2]), (8192, vec![256, 4]), (512, vec![96, 2048, 30])] {
        let row_bytes = k / layout.elements as usize * layout.bytes as usize;
        for n_tokens in [1usize, 3, 8] {
            let mut rng = Rng::new(0x6b_6000 + k as u64 + n_tokens as u64);
            let mut d_w = Vec::new();
            for &r in &rows {
                d_w.push(DeviceBuffer::<u8>::from_slice(device, &random_blocks(&mut rng, ty, r * k / layout.elements as usize), stream)?);
            }
            let x = rng.floats(n_tokens * k);
            let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
            let d_xq = DeviceBuffer::<u8>::new(device, n_tokens * k / 32 * 36)?;
            ops::quantize_act(d_x.as_ptr(), d_xq.as_mut_ptr(), n_tokens * k, stream)?;
            let ptrs: Vec<*const std::ffi::c_void> = d_w.iter().map(|b| b.as_ptr().cast()).collect();
            let name = format!("Q6_K grouped matvec, k {k}, rows {rows:?}, {n_tokens} tokens");
            if !ops::matvec_q6k_group_takes(&ptrs, &rows, d_xq.as_ptr().cast(), k, n_tokens, row_bytes) {
                report.case(&name, "the grouped launch refused aligned matrices".into(), false);
                continue;
            }
            let d_one: Vec<DeviceBuffer<f32>> =
                rows.iter().map(|&r| DeviceBuffer::<f32>::new(device, n_tokens * r)).collect::<std::result::Result<_, _>>()?;
            let d_all: Vec<DeviceBuffer<f32>> =
                rows.iter().map(|&r| DeviceBuffer::<f32>::new(device, n_tokens * r)).collect::<std::result::Result<_, _>>()?;
            for (i, &r) in rows.iter().enumerate() {
                ops::matvec_q8(kty, d_w[i].as_ptr(), d_xq.as_ptr(), d_one[i].as_mut_ptr(), k, r, n_tokens, row_bytes, stream)?;
            }
            let outs: Vec<*mut std::ffi::c_void> = d_all.iter().map(|b| b.as_mut_ptr().cast()).collect();
            ops::matvec_q6k_group(&ptrs, &outs, &rows, &vec![0; rows.len()], 0, d_xq.as_ptr().cast(), k, n_tokens, row_bytes,
                stream)?;
            let mut differ = 0usize;
            for i in 0..rows.len() {
                let (a, b) = (d_one[i].to_vec(stream)?, d_all[i].to_vec(stream)?);
                differ += a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            }
            report.case(&name, format!("{differ} values differ from one launch a matrix"), differ == 0);
            // Each token's results of all the matrices in one row.
            let width: usize = rows.iter().sum();
            let joined = DeviceBuffer::<f32>::new(device, n_tokens * width)?;
            let starts: Vec<usize> = rows.iter().scan(0, |at, &r| { *at += r; Some(*at - r) }).collect();
            ops::matvec_q6k_group(&ptrs, &starts.iter().map(|&at| joined.offset_ptr(at)).collect::<Vec<_>>(), &rows,
                &vec![0; rows.len()], width, d_xq.as_ptr().cast(), k, n_tokens, row_bytes, stream)?;
            let all = joined.to_vec(stream)?;
            let mut differ = 0usize;
            for (i, &r) in rows.iter().enumerate() {
                let one = d_one[i].to_vec(stream)?;
                differ += (0..n_tokens * r).filter(|j| one[*j].to_bits() != all[j / r * width + starts[i] + j % r].to_bits()).count();
            }
            report.case(&format!("{name}, joined"), format!("{differ} values differ from one launch a matrix"), differ == 0);
            // The first matrix as two that take turns in it, 16 rows at a time.
            const RUN: usize = 16;
            let half = rows[0] / 2;
            let parts: Vec<_> = (0..2).map(|i| d_w[0].offset_ptr(i * RUN * row_bytes) as *const std::ffi::c_void).collect();
            ops::matvec_q6k_group(&parts, &outs[..1].iter().copied().chain([d_all[0].offset_ptr(n_tokens * half)]).collect::<Vec<_>>(),
                &[half; 2], &[RUN; 2], 0, d_xq.as_ptr().cast(), k, n_tokens, row_bytes, stream)?;
            let (a, b) = (d_one[0].to_vec(stream)?, d_all[0].to_vec(stream)?);
            let differ = (0..n_tokens * rows[0]).filter(|i| {
                let (t, r) = (i / rows[0], i % rows[0]);
                let (part, at) = (r / RUN % 2, r / (2 * RUN) * RUN + r % RUN);
                a[*i].to_bits() != b[(part * n_tokens + t) * half + at].to_bits()
            }).count();
            report.case(&format!("Q6_K interleaved matrices, k {k}, {} rows, {n_tokens} tokens", rows[0]),
                format!("{differ} values differ from the whole matrix's"), differ == 0);
        }
    }
    Ok(())
}

/// Matrices of several types against the same activations in one launch
/// (`matvec_wide_group`): every matrix's rows must be those of a launch of its
/// own bit for bit, which test_matvec_q8 holds to the CPU's; also with the
/// first one as two that take turns in it.
fn test_wide_group(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    let types = [GgmlType::Q6_K, GgmlType::IQ4_XS, GgmlType::Q4_K, GgmlType::Q5_K];
    for (k, rows) in [(2560usize, [512usize, 66, 4, 130]), (8192, [64, 4, 34, 2]), (256, [96, 130, 2048, 30])] {
        for n in [2usize, 3, 8] {
            for first in 0..types.len() {
                let mut rng = Rng::new(0x3d_9000 + (k * 16 + n * 4 + first) as u64);
                let of = |i: usize| types[(first + i) % types.len()];
                let bytes = |i: usize| of(i).layout().map(|l| k / l.elements as usize * l.bytes as usize).unwrap();
                let x = DeviceBuffer::<f32>::from_slice(device, &rng.floats(n * k), stream)?;
                let xq = DeviceBuffer::<u8>::new(device, n * k / 32 * 36)?;
                ops::quantize_act(x.as_ptr(), xq.as_mut_ptr(), n * k, stream)?;
                let mut w = Vec::new();
                for (i, &r) in rows.iter().enumerate() {
                    let elems = of(i).layout().unwrap().elements as usize;
                    w.push(DeviceBuffer::<u8>::from_slice(device, &random_blocks(&mut rng, of(i), r * k / elems), stream)?);
                }
                let out = || rows.iter().map(|&r| DeviceBuffer::<f32>::new(device, n * r)).collect::<std::result::Result<Vec<_>, _>>();
                let (one, all) = (out()?, out()?);
                for i in 0..rows.len() {
                    ops::matvec_q8(ops::KernelType(of(i).id() as i32), w[i].as_ptr(), xq.as_ptr(), one[i].as_mut_ptr(), k,
                        rows[i], n, bytes(i), stream)?;
                }
                let mat = |i: usize, at: usize, y: *mut std::ffi::c_void, rows: usize, run: usize| ops::WideMat {
                    ty: ops::KernelType(of(i).id() as i32), w: w[i].offset_ptr(at * bytes(i)) as *const std::ffi::c_void,
                    y, rows, row_bytes: bytes(i), run };
                let name = format!("wide group from {}, k {k}, {n} tokens", of(0));
                let mats: Vec<_> = (0..rows.len()).map(|i| mat(i, 0, all[i].as_mut_ptr().cast(), rows[i], 0)).collect();
                if !ops::matvec_wide_group_takes(&mats, xq.as_ptr().cast(), k, n) {
                    let off = std::env::var_os("AIRUN_NO_K_WIDE").is_some();
                    report.case(&name, "one launch refused aligned matrices".into(), off);
                    continue;
                }
                ops::matvec_wide_group(&mats, xq.as_ptr().cast(), k, n, stream)?;
                let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                let mut wrong = 0;
                for i in 0..rows.len() {
                    wrong += differ(&one[i].to_vec(stream)?, &all[i].to_vec(stream)?);
                }
                const RUN: usize = 16;
                let half = rows[0] / 2;
                if half % RUN == 0 {
                    let halves = [mat(0, 0, all[0].as_mut_ptr().cast(), half, RUN), mat(1, 0, all[1].as_mut_ptr().cast(), rows[1], 0),
                        mat(0, RUN, all[0].offset_ptr(n * half), half, RUN)];
                    ops::matvec_wide_group(&halves, xq.as_ptr().cast(), k, n, stream)?;
                    let (a, b) = (one[0].to_vec(stream)?, all[0].to_vec(stream)?);
                    wrong += (0..n * rows[0]).filter(|i| {
                        let (t, r) = (i / rows[0], i % rows[0]);
                        a[*i].to_bits() != b[(r / RUN % 2 * n + t) * half + r / (2 * RUN) * RUN + r % RUN].to_bits()
                    }).count();
                }
                report.case(&name, format!("{wrong} values differ from one launch a matrix"), wrong == 0);
            }
        }
    }
    Ok(())
}

fn test_rmsnorm(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N: usize = 2048;
    const ROWS: usize = 5;
    const EPS: f32 = 1e-6;

    let mut rng = Rng::new(0xC3_3000);
    let x = rng.floats(ROWS * N);
    let w = rng.floats(N);

    let mut cpu = vec![0f32; ROWS * N];
    for r in 0..ROWS {
        let row = &x[r * N..(r + 1) * N];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / N as f32;
        let inv = 1.0 / (mean_sq + EPS).sqrt();
        for i in 0..N {
            cpu[r * N + i] = row[i] * inv * w[i];
        }
    }

    let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
    let d_w = DeviceBuffer::<f32>::from_slice(device, &w, stream)?;
    let d_o = DeviceBuffer::<f32>::new(device, ROWS * N)?;
    ops::rmsnorm(
        d_o.as_mut_ptr(),
        d_x.as_ptr(),
        d_w.as_ptr(),
        N,
        ROWS,
        EPS,
        stream,
    )?;
    let gpu = d_o.to_vec(stream)?;

    let (abs, rel) = compare(&cpu, &gpu);
    report.case(
        "rmsnorm",
        format!("max_abs {abs:.3e}  max_rel {rel:.3e}"),
        rel <= 1e-4,
    );
    Ok(())
}

fn test_layernorm(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N: usize = 1152;
    const ROWS: usize = 7;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0x1A_7000);
    let x: Vec<f32> = rng.floats(ROWS * N).iter().map(|v| v * 3.0 + 0.5).collect();
    let w = rng.floats(N);
    let b = rng.floats(N);
    let mut cpu = vec![0f32; ROWS * N];
    for r in 0..ROWS {
        let row = &x[r * N..(r + 1) * N];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / N as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / N as f64;
        let inv = 1.0 / (var + EPS as f64).sqrt();
        for i in 0..N {
            cpu[r * N + i] = ((row[i] as f64 - mean) * inv) as f32 * w[i] + b[i];
        }
    }
    let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
    let d_w = DeviceBuffer::<f32>::from_slice(device, &w, stream)?;
    let d_b = DeviceBuffer::<f32>::from_slice(device, &b, stream)?;
    let d_o = DeviceBuffer::<f32>::new(device, ROWS * N)?;
    airun_cuda::vision::layernorm(d_o.as_mut_ptr(), d_x.as_ptr(), d_w.as_ptr(), d_b.as_ptr(), ROWS, N, EPS, stream)?;
    let gpu = d_o.to_vec(stream)?;
    let (abs, rel) = compare(&cpu, &gpu);
    report.case("layernorm (bias)", format!("max_abs {abs:.3e}  max_rel {rel:.3e}"), abs <= 1e-4);
    Ok(())
}

/// The ViT's attention as the encoder runs it: fused QKV split with the 2D
/// rotary embedding, heads padded to 32, the causal kernel with every query
/// at the last position (= full attention), padding dropped. Against plain
/// full attention on the CPU.
fn test_vision_attention(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N: usize = 24;
    const H: usize = 2;
    const HD: usize = 8;
    const HDP: usize = 32;
    const BASE: f32 = 10_000.0;
    let mut rng = Rng::new(0x71_5100);
    let qkv = rng.floats(N * 3 * H * HD);
    let pos_y: Vec<i32> = (0..N as i32).map(|i| (i / 4) % 3).collect();
    let pos_x: Vec<i32> = (0..N as i32).map(|i| i % 5).collect();
    let w = H * HD;
    let rot = |v: &[f32], t: usize| -> Vec<f32> {
        let (half, quarter) = (HD / 2, HD / 4);
        let mut o = v.to_vec();
        for j in 0..half {
            let p = if j < quarter { pos_y[t] } else { pos_x[t] } as f32;
            let theta = p * BASE.powf(-2.0 * (j % quarter) as f32 / half as f32);
            let (sn, c) = theta.sin_cos();
            o[j] = v[j] * c - v[j + half] * sn;
            o[j + half] = v[j] * sn + v[j + half] * c;
        }
        o
    };
    let scale = 1.0 / (HD as f32).sqrt();
    let mut cpu = vec![0f32; N * w];
    for h in 0..H {
        let q: Vec<Vec<f32>> = (0..N).map(|t| rot(&qkv[t * 3 * w + h * HD..][..HD], t)).collect();
        let k: Vec<Vec<f32>> = (0..N).map(|t| rot(&qkv[t * 3 * w + w + h * HD..][..HD], t)).collect();
        // The cache is f16; round K and V the way the kernel stores them.
        let f16 = |v: f32| half::f16::from_f32(v).to_f32();
        let v: Vec<&[f32]> = (0..N).map(|t| &qkv[t * 3 * w + 2 * w + h * HD..][..HD]).collect();
        for t in 0..N {
            let s: Vec<f32> = (0..N).map(|j| q[t].iter().zip(&k[j]).map(|(a, b)| a * f16(*b)).sum::<f32>() * scale)
                .collect();
            let m = s.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f32 = e.iter().sum();
            for d in 0..HD {
                cpu[t * w + h * HD + d] = (0..N).map(|j| e[j] / z * f16(v[j][d])).sum();
            }
        }
    }
    let d_qkv = DeviceBuffer::<f32>::from_slice(device, &qkv, stream)?;
    let d_py = DeviceBuffer::<i32>::from_slice(device, &pos_y, stream)?;
    let d_px = DeviceBuffer::<i32>::from_slice(device, &pos_x, stream)?;
    let d_last = DeviceBuffer::<i32>::from_slice(device, &vec![N as i32 - 1; N], stream)?;
    let d_q = DeviceBuffer::<f32>::new(device, N * H * HDP)?;
    let d_k = DeviceBuffer::<u16>::new(device, N * H * HDP)?;
    let d_v = DeviceBuffer::<u16>::new(device, N * H * HDP)?;
    let d_a = DeviceBuffer::<f32>::new(device, N * H * HDP)?;
    let d_o = DeviceBuffer::<f32>::new(device, N * w)?;
    airun_cuda::vision::vision_qkv(d_q.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr(), d_qkv.as_ptr(),
        d_py.as_ptr(), d_px.as_ptr(), N, H, HD, HDP, BASE, stream)?;
    ops::attention(d_a.as_mut_ptr(), d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_last.as_ptr(), N, H, H, HDP, N,
        scale, 0, ops::KvType::F16, stream)?;
    airun_cuda::vision::vision_unpad(d_o.as_mut_ptr(), d_a.as_ptr(), N * H, HD, HDP, stream)?;
    let gpu = d_o.to_vec(stream)?;
    let (abs, rel) = compare(&cpu, &gpu);
    report.case("vision attention (2D rope, full)", format!("max_abs {abs:.3e}  max_rel {rel:.3e}"), abs <= 2e-3);
    Ok(())
}

/// The text model's RoPE with an image's (t, row, col) positions spread over
/// the pairs by the interleaved M-RoPE sections, and with the shift text
/// after an image runs at.
fn test_mrope(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N: usize = 6;
    const HEADS: usize = 2;
    const HD: usize = 64;
    let sections = [11, 11, 10];
    let mut rng = Rng::new(0x3D_0E00);
    let x = rng.floats(N * HEADS * HD);
    let mut rp = ops::RopeParams::plain(10_000_000.0, 1.0);
    rp.sections = sections;
    let mpos: Vec<i32> = [vec![40; N], (0..N as i32).map(|i| 40 + i / 3).collect(), (0..N as i32).map(|i| 40 + i % 3)
        .collect()].concat();
    let slots: Vec<i32> = (100..100 + N as i32).collect();
    let axis = |pair: usize| if pair % 3 == 1 && pair < 3 * sections[1] as usize { 1 }
        else if pair % 3 == 2 && pair < 3 * sections[2] as usize { 2 } else { 0 };
    let cpu = |pos: &dyn Fn(usize, usize) -> i32| -> Vec<f32> {
        let mut o = x.clone();
        for t in 0..N {
            for h in 0..HEADS {
                let b = (t * HEADS + h) * HD;
                for i in 0..HD / 2 {
                    let (c, s) = rp.cos_sin(i, HD, pos(t, i));
                    let (x0, x1) = (x[b + i], x[b + i + HD / 2]);
                    o[b + i] = x0 * c - x1 * s;
                    o[b + i + HD / 2] = x0 * s + x1 * c;
                }
            }
        }
        o
    };
    let d_pos = DeviceBuffer::<i32>::from_slice(device, &slots, stream)?;
    let d_m = DeviceBuffer::<i32>::from_slice(device, &mpos, stream)?;
    let d_shift = DeviceBuffer::<i32>::from_slice(device, &[37], stream)?;
    let run = |p: ops::RopeParams| -> Result<Vec<f32>> {
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        ops::rope(d_x.as_mut_ptr(), d_pos.as_ptr(), N, HEADS, HD, HD, p, false, stream)?;
        Ok(d_x.to_vec(stream)?)
    };
    let img = run(rp.positioned(d_shift.as_ptr() as u64, Some((d_m.as_ptr() as u64, N))))?;
    let want = cpu(&|t, i| mpos[axis(i) * N + t]);
    let (abs, rel) = compare(&want, &img);
    report.case("rope: image positions (M-RoPE)", format!("max_abs {abs:.3e}  max_rel {rel:.3e}"), abs <= 1e-4);
    let txt = run(rp.positioned(d_shift.as_ptr() as u64, None))?;
    let want = cpu(&|t, _| slots[t] - 37);
    let (abs, rel) = compare(&want, &txt);
    report.case("rope: text after an image (shift)", format!("max_abs {abs:.3e}  max_rel {rel:.3e}"), abs <= 1e-4);
    Ok(())
}

fn test_swiglu(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N: usize = 4096;
    let mut rng = Rng::new(0xD4_4000);
    let gate = rng.floats(N);
    let up = rng.floats(N);

    let cpu: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
        .collect();

    let mut d_g = DeviceBuffer::<f32>::from_slice(device, &gate, stream)?;
    let d_u = DeviceBuffer::<f32>::from_slice(device, &up, stream)?;
    ops::swiglu(d_g.as_mut_ptr(), d_u.as_ptr(), N, stream)?;
    let gpu = d_g.to_vec(stream)?;
    let _ = &mut d_g;

    let (abs, rel) = compare(&cpu, &gpu);
    // __expf is a fast-math intrinsic, so a few ulp of drift is expected.
    report.case(
        "swiglu",
        format!("max_abs {abs:.3e}  max_rel {rel:.3e}"),
        rel <= 1e-4,
    );
    Ok(())
}

fn test_rope(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N_HEADS: usize = 6;
    const HEAD_DIM: usize = 128;

    // (name, rope_dim, params, positions). The YaRN case is Qwen3.8-27B's
    // 1M-context file: 64 of 256 dims rotated, base 1e7, factor 4 over 262144.
    let cases = [
        ("rope (neox)", 128, ops::RopeParams::plain(1_000_000.0, 1.0), vec![3, 10, 17, 24]),
        ("rope (neox, linear x4)", 128, ops::RopeParams::plain(1_000_000.0, 0.25), vec![3, 900, 70_001, 262_143]),
        ("rope (yarn x4, partial 64)", 64, ops::RopeParams::yarn(1e7, 4.0, 64, 262_144, 32.0, 1.0, 1.0),
            vec![3, 1000, 300_007, 1_048_575]),
    ];
    for (name, rope_dim, p, positions) in cases {
        let n_tokens = positions.len();
        let mut rng = Rng::new(0xE5_5000);
        let x = rng.floats(n_tokens * N_HEADS * HEAD_DIM);

        // The angle in f64 from the formulas themselves (llama.cpp's rope_yarn),
        // not from RopeParams::cos_sin, so the kernel and its Rust mirror cannot
        // agree on a shared mistake. f32 rounds the angle to ~|theta| * eps, so
        // that is what each element is allowed to be off by, plus a floor.
        let mut cpu = x.clone();
        let mut allowed = vec![5e-5f32; x.len()];
        let half = rope_dim / 2;
        for (t, &pos) in positions.iter().enumerate() {
            for h in 0..N_HEADS {
                let base = (t * N_HEADS + h) * HEAD_DIM;
                for i in 0..half {
                    let inv_freq = (p.base as f64).powf(-2.0 * i as f64 / rope_dim as f64);
                    let extrap = pos as f64 * inv_freq;
                    let interp = p.freq_scale as f64 * extrap;
                    let (theta, m) = if p.ext_factor == 0.0 {
                        (interp, 1.0)
                    } else {
                        let y = (i as f64 - p.corr_lo as f64) / (p.corr_hi as f64 - p.corr_lo as f64).max(0.001);
                        let ramp = (1.0 - y.clamp(0.0, 1.0)) * p.ext_factor as f64;
                        (interp * (1.0 - ramp) + extrap * ramp, p.mscale as f64)
                    };
                    let (sin_t, cos_t) = theta.sin_cos();
                    let x0 = x[base + i] as f64;
                    let x1 = x[base + i + half] as f64;
                    cpu[base + i] = (m * (x0 * cos_t - x1 * sin_t)) as f32;
                    cpu[base + i + half] = (m * (x0 * sin_t + x1 * cos_t)) as f32;
                    let tol = 5e-5 + 8.0 * f32::EPSILON as f64 * theta.abs() * (x0.abs() + x1.abs()) * m;
                    allowed[base + i] = tol as f32;
                    allowed[base + i + half] = tol as f32;
                }
            }
        }

        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_p = DeviceBuffer::<i32>::from_slice(device, &positions, stream)?;
        ops::rope(d_x.as_mut_ptr(), d_p.as_ptr(), n_tokens, N_HEADS, HEAD_DIM, rope_dim, p, false, stream)?;
        let gpu = d_x.to_vec(stream)?;

        let (abs, rel) = compare(&cpu, &gpu);
        let over = cpu.iter().zip(&gpu).zip(&allowed).filter(|((c, g), a)| (*c - *g).abs() > **a).count();
        report.case(name, format!("max_abs {abs:.3e}  max_rel {rel:.3e}  {over} over the angle bound"), over == 0);
    }
    Ok(())
}

fn test_causal_conv1d(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const CHANNELS: usize = 256;
    const KERNEL: usize = 4;
    const N_TOKENS: usize = 12;

    let mut rng = Rng::new(0x11_0000);
    let x = rng.floats(N_TOKENS * CHANNELS);
    let w = rng.floats(CHANNELS * KERNEL);

    // CPU reference: each channel convolves with its own taps over the current
    // token and the previous three, with zeros before the sequence starts.
    let mut cpu = vec![0f32; N_TOKENS * CHANNELS];
    for c in 0..CHANNELS {
        for t in 0..N_TOKENS {
            let mut acc = 0f32;
            for i in 0..KERNEL {
                let src = t as isize - (KERNEL as isize - 1 - i as isize);
                let v = if src < 0 { 0.0 } else { x[src as usize * CHANNELS + c] };
                acc += w[c * KERNEL + i] * v;
            }
            cpu[t * CHANNELS + c] = acc / (1.0 + (-acc).exp());
        }
    }

    let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
    let d_w = DeviceBuffer::<f32>::from_slice(device, &w, stream)?;
    let d_state = DeviceBuffer::<f32>::zeroed(device, CHANNELS * (KERNEL - 1), stream)?;
    airun_cuda::hybrid::causal_conv1d(
        d_x.as_mut_ptr(),
        d_w.as_ptr(),
        d_state.as_mut_ptr(),
        N_TOKENS,
        CHANNELS,
        KERNEL,
        true,
        false,
        stream,
    )?;
    let gpu = d_x.to_vec(stream)?;

    let (abs, rel) = compare(&cpu, &gpu);
    report.case(
        "causal conv1d + silu",
        format!("max_abs {abs:.3e}  max_rel {rel:.3e}"),
        rel <= 1e-4,
    );

    // Feeding the same sequence one token at a time must give the same answer,
    // or decoding would diverge from prefill.
    let d_x2 = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
    let d_state2 = DeviceBuffer::<f32>::zeroed(device, CHANNELS * (KERNEL - 1), stream)?;
    for t in 0..N_TOKENS {
        airun_cuda::hybrid::causal_conv1d(
            d_x2.offset_ptr(t * CHANNELS),
            d_w.as_ptr(),
            d_state2.as_mut_ptr(),
            1,
            CHANNELS,
            KERNEL,
            true,
            false,
            stream,
        )?;
    }
    let stepwise = d_x2.to_vec(stream)?;
    let (sabs, _) = compare(&cpu, &stepwise);
    report.case(
        "conv1d streaming == batched",
        format!("max_abs {sabs:.3e}"),
        sabs <= 1e-5,
    );
    Ok(())
}

fn test_l2norm(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const ROWS: usize = 24;
    const DIM: usize = 128;

    let mut rng = Rng::new(0x12_0000);
    let x = rng.floats(ROWS * DIM);

    let mut cpu = x.clone();
    for r in 0..ROWS {
        let row = &mut cpu[r * DIM..(r + 1) * DIM];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
    airun_cuda::hybrid::l2norm(d_x.as_mut_ptr(), ROWS, DIM, 1e-6, stream)?;
    let gpu = d_x.to_vec(stream)?;

    let (abs, rel) = compare(&cpu, &gpu);
    report.case("l2norm", format!("max_abs {abs:.3e}  max_rel {rel:.3e}"), rel <= 1e-5);
    Ok(())
}

fn test_delta_gates(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N_TOKENS: usize = 7;
    const HEADS: usize = 32;

    let mut rng = Rng::new(0x13_0000);
    let a: Vec<f32> = (0..N_TOKENS * HEADS).map(|_| rng.unit() * 4.0).collect();
    let b: Vec<f32> = (0..N_TOKENS * HEADS).map(|_| rng.unit() * 4.0).collect();
    // The kernel receives the coefficient already in its negative form, which is
    // what the loader normalizes to. Real files hold values around -0.1.
    let a_neg: Vec<f32> = (0..HEADS).map(|_| -(0.005 + rng.unit().abs() * 0.15)).collect();
    let dt_bias: Vec<f32> = (0..HEADS).map(|_| rng.unit() * 2.0).collect();

    let softplus = |x: f32| if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
    let mut cpu_decay = vec![0f32; N_TOKENS * HEADS];
    let mut cpu_beta = vec![0f32; N_TOKENS * HEADS];
    for i in 0..N_TOKENS * HEADS {
        let h = i % HEADS;
        let g = a_neg[h] * softplus(a[i] + dt_bias[h]);
        cpu_decay[i] = g.exp();
        cpu_beta[i] = 1.0 / (1.0 + (-b[i]).exp());
    }

    let d_a = DeviceBuffer::<f32>::from_slice(device, &a, stream)?;
    let d_b = DeviceBuffer::<f32>::from_slice(device, &b, stream)?;
    let d_alog = DeviceBuffer::<f32>::from_slice(device, &a_neg, stream)?;
    let d_dt = DeviceBuffer::<f32>::from_slice(device, &dt_bias, stream)?;
    let d_decay = DeviceBuffer::<f32>::new(device, N_TOKENS * HEADS)?;
    let d_beta = DeviceBuffer::<f32>::new(device, N_TOKENS * HEADS)?;

    airun_cuda::hybrid::delta_gates(
        d_a.as_ptr(),
        d_b.as_ptr(),
        d_alog.as_ptr(),
        d_dt.as_ptr(),
        d_decay.as_mut_ptr(),
        d_beta.as_mut_ptr(),
        N_TOKENS,
        HEADS,
        stream,
    )?;

    let (dabs, drel) = compare(&cpu_decay, &d_decay.to_vec(stream)?);
    let (babs, brel) = compare(&cpu_beta, &d_beta.to_vec(stream)?);
    // Decay must stay in (0, 1] or the recurrent state would grow without bound.
    let decay_gpu = d_decay.to_vec(stream)?;
    let in_range = decay_gpu.iter().all(|&d| d > 0.0 && d <= 1.0);
    report.case(
        "delta gates (decay, beta)",
        format!("decay {dabs:.3e}/{drel:.3e}  beta {babs:.3e}/{brel:.3e}  decay in (0,1]: {in_range}"),
        drel <= 1e-4 && brel <= 1e-4 && in_range,
    );
    Ok(())
}

fn test_delta_head_broadcast(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    let mut q = vec![0.0f32; 64]; q[0] = 1.0; q[32] = 2.0;
    let mut k = vec![0.0f32; 64]; k[0] = 1.0; k[32] = 1.0;
    let q = DeviceBuffer::from_slice(device, &q, stream)?;
    let k = DeviceBuffer::from_slice(device, &k, stream)?;
    let v = DeviceBuffer::from_slice(device, &vec![1.0f32; 128], stream)?;
    let coeff = DeviceBuffer::from_slice(device, &[1.0f32; 4], stream)?;
    let state = DeviceBuffer::<f32>::zeroed(device, 4 * 32 * 32, stream)?;
    let out = DeviceBuffer::<f32>::new(device, 128)?;
    airun_cuda::hybrid::delta_rule(state.as_mut_ptr(), q.as_ptr(), k.as_ptr(), v.as_ptr(),
        coeff.as_ptr(), coeff.as_ptr(), out.as_mut_ptr(), 1, 2, 4, 32, 32, stream)?;
    let got = out.to_vec(stream)?;
    let expected = [1.0f32, 2.0, 1.0, 2.0];
    report.case("delta-net GGUF head broadcast [0,1,0,1]",
        format!("first values {:?}", [got[0], got[32], got[64], got[96]]),
        got.chunks(32).zip(expected).all(|(row, e)| row.iter().all(|&x| (x-e).abs() < 1e-6)));
    Ok(())
}

/// The batch convolution (out of place, parallel over tokens) against the
/// in-place one: same outputs and same history, bit for bit, including runs
/// shorter than the history.
fn test_conv_oop(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const CH: usize = 300;
    const KER: usize = 4;
    let mut rng = Rng::new(0xC0_0E00);
    let w = rng.floats(CH * KER);
    let hist = rng.floats(CH * (KER - 1));
    let d_w = DeviceBuffer::<f32>::from_slice(device, &w, stream)?;
    let mut bad = 0usize;
    for n in [1usize, 2, 3, 9, 37] {
        let x = rng.floats(n * CH);
        let (xa, ha) = (DeviceBuffer::from_slice(device, &x, stream)?, DeviceBuffer::from_slice(device, &hist, stream)?);
        airun_cuda::hybrid::causal_conv1d(xa.as_mut_ptr(), d_w.as_ptr(), ha.as_mut_ptr(), n, CH, KER, true, false, stream)?;
        let (xb, hb) = (DeviceBuffer::from_slice(device, &x, stream)?, DeviceBuffer::from_slice(device, &hist, stream)?);
        let out = DeviceBuffer::<f32>::new(device, n * CH)?;
        airun_cuda::hybrid::causal_conv1d_oop(xb.as_ptr(), out.as_mut_ptr(), d_w.as_ptr(), hb.as_mut_ptr(), n, CH,
            KER, true, false, true, stream)?;
        let (a, b) = (xa.to_vec(stream)?, out.to_vec(stream)?);
        bad += a.iter().zip(&b).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        bad += ha.to_vec(stream)?.iter().zip(&hb.to_vec(stream)?).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
    }
    report.case("causal conv1d, batch (out of place) vs in place", format!("{bad} values differ"), bad == 0);
    Ok(())
}

/// Speculative decoding's undo for delta-net layers (see airun-core spec.rs):
/// a verify over n tokens with keep_state off must leave state and conv
/// history untouched, and pushing the first m tokens afterwards must reach
/// the state, history and outputs of running only those m -- bit for bit,
/// since an accepted draft is meant to be indistinguishable from plain decode.
/// Head width 128 takes the register kernel the Qwen hybrids use.
/// A hyper-connection mix of a few tokens (hc::mix) against the launches it
/// stands for: the combine before it, the fused norm, the two Q8_0 products
/// with the scale between them, the gated mean and the quantized result.
fn test_hc_mix(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::hc;
    const HC: usize = 4;
    const EPS: f32 = 1e-6;
    let null = std::ptr::null_mut::<std::ffi::c_void>();
    let q8_0 = ops::KernelType(8);
    let mut rng = Rng::new(0x317_C0DE);
    for (d, rank, n, inject, more) in [(2560usize, 320usize, 4usize, true, 2usize), (2560, 320, 1, true, 0),
        (2560, 320, 3, false, 1), (2048, 256, 2, true, 3), (2048, 320, 7, true, 1), (2560, 256, 8, false, 0)] {
        let blocks = |rng: &mut Rng, rows: usize, k: usize| -> Vec<u8> {
            (0..rows * k / 32).flat_map(|_| {
                let scale = half::f16::from_f32(1e-4 * (1.0 + rng.unit().abs())).to_le_bytes();
                let codes = rng.floats(32).into_iter().map(|v| (v.clamp(-1.0, 1.0) * 127.0) as i8 as u8).collect::<Vec<_>>();
                scale.into_iter().chain(codes)
            }).collect()
        };
        let up = |v: &[f32]| DeviceBuffer::<f32>::from_slice(device, v, stream);
        let down = DeviceBuffer::<u8>::from_slice(device, &blocks(&mut rng, rank, HC * d), stream)?;
        let upw = DeviceBuffer::<u8>::from_slice(device, &blocks(&mut rng, HC * d, rank), stream)?;
        let inj: Vec<u16> = rng.floats(HC * HC * d).iter().map(|v| ((v * 0.01).to_bits() >> 16) as u16).collect();
        let inj = DeviceBuffer::<u16>::from_slice(device, &inj, stream)?;
        let gamma = up(&rng.floats(HC * d))?;
        let x0 = rng.floats(n * HC * d);
        let was = up(&rng.floats(n * HC * HC))?;
        let b = up(&rng.floats(n * d))?;
        let extra = (0..more).map(|_| up(&rng.floats(n * d))).collect::<Result<Vec<_>, _>>()?;
        let more = [0, 1, 2].map(|i| extra.get(i).map_or(null.cast_const(), |e| e.as_ptr()));
        if !hc::mix_takes(d, rank, n, [gamma.as_ptr(), inj.as_ptr()]) {
            bail!("the hyper-connection mix refused {n} tokens of {HC} streams of {d}");
        }
        let run = |fused: bool| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<u8>, Vec<u8>)> {
            let x = up(&x0)?;
            let new = |len: usize| DeviceBuffer::<f32>::zeroed(device, len, stream);
            let (xn, lo, gate, out, parts) = (new(n * HC * d)?, new(n * rank)?, new(n * HC * d)?, new(n * d)?, new(n * HC * HC)?);
            let q8 = DeviceBuffer::<u8>::zeroed(device, n * HC * d / 32 * 36, stream)?;
            let (to, from) = if inject { (parts.as_mut_ptr(), inj.as_ptr()) } else { (null, null.cast_const()) };
            if fused {
                hc::mix(&hc::Mix { x: x.as_mut_ptr(), b: b.as_ptr(), more, was: was.as_ptr(), parts: to, xn: xn.as_mut_ptr(),
                    lo: lo.as_mut_ptr(), q8: q8.as_mut_ptr().cast(), out: out.as_mut_ptr(), gamma: gamma.as_ptr(),
                    inject: inj.as_ptr(), down: down.as_ptr().cast(), up: upw.as_ptr().cast() }, d, rank, n, EPS, stream)?;
            } else {
                hc::hc_post_parts(x.as_mut_ptr(), b.as_ptr(), was.as_ptr(), n, HC, d, more, stream)?;
                hc::rmsnorm_grouped_fused(xn.as_mut_ptr(), q8.as_mut_ptr().cast(), to, x.as_ptr(), gamma.as_ptr(), from,
                    d, n * HC, HC, EPS, stream)?;
                ops::matvec_q8(q8_0, down.as_ptr(), q8.as_ptr(), lo.as_mut_ptr(), HC * d, rank, n, HC * d / 32 * 34, stream)?;
                hc::silu_scale_q8(lo.as_mut_ptr(), q8.as_mut_ptr().cast(), n * rank, 1.0 / HC as f32, stream)?;
                ops::matvec_q8(q8_0, upw.as_ptr(), q8.as_ptr(), gate.as_mut_ptr(), rank, HC * d, n, rank / 32 * 34, stream)?;
                hc::hc_pre(out.as_mut_ptr(), xn.as_ptr(), gate.as_ptr(), n, HC, d, stream)?;
            }
            // Its blocks are those of its own output.
            let own = DeviceBuffer::<u8>::zeroed(device, n * d / 32 * 36, stream)?;
            ops::quantize_act(out.as_ptr(), own.as_mut_ptr(), n * d, stream)?;
            let mut left = q8.to_vec(stream)?;
            left.truncate(n * d / 32 * 36);
            Ok((x.to_vec(stream)?, parts.to_vec(stream)?, out.to_vec(stream)?, left, own.to_vec(stream)?))
        };
        let (want, got) = (run(false)?, run(true)?);
        let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        let (same_x, same_parts, same_q8) = (bits(&want.0, &got.0), bits(&want.1, &got.1), got.3 == got.4);
        let top = want.2.iter().fold(0f32, |m, v| m.max(v.abs()));
        let off = want.2.iter().zip(&got.2).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / top;
        report.case(&format!("hc mix in three launches, {n} tokens x {HC} streams of {d}, rank {rank}"),
            format!("streams bit-equal {same_x}, inject parts {same_parts}, q8 {same_q8}, mix off by {off:.1e} of its largest"),
            same_x && same_parts && same_q8 && off < 1e-6);
    }
    Ok(())
}

/// The gated delta rule of a verify in one launch (hybrid::delta_verify)
/// against its inputs' and its own, and the norm, gate and quantization after
/// it against theirs.
fn test_delta_verify(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::hybrid;
    const H: usize = 128;
    let mut rng = Rng::new(0xDE17A);
    for (n, nk, nv) in [(4usize, 16usize, 48usize), (3, 16, 48), (2, 2, 4), (1, 4, 4), (8, 4, 12)] {
        let ch = (2 * nk + nv) * H;
        let up = |v: Vec<f32>| DeviceBuffer::<f32>::from_slice(device, &v, stream);
        let state = up(rng.floats(nv * H * H).iter().map(|v| v * 0.05).collect())?;
        let (x, w, hist) = (up(rng.floats(n * ch))?, up(rng.floats(ch * 4))?, up(rng.floats(ch * 3))?);
        let decay = up((0..n * nv).map(|_| 0.8 + 0.19 * rng.unit().abs()).collect())?;
        let beta = up((0..n * nv).map(|_| rng.unit().abs()).collect())?;
        let (norm, gate) = (up(rng.floats(H))?, up(rng.floats(n * nv * H))?);
        let at = [0, nk * H, 2 * nk * H];
        if !hybrid::delta_verify_takes(n, nk, nv, H, H, 4) {
            bail!("the verify's delta rule refused {n} tokens of {nv} heads");
        }
        let run = |fused: bool| -> Result<([Vec<f32>; 4], Vec<f32>, Vec<u8>)> {
            let new = |len: usize| DeviceBuffer::<f32>::zeroed(device, len, stream);
            let (q, k, v, out) = (new(n * nk * H)?, new(n * nk * H)?, new(n * nv * H)?, new(n * nv * H)?);
            let q_scale = 1.0 / (H as f32).sqrt();
            if fused {
                hybrid::delta_verify(state.as_ptr(), x.as_ptr(), w.as_ptr(), hist.as_ptr(), [decay.as_ptr(), beta.as_ptr()],
                    [&q, &k, &v].map(|b| b.as_mut_ptr()), out.as_mut_ptr(), None, at, n, nk, nv, 1e-6, q_scale, stream)?;
            } else {
                hybrid::delta_inputs(x.as_ptr(), w.as_ptr(), hist.as_ptr(), q.as_mut_ptr(), k.as_mut_ptr(), v.as_mut_ptr(), at,
                    n, nk, nv, H, 4, 1e-6, q_scale, stream)?;
                hybrid::delta_rule_ex(state.as_mut_ptr(), q.as_ptr(), k.as_ptr(), v.as_ptr(), decay.as_ptr(), beta.as_ptr(),
                    out.as_mut_ptr(), n, nk, nv, H, H, false, stream)?;
            }
            // The norm on the same rows either way.
            let rows = up(rng_rows(n * nv * H))?;
            let q8 = DeviceBuffer::<u8>::zeroed(device, n * nv * H / 32 * 36, stream)?;
            if fused {
                hybrid::rmsnorm_gated_q8(rows.as_mut_ptr(), q8.as_mut_ptr().cast(), norm.as_ptr(), gate.as_ptr(), H, n * nv,
                    1e-6, true, stream)?;
            } else {
                hybrid::rmsnorm_gated(rows.as_mut_ptr(), norm.as_ptr(), gate.as_ptr(), H, n * nv, 1e-6, false, true, stream)?;
                ops::quantize_act(rows.as_ptr(), q8.as_mut_ptr(), n * nv * H, stream)?;
            }
            Ok(([q.to_vec(stream)?, k.to_vec(stream)?, v.to_vec(stream)?, out.to_vec(stream)?], rows.to_vec(stream)?,
                q8.to_vec(stream)?))
        };
        let (want, got) = (run(false)?, run(true)?);
        let off = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs()))
            / a.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
        let worst = want.0.iter().zip(&got.0).map(|(a, b)| off(a, b)).fold(0f32, f32::max);
        let (norm_off, same_q8) = (off(&want.1, &got.1), want.2.iter().zip(&got.2).filter(|(a, b)| a != b).count());
        report.case(&format!("delta rule of a verify in one launch, {n} tokens, {nv} heads"),
            format!("off by {worst:.1e} of the largest; norm and gate {norm_off:.1e}, {same_q8} q8 bytes"),
            worst < 1e-5 && norm_off < 1e-6 && same_q8 * 1000 <= want.2.len());
    }
    Ok(())
}

/// Verifies whose accepted tokens' updates wait outside the states
/// (hybrid::delta_accept, delta_settle) against ones that write them at once:
/// the outputs of every verify, and the states and histories in the end.
fn test_delta_late(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::hybrid::{self, DeltaLate, DeltaLayer};
    const H: usize = 128;
    const LAYERS: usize = 3;
    let (most, room) = hybrid::delta_late();
    let mut rng = Rng::new(0x1A7E);
    for (nk, nv) in [(16usize, 48usize), (2, 4)] {
        let ch = (2 * nk + nv) * H;
        let (at, q_scale) = ([0, nk * H, 2 * nk * H], 1.0 / (H as f32).sqrt());
        let up = |v: Vec<f32>| DeviceBuffer::<f32>::from_slice(device, &v, stream);
        let new = |len: usize| DeviceBuffer::<f32>::zeroed(device, len, stream);
        let w = up(rng.floats(ch * 4))?;
        // [reference, late] of every layer's state and history.
        let mut layers = Vec::new();
        for _ in 0..LAYERS {
            let (s, h) = (rng.floats(nv * H * H).iter().map(|v| v * 0.05).collect::<Vec<_>>(), rng.floats(ch * 3));
            layers.push(([up(s.clone())?, up(s)?], [up(h.clone())?, up(h)?], new(8 * ch)?));
        }
        let held = DeviceBuffer::<u32>::zeroed(device, 1, stream)?;
        let ring = (new(LAYERS * room * nk * H)?, new(LAYERS * room * nv * H)?, new(LAYERS * room * nv)?);
        let late = |l: usize| DeltaLate { held: held.as_ptr(), k: ring.0.offset_ptr(l * room * nk * H),
            delta: ring.1.offset_ptr(l * room * nv * H), decay: ring.2.offset_ptr(l * room * nv) };
        let table: Vec<DeltaLayer> = layers.iter().enumerate().map(|(l, (s, h, raw))| DeltaLayer {
            state: s[1].as_mut_ptr(), hist: h[1].as_mut_ptr(), raw: raw.as_ptr(), late: late(l) }).collect();
        let table = DeviceBuffer::from_slice(device, &table, stream)?;
        let (q, k, v) = (new(8 * nk * H)?, new(8 * nk * H)?, new(8 * nv * H)?);
        let (mut waiting, mut settled, mut worst) = (0usize, 0usize, 0f32);
        let off = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs()))
            / a.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
        for (n, m) in [(3usize, 2usize), (4, 4), (2, 1), (7, 5), (3, 3), (8, 8), (2, 2), (1, 1), (5, 1), (8, 8), (4, 2), (3, 1)] {
            for (l, (s, h, raw)) in layers.iter().enumerate() {
                raw.copy_from_host_at(0, &rng.floats(n * ch), stream)?;
                let decay = up((0..n * nv).map(|_| 0.8 + 0.19 * rng.unit().abs()).collect())?;
                let beta = up((0..n * nv).map(|_| rng.unit().abs()).collect())?;
                let out = [new(n * nv * H)?, new(n * nv * H)?];
                for (i, o) in out.iter().enumerate() {
                    hybrid::delta_verify(s[i].as_ptr(), raw.as_ptr(), w.as_ptr(), h[i].as_ptr(), [decay.as_ptr(), beta.as_ptr()],
                        [&q, &k, &v].map(|b| b.as_mut_ptr()), o.as_mut_ptr(), Some(&late(l)).filter(|_| i == 1), at, n, nk, nv,
                        1e-6, q_scale, stream)?;
                }
                let spare = new(m * nv * H)?;
                hybrid::conv_state_push(raw.as_ptr(), h[0].as_mut_ptr(), m, ch, 4, stream)?;
                // The first verify left its q, k and v.
                hybrid::delta_rule_ex(s[0].as_mut_ptr(), q.as_ptr(), k.as_ptr(), v.as_ptr(), decay.as_ptr(), beta.as_ptr(),
                    spare.as_mut_ptr(), m, nk, nv, H, H, true, stream)?;
                worst = worst.max(off(&out[0].to_vec(stream)?, &out[1].to_vec(stream)?));
            }
            hybrid::delta_accept(&table, held.as_mut_ptr(), m, ch, stream)?;
            waiting += m;
            if waiting > most {
                hybrid::delta_settle(&table, held.as_mut_ptr(), nk, nv, stream)?;
                waiting = 0;
                settled += 1;
            }
        }
        let count = held.to_vec(stream)?[0] as usize;
        hybrid::delta_settle(&table, held.as_mut_ptr(), nk, nv, stream)?;
        let (mut states, mut hists) = (0f32, 0f32);
        for (s, h, _) in &layers {
            states = states.max(off(&s[0].to_vec(stream)?, &s[1].to_vec(stream)?));
            hists = hists.max(off(&h[0].to_vec(stream)?, &h[1].to_vec(stream)?));
        }
        report.case(&format!("delta-net states that take their updates late, {nv} heads"),
            format!("outputs off by {worst:.1e} of the largest, states {states:.1e}, histories {hists:.1e}; {settled} settled, \
                {count} left"),
            worst < 1e-5 && states < 1e-5 && hists == 0.0 && settled >= 1 && count == waiting && held.to_vec(stream)?[0] == 0);
    }
    Ok(())
}

/// The same rows at every call.
fn rng_rows(len: usize) -> Vec<f32> {
    Rng::new(0x0_40A5).floats(len)
}

fn test_delta_defer(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N: usize = 4;
    const M: usize = 2;
    const NK: usize = 2;
    const NV: usize = 4;
    const DK: usize = 128;
    const DV: usize = 128;
    const CH: usize = 96;
    const KER: usize = 4;
    let mut rng = Rng::new(0x5BEC_0001);
    let q = rng.floats(N * NK * DK);
    let k = rng.floats(N * NK * DK);
    let v = rng.floats(N * NV * DV);
    let decay: Vec<f32> = (0..N * NV).map(|_| 0.5 + rng.unit().abs() * 0.49).collect();
    let beta: Vec<f32> = (0..N * NV).map(|_| rng.unit().abs().max(0.01)).collect();
    let state0: Vec<f32> = rng.floats(NV * DK * DV).iter().map(|x| x * 0.1).collect();
    let raw = rng.floats(N * CH);
    let w = rng.floats(CH * KER);
    let hist0 = rng.floats(CH * (KER - 1));

    let up = |x: &[f32]| DeviceBuffer::<f32>::from_slice(device, x, stream);
    let (d_q, d_k, d_v, d_dec, d_beta) = (up(&q)?, up(&k)?, up(&v)?, up(&decay)?, up(&beta)?);
    let d_w = up(&w)?;
    let delta = |state: &DeviceBuffer<f32>, out: &DeviceBuffer<f32>, n: usize, keep: bool| {
        airun_cuda::hybrid::delta_rule_ex(state.as_mut_ptr(), d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(),
            d_dec.as_ptr(), d_beta.as_ptr(), out.as_mut_ptr(), n, NK, NV, DK, DV, keep, stream)
    };
    let conv = |x: &DeviceBuffer<f32>, hist: &DeviceBuffer<f32>, n: usize, keep: bool| {
        airun_cuda::hybrid::causal_conv1d_ex(x.as_mut_ptr(), d_w.as_ptr(), hist.as_mut_ptr(), n, CH, KER,
            true, false, keep, stream)
    };

    // Reference: only the first M tokens, state kept.
    let (s_ref, o_ref) = (up(&state0)?, DeviceBuffer::<f32>::new(device, N * NV * DV)?);
    delta(&s_ref, &o_ref, M, true)?;
    let (x_ref, h_ref) = (up(&raw)?, up(&hist0)?);
    conv(&x_ref, &h_ref, M, true)?;

    // Verify over N without keeping, then commit M.
    let (s, o) = (up(&state0)?, DeviceBuffer::<f32>::new(device, N * NV * DV)?);
    delta(&s, &o, N, false)?;
    let untouched = s.to_vec(stream)? == state0;
    let (x, h) = (up(&raw)?, up(&hist0)?);
    conv(&x, &h, N, false)?;
    let hist_untouched = h.to_vec(stream)? == hist0;
    let same_out = o.to_vec(stream)?[..M * NV * DV] == o_ref.to_vec(stream)?[..M * NV * DV]
        && x.to_vec(stream)?[..M * CH] == x_ref.to_vec(stream)?[..M * CH];
    let scratch = DeviceBuffer::<f32>::new(device, N * NV * DV)?;
    delta(&s, &scratch, M, true)?;
    // The commit advances the history from the raw rows without convolving
    // (spec::commit_device).
    let x2 = up(&raw)?;
    airun_cuda::hybrid::conv_state_push(x2.as_ptr(), h.as_mut_ptr(), M, CH, KER, stream)?;
    let same_state = s.to_vec(stream)? == s_ref.to_vec(stream)? && h.to_vec(stream)? == h_ref.to_vec(stream)?;

    report.case("delta rule + conv: verify leaves state, commit replays it",
        format!("state untouched {untouched}, history untouched {hist_untouched}, outputs equal {same_out},                  committed state equal {same_state}"),
        untouched && hist_untouched && same_out && same_state);

    // The pushed history against the in-place convolution's, for fewer rows
    // than the history holds (part of the old one stays) and for more.
    let mut pushed_equal = true;
    for m in 1..=N {
        let (xa, ha) = (up(&raw)?, up(&hist0)?);
        conv(&xa, &ha, m, true)?;
        let (xb, hb) = (up(&raw)?, up(&hist0)?);
        airun_cuda::hybrid::conv_state_push(xb.as_ptr(), hb.as_mut_ptr(), m, CH, KER, stream)?;
        pushed_equal &= ha.to_vec(stream)? == hb.to_vec(stream)?;
    }
    report.case("conv history push equals the in-place convolution's, 1-4 rows",
        format!("bit-equal {pushed_equal}"), pushed_equal);
    Ok(())
}

/// matvec with 1..8 tokens, as a --parallel step or an MTP verify feeds it:
/// BF16/F16 matrices of 512+ rows go to matvec_half_kernel, narrow ones to
/// matvec_half_tallk_kernel (one block per row and token), F32 ones of more
/// than four rows with 2..8 tokens to matvec_f32_narrow_kernel, other types to
/// matvec_tallk_kernel. Matrices of up to four rows (Qwen4's hyper-connection
/// inject, 4 x 8192) take the tall-K kernels up to 16 tokens and
/// matvec_few_rows_kernel past them (20 here); quantized ones of 512+ rows of
/// at most 512 values go to matvec_short_kernel for one token. Against the
/// f64 CPU product, held to f32 accumulation error.
fn test_matvec_few_tokens(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    // K 320 and 192: one token goes to matvec_half_shortk_kernel (rows of
    // fewer than 512 values, not a multiple of 256). F32 256 x 2048 is a MoE
    // router.
    for (ty, n_rows, k) in [(GgmlType::BF16, 600usize, 512usize), (GgmlType::F16, 600, 512), (GgmlType::BF16, 320, 512),
                            (GgmlType::F16, 48, 512), (GgmlType::F32, 48, 512), (GgmlType::F32, 256, 2048),
                            (GgmlType::Q8_0, 48, 512), (GgmlType::BF16, 1030, 320), (GgmlType::F16, 700, 192),
                            (GgmlType::BF16, 4, 8192), (GgmlType::F32, 1, 2048), (GgmlType::Q8_0, 3, 1024),
                            (GgmlType::Q8_0, 1000, 256), (GgmlType::Q8_0, 530, 384), (GgmlType::Q4_K, 600, 512)] {
        #[allow(non_snake_case)]
        let K = k;
        let layout = ty.layout().unwrap();
        let blocks_per_row = K / layout.elements as usize;
        let row_bytes = blocks_per_row * layout.bytes as usize;
        let mut rng = Rng::new(0xFE_7000 + ty.id() as u64);
        let mut packed = Vec::with_capacity(n_rows * row_bytes);
        for _ in 0..n_rows {
            packed.extend_from_slice(&random_blocks(&mut rng, ty, blocks_per_row));
        }
        let mut rows = vec![0f32; n_rows * K];
        for r in 0..n_rows {
            dequant::dequantize(ty, &packed[r * row_bytes..(r + 1) * row_bytes], K, &mut rows[r * K..(r + 1) * K])?;
        }
        let d_w = DeviceBuffer::<u8>::from_slice(device, &packed, stream)?;
        let mut worst = 0f64;
        for n_tok in [1usize, 2, 3, 4, 5, 8, 20].into_iter().filter(|&t| t <= 8 || n_rows <= 4) {
            let x = rng.floats(n_tok * K);
            let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
            let d_y = DeviceBuffer::<f32>::new(device, n_tok * n_rows)?;
            ops::matvec(ops::KernelType(ty.id() as i32), d_w.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(),
                K, n_rows, n_tok, row_bytes, stream)?;
            let gpu = d_y.to_vec(stream)?;
            for t in 0..n_tok {
                for r in 0..n_rows {
                    let (mut acc, mut mag) = (0f64, 0f64);
                    for i in 0..K {
                        let term = f64::from(rows[r * K + i]) * f64::from(x[t * K + i]);
                        acc += term;
                        mag += term.abs();
                    }
                    // f32 accumulation over K terms.
                    let allowed = mag * K as f64 * f64::from(f32::EPSILON) + 1e-30;
                    worst = worst.max((f64::from(gpu[t * n_rows + r]) - acc).abs() / allowed);
                }
            }
        }
        report.case(&format!("matvec 1..8 tokens {ty} ({n_rows} rows of {K})"),
            format!("error/bound {worst:.3}x"), worst <= 1.0);
    }
    Ok(())
}

/// Gate, up and SwiGLU of BF16/F16 rows in one launch against 1..8 tokens
/// (a shared expert's decode and verify), checked against f64 on the CPU.
/// 512 x 2048 is Qwen4-35B-A3B's shared expert; 33 rows leave a block with
/// one row, K 768 leaves warps without a second step.
fn test_half_glu(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    for (ty, n_rows, k) in [(GgmlType::BF16, 512usize, 2048usize), (GgmlType::F16, 512, 2048),
                            (GgmlType::BF16, 33, 768), (GgmlType::F16, 33, 256)] {
        #[allow(non_snake_case)]
        let K = k;
        let kty = ops::KernelType(ty.id() as i32);
        let layout = ty.layout().unwrap();
        let blocks_per_row = K / layout.elements as usize;
        let row_bytes = blocks_per_row * layout.bytes as usize;
        let mut rng = Rng::new(0x6A_1000 + ty.id() as u64 + n_rows as u64);
        let (mut gate, mut up) = (Vec::new(), Vec::new());
        for _ in 0..n_rows {
            gate.extend_from_slice(&random_blocks(&mut rng, ty, blocks_per_row));
            up.extend_from_slice(&random_blocks(&mut rng, ty, blocks_per_row));
        }
        let (mut wg, mut wu) = (vec![0f32; n_rows * K], vec![0f32; n_rows * K]);
        for r in 0..n_rows {
            dequant::dequantize(ty, &gate[r * row_bytes..(r + 1) * row_bytes], K, &mut wg[r * K..(r + 1) * K])?;
            dequant::dequantize(ty, &up[r * row_bytes..(r + 1) * row_bytes], K, &mut wu[r * K..(r + 1) * K])?;
        }
        let d_g = DeviceBuffer::<u8>::from_slice(device, &gate, stream)?;
        let d_u = DeviceBuffer::<u8>::from_slice(device, &up, stream)?;
        let mut worst = 0f64;
        for n_tok in 1..=8usize {
            let x = rng.floats(n_tok * K);
            let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
            let d_y = DeviceBuffer::<f32>::new(device, n_tok * n_rows)?;
            if !ops::half_glu_takes(kty, d_g.as_ptr(), d_u.as_ptr(), d_x.as_ptr(), K, row_bytes, n_tok) {
                report.case(&format!("half GLU {ty} ({n_rows} rows of {K})"),
                    "the fused kernel refused the shapes".to_string(), false);
                return Ok(());
            }
            ops::matvec_half_glu(kty, d_g.as_ptr(), d_u.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(),
                K, n_rows, n_tok, row_bytes, None, stream)?;
            let gpu = d_y.to_vec(stream)?;
            for t in 0..n_tok {
                for r in 0..n_rows {
                    let (mut g, mut u, mut mg, mut mu) = (0f64, 0f64, 0f64, 0f64);
                    for i in 0..K {
                        let xi = f64::from(x[t * K + i]);
                        let (a, b) = (f64::from(wg[r * K + i]) * xi, f64::from(wu[r * K + i]) * xi);
                        g += a;
                        u += b;
                        mg += a.abs();
                        mu += b.abs();
                    }
                    let silu = g / (1.0 + (-g).exp());
                    let want = silu * u;
                    // f32 accumulation over K terms in each dot product, carried
                    // through silu (slope at most 1.1) and the product, plus
                    // __expf's few ulps.
                    let eps = f64::from(f32::EPSILON);
                    let (eg, eu) = (mg * K as f64 * eps, mu * K as f64 * eps);
                    let allowed = 1.1 * eg * (u.abs() + eu) + (silu.abs() + 1.1 * eg) * eu
                        + 8.0 * eps * want.abs() + 1e-30;
                    worst = worst.max((f64::from(gpu[t * n_rows + r]) - want).abs() / allowed);
                }
            }
        }
        report.case(&format!("half GLU 1..8 tokens {ty} ({n_rows} rows of {K})"),
            format!("error/bound {worst:.3}x"), worst <= 1.0);

        // The shared expert's gate logit in the same launch (an F32 row), and
        // its sigmoid on a down projection against the unfused pair.
        let wl = rng.floats(K);
        let d_wl = DeviceBuffer::<f32>::from_slice(device, &wl, stream)?;
        let (mut worst_l, mut worst_s) = (0f64, 0f64);
        for n_tok in [1usize, 3, 8] {
            let x = rng.floats(n_tok * K);
            let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
            let d_y = DeviceBuffer::<f32>::new(device, n_tok * n_rows)?;
            let d_l = DeviceBuffer::<f32>::new(device, n_tok)?;
            ops::matvec_half_glu(kty, d_g.as_ptr(), d_u.as_ptr(), d_x.as_ptr(), d_y.as_mut_ptr(),
                K, n_rows, n_tok, row_bytes, Some((d_wl.as_ptr(), d_l.as_mut_ptr())), stream)?;
            let l = d_l.to_vec(stream)?;
            for t in 0..n_tok {
                let (mut acc, mut mag) = (0f64, 0f64);
                for i in 0..K {
                    let term = f64::from(wl[i]) * f64::from(x[t * K + i]);
                    acc += term;
                    mag += term.abs();
                }
                let allowed = mag * K as f64 * f64::from(f32::EPSILON) + 1e-30;
                worst_l = worst_l.max((f64::from(l[t]) - acc).abs() / allowed);
            }
            // The gate matrix as a down projection: n_rows rows of K. The
            // plain matvec adds the products in another order.
            let (d_a, d_b) = (DeviceBuffer::<f32>::new(device, n_tok * n_rows)?,
                              DeviceBuffer::<f32>::new(device, n_tok * n_rows)?);
            ops::matvec_half_sigmoid(kty, d_g.as_ptr(), d_x.as_ptr(), d_a.as_mut_ptr(), K, n_rows, n_tok,
                row_bytes, d_l.as_ptr(), stream)?;
            ops::matvec(kty, d_g.as_ptr(), d_x.as_ptr(), d_b.as_mut_ptr(), K, n_rows, n_tok, row_bytes, stream)?;
            airun_cuda::hybrid::sigmoid_scale_rows(d_b.as_mut_ptr(), d_l.as_ptr(), n_tok, n_rows, stream)?;
            for (i, (a, b)) in d_a.to_vec(stream)?.iter().zip(&d_b.to_vec(stream)?).enumerate() {
                let (t, r) = (i / n_rows, i % n_rows);
                let mag: f64 = (0..K).map(|j| (f64::from(wg[r * K + j]) * f64::from(x[t * K + j])).abs()).sum();
                let gate = 1.0 / (1.0 + (-f64::from(l[t])).exp());
                let allowed = 2.0 * mag * gate * K as f64 * f64::from(f32::EPSILON) + 1e-30;
                worst_s = worst_s.max((f64::from(*a) - f64::from(*b)).abs() / allowed);
            }
        }
        report.case(&format!("half GLU gate logit and gated down {ty} ({n_rows} rows of {K})"),
            format!("logit error/bound {worst_l:.3}x, gated down {worst_s:.3}x"),
            worst_l <= 1.0 && worst_s <= 1.0);
    }
    Ok(())
}

/// A KV cache kept in RAM (mapped pinned memory): kv_stage brings cells
/// [0, max position + 1) of every head into VRAM and leaves the rest alone,
/// kv_unstage writes only the tokens' own cells back, and the ordinary copies
/// read the RAM buffer. Rows of 144 bytes (16-byte path) and 72 (4-byte).
fn test_kv_in_ram(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    let (heads, ctx) = (3usize, 40usize);
    let mut rng = Rng::new(0x4B_56_0001);
    let mut ok = true;
    for row in [144usize, 72] {
        let bytes = heads * ctx * row;
        let host: Vec<u8> = (0..bytes).map(|_| (rng.unit().abs() * 255.0) as u8).collect();
        let ram = DeviceBuffer::<u8>::in_ram(device, bytes)?;
        ram.copy_from_host_at(0, &host, stream)?;
        let stage = DeviceBuffer::<u8>::zeroed(device, bytes, stream)?;
        let pos = DeviceBuffer::from_slice(device, &[9i32, 10, 11], stream)?;
        ops::kv_stage(stage.as_mut_ptr(), ram.as_ptr(), pos.as_ptr(), 3, heads, ctx, row, true, stream)?;
        let got = stage.to_vec(stream)?;
        for h in 0..heads {
            for c in 0..ctx {
                let at = (h * ctx + c) * row;
                let want: &[u8] = if c < 12 { &host[at..at + row] } else { &[0u8; 144][..row] };
                ok &= &got[at..at + row] == want;
            }
        }
        // New cells in the stage go back to RAM; nothing else changes.
        let fresh: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
        stage.copy_from_host_at(0, &fresh, stream)?;
        let two = DeviceBuffer::from_slice(device, &[4i32, 30], stream)?;
        ops::kv_stage(ram.as_mut_ptr(), stage.as_ptr(), two.as_ptr(), 2, heads, ctx, row, false, stream)?;
        let back = ram.to_vec(stream)?;
        for h in 0..heads {
            for c in 0..ctx {
                let at = (h * ctx + c) * row;
                let want = if c == 4 || c == 30 { &fresh[at..at + row] } else { &host[at..at + row] };
                ok &= &back[at..at + row] == want;
            }
        }
        ok &= ram.is_in_ram() && !stage.is_in_ram();
    }
    report.case("KV cache in RAM: stage in, write back", format!("exact {ok}"), ok);
    Ok(())
}

/// A speculative verify's queries over one cache: the split decode kernel
/// (attention_split_multi) against the prefill kernel it replaces
/// (attention_masked), 4 queries at consecutive positions near the end of a
/// 1000-cell cache in every KV type. Different reduction orders, so held to
/// f32 rounding rather than bit equality.
fn test_split_multi(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    // Five queries: the tensor-core verify pairs them per warp, so the last
    // one runs alone.
    let (heads, kvh, dim, ctx, n) = (24usize, 4usize, 256usize, 1024usize, 5usize);
    let mut rng = Rng::new(0x5B_17_0004);
    let q = DeviceBuffer::from_slice(device, &rng.floats(n * heads * dim), stream)?;
    let pos: Vec<i32> = (0..n as i32).map(|i| 990 + i).collect();
    let d_pos = DeviceBuffer::from_slice(device, &pos, stream)?;
    let splits = ops::attention_splits(ctx);
    let partial = DeviceBuffer::<f32>::new(device, n * heads * splits * (dim + 2))?;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut worst = 0f32;
    let mut differs = Vec::new();
    for kv in [ops::KvType::F16, ops::KvType::Q8_0, ops::KvType::Q4_0] {
        let row = kv.row_bytes(dim);
        // Fill the caches through the cache writer, so every type holds valid blocks.
        let kc = DeviceBuffer::<u8>::zeroed(device, kvh * ctx * row, stream)?;
        let vc = DeviceBuffer::<u8>::zeroed(device, kvh * ctx * row, stream)?;
        let ks = DeviceBuffer::from_slice(device, &rng.floats(ctx * kvh * dim), stream)?;
        let vs = DeviceBuffer::from_slice(device, &rng.floats(ctx * kvh * dim), stream)?;
        let all: Vec<i32> = (0..ctx as i32).collect();
        let d_all = DeviceBuffer::from_slice(device, &all, stream)?;
        ops::kv_store(kc.as_mut_ptr(), vc.as_mut_ptr(), ks.as_ptr(), vs.as_ptr(), d_all.as_ptr(), ctx, kvh, dim, ctx,
            kv, stream)?;
        let a = DeviceBuffer::<f32>::new(device, n * heads * dim)?;
        let b = DeviceBuffer::<f32>::new(device, n * heads * dim)?;
        ops::attention_masked(a.as_mut_ptr(), q.as_ptr(), kc.as_ptr(), vc.as_ptr(), d_pos.as_ptr(), n, heads, kvh, dim,
            ctx, scale, 0, kv, None, 994, stream)?;
        ops::attention_split_multi(b.as_mut_ptr(), partial.as_mut_ptr(), q.as_ptr(), kc.as_ptr(), vc.as_ptr(),
            d_pos.as_ptr(), heads, kvh, dim, ctx, scale, 0, splits, kv, n, stream)?;
        let (a, b) = (a.to_vec(stream)?, b.to_vec(stream)?);
        for (x, y) in a.iter().zip(&b) {
            worst = worst.max((x - y).abs() / x.abs().max(1e-2));
        }
        // A token's result must not depend on how many tokens the verify
        // has (a lone request verifies more drafts than a --parallel step).
        for m in [2usize, 3] {
            let c = DeviceBuffer::<f32>::new(device, m * heads * dim)?;
            ops::attention_split_multi(c.as_mut_ptr(), partial.as_mut_ptr(), q.as_ptr(), kc.as_ptr(), vc.as_ptr(),
                d_pos.as_ptr(), heads, kvh, dim, ctx, scale, 0, splits, kv, m, stream)?;
            if c.to_vec(stream)? != b[..m * heads * dim] {
                differs.push(format!("{} with {m} queries", kv.name()));
            }
        }
    }
    report.case("verify attention split across the cache matches the prefill kernel",
        format!("max relative difference {worst:.2e} (f16, q8_0, q4_0)"), worst < 5e-3);
    report.case("verify attention gives a token the same bits in a shorter verify",
        if differs.is_empty() { "identical".to_string() } else { differs.join(", ") }, differs.is_empty());
    Ok(())
}

/// decode_rows' batched stateful kernels -- delta rule, convolution and
/// split attention for one token of each of several conversations, each row
/// with its own state through a pointer table -- against the one-row kernels
/// run row by row. Same arithmetic, so bit-identical.
fn test_rows_batched(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const ROWS: usize = 4;
    let mut rng = Rng::new(0x80_75_0001);
    let up = |x: &[f32]| DeviceBuffer::<f32>::from_slice(device, x, stream);
    let table = |p: &[u64]| DeviceBuffer::<u64>::from_slice(device, p, stream);

    // Delta rule: 2 key heads, 4 value heads, 128 x 128 (the Qwen3.5 shape).
    let (nk, nv, dk, dv) = (2usize, 4usize, 128usize, 128usize);
    let q = up(&rng.floats(ROWS * nk * dk))?;
    let k = up(&rng.floats(ROWS * nk * dk))?;
    let v = up(&rng.floats(ROWS * nv * dv))?;
    let decay = up(&(0..ROWS * nv).map(|_| 0.5 + rng.unit().abs() * 0.49).collect::<Vec<_>>())?;
    let beta = up(&(0..ROWS * nv).map(|_| rng.unit().abs().max(0.01)).collect::<Vec<_>>())?;
    let init: Vec<Vec<f32>> = (0..ROWS).map(|_| rng.floats(nv * dk * dv).iter().map(|x| x * 0.1).collect()).collect();
    let (mut s_one, mut s_all) = (Vec::new(), Vec::new());
    for st in &init {
        s_one.push(up(st)?);
        s_all.push(up(st)?);
    }
    let (o_one, o_all) = (DeviceBuffer::<f32>::new(device, ROWS * nv * dv)?, DeviceBuffer::<f32>::new(device, ROWS * nv * dv)?);
    for (b, st) in s_one.iter().enumerate() {
        airun_cuda::hybrid::delta_rule_ex(st.as_mut_ptr(), q.offset_ptr(b * nk * dk), k.offset_ptr(b * nk * dk),
            v.offset_ptr(b * nv * dv), decay.offset_ptr(b * nv), beta.offset_ptr(b * nv),
            o_one.offset_ptr(b * nv * dv), 1, nk, nv, dk, dv, true, stream)?;
    }
    let tab = table(&s_all.iter().map(|b| b.as_ptr() as u64).collect::<Vec<_>>())?;
    airun_cuda::hybrid::delta_rule_rows(tab.as_ptr(), q.as_ptr(), k.as_ptr(), v.as_ptr(), decay.as_ptr(), beta.as_ptr(),
        o_all.as_mut_ptr(), ROWS, nk, nv, dk, dv, stream)?;
    let mut delta_same = o_one.to_vec(stream)? == o_all.to_vec(stream)?;
    for (a, b) in s_one.iter().zip(&s_all) {
        delta_same &= a.to_vec(stream)? == b.to_vec(stream)?;
    }

    // Convolution: 96 channels, width 4.
    let (ch, ker) = (96usize, 4usize);
    let raw = rng.floats(ROWS * ch);
    let w = up(&rng.floats(ch * ker))?;
    let hists: Vec<Vec<f32>> = (0..ROWS).map(|_| rng.floats(ch * (ker - 1))).collect();
    let (x_one, x_all) = (up(&raw)?, up(&raw)?);
    let (mut h_one, mut h_all) = (Vec::new(), Vec::new());
    for h in &hists {
        h_one.push(up(h)?);
        h_all.push(up(h)?);
    }
    for (b, h) in h_one.iter().enumerate() {
        airun_cuda::hybrid::causal_conv1d_ex(x_one.offset_ptr(b * ch), w.as_ptr(), h.as_mut_ptr(), 1, ch, ker,
            true, false, true, stream)?;
    }
    let tab = table(&h_all.iter().map(|b| b.as_ptr() as u64).collect::<Vec<_>>())?;
    airun_cuda::hybrid::causal_conv1d_rows(x_all.as_mut_ptr(), w.as_ptr(), tab.as_ptr(), ROWS, ch, ker, true, false, stream)?;
    let mut conv_same = x_one.to_vec(stream)? == x_all.to_vec(stream)?;
    for (a, b) in h_one.iter().zip(&h_all) {
        conv_same &= a.to_vec(stream)? == b.to_vec(stream)?;
    }

    // Split attention: 8 query heads on 2 KV heads, head_dim 128, f16 caches
    // of 300 cells, each row at its own position (one past a split boundary,
    // one at the end).
    let (heads, kvh, dim, ctx) = (8usize, 2usize, 128usize, 300usize);
    let splits = ops::attention_splits(ctx);
    let pos = [0i32, 63, 150, 299];
    let qa = up(&rng.floats(ROWS * heads * dim))?;
    let mut caches = Vec::new();
    for _ in 0..ROWS {
        let kc: Vec<half::f16> = rng.floats(kvh * ctx * dim).iter().map(|&x| half::f16::from_f32(x)).collect();
        let vc: Vec<half::f16> = rng.floats(kvh * ctx * dim).iter().map(|&x| half::f16::from_f32(x)).collect();
        caches.push((DeviceBuffer::from_slice(device, &kc, stream)?, DeviceBuffer::from_slice(device, &vc, stream)?));
    }
    let d_pos = DeviceBuffer::from_slice(device, &pos, stream)?;
    let one_partial = DeviceBuffer::<f32>::new(device, heads * splits * (dim + 2))?;
    let all_partial = DeviceBuffer::<f32>::new(device, ROWS * heads * splits * (dim + 2))?;
    let (a_one, a_all) = (DeviceBuffer::<f32>::new(device, ROWS * heads * dim)?, DeviceBuffer::<f32>::new(device, ROWS * heads * dim)?);
    let scale = 1.0 / (dim as f32).sqrt();
    for (b, (kc, vc)) in caches.iter().enumerate() {
        ops::attention_split(a_one.offset_ptr(b * heads * dim), &one_partial, qa.offset_ptr(b * heads * dim),
            kc.as_ptr(), vc.as_ptr(), d_pos.offset_ptr(b), heads, kvh, dim, ctx, scale, 0, splits,
            ops::KvType::F16, stream)?;
    }
    let mut ptrs: Vec<u64> = caches.iter().map(|(kc, _)| kc.as_ptr() as u64).collect();
    ptrs.extend(caches.iter().map(|(_, vc)| vc.as_ptr() as u64));
    let tab = table(&ptrs)?;
    ops::attention_split_rows(a_all.as_mut_ptr(), &all_partial, qa.as_ptr(), tab.as_ptr(), d_pos.as_ptr(),
        heads, kvh, dim, ctx, scale, 0, splits, ops::KvType::F16, ROWS, stream)?;
    let attn_same = a_one.to_vec(stream)? == a_all.to_vec(stream)?;

    report.case("decode_rows batched kernels match one row at a time",
        format!("delta rule {delta_same}, convolution {conv_same}, split attention {attn_same}"),
        delta_same && conv_same && attn_same);
    Ok(())
}

/// The chunked delta rule (delta_chunk.cu), which a prompt of 64+ tokens with
/// 128-wide heads takes, against the f64 recurrence: three full chunks and a
/// partial one, q and k L2-normalized as the model feeds them, carrying a
/// state in. bf16 tensor-core operands: held to 1% of the output's range.
fn test_delta_chunk(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N: usize = 211;
    const KH: usize = 2;
    const VH: usize = 4;
    const D: usize = 128;
    let mut rng = Rng::new(0xDC_0001);
    let norm = |x: Vec<f32>| -> Vec<f32> {
        x.chunks(D).flat_map(|r| {
            let n = r.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            r.iter().map(move |v| v / n).collect::<Vec<_>>()
        }).collect()
    };
    let q = norm(rng.floats(N * KH * D));
    let k = norm(rng.floats(N * KH * D));
    let v = rng.floats(N * VH * D);
    let decay: Vec<f32> = (0..N * VH).map(|_| 0.6 + rng.unit().abs() * 0.399).collect();
    let beta: Vec<f32> = (0..N * VH).map(|_| rng.unit().abs().max(0.01)).collect();
    let s0: Vec<f32> = rng.floats(VH * D * D).iter().map(|x| x * 0.1).collect();

    let mut st: Vec<f64> = s0.iter().map(|&x| x as f64).collect();
    let mut cpu = vec![0f32; N * VH * D];
    for t in 0..N {
        for vh in 0..VH {
            let kh = vh % KH;
            let s = &mut st[vh * D * D..(vh + 1) * D * D];
            let d = decay[t * VH + vh] as f64;
            let b = beta[t * VH + vh] as f64;
            let (qv, kv, vv) = (&q[(t * KH + kh) * D..][..D], &k[(t * KH + kh) * D..][..D], &v[(t * VH + vh) * D..][..D]);
            s.iter_mut().for_each(|x| *x *= d);
            let mut mem = vec![0f64; D];
            for i in 0..D {
                for j in 0..D {
                    mem[j] += s[i * D + j] * kv[i] as f64;
                }
            }
            for i in 0..D {
                for j in 0..D {
                    s[i * D + j] += kv[i] as f64 * (vv[j] as f64 - mem[j]) * b;
                }
            }
            for i in 0..D {
                for j in 0..D {
                    cpu[(t * VH + vh) * D + j] += (s[i * D + j] * qv[i] as f64) as f32;
                }
            }
        }
    }
    let up = |x: &[f32]| DeviceBuffer::<f32>::from_slice(device, x, stream);
    let (d_q, d_k, d_v, d_d, d_b, d_s) = (up(&q)?, up(&k)?, up(&v)?, up(&decay)?, up(&beta)?, up(&s0)?);
    let d_o = DeviceBuffer::<f32>::new(device, N * VH * D)?;
    airun_cuda::hybrid::delta_rule(d_s.as_mut_ptr(), d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_d.as_ptr(),
        d_b.as_ptr(), d_o.as_mut_ptr(), N, KH, VH, D, D, stream)?;
    let gpu = d_o.to_vec(stream)?;
    let gpu_s = d_s.to_vec(stream)?;
    let range = |x: &[f32]| x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
    let (abs, _) = compare(&cpu, &gpu);
    let cpu_s: Vec<f32> = st.iter().map(|&x| x as f32).collect();
    let (sabs, _) = compare(&cpu_s, &gpu_s);
    let (ro, rs) = (abs / range(&cpu), sabs / range(&cpu_s));
    report.case("delta rule, chunked (tensor cores)",
        format!("output err {ro:.2e} of range  state err {rs:.2e} of range"), ro <= 1e-2 && rs <= 1e-2);
    Ok(())
}

fn test_delta_rule(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N_TOKENS: usize = 9;
    const N_K_HEADS: usize = 4;
    const N_V_HEADS: usize = 8;
    const HEAD_K: usize = 64;
    const HEAD_V: usize = 64;

    let mut rng = Rng::new(0x14_0000);
    let q = rng.floats(N_TOKENS * N_K_HEADS * HEAD_K);
    let k = rng.floats(N_TOKENS * N_K_HEADS * HEAD_K);
    let v = rng.floats(N_TOKENS * N_V_HEADS * HEAD_V);
    // Decay in (0,1) and beta in (0,1), as the gate kernel produces.
    let decay: Vec<f32> = (0..N_TOKENS * N_V_HEADS)
        .map(|_| 0.5 + rng.unit().abs() * 0.49)
        .collect();
    let beta: Vec<f32> = (0..N_TOKENS * N_V_HEADS)
        .map(|_| rng.unit().abs().max(0.01))
        .collect();

    // CPU reference, transcribed from torch_recurrent_gated_delta_rule.
    let mut state = vec![0f64; N_V_HEADS * HEAD_K * HEAD_V];
    let mut cpu = vec![0f32; N_TOKENS * N_V_HEADS * HEAD_V];
    // GGUF broadcasts the complete K-head axis (0,1,0,1), not adjacent pairs.
    for t in 0..N_TOKENS {
        for vh in 0..N_V_HEADS {
            let kh = vh % N_K_HEADS;
            let s = &mut state[vh * HEAD_K * HEAD_V..(vh + 1) * HEAD_K * HEAD_V];
            let d = f64::from(decay[t * N_V_HEADS + vh]);
            let b = f64::from(beta[t * N_V_HEADS + vh]);
            let qv = &q[(t * N_K_HEADS + kh) * HEAD_K..][..HEAD_K];
            let kv = &k[(t * N_K_HEADS + kh) * HEAD_K..][..HEAD_K];
            let vv = &v[(t * N_V_HEADS + vh) * HEAD_V..][..HEAD_V];

            for x in s.iter_mut() {
                *x *= d;
            }
            let mut mem = vec![0f64; HEAD_V];
            for dk in 0..HEAD_K {
                for dv in 0..HEAD_V {
                    mem[dv] += s[dk * HEAD_V + dv] * f64::from(kv[dk]);
                }
            }
            for dk in 0..HEAD_K {
                for dv in 0..HEAD_V {
                    let delta = (f64::from(vv[dv]) - mem[dv]) * b;
                    s[dk * HEAD_V + dv] += f64::from(kv[dk]) * delta;
                }
            }
            let out = &mut cpu[(t * N_V_HEADS + vh) * HEAD_V..][..HEAD_V];
            for dk in 0..HEAD_K {
                for dv in 0..HEAD_V {
                    out[dv] += (s[dk * HEAD_V + dv] * f64::from(qv[dk])) as f32;
                }
            }
        }
    }

    let d_q = DeviceBuffer::<f32>::from_slice(device, &q, stream)?;
    let d_k = DeviceBuffer::<f32>::from_slice(device, &k, stream)?;
    let d_v = DeviceBuffer::<f32>::from_slice(device, &v, stream)?;
    let d_decay = DeviceBuffer::<f32>::from_slice(device, &decay, stream)?;
    let d_beta = DeviceBuffer::<f32>::from_slice(device, &beta, stream)?;
    let d_state = DeviceBuffer::<f32>::zeroed(device, N_V_HEADS * HEAD_K * HEAD_V, stream)?;
    let d_out = DeviceBuffer::<f32>::new(device, N_TOKENS * N_V_HEADS * HEAD_V)?;

    airun_cuda::hybrid::delta_rule(
        d_state.as_mut_ptr(),
        d_q.as_ptr(),
        d_k.as_ptr(),
        d_v.as_ptr(),
        d_decay.as_ptr(),
        d_beta.as_ptr(),
        d_out.as_mut_ptr(),
        N_TOKENS,
        N_K_HEADS,
        N_V_HEADS,
        HEAD_K,
        HEAD_V,
        stream,
    )?;
    let gpu = d_out.to_vec(stream)?;

    let (abs, rel) = compare(&cpu, &gpu);
    report.case(
        "delta rule (batched)",
        format!("max_abs {abs:.3e}  max_rel {rel:.3e}"),
        rel <= 1e-3,
    );

    // The recurrence must be identical whether tokens arrive together or one at
    // a time -- this is exactly the prefill/decode consistency that matters.
    let d_state2 = DeviceBuffer::<f32>::zeroed(device, N_V_HEADS * HEAD_K * HEAD_V, stream)?;
    let d_out2 = DeviceBuffer::<f32>::new(device, N_TOKENS * N_V_HEADS * HEAD_V)?;
    for t in 0..N_TOKENS {
        airun_cuda::hybrid::delta_rule(
            d_state2.as_mut_ptr(),
            d_q.offset_ptr(t * N_K_HEADS * HEAD_K),
            d_k.offset_ptr(t * N_K_HEADS * HEAD_K),
            d_v.offset_ptr(t * N_V_HEADS * HEAD_V),
            d_decay.offset_ptr(t * N_V_HEADS),
            d_beta.offset_ptr(t * N_V_HEADS),
            d_out2.offset_ptr(t * N_V_HEADS * HEAD_V),
            1,
            N_K_HEADS,
            N_V_HEADS,
            HEAD_K,
            HEAD_V,
            stream,
        )?;
    }
    let stepwise = d_out2.to_vec(stream)?;
    let (sabs, srel) = compare(&gpu, &stepwise);
    report.case(
        "delta rule streaming == batched",
        format!("max_abs {sabs:.3e}  max_rel {srel:.3e}"),
        sabs <= 1e-5,
    );
    Ok(())
}

/// The hyper-connection norm: one RMSNorm per d-wide row, row r scaled by
/// gamma r % group. 2048 and 5120 take the vector kernel (rows of 1024-float
/// multiples), 96 the scalar one; in place too, as the PLE block calls it.
/// A prompt chunk's rows copied into mapped pinned RAM by the SMs
/// (ops::copy_to_mapped), as the handoff between GPUs without peer access.
fn test_copy_to_mapped(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    let mut rng = Rng::new(0x15_9000);
    for n in [4usize, 1000, 2048 * 4 * 64 + 4] {
        let x = rng.floats(n);
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let host = airun_cuda::PinnedBuffer::<f32>::new(n)?;
        ops::copy_to_mapped(host.device_ptr(device)? as *mut std::ffi::c_void, d_x.as_ptr().cast(), n * 4, stream)?;
        stream.synchronize()?;
        let same = host.as_slice() == x.as_slice();
        report.case(&format!("copy to mapped RAM, {n} floats"),
            if same { "exact".to_string() } else { "differs".to_string() }, same);
    }
    Ok(())
}

/// Rows of one matrix into rows of another, with the map of which is where.
fn test_copy_rows(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    let mut rng = Rng::new(0x15_9100);
    // 2100: a 2560-wide Q6_K row; 1051: no whole words.
    for row_bytes in [2100usize, 1051] {
        let bytes = |rng: &mut Rng, rows: usize| -> Vec<u8> {
            rng.floats(rows * row_bytes).iter().map(|v| v.to_bits() as u8).collect()
        };
        let (src, mut dst) = (bytes(&mut rng, 100), bytes(&mut rng, 40));
        let mut map = vec![-1i32; 40];
        let (d_src, d_dst) = (DeviceBuffer::from_slice(device, &src, stream)?, DeviceBuffer::from_slice(device, &dst, stream)?);
        let d_map = DeviceBuffer::from_slice(device, &map, stream)?;
        let pairs: Vec<(u32, u32)> = (0..ops::ROW_COPIES as u32).map(|i| (39 - i, i * 3 + 2)).collect();
        ops::copy_rows(d_dst.as_mut_ptr(), d_src.as_ptr(), row_bytes, d_map.as_mut_ptr(), &pairs, stream)?;
        for &(to, from) in &pairs {
            let (t, f) = (to as usize, from as usize);
            dst[t * row_bytes..(t + 1) * row_bytes].copy_from_slice(&src[f * row_bytes..(f + 1) * row_bytes]);
            map[t] = from as i32;
        }
        let same = d_dst.to_vec(stream)? == dst && d_map.to_vec(stream)? == map;
        report.case(&format!("copy of listed rows, {row_bytes} bytes each"),
            if same { "exact" } else { "differs" }.to_string(), same);
    }
    Ok(())
}

/// Rows from one stream to another through host memory, the taker first.
fn test_relay(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::relay;
    let mut rng = Rng::new(0x15_9200);
    let (sender, side) = (Stream::new(device)?, Stream::new(device)?);
    let words = |n: usize| DeviceBuffer::<u32>::zeroed(device, n, stream);
    let (sent, taken, mut marks) = (words(3)?, words(2)?, airun_cuda::PinnedBuffer::<u32>::new(3)?);
    marks.as_mut_slice().fill(0);
    let at = |i: usize| -> Result<*mut std::ffi::c_void> {
        // SAFETY: one of the three words.
        Ok(unsafe { marks.device_ptr(device)?.cast::<u32>().add(i) }.cast_mut().cast())
    };
    let (d, mut exact, mut worst) = (2560usize, true, 0f32);
    for (round, rows) in [12usize, 4, 28, 12].into_iter().enumerate() {
        let x: Vec<f32> = rng.floats(rows * d).iter().enumerate().map(|(i, v)| v * 10f32.powi((i / d) as i32 % 7 - 1)).collect();
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let bytes = relay::packed_bytes(rows, d);
        let (whole, halves) = (airun_cuda::PinnedBuffer::<f32>::new(rows * d)?, airun_cuda::PinnedBuffer::<u8>::new(bytes)?);
        let (got, packed) = (DeviceBuffer::<f32>::zeroed(device, rows * d, stream)?, DeviceBuffer::<u8>::zeroed(device, bytes, stream)?);
        let back = DeviceBuffer::<f32>::zeroed(device, rows * d, stream)?;
        stream.synchronize()?;
        relay::take(got.as_mut_ptr(), whole.device_ptr(device)?, 4 * rows * d, taken.as_mut_ptr(), at(0)?, at(2)?, stream)?;
        relay::take(packed.as_mut_ptr(), halves.device_ptr(device)?, bytes, taken.offset_ptr(1), at(1)?, at(2)?, &side)?;
        relay::unpack(back.as_mut_ptr(), packed.as_ptr(), rows, d, &side)?;
        std::thread::sleep(std::time::Duration::from_millis(round as u64));
        relay::pack(halves.device_ptr(device)?.cast_mut(), d_x.as_ptr(), rows, d, sent.offset_ptr(1), at(1)?, &sender)?;
        relay::post(whole.device_ptr(device)?.cast_mut(), d_x.as_ptr(), 4 * rows * d, sent.as_mut_ptr(), at(0)?, &sender)?;
        side.synchronize()?;
        exact &= got.to_vec(stream)? == x;
        for (a, b) in x.chunks_exact(d).zip(back.to_vec(&side)?.chunks_exact(d)) {
            let top = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            worst = a.iter().zip(b).fold(worst, |m, (p, q)| m.max((p - q).abs() / top));
        }
    }
    let ok = marks.as_slice() == [4, 4, 0];
    report.case("rows relayed as they are", if exact && ok { "exact" } else { "differs" }.to_string(), exact && ok);
    report.case("rows relayed as halves", format!("off by {worst:.2e} of a row's largest"), ok && worst < 3e-4);

    // Rows the host numbers: sent there and back, some of them twice.
    let (rows, bytes) = (6usize, relay::packed_bytes(6, d));
    let (host, halves) = (airun_cuda::PinnedBuffer::<f32>::new(rows * d)?, airun_cuda::PinnedBuffer::<u8>::new(bytes)?);
    let (there, packed) = (DeviceBuffer::<f32>::new(device, rows * d)?, DeviceBuffer::<u8>::new(device, bytes)?);
    let (seq, back) = (words(2)?, DeviceBuffer::<f32>::zeroed(device, rows * d, stream)?);
    stream.synchronize()?;
    let mut marks = airun_cuda::PinnedBuffer::<u32>::new(4)?;
    marks.as_mut_slice().fill(0);
    let at = |i: usize| -> Result<*mut std::ffi::c_void> {
        // SAFETY: one of the four words.
        Ok(unsafe { marks.device_ptr(device)?.cast::<u32>().add(i) }.cast_mut().cast())
    };
    let say = |i: usize, v: u32| {
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        // SAFETY: a word of the live marks, which only the host writes.
        unsafe { marks.as_raw().cast::<u32>().add(i).write_volatile(v) };
    };
    let mut worst = 0f32;
    for (round, number) in [1u32, 2, 3, 5, 6, 9].into_iter().enumerate() {
        say(0, number);
        let answer = |s: &Stream| -> Result<()> {
            relay::fetch(there.as_mut_ptr(), host.device_ptr(device)?, 4 * rows * d, seq.as_mut_ptr(), at(0)?, at(3)?, at(2)?, s)?;
            Ok(relay::pack(halves.device_ptr(device)?.cast_mut(), there.as_ptr(), rows, d, seq.as_mut_ptr(), at(1)?, s)?)
        };
        // The rows come before the kernels or while they wait.
        if round % 2 == 0 { answer(&sender)?; }
        let x = rng.floats(rows * d);
        // SAFETY: the live buffer, as long as `x`; the kernels read it once
        // word 3 has the number.
        unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), host.as_raw().cast::<f32>(), x.len()) };
        say(3, number);
        relay::take_numbered(packed.as_mut_ptr(), halves.device_ptr(device)?, bytes, at(0)?, at(1)?, at(2)?, &side)?;
        relay::unpack(back.as_mut_ptr(), packed.as_ptr(), rows, d, &side)?;
        if round % 2 == 1 { answer(&sender)?; }
        if round == 2 { answer(&sender)?; }
        side.synchronize()?;
        sender.synchronize()?;
        let (abs, _) = compare(&x, &back.to_vec(&side)?);
        worst = worst.max(abs);
    }
    let ok = marks.as_slice() == [9, 9, 0, 9];
    report.case("numbered rows, there and back", format!("max_abs {worst:.2e}"), ok && worst < 3e-3);
    Ok(())
}

fn test_rmsnorm_grouped(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const GROUP: usize = 4;
    const EPS: f32 = 1e-6;
    let mut rng = Rng::new(0x15_8000);
    for (d, rows) in [(2048usize, 4usize), (2048, 12), (5120, 8), (96, 8)] {
        let x: Vec<f32> = rng.floats(rows * d).iter().enumerate()
            .map(|(i, v)| v * (1.0 + (i / d) as f32)).collect();
        let w = rng.floats(GROUP * d);
        let mut cpu = vec![0f32; rows * d];
        for r in 0..rows {
            let row = &x[r * d..(r + 1) * d];
            let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv = 1.0 / (ss / d as f64 + f64::from(EPS)).sqrt();
            for i in 0..d {
                cpu[r * d + i] = (f64::from(row[i]) * inv * f64::from(w[(r % GROUP) * d + i])) as f32;
            }
        }
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_w = DeviceBuffer::<f32>::from_slice(device, &w, stream)?;
        let d_o = DeviceBuffer::<f32>::new(device, rows * d)?;
        airun_cuda::hc::rmsnorm_grouped(d_o.as_mut_ptr().cast(), d_x.as_ptr().cast(), d_w.as_ptr().cast(), d, rows,
            GROUP, EPS, stream)?;
        let (_, rel) = compare(&cpu, &d_o.to_vec(stream)?);
        // In place, as the PLE block normalizes its keys.
        airun_cuda::hc::rmsnorm_grouped(d_x.as_mut_ptr().cast(), d_x.as_ptr().cast(), d_w.as_ptr().cast(), d, rows,
            GROUP, EPS, stream)?;
        let (_, rel_in) = compare(&cpu, &d_x.to_vec(stream)?);
        report.case(&format!("rmsnorm grouped, {rows} rows of {d}"),
            format!("max_rel {rel:.3e}, in place {rel_in:.3e}"), rel <= 1e-5 && rel_in <= 1e-5);
    }
    Ok(())
}

/// The fused hyper-connection mix kernels of a decode step against the
/// separate launches they replace: the norm and its Q8 blocks bit for bit
/// (the down projection must see the same input), the inject logits summed
/// from per-stream parts against f64, the scale and its Q8 blocks bit for bit,
/// and the combine from parts against the combine from the summed logits.
fn test_hc_fused(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::hc;
    const EPS: f32 = 1e-6;
    let null = std::ptr::null_mut::<std::ffi::c_void>();
    let mut rng = Rng::new(0x6C_F00D);
    for (d, group, n) in [(2048usize, 4usize, 3usize), (2048, 4, 1), (1024, 2, 5), (3072, 3, 2), (2560, 4, 4), (1280, 4, 1)] {
        let rows = n * group;
        let x: Vec<f32> = rng.floats(rows * d).iter().enumerate()
            .map(|(i, v)| v * (1.0 + (i / d) as f32)).collect();
        let w = rng.floats(group * d);
        // BF16 inject weights, [group][group * d].
        let inj_f: Vec<f32> = rng.floats(group * group * d);
        let inj: Vec<u16> = inj_f.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let inj_r: Vec<f32> = inj.iter().map(|&b| f32::from_bits(u32::from(b) << 16)).collect();
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_w = DeviceBuffer::<f32>::from_slice(device, &w, stream)?;
        let d_inj = DeviceBuffer::<u16>::from_slice(device, &inj, stream)?;
        let (d_o, d_ref) = (DeviceBuffer::<f32>::new(device, rows * d)?, DeviceBuffer::<f32>::new(device, rows * d)?);
        let q8_bytes = rows * d / 32 * 36;
        let (d_q, d_qref) = (DeviceBuffer::<u8>::new(device, q8_bytes)?, DeviceBuffer::<u8>::new(device, q8_bytes)?);
        let d_parts = DeviceBuffer::<f32>::new(device, rows * group)?;
        if !hc::rmsnorm_grouped_fused_takes(d, group, d_o.as_ptr(), d_x.as_ptr(), d_w.as_ptr(), d_inj.as_ptr()) {
            bail!("the fused hyper-connection norm refused rows of {d} in groups of {group}");
        }
        hc::rmsnorm_grouped_fused(d_o.as_mut_ptr(), d_q.as_mut_ptr(), d_parts.as_mut_ptr(), d_x.as_ptr(),
            d_w.as_ptr(), d_inj.as_ptr(), d, rows, group, EPS, stream)?;
        hc::rmsnorm_grouped(d_ref.as_mut_ptr(), d_x.as_ptr(), d_w.as_ptr(), d, rows, group, EPS, stream)?;
        ops::quantize_act(d_ref.as_ptr(), d_qref.as_mut_ptr(), rows * d, stream)?;
        let (o, oref) = (d_o.to_vec(stream)?, d_ref.to_vec(stream)?);
        let same_norm = o.iter().zip(&oref).all(|(a, b)| a.to_bits() == b.to_bits());
        let same_q8 = d_q.to_vec(stream)? == d_qref.to_vec(stream)?;
        // The inject logits, summed from the parts in their order.
        let parts = d_parts.to_vec(stream)?;
        let mut worst = 0f64;
        let mut logits = vec![0f32; n * group];
        for t in 0..n {
            for j in 0..group {
                let (mut acc, mut mag) = (0f64, 0f64);
                for k in 0..group * d {
                    let term = f64::from(inj_r[j * group * d + k]) * f64::from(oref[t * group * d + k]);
                    acc += term;
                    mag += term.abs();
                }
                let got: f32 = (0..group).map(|c| parts[(t * group + c) * group + j]).sum();
                logits[t * group + j] = got;
                let allowed = mag * (group * d) as f64 * f64::from(f32::EPSILON) + 1e-30;
                worst = worst.max((f64::from(got) - acc).abs() / allowed);
            }
        }
        report.case(&format!("hc fused norm, {n} tokens x {group} streams of {d}"),
            format!("norm bit-equal {same_norm}, q8 bit-equal {same_q8}, inject error/bound {worst:.3}x"),
            same_norm && same_q8 && worst <= 1.0);

        // The combine: parts against hc_post of the logits summed the same way.
        let b = rng.floats(n * d);
        let d_b = DeviceBuffer::<f32>::from_slice(device, &b, stream)?;
        let d_logits = DeviceBuffer::<f32>::from_slice(device, &logits, stream)?;
        let (d_x1, d_x2) = (DeviceBuffer::<f32>::from_slice(device, &x, stream)?,
                            DeviceBuffer::<f32>::from_slice(device, &x, stream)?);
        hc::hc_post_parts(d_x1.as_mut_ptr(), d_b.as_ptr(), d_parts.as_ptr(), n, group, d, [null; 3], stream)?;
        hc::hc_post(d_x2.as_mut_ptr(), d_b.as_ptr(), d_logits.as_ptr(), n, group, d, stream)?;
        let same_post = d_x1.to_vec(stream)?.iter().zip(&d_x2.to_vec(stream)?).all(|(a, c)| a.to_bits() == c.to_bits());
        report.case(&format!("hc combine from parts, {n} tokens x {group} streams"),
            format!("bit-equal to the combine of the summed logits: {same_post}"), same_post);

        // The scale and its Q8 blocks.
        let lo = rng.floats(n * 256);
        let (d_l1, d_l2) = (DeviceBuffer::<f32>::from_slice(device, &lo, stream)?,
                            DeviceBuffer::<f32>::from_slice(device, &lo, stream)?);
        let lq = n * 256 / 32 * 36;
        let (d_lq1, d_lq2) = (DeviceBuffer::<u8>::new(device, lq)?, DeviceBuffer::<u8>::new(device, lq)?);
        hc::silu_scale_q8(d_l1.as_mut_ptr(), d_lq1.as_mut_ptr(), n * 256, 1.0 / group as f32, stream)?;
        hc::silu_scale(d_l2.as_mut_ptr(), n * 256, 1.0 / group as f32, stream)?;
        ops::quantize_act(d_l2.as_ptr(), d_lq2.as_mut_ptr(), n * 256, stream)?;
        let same_lo = d_l1.to_vec(stream)?.iter().zip(&d_l2.to_vec(stream)?).all(|(a, c)| a.to_bits() == c.to_bits());
        let same_lq = d_lq1.to_vec(stream)? == d_lq2.to_vec(stream)?;
        // Without q8 it is the plain scale.
        hc::silu_scale_q8(d_l1.as_mut_ptr(), null, n * 256, 1.0 / group as f32, stream)?;
        hc::silu_scale(d_l2.as_mut_ptr(), n * 256, 1.0 / group as f32, stream)?;
        let same_plain = d_l1.to_vec(stream)?.iter().zip(&d_l2.to_vec(stream)?).all(|(a, c)| a.to_bits() == c.to_bits());
        report.case(&format!("hc scale with q8, {n} tokens"),
            format!("values bit-equal {same_lo}, q8 bit-equal {same_lq}, without q8 {same_plain}"),
            same_lo && same_lq && same_plain);
    }
    Ok(())
}

fn test_rmsnorm_gated(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const ROWS: usize = 16;
    const N: usize = 128;
    const EPS: f32 = 1e-6;

    let mut rng = Rng::new(0x15_0000);
    let x = rng.floats(ROWS * N);
    let w = rng.floats(N);
    let gate = rng.floats(ROWS * N);

    let silu = |v: f32| v / (1.0 + (-v).exp());

    // The reference gates first, so the gate is part of what gets measured. The
    // two orderings produce different numbers from the same shapes, which is
    // why both are pinned here rather than trusted to the runtime.
    let reference = |gate_first: bool| -> Vec<f32> {
        let mut out = vec![0f32; ROWS * N];
        for r in 0..ROWS {
            let row: Vec<f32> = (0..N)
                .map(|i| {
                    let v = x[r * N + i];
                    if gate_first { v * silu(gate[r * N + i]) } else { v }
                })
                .collect();
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / N as f32 + EPS).sqrt();
            for i in 0..N {
                let v = row[i] * inv * w[i];
                out[r * N + i] = if gate_first { v } else { v * silu(gate[r * N + i]) };
            }
        }
        out
    };

    let d_w = DeviceBuffer::<f32>::from_slice(device, &w, stream)?;
    let d_g = DeviceBuffer::<f32>::from_slice(device, &gate, stream)?;
    for gate_first in [true, false] {
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        airun_cuda::hybrid::rmsnorm_gated(
            d_x.as_mut_ptr(),
            d_w.as_ptr(),
            d_g.as_ptr(),
            N,
            ROWS,
            EPS,
            gate_first,
            false,
            stream,
        )?;
        let gpu = d_x.to_vec(stream)?;

        let (abs, rel) = compare(&reference(gate_first), &gpu);
        report.case(
            if gate_first {
                "rmsnorm gated (gate before norm, the reference order)"
            } else {
                "rmsnorm gated (gate after norm)"
            },
            format!("max_abs {abs:.3e}  max_rel {rel:.3e}"),
            rel <= 1e-4,
        );
    }

    // A guard against the two branches quietly collapsing into one: they must
    // disagree, or the flag is not doing anything.
    let (spread, _) = compare(&reference(true), &reference(false));
    report.case(
        "the two gate orderings are actually different",
        format!("max_abs {spread:.3e}"),
        spread > 1e-3,
    );
    Ok(())
}

/// An attention layer's output gate and the quantized rows its projection reads,
/// in one launch from the query projection's own layout, against the split, the
/// gate and the quantization.
fn test_sigmoid_gate_q8(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::hybrid;
    const ROWS: usize = 3 * 24;
    const DIM: usize = 256;
    let mut rng = Rng::new(0x6A7E);
    let wide = DeviceBuffer::from_slice(device, &rng.floats(ROWS * 2 * DIM), stream)?;
    let x = DeviceBuffer::from_slice(device, &rng.floats(ROWS * DIM), stream)?;
    let q8 = || DeviceBuffer::<u8>::zeroed(device, ROWS * DIM / 32 * 36, stream);
    let (want, got) = (q8()?, q8()?);
    hybrid::sigmoid_gate_q8(x.as_ptr(), wide.offset_ptr(DIM), got.as_mut_ptr().cast(), DIM, 2 * DIM, ROWS, stream)?;
    let (query, gate) = (DeviceBuffer::<f32>::new(device, ROWS * DIM)?, DeviceBuffer::<f32>::new(device, ROWS * DIM)?);
    hybrid::split_head_gate(wide.as_ptr(), query.as_mut_ptr(), gate.as_mut_ptr(), ROWS, 1, DIM, true, stream)?;
    hybrid::sigmoid_gate(x.as_mut_ptr(), gate.as_ptr(), ROWS * DIM, stream)?;
    ops::quantize_act(x.as_ptr(), want.as_mut_ptr(), ROWS * DIM, stream)?;
    let (want, got) = (want.to_vec(stream)?, got.to_vec(stream)?);
    let off = want.iter().zip(&got).filter(|(a, b)| a != b).count();
    report.case("output gate with its rows quantized", format!("{off} of {} bytes differ", want.len()), off == 0);
    Ok(())
}

fn test_split_head_gate(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N_TOKENS: usize = 3;
    const HEADS: usize = 4;
    const DIM: usize = 8;

    // Encode position so a wrong interleave is unmistakable.
    let src: Vec<f32> = (0..N_TOKENS * HEADS * 2 * DIM).map(|i| i as f32).collect();
    let d_src = DeviceBuffer::<f32>::from_slice(device, &src, stream)?;
    let d_val = DeviceBuffer::<f32>::new(device, N_TOKENS * HEADS * DIM)?;
    let d_gate = DeviceBuffer::<f32>::new(device, N_TOKENS * HEADS * DIM)?;

    airun_cuda::hybrid::split_head_gate(
        d_src.as_ptr(),
        d_val.as_mut_ptr(),
        d_gate.as_mut_ptr(),
        N_TOKENS,
        HEADS,
        DIM,
        true,
        stream,
    )?;
    let val = d_val.to_vec(stream)?;
    let gate = d_gate.to_vec(stream)?;

    // Each head's slice is [value(DIM), gate(DIM)].
    let mut ok = true;
    for t in 0..N_TOKENS {
        for h in 0..HEADS {
            for d in 0..DIM {
                let base = (t * HEADS + h) * 2 * DIM;
                ok &= val[(t * HEADS + h) * DIM + d] == src[base + d];
                ok &= gate[(t * HEADS + h) * DIM + d] == src[base + DIM + d];
            }
        }
    }
    report.case("split head/gate interleaved", format!("exact match: {ok}"), ok);

    // Blocked layout: all values, then all gates.
    airun_cuda::hybrid::split_head_gate(
        d_src.as_ptr(),
        d_val.as_mut_ptr(),
        d_gate.as_mut_ptr(),
        N_TOKENS,
        HEADS,
        DIM,
        false,
        stream,
    )?;
    let val_b = d_val.to_vec(stream)?;
    let gate_b = d_gate.to_vec(stream)?;
    let width = HEADS * DIM;
    let mut ok_b = true;
    for t in 0..N_TOKENS {
        for i in 0..width {
            ok_b &= val_b[t * width + i] == src[t * 2 * width + i];
            ok_b &= gate_b[t * width + i] == src[t * 2 * width + width + i];
        }
    }
    report.case("split head/gate blocked", format!("exact match: {ok_b}"), ok_b);
    Ok(())
}

fn test_moe_router(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N_TOKENS: usize = 5;
    const N_EXPERTS: usize = 64;
    const TOP_K: usize = 8;

    let mut rng = Rng::new(0x16_0000);
    let logits: Vec<f32> = (0..N_TOKENS * N_EXPERTS).map(|_| rng.unit() * 3.0).collect();

    let d_l = DeviceBuffer::<f32>::from_slice(device, &logits, stream)?;
    let d_ids = DeviceBuffer::<i32>::new(device, N_TOKENS * TOP_K)?;
    let d_w = DeviceBuffer::<f32>::new(device, N_TOKENS * TOP_K)?;
    airun_cuda::hybrid::moe_router(
        d_l.as_ptr(),
        d_ids.as_mut_ptr(),
        d_w.as_mut_ptr(),
        N_TOKENS,
        N_EXPERTS,
        TOP_K,
        true,
        stream,
    )?;
    let ids = d_ids.to_vec(stream)?;
    let weights = d_w.to_vec(stream)?;

    let mut ok = true;
    let mut worst_weight_err = 0f32;
    for t in 0..N_TOKENS {
        let row = &logits[t * N_EXPERTS..(t + 1) * N_EXPERTS];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|e| e / sum).collect();

        let mut order: Vec<usize> = (0..N_EXPERTS).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let expected: Vec<i32> = order[..TOP_K].iter().map(|&i| i as i32).collect();
        let got = &ids[t * TOP_K..(t + 1) * TOP_K];
        ok &= got == expected.as_slice();

        // Selected weights must be renormalized to sum to one.
        let total: f32 = weights[t * TOP_K..(t + 1) * TOP_K].iter().sum();
        worst_weight_err = worst_weight_err.max((total - 1.0).abs());

        let denom: f32 = expected.iter().map(|&e| probs[e as usize]).sum();
        for (j, &e) in expected.iter().enumerate() {
            let want = probs[e as usize] / denom;
            worst_weight_err = worst_weight_err.max((weights[t * TOP_K + j] - want).abs());
        }
    }

    report.case(
        "moe router (softmax + top-k)",
        format!("expert ids match: {ok}  weight err {worst_weight_err:.3e}"),
        ok && worst_weight_err <= 1e-5,
    );
    Ok(())
}

fn test_moe_ffn(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N_EMBD: usize = 128;
    // 128 wide so the tensor-core grouped kernels (128-wide slices) take it.
    const FF: usize = 128;
    const N_EXPERTS: usize = 6;
    const TOP_K: usize = 2;
    const N_TOKENS: usize = 4;

    let ty = GgmlType::Q8_0;
    let layout = ty.layout().unwrap();
    let elems = layout.elements as usize;
    let mut rng = Rng::new(0x17_0000);

    // Expert stacks: [n_experts][rows][row_bytes], contiguous per expert.
    let gate_row_bytes = (N_EMBD / elems) * layout.bytes as usize;
    let down_row_bytes = (FF / elems) * layout.bytes as usize;
    let gate_stride = FF * gate_row_bytes;
    let down_stride = N_EMBD * down_row_bytes;

    let mut gate_w = Vec::new();
    let mut up_w = Vec::new();
    let mut down_w = Vec::new();
    for _ in 0..N_EXPERTS {
        gate_w.extend_from_slice(&random_blocks(&mut rng, ty, FF * N_EMBD / elems));
        up_w.extend_from_slice(&random_blocks(&mut rng, ty, FF * N_EMBD / elems));
        down_w.extend_from_slice(&random_blocks(&mut rng, ty, N_EMBD * FF / elems));
    }

    let x = rng.floats(N_TOKENS * N_EMBD);
    let ids: Vec<i32> = (0..N_TOKENS * TOP_K)
        .map(|i| ((i * 3 + 1) % N_EXPERTS) as i32)
        .collect();
    let weights: Vec<f32> = (0..N_TOKENS * TOP_K).map(|i| 0.3 + 0.1 * (i % 4) as f32).collect();

    // CPU reference.
    let decode_row = |packed: &[u8], base: usize, k: usize| -> Vec<f32> {
        let mut out = vec![0f32; k];
        dequant::dequantize(ty, &packed[base..], k, &mut out).unwrap();
        out
    };

    // NVFP4 expert stacks carry a per-tensor global scale for gate and up,
    // applied before the SwiGLU; `reference(sg, su, per)` takes it, and with
    // `per` each expert's own gate, up and down scales (ModelOpt exports).
    let reference = |sg: f32, su: f32, per: Option<&[[f32; 3]]>| -> Vec<f32> {
    let mut cpu = vec![0f32; N_TOKENS * N_EMBD];
    for t in 0..N_TOKENS {
        let xt = &x[t * N_EMBD..(t + 1) * N_EMBD];
        for slot in 0..TOP_K {
            let e = ids[t * TOP_K + slot] as usize;
            let [pg, pu, pd] = per.map_or([1.0; 3], |p| p[e]);
            let w = weights[t * TOP_K + slot] * pd;

            let mut h = vec![0f32; FF];
            for r in 0..FF {
                let g = decode_row(&gate_w, e * gate_stride + r * gate_row_bytes, N_EMBD);
                let u = decode_row(&up_w, e * gate_stride + r * gate_row_bytes, N_EMBD);
                let gd: f32 = sg * pg * g.iter().zip(xt).map(|(a, b)| a * b).sum::<f32>();
                let ud: f32 = su * pu * u.iter().zip(xt).map(|(a, b)| a * b).sum::<f32>();
                h[r] = (gd / (1.0 + (-gd).exp())) * ud;
            }
            for r in 0..N_EMBD {
                let d = decode_row(&down_w, e * down_stride + r * down_row_bytes, FF);
                let dot: f32 = d.iter().zip(&h).map(|(a, b)| a * b).sum();
                cpu[t * N_EMBD + r] += w * dot;
            }
        }
    }
    cpu
    };
    let cpu = reference(1.0, 1.0, None);

    let d_gate = DeviceBuffer::<u8>::from_slice(device, &gate_w, stream)?;
    let d_up = DeviceBuffer::<u8>::from_slice(device, &up_w, stream)?;
    let d_down = DeviceBuffer::<u8>::from_slice(device, &down_w, stream)?;
    let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
    let d_ids = DeviceBuffer::<i32>::from_slice(device, &ids, stream)?;
    let d_w = DeviceBuffer::<f32>::from_slice(device, &weights, stream)?;
    let d_h = DeviceBuffer::<f32>::new(device, N_TOKENS * TOP_K * FF)?;
    let d_y = DeviceBuffer::<f32>::zeroed(device, N_TOKENS * N_EMBD, stream)?;

    airun_cuda::hybrid::moe_gate_up(
        ops::KernelType(ty.id() as i32),
        d_gate.as_ptr(),
        d_up.as_ptr(),
        d_x.as_ptr(),
        d_ids.as_ptr(),
        d_h.as_mut_ptr(),
        N_EMBD,
        FF,
        N_TOKENS,
        TOP_K,
        gate_row_bytes,
        gate_stride,
        std::ptr::null_mut(),
        (1.0, 1.0),
        std::ptr::null(),
        stream,
    )?;
    airun_cuda::hybrid::moe_down(
        ops::KernelType(ty.id() as i32),
        d_down.as_ptr(),
        d_h.as_ptr(),
        d_ids.as_ptr(),
        d_w.as_ptr(),
        d_y.as_mut_ptr(),
        FF,
        N_EMBD,
        N_TOKENS,
        TOP_K,
        down_row_bytes,
        down_stride,
        std::ptr::null_mut(),
        stream,
    )?;
    let gpu = d_y.to_vec(stream)?;

    let (abs, rel) = compare(&cpu, &gpu);
    // Two all-zero arrays would compare perfectly and prove nothing, so the
    // output magnitude is part of the assertion.
    let peak = scale_of(&cpu).max(scale_of(&gpu));
    report.case(
        "moe expert ffn (gate/up/down)",
        format!("max_abs {abs:.3e}  max_rel {rel:.3e}  output peak {peak:.3e}"),
        rel <= 1e-3 && peak > 1e-3,
    );

    // The decode's integer kernels (activations as int8 per 32): close to the
    // reference within that rounding, measured against the output's peak.
    let q8 = DeviceBuffer::<u8>::new(device, airun_cuda::hybrid::moe_q8_scratch_bytes(N_EMBD, TOP_K, FF))?;
    let d_yq = DeviceBuffer::<f32>::zeroed(device, N_TOKENS * N_EMBD, stream)?;
    airun_cuda::hybrid::moe_gate_up(ops::KernelType(ty.id() as i32), d_gate.as_ptr(), d_up.as_ptr(), d_x.as_ptr(),
        d_ids.as_ptr(), d_h.as_mut_ptr(), N_EMBD, FF, N_TOKENS, TOP_K, gate_row_bytes, gate_stride,
        q8.as_mut_ptr().cast(), (1.0, 1.0), std::ptr::null(), stream)?;
    airun_cuda::hybrid::moe_down(ops::KernelType(ty.id() as i32), d_down.as_ptr(), d_h.as_ptr(), d_ids.as_ptr(),
        d_w.as_ptr(), d_yq.as_mut_ptr(), FF, N_EMBD, N_TOKENS, TOP_K, down_row_bytes, down_stride,
        q8.as_mut_ptr().cast(), stream)?;
    let gpu_q8 = d_yq.to_vec(stream)?;
    let (abs_q8, _) = compare(&cpu, &gpu_q8);
    report.case(
        "moe expert ffn, int8 decode kernels",
        format!("max_abs {abs_q8:.3e} ({:.2}% of the output peak {peak:.3e})", 100.0 * abs_q8 / peak),
        abs_q8 <= 0.02 * peak && peak > 1e-3,
    );

    // Gate and up global scales (NVFP4 `.scale` sidecars), on the f32 and the
    // int8 kernels. Not powers of two, so a missed or swapped one shows.
    const SG: f32 = 0.37;
    const SU: f32 = 1.9;
    let cpu_s = reference(SG, SU, None);
    let peak_s = scale_of(&cpu_s);
    let mut worst_s = 0f32;
    for int8 in [false, true] {
        let scratch = if int8 { q8.as_mut_ptr().cast() } else { std::ptr::null_mut() };
        let d_ys = DeviceBuffer::<f32>::zeroed(device, N_TOKENS * N_EMBD, stream)?;
        airun_cuda::hybrid::moe_gate_up(ops::KernelType(ty.id() as i32), d_gate.as_ptr(), d_up.as_ptr(),
            d_x.as_ptr(), d_ids.as_ptr(), d_h.as_mut_ptr(), N_EMBD, FF, N_TOKENS, TOP_K, gate_row_bytes,
            gate_stride, scratch, (SG, SU), std::ptr::null(), stream)?;
        airun_cuda::hybrid::moe_down(ops::KernelType(ty.id() as i32), d_down.as_ptr(), d_h.as_ptr(),
            d_ids.as_ptr(), d_w.as_ptr(), d_ys.as_mut_ptr(), FF, N_EMBD, N_TOKENS, TOP_K, down_row_bytes,
            down_stride, scratch, stream)?;
        let (a, _) = compare(&cpu_s, &d_ys.to_vec(stream)?);
        worst_s = worst_s.max(a);
    }
    report.case(
        "moe expert ffn, gate/up global scales",
        format!("max_abs {worst_s:.3e} ({:.2}% of the output peak {peak_s:.3e})", 100.0 * worst_s / peak_s),
        worst_s <= 0.02 * peak_s && peak_s > 1e-3,
    );

    // A scale per expert on each stack (ModelOpt exports): the gate's in the
    // kernels, up's and down's on the routing weights (moe_expert_scale).
    let per: Vec<[f32; 3]> = (0..N_EXPERTS).map(|e| {
        let f = e as f32;
        [0.45 + 0.31 * f, 1.7 - 0.23 * f, 0.6 + 0.17 * f]
    }).collect();
    let cpu_p = reference(SG, SU, Some(&per));
    let peak_p = scale_of(&cpu_p);
    let column = |i: usize| DeviceBuffer::<f32>::from_slice(device, &per.iter().map(|p| p[i]).collect::<Vec<_>>(),
        stream);
    let (d_pg, d_pu, d_pd) = (column(0)?, column(1)?, column(2)?);
    let mut worst_p = 0f32;
    for int8 in [false, true] {
        let scratch = if int8 { q8.as_mut_ptr().cast() } else { std::ptr::null_mut() };
        let d_wp = DeviceBuffer::<f32>::from_slice(device, &weights, stream)?;
        airun_cuda::hybrid::moe_expert_scale(d_wp.as_mut_ptr().cast(), d_ids.as_ptr().cast(), d_pu.as_ptr().cast(),
            d_pd.as_ptr().cast(), N_TOKENS * TOP_K, stream)?;
        let d_ys = DeviceBuffer::<f32>::zeroed(device, N_TOKENS * N_EMBD, stream)?;
        airun_cuda::hybrid::moe_gate_up(ops::KernelType(ty.id() as i32), d_gate.as_ptr(), d_up.as_ptr(),
            d_x.as_ptr(), d_ids.as_ptr(), d_h.as_mut_ptr(), N_EMBD, FF, N_TOKENS, TOP_K, gate_row_bytes,
            gate_stride, scratch, (SG, SU), d_pg.as_ptr().cast(), stream)?;
        airun_cuda::hybrid::moe_down(ops::KernelType(ty.id() as i32), d_down.as_ptr(), d_h.as_ptr(),
            d_ids.as_ptr(), d_wp.as_ptr(), d_ys.as_mut_ptr(), FF, N_EMBD, N_TOKENS, TOP_K, down_row_bytes,
            down_stride, scratch, stream)?;
        let (a, _) = compare(&cpu_p, &d_ys.to_vec(stream)?);
        worst_p = worst_p.max(a);
    }
    report.case(
        "moe expert ffn, per-expert scales",
        format!("max_abs {worst_p:.3e} ({:.2}% of the output peak {peak_p:.3e})", 100.0 * worst_p / peak_p),
        worst_p <= 0.02 * peak_p && peak_p > 1e-3,
    );

    // Routing must actually matter: sending every token to a different expert
    // has to change the answer, or the expert offset is being ignored.
    let shifted: Vec<i32> = ids.iter().map(|&e| (e + 1) % N_EXPERTS as i32).collect();
    let d_ids2 = DeviceBuffer::<i32>::from_slice(device, &shifted, stream)?;
    let d_y2 = DeviceBuffer::<f32>::zeroed(device, N_TOKENS * N_EMBD, stream)?;
    airun_cuda::hybrid::moe_gate_up(
        ops::KernelType(ty.id() as i32),
        d_gate.as_ptr(), d_up.as_ptr(), d_x.as_ptr(), d_ids2.as_ptr(), d_h.as_mut_ptr(),
        N_EMBD, FF, N_TOKENS, TOP_K, gate_row_bytes, gate_stride, std::ptr::null_mut(), (1.0, 1.0),
        std::ptr::null(), stream,
    )?;
    airun_cuda::hybrid::moe_down(
        ops::KernelType(ty.id() as i32),
        d_down.as_ptr(), d_h.as_ptr(), d_ids2.as_ptr(), d_w.as_ptr(), d_y2.as_mut_ptr(),
        FF, N_EMBD, N_TOKENS, TOP_K, down_row_bytes, down_stride, std::ptr::null_mut(), stream,
    )?;
    let other = d_y2.to_vec(stream)?;
    let (diff, _) = compare(&gpu, &other);
    report.case(
        "moe expert selection changes output",
        format!("delta between expert sets {diff:.3e}"),
        diff > 1e-3,
    );

    // The expert-major batch path against the token-major kernels: expert 0
    // takes every token's first slot, more than one chunk of pairs, and the
    // other slots spread over the rest. 20 tokens take the f32 grouped
    // kernels, 80 the tensor-core ones. Both run with the gate/up global
    // scales, which the token-major kernels were checked on above.
    for n2 in [20usize, 80] {
    let x2 = rng.floats(n2 * N_EMBD);
    let ids2: Vec<i32> = (0..n2 * TOP_K)
        .map(|i| if i % TOP_K == 0 { 0 } else { ((i / TOP_K) % (N_EXPERTS - 1) + 1) as i32 })
        .collect();
    let w2: Vec<f32> = (0..n2 * TOP_K).map(|i| 0.2 + 0.05 * (i % 7) as f32).collect();
    let d_x2 = DeviceBuffer::<f32>::from_slice(device, &x2, stream)?;
    let d_ids2 = DeviceBuffer::<i32>::from_slice(device, &ids2, stream)?;
    let d_w2 = DeviceBuffer::<f32>::from_slice(device, &w2, stream)?;
    let d_h2 = DeviceBuffer::<f32>::new(device, n2 * TOP_K * FF)?;
    let kt = ops::KernelType(ty.id() as i32);
    let token_major = DeviceBuffer::<f32>::zeroed(device, n2 * N_EMBD, stream)?;
    airun_cuda::hybrid::moe_gate_up(kt, d_gate.as_ptr(), d_up.as_ptr(), d_x2.as_ptr(), d_ids2.as_ptr(),
        d_h2.as_mut_ptr(), N_EMBD, FF, n2, TOP_K, gate_row_bytes, gate_stride, std::ptr::null_mut(), (SG, SU),
        d_pg.as_ptr().cast(), stream)?;
    airun_cuda::hybrid::moe_down(kt, d_down.as_ptr(), d_h2.as_ptr(), d_ids2.as_ptr(), d_w2.as_ptr(),
        token_major.as_mut_ptr(), FF, N_EMBD, n2, TOP_K, down_row_bytes, down_stride, std::ptr::null_mut(), stream)?;
    let grouped = DeviceBuffer::<f32>::zeroed(device, n2 * N_EMBD, stream)?;
    let scratch = DeviceBuffer::<i32>::new(device, N_EXPERTS)?;
    let offsets = DeviceBuffer::<i32>::new(device, N_EXPERTS + 1)?;
    let perm = DeviceBuffer::<i32>::new(device, n2 * TOP_K)?;
    let ypair = DeviceBuffer::<f32>::new(device, n2 * TOP_K * N_EMBD)?;
    let xh = DeviceBuffer::<u16>::new(device, n2 * N_EMBD)?;
    airun_cuda::hybrid::moe_sort(d_ids2.as_ptr(), n2 * TOP_K, N_EXPERTS, scratch.as_mut_ptr(), offsets.as_mut_ptr(),
        perm.as_mut_ptr(), stream)?;
    let ew = |base: *const std::ffi::c_void, stride: usize, row_bytes: usize, scale: f32,
              escale: *const std::ffi::c_void| {
        airun_cuda::hybrid::ExpertWeights {
            ty: kt, tab: std::ptr::null(), base, stride, row_bytes, resident: std::ptr::null(), scale, escale }
    };
    // With the per-expert gate scales too, on both sides.
    airun_cuda::hybrid::moe_grouped(ew(d_gate.as_ptr(), gate_stride, gate_row_bytes, SG, d_pg.as_ptr().cast()),
        ew(d_up.as_ptr(), gate_stride, gate_row_bytes, SU, std::ptr::null()),
        ew(d_down.as_ptr(), down_stride, down_row_bytes, 1.0, std::ptr::null()),
        d_x2.as_ptr(), perm.as_ptr(), offsets.as_ptr(), d_w2.as_ptr(), d_h2.as_mut_ptr(), ypair.as_mut_ptr(),
        grouped.as_mut_ptr(), N_EMBD, FF, n2, TOP_K, N_EXPERTS, xh.as_mut_ptr(), None, stream)?;
    let (a, b) = (token_major.to_vec(stream)?, grouped.to_vec(stream)?);
    // On sm_80+ the grouped kernels multiply in fp16 on the tensor cores
    // (f32 accumulation), so they agree with the f32 token-major kernels to
    // fp16 rounding; elsewhere only the order of the sums differs.
    let (abs, _) = compare(&a, &b);
    let peak = scale_of(&a);
    report.case(&format!("moe expert-major batch vs token-major, {n2} tokens"),
        format!("max_abs {abs:.3e}, peak {peak:.3e}"), abs <= peak * 2e-3 && peak > 1e-3);
    }
    Ok(())
}

/// The batch's integer expert kernels (hybrid::moe_mmq, then the grouped
/// combine) against the CPU, for Q8_0 and NVFP4 stacks with the scales a
/// ModelOpt export brings: gate and up global ones, and one per expert on each
/// stack (the gate's into the kernels, up's and down's on the routing
/// weights). 8 and 96 tokens take the 32-token tiles, 320 the 64-token ones;
/// one expert gets every token's first slot, one gets none. At 8 tokens the
/// integer kernels per (token, expert) pair, which run_moe picks there, too.
fn test_moe_mmq(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    // The integer kernels copy weights 8 groups of 32 at a time.
    const N_EMBD: usize = 256;
    const FF: usize = 256;
    const N_EXPERTS: usize = 6;
    const TOP_K: usize = 2;
    const SG: f32 = 0.37;
    const SU: f32 = 1.9;
    let mut rng = Rng::new(0x17_1000);
    for ty in [GgmlType::Q8_0, GgmlType::NVFP4] {
        let layout = ty.layout().unwrap();
        let elems = layout.elements as usize;
        let gate_row_bytes = N_EMBD / elems * layout.bytes as usize;
        let down_row_bytes = FF / elems * layout.bytes as usize;
        let (gate_stride, down_stride) = (FF * gate_row_bytes, N_EMBD * down_row_bytes);
        let mut stack = |n: usize| {
            let mut b = random_blocks(&mut rng, ty, n / elems);
            if ty == GgmlType::NVFP4 {
                // Run scales of 2^-5..2^-1, as an export's are once its global
                // scale is out: random bytes reach 224 and push the SwiGLU's
                // outputs past what the int8 path's half-precision scales hold.
                for block in b.chunks_mut(36) {
                    for s in &mut block[..4] {
                        *s = ((3 + rng.byte() % 5) << 3) | (rng.byte() & 7);
                    }
                }
            }
            b
        };
        let (gate_w, up_w, down_w) =
            (stack(N_EXPERTS * FF * N_EMBD), stack(N_EXPERTS * FF * N_EMBD), stack(N_EXPERTS * N_EMBD * FF));
        let deq = |packed: &[u8], n: usize| {
            let mut out = vec![0f32; n];
            dequant::dequantize(ty, packed, n, &mut out).unwrap();
            out
        };
        let (gate_f, up_f, down_f) = (deq(&gate_w, N_EXPERTS * FF * N_EMBD), deq(&up_w, N_EXPERTS * FF * N_EMBD),
            deq(&down_w, N_EXPERTS * N_EMBD * FF));
        let per: Vec<[f32; 3]> = (0..N_EXPERTS).map(|e| {
            let f = e as f32;
            [0.45 + 0.31 * f, 1.7 - 0.23 * f, 0.6 + 0.17 * f]
        }).collect();
        let kt = ops::KernelType(ty.id() as i32);
        let d_gate = DeviceBuffer::<u8>::from_slice(device, &gate_w, stream)?;
        let d_up = DeviceBuffer::<u8>::from_slice(device, &up_w, stream)?;
        let d_down = DeviceBuffer::<u8>::from_slice(device, &down_w, stream)?;
        let column = |i: usize| DeviceBuffer::<f32>::from_slice(device,
            &per.iter().map(|p| p[i]).collect::<Vec<_>>(), stream);
        let (d_pg, d_pu, d_pd) = (column(0)?, column(1)?, column(2)?);
        let ew = |base: *const std::ffi::c_void, stride: usize, row_bytes: usize, scale: f32,
                  escale: *const std::ffi::c_void| airun_cuda::hybrid::ExpertWeights {
            ty: kt, tab: std::ptr::null(), base, stride, row_bytes, resident: std::ptr::null(), scale, escale };
        let (g, u, d) = (ew(d_gate.as_ptr(), gate_stride, gate_row_bytes, SG, d_pg.as_ptr().cast()),
            ew(d_up.as_ptr(), gate_stride, gate_row_bytes, SU, std::ptr::null()),
            ew(d_down.as_ptr(), down_stride, down_row_bytes, 1.0, std::ptr::null()));
        if !airun_cuda::hybrid::moe_mmq_supported(&g, &u, &d, N_EMBD, FF) {
            println!("  skip  moe integer expert kernels {ty}: needs sm_80 or newer");
            continue;
        }
        for n in [8usize, 96, 320] {
            let x = rng.floats(n * N_EMBD);
            let ids: Vec<i32> = (0..n * TOP_K)
                .map(|i| if i % TOP_K == 0 { 0 } else { ((i / TOP_K) % (N_EXPERTS - 2) + 1) as i32 })
                .collect();
            let w: Vec<f32> = (0..n * TOP_K).map(|i| 0.2 + 0.05 * (i % 7) as f32).collect();

            let mut cpu = vec![0f32; n * N_EMBD];
            let mut h = vec![0f32; FF];
            for t in 0..n {
                let xt = &x[t * N_EMBD..(t + 1) * N_EMBD];
                for slot in 0..TOP_K {
                    let e = ids[t * TOP_K + slot] as usize;
                    let [pg, pu, pd] = per[e];
                    for (r, hr) in h.iter_mut().enumerate() {
                        let row = (e * FF + r) * N_EMBD;
                        let dot = |m: &[f32]| m[row..row + N_EMBD].iter().zip(xt).map(|(a, b)| a * b).sum::<f32>();
                        let (gd, ud) = (SG * pg * dot(&gate_f), SU * pu * dot(&up_f));
                        *hr = gd / (1.0 + (-gd).exp()) * ud;
                    }
                    let wt = w[t * TOP_K + slot] * pd;
                    for c in 0..N_EMBD {
                        let row = &down_f[(e * N_EMBD + c) * FF..(e * N_EMBD + c + 1) * FF];
                        cpu[t * N_EMBD + c] += wt * row.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
                    }
                }
            }

            let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
            let d_ids = DeviceBuffer::<i32>::from_slice(device, &ids, stream)?;
            let d_w = DeviceBuffer::<f32>::from_slice(device, &w, stream)?;
            airun_cuda::hybrid::moe_expert_scale(d_w.as_mut_ptr().cast(), d_ids.as_ptr().cast(),
                d_pu.as_ptr().cast(), d_pd.as_ptr().cast(), n * TOP_K, stream)?;
            let scratch = DeviceBuffer::<i32>::new(device, N_EXPERTS)?;
            let offsets = DeviceBuffer::<i32>::new(device, N_EXPERTS + 1)?;
            let perm = DeviceBuffer::<i32>::new(device, n * TOP_K)?;
            airun_cuda::hybrid::moe_sort(d_ids.as_ptr(), n * TOP_K, N_EXPERTS, scratch.as_mut_ptr(),
                offsets.as_mut_ptr(), perm.as_mut_ptr(), stream)?;
            let (xq_bytes, hq_bytes) = airun_cuda::hybrid::moe_mmq_scratch_bytes(N_EMBD, FF, TOP_K);
            let xq = DeviceBuffer::<u8>::new(device, n * xq_bytes)?;
            let hq = DeviceBuffer::<u8>::new(device, n * hq_bytes)?;
            let d_h = DeviceBuffer::<f32>::new(device, n * TOP_K * FF)?;
            let ypair = DeviceBuffer::<f32>::new(device, n * TOP_K * N_EMBD)?;
            let xh = DeviceBuffer::<u16>::new(device, n * N_EMBD)?;
            let d_y = DeviceBuffer::<f32>::zeroed(device, n * N_EMBD, stream)?;
            airun_cuda::hybrid::moe_mmq(&g, &u, &d, d_x.as_ptr().cast(), xq.as_mut_ptr().cast(),
                perm.as_ptr().cast(), offsets.as_ptr().cast(), d_h.as_mut_ptr().cast(), hq.as_mut_ptr().cast(),
                ypair.as_mut_ptr().cast(), N_EMBD, FF, n, TOP_K, N_EXPERTS, stream)?;
            airun_cuda::hybrid::moe_grouped_phase(g, u, d, d_x.as_ptr().cast(), perm.as_ptr().cast(),
                offsets.as_ptr().cast(), d_w.as_ptr().cast(), d_h.as_mut_ptr().cast(), ypair.as_mut_ptr().cast(),
                d_y.as_mut_ptr().cast(), N_EMBD, FF, n, TOP_K, N_EXPERTS, xh.as_mut_ptr().cast(), None,
                airun_cuda::hybrid::GROUPED_COMBINE, stream)?;
            let gpu = d_y.to_vec(stream)?;
            // Both activations go through int8 (per 32): within that rounding
            // of the output's peak, as the decode's integer kernels.
            let (abs, _) = compare(&cpu, &gpu);
            let peak = scale_of(&cpu);
            report.case(&format!("moe integer expert kernels {ty}, scaled, {n} tokens"),
                format!("max_abs {abs:.3e} ({:.2}% of the output peak {peak:.3e})", 100.0 * abs / peak),
                abs <= 0.02 * peak && peak > 1e-3);

            if !airun_cuda::hybrid::moe_q8_takes(kt, n) {
                continue;
            }
            let q8 = DeviceBuffer::<u8>::new(device, airun_cuda::hybrid::moe_q8_scratch_bytes(N_EMBD, TOP_K, FF))?;
            let d_y = DeviceBuffer::<f32>::zeroed(device, n * N_EMBD, stream)?;
            airun_cuda::hybrid::moe_gate_up(kt, d_gate.as_ptr(), d_up.as_ptr(), d_x.as_ptr(), d_ids.as_ptr(),
                d_h.as_mut_ptr(), N_EMBD, FF, n, TOP_K, gate_row_bytes, gate_stride, q8.as_mut_ptr().cast(), (SG, SU),
                d_pg.as_ptr().cast(), stream)?;
            airun_cuda::hybrid::moe_down(kt, d_down.as_ptr(), d_h.as_ptr(), d_ids.as_ptr(), d_w.as_ptr(),
                d_y.as_mut_ptr(), FF, N_EMBD, n, TOP_K, down_row_bytes, down_stride, q8.as_mut_ptr().cast(), stream)?;
            let (abs, _) = compare(&cpu, &d_y.to_vec(stream)?);
            report.case(&format!("moe integer expert kernels per pair {ty}, scaled, {n} tokens"),
                format!("max_abs {abs:.3e} ({:.2}% of the output peak {peak:.3e})", 100.0 * abs / peak),
                abs <= 0.02 * peak && peak > 1e-3);
        }
    }
    Ok(())
}

/// The decode's expert kernels for the types Qwen4 Flash-Next keeps its
/// experts in (the IQ lattice types, IQ4, Q2_0), each against the CPU
/// reference on the f32 path and on the integer one, plus the model's two
/// mixes, whose down projection is of another type than gate and up.
fn test_moe_decode_types(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const N_EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const N_TOKENS: usize = 2;
    // (gate/up type, down type, n_embd, expert ff)
    let cases = [
        (GgmlType::IQ4_NL, GgmlType::IQ4_NL, 256, 256),
        (GgmlType::IQ4_XS, GgmlType::IQ4_XS, 256, 256),
        (GgmlType::IQ2_S, GgmlType::IQ2_S, 256, 256),
        (GgmlType::IQ3_XXS, GgmlType::IQ3_XXS, 256, 256),
        (GgmlType::IQ3_S, GgmlType::IQ3_S, 256, 256),
        (GgmlType::Q2_0, GgmlType::Q2_0, 256, 256),
        (GgmlType::IQ3_XXS, GgmlType::IQ4_NL, 512, 640),
        (GgmlType::IQ2_S, GgmlType::Q2_0, 512, 640),
    ];
    let mut rng = Rng::new(0x17_5000);
    for (gty, dty, n_embd, ff) in cases {
        let (gl, dl) = (gty.layout().unwrap(), dty.layout().unwrap());
        let (ge, de) = (gl.elements as usize, dl.elements as usize);
        let g_row = n_embd / ge * gl.bytes as usize;
        let d_row = ff / de * dl.bytes as usize;
        let (g_stride, d_stride) = (ff * g_row, n_embd * d_row);
        let (mut gate_w, mut up_w, mut down_w) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..N_EXPERTS {
            gate_w.extend_from_slice(&random_blocks(&mut rng, gty, ff * n_embd / ge));
            up_w.extend_from_slice(&random_blocks(&mut rng, gty, ff * n_embd / ge));
            down_w.extend_from_slice(&random_blocks(&mut rng, dty, n_embd * ff / de));
        }
        let x = rng.floats(N_TOKENS * n_embd);
        let ids: Vec<i32> = (0..N_TOKENS * TOP_K).map(|i| ((i * 3 + 1) % N_EXPERTS) as i32).collect();
        let weights: Vec<f32> = (0..N_TOKENS * TOP_K).map(|i| 0.3 + 0.1 * (i % 4) as f32).collect();

        let row = |ty: GgmlType, packed: &[u8], base: usize, k: usize| -> Vec<f32> {
            let mut out = vec![0f32; k];
            dequant::dequantize(ty, &packed[base..], k, &mut out).unwrap();
            out
        };
        let mut cpu = vec![0f32; N_TOKENS * n_embd];
        for t in 0..N_TOKENS {
            let xt = &x[t * n_embd..(t + 1) * n_embd];
            for slot in 0..TOP_K {
                let e = ids[t * TOP_K + slot] as usize;
                let h: Vec<f32> = (0..ff).map(|r| {
                    let gd: f32 = row(gty, &gate_w, e * g_stride + r * g_row, n_embd).iter().zip(xt).map(|(a, b)| a * b).sum();
                    let ud: f32 = row(gty, &up_w, e * g_stride + r * g_row, n_embd).iter().zip(xt).map(|(a, b)| a * b).sum();
                    gd / (1.0 + (-gd).exp()) * ud
                }).collect();
                for r in 0..n_embd {
                    let dot: f32 = row(dty, &down_w, e * d_stride + r * d_row, ff).iter().zip(&h).map(|(a, b)| a * b).sum();
                    cpu[t * n_embd + r] += weights[t * TOP_K + slot] * dot;
                }
            }
        }

        let d_gate = DeviceBuffer::<u8>::from_slice(device, &gate_w, stream)?;
        let d_up = DeviceBuffer::<u8>::from_slice(device, &up_w, stream)?;
        let d_down = DeviceBuffer::<u8>::from_slice(device, &down_w, stream)?;
        let d_x = DeviceBuffer::<f32>::from_slice(device, &x, stream)?;
        let d_ids = DeviceBuffer::<i32>::from_slice(device, &ids, stream)?;
        let d_w = DeviceBuffer::<f32>::from_slice(device, &weights, stream)?;
        let d_h = DeviceBuffer::<f32>::new(device, N_TOKENS * TOP_K * ff)?;
        let q8 = DeviceBuffer::<u8>::new(device, airun_cuda::hybrid::moe_q8_scratch_bytes(n_embd, TOP_K, ff))?;
        let peak = scale_of(&cpu);
        for int8 in [false, true] {
            let scratch = if int8 { q8.as_mut_ptr().cast() } else { std::ptr::null_mut() };
            let d_y = DeviceBuffer::<f32>::zeroed(device, N_TOKENS * n_embd, stream)?;
            airun_cuda::hybrid::moe_gate_up(ops::KernelType(gty.id() as i32), d_gate.as_ptr(), d_up.as_ptr(),
                d_x.as_ptr(), d_ids.as_ptr(), d_h.as_mut_ptr(), n_embd, ff, N_TOKENS, TOP_K, g_row, g_stride,
                scratch, (1.0, 1.0), std::ptr::null(), stream)?;
            airun_cuda::hybrid::moe_down(ops::KernelType(dty.id() as i32), d_down.as_ptr(), d_h.as_ptr(),
                d_ids.as_ptr(), d_w.as_ptr(), d_y.as_mut_ptr(), ff, n_embd, N_TOKENS, TOP_K, d_row, d_stride,
                scratch, stream)?;
            let gpu = d_y.to_vec(stream)?;
            let (abs, _) = compare(&cpu, &gpu);
            // The int8 path rounds the activations to 8 bits per 32 (twice:
            // the input and h), the f32 one only reorders the sums.
            let bound = if int8 { 0.02 } else { 1e-4 };
            report.case(
                &format!("moe {gty}/{dty} experts, {}", if int8 { "int8" } else { "f32" }),
                format!("max_abs {abs:.3e} ({:.3}% of the output peak {peak:.3e})", 100.0 * abs / peak),
                abs <= bound * peak && peak > 1e-3,
            );
        }
    }
    Ok(())
}

fn test_attention(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    // Cover the shapes real models actually use. head_dim 256 with GQA 4x is
    // Qwen3.5's attention layer and sits exactly at the kernel's per-lane limit,
    // which is where an off-by-one in the register blocking would show up.
    let few = [40, 55, 70];
    attention_case(device, stream, report, 8, 2, 64, "head_dim 64, GQA 4x", &few)?;
    attention_case(device, stream, report, 16, 4, 256, "head_dim 256, GQA 4x", &few)?;
    attention_case(device, stream, report, 16, 2, 128, "head_dim 128, GQA 8x", &few)?;
    // 50 contiguous positions, as a prefill chunk arrives: the tensor-core
    // (flash) kernel on sm_80+, with a partial last query tile.
    let chunk: Vec<i32> = (20..70).collect();
    attention_case(device, stream, report, 8, 2, 64, "head_dim 64, 50-token prefill", &chunk)?;
    attention_case(device, stream, report, 16, 2, 128, "head_dim 128, 50-token prefill", &chunk)?;
    attention_case(device, stream, report, 16, 4, 256, "head_dim 256, 50-token prefill", &chunk)?;
    test_split_attention_long(device, stream, report)?;
    test_split_attention_random(device, stream, report)?;
    test_qsa(device, stream, report)?;
    test_fused_prologue(device, stream, report)?;
    test_argmax(device, stream, report)?;
    test_topk(device, stream, report)?;
    test_draft_draw(device, stream, report)?;
    for kv in [ops::KvType::Q8_0, ops::KvType::Q4_0] {
        test_kv_quant(device, stream, report, kv)?;
        test_kv_quant_prefill_raw(device, stream, report, kv)?;
    }
    Ok(())
}

/// Prefill attention at head_dim 256 over a quantized cache, whose rows are
/// whole 16-byte units, so the flash kernel stages them raw and decodes them
/// in shared memory. Caches encoded on the CPU, reference decoded by
/// dequant.rs; the visible keys end inside a tile, and both the fp32 and the
/// per-tile fp16 P.V forms run.
fn test_kv_quant_prefill_raw(device: i32, stream: &Stream, report: &mut Report, kv: ops::KvType) -> Result<()> {
    const N_HEADS: usize = 8;
    const N_KV: usize = 2;
    const DIM: usize = 256;
    const MAX_SEQ: usize = 300;
    const CHUNK: usize = 40;
    let ty = match kv { ops::KvType::Q8_0 => GgmlType::Q8_0, _ => GgmlType::Q4_0 };
    let mut rng = Rng::new(0x4B56_0256 + kv.row_bytes(DIM) as u64);
    let k_raw = rng.floats(N_KV * MAX_SEQ * DIM);
    let v_raw = rng.floats(N_KV * MAX_SEQ * DIM);
    let (mut kq, mut vq) = (Vec::new(), Vec::new());
    airun_gguf::quantize(ty, &k_raw, DIM, &mut kq)?;
    airun_gguf::quantize(ty, &v_raw, DIM, &mut vq)?;
    let (mut k, mut v) = (vec![0f32; k_raw.len()], vec![0f32; v_raw.len()]);
    dequant::dequantize(ty, &kq, k.len(), &mut k)?;
    dequant::dequantize(ty, &vq, v.len(), &mut v)?;

    let scale = 1.0 / (DIM as f32).sqrt();
    let qc = rng.floats(CHUNK * N_HEADS * DIM);
    let pos_c: Vec<i32> = (227..227 + CHUNK as i32).collect();
    let mut want = vec![0f32; CHUNK * N_HEADS * DIM];
    for (t, &p) in pos_c.iter().enumerate() {
        for h in 0..N_HEADS {
            let kvh = h / (N_HEADS / N_KV);
            let qv = &qc[(t * N_HEADS + h) * DIM..][..DIM];
            let scores: Vec<f32> = (0..=p as usize).map(|j| {
                qv.iter().zip(&k[(kvh * MAX_SEQ + j) * DIM..][..DIM]).map(|(a, b)| a * b).sum::<f32>() * scale
            }).collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (j, e) in exps.iter().enumerate() {
                for d in 0..DIM {
                    want[(t * N_HEADS + h) * DIM + d] += e / sum * v[(kvh * MAX_SEQ + j) * DIM + d];
                }
            }
        }
    }
    let d_k = DeviceBuffer::from_slice(device, &kq, stream)?;
    let d_v = DeviceBuffer::from_slice(device, &vq, stream)?;
    let d_q = DeviceBuffer::from_slice(device, &qc, stream)?;
    let d_p = DeviceBuffer::from_slice(device, &pos_c, stream)?;
    let d_o = DeviceBuffer::<f32>::new(device, CHUNK * N_HEADS * DIM)?;
    let mut worst = [0f32; 2];
    // `keys` only picks the P.V form: 4096 takes the per-tile fp16 sums.
    for (i, keys) in [MAX_SEQ, 4096].into_iter().enumerate() {
        ops::attention_masked(d_o.as_mut_ptr(), d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_p.as_ptr(), CHUNK,
            N_HEADS, N_KV, DIM, MAX_SEQ, scale, 0, kv, None, keys, stream)?;
        worst[i] = compare(&want, &d_o.to_vec(stream)?).0;
    }
    report.case(&format!("{CHUNK}-token prefill attention, head_dim 256, over {} cache (raw tiles)", kv.name()),
        format!("max_abs {:.3e}  fp16 P.V {:.3e}", worst[0], worst[1]), worst[0] <= 3e-3 && worst[1] <= 3e-3);
    Ok(())
}

/// GPU argmax against the sampler's rule: first maximum wins, NaN never does,
/// and index 0 when nothing beats -inf.
fn test_argmax(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    let cpu = |v: &[f32]| -> i32 {
        let (mut best, mut val) = (0i32, f32::NEG_INFINITY);
        for (i, &x) in v.iter().enumerate() {
            if x > val { val = x; best = i as i32; }
        }
        best
    };
    let mut rng = Rng::new(0xA7_6000);
    let mut cases: Vec<Vec<f32>> = Vec::new();
    cases.push(rng.floats(151_936));
    let mut tie = rng.floats(100_000);
    tie[777] = 5.0; tie[50_001] = 5.0; tie[99_999] = 5.0;   // first of equal maxima
    cases.push(tie);
    let mut nan = rng.floats(4097);
    nan[10] = f32::NAN; nan[11] = 3.0;
    cases.push(nan);
    cases.push(vec![f32::NEG_INFINITY; 300]);
    cases.push(vec![-1.0]);
    // Maxima in the last element and in the first, where the two passes split.
    let mut last = rng.floats(151_936);
    last[151_935] = 9.0;
    cases.push(last);
    let mut first = rng.floats(70_000);
    first[0] = 9.0;
    cases.push(first);
    let out = DeviceBuffer::<i32>::new(device, 1)?;
    let scratch = DeviceBuffer::<i32>::new(device, ops::ARGMAX_SCRATCH)?;
    let mut bad = 0;
    for c in &cases {
        let d = DeviceBuffer::from_slice(device, c, stream)?;
        ops::argmax(d.as_ptr(), c.len(), out.as_mut_ptr(), scratch.as_mut_ptr(), std::ptr::null_mut(), stream)?;
        if out.to_vec(stream)?[0] != cpu(c) { bad += 1; }
    }
    report.case("argmax on the GPU matches the sampler", format!("{bad} of {} cases differ", cases.len()), bad == 0);

    // The chained decode graph's position bump: +1 per call, after the pick.
    let bump = DeviceBuffer::<i32>::from_slice(device, &[41], stream)?;
    let d = DeviceBuffer::from_slice(device, &cases[0], stream)?;
    ops::argmax(d.as_ptr(), cases[0].len(), out.as_mut_ptr(), scratch.as_mut_ptr(), bump.as_mut_ptr(), stream)?;
    let bumped = bump.to_vec(stream)?[0];
    report.case("argmax position bump", format!("41 -> {bumped}"), bumped == 42 && out.to_vec(stream)?[0] == cpu(&cases[0]));
    Ok(())
}
/// GPU top-k per row (sparse sampling's candidates) against a CPU sort:
/// same values and indices in the same order, ties to the smaller index, NaN
/// as -inf, short rows padded with (-inf, n).
fn test_topk(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    let cpu = |v: &[f32], k: usize| -> (Vec<f32>, Vec<i32>) {
        let key = |x: f32| if x.is_nan() { f32::NEG_INFINITY } else { x };
        let mut ids: Vec<usize> = (0..v.len()).collect();
        ids.sort_by(|&a, &b| key(v[b]).total_cmp(&key(v[a])).then(a.cmp(&b)));
        let mut vals: Vec<f32> = ids.iter().take(k).map(|&i| key(v[i])).collect();
        let mut idx: Vec<i32> = ids.iter().take(k).map(|&i| i as i32).collect();
        // The GPU marks -inf entries as padding (index n).
        for j in 0..idx.len() {
            if vals[j] == f32::NEG_INFINITY { idx[j] = v.len() as i32; }
        }
        while vals.len() < k { vals.push(f32::NEG_INFINITY); idx.push(v.len() as i32); }
        (vals, idx)
    };
    let mut rng = Rng::new(0x70_9C);
    let mut bad = 0;
    let mut total = 0;
    for &(rows, n, k) in &[(5usize, 248_320usize, 64usize), (1, 151_936, 40), (3, 4097, 64), (2, 50, 64), (4, 262_144, 1)] {
        let mut x = rng.floats(rows * n);
        if n > 1000 {
            // Ties across chunks, a NaN, and maxima at both ends.
            x[17] = 9.0; x[n - 1] = 9.0; x[5000.min(n - 2)] = 9.0; x[3] = f32::NAN;
        }
        let d = DeviceBuffer::from_slice(device, &x, stream)?;
        let out = DeviceBuffer::<f32>::new(device, 2 * rows * k)?;
        let scratch = DeviceBuffer::<f32>::new(device, ops::topk_scratch(rows, n, k).expect("fits"))?;
        ops::topk_rows(d.as_ptr(), rows, n, k, out.as_mut_ptr(), scratch.as_mut_ptr(), stream)?;
        let got = out.to_vec(stream)?;
        for r in 0..rows {
            total += 1;
            let (wv, wi) = cpu(&x[r * n..(r + 1) * n], k);
            let gv = &got[r * k..(r + 1) * k];
            let gi: Vec<i32> = got[rows * k + r * k..rows * k + (r + 1) * k].iter().map(|f| f.to_bits() as i32).collect();
            if gv != wv.as_slice() || gi != wi { bad += 1; }
        }
    }
    report.case("top-k rows on the GPU match a sort", format!("{bad} of {total} rows differ"), bad == 0);
    Ok(())
}
/// A draft must be drawn from the distribution the sampler would draw from over
/// the same logits, its penalties over the last words and the drafts before
/// this one included; the host is told that distribution and relies on it.
fn test_draft_draw(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const K: usize = 32;
    const N: usize = 24_576;
    const BASE: usize = 16_384;
    /// Tokens the penalties look back over, and the drafts before this one.
    const LAST: usize = 24;
    const BEFORE: usize = 3;
    let mut rng = Rng::new(0xD4_AF7);
    let (mut bad, mut total, mut worst) = (0, 0, 0f32);
    // (temperature, top-p, min-p, top-k, repeat, presence, frequency)
    for (i, set) in [(0.7f32, 0.95f32, 0.05f32, 20usize, 1.1f32, 0f32, 0f32), (0.4, 0.9, 0.05, 20, 1.1, 0.0, 0.0),
        (1.0, 1.0, 0.0, 16, 1.0, 0.6, 0.3), (0.0, 1.0, 0.0, 1, 1.3, 0.0, 0.2), (0.7, 0.95, 0.05, 20, 1.0, 0.0, 0.0)]
        .into_iter().enumerate() {
        let (t, top_p, min_p, top_k, repeat, presence, frequency) = set;
        let mut x: Vec<f32> = rng.floats(N).iter().map(|v| v * 2.0).collect();
        // The best ones among the first rows and the mapped ones, close enough
        // for a penalty to turn them round; one below zero with all the rest.
        let best: Vec<usize> = (0..24).map(|j| if j % 3 == 0 { BASE + 7 * j } else { 131 * j + i }).collect();
        for (j, &b) in best.iter().enumerate() {
            x[b] = 20.0 - 0.3 * j as f32;
        }
        if i == 2 {
            x.iter_mut().for_each(|v| *v -= 30.0);
        }
        let map: Vec<i32> = (0..N - BASE).map(|r| (200_000 - 3 * r) as i32).collect();
        let token = |r: usize| if r >= BASE { map[r - BASE] } else { r as i32 };
        // Older than the window: the best one, which must go unpunished.
        let mut text = vec![token(best[1]); 5];
        text.extend((0..LAST - BEFORE).map(|j| if j % 2 == 0 { token(best[j / 4 * 2]) } else { 9_000 + j as i32 }));
        let drafts = [token(best[3]), 77, token(best[0])];
        let mut row = std::collections::HashMap::new();
        x.iter().enumerate().for_each(|(r, &v)| _ = row.insert(token(r), v));

        let window = [&text[text.len() + BEFORE - LAST..], &drafts].concat();
        let mut count = std::collections::HashMap::new();
        window.iter().for_each(|t| *count.entry(*t).or_insert(0) += 1);
        for (t, c) in &count {
            if let Some(v) = row.get_mut(t) {
                *v = if *v > 0.0 { *v / repeat } else { *v * repeat } - (*c as f32 * frequency + presence);
            }
        }
        let mut want: Vec<(i32, f32)> = row.into_iter().collect();
        want.sort_by(|a, b| b.1.total_cmp(&a.1));
        want.truncate(top_k);
        let top = want[0].1;
        want.iter_mut().for_each(|w| w.1 = if t > 0.0 { ((w.1 - top) / t).exp() } else { 1.0 });
        let sum: f32 = want.iter().map(|w| w.1).sum();
        let mut kept = 0.0;
        let cut = want.iter().take_while(|w| {
            let on = kept == 0.0 || (w.1 >= min_p && kept < top_p * sum);
            kept += if on { w.1 } else { 0.0 };
            on
        }).count();
        want.truncate(cut);

        let mut draw = vec![if t > 0.0 { 1.0 / t } else { 0.0 }, top_p, min_p, top_k as f32, repeat, presence, frequency,
            LAST as f32, text.len() as f32];
        assert_eq!(draw.len(), ops::DRAW_WORDS);
        draw.push(rng.unit().clamp(0.0, 0.999));
        let (draw, d_x) = (DeviceBuffer::from_slice(device, &draw, stream)?, DeviceBuffer::from_slice(device, &x, stream)?);
        let (recent, d_map) = (DeviceBuffer::from_slice(device, &text, stream)?, DeviceBuffer::from_slice(device, &map, stream)?);
        let picks = DeviceBuffer::from_slice(device, &[drafts[0], drafts[1], drafts[2], -1], stream)?;
        let q = DeviceBuffer::<f32>::new(device, 3 * K)?;
        let scratch = DeviceBuffer::<f32>::new(device, ops::topk_scratch(1, N, K).expect("fits"))?;
        ops::draft_draw(d_x.as_ptr(), N, K, draw.as_ptr(), draw.offset_ptr(ops::DRAW_WORDS), recent.as_ptr(), BEFORE,
            d_map.as_ptr(), BASE, picks.offset_ptr(BEFORE), q.as_mut_ptr(), scratch.as_mut_ptr(), stream)?;
        let (q, pick) = (q.to_vec(stream)?, picks.to_vec(stream)?[BEFORE]);
        total += 1;
        let got: Vec<(i32, f32)> = (0..K).filter(|&j| q[j] > 0.0).map(|j| (q[K + j].to_bits() as i32, q[j])).collect();
        let off = want.iter().map(|&(t, w)| (got.iter().find(|g| g.0 == t).map_or(0.0, |g| g.1) - w / kept).abs())
            .fold(0.0, f32::max);
        worst = worst.max(off);
        bad += usize::from(got.len() != want.len() || off > 1e-5 || !got.iter().any(|g| g.0 == pick));
    }
    report.case("a draft is drawn as the sampler would, penalties included",
        format!("{bad} of {total} settings differ, probabilities by up to {worst:.1e}"), bad == 0);
    Ok(())
}

/// The fused attention prologue must reproduce rmsnorm, rope and kv_store run
/// one after another, bit for bit: same q, same cache bytes.
fn test_fused_prologue(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const HEADS: usize = 8;
    const KV_HEADS: usize = 2;
    const DIM: usize = 128;
    const MAX_SEQ: usize = 64;
    const TOKENS: usize = 5;
    let mut rng = Rng::new(0x9E_0000);
    let q = rng.floats(TOKENS * HEADS * DIM);
    let k = rng.floats(TOKENS * KV_HEADS * DIM);
    let v = rng.floats(TOKENS * KV_HEADS * DIM);
    let qn: Vec<f32> = (0..DIM).map(|_| 1.0 + rng.unit() * 0.5).collect();
    let kn: Vec<f32> = (0..DIM).map(|_| 1.0 + rng.unit() * 0.5).collect();
    let pos: Vec<i32> = vec![3, 17, 40, 41, 63];
    let d_qn = DeviceBuffer::from_slice(device, &qn, stream)?;
    let d_kn = DeviceBuffer::from_slice(device, &kn, stream)?;
    let d_pos = DeviceBuffer::from_slice(device, &pos, stream)?;
    // (rope_dim, interleaved): full NeoX, partial (the hybrids' 64 of 128), GPT-J.
    for kv in [ops::KvType::F16, ops::KvType::Q8_0, ops::KvType::Q4_0] {
        for (rope_dim, inter) in [(DIM, false), (64, false), (DIM, true)] {
            let row = kv.row_bytes(DIM);
            let run = |fused: bool| -> Result<(Vec<f32>, Vec<u8>, Vec<u8>)> {
                let d_q = DeviceBuffer::from_slice(device, &q, stream)?;
                let d_k = DeviceBuffer::from_slice(device, &k, stream)?;
                let d_v = DeviceBuffer::from_slice(device, &v, stream)?;
                let kc = DeviceBuffer::<u8>::zeroed(device, KV_HEADS * MAX_SEQ * row, stream)?;
                let vc = DeviceBuffer::<u8>::zeroed(device, KV_HEADS * MAX_SEQ * row, stream)?;
                let rope = Some((rope_dim, ops::RopeParams::plain(1_000_000.0, 1.0), inter));
                if fused {
                    // The heads behind one another, or each with its gate behind it.
                    let apart = DeviceBuffer::from_slice(device, &q.chunks(DIM).flat_map(|h| h.iter().copied()
                        .chain(std::iter::repeat_n(9.0, DIM))).collect::<Vec<f32>>(), stream)?;
                    let from = (rope_dim == 64).then(|| (apart.as_ptr(), 2 * DIM));
                    ops::qk_norm_rope_store(d_q.as_mut_ptr(), from, d_k.as_ptr(), d_v.as_ptr(),
                        d_qn.as_ptr(), d_kn.as_ptr(), kc.as_mut_ptr(), vc.as_mut_ptr(), d_pos.as_ptr(),
                        TOKENS, HEADS, KV_HEADS, DIM, MAX_SEQ, 1e-6, rope, kv, stream)?;
                } else {
                    ops::rmsnorm(d_q.as_mut_ptr(), d_q.as_ptr(), d_qn.as_ptr(), DIM, TOKENS * HEADS, 1e-6, stream)?;
                    ops::rmsnorm(d_k.as_mut_ptr(), d_k.as_ptr(), d_kn.as_ptr(), DIM, TOKENS * KV_HEADS, 1e-6, stream)?;
                    ops::rope(d_q.as_mut_ptr(), d_pos.as_ptr(), TOKENS, HEADS, DIM, rope_dim, ops::RopeParams::plain(1_000_000.0, 1.0), inter, stream)?;
                    ops::rope(d_k.as_mut_ptr(), d_pos.as_ptr(), TOKENS, KV_HEADS, DIM, rope_dim, ops::RopeParams::plain(1_000_000.0, 1.0), inter, stream)?;
                    ops::kv_store(kc.as_mut_ptr(), vc.as_mut_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_pos.as_ptr(),
                        TOKENS, KV_HEADS, DIM, MAX_SEQ, kv, stream)?;
                }
                Ok((d_q.to_vec(stream)?, kc.to_vec(stream)?, vc.to_vec(stream)?))
            };
            let (qa, ka, va) = run(false)?;
            let (qb, kb, vb) = run(true)?;
            let q_diff = qa.iter().zip(&qb).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let c_diff = ka.iter().zip(&kb).filter(|(a, b)| a != b).count()
                + va.iter().zip(&vb).filter(|(a, b)| a != b).count();
            report.case(&format!("fused q/k norm+rope+kv store ({}, rope {rope_dim}{})", kv.name(),
                    if inter { ", interleaved" } else { "" }),
                format!("{q_diff} q values and {c_diff} cache bytes differ"), q_diff == 0 && c_diff == 0);
        }
    }
    Ok(())
}
/// A quantized KV cache is only as good as two mirrors: the GPU encoder must
/// write the bytes quantize.rs writes, and attention must read them the way
/// dequant.rs decodes them. The second check starts from CPU-encoded caches so
/// a bug in one side cannot be cancelled by the same bug in the other.
fn test_kv_quant(device: i32, stream: &Stream, report: &mut Report, kv: ops::KvType) -> Result<()> {
    const N_HEADS: usize = 8;
    const N_KV: usize = 2;
    const DIM: usize = 128;
    const MAX_SEQ: usize = 96;
    let ty = match kv { ops::KvType::Q8_0 => GgmlType::Q8_0, _ => GgmlType::Q4_0 };
    let row = kv.row_bytes(DIM);
    let mut rng = Rng::new(0x4B56_0000 + row as u64);

    // Encoder: three tokens, including an all-zero block, a negative extreme
    // and a tie in magnitude, which is where the Q4_0 scale choice can differ.
    let positions = [5i32, 40, 95];
    let mut k_new = rng.floats(3 * N_KV * DIM);
    let v_new = rng.floats(3 * N_KV * DIM);
    k_new[..32].fill(0.0);
    k_new[32] = -3.0;
    k_new[64] = 2.0;
    k_new[70] = -2.0;
    let d_kn = DeviceBuffer::from_slice(device, &k_new, stream)?;
    let d_vn = DeviceBuffer::from_slice(device, &v_new, stream)?;
    let d_pos = DeviceBuffer::from_slice(device, &positions, stream)?;
    let d_kc = DeviceBuffer::<u8>::zeroed(device, N_KV * MAX_SEQ * row, stream)?;
    let d_vc = DeviceBuffer::<u8>::zeroed(device, N_KV * MAX_SEQ * row, stream)?;
    ops::kv_store(d_kc.as_mut_ptr(), d_vc.as_mut_ptr(), d_kn.as_ptr(), d_vn.as_ptr(),
        d_pos.as_ptr(), 3, N_KV, DIM, MAX_SEQ, kv, stream)?;
    let (kc, vc) = (d_kc.to_vec(stream)?, d_vc.to_vec(stream)?);
    let mut mismatched = 0usize;
    for (t, &pos) in positions.iter().enumerate() {
        for h in 0..N_KV {
            for (src, cache) in [(&k_new, &kc), (&v_new, &vc)] {
                let mut want = Vec::new();
                airun_gguf::quantize(ty, &src[(t * N_KV + h) * DIM..][..DIM], DIM, &mut want)?;
                let got = &cache[(h * MAX_SEQ + pos as usize) * row..][..row];
                mismatched += want.iter().zip(got).filter(|(a, b)| a != b).count();
            }
        }
    }
    report.case(&format!("kv_store {} matches quantize.rs", kv.name()),
        format!("{mismatched} mismatched bytes"), mismatched == 0);

    // Attention: caches encoded on the CPU, reference decoded by dequant.rs.
    let k_raw = rng.floats(N_KV * MAX_SEQ * DIM);
    let v_raw = rng.floats(N_KV * MAX_SEQ * DIM);
    let (mut kq, mut vq) = (Vec::new(), Vec::new());
    airun_gguf::quantize(ty, &k_raw, DIM, &mut kq)?;
    airun_gguf::quantize(ty, &v_raw, DIM, &mut vq)?;
    let (mut k, mut v) = (vec![0f32; k_raw.len()], vec![0f32; v_raw.len()]);
    dequant::dequantize(ty, &kq, k.len(), &mut k)?;
    dequant::dequantize(ty, &vq, v.len(), &mut v)?;

    let q = rng.floats(N_HEADS * DIM);
    let pos = 77usize;
    let scale = 1.0 / (DIM as f32).sqrt();
    let mut cpu = vec![0f32; N_HEADS * DIM];
    for h in 0..N_HEADS {
        let kvh = h / (N_HEADS / N_KV);
        let qv = &q[h * DIM..][..DIM];
        let scores: Vec<f32> = (0..=pos).map(|j| {
            qv.iter().zip(&k[(kvh * MAX_SEQ + j) * DIM..][..DIM]).map(|(a, b)| a * b).sum::<f32>() * scale
        }).collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for (j, e) in exps.iter().enumerate() {
            for d in 0..DIM {
                cpu[h * DIM + d] += e / sum * v[(kvh * MAX_SEQ + j) * DIM + d];
            }
        }
    }

    let d_q = DeviceBuffer::from_slice(device, &q, stream)?;
    let d_k = DeviceBuffer::from_slice(device, &kq, stream)?;
    let d_v = DeviceBuffer::from_slice(device, &vq, stream)?;
    let d_p = DeviceBuffer::from_slice(device, &[pos as i32], stream)?;
    let d_o = DeviceBuffer::<f32>::new(device, N_HEADS * DIM)?;
    ops::attention(d_o.as_mut_ptr(), d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_p.as_ptr(),
        1, N_HEADS, N_KV, DIM, MAX_SEQ, scale, 0, kv, stream)?;
    let (abs, _) = compare(&cpu, &d_o.to_vec(stream)?);
    let partial = DeviceBuffer::<f32>::new(device, N_HEADS * 16 * (DIM + 2))?;
    ops::attention_split(d_o.as_mut_ptr(), &partial, d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(),
        d_p.as_ptr(), N_HEADS, N_KV, DIM, MAX_SEQ, scale, 0, 16, kv, stream)?;
    let (split_abs, _) = compare(&cpu, &d_o.to_vec(stream)?);
    report.case(&format!("attention over {} cache vs dequant.rs", kv.name()),
        format!("max_abs {abs:.3e}  split {split_abs:.3e}"), abs <= 1e-3 && split_abs <= 1e-3);

    // A 20-token prefill chunk over the same cache: the flash kernel's path.
    const CHUNK: usize = 20;
    let qc = rng.floats(CHUNK * N_HEADS * DIM);
    let pos_c: Vec<i32> = (58..58 + CHUNK as i32).collect();
    let mut want = vec![0f32; CHUNK * N_HEADS * DIM];
    for (t, &p) in pos_c.iter().enumerate() {
        for h in 0..N_HEADS {
            let kvh = h / (N_HEADS / N_KV);
            let qv = &qc[(t * N_HEADS + h) * DIM..][..DIM];
            let scores: Vec<f32> = (0..=p as usize).map(|j| {
                qv.iter().zip(&k[(kvh * MAX_SEQ + j) * DIM..][..DIM]).map(|(a, b)| a * b).sum::<f32>() * scale
            }).collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (j, e) in exps.iter().enumerate() {
                for d in 0..DIM {
                    want[(t * N_HEADS + h) * DIM + d] += e / sum * v[(kvh * MAX_SEQ + j) * DIM + d];
                }
            }
        }
    }
    let d_qc = DeviceBuffer::from_slice(device, &qc, stream)?;
    let d_pc = DeviceBuffer::from_slice(device, &pos_c, stream)?;
    let d_oc = DeviceBuffer::<f32>::new(device, CHUNK * N_HEADS * DIM)?;
    ops::attention(d_oc.as_mut_ptr(), d_qc.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_pc.as_ptr(),
        CHUNK, N_HEADS, N_KV, DIM, MAX_SEQ, scale, 0, kv, stream)?;
    let (chunk_abs, _) = compare(&want, &d_oc.to_vec(stream)?);
    report.case(&format!("{CHUNK}-token prefill attention over {} cache", kv.name()),
        format!("max_abs {chunk_abs:.3e}"), chunk_abs <= 3e-3);
    Ok(())
}

/// QSA sparse attention (qwen4exp) against a CPU model of llama.cpp's graph:
/// the pooled block keys, the block scores, the selected cells (ties to the
/// lower block, a partly taken block keeping its first cells) and attention
/// restricted to them, through both the batch mask and the decode list.
fn test_qsa(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::qsa;
    const DIM: usize = 128;
    const HEADS: usize = 4;
    const R: usize = 4;
    const TOP_K: usize = 64;
    const WIDTH: usize = TOP_K + R - 1;
    const CTX: usize = 512;
    const ROPE: usize = 64;
    const EPS: f32 = 1e-6;
    let rope = ops::RopeParams::plain(1e7, 1.0);
    let mut rng = Rng::new(0x05A_0001);

    // Two calls as two prefill chunks: positions 0..300, then 300..420.
    let raw = rng.floats(CTX * DIM);
    let norm: Vec<f32> = rng.floats(DIM).iter().map(|x| 1.0 + 0.5 * x).collect();
    let calls = [(0usize, 300usize), (300, 120)];
    let ring_len = 300 + 64;
    let d_ring = DeviceBuffer::<half::f16>::zeroed(device, ring_len * DIM, stream)?;
    let d_pooled = DeviceBuffer::<half::f16>::zeroed(device, qsa::pooled_len(CTX / R, DIM), stream)?;
    let d_norm = DeviceBuffer::from_slice(device, &norm, stream)?;
    for &(p0, n) in &calls {
        let pos: Vec<i32> = (p0 as i32..(p0 + n) as i32).collect();
        let d_pos = DeviceBuffer::from_slice(device, &pos, stream)?;
        let d_k = DeviceBuffer::from_slice(device, &raw[p0 * DIM..(p0 + n) * DIM], stream)?;
        qsa::store(d_ring.as_mut_ptr(), d_k.as_ptr(), d_pos.as_ptr(), n, DIM, ring_len, stream)?;
        qsa::pool(d_pooled.as_mut_ptr(), d_ring.as_ptr(), d_norm.as_ptr(), d_pos.as_ptr(), n, DIM, R, ring_len,
            CTX / R, EPS, ROPE, rope, stream)?;
    }
    let blocks = 420 / R;
    let mut want_pooled = vec![0f32; blocks * DIM];
    for b in 0..blocks {
        let mean: Vec<f32> = (0..DIM).map(|i| {
            let s: f32 = (0..R).map(|j| half::f16::from_f32(raw[(b * R + j) * DIM + i]).to_f32()).sum();
            s * (1.0 / R as f32)
        }).collect();
        let inv = 1.0 / (mean.iter().map(|x| x * x).sum::<f32>() / DIM as f32 + EPS).sqrt();
        let x: Vec<f32> = (0..DIM).map(|i| mean[i] * inv * norm[i]).collect();
        let out = &mut want_pooled[b * DIM..][..DIM];
        out.copy_from_slice(&x);
        for p in 0..ROPE / 2 {
            let (c, sn) = rope.cos_sin(p, ROPE, (b * R) as i32);
            out[p] = x[p] * c - x[p + ROPE / 2] * sn;
            out[p + ROPE / 2] = x[p] * sn + x[p + ROPE / 2] * c;
        }
    }
    let lying = d_pooled.to_vec(stream)?;
    let pooled: Vec<f32> = (0..blocks * DIM).map(|i| lying[qsa::pooled_at(i / DIM, DIM, i % DIM)].to_f32()).collect();
    let (pabs, _) = compare(&want_pooled, &pooled);
    report.case("qsa pooled block keys across two calls", format!("max_abs {pabs:.3e}"), pabs <= 2e-3);

    // Scores and selection for the second call's 120 queries, 64 per launch.
    // Every other query is zero, so all its blocks tie at a score of 0.
    let n = 120;
    let pos: Vec<i32> = (300..420).collect();
    let d_pos = DeviceBuffer::from_slice(device, &pos, stream)?;
    // Values fp16 holds exactly: the tensor cores take the queries in fp16.
    let mut q: Vec<f32> = rng.floats(n * HEADS * DIM).iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
    for t in (0..n).step_by(2) {
        for x in &mut q[t * HEADS * DIM..][..HEADS * DIM] { *x = 0.0; }
    }
    let d_q = DeviceBuffer::from_slice(device, &q, stream)?;
    let max_blocks = CTX / R;
    let row_len = qsa::score_stride(max_blocks);
    let words = CTX / 32;
    let d_scores = DeviceBuffer::<f32>::new(device, 64 * row_len)?;
    let d_mask = DeviceBuffer::<u32>::zeroed(device, n * words, stream)?;
    let mut score_err = 0f32;
    let mut sel_ok = true;
    let mut selected: Vec<Vec<usize>> = Vec::new();
    for t0 in (0..n).step_by(64) {
        let g = 64.min(n - t0);
        qsa::score(d_scores.as_mut_ptr(), row_len, d_q.as_ptr(), d_pooled.as_ptr(), d_pos.as_ptr(), t0, g,
            HEADS, DIM, R, WIDTH, max_blocks, false, stream)?;
        qsa::select(d_scores.as_ptr(), row_len, d_pos.as_ptr(), t0, g, R, WIDTH, std::ptr::null_mut(), 0,
            d_mask.as_mut_ptr(), words, stream)?;
        let sc = d_scores.to_vec(stream)?;
        for qi in 0..g {
            let t = t0 + qi;
            let p = pos[t] as usize;
            let nb = (p + 1) / R;
            let s = |b: usize| sc[qi * row_len + b];
            for b in 0..nb {
                let mut want = 0f32;
                for h in 0..HEADS {
                    let d: f32 = (0..DIM).map(|i| q[(t * HEADS + h) * DIM + i] * pooled[b * DIM + i]).sum();
                    want += d.max(0.0);
                }
                score_err = score_err.max((want - s(b)).abs());
            }
            // The selection the GPU's own scores call for.
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_by(|&a, &b| s(b).partial_cmp(&s(a)).unwrap().then(a.cmp(&b)));
            let tail = nb * R;
            let mut cells: Vec<usize> = (tail..=p).collect();
            let mut budget = WIDTH - cells.len();
            for &b in &order {
                let take = budget.min(R);
                cells.extend(b * R..b * R + take);
                budget -= take;
                if budget == 0 { break; }
            }
            cells.sort_unstable();
            selected.push(cells);
        }
    }
    let mask = d_mask.to_vec(stream)?;
    for (t, cells) in selected.iter().enumerate() {
        let p = pos[t] as usize;
        let got: Vec<usize> = (0..=p).filter(|&j| (mask[t * words + j / 32] >> (j % 32)) & 1 == 1).collect();
        sel_ok &= &got == cells;
    }
    report.case("qsa block scores", format!("max_abs {score_err:.3e}"), score_err <= 1e-4);
    report.case("qsa selection: tail + best blocks, ties to the lower block", format!("{n} queries"), sel_ok);

    // Attention over the selected cells: head_dim 256, GQA 4x, as qwen4exp.
    const NH: usize = 8;
    const NKV: usize = 2;
    const HD: usize = 256;
    let k_half: Vec<half::f16> = rng.floats(NKV * CTX * HD).iter().map(|&x| half::f16::from_f32(x)).collect();
    let v_half: Vec<half::f16> = rng.floats(NKV * CTX * HD).iter().map(|&x| half::f16::from_f32(x)).collect();
    let qa = rng.floats(n * NH * HD);
    let scale = 1.0 / (HD as f32).sqrt();
    let attend = |t: usize, cells: &[usize]| -> Vec<f32> {
        let mut out = vec![0f32; NH * HD];
        for h in 0..NH {
            let kvh = h / (NH / NKV);
            let qv = &qa[(t * NH + h) * HD..][..HD];
            let s: Vec<f32> = cells.iter().map(|&j| qv.iter().zip(&k_half[(kvh * CTX + j) * HD..][..HD])
                .map(|(a, b)| a * b.to_f32()).sum::<f32>() * scale).collect();
            let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|x| (x - m).exp()).collect();
            let sum: f32 = e.iter().sum();
            for (ci, &j) in cells.iter().enumerate() {
                for d in 0..HD {
                    out[h * HD + d] += e[ci] / sum * v_half[(kvh * CTX + j) * HD + d].to_f32();
                }
            }
        }
        out
    };
    let d_k = DeviceBuffer::from_slice(device, &k_half, stream)?;
    let d_v = DeviceBuffer::from_slice(device, &v_half, stream)?;
    let d_qa = DeviceBuffer::from_slice(device, &qa, stream)?;
    let d_o = DeviceBuffer::<f32>::new(device, n * NH * HD)?;
    ops::attention_masked(d_o.as_mut_ptr(), d_qa.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_pos.as_ptr(), n, NH, NKV,
        HD, CTX, scale, 0, ops::KvType::F16, Some((d_mask.as_ptr(), words)), 0, stream)?;
    let got = d_o.to_vec(stream)?;
    let want: Vec<f32> = (0..n).flat_map(|t| attend(t, &selected[t])).collect();
    let (aabs, _) = compare(&want, &got);
    report.case("qsa prefill attention through the mask (flash)", format!("max_abs {aabs:.3e}"), aabs <= 3e-3);
    // The same, as a batch deep in a long context would run it: P.V summed in
    // fp16 per key tile.
    ops::attention_masked(d_o.as_mut_ptr(), d_qa.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_pos.as_ptr(), n, NH, NKV,
        HD, CTX, scale, 0, ops::KvType::F16, Some((d_mask.as_ptr(), words)), 1 << 20, stream)?;
    let got = d_o.to_vec(stream)?;
    let (pabs, _) = compare(&want, &got);
    report.case("qsa prefill attention, fp16 P.V tiles (long context)", format!("max_abs {pabs:.3e}"), pabs <= 3e-3);
    // A single query through the mask: attention_kernel's path.
    ops::attention_masked(d_o.as_mut_ptr(), d_qa.offset_ptr(7 * NH * HD), d_k.as_ptr(), d_v.as_ptr(),
        d_pos.offset_ptr(7), 1, NH, NKV, HD, CTX, scale, 0, ops::KvType::F16,
        Some((d_mask.offset_ptr(7 * words) as *const std::ffi::c_void, words)), 0, stream)?;
    let mut one = vec![0f32; NH * HD];
    d_o.copy_to_host(&mut one, stream)?;
    stream.synchronize()?;
    let (oabs, _) = compare(&attend(7, &selected[7]), &one);
    report.case("qsa single-query attention through the mask", format!("max_abs {oabs:.3e}"), oabs <= 1e-3);

    // Decode: one query through the list (the split kernel); position 50 fits
    // the budget and must attend densely.
    let d_list = DeviceBuffer::<i32>::new(device, 1 + WIDTH)?;
    let partial = DeviceBuffer::<f32>::new(device, NH * 16 * (HD + 2))?;
    let mut dec_err = 0f32;
    let mut list_ok = true;
    for (t, p) in [(119usize, 419i32), (118, 418), (5, 50)] {
        let d_p1 = DeviceBuffer::from_slice(device, &[p], stream)?;
        qsa::score(d_scores.as_mut_ptr(), row_len, d_q.offset_ptr(t * HEADS * DIM), d_pooled.as_ptr(),
            d_p1.as_ptr(), 0, 1, HEADS, DIM, R, WIDTH, max_blocks, false, stream)?;
        qsa::select(d_scores.as_ptr(), row_len, d_p1.as_ptr(), 0, 1, R, WIDTH, d_list.as_mut_ptr(), 0,
            std::ptr::null_mut(), words, stream)?;
        ops::attention_split_sel(d_o.as_mut_ptr(), &partial, d_qa.offset_ptr(t * NH * HD), d_k.as_ptr(),
            d_v.as_ptr(), d_p1.as_ptr(), NH, NKV, HD, CTX, scale, 0, 16, ops::KvType::F16, d_list.as_ptr(), stream)?;
        let mut out = vec![0f32; NH * HD];
        d_o.copy_to_host(&mut out, stream)?;
        stream.synchronize()?;
        let cells: Vec<usize> = if p as usize >= WIDTH { selected[t].clone() } else { (0..=p as usize).collect() };
        let (e, _) = compare(&attend(t, &cells), &out);
        dec_err = dec_err.max(e);
        // The list itself: [count - 1, cells ascending].
        let list = d_list.to_vec(stream)?;
        let count = list[0] as usize + 1;
        list_ok &= list[1..1 + count].iter().map(|&x| x as usize).collect::<Vec<_>>() == cells;
    }
    report.case("qsa decode attention through the cell list (split kernel)",
        format!("max_abs {dec_err:.3e}"), dec_err <= 1e-3 && list_ok);
    test_qsa_select_long(device, stream, report)?;
    test_qsa_score_long(device, stream, report)?;
    test_qsa_inputs(device, stream, report)?;
    test_qsa_shared(device, stream, report)?;
    test_qsa_attention::<16>(device, stream, report)?;
    test_qsa_attention::<24>(device, stream, report)
}

/// qsa::attention (each query's own cells) against the CPU over an f16 cache
/// and against the masked flash kernel over q8_0 and q4_0 caches: 16 and 24
/// heads (Qwen4 Flash-Next: twelve a KV head, one warp and a half) on 2 KV
/// heads at head_dim 256 (qwen4exp), lists of `WIDTH` scattered cells ending
/// in a tail, a query inside the budget and one with a single cell; whole, the
/// first 7 queries (a verify's size) and one deep query (decode) split among
/// warps.
fn test_qsa_attention<const NH: usize>(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::qsa;
    use ops::KvType;
    const NKV: usize = 2;
    const HD: usize = 256;
    const CTX: usize = 6144;
    const WIDTH: usize = 515;
    if !qsa::attention_ok(NH, NKV, HD, KvType::Q4_0) {
        println!("  (qsa list attention: not on this GPU)");
        return Ok(());
    }
    let mut rng = Rng::new(0x05A_0004);
    let n = 70;
    let mut pos: Vec<i32> = vec![0, 300];
    pos.extend((0..n as i32 - 2).map(|i| 5000 + 7 * i));
    let words = CTX.div_ceil(32);
    let stride = words.max(1 + WIDTH);
    let mut lists = vec![0i32; n * stride];
    let mut mask = vec![0u32; n * words];
    let mut cells_of: Vec<Vec<usize>> = Vec::new();
    for (t, &p) in pos.iter().enumerate() {
        let p = p as usize;
        let cells: Vec<usize> = if p < WIDTH {
            (0..=p).collect()
        } else {
            let mut set: std::collections::BTreeSet<usize> = (p - 2..=p).collect();
            while set.len() < WIDTH {
                set.insert((rng.next_u64() % (p as u64 - 2)) as usize);
            }
            set.into_iter().collect()
        };
        lists[t * stride] = cells.len() as i32 - 1;
        for (i, &c) in cells.iter().enumerate() {
            lists[t * stride + 1 + i] = c as i32;
            mask[t * words + c / 32] |= 1 << (c % 32);
        }
        cells_of.push(cells);
    }
    let q = rng.floats(n * NH * HD);
    let kf = rng.floats(CTX * NKV * HD);
    let vf = rng.floats(CTX * NKV * HD);
    let all: Vec<i32> = (0..CTX as i32).collect();
    let d_all = DeviceBuffer::from_slice(device, &all, stream)?;
    let d_kf = DeviceBuffer::from_slice(device, &kf, stream)?;
    let d_vf = DeviceBuffer::from_slice(device, &vf, stream)?;
    let d_q = DeviceBuffer::from_slice(device, &q, stream)?;
    let d_pos = DeviceBuffer::from_slice(device, &pos, stream)?;
    let d_lists = DeviceBuffer::from_slice(device, &lists, stream)?;
    let d_mask = DeviceBuffer::from_slice(device, &mask, stream)?;
    let d_out = DeviceBuffer::<f32>::new(device, n * NH * HD)?;
    let d_ref = DeviceBuffer::<f32>::new(device, n * NH * HD)?;
    const FEW: usize = 7;
    let d_few = DeviceBuffer::<f32>::from_slice(device, &vec![7.0f32; FEW * NH * HD], stream)?;
    let d_partial = DeviceBuffer::<f32>::new(device, FEW * NH * qsa::MAX_SPLITS * (HD + 2))?;
    let scale = 1.0 / (HD as f32).sqrt();
    for kv in [KvType::F16, KvType::Q8_0, KvType::Q4_0] {
        let row = kv.row_bytes(HD);
        let kc = DeviceBuffer::<u8>::zeroed(device, NKV * CTX * row, stream)?;
        let vc = DeviceBuffer::<u8>::zeroed(device, NKV * CTX * row, stream)?;
        ops::kv_store(kc.as_mut_ptr(), vc.as_mut_ptr(), d_kf.as_ptr(), d_vf.as_ptr(), d_all.as_ptr(), CTX, NKV, HD,
            CTX, kv, stream)?;
        qsa::attention(d_out.as_mut_ptr(), d_q.as_ptr(), kc.as_ptr(), vc.as_ptr(), d_lists.as_ptr(), stride, n, NH,
            NKV, HD, CTX, scale, kv, None, stream)?;
        let got = d_out.to_vec(stream)?;
        qsa::attention(d_few.as_mut_ptr(), d_q.as_ptr(), kc.as_ptr(), vc.as_ptr(), d_lists.as_ptr(), stride, FEW, NH,
            NKV, HD, CTX, scale, kv, Some(&d_partial), stream)?;
        let few = d_few.to_vec(stream)?;
        let deep = 2;
        qsa::attention(d_few.as_mut_ptr(), d_q.offset_ptr(deep * NH * HD), kc.as_ptr(), vc.as_ptr(),
            d_lists.offset_ptr(deep * stride), stride, 1, NH, NKV, HD, CTX, scale, kv, Some(&d_partial), stream)?;
        let one = d_few.to_vec(stream)?;
        let (want, against) = if kv == KvType::F16 {
            let h = |x: f32| half::f16::from_f32(x).to_f32();
            let mut want = vec![0f32; n * NH * HD];
            for (t, cells) in cells_of.iter().enumerate() {
                for hd in 0..NH {
                    let kvh = hd / (NH / NKV);
                    let qv = &q[(t * NH + hd) * HD..][..HD];
                    let s: Vec<f64> = cells.iter().map(|&j| {
                        let kr = &kf[(j * NKV + kvh) * HD..][..HD];
                        qv.iter().zip(kr).map(|(&a, &b)| f64::from(a) * f64::from(h(b))).sum::<f64>()
                            * f64::from(scale)
                    }).collect();
                    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for (ci, &j) in cells.iter().enumerate() {
                        let vr = &vf[(j * NKV + kvh) * HD..][..HD];
                        for d in 0..HD {
                            want[(t * NH + hd) * HD + d] += (e[ci] / sum * f64::from(h(vr[d]))) as f32;
                        }
                    }
                }
            }
            (want, "the CPU")
        } else {
            ops::attention_masked(d_ref.as_mut_ptr(), d_q.as_ptr(), kc.as_ptr(), vc.as_ptr(), d_pos.as_ptr(), n, NH,
                NKV, HD, CTX, scale, 0, kv, Some((d_mask.as_ptr(), words)), 0, stream)?;
            (d_ref.to_vec(stream)?, "the masked flash kernel")
        };
        let (abs, _) = compare(&want, &got);
        report.case(&format!("qsa attention of {NH} heads through cell lists, {} cache, against {against}", kv.name()),
            format!("max_abs {abs:.3e}"), abs <= 3e-3);
        let (abs, _) = compare(&want[..FEW * NH * HD], &few);
        report.case(&format!("qsa attention of {NH} heads, {FEW} queries split among warps, {} cache", kv.name()),
            format!("max_abs {abs:.3e}"), abs <= 3e-3);
        let (abs, _) = compare(&want[deep * NH * HD..(deep + 1) * NH * HD], &one[..NH * HD]);
        report.case(&format!("qsa attention of {NH} heads, one query split among warps, {} cache", kv.name()),
            format!("max_abs {abs:.3e}"), abs <= 3e-3);
    }
    Ok(())
}

/// Block scores of a prefill group deep in a long context (the tiled kernel,
/// several tiles per CTA): 40 queries whose last ones fall short of their
/// tile, one whose context fits the budget, against sums in f64; the best of
/// each run of blocks behind them; and the same rows, bit for bit, from the
/// kernels of a verify and of one token. An odd head count takes the kernel
/// for any shape.
fn test_qsa_score_long(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::qsa;
    const R: usize = 4;
    const WIDTH: usize = 2048 + R - 1;
    const DIM: usize = 128;
    let mut rng = Rng::new(0x05A_0003);
    for heads in [4usize, 2, 8, 3] {
        let max_blocks = 180_000 / R;
        // Queries 1..40 at the end of a 180k context, query 0 inside the budget.
        let mut pos: Vec<i32> = vec![1000];
        pos.extend((0..39).map(|i| 179_961 + i));
        let n = pos.len();
        // Values fp16 holds exactly: the kernels take both sides in fp16.
        let halves = |v: Vec<f32>| -> Vec<f32> { v.into_iter().map(|x| half::f16::from_f32(x).to_f32()).collect() };
        let q = halves(rng.floats(n * heads * DIM));
        let pooled = halves(rng.floats(max_blocks * DIM));
        let mut lying = vec![half::f16::ZERO; qsa::pooled_len(max_blocks, DIM)];
        for b in 0..max_blocks {
            for i in 0..DIM {
                lying[qsa::pooled_at(b, DIM, i)] = half::f16::from_f32(pooled[b * DIM + i]);
            }
        }
        let row_len = qsa::score_stride(max_blocks);
        let peaks_at = row_len / (qsa::RUN + 1) * qsa::RUN;
        let d_q = DeviceBuffer::from_slice(device, &q, stream)?;
        let d_pooled = DeviceBuffer::from_slice(device, &lying, stream)?;
        let d_pos = DeviceBuffer::from_slice(device, &pos, stream)?;
        let score = |t0: usize, g: usize| -> Result<Vec<f32>> {
            let d_scores = DeviceBuffer::<f32>::from_slice(device, &vec![-1f32; g * row_len], stream)?;
            qsa::score(d_scores.as_mut_ptr(), row_len, d_q.as_ptr(), d_pooled.as_ptr(), d_pos.as_ptr(), t0, g,
                heads, DIM, R, WIDTH, max_blocks, false, stream)?;
            Ok(d_scores.to_vec(stream)?)
        };
        let got = score(0, n)?;
        let mut rel = 0f64;
        let mut untouched = got[..row_len].iter().all(|&x| x == -1.0);
        let mut peaks_ok = true;
        for qi in [1usize, 2, 20, 38, 39] {
            let nb = (pos[qi] as usize + 1) / R;
            let row = &got[qi * row_len..][..row_len];
            untouched &= row[nb..peaks_at].iter().all(|&x| x == -1.0)
                && row[peaks_at + nb.div_ceil(qsa::RUN)..].iter().all(|&x| x == -1.0);
            peaks_ok &= row[..nb].chunks(qsa::RUN).zip(&row[peaks_at..])
                .all(|(run, &p)| run.iter().copied().fold(0f32, f32::max) == p);
            for b in 0..nb {
                let mut want = 0f64;
                let mut mag = 0f64;
                for h in 0..heads {
                    let row = &q[(qi * heads + h) * DIM..][..DIM];
                    let d: f64 = row.iter().zip(&pooled[b * DIM..][..DIM]).map(|(&a, &k)| f64::from(a) * f64::from(k)).sum();
                    want += d.max(0.0);
                    mag += row.iter().zip(&pooled[b * DIM..][..DIM]).map(|(&a, &k)| f64::from(a * k).abs()).sum::<f64>();
                }
                rel = rel.max((f64::from(row[b]) - want).abs() / mag.max(1e-30));
            }
        }
        report.case(&format!("qsa block scores at 180k tokens, {heads} indexer heads"),
            format!("max err {rel:.2e} of |q|.|k|, past-the-end untouched {untouched}, best of runs {peaks_ok}"),
            rel <= 1e-6 && untouched && peaks_ok);
        let mut same = true;
        for (t0, g) in [(39usize, 1usize), (17, 3), (5, 7), (0, 2), (20, 16)] {
            let few = score(t0, g)?;
            same &= few.iter().zip(&got[t0 * row_len..]).all(|(a, b)| a.to_bits() == b.to_bits());
        }
        report.case(&format!("qsa block scores of 1 to 16 queries, {heads} indexer heads"),
            format!("the group's bits {same}"), same);
    }
    Ok(())
}

/// What a pass of few tokens gives the index in one launch, against the kernels
/// for each step: the queries, the ring and the pooled keys over a conversation
/// whose passes begin again at tokens an earlier one held, and the request for
/// another GPU.
fn test_qsa_inputs(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::qsa;
    const K: usize = 768;
    const DIM: usize = 128;
    const RING: usize = 70;
    const BLOCKS: usize = 5000;
    let bf16 = ops::KernelType(GgmlType::BF16.id() as i32);
    let mut rng = Rng::new(0x05A_0006);
    let mut half_bits = |n: usize| -> Vec<u16> { rng.floats(n).iter().map(|x| half::bf16::from_f32(*x).to_bits()).collect() };
    for (heads, ratio, rope_dim) in [(4usize, 4usize, 64usize), (4, 4, 128), (3, 1, 128), (1, 3, 0)] {
        let shape = qsa::Shared { heads, dim: DIM, ratio, width: 512 + ratio - 1, max_blocks: BLOCKS };
        let wq = DeviceBuffer::from_slice(device, &half_bits(heads * DIM * K), stream)?;
        let wk = DeviceBuffer::from_slice(device, &half_bits(DIM * K), stream)?;
        let norms: Vec<f32> = half_bits(2 * DIM).iter().map(|&b| 1.0 + half::bf16::from_bits(b).to_f32()).collect();
        let norms = DeviceBuffer::from_slice(device, &norms, stream)?;
        let rope = ops::RopeParams::plain(10_000_000.0, 1.0);
        let len = qsa::pooled_len(BLOCKS, DIM);
        let side = || -> Result<_> {
            let mut mbox = airun_cuda::PinnedBuffer::<u8>::new(shape.bytes())?;
            mbox.as_mut_slice().fill(0);
            Ok((DeviceBuffer::<u16>::zeroed(device, RING * DIM, stream)?, DeviceBuffer::<u16>::zeroed(device, len, stream)?,
                DeviceBuffer::<u32>::zeroed(device, qsa::SHARED_COUNTS, stream)?,
                DeviceBuffer::<f32>::zeroed(device, qsa::SHARED_TOKENS * heads * DIM, stream)?, mbox))
        };
        let (one, all) = (side()?, side()?);
        let keys = DeviceBuffer::<f32>::new(device, qsa::SHARED_TOKENS * DIM)?;
        let (mut worst, mut passes, mut told) = (0f32, 0, true);
        // Accepted tokens, some passes' last ones not; the last block of all.
        for (p0, n) in [(0usize, 3usize), (2, 5), (7, 8), (12, 1), (13, 4), (13, 8), (21, 2), (4_001, 7), (4_003, 8), (BLOCKS * ratio - 5, 5)] {
            let pos: Vec<i32> = (p0..p0 + n).map(|p| p as i32).collect();
            let x: Vec<f32> = half_bits(n * K).iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect();
            let (x, pos) = (DeviceBuffer::from_slice(device, &x, stream)?, DeviceBuffer::from_slice(device, &pos, stream)?);
            // With and without the request, whose rows stay out of `q`.
            for asks in [false, true] {
                let (ring, pooled, counts, q, mbox) = &one;
                let area = mbox.device_ptr(device)?.cast_mut();
                ops::matvec(bf16, wk.as_ptr(), x.as_ptr(), keys.as_mut_ptr(), K, DIM, n, 2 * K, stream)?;
                qsa::store(ring.as_mut_ptr(), keys.as_ptr(), pos.as_ptr(), n, DIM, RING, stream)?;
                qsa::pool(pooled.as_mut_ptr(), ring.as_ptr(), norms.offset_ptr(DIM), pos.as_ptr(), n, DIM, ratio, RING, BLOCKS,
                    1e-6, rope_dim, rope, stream)?;
                ops::matvec(bf16, wq.as_ptr(), x.as_ptr(), q.as_mut_ptr(), K, heads * DIM, n, 2 * K, stream)?;
                ops::rmsnorm(q.as_mut_ptr(), q.as_ptr(), norms.as_ptr(), DIM, n * heads, 1e-6, stream)?;
                if rope_dim > 0 {
                    ops::rope(q.as_mut_ptr(), pos.as_ptr(), n, heads, DIM, rope_dim, rope, false, stream)?;
                }
                if asks {
                    shape.ask(q.as_ptr(), pooled.as_ptr(), pos.as_ptr(), n, counts.as_mut_ptr(), area, stream)?;
                }
                let (ring, pooled, counts, q, mbox) = &all;
                qsa::Inputs {
                    wq: wq.as_ptr(),
                    wk: wk.as_ptr(),
                    q_norm: norms.as_ptr(),
                    k_norm: norms.offset_ptr(DIM),
                    x: x.as_ptr(),
                    pos: pos.as_ptr(),
                    q: if asks { std::ptr::null_mut() } else { q.as_mut_ptr() },
                    ring: ring.as_mut_ptr(),
                    pooled: pooled.as_mut_ptr(),
                    counts: counts.as_mut_ptr(),
                    ask: if asks { mbox.device_ptr(device)?.cast_mut() } else { std::ptr::null_mut() },
                    n: n as i32,
                    heads: heads as i32,
                    k: K as i32,
                    ratio: ratio as i32,
                    ring_len: RING as i32,
                    max_blocks: BLOCKS as i32,
                    rope_dim: rope_dim as i32,
                    eps: 1e-6,
                    rope,
                }.run(stream)?;
                stream.synchronize()?;
                let floats = |b: &[u16]| -> Vec<f32> { b.iter().map(|&h| half::f16::from_bits(h).to_f32()).collect() };
                let mut near = |a: &[f32], b: &[f32]| {
                    let most = a.iter().fold(1e-3f32, |m, x| m.max(x.abs()));
                    worst = worst.max(compare(a, b).0 / most);
                };
                near(&floats(&one.0.to_vec(stream)?), &floats(&all.0.to_vec(stream)?));
                near(&floats(&one.1.to_vec(stream)?), &floats(&all.1.to_vec(stream)?));
                if !asks {
                    let rows = n * heads * DIM;
                    near(&one.3.to_vec(stream)?[..rows], &all.3.to_vec(stream)?[..rows]);
                    continue;
                }
                told &= one.2.to_vec(stream)? == all.2.to_vec(stream)? && one.4.as_slice()[..16] == all.4.as_slice()[..16];
                let rows = 2 * DIM * (n * heads + (p0 + n) / ratio - p0 / ratio);
                let sent = |m: &airun_cuda::PinnedBuffer<u8>| -> Vec<f32> {
                    floats(&m.as_slice()[64..64 + rows].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect::<Vec<_>>())
                };
                near(&sent(&one.4), &sent(&all.4));
            }
            passes += 1;
        }
        report.case(&format!("qsa index inputs in one launch, {heads} heads, blocks of {ratio}, {rope_dim} rotated"),
            format!("{passes} passes, worst {worst:.1e} of the largest, requests alike {told}"), worst <= 2e-3 && told);
    }
    Ok(())
}

/// The search another GPU does for a pass of few tokens, both sides here on a
/// stream each: the cells it sends back are those of the search at home. The
/// copy of the keys lacks the blocks the pass completes, which come along.
fn test_qsa_shared(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::qsa;
    const SHAPE: qsa::Shared = qsa::Shared { heads: 4, dim: 128, ratio: 4, width: 512 + 3, max_blocks: 5000 };
    let qsa::Shared { heads, dim, ratio, width, max_blocks } = SHAPE;
    let mut rng = Rng::new(0x05A_0005);
    let (home, other) = (Stream::new(device)?, Stream::new(device)?);
    let stride = qsa::score_stride(max_blocks);
    let len = qsa::pooled_len(max_blocks, dim);
    // Few distinct keys, so that blocks tie at the edge of the choice too.
    let some: Vec<half::f16> = rng.floats(700 * dim).iter().map(|&x| half::f16::from_f32(x)).collect();
    let mut keys = vec![half::f16::ZERO; len];
    let mut from = vec![0usize; max_blocks];
    for (b, f) in from.iter_mut().enumerate() {
        *f = if b % 5 == 0 { b % 7 } else { rng.next_u64() as usize % 700 };
        for i in 0..dim {
            keys[qsa::pooled_at(b, dim, i)] = some[*f * dim + i];
        }
    }
    let d_keys = DeviceBuffer::from_slice(device, &keys, stream)?;
    let counts = [DeviceBuffer::<u32>::zeroed(device, qsa::SHARED_COUNTS, stream)?,
        DeviceBuffer::<u32>::zeroed(device, qsa::SHARED_COUNTS, stream)?];
    // The mailbox's own words come first (mailbox.cuh), then the search's.
    let area = 4096;
    let mut mbox = airun_cuda::PinnedBuffer::<u8>::new(area + SHAPE.bytes())?;
    mbox.as_mut_slice().fill(0);
    let mbox = mbox.device_ptr(device)?.cast_mut();
    let there = mbox.wrapping_byte_add(area);
    let row = width + 5;
    let (mut ok, mut asked) = (SHAPE.bytes() > 0, 0);
    // Contexts around the budget, every length of the short block, the end.
    for (round, p0) in [510usize, 513, 514, 515, 700, 9_001, 9_002, 9_003, 12_344, 19_992, 516, 19_000].into_iter().enumerate() {
        let n = [3usize, 2, 8, 1, 4, 3, 5, 6, 7, 8, 3, 3][round];
        let pos: Vec<i32> = (p0..p0 + n).map(|p| p as i32).collect();
        let mut q: Vec<f32> = rng.floats(n * heads * dim).iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
        if round % 4 == 3 {
            q[..heads * dim].fill(0.0);
        }
        let (d_q, d_pos) = (DeviceBuffer::from_slice(device, &q, stream)?, DeviceBuffer::from_slice(device, &pos, stream)?);
        let scores = DeviceBuffer::<f32>::new(device, n * stride)?;
        let want = DeviceBuffer::<i32>::zeroed(device, n * row, stream)?;
        qsa::score(scores.as_mut_ptr(), stride, d_q.as_ptr(), d_keys.as_ptr(), d_pos.as_ptr(), 0, n, heads, dim, ratio,
            width, max_blocks, false, stream)?;
        qsa::select(scores.as_ptr(), stride, d_pos.as_ptr(), 0, n, ratio, width, want.as_mut_ptr(), row,
            std::ptr::null_mut(), 0, stream)?;
        let mut before = keys.clone();
        for b in p0 / ratio..max_blocks {
            for i in 0..dim {
                before[qsa::pooled_at(b, dim, i)] = half::f16::from_f32(9.0);
            }
        }
        let copy = DeviceBuffer::from_slice(device, &before, stream)?;
        let (o_q, o_pos) = (DeviceBuffer::<f32>::new(device, n * heads * dim)?, DeviceBuffer::<i32>::zeroed(device, n, stream)?);
        let (o_scores, o_lists) = (DeviceBuffer::<f32>::new(device, n * stride)?,
            DeviceBuffer::<i32>::zeroed(device, n * (width + 1), stream)?);
        let got = DeviceBuffer::<i32>::zeroed(device, n * row, stream)?;
        stream.synchronize()?;
        SHAPE.asked(o_q.as_mut_ptr(), o_pos.as_mut_ptr(), copy.as_mut_ptr(), n, counts[1].as_mut_ptr(), there, mbox, &other)?;
        qsa::score(o_scores.as_mut_ptr(), stride, o_q.as_ptr(), copy.as_ptr(), o_pos.as_ptr(), 0, n, heads, dim, ratio,
            width, max_blocks, true, &other)?;
        qsa::select(o_scores.as_ptr(), stride, o_pos.as_ptr(), 0, n, ratio, width, o_lists.as_mut_ptr(), width + 1,
            std::ptr::null_mut(), 0, &other)?;
        SHAPE.tell(o_lists.as_ptr(), width + 1, o_pos.as_ptr(), n, counts[1].as_ptr(), there, &other)?;
        SHAPE.ask(d_q.as_ptr(), d_keys.as_ptr(), d_pos.as_ptr(), n, counts[0].as_mut_ptr(), there, &home)?;
        SHAPE.told(got.as_mut_ptr(), row, d_pos.as_ptr(), n, counts[0].as_ptr(), there, mbox, &home)?;
        home.synchronize()?;
        other.synchronize()?;
        let (want, got) = (want.to_vec(stream)?, got.to_vec(stream)?);
        for (w, g) in want.chunks_exact(row).zip(got.chunks_exact(row)) {
            ok &= w[..w[0] as usize + 2] == g[..w[0] as usize + 2] && w[0] > 500;
            asked += 1;
        }
        // The keys that came along lie where the next request finds them.
        let done = (p0 + n) / ratio;
        let after = copy.to_vec(stream)?;
        ok &= (0..done).all(|b| (0..dim).all(|i| after[qsa::pooled_at(b, dim, i)] == keys[qsa::pooled_at(b, dim, i)]));
    }
    report.case("qsa search asked of another GPU", format!("{asked} queries"), ok);
    Ok(())
}

/// The selection alone deep in a long context, as qwen4exp decodes it (r 4,
/// top_k 2048): tens of thousands of blocks a query, scores that tie in bulk,
/// that share their high bytes, or that are all zero, against the CPU rule.
fn test_qsa_select_long(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    use airun_cuda::qsa;
    const R: usize = 4;
    const WIDTH: usize = 2048 + R - 1;
    let mut rng = Rng::new(0x05A_0002);
    let pos: Vec<i32> = vec![131_071, 131_074, 262_145, 1_000_003, 524_288, 9_000];
    let n = pos.len();
    let blocks = (*pos.iter().max().unwrap() as usize + 1) / R;
    let stride = qsa::score_stride(blocks);
    let peaks_at = stride / (qsa::RUN + 1) * qsa::RUN;
    let mut scores = vec![0f32; n * stride];
    for (qi, &p) in pos.iter().enumerate() {
        let row = &mut scores[qi * stride..][..(p as usize + 1) / R];
        match qi % 5 {
            0 => for x in row.iter_mut() { *x = (rng.next_u64() % 7) as f32; },   // ties in bulk
            1 => for x in row.iter_mut() { *x = 1.0 + (rng.next_u64() % 4096) as f32 * 1e-6; },
            2 => {}   // all zero
            3 => for x in row.iter_mut() { *x = rng.unit().max(0.0) * 50.0; },
            // Fewer blocks above zero than the budget takes: ties at zero fill it.
            _ => for x in row.iter_mut() { *x = if rng.next_u64() % 400 == 0 { rng.unit().abs() } else { 0.0 }; },
        }
        for g in 0..row.len().div_ceil(qsa::RUN) {
            let at = qi * stride;
            let end = ((p as usize + 1) / R).min((g + 1) * qsa::RUN);
            scores[at + peaks_at + g] = scores[at + g * qsa::RUN..at + end].iter().copied().fold(0f32, f32::max);
        }
    }
    let words = blocks * R / 32 + 1;
    let d_scores = DeviceBuffer::from_slice(device, &scores, stream)?;
    let d_pos = DeviceBuffer::from_slice(device, &pos, stream)?;
    let d_mask = DeviceBuffer::<u32>::zeroed(device, n * words, stream)?;
    qsa::select(d_scores.as_ptr(), stride, d_pos.as_ptr(), 0, n, R, WIDTH, std::ptr::null_mut(), 0,
        d_mask.as_mut_ptr(), words, stream)?;
    // The batch form: every query's list in a row of its own.
    let lstride = words.max(1 + WIDTH);
    let d_lists = DeviceBuffer::<i32>::new(device, n * lstride)?;
    qsa::select(d_scores.as_ptr(), stride, d_pos.as_ptr(), 0, n, R, WIDTH, d_lists.as_mut_ptr(), lstride,
        std::ptr::null_mut(), words, stream)?;
    let lists = d_lists.to_vec(stream)?;
    let mask = d_mask.to_vec(stream)?;
    let d_list = DeviceBuffer::<i32>::new(device, 1 + WIDTH)?;
    let mut ok = true;
    for (qi, &p) in pos.iter().enumerate() {
        let p = p as usize;
        let nb = (p + 1) / R;
        let s = |b: usize| scores[qi * stride + b];
        let mut order: Vec<usize> = (0..nb).collect();
        order.sort_by(|&a, &b| s(b).partial_cmp(&s(a)).unwrap().then(a.cmp(&b)));
        let mut cells: Vec<usize> = (nb * R..=p).collect();
        let mut budget = WIDTH - cells.len();
        for &b in &order {
            let take = budget.min(R);
            cells.extend(b * R..b * R + take);
            budget -= take;
            if budget == 0 { break; }
        }
        cells.sort_unstable();
        let got: Vec<usize> = (0..=p).filter(|&j| (mask[qi * words + j / 32] >> (j % 32)) & 1 == 1).collect();
        ok &= got == cells;
        // The decode form: one query, the list.
        qsa::select(d_scores.offset_ptr(qi * stride), stride, d_pos.offset_ptr(qi), 0, 1, R, WIDTH,
            d_list.as_mut_ptr(), 0, std::ptr::null_mut(), words, stream)?;
        let list = d_list.to_vec(stream)?;
        let count = list[0] as usize + 1;
        ok &= list[1..1 + count].iter().map(|&x| x as usize).collect::<Vec<_>>() == cells;
        let row = &lists[qi * lstride..];
        ok &= row[1..1 + row[0] as usize + 1].iter().map(|&x| x as usize).collect::<Vec<_>>() == cells;
    }
    report.case("qsa selection to 1M positions: bulk ties, shared high bytes, zeros",
        format!("{n} queries, mask and list"), ok);
    Ok(())
}

fn test_split_attention_long(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    // Zero queries give uniform attention: the answer is an exact arithmetic
    // mean, independently of both implementations of the softmax reduction.
    let ctx = 212_992usize;
    let dim = 128;
    let q = DeviceBuffer::from_slice(device, &vec![0.0f32; 2 * dim], stream)?;
    let k = DeviceBuffer::<half::f16>::zeroed(device, ctx * dim, stream)?;
    let values: Vec<half::f16> = (0..ctx * dim).map(|i|
        half::f16::from_f32(((i / dim) % 17) as f32 - 8.0)).collect();
    let v = DeviceBuffer::from_slice(device, &values, stream)?;
    let scratch = DeviceBuffer::new(device, 2 * 128 * (dim + 2))?;
    let out = DeviceBuffer::<f32>::new(device, 2 * dim)?;
    let mut worst = 0.0f32;
    for pos in [0usize, 1, 17, 3072, ctx - 1] {
        let p = DeviceBuffer::from_slice(device, &[pos as i32], stream)?;
        for window in [0usize, 1, 37] {
            ops::attention_split(out.as_mut_ptr(), &scratch, q.as_ptr(), k.as_ptr(), v.as_ptr(),
                p.as_ptr(), 2, 1, dim, ctx, 1.0, window, 128, ops::KvType::F16, stream)?;
            let begin = if window == 0 { 0 } else { (pos + 1).saturating_sub(window) };
            let expected = (begin..=pos).map(|j| (j % 17) as f64 - 8.0).sum::<f64>()
                / (pos + 1 - begin) as f64;
            for x in out.to_vec(stream)? { worst = worst.max((x - expected as f32).abs()); }
        }
    }
    report.case("split attention 212992 context, empty splits and sliding windows",
        format!("max_abs {worst:.3e}"), worst.is_finite() && worst < 1e-4);
    Ok(())
}

/// Single-token split decode attention against an f64 CPU reference on random
/// caches in every KV format, in the 35B-A3B's shape (16 heads over 2 KV heads,
/// head_dim 256) and a GQA 6x one: the tensor-core decode kernel on sm_80+,
/// the scalar GQA kernel elsewhere. Qwen4 Flash-Next's 24 heads over 2 (12x,
/// past the GQA kernels) take the per-query-head split kernel, which runs only
/// the splits a position fills. Positions cover a partial last tile, many
/// splits, and a sliding window. Q and P are fp16 on the tensor-core path, so
/// the bound is the flash kernel's.
fn test_split_attention_random(device: i32, stream: &Stream, report: &mut Report) -> Result<()> {
    const CTX: usize = 6000;
    for (heads, kv_heads, dim) in [(16usize, 2usize, 256usize), (24, 4, 256), (16, 2, 128), (24, 2, 256)] {
        for kv in [ops::KvType::F16, ops::KvType::Q8_0, ops::KvType::Q4_0] {
            let mut rng = Rng::new(0x5A_7000 + heads as u64 * 31 + dim as u64);
            let (row, blk) = match kv {
                ops::KvType::F16 => (dim * 2, 0),
                ops::KvType::Q8_0 => (dim / 32 * 34, 34),
                ops::KvType::Q4_0 => (dim / 32 * 18, 18),
            };
            // Random rows; quantized blocks get a small f16 scale so values
            // stay near [-1, 1] like the f16 case.
            let make = |rng: &mut Rng| -> (Vec<u8>, Vec<f32>) {
                let mut bytes = Vec::with_capacity(kv_heads * CTX * row);
                let mut vals = Vec::with_capacity(kv_heads * CTX * dim);
                for _ in 0..kv_heads * CTX {
                    match kv {
                        ops::KvType::F16 => for _ in 0..dim {
                            let h = half::f16::from_f32(rng.unit());
                            bytes.extend_from_slice(&h.to_le_bytes());
                            vals.push(h.to_f32());
                        },
                        _ => for _ in 0..dim / 32 {
                            let d = half::f16::from_f32(if blk == 34 { 1.0 / 127.0 } else { 1.0 / 8.0 } * (0.5 + 0.5 * rng.unit().abs()));
                            bytes.extend_from_slice(&d.to_le_bytes());
                            let codes = rng.bytes(blk - 2);
                            let mut e = [0f32; 32];
                            for j in 0..32 {
                                let q = if blk == 34 { codes[j] as i8 as f32 }
                                        else { ((if j < 16 { codes[j] & 0xF } else { codes[j - 16] >> 4 }) as i32 - 8) as f32 };
                                // Both kernels decode to fp16 before using a value.
                                e[j] = half::f16::from_f32(d.to_f32() * q).to_f32();
                            }
                            bytes.extend_from_slice(&codes);
                            vals.extend_from_slice(&e);
                        },
                    }
                }
                (bytes, vals)
            };
            let (kb, kf) = make(&mut rng);
            let (vb, vf) = make(&mut rng);
            let q = rng.floats(heads * dim);
            let d_k = DeviceBuffer::from_slice(device, &kb, stream)?;
            let d_v = DeviceBuffer::from_slice(device, &vb, stream)?;
            let d_q = DeviceBuffer::from_slice(device, &q, stream)?;
            let splits = ops::attention_splits(CTX);
            let scratch = DeviceBuffer::new(device, heads * splits * (dim + 2))?;
            let out = DeviceBuffer::<f32>::new(device, heads * dim)?;
            let scale = 1.0 / (dim as f32).sqrt();
            let mut worst = 0.0f32;
            for (pos, window) in [(0usize, 0usize), (15, 0), (16, 0), (1000, 0), (CTX - 1, 0), (4321, 300), (CTX - 1, 17)] {
                let p = DeviceBuffer::from_slice(device, &[pos as i32], stream)?;
                ops::attention_split(out.as_mut_ptr(), &scratch, d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(),
                    p.as_ptr(), heads, kv_heads, dim, CTX, scale, window, splits, kv, stream)?;
                let gpu = out.to_vec(stream)?;
                let lo = if window == 0 { 0 } else { (pos + 1).saturating_sub(window) };
                for h in 0..heads {
                    let kvh = h / (heads / kv_heads);
                    let qh = &q[h * dim..(h + 1) * dim];
                    let scores: Vec<f64> = (lo..=pos).map(|j| {
                        let kr = &kf[(kvh * CTX + j) * dim..(kvh * CTX + j + 1) * dim];
                        qh.iter().zip(kr).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale as f64
                    }).collect();
                    let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let w: Vec<f64> = scores.iter().map(|&x| (x - mx).exp()).collect();
                    let total: f64 = w.iter().sum();
                    for c in 0..dim {
                        let r: f64 = (lo..=pos).zip(&w).map(|(j, &wj)| wj * vf[(kvh * CTX + j) * dim + c] as f64).sum::<f64>() / total;
                        worst = worst.max((gpu[h * dim + c] - r as f32).abs());
                    }
                }
            }
            report.case(&format!("split decode attention {heads}/{kv_heads} heads, dim {dim}, {} cache, random", kv.name()),
                format!("max_abs {worst:.3e}"), worst.is_finite() && worst < 3e-3);
        }
    }
    Ok(())
}

fn attention_case(
    device: i32,
    stream: &Stream,
    report: &mut Report,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    label: &str,
    positions: &[i32],
) -> Result<()> {
    const MAX_SEQ: usize = 96;
    let n_tokens = positions.len();
    // The flash kernel rounds Q and the probabilities to fp16.
    let tolerance = if n_tokens >= 16 { 3e-3 } else { 1e-3 };

    let mut rng = Rng::new(0xF6_6000);
    let q = rng.floats(n_tokens * n_heads * head_dim);
    let positions = positions.to_vec();
    let n_kv = *positions.iter().max().unwrap() as usize + 1;

    // The cache is f16 on device, so the reference must round-trip through f16
    // too or the comparison would measure storage precision, not the kernel.
    let k_raw = rng.floats(n_kv_heads * MAX_SEQ * head_dim);
    let v_raw = rng.floats(n_kv_heads * MAX_SEQ * head_dim);
    let k_half: Vec<half::f16> = k_raw.iter().map(|&v| half::f16::from_f32(v)).collect();
    let v_half: Vec<half::f16> = v_raw.iter().map(|&v| half::f16::from_f32(v)).collect();
    let k: Vec<f32> = k_half.iter().map(|v| v.to_f32()).collect();
    let v: Vec<f32> = v_half.iter().map(|v| v.to_f32()).collect();

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut cpu = vec![0f32; n_tokens * n_heads * head_dim];
    for (t, &pos) in positions.iter().enumerate() {
        for h in 0..n_heads {
            let kv_head = h / (n_heads / n_kv_heads);
            let qv = &q[(t * n_heads + h) * head_dim..][..head_dim];

            let mut scores = Vec::with_capacity(pos as usize + 1);
            for j in 0..=pos as usize {
                let kj = &k[(kv_head * MAX_SEQ + j) * head_dim..][..head_dim];
                let dot: f32 = qv.iter().zip(kj).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();

            let out = &mut cpu[(t * n_heads + h) * head_dim..][..head_dim];
            for (j, e) in exps.iter().enumerate() {
                let vj = &v[(kv_head * MAX_SEQ + j) * head_dim..][..head_dim];
                let w = e / sum;
                for d in 0..head_dim {
                    out[d] += w * vj[d];
                }
            }
        }
    }

    let d_q = DeviceBuffer::<f32>::from_slice(device, &q, stream)?;
    let d_k = DeviceBuffer::<half::f16>::from_slice(device, &k_half, stream)?;
    let d_v = DeviceBuffer::<half::f16>::from_slice(device, &v_half, stream)?;
    let d_p = DeviceBuffer::<i32>::from_slice(device, &positions, stream)?;
    let d_o = DeviceBuffer::<f32>::new(device, n_tokens * n_heads * head_dim)?;

    ops::attention(
        d_o.as_mut_ptr(),
        d_q.as_ptr(),
        d_k.as_ptr(),
        d_v.as_ptr(),
        d_p.as_ptr(),
        n_tokens,
        n_heads,
        n_kv_heads,
        head_dim,
        MAX_SEQ,
        scale,
        0,
        ops::KvType::F16,
        stream,
    )?;
    let gpu = d_o.to_vec(stream)?;

    let (abs, rel) = compare(&cpu, &gpu);
    let peak = scale_of(&cpu).max(scale_of(&gpu));
    report.case(
        &format!("attention {label}"),
        format!("max_abs {abs:.3e}  max_rel {rel:.3e}  peak {peak:.3e}  ({n_kv} keys)"),
        abs <= tolerance && peak > 1e-4,
    );

    // A window of 1 must reduce to attending only to the query's own position.
    let d_o2 = DeviceBuffer::<f32>::new(device, n_tokens * n_heads * head_dim)?;
    ops::attention(
        d_o2.as_mut_ptr(),
        d_q.as_ptr(),
        d_k.as_ptr(),
        d_v.as_ptr(),
        d_p.as_ptr(),
        n_tokens,
        n_heads,
        n_kv_heads,
        head_dim,
        MAX_SEQ,
        scale,
        1,
        ops::KvType::F16,
        stream,
    )?;
    let windowed = d_o2.to_vec(stream)?;
    let mut expect = vec![0f32; n_tokens * n_heads * head_dim];
    for (t, &pos) in positions.iter().enumerate() {
        for h in 0..n_heads {
            let kv_head = h / (n_heads / n_kv_heads);
            let vj = &v[(kv_head * MAX_SEQ + pos as usize) * head_dim..][..head_dim];
            expect[(t * n_heads + h) * head_dim..][..head_dim].copy_from_slice(vj);
        }
    }
    let (wabs, wrel) = compare(&expect, &windowed);
    report.case(
        &format!("attention {label}, window = 1"),
        format!("max_abs {wabs:.3e}  max_rel {wrel:.3e}"),
        wabs <= 1e-4,
    );

    let partial = DeviceBuffer::<f32>::new(device, n_heads * 128 * (head_dim + 2))?;
    for splits in [4, 16, 128] {
        for t in 0..n_tokens.min(3) {
            for window in [0, 1] {
                ops::attention_split(d_o.as_mut_ptr(), &partial,
                    d_q.offset_ptr(t * n_heads * head_dim), d_k.as_ptr(), d_v.as_ptr(),
                    d_p.offset_ptr(t), n_heads, n_kv_heads, head_dim, MAX_SEQ,
                    scale, window, splits, ops::KvType::F16, stream)?;
                let mut actual = vec![0.0f32; n_heads * head_dim];
                d_o.copy_to_host(&mut actual, stream)?;
                stream.synchronize()?;
                let reference = if window == 0 { &cpu } else { &expect };
                let reference = &reference[t * n_heads * head_dim..(t + 1) * n_heads * head_dim];
                let (error, _) = compare(reference, &actual);
                report.case(&format!("split attention {label}, splits={splits}, token={t}, window={window}"),
                    format!("max_abs {error:.3e}"), error <= 1e-3 && actual.iter().all(|x| x.is_finite()));
            }
        }
    }

    Ok(())
}
