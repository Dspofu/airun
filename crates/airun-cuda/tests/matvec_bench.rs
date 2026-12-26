//! Times an NVFP4 matmul in Qwen3.8-27B's FFN shape (17408 x 5120) for the
//! token counts a decode, a speculative verify and a batched verify of
//! several conversations feed it: the dp4a kernels (matvec_q8) against the
//! FP4 tensor cores (matmul_nvfp4). Ignored by default; needs a GPU:
//!
//!     cargo test --release -p airun-cuda --test matvec_bench -- --ignored --nocapture
//!
//! AIRUN_BENCH_DEVICE picks the GPU.

use airun_cuda::ops::{self, KernelType};
use airun_cuda::stream::Stream;
use airun_cuda::{DeviceBuffer, device};

const ROWS: usize = 17408;
const K: usize = 5120;

/// The integer kernels by weight type, in the same FFN shape: decode (1), a
/// speculative verify (5), a short prompt tail (16) and prefill batches (128,
/// 512). Rotates over several copies of the matrix so the one-token rows time
/// DRAM and not L2 (one Q4_K copy is 50 MB; the 5070 Ti's L2 is 48):
///
///     cargo test --release -p airun-cuda --test matvec_bench kquant -- --ignored --nocapture
#[test]
#[ignore]
fn kquant_matvec_by_tokens() {
    let dev: i32 = std::env::var("AIRUN_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    device::set_device(dev).unwrap();
    let stream = Stream::new(dev).unwrap();
    const COPIES: usize = 6;
    let max_tok = 512;
    let act: Vec<f32> = (0..max_tok * K).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.3).collect();
    let act = DeviceBuffer::<f32>::from_slice(dev, &act, &stream).unwrap();
    let xq = DeviceBuffer::<u8>::new(dev, max_tok * K / 32 * 36 + 64).unwrap();
    let y = DeviceBuffer::<f32>::new(dev, max_tok * ROWS).unwrap();
    // (name, ggml id, bytes per 256 weights)
    for (name, id, block) in [("Q8_0", 8, 272usize), ("Q4_K", 12, 144), ("Q5_K", 13, 176), ("Q6_K", 14, 210),
        ("NVFP4", 40, 144), ("IQ2_S", 22, 82), ("IQ3_S", 21, 110), ("IQ3_XXS", 18, 98)] {
        let row_bytes = K / 256 * block;
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut w = vec![0u8; ROWS * row_bytes];
        for b in w.iter_mut() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = x as u8;
        }
        let ws: Vec<DeviceBuffer<u8>> =
            (0..COPIES).map(|_| DeviceBuffer::<u8>::from_slice(dev, &w, &stream).unwrap()).collect();
        let gb = (ROWS * row_bytes) as f64 / 1e9;
        let mut line = format!("{name:>6}:");
        let tokens: Vec<usize> = std::env::var("AIRUN_BENCH_TOKENS").ok()
            .map(|v| v.split(',').filter_map(|t| t.trim().parse().ok()).collect())
            .unwrap_or_else(|| vec![1, 5, 16, 128, 512]);
        for n in tokens {
            // The IQ types have an integer kernel up to Q8_DECODE_ONLY_MAX tokens.
            if ops::matvec_q8_decode_only(KernelType(id)) && n > ops::Q8_DECODE_ONLY_MAX {
                continue;
            }
            ops::quantize_act(act.as_ptr(), xq.as_mut_ptr(), n * K, &stream).unwrap();
            let run = |i: usize| ops::matvec_q8(KernelType(id), ws[i % COPIES].as_ptr(), xq.as_ptr(), y.as_mut_ptr(),
                K, ROWS, n, row_bytes, &stream).unwrap();
            run(0);
            stream.synchronize().unwrap();
            let iters = if n >= 128 { 12 } else { 60 };
            let t = std::time::Instant::now();
            for i in 0..iters {
                run(i);
            }
            stream.synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            line.push_str(&if n <= 16 {
                format!("  {n} tok {us:6.1} us ({:4.0} GB/s)", gb / us * 1e6)
            } else {
                // Integer multiply-adds per second, in units of 1e12.
                format!("  {n} tok {us:7.1} us ({:5.1} T MAC/s)", (ROWS * K * n) as f64 / us / 1e6)
            });
        }
        println!("{line}");
    }
}

#[test]
#[ignore]
fn nvfp4_matvec_by_tokens() {
    let dev: i32 = std::env::var("AIRUN_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    device::set_device(dev).unwrap();
    let stream = Stream::new(dev).unwrap();
    let row_bytes = K / 64 * 36;
    // Random nibbles under a 1.0 (UE4M3 0x38) scale per run of 16.
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut w = vec![0u8; ROWS * row_bytes];
    for (i, b) in w.iter_mut().enumerate() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = if i % 36 < 4 { 0x38 } else { x as u8 };
    }
    let w = DeviceBuffer::<u8>::from_slice(dev, &w, &stream).unwrap();
    let max_tok = 16;
    let act: Vec<f32> = (0..max_tok * K).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.3).collect();
    let act = DeviceBuffer::<f32>::from_slice(dev, &act, &stream).unwrap();
    let xq = DeviceBuffer::<u8>::new(dev, max_tok * K / 32 * 36 + 64).unwrap();
    let x4 = DeviceBuffer::<u8>::new(dev, ops::nvfp4_act_bytes(max_tok, K)).unwrap();
    let y = DeviceBuffer::<f32>::new(dev, max_tok * ROWS).unwrap();
    let gb = (ROWS * row_bytes) as f64 / 1e9;
    let time = |f: &dyn Fn()| {
        f();
        stream.synchronize().unwrap();
        let iters = 50;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            f();
        }
        stream.synchronize().unwrap();
        t.elapsed().as_secs_f64() * 1e6 / iters as f64
    };
    for n in [1usize, 2, 4, 5, 8, 12, 16] {
        ops::quantize_act(act.as_ptr(), xq.as_mut_ptr(), n * K, &stream).unwrap();
        let q8 = time(&|| ops::matvec_q8(KernelType(40), w.as_ptr(), xq.as_ptr(), y.as_mut_ptr(), K, ROWS, n,
            row_bytes, &stream).unwrap());
        let fp4 = if ops::fp4_supported() && n > 1 {
            ops::quantize_act_nvfp4(act.as_ptr(), x4.as_mut_ptr(), n, K, &stream).unwrap();
            format!("{:8.1} us", time(&|| ops::matmul_nvfp4(w.as_ptr(), row_bytes, x4.as_ptr(), y.as_mut_ptr(), K,
                ROWS, n, &stream).unwrap()))
        } else {
            "       -   ".into()
        };
        println!("{n:>2} tokens: dp4a {q8:8.1} us ({:5.0} GB/s of weights), fp4 tensor cores {fp4}", gb / q8 * 1e6);
    }
}

/// Q8_0 matrices too narrow or too short for the warp-per-rows kernel, in the
/// shapes Qwen4-35B-A3B's verify runs per layer (hyper-connection down,
/// stream weights and up projections, linear attention's beta/alpha, k/v and
/// shared-expert projections), for 2..8 tokens. Each shape is replayed from a
/// graph, as in the model, over enough copies that its reads come from DRAM:
///
///     cargo test --release -p airun-cuda --test matvec_bench narrow -- --ignored --nocapture
///
/// AIRUN_NO_NARROW=1 times the row-parallel kernels for the same shapes.
#[test]
#[ignore]
fn narrow_q8_shapes() {
    use airun_cuda::Graph;
    let dev: i32 = std::env::var("AIRUN_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    device::set_device(dev).unwrap();
    let stream = Stream::new(dev).unwrap();
    let max_tok = 8;
    let max_k = 8192;
    let act: Vec<f32> = (0..max_tok * max_k).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.3).collect();
    let act = DeviceBuffer::<f32>::from_slice(dev, &act, &stream).unwrap();
    let xq = DeviceBuffer::<u8>::new(dev, max_tok * max_k / 32 * 36 + 64).unwrap();
    let y = DeviceBuffer::<f32>::new(dev, max_tok * 8192).unwrap();
    for (rows, k) in [(4usize, 8192usize), (32, 2048), (256, 8192), (512, 2048), (1024, 2048), (2048, 2048),
        (8192, 256), (2048, 512)] {
        let row_bytes = k / 32 * 34;
        let bytes = rows * row_bytes;
        // Past twice the largest L2 of the cards in use (48 MB).
        let copies = (96 << 20) / bytes + 2;
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut w = vec![0u8; bytes];
        for (i, b) in w.iter_mut().enumerate() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // A sane f16 scale (0x2C00, 1/16) in each block's first two bytes.
            *b = match i % 34 { 0 => 0x00, 1 => 0x2C, _ => x as u8 };
        }
        let buf = DeviceBuffer::<u8>::new(dev, copies * bytes).unwrap();
        for c in 0..copies {
            buf.copy_from_host_at(c * bytes, &w, &stream).unwrap();
        }
        let mut line = format!("{rows:>5} x {k:<5} ({:5.2} MB):", bytes as f64 / 1e6);
        for n in [2usize, 3, 4, 5, 8] {
            ops::quantize_act(act.as_ptr(), xq.as_mut_ptr(), n * k, &stream).unwrap();
            let launches = copies.max(64);
            Graph::begin_capture(&stream).unwrap();
            for i in 0..launches {
                ops::matvec_q8(KernelType(8), buf.offset_ptr((i % copies) * bytes) as *const _, xq.as_ptr(),
                    y.as_mut_ptr(), k, rows, n, row_bytes, &stream).unwrap();
            }
            let g = Graph::end_capture(&stream).unwrap();
            g.launch(&stream).unwrap();
            stream.synchronize().unwrap();
            let reps = 20;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                g.launch(&stream).unwrap();
            }
            stream.synchronize().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / (reps * launches) as f64;
            line.push_str(&format!("  {n} tok {us:5.1} us ({:3.0} GB/s)", bytes as f64 / us / 1e3));
        }
        println!("{line}");
    }
    // The MoE router: an F32 matrix on the exact f32 path.
    let (rows, k) = (256usize, 2048usize);
    let bytes = rows * k * 4;
    let copies = (96 << 20) / bytes + 2;
    let w: Vec<f32> = (0..rows * k).map(|i| ((i * 2654435761usize % 1000) as f32 / 1000.0 - 0.5) * 0.1).collect();
    let buf = DeviceBuffer::<f32>::new(dev, copies * rows * k).unwrap();
    for c in 0..copies {
        buf.copy_from_host_at(c * rows * k, &w, &stream).unwrap();
    }
    let mut line = format!("{rows:>5} x {k:<5} F32 ({:5.2} MB):", bytes as f64 / 1e6);
    for n in [2usize, 3, 4, 5, 8] {
        let launches = copies.max(64);
        Graph::begin_capture(&stream).unwrap();
        for i in 0..launches {
            ops::matvec(KernelType(0), buf.offset_ptr((i % copies) * rows * k) as *const _, act.as_ptr(),
                y.as_mut_ptr(), k, rows, n, k * 4, &stream).unwrap();
        }
        let g = Graph::end_capture(&stream).unwrap();
        g.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let reps = 20;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            g.launch(&stream).unwrap();
        }
        stream.synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / (reps * launches) as f64;
        line.push_str(&format!("  {n} tok {us:5.1} us ({:3.0} GB/s)", bytes as f64 / us / 1e3));
    }
    println!("{line}");
}

/// The dense matrices of a hybrid layer (2560 wide model) by type, 2 to 4
/// tokens, in a captured graph: each type alone, then a Q6_K matrix followed
/// by one of another type, as two launches and as one (matvec_wide_group).
/// Matrices rotate past the L2.
///
///     cargo test --release -p airun-cuda --test matvec_bench mixed -- --ignored --nocapture
///
/// AIRUN_NO_K_WIDE=1 times the kernels the wide one replaced.
#[test]
#[ignore]
fn mixed_dense_shapes() {
    use airun_cuda::Graph;
    use airun_cuda::ops::WideMat;
    let dev: i32 = std::env::var("AIRUN_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    device::set_device(dev).unwrap();
    let stream = Stream::new(dev).unwrap();
    const MAX_K: usize = 6144;
    let act: Vec<f32> = (0..4 * MAX_K).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.3).collect();
    let act = DeviceBuffer::<f32>::from_slice(dev, &act, &stream).unwrap();
    let xq = DeviceBuffer::<u8>::new(dev, 4 * MAX_K / 32 * 36 + 64).unwrap();
    let y = DeviceBuffer::<f32>::new(dev, 8 * 10240).unwrap();
    // Random codes under sane scales would need every layout here; the time
    // does not depend on the values.
    let pool_bytes = 192usize << 20;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let noise: Vec<u8> = (0..pool_bytes).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect();
    let pool = DeviceBuffer::<u8>::from_slice(dev, &noise, &stream).unwrap();
    let time = |bytes: usize, launch: &dyn Fn(usize)| {
        let step = bytes.next_multiple_of(256);
        let copies = pool_bytes / step;
        let launches = copies.max(32);
        Graph::begin_capture(&stream).unwrap();
        for i in 0..launches {
            launch(i % copies * step);
        }
        let g = Graph::end_capture(&stream).unwrap();
        g.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..20 {
            g.launch(&stream).unwrap();
        }
        stream.synchronize().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / (20 * launches) as f64;
        format!("{us:6.1} us ({:3.0} GB/s)", bytes as f64 / us / 1e3)
    };
    let mat = |ty: i32, block: usize, rows: usize, k: usize, at: usize, out: usize| WideMat {
        ty: KernelType(ty), w: pool.offset_ptr(at) as *const _, y: y.offset_ptr(out).cast(), rows, row_bytes: k / 256 * block, run: 0,
    };
    let one = |m: WideMat, k: usize, n: usize|
        ops::matvec_q8(m.ty, m.w, xq.as_ptr(), m.y, k, m.rows, n, m.row_bytes, &stream).unwrap();
    let types = [("Q6_K", 14, 210usize), ("IQ4_XS", 23, 136), ("Q4_K", 12, 144), ("Q5_K", 13, 176)];
    for (rows, k) in [(6144usize, 2560usize), (10240, 2560), (2560, 6144)] {
        for (name, id, block) in types {
            let mut line = format!("{rows:>5} x {k:<4} {name:>6}:");
            for n in [2usize, 3, 4] {
                ops::quantize_act(act.as_ptr(), xq.as_mut_ptr(), n * k, &stream).unwrap();
                line.push_str(&format!("  {n} tok {}",
                    time(rows * k / 256 * block, &|at| one(mat(id, block, rows, k, at, 0), k, n))));
            }
            println!("{line}");
        }
    }
    // qkv in Q6_K, the gate in each type.
    let (big, small, k) = (6144usize, 6144usize, 2560usize);
    let first = (big * k / 256 * 210).next_multiple_of(256);
    for (name, id, block) in types {
        for joint in [false, true] {
            let mut line = format!("Q6_K + {name:>6}, {}:", if joint { "one launch  " } else { "two launches" });
            for n in [2usize, 3, 4] {
                ops::quantize_act(act.as_ptr(), xq.as_mut_ptr(), n * k, &stream).unwrap();
                line.push_str(&format!("  {n} tok {}", time(first + small * k / 256 * block, &|at| {
                    let m = [mat(14, 210, big, k, at, 0), mat(id, block, small, k, at + first, 4 * big)];
                    if joint && ops::matvec_wide_group_takes(&m, xq.as_ptr().cast(), k, n) {
                        ops::matvec_wide_group(&m, xq.as_ptr().cast(), k, n, &stream).unwrap();
                    } else {
                        m.into_iter().for_each(|m| one(m, k, n));
                    }
                })));
            }
            println!("{line}");
        }
    }
}
