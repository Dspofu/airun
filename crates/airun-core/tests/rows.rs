//! Opt-in GPU tests on a real model (run them with --test-threads=1: two
//! runtimes loading at once crash). Runtime::decode_rows (several slots in
//! one pass) must keep each slot's per-sequence state apart -- KV, and on
//! qwen4exp the PLE history and the QSA keys. A long prompt takes one row
//! past the QSA width. Its row is decoded twice, teacher-forced, next to
//! different conversations in different slots: its logits must not change
//! (run with AIRUN_MOE_OVERLAP=0 and AIRUN_MOE_CPU=0, so experts read from RAM
//! sum in a fixed order). Against the same slot decoded alone it matches only
//! with exact kernels (AIRUN_MATVEC_F32=1 AIRUN_MOE_F32=1): by default several
//! rows quantize their activations to int8 and one row does not, which moves
//! Qwen4-35B-A3B's logits by up to ~6 and changes a few greedy tokens.
use airun_core::{loader, LoadOptions};

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
#[ignore = "requires CUDA and AIRUN_TEST_ROWS_GGUF (and AIRUN_TEST_ROWS_TEXT, a long text file)"]
fn batched_rows_keep_slots_apart() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var("AIRUN_TEST_ROWS_GGUF")?;
    let opts = LoadOptions { ctx: 8192, batch: 512, slots: 3, ..Default::default() };
    let (mut rt, _) = loader::load(std::path::Path::new(&path), &opts, |_, _, _| {})?;
    rt.set_slots(3)?;
    let text = std::fs::read_to_string(std::env::var("AIRUN_TEST_ROWS_TEXT")?)?;
    let mut long = rt.tokenizer.encode(&text, false);
    long.truncate(3000);
    long.extend(rt.tokenizer.encode("\n\nIn one sentence, this code", false));
    let others: Vec<Vec<u32>> = ["The lighthouse keeper climbed the stairs and",
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
        "Las tres capitales más antiguas de Europa son",
        "A recipe for bread: first,"]
        .iter().map(|p| rt.tokenizer.encode(p, false)).collect();
    let vocab = rt.model.config.vocab_size;
    const STEPS: usize = 16;

    // Alone: the long prompt's greedy tokens, its logits at each step.
    let (logits, _) = rt.slot_begin(1, &long)?;
    let mut forced = vec![argmax(&logits)];
    let mut alone = Vec::new();
    for k in 0..STEPS {
        let l = rt.decode_rows(&[(1, forced[k])])?.to_vec();
        forced.push(argmax(&l));
        alone.push(l);
    }

    // Twice in a batch of three: (slot of the long prompt, the others' slots and prompts).
    let runs = [(1usize, [(0usize, 0usize), (2, 1)]), (2, [(1, 2), (0, 3)])];
    let mut batched: Vec<Vec<Vec<f32>>> = Vec::new();
    for (ls, rest) in runs {
        rt.slot_begin(ls, &long)?;
        let mut toks = Vec::new();
        for &(s, p) in &rest {
            let (l, _) = rt.slot_begin(s, &others[p])?;
            toks.push((s, argmax(&l)));
        }
        let mut mine = Vec::new();
        for k in 0..STEPS {
            // The long prompt's row sits between the others.
            let rows = vec![toks[0], (ls, forced[k]), toks[1]];
            let l = rt.decode_rows(&rows)?.to_vec();
            mine.push(l[vocab..2 * vocab].to_vec());
            toks[0].1 = argmax(&l[..vocab]);
            toks[1].1 = argmax(&l[2 * vocab..]);
        }
        batched.push(mine);
    }
    let mut apart = 0.0f32;
    let mut vs_alone = 0.0f32;
    for k in 0..STEPS {
        let a = max_diff(&batched[0][k], &batched[1][k]);
        let b = max_diff(&batched[0][k], &alone[k]);
        println!("step {k}: next to other slots {a:.5}, against alone {b:.4}, argmax {} / {}",
            argmax(&batched[0][k]), argmax(&alone[k]));
        apart = apart.max(a);
        vs_alone = vs_alone.max(b);
    }
    println!("long row: worst change next to other slots {apart:.5}, against alone {vs_alone:.4}");
    assert!(apart < 1e-2, "a row's logits depend on the other slots in the batch ({apart})");
    if std::env::var_os("AIRUN_MATVEC_F32").is_some() && std::env::var_os("AIRUN_MOE_F32").is_some() {
        assert!(vs_alone < 1e-2, "batched rows changed the logits by {vs_alone}");
    }
    Ok(())
}

/// Runtime::swap_slots: a conversation moved to another slot mid-decode goes
/// on exactly as it would have in place (run with AIRUN_MOE_OVERLAP=0 and
/// AIRUN_MOE_CPU=0). AIRUN_TEST_ROWS_CTX large enough (e.g. 248144 with
/// Qwen4-35B-A3B on 16 GB) puts some slots' KV caches in RAM, so the move
/// also copies cells between RAM and VRAM.
#[test]
#[ignore = "requires CUDA and AIRUN_TEST_ROWS_GGUF (and AIRUN_TEST_ROWS_TEXT, a long text file)"]
fn swapped_slot_continues_the_same() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var("AIRUN_TEST_ROWS_GGUF")?;
    let ctx = std::env::var("AIRUN_TEST_ROWS_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);
    let opts = LoadOptions { ctx, batch: 512, slots: 3, ..Default::default() };
    let (mut rt, _) = loader::load(std::path::Path::new(&path), &opts, |_, _, _| {})?;
    rt.set_slots(3)?;
    let ram: Vec<usize> = (0..3).map(|s| rt.model.placement.kv_ram_layers_of_slot(s)).collect();
    println!("attention layers with the KV cache in RAM, per slot: {ram:?}");
    let text = std::fs::read_to_string(std::env::var("AIRUN_TEST_ROWS_TEXT")?)?;
    let mut long = rt.tokenizer.encode(&text, false);
    long.truncate(3000);
    let short = rt.tokenizer.encode("The lighthouse keeper climbed the stairs and", false);
    const STEPS: usize = 8;
    // Slot 2 decodes STEPS tokens in place.
    let run = |rt: &mut airun_core::runtime::Runtime, swap: bool| -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
        rt.slot_begin(0, &short)?;
        let (logits, _) = rt.slot_begin(2, &long)?;
        let mut tok = argmax(&logits);
        let mut slot = 2;
        let mut out = Vec::new();
        for k in 0..STEPS {
            if swap && k == STEPS / 2 {
                rt.swap_slots(0, 2)?;
                slot = 0;
            }
            let l = rt.decode_rows(&[(slot, tok)])?.to_vec();
            tok = argmax(&l);
            out.push(l);
        }
        // The other conversation moved too: slot 2 holds the short prompt now.
        if swap {
            assert_eq!(rt.slot_history(2), &short[..], "the swap lost the other slot's conversation");
        }
        Ok(out)
    };
    let in_place = run(&mut rt, false)?;
    rt.swap_slots(0, 2)?; // back where run() expects them (both re-prefilled anyway)
    let moved = run(&mut rt, true)?;
    let worst = in_place.iter().zip(&moved).map(|(a, b)| max_diff(a, b)).fold(0.0f32, f32::max);
    println!("worst logit difference after the swap: {worst}");
    assert!(worst < 1e-3, "the moved conversation changed its logits by {worst}");
    Ok(())
}

/// Runtime::verify_rows (a batched verify with its drafts) must score each
/// token as decode_rows does when it takes the same tokens one a step: same
/// head, same global scale, each row's logits in its place. The two passes
/// may run other attention and expert kernels, so the logits only come close.
/// 10 conversations take the drafts' head past one pass of 8 rows; three texts
/// repeat over the slots, and the same text must draft the same token. With
/// experts in RAM run it with AIRUN_MOE_OVERLAP=0 and AIRUN_MOE_CPU=0: their
/// sum order alone moves the worst logit by twice the kernels' difference.
/// The heads the single steps left behind must draft the same once caught up.
#[test]
#[ignore = "requires CUDA and AIRUN_TEST_ROWS_GGUF, a model with an MTP head"]
fn batched_verify_scores_like_single_steps() -> Result<(), Box<dyn std::error::Error>> {
    const SLOTS: usize = 10;
    const STEPS: usize = 16;
    let path = std::env::var("AIRUN_TEST_ROWS_GGUF")?;
    let opts = LoadOptions { ctx: 4096, batch: 512, slots: SLOTS, draft: Some(3), ..Default::default() };
    let (mut rt, _) = loader::load(std::path::Path::new(&path), &opts, |_, _, _| {})?;
    rt.set_slots(SLOTS)?;
    let texts: Vec<Vec<u32>> = ["The lighthouse keeper climbed the stairs and",
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
        "Las tres capitales más antiguas de Europa son"]
        .iter().map(|p| rt.tokenizer.encode(p, false)).collect();
    let vocab = rt.model.config.vocab_size;
    for n in [3usize, SLOTS] {
        let begin = |rt: &mut airun_core::runtime::Runtime| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
            (0..n).map(|s| Ok(argmax(&rt.slot_begin(s, &texts[s % 3])?.0))).collect()
        };
        // One token a step: every slot's greedy tokens and their logits.
        let mut forced = vec![begin(&mut rt)?];
        let mut single = Vec::new();
        for k in 0..STEPS {
            let rows: Vec<(usize, u32)> = forced[k].iter().copied().enumerate().collect();
            let l = rt.decode_rows(&rows)?.to_vec();
            // Every copy of a text goes on with the first one's token.
            forced.push((0..n).map(|s| argmax(&l[(s % 3) * vocab..(s % 3 + 1) * vocab])).collect());
            single.push(l);
        }
        // Plain steps leave the MTP heads behind; caught up, they draft what
        // heads fed at every step do (below).
        assert!((0..n).all(|s| rt.head_follows(s)), "a plain batched step put an MTP head out");
        rt.catch_up_heads(&(0..n).collect::<Vec<_>>())?;
        assert!((0..n).all(|s| rt.head_synced(s)));
        let next: Vec<(usize, u32)> = forced[STEPS].iter().copied().enumerate().collect();
        let late = rt.draft_rows(&next, 1)?;

        // The same tokens two a step.
        begin(&mut rt)?;
        let mut last = Vec::new();
        let (mut worst, mut right, mut alike, mut copies) = (0.0f32, 0, 0, 0);
        for k in (0..STEPS).step_by(2) {
            let rows: Vec<(usize, Vec<u32>)> = (0..n).map(|s| (s, vec![forced[k][s], forced[k + 1][s]])).collect();
            let v = rt.verify_rows(&rows, true, false)?;
            let logits = v.logits.as_ref().ok_or("verify_rows returned no logits")?;
            for s in 0..n {
                for i in 0..2 {
                    let at = 2 * s + i;
                    let got = &logits[at * vocab..(at + 1) * vocab];
                    let want = &single[k + i][s * vocab..(s + 1) * vocab];
                    assert_eq!(v.picks[at], argmax(got), "slot {s}, step {}: the pick is not its logits' best", k + i);
                    let peak = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    worst = worst.max(max_diff(got, want) / peak);
                }
            }
            let accept: Vec<(usize, u32)> = (0..n).map(|s| (2, forced[k + 2][s])).collect();
            let drafts = rt.accept_rows(&accept, 1)?;
            last = drafts.clone();
            for s in 0..n {
                right += usize::from(k + 3 <= STEPS && drafts[s][0] == forced[k + 3][s]);
                if s >= 3 {
                    copies += 1;
                    alike += usize::from(drafts[s] == drafts[s % 3]);
                }
            }
        }
        println!("{n} conversations: worst logit difference {:.3}% of the row's peak; {right} of {} drafts right, \
            {alike} of {copies} like the same text's in another slot", 100.0 * worst, n * (STEPS / 2 - 1));
        let same = (0..n).filter(|&s| late[s] == last[s]).count();
        println!("{same} of {n} heads that caught up draft like those fed at every step");
        assert!(same * 10 >= n * 6, "only {same} of {n} heads that caught up draft like those fed at every step");
        assert!(worst < 0.3, "a batched verify's logits differ from single steps' by {:.0}% of their peak", 100.0 * worst);
        assert!(right > 0, "no batched draft matched the model's next token");
        assert!(alike * 10 >= copies * 8, "the same text drafted other tokens in {} of {copies} rows", copies - alike);
    }
    Ok(())
}
