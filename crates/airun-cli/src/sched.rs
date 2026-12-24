//! Several requests at once (serve --parallel N), as llama-server's slots.
//!
//! One thread owns the turns on the model. A request takes a free slot --
//! the one whose cache already holds the longest prefix of its prompt, so a
//! chat's next turn finds its own history -- and is prefilled there; then
//! every active request advances one token per step through
//! Runtime::decode_rows, which reads each weight once for all of them. The
//! requesting thread gets its tokens over a channel and does everything else
//! (stop sequences, streaming, the response) as it did with one request at a
//! time. The runtime lock is taken per step, so tokenize and the other small
//! endpoints keep working between steps.
//!
//! A request with nobody else running or waiting runs alone through
//! Runtime::generate on its slot, as without --parallel: the MTP head drafts,
//! greedy picks stay on the GPU, the decode graphs and the turn snapshot work.
//! The batched path reads every logit back and samples on the host, so a lone
//! request there lost up to 29% (27B with --draft 4: 38.6 -> 27.4 tok/s).
//! When another request arrives the lone one pauses after the token it is
//! handing out, and both go on in batched steps.
//!
//! With drafting on, a batched step speculates too (spec_step): every
//! request's drafts are verified in one pass and each takes 1 + accepted
//! tokens, with fewer drafts the more requests there are (Runtime::rows_draft),
//! or none while they measure slower (rows_tuner.rs).
//! 27B NVFP4, 5070 Ti + 5060, --draft 3: 2 requests 59 -> 81 tok/s summed,
//! 4 requests 106 -> 117.
//!
//! A long prompt arriving while others decode is prefilled a part of about
//! [`TURN_PREFILL`] at a time, between [`TURN_DECODE`] of batched steps.
//! With AIRUN_NO_HC_ROWS=1 a qwen4exp model (Runtime::batches_rows) takes
//! turns instead: each request runs alone for TURN_DECODE (or until a new one
//! arrives), then the next, and a long prompt gets a part per turn.
//!
//! A request goes to the slot that holds most of its prompt, then into the
//! free slot with the fewest KV caches in RAM (that slot's conversation moves
//! the other way, cache and all); a running one moves up when such a slot
//! frees (Runtime::swap_slots).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::Instant;

use airun_core::runtime::{GenerationStats, Runtime, StopReason};
use airun_core::Sampler;
use tokio::sync::Mutex;

pub enum Event {
    /// A token and the text it completes (may be empty mid-character).
    Token(u32, String),
    Done(Result<GenerationStats, String>),
}

pub struct Job {
    pub tokens: Vec<u32>,
    pub max_tokens: usize,
    pub sampler: Sampler,
    pub events: Sender<Event>,
    /// Raised by the requester to end the generation (stop sequence, client gone).
    pub cancel: Arc<AtomicBool>,
    /// Told after each batch of this job's prefill (`return_progress`).
    pub progress: Option<airun_core::runtime::PrefillHook>,
}

struct Running {
    slot: usize,
    job: Job,
    /// Prompt and generated tokens, for the sampler's penalties.
    history: Vec<u32>,
    decoder: airun_core::tokenizer::StreamDecoder,
    next: u32,
    last: u32,
    generated: usize,
    /// Prompt tokens already in the slot, while its prefill runs in turns.
    prefilled: usize,
    /// Tokens a second the last part prefilled.
    prefill_rate: Option<f64>,
    cached: usize,
    prefill_ms: f64,
    decode_start: Instant,
    drafted: usize,
    accepted: usize,
    /// The MTP head's drafts for the token after `next`, for the next
    /// batched speculative step (empty: none yet).
    drafts: Vec<u32>,
}

/// How long a request generates per turn when the model does not batch rows,
/// and how long batched steps run between a joining prompt's parts.
/// Every other stream waits that long times the requests running: turns of
/// 64 tokens held each of 4 streams ~3 s. Switching slots is cheap
/// (Qwen4-35B-A3B, 4 streams: 4-token turns summed 62 tok/s, one stream 66).
const TURN_DECODE: std::time::Duration = std::time::Duration::from_millis(200);

/// The scheduler thread's handle.
pub struct Scheduler {
    jobs: std::sync::Mutex<Sender<Job>>,
    /// Why the thread is gone, once it is.
    stopped: Arc<std::sync::OnceLock<String>>,
}

impl Scheduler {
    /// Hands a job to the thread; false when it has stopped.
    pub fn submit(&self, job: Job) -> bool {
        self.jobs.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_ok()
    }

    /// Why no request can run any more, for `/health`; None while they can.
    pub fn stopped(&self) -> Option<&str> {
        self.stopped.get().map(String::as_str)
    }
}

/// Starts the scheduler thread.
pub fn spawn(runtime: Arc<Mutex<Runtime>>) -> Scheduler {
    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    let stopped = Arc::new(std::sync::OnceLock::new());
    let why = Arc::clone(&stopped);
    std::thread::Builder::new()
        .name("airun-scheduler".into())
        .spawn(move || {
            let mut waiting = std::collections::VecDeque::new();
            let draft = runtime.blocking_lock().draft();
            let end = supervise(|| run(&runtime, &rx, &mut waiting), || {
                let mut rt = runtime.blocking_lock();
                // What solo() sets for one request and puts back after it.
                rt.set_draft(draft);
                rt.set_prefill_hook(None);
                rt.recover().map_err(|e| e.to_string())
            });
            if let Err(e) = end {
                eprintln!("error: no more requests can run ({e}); restart the server");
                // Before `rx` and `waiting` drop, which fails their requests.
                let _ = why.set(e);
            }
        })
        .expect("the scheduler thread starts");
    Scheduler { jobs: std::sync::Mutex::new(tx), stopped }
}

/// Runs `body` until it returns, again after each panic that `recover` can
/// clean up after. One panic used to end the thread, and with it every later
/// request, while `/health` still said ok. The requests running when it
/// happened are lost (their event channels close); the waiting ones are kept.
/// Err says why it gave up.
fn supervise(mut body: impl FnMut(), mut recover: impl FnMut() -> Result<(), String>) -> Result<(), String> {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    // The panic itself is already on stderr, from the default hook.
    while catch_unwind(AssertUnwindSafe(&mut body)).is_err() {
        match catch_unwind(AssertUnwindSafe(&mut recover)) {
            Ok(Ok(())) => eprintln!("warning: the scheduler failed (above) and started again; the requests that were \
                running are lost and every slot's cached conversation was dropped"),
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err("the model's state could not be reset after an internal error".into()),
        }
    }
    Ok(())
}

#[cfg(test)]
mod supervise_tests {
    use super::supervise;

    #[test]
    fn a_panic_that_can_be_cleaned_up_after_does_not_end_the_scheduler() {
        let (mut runs, mut cleanups) = (0, 0);
        let end = supervise(|| { runs += 1; if runs < 3 { panic!("test") } }, || { cleanups += 1; Ok(()) });
        assert_eq!((end, runs, cleanups), (Ok(()), 3, 2));
    }

    #[test]
    fn it_gives_up_when_the_state_cannot_be_trusted() {
        let mut runs = 0;
        assert_eq!(supervise(|| { runs += 1; panic!("test") }, || Err("mid-pass".into())), Err("mid-pass".into()));
        assert_eq!(runs, 1);
        assert!(supervise(|| panic!("test"), || panic!("test")).is_err());
    }
}

fn run(runtime: &Mutex<Runtime>, rx: &Receiver<Job>, waiting: &mut std::collections::VecDeque<Job>) {
    let (slots, batched) = {
        let rt = runtime.blocking_lock();
        (rt.n_slots(), rt.batches_rows())
    };
    let mut active: Vec<Running> = Vec::new();
    // When each slot last took a request (0: never), for admit's tie-break.
    let mut used = vec![0u64; slots];
    let mut last_step = Instant::now();
    let started = Instant::now();
    // Requests whose long prompt is prefilled a part at a time between
    // batched steps (batched models), and when the last part ran.
    let mut joining: Vec<Running> = Vec::new();
    let mut last_part = Instant::now();
    let mut tuner = crate::rows_tuner::RowsTuner::default();
    loop {
        // Take what has arrived; with nothing running, wait for a job.
        loop {
            match rx.try_recv() {
                Ok(j) => waiting.push_back(j),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if active.is_empty() && waiting.is_empty() {
                        return;
                    }
                    break;
                }
            }
        }
        if active.is_empty() && waiting.is_empty() && joining.is_empty() {
            match rx.recv() {
                Ok(j) => waiting.push_back(j),
                Err(_) => return,
            }
        }

        if !batched {
            take_turn(runtime, rx, &mut active, waiting, &mut used, slots);
            continue;
        }

        // A short job (a title, a yes/no, a classification) arriving while one
        // generates runs alone ahead of it, then that one resumes, instead of
        // both decoding in batched steps without drafts. 27B, an ~880-token
        // title prompt every 2.5 s during a 1500-token reply: 44.0 to 47.1 tok/s.
        if active.len() == 1 && joining.is_empty() && !solo_disabled() {
            if let Some(i) = waiting.iter().position(is_short) {
                let job = waiting.remove(i).expect("found above");
                if job.cancel.load(Ordering::Relaxed) {
                    let _ = job.events.send(Event::Done(Err("cancelled".into())));
                    continue;
                }
                let mut rt = runtime.blocking_lock();
                let slot = place(&mut rt, &job.tokens, &slots_of(&active), &mut used);
                let r = fresh(&rt, slot, job, 0, 0.0);
                if let Some(r) = solo(&mut rt, r, rx, waiting, None) {
                    active.push(r);
                }
                continue;
            }
        }

        // Alone: run it as without --parallel until someone else arrives.
        if active.len() + waiting.len() == 1 && joining.is_empty() && !solo_disabled() {
            let r = match waiting.pop_front() {
                Some(job) if job.cancel.load(Ordering::Relaxed) => {
                    let _ = job.events.send(Event::Done(Err("cancelled".into())));
                    continue;
                }
                Some(job) => {
                    let mut rt = runtime.blocking_lock();
                    let slot = place(&mut rt, &job.tokens, &slots_of(&active), &mut used);
                    fresh(&rt, slot, job, 0, 0.0)
                }
                None => active.pop().expect("one is running"),
            };
            let mut rt = runtime.blocking_lock();
            let mut r = r;
            if r.generated > 0 {
                promote(&mut rt, std::slice::from_mut(&mut r), &[], &mut used);
            }
            if let Some(r) = solo(&mut rt, r, rx, waiting, None) {
                active.push(r);
            }
            continue;
        }

        // Admit one waiting job per step. While others are decoding, a long
        // prompt is prefilled a part of about TURN_PREFILL at a time between
        // TURN_DECODE of batched steps (as the turns of take_turn do): whole,
        // a 17k-token prompt held three Qwen4 streams for ~18 s.
        if active.len() + joining.len() < slots {
            if let Some(job) = waiting.pop_front() {
                if job.cancel.load(Ordering::Relaxed) {
                    let _ = job.events.send(Event::Done(Err("cancelled".into())));
                } else {
                    let mut rt = runtime.blocking_lock();
                    let mut busy = slots_of(&active);
                    busy.extend(slots_of(&joining));
                    let slot = place(&mut rt, &job.tokens, &busy, &mut used);
                    let r = fresh(&rt, slot, job, 0, 0.0);
                    let r = if active.is_empty() {
                        Some(r)
                    } else {
                        match prefill_part(&mut rt, r) {
                            Some((r, true)) => {
                                joining.push(r);
                                last_part = Instant::now();
                                None
                            }
                            Some((r, false)) => Some(r),
                            None => None,
                        }
                    };
                    if let Some(r) = r {
                        match begin(&mut rt, r) {
                            Ok(Some(r)) => active.push(r),
                            Ok(None) => {}
                            Err((job, e)) => {
                                let _ = job.events.send(Event::Done(Err(e)));
                            }
                        }
                    }
                }
                continue;
            }
        }
        // The next part of a joining prompt, after a turn of batched steps
        // (right away, and to its end, when nobody else is decoding).
        if !joining.is_empty() && (active.is_empty() || last_part.elapsed() >= TURN_DECODE) {
            let r = joining.remove(0);
            let mut rt = runtime.blocking_lock();
            let r = if r.job.cancel.load(Ordering::Relaxed) {
                finish(&rt, r, StopReason::Cancelled);
                None
            } else if active.is_empty() {
                Some(r)
            } else {
                match prefill_part(&mut rt, r) {
                    Some((r, true)) => {
                        joining.push(r);
                        None
                    }
                    Some((r, false)) => Some(r),
                    None => None,
                }
            };
            if let Some(r) = r {
                match begin(&mut rt, r) {
                    Ok(Some(r)) => active.push(r),
                    Ok(None) => {}
                    Err((job, e)) => {
                        let _ = job.events.send(Event::Done(Err(e)));
                    }
                }
            }
            last_part = Instant::now();
            continue;
        }

        if active.is_empty() {
            continue;
        }
        // With drafting on, every running request verifies its drafts in one
        // pass: each gets 1 + accepted tokens a step instead of 1.
        let tuned;
        {
            let mut rt = runtime.blocking_lock();
            promote(&mut rt, &mut active, &slots_of(&joining), &mut used);
            let n = active.len();
            let room = active.iter().all(|r| rt.slot_history(r.slot).len() + 2 * (rt.draft() + 1) <= rt.ctx());
            let most = if room { rt.rows_draft(n) } else { 0 };
            // Choosing takes heads that can draft: one that cannot rides
            // along on filler, whose misses say nothing of the drafts.
            tuned = most > 0 && !airun_core::runtime::rows_draft_fixed() && active.iter().all(|r| rt.head_follows(r.slot));
            let k = if tuned { tuner.choose(n, most) } else { most };
            if k > 0 {
                let t0 = Instant::now();
                match spec_step(&mut rt, &mut active, k) {
                    Ok(tokens) if tuned => tuner.observe(n, k, tokens, t0.elapsed().as_secs_f64() * 1e3),
                    Ok(_) => {}
                    Err(e) => active.drain(..).for_each(|r| fail(&mut rt, r, &e.to_string())),
                }
                if step_timing() {
                    eprintln!("sched spec step: {n} rows, {k} drafts, {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
                }
                last_step = Instant::now();
                continue;
            }
        }
        // One token for every running request.
        for r in active.iter_mut() {
            r.drafts.clear();
        }
        let rows: Vec<(usize, u32)> = active.iter().map(|r| (r.slot, r.next)).collect();
        let mut rt = runtime.blocking_lock();
        let t0 = Instant::now();
        let vocab = rt.model.config.vocab_size;
        let ctx = rt.ctx();
        // Every sampler working from a row's best logits: only those cross
        // to the host (Runtime::decode_rows_sparse).
        let sparse = active.iter().all(|r| r.job.sampler.sparse_rank().is_some());
        let stepped = if sparse {
            rt.decode_rows_sparse(&rows).and_then(|cands| {
                let f = t0.elapsed().as_secs_f64() * 1e3;
                Ok((sample_rows_sparse(&mut *rt, &mut active, cands, vocab)?, f))
            })
        } else {
            rt.decode_rows(&rows).map(|logits| {
                let f = t0.elapsed().as_secs_f64() * 1e3;
                (sample_rows(&mut active, logits, vocab), f)
            })
        };
        let (toks, forward_ms) = match stepped {
            Ok(v) => v,
            Err(e) => {
                active.drain(..).for_each(|r| fail(&mut rt, r, &e.to_string()));
                continue;
            }
        };
        let t2 = Instant::now();
        let mut still = Vec::with_capacity(active.len());
        for (mut r, tok) in active.drain(..).zip(toks) {
            let full = rt.slot_history(r.slot).len() >= ctx;
            match emit(&rt, &mut r, tok, full) {
                Some(stop) => finish(&rt, r, stop),
                None => still.push(r),
            }
        }
        if step_timing() {
            eprintln!("sched step: {} rows, forward {:.2} ms, sample {:.2} ms, emit {:.2} ms, between steps {:.2} ms, at {:.3} s",
                rows.len(), forward_ms, (t2 - t0).as_secs_f64() * 1e3 - forward_ms, t2.elapsed().as_secs_f64() * 1e3,
                (t0 - last_step).as_secs_f64() * 1e3, t0.duration_since(started).as_secs_f64());
        }
        if tuned {
            tuner.observe(rows.len(), 0, rows.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
        last_step = Instant::now();
        active = still;
    }
}

/// One batched speculative step: every request's newest token and drafts
/// through one verify, then each takes the drafts the main model agrees with
/// (or, sampling, those sample_draft keeps) and the model's own next token,
/// exactly as a lone generate does. A request whose head cannot draft
/// (prefilled without it) rides along with filler drafts: still exact, it
/// just takes one token. Returns how many tokens the step came to.
fn spec_step(rt: &mut Runtime, active: &mut Vec<Running>, k: usize) -> anyhow::Result<usize> {
    // After plain batched steps the heads are a few tokens behind.
    rt.catch_up_heads(&slots_of(active))?;
    // Drafts from a step with fewer rows are longer: their first k still hold.
    for r in active.iter_mut() {
        r.drafts.truncate(k);
    }
    let need: Vec<(usize, u32)> = active.iter()
        .filter(|r| r.drafts.len() != k && rt.head_synced(r.slot)).map(|r| (r.slot, r.next)).collect();
    if !need.is_empty() {
        let drafted = rt.draft_rows(&need, k)?;
        for ((slot, _), d) in need.iter().zip(drafted) {
            if let Some(r) = active.iter_mut().find(|r| r.slot == *slot) {
                r.drafts = d;
            }
        }
    }
    for r in active.iter_mut() {
        if r.drafts.len() != k {
            r.drafts = vec![r.next; k];
        }
    }
    let rows: Vec<(usize, Vec<u32>)> = active.iter().map(|r| {
        let mut v = vec![r.next];
        v.extend_from_slice(&r.drafts);
        (r.slot, v)
    }).collect();
    let sampling = active.iter().any(|r| !r.job.sampler.is_pure_greedy());
    let vocab = rt.model.config.vocab_size;
    // Sampled rows from each token's best logits when every sampler can.
    let sparse = active.iter().all(|r| r.job.sampler.is_pure_greedy() || r.job.sampler.sparse_rank().is_some());
    let tv = Instant::now();
    let verified = rt.verify_rows(&rows, sampling, sparse)?;
    let verify_ms = tv.elapsed().as_secs_f64() * 1e3;
    let t = verified.t;
    let picks = verified.picks;
    let cands = verified.cands;
    // Per request: the tokens it takes, in order (accepted drafts, then the
    // model's next). Sampled requests on threads of their own, as sample_rows.
    let mut logits = verified.logits;
    let chosen: Vec<(usize, u32)> = if let Some(cands) = cands {
        sample_verified_sparse(rt, active, &picks, &cands, t, vocab)?
    } else {
        let rows_logits: Vec<Option<&mut [f32]>> = match logits.as_deref_mut() {
            Some(l) => l.chunks_mut(t * vocab).map(Some).collect(),
            None => (0..active.len()).map(|_| None).collect(),
        };
        std::thread::scope(|sc| {
            let handles: Vec<_> = active.iter_mut().zip(rows_logits).enumerate().map(|(b, (r, lg))| {
                let picks = &picks[b * t..(b + 1) * t];
                let drafts = &r.drafts;
                let sampler = &mut r.job.sampler;
                let hist = &r.history;
                sc.spawn(move || -> (usize, u32) {
                    match lg {
                        Some(lg) if !sampler.is_pure_greedy() => {
                            let mut h = hist.clone();
                            let mut a = 0;
                            while a < drafts.len() {
                                let row = &mut lg[a * vocab..(a + 1) * vocab];
                                let (tok, took) = sampler.sample_draft(row, &h, drafts[a]);
                                if !took {
                                    return (a, tok);
                                }
                                h.push(tok);
                                a += 1;
                            }
                            let row = &mut lg[a * vocab..(a + 1) * vocab];
                            (a, sampler.sample(row, &h))
                        }
                        _ => {
                            let mut a = 0;
                            while a < drafts.len() && drafts[a] == picks[a] {
                                a += 1;
                            }
                            (a, picks[a])
                        }
                    }
                })
            }).collect();
            handles.into_iter().map(|h| h.join().expect("a sampler thread does not panic")).collect()
        })
    };
    // Hand the tokens out; a request stops wherever a lone one would.
    let ctx = rt.ctx();
    let mut accept = Vec::with_capacity(active.len());
    let mut ended = Vec::with_capacity(active.len());
    for (r, &(a, next)) in active.iter_mut().zip(&chosen) {
        let real = r.drafts != vec![r.next; k] || rt.head_synced(r.slot);
        if real {
            r.drafted += k;
            r.accepted += a;
        }
        let base = rt.slot_history(r.slot).len();
        let mut committed = 1;
        let mut stop = None;
        let toks: Vec<u32> = r.drafts[..a].to_vec();
        for &tok in &toks {
            if let Some(s) = emit(rt, r, tok, base + committed >= ctx) {
                stop = Some(s);
                break;
            }
            committed += 1;
        }
        if stop.is_none() {
            stop = emit(rt, r, next, base + committed >= ctx);
        }
        accept.push((committed, next));
        ended.push(stop);
    }
    let ta = Instant::now();
    let drafts = rt.accept_rows(&accept, k)?;
    if step_timing() {
        eprintln!("  verify {verify_ms:.2} ms, accept {:.2} ms, accepted {:?}", ta.elapsed().as_secs_f64() * 1e3,
            accept.iter().map(|a| a.0).collect::<Vec<_>>());
    }
    let mut still = Vec::with_capacity(active.len());
    for ((mut r, stop), d) in active.drain(..).zip(ended).zip(drafts) {
        match stop {
            Some(stop) => finish(rt, r, stop),
            None => {
                r.drafts = if rt.head_synced(r.slot) { d } else { Vec::new() };
                still.push(r);
            }
        }
    }
    *active = still;
    Ok(accept.iter().map(|a| a.0).sum())
}

/// spec_step's picks from each verified token's best logits (`cands`,
/// SPARSE_CANDIDATES a token, `t` tokens a row): what the threads of
/// spec_step decide from whole rows, a row read whole only for a token its
/// sampler cannot decide from them (Sampler::sample_sparse).
fn sample_verified_sparse(rt: &mut Runtime, active: &mut [Running], picks: &[u32], cands: &[(u32, f32)], t: usize,
                          vocab: usize) -> airun_core::Result<Vec<(usize, u32)>> {
    let k = airun_core::sample::SPARSE_CANDIDATES;
    let mut chosen = Vec::with_capacity(active.len());
    for (b, r) in active.iter_mut().enumerate() {
        let picks = &picks[b * t..(b + 1) * t];
        if r.job.sampler.is_pure_greedy() {
            let mut a = 0;
            while a < r.drafts.len() && r.drafts[a] == picks[a] {
                a += 1;
            }
            chosen.push((a, picks[a]));
            continue;
        }
        let mut h = r.history.clone();
        let mut a = 0;
        let pick = loop {
            let draft = r.drafts.get(a).copied();
            let at = b * t + a;
            let row = &cands[at * k..(at + 1) * k];
            let (tok, took) = match r.job.sampler.sample_sparse(row, row[k - 1].1, vocab, &h, draft) {
                Some(v) => v,
                None => {
                    let full = rt.rows_logits_row(at)?;
                    match draft {
                        Some(d) => r.job.sampler.sample_draft(full, &h, d),
                        None => (r.job.sampler.sample(full, &h), false),
                    }
                }
            };
            if draft.is_none() || !took {
                break tok;
            }
            h.push(tok);
            a += 1;
        };
        chosen.push((a, pick));
    }
    Ok(chosen)
}

/// AIRUN_SCHED_TIMING=1 prints where each batched step's time went.
fn step_timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_SCHED_TIMING").is_ok_and(|v| v.trim() != "0"))
}

/// Each row's next token from its logits (`vocab` floats a row), the rows on
/// threads of their own: sampling a 248k vocabulary takes milliseconds, and
/// one after another the GPU waited for all of them every step.
fn sample_rows(active: &mut [Running], logits: &mut [f32], vocab: usize) -> Vec<u32> {
    if active.len() == 1 {
        let r = &mut active[0];
        return vec![r.job.sampler.sample(&mut logits[..vocab], &r.history)];
    }
    let work = active.iter_mut().zip(logits.chunks_mut(vocab))
        .map(|(r, row)| (&mut r.job.sampler, &r.history, row));
    std::thread::scope(|sc| {
        let handles: Vec<_> = work.map(|(s, h, row)| sc.spawn(move || s.sample(row, h))).collect();
        handles.into_iter().map(|h| h.join().expect("a sampler thread does not panic")).collect()
    })
}

/// [`sample_rows`] from each row's best logits (`cands`, SPARSE_CANDIDATES a
/// row; None: the step read none), reading a row whole only when its
/// sampler cannot decide from them (Sampler::sample_sparse).
fn sample_rows_sparse(rt: &mut Runtime, active: &mut [Running], cands: Option<Vec<(u32, f32)>>, vocab: usize)
    -> airun_core::Result<Vec<u32>> {
    let k = airun_core::sample::SPARSE_CANDIDATES;
    let mut toks = Vec::with_capacity(active.len());
    for (b, r) in active.iter_mut().enumerate() {
        let picked = cands.as_ref().and_then(|c| {
            let row = &c[b * k..(b + 1) * k];
            r.job.sampler.sample_sparse(row, row[k - 1].1, vocab, &r.history, None).map(|(tok, _)| tok)
        });
        toks.push(match picked {
            Some(tok) => tok,
            None => {
                let logits = rt.rows_logits_row(b)?;
                r.job.sampler.sample(logits, &r.history)
            }
        });
    }
    Ok(toks)
}

/// Cached tokens a lone request may prefill again to get the MTP head back
/// (its cache missed them): a few hundred cost less than drafting gains over
/// a reply.
const REDO_FOR_DRAFTS: usize = 256;

/// A job short enough to run ahead of one generating ([`run`]): at most
/// this many tokens out and this many in (its prefill is what the other
/// waits for, ~0.4 s at 1k tokens on the 27B).
const SHORT_JOB_TOKENS: usize = 64;
const SHORT_JOB_PROMPT: usize = 4096;

fn is_short(job: &Job) -> bool {
    job.max_tokens <= SHORT_JOB_TOKENS && job.tokens.len() <= SHORT_JOB_PROMPT
}

/// AIRUN_NO_PARALLEL_SOLO=1 sends a lone request through the batched path too.
fn solo_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_PARALLEL_SOLO").is_ok_and(|v| v.trim() != "0"))
}

/// A slot whose KV cache is partly in RAM reads it over PCIe every step (at
/// 128k that halves decoding): with every attention layer's cache there and
/// a prompt of [`RAM_PENALTY_FULL_AT`] tokens or more, it must hold this many
/// more tokens of the prompt than one all in VRAM to be picked, about what
/// prefilling them costs against a few hundred tokens decoded at half speed.
/// It shrinks with the share of layers in RAM and with the prompt: a short
/// chat barely notices the copies.
const RAM_SLOT_PENALTY: i64 = 8192;
const RAM_PENALTY_FULL_AT: i64 = 16384;

/// How good slot `s` is for a prompt of `prompt` tokens that reuses `reuse`
/// of the `held` tokens it holds, with `in_ram` of its `attn_layers`
/// attention caches in RAM. A prompt that stops short of `turn` (where the
/// slot's last turn starts) is another conversation, which pays `held` less
/// `reuse` again if it comes back: with a flat penalty, an unrelated request
/// beat every idle slot to slot 0 (the only one all in VRAM) and two chats
/// in turn each prefilled from zero.
fn slot_score(reuse: usize, held: usize, turn: usize, in_ram: usize, attn_layers: usize, prompt: usize) -> i64 {
    let ram = if in_ram == 0 {
        0
    } else {
        RAM_SLOT_PENALTY * in_ram as i64 / attn_layers.max(in_ram) as i64
            * (prompt as i64).min(RAM_PENALTY_FULL_AT) / RAM_PENALTY_FULL_AT
    };
    let evicted = if reuse >= turn { 0 } else { held.saturating_sub(reuse) as i64 };
    reuse as i64 - ram - evicted
}

/// The free slot a job goes to: the best [`slot_score`]; on a tie (often
/// idle slots) the one with the fewest KV caches in RAM, then the least
/// recently used.
fn pick_slot(rt: &Runtime, tokens: &[u32], busy: &[usize], used: &mut [u64]) -> usize {
    let free = (0..used.len()).filter(|s| !busy.contains(s));
    let cfg = &rt.model.config;
    let attn_layers = (0..cfg.n_run_layers())
        .filter(|&l| cfg.layer_kind(l) == airun_core::config::LayerKind::Attention).count();
    let slot = free.max_by_key(|&s| {
        let in_ram = rt.model.placement.kv_ram_layers_of_slot(s);
        let score = slot_score(rt.slot_prefix(s, tokens), rt.slot_history(s).len(), rt.slot_turn_start(s), in_ram,
            attn_layers, tokens.len());
        (score, std::cmp::Reverse(in_ram), std::cmp::Reverse(used[s]), usize::MAX - s)
    }).expect("a slot is free");
    used[slot] = used.iter().max().copied().unwrap_or(0) + 1;
    slot
}

#[cfg(test)]
mod slot_tests {
    use super::slot_score;

    #[test]
    fn an_unrelated_short_chat_takes_an_idle_slot_over_evicting_one() {
        // Slot 0 all in VRAM holds a 300-token chat; slot 1 is idle with 1
        // of 16 caches in RAM.
        assert!(slot_score(0, 0, 0, 1, 16, 60) > slot_score(0, 300, 120, 0, 16, 60));
    }

    #[test]
    fn a_long_prompt_still_avoids_a_slot_mostly_in_ram() {
        // 100k-token prompt, nothing reusable: an empty slot with every cache
        // in RAM loses to evicting a 2k chat from the VRAM slot.
        assert!(slot_score(0, 2000, 1800, 0, 16, 100_000) > slot_score(0, 0, 0, 16, 16, 100_000));
    }

    #[test]
    fn the_conversation_s_own_slot_wins() {
        // Back to the turn snapshot: the old answer is rewritten, not evicted.
        assert!(slot_score(58, 210, 58, 0, 16, 103) > slot_score(0, 0, 0, 1, 16, 103));
        assert!(slot_score(500, 520, 500, 8, 16, 560) > slot_score(0, 0, 0, 0, 16, 560));
    }
}

/// A job's state before its first token.
fn fresh(rt: &Runtime, slot: usize, job: Job, cached: usize, prefill_ms: f64) -> Running {
    let history: Vec<u32> = job.tokens.iter().copied().filter(|&t| !airun_core::runtime::is_image_token(t)).collect();
    Running {
        slot, history, decoder: rt.tokenizer.stream_decoder(), next: 0, last: 0, generated: 0, prefilled: 0, prefill_rate: None, cached,
        prefill_ms, decode_start: Instant::now(), drafted: 0, accepted: 0, drafts: Vec::new(), job,
    }
}

/// One turn of a model that cannot batch rows: takes waiting jobs into free
/// slots, then runs the next request alone for up to [`TURN_DECODE`]
/// (a short job not yet started goes first) and puts it back at the end.
fn take_turn(runtime: &Mutex<Runtime>, rx: &Receiver<Job>, active: &mut Vec<Running>,
             waiting: &mut std::collections::VecDeque<Job>, used: &mut [u64], slots: usize) {
    let mut rt = runtime.blocking_lock();
    while active.len() < slots {
        let Some(job) = waiting.pop_front() else { break };
        if job.cancel.load(Ordering::Relaxed) {
            let _ = job.events.send(Event::Done(Err("cancelled".into())));
            continue;
        }
        let busy = slots_of(active);
        let slot = place(&mut rt, &job.tokens, &busy, used);
        let r = fresh(&rt, slot, job, 0, 0.0);
        active.push(r);
    }
    let Some(i) = active.iter().position(|r| r.generated == 0 && is_short(&r.job)).or((!active.is_empty()).then_some(0))
    else { return };
    let r = active.remove(i);
    if r.job.cancel.load(Ordering::Relaxed) {
        finish(&rt, r, StopReason::Cancelled);
        return;
    }
    let turn = (!active.is_empty() || !waiting.is_empty()).then_some(TURN_DECODE);
    let r = if turn.is_some() && r.generated == 0 {
        match prefill_part(&mut rt, r) {
            Some((r, true)) => {
                active.push(r);
                return;
            }
            Some((r, false)) => r,
            None => return,
        }
    } else {
        r
    };
    if let Some(r) = solo(&mut rt, r, rx, waiting, turn) {
        active.push(r);
    }
}

/// About how long a turn prefills a request's prompt while others wait on
/// it: a long prompt prefilled whole held every other stream for as long as
/// it took (minutes, with the n-gram table read from disk). The part's size
/// follows the speed of the one before; a bigger part ingests faster.
const TURN_PREFILL: std::time::Duration = std::time::Duration::from_millis(500);

/// Prompt tokens in a request's first part, before its speed is known.
const FIRST_PART: usize = 512;

/// Prefills the next part of a waiting request's prompt when the rest would
/// hold the others up, keeping its last part for solo's generate. Returns
/// whether it prefilled a part (false: the rest fits one turn, or the prompt
/// has images), None when that failed (the requester is told).
fn prefill_part(rt: &mut Runtime, mut r: Running) -> Option<(Running, bool)> {
    let n = r.job.tokens.len();
    let most = rt.max_batch().max(256);
    let step = match r.prefill_rate {
        Some(rate) => ((rate * TURN_PREFILL.as_secs_f64()) as usize / 256 * 256).clamp(256, most),
        None => FIRST_PART.min(most),
    };
    if r.job.tokens.iter().any(|&t| airun_core::runtime::is_image_token(t)) {
        return Some((r, false));
    }
    let from = if r.prefilled > 0 {
        r.prefilled
    } else {
        // What the slot already holds is not prefilled again.
        if rt.switch_slot(r.slot).is_err() {
            return Some((r, false));
        }
        rt.reusable_prefix(&r.job.tokens)
    };
    if n <= from + step + 1 {
        return Some((r, false));
    }
    let end = from + step;
    if r.prefilled == 0 {
        let total = n;
        if let Some(mut inner) = r.job.progress.take() {
            r.job.progress = Some(Box::new(move |mut p: airun_core::runtime::PrefillProgress| {
                p.total = total;
                inner(p)
            }));
        }
    }
    let start = Instant::now();
    rt.set_prefill_hook(r.job.progress.take());
    let begun = rt.slot_begin(r.slot, &r.job.tokens[..end]);
    r.job.progress = rt.take_prefill_hook();
    match begun {
        Ok((_, cached)) => {
            if r.prefilled == 0 {
                r.cached = cached;
            }
            r.prefilled = end;
            r.prefill_rate = Some((end - from) as f64 / start.elapsed().as_secs_f64().max(1e-3));
            r.prefill_ms += start.elapsed().as_secs_f64() * 1000.0;
            Some((r, true))
        }
        Err(e) => {
            fail(rt, r, &e.to_string());
            None
        }
    }
}

/// Ends `r` with the error of a pass through its slot, whose caches are not to
/// be trusted after it.
fn fail(rt: &mut Runtime, r: Running, why: &str) {
    rt.forget_slot(r.slot);
    let _ = r.job.events.send(Event::Done(Err(why.to_string())));
}

/// Runs `r` alone through Runtime::generate on its slot: from its prompt if
/// it has no token yet, else from the slot's history and the token it handed
/// out last. Returns it, paused, when another job arrives (now in `waiting`)
/// or after `turn` tokens; None once it has finished.
fn solo(rt: &mut Runtime, mut r: Running, rx: &Receiver<Job>,
        waiting: &mut std::collections::VecDeque<Job>, turn: Option<std::time::Duration>) -> Option<Running> {
    let begun = r.generated == 0;
    if let Err(e) = rt.switch_slot(r.slot) {
        let _ = r.job.events.send(Event::Done(Err(e.to_string())));
        return None;
    }
    let prompt = if begun {
        r.job.tokens.clone()
    } else {
        let mut p = rt.slot_history(r.slot).to_vec();
        p.push(r.next);
        p
    };
    if begun {
        rt.set_prefill_hook(r.job.progress.take());
    }
    // A head that missed part of what the slot holds (another slot ran, or
    // this one decoded in batched steps) would make generate prefill the whole
    // prompt again: go on without drafts rather than redo a conversation,
    // unless what it would redo is short.
    let draft = rt.draft();
    if draft > 0 {
        if let Err(e) = rt.catch_up_heads(&[r.slot]) {
            fail(rt, r, &e.to_string());
            return None;
        }
    }
    if draft > 0 && !rt.spec_keeps_prefix(&prompt) && rt.reusable_prefix(&prompt) > REDO_FOR_DRAFTS {
        rt.set_draft(0);
    }
    let left = r.job.max_tokens.saturating_sub(r.generated);
    let (mut paused, mut gone) = (false, false);
    let turn_start = Instant::now();
    let result = {
        let Running { job, history, generated, last, next, decoder, .. } = &mut r;
        let Job { sampler, events, cancel, max_tokens, .. } = job;
        let max_tokens = *max_tokens;
        let mut on_token = |tok: u32, text: &str| -> bool {
            *generated += 1;
            history.push(tok);
            *last = tok;
            *next = tok;
            if events.send(Event::Token(tok, text.to_string())).is_err() || cancel.load(Ordering::Relaxed) {
                gone = true;
                return false;
            }
            if *generated < max_tokens {
                while let Ok(j) = rx.try_recv() {
                    waiting.push_back(j);
                    paused = true;
                }
                if turn.is_some_and(|t| turn_start.elapsed() >= t) {
                    paused = true;
                }
            }
            !paused
        };
        rt.generate_with(&prompt, left, sampler, decoder, false, &mut on_token)
    };
    rt.set_draft(draft);
    rt.set_prefill_hook(None);
    let stats = match result {
        Ok(s) => s,
        Err(e) => {
            let _ = r.job.events.send(Event::Done(Err(e.to_string())));
            return None;
        }
    };
    if begun {
        if r.prefilled == 0 {
            r.cached = stats.cached_tokens;
        }
        r.prefill_ms += stats.prefill_ms;
        r.decode_start = Instant::now() - std::time::Duration::from_secs_f64(stats.decode_ms / 1000.0);
    }
    r.drafted += stats.drafted;
    r.accepted += stats.accepted;
    if gone {
        finish(rt, r, StopReason::Cancelled);
        return None;
    }
    if paused && stats.stop == StopReason::Cancelled {
        if rt.slot_history(r.slot).len() >= rt.ctx() {
            finish(rt, r, StopReason::ContextFull);
            return None;
        }
        return Some(r);
    }
    finish(rt, r, stats.stop);
    None
}

/// Moves each running request whose slot keeps KV caches in RAM into a free
/// slot with fewer of them (Runtime::swap_slots; the free slot's cached
/// conversation goes the other way). A request lands in such a slot when the
/// better ones are busy, and kept reading its cache over PCIe after they
/// freed up: a 17k-token Qwen4 conversation went on at 13 tok/s, alone.
/// `busy` are slots held by requests not in `running`.
fn promote(rt: &mut Runtime, running: &mut [Running], busy: &[usize], used: &mut [u64]) {
    for i in 0..running.len() {
        let taken: Vec<usize> = running.iter().map(|r| r.slot).chain(busy.iter().copied()).collect();
        running[i].slot = move_up(rt, running[i].slot, &taken, used);
    }
}

/// Slot `from`'s conversation moved into the free slot (not in `taken`) with
/// the fewest KV caches in RAM, if it has fewer than `from`; returns where it
/// is now. The free slot's own conversation goes to `from`, cache and all.
fn move_up(rt: &mut Runtime, from: usize, taken: &[usize], used: &mut [u64]) -> usize {
    let in_ram = |rt: &Runtime, s: usize| rt.model.placement.kv_ram_layers_of_slot(s);
    let mine = in_ram(rt, from);
    if mine == 0 {
        return from;
    }
    let Some(to) = (0..used.len()).filter(|&s| s != from && !taken.contains(&s) && in_ram(rt, s) < mine)
        .min_by_key(|&s| (in_ram(rt, s), used[s])) else { return from };
    if let Err(e) = rt.swap_slots(to, from) {
        eprintln!("warning: could not move a conversation from slot {from} to slot {to} ({e}); it stays");
        return from;
    }
    used.swap(to, from);
    to
}

/// [`pick_slot`]'s choice, moved into a better free slot: the prompt keeps
/// what that slot held for it, and a new chat no longer takes a slot with
/// KV in RAM (one of 10 caches there: 62 -> 54 tok/s on Qwen4-35B-A3B) to
/// spare another conversation's cache in slot 0 -- that cache moves instead.
fn place(rt: &mut Runtime, tokens: &[u32], busy: &[usize], used: &mut [u64]) -> usize {
    let slot = pick_slot(rt, tokens, busy, used);
    move_up(rt, slot, busy, used)
}

/// The slots these requests hold.
fn slots_of(running: &[Running]) -> Vec<usize> {
    running.iter().map(|r| r.slot).collect()
}

/// Prefills the rest of a request's prompt into its slot (what prefill_part
/// already put there is reused) and emits its first token.
fn begin(rt: &mut Runtime, mut r: Running) -> Result<Option<Running>, (Job, String)> {
    let start = Instant::now();
    rt.set_prefill_hook(r.job.progress.take());
    let begun = rt.slot_begin(r.slot, &r.job.tokens);
    rt.set_prefill_hook(None);
    let (mut logits, cached) = match begun {
        Ok(v) => v,
        Err(e) => return Err((r.job, e.to_string())),
    };
    if r.prefilled == 0 {
        r.cached = cached;
    }
    r.prefill_ms += start.elapsed().as_secs_f64() * 1000.0;
    r.decode_start = Instant::now();
    let slot = r.slot;
    let tok = r.job.sampler.sample(&mut logits, &r.history);
    let full = rt.slot_history(slot).len() >= rt.ctx();
    Ok(match emit(rt, &mut r, tok, full) {
        Some(stop) => {
            finish(rt, r, stop);
            None
        }
        None => Some(r),
    })
}

/// Hands `tok` to the requester; Some(reason) when the generation ends here.
fn emit(rt: &Runtime, r: &mut Running, tok: u32, ctx_full: bool) -> Option<StopReason> {
    if r.generated >= r.job.max_tokens {
        return Some(StopReason::MaxTokens);
    }
    if rt.tokenizer.is_eog(tok) {
        return Some(StopReason::EndOfGeneration);
    }
    if r.job.cancel.load(Ordering::Relaxed) {
        return Some(StopReason::Cancelled);
    }
    let text = r.decoder.push(&rt.tokenizer, tok);
    r.generated += 1;
    r.history.push(tok);
    r.last = tok;
    r.next = tok;
    if r.job.events.send(Event::Token(tok, text)).is_err() {
        return Some(StopReason::Cancelled);
    }
    if r.job.cancel.load(Ordering::Relaxed) {
        return Some(StopReason::Cancelled);
    }
    if r.generated >= r.job.max_tokens {
        return Some(StopReason::MaxTokens);
    }
    if ctx_full {
        return Some(StopReason::ContextFull);
    }
    None
}

fn finish(_rt: &Runtime, mut r: Running, stop: StopReason) {
    let tail = r.decoder.flush();
    if !tail.is_empty() {
        let _ = r.job.events.send(Event::Token(r.last, tail));
    }
    let stats = GenerationStats {
        prompt_tokens: r.job.tokens.len(),
        cached_tokens: r.cached,
        generated_tokens: r.generated,
        prefill_ms: r.prefill_ms,
        decode_ms: r.decode_start.elapsed().as_secs_f64() * 1000.0,
        stop,
        drafted: r.drafted,
        accepted: r.accepted,
    };
    let _ = r.job.events.send(Event::Done(Ok(stats)));
}
