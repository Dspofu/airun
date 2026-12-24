//! Experts made ready on the CPU before a request asks for them.
//!
//! A decode step asks the CPU for a few experts a layer (moe_cpu.rs) and leaves
//! it idle for most of the layer. What a request then waits for is the RAM, and
//! for the types with a codebook the looking up of every weight. Both can be
//! had before: moe_cpu.rs guesses which experts the next layer takes, and in
//! that idle time the pool's threads read them, and look the weights up, each
//! thread a part of every expert that fits its own caches. When the request
//! comes each multiplies the part it holds, and what was not guessed is read
//! from RAM as ever.
//!
//! The results are the same to the bit whatever was ready: a looked-up weight
//! is the same integer, and all sums are taken in the same order.

use std::cell::UnsafeCell;

use super::*;

/// An expert's gate, up and down.
pub type Expert<'a> = (&'a [u8], &'a [u8], &'a [u8]);

/// Rows of gate and of up in a chunk.
const GU: usize = 16;

/// A router's matrix as int8 with a scale a row: good enough to guess by.
pub struct Router {
    /// `n` rows of `k` codes, each 128 up, in the order of [`Group::q`].
    codes: Vec<Line>,
    scale: Vec<f32>,
    k: usize,
}

impl Router {
    /// From rows of `k` floats; None where no kernel takes them.
    pub fn new(w: &[f32], k: usize) -> Option<Self> {
        if !has_vnni() || k == 0 || k % 256 != 0 || w.is_empty() || w.len() % k != 0 {
            return None;
        }
        let mut codes = vec![Line([0.0; 16]); w.len() / 64];
        // SAFETY: the lines are plain memory, one byte a weight.
        let out = unsafe { std::slice::from_raw_parts_mut(codes.as_mut_ptr() as *mut u8, w.len()) };
        let mut scale = Vec::with_capacity(w.len() / k);
        for (row, out) in w.chunks_exact(k).zip(out.chunks_exact_mut(k)) {
            let s = row.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            let up = if s > 0.0 { 1.0 / s } else { 0.0 };
            for (i, v) in row.iter().enumerate() {
                let (group, block, at) = (i / 256, i % 256 / 32, i % 32);
                out[group * 256 + at / 4 * 32 + block * 4 + at % 4] = ((v * up).round() as i32 + 128) as u8;
            }
            scale.push(s);
        }
        Some(Self { codes, scale, k })
    }

    pub fn experts(&self) -> usize {
        self.scale.len()
    }

    /// Rows `a..b`: their codes, their scales and the bytes of each.
    pub(super) fn rows(&self, a: usize, b: usize) -> (*const u8, &[f32], usize) {
        ((self.codes.as_ptr() as *const u8).wrapping_add(a * self.k), &self.scale[a..b], self.k)
    }
}

/// The types of an expert's gate and up, and of its down.
pub type Types = (GgmlType, GgmlType);

/// The experts made ready, and how the threads share an expert out.
pub struct Ahead {
    /// An expert's shape: `ff` rows of `k` in gate and up, `k` of `ff` in down.
    k: usize,
    ff: usize,
    /// How many experts it can hold.
    cap: usize,
    /// Bytes of a gate or up row looked up.
    coded: usize,
    codes: Vec<Line>,
    /// Of the experts held.
    types: Option<Types>,
    /// The experts held, by the address of their gate; and how many of its
    /// gate/up chunks each thread has ready. It goes through its part of one
    /// expert after the other.
    held: Vec<usize>,
    made: Vec<Apart<AtomicUsize>>,
    /// What each thread gets done, against the others.
    speed: Vec<f32>,
    /// Thread v's part of an expert: gate/up chunks `chunk_cut[v]..[v + 1]` and
    /// down rows `down_cut[v]..[v + 1]`.
    chunk_cut: Vec<usize>,
    down_cut: Vec<usize>,
    // Kept between calls.
    x: Vec<Group>,
    h: Vec<Line>,
    hq: Vec<Group>,
    scores: Vec<f32>,
    /// A request's gate/up chunks: each thread's own, then those nobody holds.
    list: Vec<Todo>,
    next: Vec<Apart<AtomicUsize>>,
    did: Vec<Apart<AtomicUsize>>,
}

/// Gate/up chunk `chunk` of the request's expert `u`; `held`: its place in
/// [`Ahead::held`], or NONE.
#[derive(Clone, Copy)]
struct Todo {
    u: u16,
    chunk: u16,
    held: u16,
}

const NONE: u16 = u16::MAX;

/// What is written by one thread and then read by the others, once an atomic
/// says so.
struct Once<T>(UnsafeCell<T>);
// SAFETY: see the uses: one thread writes before the flag, the others read after.
unsafe impl<T: Send> Sync for Once<T> {}

impl Ahead {
    /// For up to `cap` experts of `ff` x `k`.
    pub fn new(k: usize, ff: usize, cap: usize) -> Self {
        // Where nothing is looked up the experts are used where they are.
        let coded = if has_vnni() && k % 256 == 0 { coded_bytes(k) } else { 0 };
        let threads = pool().threads();
        let words = |n: usize| (0..n).map(|_| Apart(AtomicUsize::new(0))).collect();
        let mut it = Self {
            k,
            ff,
            cap,
            coded,
            codes: vec![Line([0.0; 16]); cap * 2 * ff * coded / 64],
            types: None,
            held: Vec::with_capacity(cap),
            made: words(threads),
            speed: vec![1.0; threads],
            chunk_cut: Vec::new(),
            down_cut: Vec::new(),
            x: Vec::new(),
            h: Vec::new(),
            hq: Vec::new(),
            scores: Vec::new(),
            list: Vec::new(),
            next: words(2 * threads + 1),
            did: words(threads),
        };
        it.cut();
        it
    }

    /// The kernels for experts of these types, and whether their gate and up are
    /// looked up; None where there are none.
    fn kernels(&self, types: Types) -> Option<(Rows, Rows, bool)> {
        let (gate, down) = (Rows::new(types.0, self.k, has_vnni())?, Rows::new(types.1, self.ff, has_vnni())?);
        Some((gate, down, self.coded > 0 && gate.kernel == Kernel::Vnni && looks_up(types.0)))
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// How many experts are ready, the threads' parts added up, and how many
    /// were to be.
    pub fn ready(&self) -> (f64, usize) {
        let chunks: usize = self.made.iter().map(|m| m.0.load(Ordering::Relaxed)).sum();
        (chunks as f64 / self.ff.div_ceil(GU) as f64, self.held.len())
    }

    /// Shares the chunks and rows out by the threads' speeds.
    fn cut(&mut self) {
        let (k, ff) = (self.k, self.ff);
        let sum: f32 = self.speed.iter().sum();
        let share = |total: usize| -> Vec<usize> {
            let mut to = 0.0;
            std::iter::once(0).chain(self.speed.iter().map(|s| {
                to += s;
                ((to / sum * total as f32).round() as usize).min(total)
            })).collect()
        };
        let mut chunks = share(ff.div_ceil(GU));
        let mut downs: Vec<usize> = share(k.div_ceil(DN)).into_iter().map(|c| (c * DN).min(k)).collect();
        // Rounding must not leave the last ones to nobody.
        *chunks.last_mut().expect("a thread or more") = ff.div_ceil(GU);
        *downs.last_mut().expect("a thread or more") = k;
        (self.chunk_cut, self.down_cut) = (chunks, downs);
    }

    /// Where row `r` of matrix `m` (0 gate, 1 up) of held expert `f` is.
    fn code_at(&self, f: usize, m: usize, r: usize) -> *mut u8 {
        (self.codes.as_ptr() as *mut u8).wrapping_add(((2 * f + m) * self.ff + r) * self.coded)
    }

    /// Scores the experts of the layer `router` is of for the `n_tok` rows of
    /// `x`, lets `choose` name the ones to have ready from those scores
    /// (`[token][expert]`), the likeliest first, and makes them so until `stop`.
    /// They are of `types`; the ones made ready before are gone.
    pub fn prepare<'a>(&mut self, types: Types, router: &Router, x: &[f32], n_tok: usize,
                       stop: &(dyn Fn() -> bool + Sync), choose: &mut (dyn FnMut(&[f32]) -> Vec<Expert<'a>> + Send)) {
        self.held.clear();
        self.types = Some(types);
        let k = self.k;
        let Some(kernels) = self.kernels(types) else { return };
        if router.k != k || x.len() < n_tok * k || n_tok == 0 {
            return;
        }
        let gx = k / 256;
        grow(&mut self.x, n_tok * gx, ZERO_GROUP);
        let n = router.experts();
        self.scores.clear();
        self.scores.resize(n_tok * n, 0.0);
        self.made.iter().for_each(|m| m.0.store(0, Ordering::Relaxed));
        let (xp, sp) = (Ptr(self.x.as_mut_ptr()), Ptr(self.scores.as_mut_ptr()));
        let (xp, sp) = (&xp, &sp);
        let (x_next, x_left) = (AtomicUsize::new(0), AtomicUsize::new(n_tok));
        let runs = n.div_ceil(RUN);
        let (r_next, r_left) = (AtomicUsize::new(0), AtomicUsize::new(runs));
        let choose = Mutex::new(choose);
        let (chosen, list) = (AtomicBool::new(false), Once(UnsafeCell::new(Vec::new())));
        let list = &list;
        let this = &*self;
        pool().run_chunks(this.made.len(), &|chunks| {
            let me = chunks.thread;
            loop {
                let t = x_next.fetch_add(1, Ordering::Relaxed);
                if t >= n_tok {
                    break;
                }
                // SAFETY: token t's groups are this thread's until it counts
                // itself off; k is a multiple of 256 and the CPU has AVX-VNNI,
                // or there were no Router.
                unsafe { pack_router(&x[t * k..(t + 1) * k], xp.0.add(t * gx)) };
                x_left.fetch_sub(1, Ordering::Release);
            }
            loop {
                let c = r_next.fetch_add(1, Ordering::Relaxed);
                if c >= runs {
                    break;
                }
                while x_left.load(Ordering::Acquire) > 0 {
                    std::hint::spin_loop();
                }
                if stop() {
                    return;
                }
                let (r0, r1) = (c * RUN, ((c + 1) * RUN).min(n));
                let mut out = [[0f32; RUN]; 4];
                for t0 in (0..n_tok).step_by(4) {
                    let m = (n_tok - t0).min(4);
                    let at: [*const Group; 4] = std::array::from_fn(|i| xp.0.wrapping_add((t0 + i.min(m - 1)) * gx) as *const Group);
                    // SAFETY: rows r0..r1 of the router, and groups packed above.
                    unsafe { router_rows(router, r0, r1, &at, m, &mut out) };
                    for (i, v) in out.iter().enumerate().take(m) {
                        // SAFETY: these rows' scores are this chunk's only.
                        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), sp.0.add((t0 + i) * n + r0), r1 - r0) };
                    }
                }
                if r_left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    // SAFETY: every score is written, and nobody writes more.
                    let scores = unsafe { std::slice::from_raw_parts(sp.0 as *const f32, n_tok * n) };
                    let mut all = (choose.lock().unwrap_or_else(|e| e.into_inner()))(scores);
                    all.truncate(this.cap);
                    // SAFETY: this thread alone writes the list, before `chosen`.
                    unsafe { *list.0.get() = all };
                    chosen.store(true, Ordering::Release);
                }
            }
            while !chosen.load(Ordering::Acquire) {
                if stop() {
                    return;
                }
                std::hint::spin_loop();
            }
            // SAFETY: written before `chosen`, and only read from then on.
            let list = unsafe { &*list.0.get() };
            this.make(me, list, kernels, stop);
        });
        // SAFETY: the job is over.
        self.held.extend(unsafe { &*list.0.get() }.iter().map(|e| e.0.as_ptr() as usize));
    }

    /// Thread `me`'s part of the experts in `list`, until `stop`.
    fn make(&self, me: usize, list: &[Expert], (gate, down, look_up): (Rows, Rows, bool),
            stop: &(dyn Fn() -> bool + Sync)) {
        let mut made = 0;
        for (f, e) in list.iter().enumerate() {
            for c in self.chunk_cut[me]..self.chunk_cut[me + 1] {
                for r in c * GU..((c + 1) * GU).min(self.ff) {
                    if stop() {
                        return;
                    }
                    for (m, w) in [e.0, e.1].into_iter().enumerate() {
                        let w = gate.cut(w, r, 1);
                        if look_up {
                            // SAFETY: a row of a type that is looked up, on a
                            // CPU that can; its place is this thread's.
                            unsafe { code_row(gate.ty, w, self.k, self.code_at(f, m, r)) };
                        } else {
                            touch(w);
                        }
                    }
                }
                made += 1;
                self.made[me].0.store(made, Ordering::Release);
            }
            let rows = self.down_cut[me]..self.down_cut[me + 1];
            for part in down.cut(e.2, rows.start, rows.len()).chunks(4096) {
                if stop() {
                    return;
                }
                touch(part);
            }
        }
    }

    /// [`moe_experts_scaled`] of up to 4 tokens, with the experts made ready by
    /// the last [`Self::prepare`] if `fresh` (their bytes are as they were
    /// then). Returns how many of the gate/up chunks were ready, of how many.
    #[allow(clippy::too_many_arguments)]
    pub fn request(&mut self, types: Types, experts: &[Expert], pairs: &[(usize, usize, f32)], x: &[f32],
                   n_tok: usize, scales: Option<(&[f32], f32)>, fresh: bool, y: &mut [f32]) -> Result<(usize, usize)> {
        let (k, ff) = (self.k, self.ff);
        let Some((gr, dr, look_up)) = self.kernels(types) else {
            return Err(CoreError::Other(format!("CPU experts cannot take {}/{} at {k} x {ff}; set AIRUN_MOE_CPU=0",
                types.0, types.1)));
        };
        let fresh = fresh && self.types == Some(types);
        let bug = |what: &str| CoreError::Other(format!("a CPU expert request {what}; this is a bug"));
        if x.len() < n_tok * k || y.len() < n_tok * k {
            return Err(bug("got buffers smaller than its tokens"));
        }
        if experts.iter().any(|e| e.0.len() < ff * gr.stride || e.1.len() < ff * gr.stride || e.2.len() < k * dr.stride) {
            return Err(bug("has an expert smaller than its shape"));
        }
        let n = experts.len();
        if n >= NONE as usize || pairs.iter().any(|&(j, t, _)| j >= n || t >= n_tok) {
            return Err(bug("names an expert or a token it does not hold"));
        }
        if scales.is_some_and(|(g, _)| g.len() < n) {
            return Err(bug("has fewer gate scales than experts"));
        }
        if pairs.is_empty() {
            y[..n_tok * k].fill(0.0);
            return Ok((0, 0));
        }
        flush_denormals();
        // The pairs grouped by expert, tokens in order within one.
        let mut order: Vec<usize> = (0..pairs.len()).collect();
        order.sort_by_key(|&i| pairs[i].0);
        let mut starts = vec![0usize; n + 1];
        for &(j, _, _) in pairs {
            starts[j + 1] += 1;
        }
        for j in 0..n {
            starts[j + 1] += starts[j];
        }
        let used: Vec<usize> = (0..n).filter(|&j| starts[j + 1] > starts[j]).collect();
        let (nu, np) = (used.len(), pairs.len());
        let mut has_pair = vec![false; n_tok];
        pairs.iter().for_each(|p| has_pair[p.1] = true);
        let toks: Vec<usize> = (0..n_tok).filter(|&t| has_pair[t]).collect();
        let _stats = Stats::start(nu * (2 * ff * gr.stride + k * dr.stride));

        let (gx, gh, hs) = (gr.groups(), dr.groups(), ff.div_ceil(16) * 16);
        grow(&mut self.x, n_tok * gx, ZERO_GROUP);
        grow(&mut self.h, np * hs / 16, Line([0.0; 16]));
        grow(&mut self.hq, np * gh, ZERO_GROUP);

        // Who starts with which gate/up chunks.
        let per = ff.div_ceil(GU);
        let threads = self.made.len();
        let held: Vec<u16> = used.iter().map(|&j| {
            let gate = experts[j].0.as_ptr() as usize;
            if fresh { self.held.iter().position(|&h| h == gate).map_or(NONE, |f| f as u16) } else { NONE }
        }).collect();
        let mut list = std::mem::take(&mut self.list);
        list.clear();
        let mut from = vec![0usize; threads + 2];
        for v in 0..threads {
            let (a, b) = (self.chunk_cut[v], self.chunk_cut[v + 1]);
            let made = self.made[v].0.load(Ordering::Acquire);
            for (u, &f) in held.iter().enumerate().filter(|&(_, &f)| f != NONE) {
                let ready = made.saturating_sub(f as usize * (b - a)).min(b - a);
                list.extend((a..a + ready).map(|c| Todo { u: u as u16, chunk: c as u16, held: f }));
            }
            from[v + 1] = list.len();
        }
        let ready_chunks = list.len();
        for (u, &f) in held.iter().enumerate() {
            for v in 0..threads {
                let (a, b) = (self.chunk_cut[v], self.chunk_cut[v + 1]);
                let ready = if f == NONE { 0 } else {
                    self.made[v].0.load(Ordering::Relaxed).saturating_sub(f as usize * (b - a)).min(b - a)
                };
                list.extend((a + ready..b).map(|c| Todo { u: u as u16, chunk: c as u16, held: NONE }));
            }
        }
        from[threads + 1] = list.len();
        self.next.iter().for_each(|w| w.0.store(0, Ordering::Relaxed));

        let x_next = AtomicUsize::new(0);
        let x_left = AtomicUsize::new(toks.len());
        let left: Vec<AtomicUsize> = (0..nu).map(|_| AtomicUsize::new(per)).collect();
        let ready: Vec<AtomicBool> = (0..nu).map(|_| AtomicBool::new(false)).collect();
        let (xp, hp, hqp, yp) = (Ptr(self.x.as_mut_ptr()), Ptr(self.h.as_mut_ptr() as *mut f32),
            Ptr(self.hq.as_mut_ptr()), Ptr(y.as_mut_ptr()));
        let (xp, hp, hqp, yp) = (&xp, &hp, &hqp, &yp);
        let this = &*self;
        let (list_ref, from) = (&list, &from);

        // A chunk of gate and up rows; the thread that finishes an expert's
        // last one quantizes its h.
        let gate_up = |todo: Todo, ahead: Option<Todo>| {
            let (u, r0) = (todo.u as usize, todo.chunk as usize * GU);
            let rn = GU.min(ff - r0);
            let j = used[u];
            let e = &experts[j];
            let (p0, p1) = (starts[j], starts[j + 1]);
            while x_left.load(Ordering::Acquire) > 0 {
                std::hint::spin_loop();
            }
            let (sg, su) = scales.map_or((1.0, 1.0), |(g, u)| (g[j], u));
            let (mut g, mut v) = ([[0f32; RUN]; 4], [[0f32; RUN]; 4]);
            let mut p = p0;
            while p < p1 {
                let m = (p1 - p).min(4);
                let at: [*const Group; 4] = std::array::from_fn(|i| {
                    xp.0.wrapping_add(pairs[order[p + i.min(m - 1)]].1 * gx) as *const Group
                });
                if todo.held != NONE && look_up {
                    // SAFETY: rows this chunk's thread looked up, in place.
                    unsafe {
                        coded_rows(gr.ty, this.code_at(todo.held as usize, 0, r0), rn, k, &at, m, &mut g);
                        coded_rows(gr.ty, this.code_at(todo.held as usize, 1, r0), rn, k, &at, m, &mut v);
                    }
                } else {
                    let next = |i: usize| ahead.filter(|_| p == p0).map_or(&[][..], |a| {
                        let e = &experts[used[a.u as usize]];
                        let r = a.chunk as usize * GU;
                        gr.cut(if i == 0 { e.0 } else { e.1 }, r, GU.min(ff - r))
                    });
                    gr.mul(gr.cut(e.0, r0, rn), next(0), &at, m, &mut g);
                    gr.mul(gr.cut(e.1, r0, rn), next(1), &at, m, &mut v);
                }
                for i in 0..m {
                    for r in 0..rn {
                        let (a, b) = (g[i][r] * sg, v[i][r] * su);
                        // SAFETY: (pair, r) belongs to this chunk only.
                        unsafe { *hp.0.add((p + i) * hs + r0 + r) = a / (1.0 + (-a).exp()) * b };
                    }
                }
                p += m;
            }
            if left[u].fetch_sub(1, Ordering::AcqRel) == 1 {
                for p in p0..p1 {
                    // SAFETY: every chunk of the expert has written its rows,
                    // and only this thread touches its groups until `ready`.
                    let (h, q) = unsafe {
                        (std::slice::from_raw_parts(hp.0.add(p * hs) as *const f32, ff),
                         std::slice::from_raw_parts_mut(hqp.0.add(p * gh), gh))
                    };
                    dr.pack(h, q);
                }
                ready[u].store(true, Ordering::Release);
            }
        };
        // `rn` output rows from `r0` on, through every expert as it gets ready;
        // the sums in the experts' order all the same.
        let dn = (28 << 10) / (nu * dr.stride);
        let dn = dn.clamp(8, DN) / 8 * 8;
        let down_rows = |r0: usize, rn: usize, part: &mut Vec<f32>| {
            part.clear();
            part.resize(np * RUN, 0.0);
            let mut todo: Vec<usize> = (0..nu).collect();
            let mut v = [[0f32; RUN]; 4];
            let mut fetched = 0;
            while !todo.is_empty() {
                let before = todo.len();
                todo.retain(|&u| {
                    if !ready[u].load(Ordering::Acquire) {
                        return true;
                    }
                    let j = used[u];
                    let (mut p, p1) = (starts[j], starts[j + 1]);
                    while p < p1 {
                        let m = (p1 - p).min(4);
                        let at: [*const Group; 4] =
                            std::array::from_fn(|i| hqp.0.wrapping_add((p + i.min(m - 1)) * gh) as *const Group);
                        dr.mul(dr.cut(experts[j].2, r0, rn), &[], &at, m, &mut v);
                        for i in 0..m {
                            part[(p + i) * RUN..][..RUN].copy_from_slice(&v[i]);
                        }
                        p += m;
                    }
                    false
                });
                if todo.len() == before {
                    // Nothing to multiply yet: the next one's rows, meanwhile.
                    if fetched < rn {
                        fetch(dr.cut(experts[used[todo[0]]].2, r0 + fetched, 1), 0, dr.stride);
                        fetched += 1;
                    } else {
                        std::hint::spin_loop();
                    }
                }
            }
            let mut sum = vec![0f32; n_tok * RUN];
            for (p, &i) in order.iter().enumerate() {
                let (_, t, w) = pairs[i];
                for (o, a) in sum[t * RUN..][..rn].iter_mut().zip(&part[p * RUN..]) {
                    *o += w * a;
                }
            }
            for t in 0..n_tok {
                // SAFETY: these rows of every token are this chunk's only.
                unsafe { std::ptr::copy_nonoverlapping(sum.as_ptr().add(t * RUN), yp.0.add(t * k + r0), rn) };
            }
        };
        pool().run_chunks(threads, &|chunks| {
            let me = chunks.thread;
            loop {
                let c = x_next.fetch_add(1, Ordering::Relaxed);
                let Some(&t) = toks.get(c) else { break };
                // SAFETY: token t's groups are this thread's until it counts
                // itself off.
                gr.pack(&x[t * k..(t + 1) * k], unsafe { std::slice::from_raw_parts_mut(xp.0.add(t * gx), gx) });
                x_left.fetch_sub(1, Ordering::Release);
            }
            let mut did = 0;
            // The next chunk of part `v`, unless it is among the last `rest`.
            let take = |v: usize, rest: usize| -> Option<Todo> {
                let len = from[v + 1] - from[v];
                let next = &this.next[v].0;
                if next.load(Ordering::Relaxed) + rest >= len {
                    return None;
                }
                Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&i| i < len).map(|i| list_ref[from[v] + i])
            };
            while let Some(t) = take(me, 0) {
                gate_up(t, None);
                did += 1;
            }
            let mut chunk = take(threads, 0);
            while let Some(t) = chunk {
                let next = take(threads, threads);
                gate_up(t, next);
                did += PLAIN;
                chunk = next.or_else(|| take(threads, 0));
            }
            for o in 1..threads {
                while let Some(t) = take((me + o) % threads, 0) {
                    gate_up(t, None);
                    did += 1;
                }
            }
            this.did[me].0.store(did, Ordering::Relaxed);
            OUT.with(|part| {
                let part = &mut *part.borrow_mut();
                for o in 0..threads {
                    let v = (me + o) % threads;
                    let (a, b) = (this.down_cut[v], this.down_cut[v + 1]);
                    let next = &this.next[threads + 1 + v].0;
                    while next.load(Ordering::Relaxed) * dn < b - a {
                        let r0 = a + next.fetch_add(1, Ordering::Relaxed) * dn;
                        if r0 < b {
                            down_rows(r0, dn.min(b - r0), part);
                        }
                    }
                }
            });
        });
        let total = list.len();
        self.list = list;
        self.learn();
        Ok((ready_chunks, total))
    }

    /// Moves the threads' shares towards what each did of the last request.
    fn learn(&mut self) {
        let did: Vec<f32> = self.did.iter().map(|d| d.0.swap(0, Ordering::Relaxed) as f32).collect();
        let sum: f32 = did.iter().sum();
        if sum <= 0.0 {
            return;
        }
        // A small request says little about who is fast.
        let by = 0.125 * (sum / (8 * did.len()) as f32).min(1.0);
        for (s, d) in self.speed.iter_mut().zip(&did) {
            *s = (*s + by * (d / sum * did.len() as f32 - *s)).max(0.1);
        }
        self.cut();
    }
}

/// Down rows in the pieces an expert's are shared out by.
const DN: usize = RUN;

/// What a chunk of rows that have to be looked up is worth against one of
/// those that have been.
const PLAIN: usize = 3;

/// Reads `w` into this core's caches.
fn touch(w: &[u8]) {
    let sum = w.iter().step_by(64).fold(0u8, |s, b| s.wrapping_add(*b));
    std::hint::black_box(sum);
}

#[cfg(target_arch = "x86_64")]
use super::vnni::{code_row, coded_bytes, coded_rows, looks_up, pack_router, router_rows};

/// Without AVX-VNNI nothing is looked up ahead and there is no [`Router`].
#[cfg(not(target_arch = "x86_64"))]
mod none {
    use super::*;

    pub const fn coded_bytes(_: usize) -> usize {
        0
    }
    pub fn looks_up(_: GgmlType) -> bool {
        false
    }
    pub unsafe fn code_row(_: GgmlType, _: &[u8], _: usize, _: *mut u8) {}
    pub unsafe fn coded_rows(_: GgmlType, _: *const u8, _: usize, _: usize, _: &[*const Group; 4], _: usize,
                             _: &mut [[f32; RUN]; 4]) {}
    pub unsafe fn pack_router(_: &[f32], _: *mut Group) {}
    pub unsafe fn router_rows(_: &Router, _: usize, _: usize, _: &[*const Group; 4], _: usize, _: &mut [[f32; RUN]; 4]) {}
}
#[cfg(not(target_arch = "x86_64"))]
use none::*;

#[cfg(test)]
mod tests {
    use super::*;

    const K: usize = 1280;
    const FF: usize = 320;
    const TOKENS: usize = 4;

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn floats(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0).collect()
        }

        /// Rows of `ty` of random bits, with scales that are numbers.
        fn matrix(&mut self, ty: GgmlType, rows: usize, k: usize) -> Vec<u8> {
            let l = ty.layout().unwrap();
            let mut w = vec![0u8; rows * k / l.elements as usize * l.bytes as usize];
            w.iter_mut().for_each(|b| *b = self.next() as u8);
            for b in w.chunks_exact_mut(l.bytes as usize) {
                let d = half::f16::from_f32(0.001 + f32::from(b[2]) / 50000.0).to_bits().to_le_bytes();
                match ty {
                    // The scale and the minimums' one at the block's end.
                    GgmlType::Q4_K => { b[..2].copy_from_slice(&d); b[2..4].copy_from_slice(&d) }
                    _ => b[..2].copy_from_slice(&d),
                }
            }
            w
        }
    }

    /// Whatever of the experts was ready, a request's sums are the plain ones
    /// to the bit: all of it, a part some threads were stopped in, nothing.
    #[test]
    fn ready_or_not_the_sums_are_the_same() {
        let mut rnd = Random(0x9e37_79b9_7f4a_7c15);
        for types in [(GgmlType::IQ2_S, GgmlType::IQ4_NL), (GgmlType::IQ3_XXS, GgmlType::Q2_0),
                      (GgmlType::IQ3_S, GgmlType::IQ4_NL), (GgmlType::IQ4_XS, GgmlType::IQ4_NL),
                      (GgmlType::Q4_K, GgmlType::Q4_K), (GgmlType::Q2_0, GgmlType::IQ4_NL)] {
            if !moe_expert_type(types.0) || !moe_expert_type(types.1) {
                continue;
            }
            // K-quants come in rows of whole 256s.
            let ff = if types.1 == GgmlType::Q4_K { 256 } else { FF };
            let own: Vec<[Vec<u8>; 3]> = (0..9).map(|_| {
                [rnd.matrix(types.0, ff, K), rnd.matrix(types.0, ff, K), rnd.matrix(types.1, K, ff)]
            }).collect();
            let experts: Vec<Expert> = own.iter().map(|e| (&e[0][..], &e[1][..], &e[2][..])).collect();
            let router = Router::new(&rnd.floats(64 * K), K);
            let mut ahead = Ahead::new(K, ff, 5);
            for round in 0..60 {
                let n_tok = 1 + round % TOKENS;
                let x = rnd.floats(n_tok * K);
                // Every so often one with a single expert, or tokens without any.
                let n = if round % 7 == 0 { 1 } else { 9 };
                let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
                for t in 0..n_tok {
                    for j in 0..n {
                        if rnd.next() % 3 != 0 || n == 1 {
                            pairs.push((j, t, (rnd.next() % 1000) as f32 / 1000.0));
                        }
                    }
                }
                let gates = rnd.floats(n);
                let scales = (round % 5 == 0).then_some((&gates[..], 0.7));
                let mut want = vec![0f32; n_tok * K];
                moe_experts_scaled(types.0, types.1, &experts[..n], &pairs, &x, n_tok, K, ff, scales, &mut want).unwrap();
                let left = AtomicUsize::new([0, 50, 400, 1500, usize::MAX][round % 5]);
                let stop = || left.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |l| l.checked_sub(1)).is_err();
                if let Some(router) = &router {
                    ahead.prepare(types, router, &x, n_tok, &stop, &mut |s| {
                        assert_eq!(s.len(), n_tok * 64);
                        [3, 0, 8, 5, 1, 2].map(|j: usize| experts[j]).to_vec()
                    });
                }
                for fresh in [true, false, true] {
                    let mut got = vec![0f32; n_tok * K];
                    let (ready, all) = ahead.request(types, &experts[..n], &pairs, &x, n_tok, scales, fresh, &mut got)
                        .unwrap();
                    assert!(ready <= all && (fresh || ready == 0));
                    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{types:?}, round {round}, {ready} of {all} chunks ready");
                    // The shares move after each request, which what is ready
                    // went by: it is used once.
                    ahead.held.clear();
                }
            }
        }
    }

    #[test]
    fn a_router_scores_as_its_floats_do() {
        let mut rnd = Random(0x1234_5678_9abc_def1);
        let (w, x) = (rnd.floats(70 * K), rnd.floats(3 * K));
        let Some(router) = Router::new(&w, K) else { return };
        let mut ahead = Ahead::new(K, FF, 1);
        let mut scores = Vec::new();
        ahead.prepare((GgmlType::IQ4_NL, GgmlType::IQ4_NL), &router, &x, 3, &|| false, &mut |s| {
            scores = s.to_vec();
            Vec::new()
        });
        assert_eq!(scores.len(), 3 * 70);
        for (t, x) in x.chunks_exact(K).enumerate() {
            for (e, w) in w.chunks_exact(K).enumerate() {
                let want: f32 = w.iter().zip(x).map(|(a, b)| a * b).sum();
                // Rows of ~20 in length each: 1% of their product.
                assert!((scores[t * 70 + e] - want).abs() < 4.0, "token {t}, expert {e}: {} for {want}", scores[t * 70 + e]);
            }
        }
    }
}
