//! Loading model weights onto the GPUs described by a [`Placement`].
//!
//! Quantized tensors are uploaded in their packed form and stay that way: the
//! matmul kernels decode blocks straight into registers, so nothing is ever
//! expanded to f32 in device memory. Norm weights and the small delta-net
//! parameters are the exception -- they are tiny and read every layer, so they
//! are widened once at load time.

use airun_cuda::{DeviceBuffer, Stream};
use airun_gguf::{GgufFile, TensorInfo};
use std::{cell::RefCell, sync::Arc};
use crate::expert_cache::ExpertSlots;

use crate::config::{Config, LayerKind};
use crate::error::{CoreError, Result};
use crate::plan::Placement;

/// A weight matrix on a device, kept in its on-disk layout.
pub struct GpuTensor {
    pub data: DeviceBuffer<u8>,
    pub host_experts: Option<HostExperts>,
    /// Experts split between VRAM slots (`data`) and mapped host memory.
    pub mapped: Option<MappedExperts>,
    pub ty: airun_gguf::GgmlType,
    /// Row length: the matmul's inner dimension.
    pub k: usize,
    /// Number of rows in one expert (equal to the total for non-expert tensors).
    pub rows: usize,
    pub row_bytes: usize,
    /// Bytes between consecutive experts; 0 when the tensor is not expert-indexed.
    pub expert_stride: usize,
    pub n_experts: usize,
    pub device: i32,
    /// Per-tensor NVFP4 global scale, read from the file's one-element
    /// `<base>.scale` sidecar next to `<base>.weight`. NVFP4 weights are
    /// stored as tiny per-block values that only become real weights once
    /// multiplied by it; without it the dequant is thousands of times too
    /// large and the hidden states overflow to NaN. 1.0 for every other type.
    /// An up expert stack with per-expert scales also carries a power of 2
    /// taken from them (`fold_expert_scale`).
    pub global_scale: f32,
    /// An expert stack's scale per expert (vllm/ModelOpt exports write a
    /// `<base>.scale` of n_experts values instead of one); None otherwise.
    /// run_moe applies the gate's in the expert kernels and folds up's and
    /// down's into the routing weights.
    pub expert_scale: Option<ExpertScale>,
    /// Set when the weights stay in RAM (`--alloc auto|memory` with a model the
    /// GPUs cannot hold): `data` is empty and the kernels read the copy the
    /// runtime stages into VRAM right before the layer runs.
    pub ram: Option<RamWeights>,
}

impl GpuTensor {
    /// A small matrix read back from VRAM as floats, for the host; None for one
    /// that is not whole there or whose type the CPU does not decode.
    pub fn floats(&self, stream: &Stream) -> Option<Vec<f32>> {
        if self.ram.is_some() || self.mapped.is_some() || self.host_experts.is_some() || self.n_experts != 1 {
            return None;
        }
        let mut bytes = vec![0u8; self.rows * self.row_bytes];
        if bytes.is_empty() || self.data.len() < bytes.len() {
            return None;
        }
        self.data.copy_to_host(&mut bytes, stream).ok()?;
        stream.synchronize().ok()?;
        let mut out = vec![0f32; self.rows * self.k];
        for (row, out) in bytes.chunks_exact(self.row_bytes).zip(out.chunks_exact_mut(self.k)) {
            airun_gguf::dequant::dequantize(self.ty, row, self.k, out).ok()?;
            out.iter_mut().for_each(|v| *v *= self.global_scale);
        }
        Some(out)
    }
}

/// One f32 per expert, on the tensor's GPU and on the host.
pub struct ExpertScale {
    /// Indexed by expert id.
    pub dev: DeviceBuffer<f32>,
    pub host: Vec<f32>,
    /// For the streamed experts' slot cache, whose kernels see slot numbers
    /// instead of expert ids: the scale of the expert each slot holds,
    /// rewritten before each launch.
    pub by_slot: Option<DeviceBuffer<f32>>,
}

/// A tensor kept in pinned RAM, and where its staged copy lands in VRAM.
pub struct RamWeights {
    pub host: HostBytes,
    /// Device address inside the layer's GPU's staging buffer.
    pub staged: u64,
}

/// Where the bytes of a [`RamWeights`] are.
pub enum HostBytes {
    /// Copied into page-locked RAM at load.
    Pinned(airun_cuda::PinnedBuffer<u8>),
    /// Left in the model file (`--disk-offload`): a slice of its mapping,
    /// paged in from the disk as it is read (see disk.rs). Unlike the pinned
    /// copy, NVFP4 scales are not sanitized here; the CPU decoder reads 0x7F
    /// as zero already, and a copy into VRAM is sanitized on the GPU.
    File { file: Arc<GgufFile>, info: TensorInfo },
}

impl HostBytes {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned(b) => b.as_slice(),
            Self::File { file, info } => file.tensor_bytes(info).expect("the tensor was read at load"),
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn on_disk(&self) -> bool {
        matches!(self, Self::File { .. })
    }
}

/// One copy that stages a RAM layer's matrix into VRAM before the layer runs
/// on the GPU (a prompt chunk; see cpu::set_pass).
#[derive(Clone, Copy, Debug)]
pub struct RamCopy {
    /// Host address: pinned RAM, or the model file's mapping.
    pub host: usize,
    /// Device address inside the staging buffer.
    pub dev: u64,
    pub bytes: usize,
    /// NVFP4 blocks to sanitize after the copy (see load_cached): a matrix
    /// read from the file still has its 0x7F scales. 0 otherwise.
    pub nvfp4_blocks: usize,
    /// The host side is file pages, not pinned memory.
    pub on_disk: bool,
}

/// An expert stack too big for VRAM, every expert addressable by the kernels:
/// `slots` of them in the tensor's VRAM, the rest in page-locked host memory
/// mapped into the device's address space, read across PCIe as the kernels
/// touch them. A table of per-expert addresses tells the kernels where each
/// one is, so routing never waits on the host; expert_moves.rs moves experts
/// between the two as their use shifts, through the slots left empty.
pub struct MappedExperts {
    host: airun_cuda::PinnedBuffer<u8>,
    /// Device address of `host`.
    host_dev: u64,
    /// The kernels' table: one address per expert.
    pub table: DeviceBuffer<u64>,
    /// 1 per expert in VRAM, 0 per expert in host memory: which ones the
    /// kernels must stage before computing (see hybrid::moe_stage_plan). 3 for
    /// those another GPU computes ([`PoolLayer`]).
    pub resident: DeviceBuffer<u8>,
    resident_mirror: RefCell<airun_cuda::PinnedBuffer<u8>>,
    /// Its host copy, staged through pinned memory.
    mirror: RefCell<airun_cuda::PinnedBuffer<u64>>,
    /// Where each expert is: `Ok(slot)` in VRAM, `Err(index)` in `host`.
    /// Slots from `base` on are loans (see [`Loan`]).
    pub place: RefCell<Vec<std::result::Result<usize, usize>>>,
    /// Slots in the tensor's own VRAM.
    base: usize,
    /// How many of them, and as many host copies, hold no expert.
    spare: usize,
    /// VRAM lent by the KV cache's still unused rows; slot `base + i` is
    /// `loans[i]`.
    loans: RefCell<Vec<Loan>>,
    /// For an expert in a loan, the host copy it keeps (`usize::MAX` for the
    /// others): a loan holds a copy, so taking it back moves nothing.
    home: RefCell<Vec<usize>>,
}

/// The host index of an expert that another GPU holds ([`PoolLayer`]): it is
/// in neither the VRAM nor the host memory of this one.
pub const AWAY: usize = usize::MAX;

/// What the kernels' residency map says of a place: 1 in VRAM, 0 in host
/// memory, 3 on another GPU. The kernels skip an expert above 1; 2 is the
/// CPU's in a prompt batch (hybrid::MoeCpuPf).
fn residency(p: &std::result::Result<usize, usize>) -> u8 {
    match *p {
        Ok(_) => 1,
        Err(AWAY) => 3,
        Err(_) => 0,
    }
}

/// Whether a place is a host copy.
pub fn in_host(p: &std::result::Result<usize, usize>) -> bool {
    matches!(*p, Err(j) if j != AWAY)
}

/// One expert's worth of VRAM that has another use at other times.
#[derive(Clone, Copy, Debug)]
pub struct Loan {
    pub addr: u64,
    /// In the KV cache's unused rows it is usable while the sequence stays
    /// below this one (see kv_loan.rs); `usize::MAX` for one without such a
    /// limit (spare_vram.rs), 0 for one no expert may be in for now.
    pub p0: usize,
    /// In the passes' scratch it is usable while they have at most this many
    /// tokens ([`MappedExperts::open_scratch`]); 0 elsewhere.
    pub rows: usize,
}

impl MappedExperts {
    fn addr(&self, data: &DeviceBuffer<u8>, stride: usize, p: std::result::Result<usize, usize>) -> u64 {
        match p {
            Ok(slot) if slot >= self.base => self.loans.borrow()[slot - self.base].addr,
            Ok(slot) => data.as_ptr() as u64 + (slot * stride) as u64,
            Err(AWAY) => 0,
            Err(i) => self.host_dev + (i * stride) as u64,
        }
    }

    fn host_ptr(&self, j: usize, stride: usize) -> *const std::ffi::c_void {
        (self.host.as_raw() as *const u8).wrapping_add(j * stride) as *const std::ffi::c_void
    }

    /// The host-side experts' allocation: its host address, the address the
    /// GPU's table uses for it, and its length -- so the CPU can read the
    /// experts the table points at (moe_cpu.rs).
    pub fn host_region(&self) -> (usize, u64, usize) {
        (self.host.as_raw() as usize, self.host_dev, self.host.len())
    }

    /// Replaces the loans; any expert in the old ones goes back to its host
    /// copy. The caller publishes the table.
    pub fn set_loans(&self, loans: Vec<Loan>) {
        self.drop_spare();
        self.open_scratch(usize::MAX);
        self.release_below(usize::MAX);
        *self.loans.borrow_mut() = loans;
    }

    /// Ends the loans in the KV cache for good; the caller publishes.
    pub fn close_rows(&self) {
        self.release_below(usize::MAX);
        self.loans.borrow_mut().iter_mut().filter(|l| l.p0 != usize::MAX).for_each(|l| l.p0 = 0);
    }

    /// Lets experts into the loans in scratch that passes of `tokens` tokens
    /// leave alone, and sends those in the others back to their host copies.
    /// Returns whether any went; the caller then publishes.
    pub fn open_scratch(&self, tokens: usize) -> bool {
        let mut loans = self.loans.borrow_mut();
        let taken = |l: &Loan| l.rows > 0 && l.rows < tokens;
        let out: Vec<usize> = self.place.borrow().iter().enumerate()
            .filter(|(_, p)| p.is_ok_and(|s| s >= self.base && taken(&loans[s - self.base]))).map(|(e, _)| e).collect();
        out.iter().for_each(|&e| self.release(e));
        loans.iter_mut().filter(|l| l.rows > 0).for_each(|l| l.p0 = if taken(l) { 0 } else { usize::MAX });
        !out.is_empty()
    }

    pub fn loans(&self) -> Vec<Loan> {
        self.loans.borrow().clone()
    }

    /// Adds loans of VRAM beside the KV cache (spare_vram.rs) behind the others
    /// and returns the first one's index; the caller fills and publishes.
    pub fn add_spare(&self, spare: impl Iterator<Item = Loan>) -> usize {
        let mut loans = self.loans.borrow_mut();
        let first = loans.len();
        loans.extend(spare);
        first
    }

    /// Takes the loans [`Self::add_spare`] added away again, but for those in
    /// the scratch, which come before the others; experts in them go back to
    /// their host copies. Returns whether any did; the caller then publishes.
    pub fn drop_spare(&self) -> bool {
        let first = self.loans.borrow().iter().position(|l| l.p0 == usize::MAX && l.rows == 0)
            .unwrap_or(usize::MAX - self.base);
        let mut moved = false;
        let n = self.place.borrow().len();
        for e in 0..n {
            if self.place.borrow()[e].is_ok_and(|s| s >= self.base + first) {
                self.release(e);
                moved = true;
            }
        }
        self.loans.borrow_mut().truncate(first);
        moved
    }

    /// Sends every expert in a loan starting below row `limit` back to its
    /// host copy. Returns whether any moved; the caller then publishes.
    pub fn release_below(&self, limit: usize) -> bool {
        let loans = self.loans.borrow();
        let mut place = self.place.borrow_mut();
        let mut home = self.home.borrow_mut();
        let mut moved = false;
        for e in 0..place.len() {
            if let Ok(s) = place[e] {
                if s >= self.base && loans[s - self.base].p0 < limit {
                    place[e] = Err(home[e]);
                    home[e] = usize::MAX;
                    moved = true;
                }
            }
        }
        moved
    }

    /// Loans usable below row `limit` that hold no expert.
    pub fn free_loans(&self, limit: usize) -> Vec<usize> {
        let loans = self.loans.borrow();
        let mut used = vec![false; loans.len()];
        for p in self.place.borrow().iter() {
            if let Ok(s) = *p {
                if s >= self.base {
                    used[s - self.base] = true;
                }
            }
        }
        (0..loans.len()).filter(|&i| !used[i] && loans[i].p0 >= limit).collect()
    }

    /// The lowest row of a loan that holds an expert (`usize::MAX` if none).
    pub fn loan_floor(&self) -> usize {
        let loans = self.loans.borrow();
        self.place.borrow().iter().filter_map(|p| match *p {
            Ok(s) if s >= self.base => Some(loans[s - self.base].p0),
            _ => None,
        }).min().unwrap_or(usize::MAX)
    }

    /// Copies expert `hot` (in host memory) into the free loan `li`; its host
    /// copy stays. The caller publishes the table.
    pub fn fill(&self, stride: usize, hot: usize, li: usize, stream: &Stream) -> Result<()> {
        let mut place = self.place.borrow_mut();
        let Err(j) = place[hot] else {
            return Err(CoreError::Other("expert loaned while already in VRAM; this is a bug".into()));
        };
        let addr = self.loans.borrow()[li].addr;
        airun_cuda::copy_h2d(addr as *mut std::ffi::c_void, self.host_ptr(j, stride), stride, stream)?;
        place[hot] = Ok(self.base + li);
        self.home.borrow_mut()[hot] = j;
        Ok(())
    }

    /// The VRAM slots and host copies no expert starts in, for the moves.
    pub fn spare_slots(&self) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let filled = self.base - self.spare;
        let host = self.place.borrow().iter().filter(|p| in_host(p)).count();
        (filled..self.base, host..host + self.spare)
    }

    /// Whether place `p` is a slot of the tensor's own VRAM, not a loan.
    pub fn owned(&self, p: std::result::Result<usize, usize>) -> bool {
        p.is_ok_and(|s| s < self.base)
    }

    /// The device address of place `p`, as the kernels' table gives it.
    pub fn place_addr(&self, data: &DeviceBuffer<u8>, stride: usize, p: std::result::Result<usize, usize>) -> u64 {
        self.addr(data, stride, p)
    }

    /// Records that `hot`, copied by a move that landed, now is at VRAM slot
    /// `to`; in a loan (`to` from `base` on) its host copy stays its home.
    pub fn moved_in(&self, hot: usize, to: usize) {
        let mut place = self.place.borrow_mut();
        if to >= self.base {
            self.home.borrow_mut()[hot] = place[hot].err().unwrap_or(usize::MAX);
        }
        place[hot] = Ok(to);
    }

    /// Records that `cold` now is at host copy `to`.
    pub fn moved_out(&self, cold: usize, to: usize) {
        self.place.borrow_mut()[cold] = Err(to);
    }

    /// The place of loan `li`.
    pub fn loan_place(&self, li: usize) -> usize {
        self.base + li
    }

    /// Sends `e`, in a loan, back to its host copy; the caller publishes.
    pub fn release(&self, e: usize) {
        let mut home = self.home.borrow_mut();
        self.place.borrow_mut()[e] = Err(home[e]);
        home[e] = usize::MAX;
    }

    /// [`Self::publish`] as copies for a batched launch: fills the host
    /// mirrors from `place` and returns (source, destination, bytes) of the
    /// table and of the residency map, the sources the mirrors' device
    /// addresses. `None` when a size is not a whole number of 16-byte units
    /// (`publish` it then).
    pub fn publish_jobs(&self, data: &DeviceBuffer<u8>, stride: usize) -> Result<Option<[(u64, u64, u64); 2]>> {
        let n = self.place.borrow().len();
        if n % 16 != 0 {
            return Ok(None);
        }
        let mut mirror = self.mirror.borrow_mut();
        let mut res = self.resident_mirror.borrow_mut();
        for (e, p) in self.place.borrow().iter().enumerate() {
            mirror.as_mut_slice()[e] = self.addr(data, stride, *p);
            res.as_mut_slice()[e] = residency(p);
        }
        let dev = data.device();
        Ok(Some([
            (mirror.device_ptr(dev)? as u64, self.table.as_ptr() as u64, (8 * n) as u64),
            (res.device_ptr(dev)? as u64, self.resident.as_ptr() as u64, n as u64),
        ]))
    }

    /// The experts in host memory, as (expert, index of its host copy), in
    /// the order of their host copies.
    pub fn host_experts(&self) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self.place.borrow().iter().enumerate()
            .filter_map(|(e, p)| p.err().filter(|&j| j != AWAY).map(|j| (e, j))).collect();
        out.sort_by_key(|&(_, j)| j);
        out
    }

    /// The host address of host copy `j` (see [`Self::host_experts`]).
    pub fn host_copy(&self, j: usize, stride: usize) -> *const std::ffi::c_void {
        self.host_ptr(j, stride)
    }

    /// The kernels' table and residency map as `place` gives them, except
    /// that each `(expert, address)` of `over` is read from that VRAM address
    /// as a resident one: a layer-by-layer prompt pass copies a layer's
    /// host-side experts into VRAM for all its batches
    /// (Runtime::step_layered), and an empty `over` puts the table back.
    /// Queued from pageable memory, so the mirrors [`Self::publish`] reuses
    /// are left alone.
    pub fn publish_over(&self, data: &DeviceBuffer<u8>, stride: usize, over: &[(usize, u64)], stream: &Stream)
        -> Result<()> {
        let place = self.place.borrow();
        let mut table: Vec<u64> = place.iter().map(|&p| self.addr(data, stride, p)).collect();
        let mut res: Vec<u8> = place.iter().map(residency).collect();
        for &(e, addr) in over {
            table[e] = addr;
            res[e] = 1;
        }
        self.table.copy_from_host_at(0, &table, stream)?;
        self.resident.copy_from_host_at(0, &res, stream)?;
        Ok(())
    }

    /// Rewrites the kernels' table from `place`.
    pub fn publish(&self, data: &DeviceBuffer<u8>, stride: usize, stream: &Stream) -> Result<()> {
        let mut mirror = self.mirror.borrow_mut();
        let mut res = self.resident_mirror.borrow_mut();
        for (e, p) in self.place.borrow().iter().enumerate() {
            mirror.as_mut_slice()[e] = self.addr(data, stride, *p);
            res.as_mut_slice()[e] = residency(p);
        }
        self.table.copy_from_host_at(0, mirror.as_slice(), stream)?;
        self.resident.copy_from_host_at(0, res.as_slice(), stream)?;
        Ok(())
    }
}

pub struct HostExperts {
    file: Arc<GgufFile>,
    info: TensorInfo,
    slots: RefCell<ExpertSlots>,
}

impl GpuTensor {
    /// Where the kernels read the weights: the tensor's VRAM, or for one kept
    /// in RAM its staged copy.
    pub fn ptr(&self) -> *const std::ffi::c_void {
        match &self.ram {
            Some(r) => r.staged as *const std::ffi::c_void,
            None => self.data.as_ptr(),
        }
    }

    /// Assigns a device slot to every id, returning the slots and the
    /// `(slot, expert)` pairs that must be uploaded before the kernels run. The
    /// caller synchronizes before evicting slots a previous token still reads,
    /// and calls `invalidate_experts` if the uploads then fail.
    pub fn select_experts(&self, ids: &[i32]) -> Result<(Vec<i32>, Vec<(usize, usize)>)> {
        let Some(host) = &self.host_experts else { return Ok((ids.to_vec(), Vec::new())); };
        host.slots.borrow_mut().select(ids, self.n_experts)
    }

    /// [`Self::select_experts`] for one wave of a batch run expert by expert:
    /// `keep` stays in its slots (see ExpertSlots::select_keeping).
    pub fn select_wave(&self, ids: &[i32], keep: &[i32]) -> Result<(Vec<i32>, Vec<(usize, usize)>)> {
        let Some(host) = &self.host_experts else { return Ok((ids.to_vec(), Vec::new())); };
        host.slots.borrow_mut().select_keeping(ids, keep, self.n_experts)
    }

    /// Whether a streamed expert is in a VRAM slot now.
    pub fn expert_cached(&self, id: i32) -> bool {
        self.host_experts.as_ref().is_some_and(|h| h.slots.borrow().holds(id))
    }

    pub fn invalidate_experts(&self) {
        if let Some(host) = &self.host_experts { host.slots.borrow_mut().invalidate(); }
    }

    /// Shard and absolute offset in it of one expert's packed weights.
    pub fn expert_file_offset(&self, expert: usize) -> Option<(usize, u64)> {
        let host = self.host_experts.as_ref()?;
        Some((host.info.shard, host.info.file_offset + (expert * self.expert_stride) as u64))
    }

    /// The GGUF files the experts are streamed from, in shard order.
    pub fn expert_file_paths(&self) -> Option<Vec<&std::path::Path>> {
        self.host_experts.as_ref().map(|h| h.file.shard_paths())
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        self.host_experts.as_ref().map_or((0, 0), |h| {
            let c = h.slots.borrow();
            (c.hits, c.misses)
        })
    }

    pub fn cache_capacity(&self) -> usize {
        if self.host_experts.is_some() || self.mapped.is_some() {
            self.data.len() / self.expert_stride
        } else {
            self.n_experts
        }
    }

    /// The per-expert scale table the kernels read (expert ids), or null.
    pub fn escale_ptr(&self) -> *const std::ffi::c_void {
        self.expert_scale.as_ref().map_or(std::ptr::null(), |s| s.dev.as_ptr())
    }

    /// Whether any scale (a global one or one per expert) applies to it.
    pub fn scaled(&self) -> bool {
        self.global_scale != 1.0 || self.expert_scale.is_some()
    }

    pub fn kernel_type(&self) -> airun_cuda::ops::KernelType {
        airun_cuda::ops::KernelType(self.ty.id() as i32)
    }

    pub fn bytes(&self) -> usize {
        self.data.bytes()
    }
}

/// Softmax-attention block weights.
pub struct AttentionWeights {
    /// Twice as wide as the heads need when the model gates its output.
    pub q: GpuTensor,
    pub k: GpuTensor,
    pub v: GpuTensor,
    pub output: GpuTensor,
    pub q_norm: Option<DeviceBuffer<f32>>,
    pub k_norm: Option<DeviceBuffer<f32>>,
    /// The QSA indexer, on layers that attend sparsely.
    pub indexer: Option<IndexerWeights>,
}

/// The QSA indexer of one attention layer: `heads` query heads and one key
/// head of `dim`, each RMS-normalized and rotated like the attention's own.
pub struct IndexerWeights {
    /// [n_embd] -> [heads * dim].
    pub q: GpuTensor,
    /// [n_embd] -> [dim].
    pub k: GpuTensor,
    pub q_norm: DeviceBuffer<f32>,
    pub k_norm: DeviceBuffer<f32>,
}

/// Gated delta-net (linear attention) block weights.
pub struct LinearAttentionWeights {
    /// Packed q/k/v projection.
    pub qkv: GpuTensor,
    /// Output gate projection.
    pub gate: GpuTensor,
    /// Depthwise convolution taps, [channels][kernel].
    pub conv1d: DeviceBuffer<f32>,
    /// Per-head log decay rate.
    pub a_log: DeviceBuffer<f32>,
    pub dt_bias: DeviceBuffer<f32>,
    /// Projections producing the per-token decay and beta coefficients.
    pub alpha: GpuTensor,
    pub beta: GpuTensor,
    /// RMSNorm applied per value head before the output projection.
    pub norm: DeviceBuffer<f32>,
    pub out: GpuTensor,
}

/// The always-on expert every token passes through.
pub struct SharedExpert {
    /// Produces one logit per token, gating how much the shared expert counts.
    pub router: GpuTensor,
    pub gate: GpuTensor,
    pub up: GpuTensor,
    pub down: GpuTensor,
}

/// Feed-forward, dense or sparse.
pub enum FfnWeights {
    Dense {
        gate: GpuTensor,
        up: GpuTensor,
        down: GpuTensor,
    },
    Moe {
        router: GpuTensor,
        gate_exps: GpuTensor,
        up_exps: GpuTensor,
        down_exps: GpuTensor,
        shared: Option<SharedExpert>,
    },
}

pub enum Block {
    Attention(AttentionWeights),
    Linear(LinearAttentionWeights),
}

/// One hyper-connection mix (see [`crate::config::HcConfig`]): a grouped
/// RMSNorm over the streams, a low-rank gate, and the stream weights for the
/// combine after the block.
pub struct HcMix {
    /// [count * n_embd]: one gamma per stream, already folded to (1 + w).
    pub norm: DeviceBuffer<f32>,
    /// [count * n_embd] -> [low_rank].
    pub down: GpuTensor,
    /// [low_rank] -> [count * n_embd].
    pub up: GpuTensor,
    /// [count * n_embd] -> [count]; absent on the final (output) mix.
    pub inject: Option<GpuTensor>,
}

/// The per-layer n-gram embedding block (see [`crate::config::PleConfig`]).
pub struct PleWeights {
    /// Embedding -> one key per stream, [n_embd] -> [count * n_embd].
    pub key: GpuTensor,
    /// Embedding -> the value every stream gates, [n_embd] -> [n_embd].
    pub value: GpuTensor,
    pub norm_key: DeviceBuffer<f32>,
    pub norm_query: DeviceBuffer<f32>,
    pub norm_conv: DeviceBuffer<f32>,
    /// Depthwise taps, [count * n_embd][kernel].
    pub conv: DeviceBuffer<f32>,
}

/// The n-gram embedding table, left in the file: at 26.8 GiB for the Qwen4
/// preview it fits no GPU, and a token reads just 16 rows of it.
pub struct PleTable {
    file: Arc<GgufFile>,
    info: TensorInfo,
    row_bytes: usize,
    head_dim: usize,
    /// The table's `<base>.scale` (an FP8 export's per-tensor scale), 1
    /// without one; gather multiplies the rows by it.
    scale: f32,
    /// Reads the rows in parallel: most are random SSD reads (gather_pool).
    pool: crate::gather_pool::GatherPool,
    /// A decode step's few rows, read with positional reads on handles of
    /// their own instead of faulting the mapping in: the faults serialize on
    /// the process's working-set lock, and 16 of them took ~1.5-2 ms of every
    /// token on Windows while the GPU waited. None if the file cannot be
    /// reopened (the mapping is used then).
    few: Option<FewRows>,
    /// Gathers running now; the background copy (`warm`) yields to them.
    gathering: Arc<std::sync::atomic::AtomicUsize>,
    /// When the last gather ended (milliseconds on [`ple_clock_ms`], 0 none).
    gathered_ms: Arc<std::sync::atomic::AtomicU64>,
    /// The table copied into RAM by `warm`, filled from the start: rows
    /// below its `loaded` mark are read from it, the rest from the file.
    ram: std::sync::OnceLock<Arc<PleRamCopy>>,
    /// Holds the drive of the file awake while rows are read from it.
    awake: Option<crate::drive_awake::DriveAwake>,
}

/// How a gather of few rows reads the file ([`PLE_READ_ROWS`]).
enum FewRows {
    /// All of them asked for at once ([`PleTable::read_ahead`]), then read by
    /// the calling thread as they arrive: no thread to wake, and rows asked for
    /// earlier are here already.
    Asked(std::fs::File),
    /// On threads, where the system does not take such requests one file
    /// range at a time (Windows).
    Threads(crate::expert_reader::ExpertReader),
}

/// A copy of the PLE table in the process's memory, written in order by one
/// thread while gathers read the part already published.
struct PleRamCopy {
    ptr: *mut u8,
    /// Owns the allocation `ptr` points into (capacity = the table's bytes).
    _buf: Vec<u8>,
    /// Bytes from the start that are written and may be read.
    loaded: std::sync::atomic::AtomicUsize,
}
// SAFETY: the writer only touches bytes past `loaded` and publishes them with
// a Release store; readers only touch bytes below an Acquire load of it.
unsafe impl Send for PleRamCopy {}
unsafe impl Sync for PleRamCopy {}

impl PleRamCopy {
    /// The published prefix.
    fn loaded(&self) -> &[u8] {
        let n = self.loaded.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: the first n bytes are written and no longer change.
        unsafe { std::slice::from_raw_parts(self.ptr, n) }
    }
}

/// Rows a gather reads with `PleTable::few`; more go through the mapping
/// with the page prefetch. A batched verify of 4 rows x 2 tokens gathers 128:
/// through the mapping ~1.7 ms, with the reader ~1.35 (Qwen4-35B-A3B, table
/// on a DRAM-less NVMe).
const PLE_READ_ROWS: usize = 256;

/// The reader's threads ([`FewRows::Threads`]), each with a handle of its own:
/// the reads it has in flight. 64 rows on 16 threads took ~0.95 ms, on 64 ~0.8.
const PLE_READ_THREADS: usize = 64;

/// Rows the gather threads keep in flight. More only contended on the
/// working-set lock their page faults take (128 measured slower than 32).
const PLE_READERS: usize = 32;

/// Since the last gather, how long until [`PleTable::warm`] takes requests to
/// be over and reads at the drive's full speed.
const PLE_WARM_QUIET_MS: u64 = 500;
/// While requests run, the copy rests this many times what each read took.
const PLE_WARM_REST: u32 = 3;
/// The least of the table worth bringing into RAM: 1/PLE_WARM_LEAST of it, and
/// as much fewer reads from the drive. A token's rows are spread over all of it.
#[cfg(target_os = "linux")]
const PLE_WARM_LEAST: u64 = 4;
/// RAM [`PleTable::warm`] leaves without any use, for what other programs ask
/// for before the system has reclaimed file cache.
#[cfg(target_os = "linux")]
const PLE_WARM_UNTOUCHED: u64 = 1536 << 20;

/// What [`PleTable::warm`] started.
pub enum PleWarm {
    /// The table copied into the process's memory.
    Copy,
    /// This much of it read into the system's file cache.
    Cache(u64),
    /// Nothing: the RAM holds too little of it.
    No,
}

/// How hard the background reads of the table push the drive: at its full speed,
/// or in small pieces with rests between them while requests read rows of it.
struct PlePace {
    gathering: Arc<std::sync::atomic::AtomicUsize>,
    gathered_ms: Arc<std::sync::atomic::AtomicU64>,
    /// Whether what is read is to stay in the system's file cache. Never read
    /// ahead of by the system then: that takes runs of free pages, of which a
    /// machine with most of its RAM pinned has few, and to make some it dropped
    /// the oldest pages of the table, one for each it read, with 10 GiB free.
    kept: bool,
    busy: Option<bool>,
}

impl PlePace {
    /// Bytes to read next from `f`.
    fn piece(&mut self, f: &std::fs::File) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let last = self.gathered_ms.load(Relaxed);
        let busy = self.gathering.load(Relaxed) > 0
            || (last > 0 && ple_clock_ms().saturating_sub(last) < PLE_WARM_QUIET_MS);
        if self.busy != Some(busy) {
            crate::disk::read_ahead(f, !busy && !self.kept);
            self.busy = Some(busy);
        }
        if busy { 256 << 10 } else { 8 << 20 }
    }

    /// After a read that took `reading`.
    fn rest(&self, reading: std::time::Duration) {
        if self.busy == Some(true) {
            std::thread::sleep((reading * PLE_WARM_REST).max(std::time::Duration::from_millis(1)));
        }
    }
}

/// How often [`keep_cached`] looks.
#[cfg(target_os = "linux")]
const PLE_KEEP_EVERY: std::time::Duration = std::time::Duration::from_secs(10);

/// Reads the pages of the table `info` that left the system's file cache again
/// once the RAM has room for them, for as long as the model lives.
///
/// The table fits into RAM beside the experts only just, so what another
/// program needs for a moment is taken from it. By themselves its pages come
/// back one at a time, each when a row in it is wanted: with a seventh of them
/// gone a decode step read ~7 rows from the drive (~0.5 ms of its 19), long
/// after the RAM was free again.
#[cfg(target_os = "linux")]
fn keep_cached(file: &std::sync::Weak<GgufFile>, info: &TensorInfo, f: &std::fs::File, mut pace: PlePace) {
    use std::os::unix::fs::FileExt;
    let room = |over: u64| crate::disk::untouched_ram().is_some_and(|a| a > PLE_WARM_UNTOUCHED + over);
    let mut buf = Vec::new();
    for turn in 0usize.. {
        std::thread::sleep(PLE_KEEP_EVERY);
        if !room(256 << 20) {
            continue;
        }
        let mut at = 0;
        // A look at some of its pages, others each time, is enough to see that
        // nothing was taken.
        while let Some(file) = file.upgrade() {
            let Ok(bytes) = file.tensor_bytes(info) else { return };
            if at >= bytes.len() || (at == 0 && !crate::disk::lacks_pages(bytes, turn)) {
                break;
            }
            let end = bytes.len().min(at + pace.piece(f));
            if crate::disk::uncached_bytes(&bytes[at..end]) > 0 {
                if !room(0) {
                    break;
                }
                let reading = std::time::Instant::now();
                buf.resize(end - at, 0);
                if f.read_exact_at(&mut buf, info.file_offset + at as u64).is_err() {
                    return;
                }
                pace.rest(reading.elapsed());
            }
            at = end;
        }
        if file.strong_count() == 0 {
            return;
        }
    }
}

/// How long the rows of a step may take before [`ple_slow`] says so.
const PLE_SLOW_MS: u64 = 500;

/// Tells that `rows` rows took `ms`, at most once a minute.
fn ple_slow(rows: usize, ms: u64, now: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static TOLD: AtomicU64 = AtomicU64::new(0);
    let told = TOLD.load(Relaxed);
    if (told == 0 || now - told > 60_000) && TOLD.compare_exchange(told, now, Relaxed, Relaxed).is_ok() {
        eprintln!("note: a step waited {:.1} s for {rows} rows of the n-gram table: other programs keep the drive or \
                   the RAM busy, or the table is still being read in; closing some of them makes replies steadier",
            ms as f64 / 1000.0);
    }
}

/// Milliseconds since the first call, from 1.
fn ple_clock_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

/// Asks the OS to read the pages under `ranges` ((address, length) pairs,
/// sorted) together: on Windows one PrefetchVirtualMemory call, where faulting
/// them in from many threads contends on the process's working-set lock; on
/// Linux madvise(WILLNEED) per run of pages. On failure the gather simply
/// faults them in.
fn prefetch_pages(ranges: &[(usize, usize)]) {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Range {
            addr: *mut std::ffi::c_void,
            len: usize,
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn PrefetchVirtualMemory(process: *mut std::ffi::c_void, n: usize, ranges: *const Range, flags: u32)
                -> i32;
        }
        let list: Vec<Range> = ranges.iter().map(|&(a, l)| Range { addr: a as *mut _, len: l }).collect();
        // SAFETY: every range lies inside the live read-only mapping of the
        // model file; the call only schedules reads of it.
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), list.len(), list.as_ptr(), 0) };
    }
    // Linux: one madvise per run of adjacent pages starts their reads at
    // once (the SSD serves them together) instead of one fault at a time.
    #[cfg(unix)]
    if !ple_advice_off() {
        unsafe extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_WILLNEED: i32 = 3;
        let mut i = 0;
        while i < ranges.len() {
            let (start, mut end) = (ranges[i].0, ranges[i].0 + ranges[i].1);
            i += 1;
            while i < ranges.len() && ranges[i].0 <= end {
                end = end.max(ranges[i].0 + ranges[i].1);
                i += 1;
            }
            // SAFETY: page-aligned, inside the live read-only mapping of the
            // model file; the call only schedules reads of it.
            unsafe { madvise(start as *mut _, end - start, MADV_WILLNEED) };
        }
    }
    #[cfg(not(any(windows, unix)))]
    let _ = ranges;
}

/// AIRUN_NO_PLE_ADVICE=1 leaves the PLE table's pages to the kernel's
/// default read-around (to measure what the hints are worth).
fn ple_advice_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("AIRUN_NO_PLE_ADVICE").is_ok_and(|v| v.trim() != "0"))
}

/// Marks the PLE table's pages as randomly accessed. Its rows are a few
/// hundred bytes at random offsets, and by default Linux answers each fault
/// on a file mapping by reading up to 128 KiB around it: a 512-token prompt
/// chunk's ~8k rows then pulled ~1 GiB from the drive.
fn advise_random(bytes: &[u8]) {
    #[cfg(unix)]
    if !ple_advice_off() {
        unsafe extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_RANDOM: i32 = 1;
        const PAGE: usize = 4096;
        let addr = bytes.as_ptr() as usize;
        let start = addr / PAGE * PAGE;
        // SAFETY: page-aligned, over the live read-only mapping that holds
        // `bytes`; only the kernel's read-ahead policy changes.
        unsafe { madvise(start as *mut _, bytes.len() + (addr - start), MADV_RANDOM) };
    }
    #[cfg(not(unix))]
    let _ = bytes;
}

/// A pointer the gather threads write disjoint rows through.
struct RowsOut(*mut f32);
// SAFETY: every row index is written by exactly one thread, and the buffer
// outlives the pool run that writes it.
unsafe impl Sync for RowsOut {}

impl RowsOut {
    /// Row i of `hd` floats. SAFETY: the caller owns row i and it is in bounds.
    unsafe fn row(&self, i: usize, hd: usize) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(i * hd), hd) }
    }
}

impl PleTable {
    /// The table's size in bytes.
    pub fn bytes(&self) -> u64 {
        self.info.nbytes
    }

    /// Brings the table into RAM on a thread of its own, in order, so prompts
    /// stop reading its rows from the drive one by one (a cold table holds a
    /// prompt to the drive's random reads: ~750 tok/s on a SATA SSD against
    /// ~2900 from RAM, Qwen4-35B-A3B on two GPUs). While requests gather rows
    /// it reads in small pieces and rests between them (PLE_WARM_REST): at full
    /// speed it kept the drive's queue full, and every token's 16 rows waited
    /// behind it (Qwen4 Flash-Next on a SATA SSD: ~29 tok/s during the copy,
    /// ~55 after).
    ///
    /// Into the process's memory when the free RAM holds it besides `reserve`:
    /// gathers use the part already copied, and nothing evicts it. Where that
    /// is too much, Linux keeps it in the file cache instead ([`Self::warm_cache`]).
    /// `weights_idle`: nothing reads the model's weights from the file any more.
    pub fn warm(&self, reserve: u64, weights_idle: bool) -> PleWarm {
        let whole = self.info.nbytes;
        #[cfg(target_os = "linux")]
        {
            // Taking RAM that holds file cache makes the system reclaim as fast
            // as the drive reads, and systemd-oomd kills a process that keeps
            // it at that for 20 s: what the load left behind goes first.
            let spare = |f: Option<u64>| f.unwrap_or(0).saturating_sub(PLE_WARM_UNTOUCHED);
            if weights_idle && spare(crate::disk::untouched_ram()) < whole {
                self.drop_cached_weights();
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = weights_idle;
        if crate::disk::available_ram().is_some_and(|a| a >= whole + reserve) && self.warm_copy(reserve).is_some() {
            return PleWarm::Copy;
        }
        #[cfg(target_os = "linux")]
        if let Some(bytes) = self.warm_cache() {
            return PleWarm::Cache(bytes);
        }
        PleWarm::No
    }

    /// Has the system forget the model files' pages, except the table's.
    #[cfg(target_os = "linux")]
    fn drop_cached_weights(&self) {
        for (i, path) in self.file.shard_paths().into_iter().enumerate() {
            let Ok(f) = std::fs::File::open(path) else { continue };
            if i == self.info.shard {
                crate::disk::drop_cached(&f, 0, self.info.file_offset);
                crate::disk::drop_cached(&f, self.info.file_offset + self.info.nbytes, 0);
            } else {
                crate::disk::drop_cached(&f, 0, 0);
            }
        }
    }

    /// The table read once through the system's file cache, as much of it as
    /// fits in RAM nothing uses. Other programs that need the RAM get it back
    /// at once, without swapping, and the rows are read from the drive again.
    #[cfg(target_os = "linux")]
    fn warm_cache(&self) -> Option<u64> {
        let whole = self.info.nbytes;
        let bytes = (crate::disk::untouched_ram()? + self.cached_bytes()).saturating_sub(PLE_WARM_UNTOUCHED).min(whole);
        if bytes < whole.div_ceil(PLE_WARM_LEAST) {
            return None;
        }
        let mut piece = Vec::new();
        let (file, info) = (Arc::downgrade(&self.file), self.info.clone());
        self.warm_with(bytes, true, move |f, n| {
            piece.resize(n, 0);
            std::io::Read::read_exact(f, &mut piece)
        }, || crate::disk::untouched_ram().is_some_and(|a| a < PLE_WARM_UNTOUCHED / 2),
        move |f, pace| keep_cached(&file, &info, &f, pace))?;
        Some(bytes)
    }

    /// How much of the table the system's file cache holds.
    #[cfg(target_os = "linux")]
    fn cached_bytes(&self) -> u64 {
        self.file.tensor_bytes(&self.info).map_or(0, |b| b.len() as u64 - crate::disk::uncached_bytes(b))
    }

    /// [`Self::warm`] into the process's own memory. It stops, keeping what it
    /// has, if the free RAM falls below `reserve`.
    fn warm_copy(&self, reserve: u64) -> Option<()> {
        use std::sync::atomic::Ordering;
        let len = self.info.nbytes as usize;
        let mut buf = Vec::<u8>::new();
        buf.try_reserve_exact(len).ok()?;
        let copy = Arc::new(PleRamCopy { ptr: buf.as_mut_ptr(), _buf: buf, loaded: Default::default() });
        self.ram.set(Arc::clone(&copy)).ok()?;
        let start = self.info.file_offset;
        self.warm_with(self.info.nbytes, false, move |f, n| {
            let done = copy.loaded.load(Ordering::Relaxed);
            // SAFETY: bytes done..done+n lie inside the allocation (no more than
            // its length is asked for) and past `loaded`, so no reader sees them
            // until the store below.
            let dst = unsafe { std::slice::from_raw_parts_mut(copy.ptr.add(done), n) };
            std::io::Read::read_exact(f, dst)?;
            copy.loaded.store(done + n, Ordering::Release);
            #[cfg(target_os = "linux")]
            crate::disk::drop_cached(f, start + done as u64, n as u64);
            #[cfg(not(target_os = "linux"))]
            let _ = start;
            Ok(())
        }, move || crate::disk::available_ram().is_some_and(|a| a < reserve), |_, _| ())
    }

    /// Runs `read` over the table's first `bytes`, a piece at a time, on a
    /// thread, until `full` says the RAM is; `after` follows either way. `kept`:
    /// see [`PlePace`].
    fn warm_with(&self, bytes: u64, kept: bool,
        mut read: impl FnMut(&mut std::fs::File, usize) -> std::io::Result<()> + Send + 'static,
        full: impl Fn() -> bool + Send + 'static, after: impl FnOnce(std::fs::File, PlePace) + Send + 'static) -> Option<()> {
        use std::io::{Seek, SeekFrom};
        let (len, whole) = (bytes as usize, self.info.nbytes as usize);
        let path = self.file.shard_paths().get(self.info.shard).map(|p| p.to_path_buf())?;
        let mut f = std::fs::File::open(&path).ok()?;
        f.seek(SeekFrom::Start(self.info.file_offset)).ok()?;
        let mut pace = PlePace {
            gathering: Arc::clone(&self.gathering),
            gathered_ms: Arc::clone(&self.gathered_ms),
            kept,
            busy: None,
        };
        std::thread::Builder::new().name("airun-ple-warm".into()).spawn(move || {
            let mut checked = 0usize;
            let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
            let started = std::time::Instant::now();
            let mut done = 0usize;
            let mut stopped = None;
            while done < len && stopped.is_none() {
                let n = pace.piece(&f).min(len - done);
                if done >= checked {
                    checked = done + (256 << 20);
                    if full() {
                        stopped = Some("the free RAM is used up".to_string());
                        break;
                    }
                }
                let reading = std::time::Instant::now();
                match read(&mut f, n) {
                    Ok(()) => done += n,
                    Err(e) => stopped = Some(e.to_string()),
                }
                pace.rest(reading.elapsed());
            }
            let secs = started.elapsed().as_secs_f64();
            if let Some(why) = stopped {
                eprintln!("note: stopped bringing the n-gram table into RAM at {:.1} of {:.1} GiB ({why}); its other \
                           rows are read from disk", gib(done), gib(whole));
            } else if len < whole {
                eprintln!("note: {:.1} of {:.1} GiB of the n-gram table are in RAM ({secs:.0} s); only the other rows \
                           are read from disk", gib(len), gib(whole));
            } else {
                eprintln!("note: the n-gram table is in RAM ({secs:.0} s); prompts no longer read it from disk");
            }
            after(f, pace);
        }).ok().map(|_| ())
    }

    /// Whether the process's own copy holds row `r` by now.
    fn in_ram(&self, r: u64) -> bool {
        self.ram.get().is_some_and(|c| (r as usize + 1) * self.row_bytes <= c.loaded().len())
    }

    /// Asks the drive for `rows` without waiting for them: a later
    /// [`Self::gather`] finds them in the system's file cache. The drive reads
    /// them together, 16 in the time of about four; one already there costs
    /// half a microsecond.
    pub fn read_ahead(&self, rows: &[u64]) {
        let Ok(bytes) = self.file.tensor_bytes(&self.info) else { return };
        const PAGE: usize = 4096;
        let (base, rb, n_rows) = (bytes.as_ptr() as usize, self.row_bytes, self.info.n_rows());
        let mut ranges: Vec<(usize, usize)> = rows.iter().filter(|&&r| r < n_rows && !self.in_ram(r)).map(|&r| {
            let a = base + r as usize * rb;
            let start = a / PAGE * PAGE;
            (start, (a + rb).div_ceil(PAGE) * PAGE - start)
        }).collect();
        if ranges.is_empty() {
            return;
        }
        ranges.sort_unstable();
        ranges.dedup();
        prefetch_pages(&ranges);
    }

    /// Decodes `rows` into `out`, `head_dim` floats each, in order.
    pub fn gather(&self, rows: &[u64], out: &mut [f32]) -> Result<()> {
        self.gather_raw(rows, out)?;
        if self.scale != 1.0 {
            out[..rows.len() * self.head_dim].iter_mut().for_each(|v| *v *= self.scale);
        }
        Ok(())
    }

    /// The rows as stored, before the table's scale.
    fn gather_raw(&self, rows: &[u64], out: &mut [f32]) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        /// The rows read, and since when.
        struct Busy<'a>(&'a PleTable, usize, u64);
        impl Drop for Busy<'_> {
            fn drop(&mut self) {
                let now = ple_clock_ms();
                self.0.gathered_ms.store(now, Relaxed);
                self.0.gathering.fetch_sub(1, Relaxed);
                if self.1 <= PLE_READ_ROWS && now - self.2 >= PLE_SLOW_MS {
                    ple_slow(self.1, now - self.2, now);
                }
            }
        }
        self.gathering.fetch_add(1, Relaxed);
        let _busy = Busy(self, rows.len(), ple_clock_ms());
        let bytes = self.file.tensor_bytes(&self.info)?;
        let n_rows = self.info.n_rows();
        if let Some(r) = rows.iter().find(|&&r| r >= n_rows) {
            return Err(CoreError::Other(format!(
                "PLE row {r} is past the table's {n_rows}; the ple.* metadata does not match the table")));
        }
        if out.len() < rows.len() * self.head_dim {
            return Err(CoreError::Other("PLE gather given too small an output; this is a bug".into()));
        }
        let (hd, rb, ty) = (self.head_dim, self.row_bytes, self.info.ty);
        // Rows the RAM copy already holds are read there, the rest from the file.
        let ram: &[u8] = self.ram.get().map_or(&[], |c| c.loaded());
        let in_ram = |r: u64| (r as usize + 1) * rb <= ram.len();
        let src = |r: u64| -> &[u8] {
            let at = r as usize * rb;
            if in_ram(r) { &ram[at..at + rb] } else { &bytes[at..at + rb] }
        };
        let bad = || CoreError::Other(format!(
            "cannot decode the PLE table's {ty} rows; check the model file with airun inspect"));
        // Few rows: those in RAM at once, the others with positional reads.
        let few = rows.len() <= PLE_READ_ROWS;
        let away: Vec<usize> = (0..rows.len()).filter(|&i| !in_ram(rows[i])).collect();
        if let Some(a) = self.awake.as_ref().filter(|_| !away.is_empty()) {
            a.used();
        }
        if few && (away.is_empty() || self.few.is_some()) {
            let decode = |src: &[u8], i: usize, out: &mut [f32]|
                airun_gguf::dequant::dequantize(ty, src, hd, &mut out[i * hd..(i + 1) * hd]).map_err(|_| bad());
            if self.read_few(rows, &away, &mut |i, src| decode(src, i, out))? {
                for (i, &r) in rows.iter().enumerate().filter(|&(_, &r)| in_ram(r)) {
                    decode(src(r), i, out)?;
                }
                return Ok(());
            }
            // A failed read falls back to the mapping, which reports its own errors.
        }
        if rows.len() > 64 {
            self.read_ahead(rows);
        }
        let dst = RowsOut(out.as_mut_ptr());
        let ok = self.pool.run(rows.len(), &|i| {
            // SAFETY: row i owns out[i * hd..(i + 1) * hd], checked in bounds above.
            let row = unsafe { dst.row(i, hd) };
            airun_gguf::dequant::dequantize(ty, src(rows[i]), hd, row).is_ok()
        });
        if ok { Ok(()) } else { Err(bad()) }
    }

    /// Reads `rows[i]` for each i of `away` from the file and hands its bytes
    /// to `row`; false if a read failed.
    fn read_few(&self, rows: &[u64], away: &[usize], row: &mut dyn FnMut(usize, &[u8]) -> Result<()>) -> Result<bool> {
        if away.is_empty() {
            return Ok(true);
        }
        let rb = self.row_bytes;
        let at = |i: usize| self.info.file_offset + rows[i] * rb as u64;
        let mut raw = vec![0u8; away.len() * rb];
        let read = match &self.few {
            Some(FewRows::Asked(f)) => {
                if away.len() > 1 {
                    self.read_ahead(rows);
                }
                raw.chunks_exact_mut(rb).zip(away).all(|(buf, &i)| crate::expert_reader::read_exact_at(f, buf, at(i)).is_ok())
            }
            Some(FewRows::Threads(reader)) => reader.read_all(raw.chunks_exact_mut(rb).zip(away)
                .map(|(buf, &i)| (self.info.shard, at(i), buf)).collect()).is_ok(),
            None => false,
        };
        if read {
            for (src, &i) in raw.chunks_exact(rb).zip(away) {
                row(i, src)?;
            }
        }
        Ok(read)
    }
}

pub struct LayerWeights {
    pub device: i32,
    /// Empty on hyper-connection models, whose mixes normalize instead.
    pub attn_norm: DeviceBuffer<f32>,
    pub block: Block,
    pub ffn_norm: DeviceBuffer<f32>,
    pub ffn: FfnWeights,
    /// The mixes before the token mixer and before the feed-forward.
    pub hc: Option<(HcMix, HcMix)>,
    pub ple: Option<PleWeights>,
    /// For a layer whose weights stay in RAM (or on disk), the copies that
    /// stage them into VRAM before it runs on the GPU.
    pub ram_copies: Vec<RamCopy>,
    /// The feed-forward columns kept in RAM (plan::split_ffn); `ffn` then
    /// holds the others.
    pub ffn_cpu: Option<FfnCpu>,
    /// The layer's experts on another GPU.
    pub pool: Option<PoolLayer>,
}

/// The experts of a layer that another GPU holds and computes while the
/// layer's own GPU computes the rest (expert_pool.rs): the ones the routing
/// profile ranks after those that fill that GPU's slots, for good.
pub struct PoolLayer {
    pub device: i32,
    /// How many.
    pub n: usize,
    /// Per gate, up and down: their weights one after another, and the kernels'
    /// table of every expert's address (0 for those not here).
    pub data: [DeviceBuffer<u8>; 3],
    pub table: [DeviceBuffer<u64>; 3],
    /// Per expert, 1 for those here and 2 for the others, which the kernels
    /// skip.
    pub resident: DeviceBuffer<u8>,
}

/// The last intermediate columns of a dense feed-forward, in pinned RAM:
/// rows of gate and up, a column block of down, each a matrix of its own
/// (`ram` set). The CPU multiplies them alongside the GPU's part, whose
/// products add up to the whole feed-forward's; a prompt chunk stages them
/// through `copies` into staging slot `slot` (layers alternate, so one copies
/// while the other runs).
pub struct FfnCpu {
    pub gate: GpuTensor,
    pub up: GpuTensor,
    pub down: GpuTensor,
    pub copies: Vec<RamCopy>,
    pub slot: usize,
}

/// The multi-token-prediction head stored after the main layers
/// (`blk.{n_run}`): a draft model for speculative decoding. It reads the main
/// model's final hidden state and the next token, and predicts the token after.
pub struct MtpWeights {
    /// A full-attention block with a dense feed-forward, in the main layers' form.
    pub layer: LayerWeights,
    /// Projects `[enorm(embedding) | hnorm(hidden)]` back to the model width.
    pub eh_proj: GpuTensor,
    pub enorm: DeviceBuffer<f32>,
    pub hnorm: DeviceBuffer<f32>,
    /// The norm before the shared output head; its output is also the hidden
    /// the next draft step starts from. Empty on a hyper-connection model.
    pub head_norm: DeviceBuffer<f32>,
    /// Qwen4 (qwen4exp): the head's own final mix of the streams
    /// (`nextn.hc_head_*`), in place of `head_norm`. The next draft step
    /// starts from the block's streams, before this mix.
    pub hc_head: Option<HcMix>,
}

/// The loaded model.
pub struct Model {
    pub config: Config,
    pub placement: Placement,
    pub layers: Vec<LayerWeights>,
    /// Shape and type of the embedding table. Its bytes are in `data`, or in
    /// `token_embd_host` when the table stays in RAM (see [`embeds_on_host`]).
    pub token_embd: GpuTensor,
    pub token_embd_host: Option<airun_cuda::PinnedBuffer<u8>>,
    pub output_norm: DeviceBuffer<f32>,
    /// The output projection. When embeddings are tied this is a second copy of
    /// the embedding table on the output device.
    pub output: GpuTensor,
    /// The final hyper-connection mix, which stands in for `output_norm`.
    pub hc_head: Option<HcMix>,
    pub ple_table: Option<PleTable>,
    /// Loaded when the file has one and speculative decoding was asked for.
    pub mtp: Option<MtpWeights>,
    pub total_bytes: u64,
    /// Routing counts that chose the resident experts, updated as the
    /// runtime routes and saved when it is done (see expert_profile).
    pub expert_profile: Option<RefCell<crate::expert_profile::ExpertProfile>>,
    /// Where the MTP draft's learned tokens are kept (see draft_words.rs).
    pub draft_profile: Option<std::path::PathBuf>,
    /// The VRAM that layers kept in RAM are staged through, one per GPU that
    /// runs any (sized by the planner for the largest such layer).
    pub ram_staging: Vec<DeviceBuffer<u8>>,
    /// Two slots of split feed-forward columns per GPU that has them.
    pub ffn_staging: Vec<DeviceBuffer<u8>>,
    /// The allocations the layers' matrices are views into (see LayerArena).
    pub weight_arenas: Vec<Box<DeviceBuffer<u8>>>,
    /// Fetches the layers read from the file ahead of use (--disk-offload).
    pub disk: Option<crate::disk::Prefetcher>,
}

impl Model {
    /// Uploads every weight named by `placement`.
    ///
    /// `progress` is called with (layers done, total) so the caller can show
    /// something during the multi-second upload of a large model.
    pub fn load(
        gguf: &Arc<GgufFile>,
        config: Config,
        placement: Placement,
        streams: &[(i32, Stream)],
        expert_slots: Option<&[usize]>,
        // Experts of each layer kept on the output head's GPU ([`PoolLayer`]);
        // empty without a pool.
        pool: &[usize],
        profile: Option<&crate::expert_profile::ExpertProfile>,
        // Where the MTP head is read from: the model file, a file of its own
        // (see loader::mtp_source), or None to leave it out.
        mtp_src: Option<&Arc<GgufFile>>,
        mut progress: impl FnMut(usize, usize),
    ) -> Result<Self> {
        let stream_for = |dev: i32| -> Result<&Stream> {
            streams
                .iter()
                .find(|(d, _)| *d == dev)
                .map(|(_, s)| s)
                .ok_or_else(|| CoreError::Other(format!("no stream for GPU {dev}")))
        };

        let n_run = config.n_run_layers();
        check_expert_types(gguf, &config, n_run)?;
        let total_steps = n_run + 3;
        let mut done = 0usize;
        let mut total_bytes = 0u64;

        let embed_dev = placement.embedding_device();
        let out_dev = placement.output_device();

        let (token_embd, token_embd_host) = if embeds_on_host(&config) {
            let info = tensor_info(gguf, "token_embd.weight", &config.arch_name)?;
            let bytes = gguf.tensor_bytes(info)?;
            let mut host = airun_cuda::PinnedBuffer::<u8>::new(bytes.len())?;
            host.as_mut_slice().copy_from_slice(bytes);
            let mut t = describe_packed(gguf, "token_embd.weight", embed_dev, &config)?;
            t.data = DeviceBuffer::<u8>::new(embed_dev, 0)?;
            (t, Some(host))
        } else {
            let t = load_packed(gguf, "token_embd.weight", embed_dev, stream_for(embed_dev)?, &config)?;
            total_bytes += t.bytes() as u64;
            (t, None)
        };
        // Each upload's file pages leave the working set as soon as they are
        // on the GPU (GgufFile::release): the load holds one layer of RAM,
        // not the whole model.
        gguf.release("token_embd.");
        done += 1;
        progress(done, total_steps);

        let hc_on = config.hc.is_some();
        let output_norm = if hc_on {
            DeviceBuffer::<f32>::new(out_dev, 0)?
        } else {
            load_f32(gguf, "output_norm.weight", out_dev, stream_for(out_dev)?)?
        };
        let hc_head = if hc_on {
            Some(load_hc_mix(gguf, "output_hc", out_dev, stream_for(out_dev)?, &config, Inject::None)?)
        } else {
            None
        };
        let ple_table = match &config.ple {
            Some(p) => {
                let info = tensor_info(gguf, "per_layer_token_embd.weight", &config.arch_name)?.clone();
                let layout = info.ty.layout().ok_or_else(|| CoreError::UnsupportedTensorType {
                    name: info.name.clone(), ty: info.ty.to_string() })?;
                if info.row_size() as usize != p.head_dim || !airun_gguf::dequant::can_decode(info.ty) {
                    return Err(CoreError::ShapeMismatch {
                        name: info.name.clone(), found: info.dims.clone(), expected: vec![p.head_dim as u64] });
                }
                let row_bytes = p.head_dim / layout.elements as usize * layout.bytes as usize;
                // AIRUN_PLE_MAP=1 reads every gather through the mapping.
                let few = if std::env::var("AIRUN_PLE_MAP").is_ok_and(|v| v.trim() == "1") {
                    None
                } else if cfg!(windows) {
                    crate::expert_reader::ExpertReader::new(&gguf.shard_paths(), PLE_READ_THREADS).ok().map(FewRows::Threads)
                } else {
                    gguf.shard_paths().get(info.shard).and_then(|p| std::fs::File::open(p).ok()).map(|f| {
                        crate::disk::read_ahead(&f, false);
                        FewRows::Asked(f)
                    })
                };
                advise_random(gguf.tensor_bytes(&info)?);
                let scale = global_scale_of(gguf, "per_layer_token_embd.weight");
                let info_shard = info.shard;
                Some(PleTable { file: Arc::clone(gguf), info, row_bytes, head_dim: p.head_dim, scale,
                    pool: crate::gather_pool::GatherPool::new(PLE_READERS), few,
                    gathering: Default::default(), gathered_ms: Default::default(),
                    ram: Default::default(),
                    awake: gguf.shard_paths().get(info_shard).and_then(|p| crate::drive_awake::DriveAwake::new(p)) })
            }
            None => None,
        };
        done += 1;
        progress(done, total_steps);

        // A tied model has no `output.weight`; the embedding table doubles as
        // the projection. When the two live on different GPUs it has to be
        // uploaded twice, which the planner already accounted for.
        let output = if config.tied_embeddings {
            if out_dev == embed_dev {
                GpuTensor {
                    data: DeviceBuffer::<u8>::new(out_dev, 0)?,
                    host_experts: None,
                    mapped: None,
                    ty: token_embd.ty,
                    k: token_embd.k,
                    rows: token_embd.rows,
                    row_bytes: token_embd.row_bytes,
                    expert_stride: 0,
                    n_experts: 1,
                    device: out_dev,
                    global_scale: token_embd.global_scale,
                    expert_scale: None,
                    ram: None,
                }
            } else {
                let t = load_packed(gguf, "token_embd.weight", out_dev, stream_for(out_dev)?, &config)?;
                total_bytes += t.bytes() as u64;
                t
            }
        } else {
            let t = if HEAD_Q8.load(std::sync::atomic::Ordering::Relaxed) {
                load_head_q8(gguf, out_dev, stream_for(out_dev)?, &config)?
            } else {
                load_packed(gguf, "output.weight", out_dev, stream_for(out_dev)?, &config)?
            };
            total_bytes += t.bytes() as u64;
            t
        };
        gguf.release("output");
        gguf.release("token_embd.");
        done += 1;
        progress(done, total_steps);

        // Layers in RAM multiply on the CPU (cpu.rs) unless AIRUN_RAM_ON_GPU=1
        // keeps copying them into VRAM before they run.
        if placement.shards.iter().any(|s| !s.ram_layers.is_empty())
            && !std::env::var("AIRUN_RAM_ON_GPU").is_ok_and(|v| v.trim() != "0") {
            crate::cpu::set_in_use();
        }
        if placement.shards.iter().any(|s| !s.disk_layers.is_empty()) {
            crate::disk::set_in_use();
        }
        let mut ram_staging: Vec<DeviceBuffer<u8>> = Vec::new();
        for dev in placement.devices() {
            let bytes = placement.staging_bytes(dev);
            if bytes > 0 && !ram_staging.iter().any(|b| b.device() == dev) {
                ram_staging.push(DeviceBuffer::<u8>::new(dev, bytes as usize)?);
            }
        }

        // Two layers' worth of feed-forward columns, for split plans.
        let mut ffn_staging: Vec<DeviceBuffer<u8>> = Vec::new();
        for s in &placement.shards {
            if s.ffn_cpu_cols > 0 && s.ffn_stage_bytes > 0 {
                ffn_staging.push(DeviceBuffer::<u8>::new(s.device, s.ffn_stage_bytes as usize / 512 * 256 * 2)?);
                crate::cpu::set_in_use();
            }
        }

        let mut weight_arenas: Vec<Box<DeviceBuffer<u8>>> = Vec::new();
        let mut layers = Vec::with_capacity(n_run);
        // Declared after the arenas and layers, so on an error it drains
        // (Drop) before the memory its copies write is freed.
        let uploads = Uploads::start(&placement.devices());
        for l in 0..n_run {
            let dev = placement
                .device_for_layer(l)
                .ok_or_else(|| CoreError::Other(format!("layer {l} was not placed on any GPU")))?;
            let stream = stream_for(dev)?;
            let name = |suffix: &str| format!("blk.{l}.{suffix}");
            let pool = pool.get(l).copied().unwrap_or(0);
            let mut order = profile.filter(|p| p.knows(l)).map(|p| p.order(l));
            let n_experts = config.moe.as_ref().map_or(0, |m| m.n_experts);
            if pool > 0 && order.is_none() {
                order = Some((0..n_experts).collect());
            }
            if let (Some(order), Some(slots), Some(shares)) =
                (&mut order, expert_slots.map(|s| s[l]), profile.and_then(|p| p.shares(l))) {
                if pool > 0 {
                    rank_pool(order, &shares, slots - expert_spares(slots), pool);
                }
            }
            // A layer kept in RAM: its matrices are pinned host copies, staged
            // one after another into its GPU's staging buffer.
            let on_disk = placement.layer_on_disk(l);
            let staging = placement.layer_in_ram(l).then(|| {
                ram_staging.iter().find(|b| b.device() == dev).map(|b| (b.as_ptr() as u64, b.len()))
            }).flatten();
            // A layer in VRAM takes one allocation for its matrices. Expert
            // stacks manage their own and are left out: a MoE layer's other
            // matrices, one allocation each, wasted 364 MiB of a 16 GB GPU on
            // Qwen4-35B-A3B (289 of them, most 1-2 MiB rounded up to 2-4).
            let arena = if staging.is_none() {
                let prefix = name("");
                let keep = placement.ffn_cpu_cols(dev).map_or(config.ffn_len, |c| config.ffn_len.saturating_sub(c));
                let need: usize = gguf.tensors().iter()
                    .filter(|t| t.name.starts_with(&prefix) && !t.name.contains("_exps.")).map(|t| {
                    let ffn = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].iter().any(|s| t.name.ends_with(s));
                    let bytes = if hc_inject_to_bf16(t) || bf16_exact(gguf, t, bf16_exact_on()) {
                        t.n_elements() as usize * 2
                    } else {
                        t.nbytes as usize
                    };
                    // A fused tensor loads as two parts, each 256-aligned.
                    let parts = if ["attn_qkv_gate.weight", "ssm_beta_alpha.weight", "_down_inject.weight"].iter().any(|s| t.name.ends_with(s)) {
                        2
                    } else {
                        1
                    };
                    (if ffn && config.ffn_len > 0 { bytes / config.ffn_len * keep } else { bytes }) + 256 * parts
                }).sum();
                LayerArena::open(dev, need)
            } else {
                None
            };
            let cursor = std::cell::Cell::new(0usize);
            let copies = RefCell::new(Vec::new());
            let packed = |n: &str| -> Result<GpuTensor> {
                match staging {
                    Some((base, cap)) => {
                        let t = if on_disk {
                            load_disk(gguf, n, dev, &config, base + cursor.get() as u64)?
                        } else {
                            load_ram(gguf, n, dev, &config, base + cursor.get() as u64)?
                        };
                        let len = t.ram.as_ref().map_or(0, |r| r.host.len());
                        if cursor.get() + len > cap {
                            return Err(CoreError::Other(format!(
                                "layer {l} does not fit the {} staging buffer planned for it; this is a bug",
                                airun_cuda::human_bytes(cap as u64))));
                        }
                        if let Some(r) = &t.ram {
                            let sanitize = r.host.on_disk() && t.ty == airun_gguf::GgmlType::NVFP4
                                && airun_cuda::ops::fp4_supported();
                            copies.borrow_mut().push(RamCopy {
                                host: r.host.as_slice().as_ptr() as usize,
                                dev: r.staged,
                                bytes: len,
                                nvfp4_blocks: if sanitize { len / 36 } else { 0 },
                                on_disk: r.host.on_disk(),
                            });
                        }
                        cursor.set(cursor.get() + len.div_ceil(256) * 256);
                        Ok(t)
                    }
                    None => load_bf16_exact(gguf, n, dev, stream, &config, bf16_exact_on()),
                }
            };

            let block = match config.layer_kind(l) {
                LayerKind::Attention => Block::Attention(AttentionWeights {
                    q: packed(&name("attn_q.weight"))?,
                    k: packed(&name("attn_k.weight"))?,
                    v: packed(&name("attn_v.weight"))?,
                    output: packed(&name("attn_output.weight"))?,
                    q_norm: load_f32_optional(gguf, &name("attn_q_norm.weight"), dev, stream)?,
                    k_norm: load_f32_optional(gguf, &name("attn_k_norm.weight"), dev, stream)?,
                    indexer: match &config.indexer {
                        Some(ix) if ix.ratio(l) > 0 => Some(IndexerWeights {
                            q: packed(&name("indexer.q_proj.weight"))?,
                            k: packed(&name("indexer.k_proj.weight"))?,
                            q_norm: load_f32(gguf, &name("indexer.q_norm.weight"), dev, stream)?,
                            k_norm: load_f32(gguf, &name("indexer.k_norm.weight"), dev, stream)?,
                        }),
                        _ => None,
                    },
                }),
                LayerKind::LinearAttention => Block::Linear(LinearAttentionWeights {
                    qkv: packed(&name("attn_qkv.weight"))?,
                    gate: packed(&name("attn_gate.weight"))?,
                    conv1d: load_f32(gguf, &name("ssm_conv1d.weight"), dev, stream)?,
                    a_log: load_delta_decay_coeff(gguf, &name("ssm_a"), dev, stream)?,
                    dt_bias: load_f32(gguf, &name("ssm_dt.bias"), dev, stream)?,
                    alpha: packed(&name("ssm_alpha.weight"))?,
                    beta: packed(&name("ssm_beta.weight"))?,
                    norm: load_f32(gguf, &name("ssm_norm.weight"), dev, stream)?,
                    out: packed(&name("ssm_out.weight"))?,
                }),
            };

            let mut ffn_cpu = None;
            let ffn = if config.moe.is_some() {
                let shared = if gguf.tensor(&name("ffn_gate_shexp.weight")).is_some() {
                    Some(SharedExpert {
                        router: packed(&name("ffn_gate_inp_shexp.weight"))?,
                        gate: packed(&name("ffn_gate_shexp.weight"))?,
                        up: packed(&name("ffn_up_shexp.weight"))?,
                        down: packed(&name("ffn_down_shexp.weight"))?,
                    })
                } else {
                    None
                };
                FfnWeights::Moe {
                    router: packed(&name("ffn_gate_inp.weight"))?,
                    gate_exps: load_cached(gguf, &name("ffn_gate_exps.weight"), dev, stream, &config, expert_slots.map(|s| s[l]),
                        order.as_deref(), pool)?,
                    up_exps: load_cached(gguf, &name("ffn_up_exps.weight"), dev, stream, &config, expert_slots.map(|s| s[l]),
                        order.as_deref(), pool)?,
                    down_exps: load_cached(gguf, &name("ffn_down_exps.weight"), dev, stream, &config, expert_slots.map(|s| s[l]),
                        order.as_deref(), pool)?,
                    shared,
                }
            } else if let (Some(cols), None) = (placement.ffn_cpu_cols(dev).filter(|&c| c > 0), staging) {
                let buf = ffn_staging.iter().find(|b| b.device() == dev).ok_or_else(|| CoreError::Other(
                    "split feed-forward without a staging buffer; this is a bug".into()))?;
                let slot = l % 2;
                let base = buf.as_ptr() as u64 + (slot * buf.len() / 2) as u64;
                let (gate, up, down, cpu) = load_ffn_split(gguf, l, dev, stream, &config, cols, base, buf.len() / 2)?;
                ffn_cpu = Some(FfnCpu { slot, ..cpu });
                FfnWeights::Dense { gate, up, down }
            } else {
                FfnWeights::Dense {
                    gate: packed(&name("ffn_gate.weight"))?,
                    up: packed(&name("ffn_up.weight"))?,
                    down: packed(&name("ffn_down.weight"))?,
                }
            };

            let empty = || DeviceBuffer::<f32>::new(dev, 0);
            let w = LayerWeights {
                device: dev,
                attn_norm: if hc_on { empty()? } else { load_f32(gguf, &name("attn_norm.weight"), dev, stream)? },
                block,
                ffn_norm: if hc_on {
                    empty()?
                } else {
                    load_f32(gguf, &name(&format!("{}.weight", config.ffn_norm_name)), dev, stream)?
                },
                ffn,
                hc: if hc_on {
                    Some((load_hc_mix(gguf, &name("hc_attn"), dev, stream, &config, Inject::AsStored)?,
                          load_hc_mix(gguf, &name("hc_ffn"), dev, stream, &config, Inject::AsStored)?))
                } else {
                    None
                },
                ple: match &config.ple {
                    Some(p) if p.layer == l => Some(PleWeights {
                        key: packed(&name("ple_key.weight"))?,
                        value: packed(&name("ple_value.weight"))?,
                        norm_key: load_f32(gguf, &name("ple_norm_key.weight"), dev, stream)?,
                        norm_query: load_f32(gguf, &name("ple_norm_query.weight"), dev, stream)?,
                        norm_conv: load_f32(gguf, &name("ple_norm_conv.weight"), dev, stream)?,
                        conv: load_f32(gguf, &name("ple_conv1d.weight"), dev, stream)?,
                    }),
                    _ => None,
                },
                ram_copies: copies.into_inner(),
                ffn_cpu,
                pool: match (&order, expert_slots.map(|s| s[l])) {
                    (Some(order), Some(slots)) if pool > 0 => Some(load_pool(gguf, l, out_dev, stream_for(out_dev)?,
                        &order[pool_ranks(slots, pool)], n_experts)?),
                    _ => None,
                },
            };
            total_bytes += layer_bytes(&w);
            total_bytes += w.pool.as_ref().map_or(0, |p| p.data.iter().map(|d| d.len()).sum::<usize>()) as u64;
            layers.push(w);
            if let Some(a) = arena {
                weight_arenas.push(a.close());
            }
            gguf.release(&format!("blk.{l}."));

            done += 1;
            progress(done, total_steps);
        }
        uploads.finish()?;

        // Verify the shapes actually match what the metadata promised. A file
        // whose header and tensors disagree would otherwise produce garbage.
        validate_shapes(&config, &layers, &token_embd)?;

        let mtp = if let Some(src) = mtp_src {
            let m = load_mtp_weights(src, &config, out_dev, stream_for(out_dev)?)?;
            total_bytes += layer_bytes(&m.layer) + m.eh_proj.bytes() as u64;
            Some(m)
        } else {
            None
        };

        for (_, s) in streams {
            s.synchronize()?;
        }

        // The layers read from the file, in run order, with their ranges.
        let disk_layers: Vec<(usize, Vec<(usize, usize)>)> = layers.iter().enumerate()
            .filter(|(l, _)| placement.layer_on_disk(*l))
            .map(|(l, w)| (l, w.ram_copies.iter().filter(|c| c.on_disk).map(|c| (c.host, c.bytes)).collect()))
            .collect();
        let disk = (!disk_layers.is_empty()).then(|| crate::disk::Prefetcher::new(gguf, disk_layers));

        Ok(Self {
            config,
            placement,
            layers,
            token_embd,
            token_embd_host,
            output_norm,
            output,
            hc_head,
            ple_table,
            mtp,
            total_bytes,
            expert_profile: None,
            draft_profile: None,
            ram_staging,
            ffn_staging,
            weight_arenas,
            disk,
        })
    }

    /// Where the embedding kernel on `device` reads the table.
    pub fn embedding_ptr(&self, device: i32) -> Result<*const std::ffi::c_void> {
        match &self.token_embd_host {
            Some(host) => Ok(host.device_ptr(device)?),
            None => Ok(self.token_embd.data.as_ptr()),
        }
    }

    /// The tensor used for the final projection to logits.
    pub fn output_tensor(&self) -> &GpuTensor {
        if self.config.tied_embeddings && self.output.data.is_empty() {
            &self.token_embd
        } else {
            &self.output
        }
    }
}

/// Whether a mix has an inject matrix, and as what it is loaded.
#[derive(Clone, Copy, PartialEq)]
enum Inject {
    None,
    /// See [`load_hc_inject`].
    AsStored,
    /// BF16 whatever the file has: 40 KB that a mix of a few tokens then takes
    /// in its three launches (kernels/hc_mix.cu). For the MTP head, whose
    /// drafts the model checks.
    Bf16,
}

/// `<prefix>_norm/_down/_up/_inject.weight`.
fn load_hc_mix(gguf: &Arc<GgufFile>, prefix: &str, dev: i32, stream: &Stream, config: &Config,
    inject: Inject) -> Result<HcMix> {
    Ok(HcMix {
        norm: load_f32(gguf, &format!("{prefix}_norm.weight"), dev, stream)?,
        down: load_hc_matrix(gguf, &format!("{prefix}_down.weight"), dev, stream, config)?,
        up: load_hc_matrix(gguf, &format!("{prefix}_up.weight"), dev, stream, config)?,
        inject: match inject {
            Inject::None => None,
            how => Some(load_hc_inject(gguf, &format!("{prefix}_inject.weight"), dev, stream, config,
                how == Inject::Bf16)?),
        },
    })
}

/// A hyper-connection inject matrix (`hc` rows of `hc * d`), converted to
/// BF16 at load when stored quantized: a mix of a few tokens (decode, MTP
/// verify and drafts) then takes it inside its norm's launch
/// (rmsnorm_grouped_fused_kernel reads BF16) instead of a four-row matvec of
/// its own and two quantizes, 80 launches a token on Qwen4-35B-A3B NVFP4,
/// whose injects are Q6_K. Off unless AIRUN_HC_INJECT_BF16=1: on that model,
/// with AIRUN_BF16_EXACT=1 too, plain decode stayed level and perplexity
/// held, but the MTP drafts were accepted about a fifth less often
/// (`--draft 3`), for a cause not yet found.
fn load_hc_inject(gguf: &Arc<GgufFile>, name: &str, dev: i32, stream: &Stream, config: &Config, bf16: bool)
    -> Result<GpuTensor> {
    let info = tensor_info(gguf, name, &config.arch_name)?;
    if info.ty == airun_gguf::GgmlType::BF16 || !(bf16 || hc_inject_to_bf16(info)) {
        return load_packed(gguf, name, dev, stream, config);
    }
    requantize(gguf, info, airun_gguf::GgmlType::BF16, 1.0, dev, stream)
        .or_else(|_| load_packed(gguf, name, dev, stream, config))
}

/// An F32 matrix whose every value is a BF16 (a converter widened a BF16
/// checkpoint), uploaded as BF16: the same values in half the bytes, which a
/// decode reads with a kernel that keeps every lane busy (the F32 one gave a
/// 2048-wide row's 64 groups to 128 threads). Taken for the MoE router and the
/// delta-net alpha projection. Off unless AIRUN_BF16_EXACT=1 (see
/// [`load_hc_inject`] for why).
fn load_bf16_exact(gguf: &Arc<GgufFile>, name: &str, dev: i32, stream: &Stream, config: &Config, on: bool)
    -> Result<GpuTensor> {
    let info = tensor_info(gguf, name, &config.arch_name)?;
    if !bf16_exact(gguf, info, on) {
        return load_packed(gguf, name, dev, stream, config);
    }
    let src = gguf.tensor_bytes(info)?;
    let half: Vec<u8> = src.chunks_exact(4).flat_map(|b| [b[2], b[3]]).collect();
    gguf.release_bytes(src);
    let (k, rows) = (info.row_size() as usize, info.n_rows() as usize);
    Ok(GpuTensor {
        data: upload_packed(dev, &half, stream)?,
        host_experts: None,
        mapped: None,
        ty: airun_gguf::GgmlType::BF16,
        k,
        rows,
        row_bytes: 2 * k,
        expert_stride: 0,
        n_experts: 1,
        device: dev,
        global_scale: 1.0,
        expert_scale: None,
        ram: None,
    })
}

/// Whether [`load_bf16_exact`] takes this tensor: a 2-D F32 matrix of one of
/// the names it serves, each value's low 16 bits zero.
fn bf16_exact(gguf: &GgufFile, info: &airun_gguf::TensorInfo, on: bool) -> bool {
    if !on || info.ty != airun_gguf::GgmlType::F32 || info.dims.len() != 2 || info.row_size() % 8 != 0
        || !["ffn_gate_inp.weight", "ssm_alpha.weight"].iter().any(|s| info.name.ends_with(s)) {
        return false;
    }
    let Ok(src) = gguf.tensor_bytes(info) else { return false };
    src.chunks_exact(4).all(|b| b[0] == 0 && b[1] == 0)
}

/// AIRUN_BF16_EXACT=1: [`load_bf16_exact`] for the layers' matrices.
fn bf16_exact_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_BF16_EXACT").is_ok_and(|v| v.trim() == "1"))
}

/// Whether [`load_hc_inject`] converts this tensor to BF16 (the layer arena
/// counts it at that size).
fn hc_inject_to_bf16(info: &airun_gguf::TensorInfo) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_HC_INJECT_BF16").is_ok_and(|v| v.trim() == "1"))
        && info.name.ends_with("_inject.weight") && !info.name.ends_with("_down_inject.weight")
        && info.ty != airun_gguf::GgmlType::BF16 && info.dims.len() == 2
}

/// A hyper-connection mix matrix; a BF16 one is converted to Q8_0 at load:
/// half the bytes read every token, four per layer. On Qwen4 Flash-Next (one
/// RTX 3060) 29.8 -> 30.35 tok/s, perplexity 3.96 either way (exact f32 path
/// 3.95). AIRUN_HC_Q8=0 keeps them BF16.
fn load_hc_matrix(gguf: &Arc<GgufFile>, name: &str, dev: i32, stream: &Stream, config: &Config) -> Result<GpuTensor> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("AIRUN_HC_Q8").map_or(true, |v| v.trim() != "0"));
    let info = tensor_info(gguf, name, &config.arch_name)?;
    let k = info.row_size() as usize;
    if !on || info.ty != airun_gguf::GgmlType::BF16 || k % 32 != 0 || info.dims.len() != 2 {
        return load_packed(gguf, name, dev, stream, config);
    }
    let src: Vec<f32> = gguf.tensor_bytes(info)?.chunks_exact(2)
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect();
    let mut q = Vec::new();
    airun_gguf::quantize(airun_gguf::GgmlType::Q8_0, &src, k, &mut q)
        .map_err(|e| CoreError::Other(format!("cannot convert {name} to Q8_0 ({e}); set AIRUN_HC_Q8=0 to keep it BF16")))?;
    let rows = info.n_rows() as usize;
    Ok(GpuTensor {
        data: upload_packed(dev, &q, stream)?,
        host_experts: None,
        mapped: None,
        ty: airun_gguf::GgmlType::Q8_0,
        k,
        rows,
        row_bytes: k / 32 * 34,
        expert_stride: 0,
        n_experts: 1,
        device: dev,
        global_scale: 1.0,
        expert_scale: None,
        ram: None,
    })
}

fn hc_bytes(m: &HcMix) -> usize {
    m.down.bytes() + m.up.bytes() + m.inject.as_ref().map_or(0, |t| t.bytes())
}

fn layer_bytes(w: &LayerWeights) -> u64 {
    let block = match &w.block {
        Block::Attention(a) => a.q.bytes() + a.k.bytes() + a.v.bytes() + a.output.bytes(),
        Block::Linear(l) => {
            l.qkv.bytes() + l.gate.bytes() + l.alpha.bytes() + l.beta.bytes() + l.out.bytes()
        }
    };
    let ffn = match &w.ffn {
        FfnWeights::Dense { gate, up, down } => gate.bytes() + up.bytes() + down.bytes(),
        FfnWeights::Moe {
            router,
            gate_exps,
            up_exps,
            down_exps,
            shared,
        } => {
            router.bytes()
                + gate_exps.bytes()
                + up_exps.bytes()
                + down_exps.bytes()
                + shared.as_ref().map_or(0, |s| {
                    s.router.bytes() + s.gate.bytes() + s.up.bytes() + s.down.bytes()
                })
        }
    };
    let hc = w.hc.as_ref().map_or(0, |(a, f)| hc_bytes(a) + hc_bytes(f));
    let ple = w.ple.as_ref().map_or(0, |p| p.key.bytes() + p.value.bytes());
    (block + ffn + hc + ple) as u64
}

fn tensor_info<'a>(gguf: &'a GgufFile, name: &str, arch: &str) -> Result<&'a TensorInfo> {
    gguf.tensor(name).ok_or_else(|| CoreError::MissingTensor {
        name: name.to_string(),
        arch: arch.to_string(),
    })
}

/// Uploads a tensor in its packed form.
///
/// A three-dimensional tensor is an expert stack: the trailing axis indexes
/// experts, and `rows` becomes the per-expert row count.
/// Whether this file's MTP head is one the runtime can draft with: a single
/// head whose block is attention with a dense feed-forward (Qwen3.5/3.8
/// dense). The MoE heads of the A3B models are not wired up yet.
/// A file runs MTP speculative decoding when it declares exactly one draft
/// head (`nextn_predict_layers == 1`), the head is a layer the runtime can
/// execute (a hybrid block: dense and MoE hybrids both qualify, the MoE head
/// running through the same expert path as the other layers), and the head's
/// tensors are actually present in the file. That last check matters: some
/// converters keep the `nextn_predict_layers` metadata while stripping the
/// head weights, and loading would then fail on a missing tensor. The
/// `nextn.eh_proj` input projection is the head's signature tensor.
///
/// The head is block `n_run_layers()`: `block_count` counts it, so it is the
/// last block, not one past it.
///
/// Qwen4's head (qwen4exp) reads the main model's streams (`nextn.hnorm`
/// over all of them, `eh_proj` per stream) and mixes its own out through
/// `nextn.hc_head_*` before the shared output head.
pub fn mtp_supported(gguf: &GgufFile, config: &Config) -> bool {
    config.nextn_predict_layers == 1 && config.is_hybrid() && mtp_head_present(gguf, config)
        && config.hc.is_none_or(|_| gguf.tensor(&format!("blk.{}.nextn.hc_head_norm.weight", config.n_run_layers()))
            .is_some())
}

/// Bytes of the MTP head's own tensors (block `n_run_layers()`) in `src`; a
/// head file's copies of the embedding and output are not loaded.
pub fn mtp_head_bytes(src: &GgufFile, config: &Config) -> u64 {
    let prefix = format!("blk.{}.", config.n_run_layers());
    // As the head goes to VRAM: FP8 matrices and 16/32-bit experts as Q8_0.
    src.tensors().iter().filter(|t| t.name.starts_with(&prefix)).map(|t| {
        if t.ty == airun_gguf::GgmlType::F8_E4M3 || mtp_experts_q8(src, t) { t.n_elements() / 32 * 34 } else { t.nbytes }
    }).sum()
}

/// Whether one of the MTP head's expert stacks goes to VRAM as Q8_0: stored
/// in 16 or 32 bits, without scales. Qwen4-35B-A3B's NVFP4 export keeps its
/// head's experts in BF16 (1.6 GB), which a prompt chunk could only read
/// through the fp16 grouped kernels; as Q8_0 they take the integer ones, in
/// about half the VRAM. The head only drafts what the model then verifies,
/// so the rounding can cost an accepted draft, never a wrong token.
/// AIRUN_NO_MTP_Q8=1 keeps them as stored.
pub fn mtp_experts_q8(src: &GgufFile, info: &airun_gguf::TensorInfo) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("AIRUN_NO_MTP_Q8").is_ok_and(|v| v.trim() == "1"))
        && matches!(info.ty, airun_gguf::GgmlType::BF16 | airun_gguf::GgmlType::F16 | airun_gguf::GgmlType::F32)
        && info.dims.len() == 3 && info.row_size() % 32 == 0
        && info.name.strip_suffix(".weight").is_some_and(|b| src.tensor(&format!("{b}.scale")).is_none())
}

/// VRAM speculative decoding allocates once it starts (runtime::spec), on
/// top of the head and its cache: the head's input rows, the verify's
/// logits, the delta-net stash for every slot's verified rows, the batched
/// verify's logits, and room for the graphs. Left out of the plan, the fast
/// GPU (filled to its budget when it holds the output head) ran ~125 MiB
/// over on the 27B with --parallel 4, and Windows began paging VRAM: steps
/// went from 110 to 400 ms.
pub fn spec_scratch_bytes(config: &Config, batch: usize, draft: usize) -> u64 {
    let slots = config.slots.max(1) as u64;
    let rows = draft as u64 + 1;
    let (d, vocab) = (config.n_embd as u64, config.vocab_size as u64);
    let f = std::mem::size_of::<f32>() as u64;
    // The hidden rows (h) are every stream on a hyper-connection model.
    let hw = d * config.hc.as_ref().map_or(1, |h| h.count) as u64;
    let head_rows = batch as u64 * (3 * d + hw) * f;
    // What plain batched steps leave each slot's head to catch up on (8 rows,
    // spec::HEAD_LAG).
    let behind = slots * 8 * hw * f;
    let logits = rows * vocab * f + slots * (vocab + hw) * f;
    let batched = if slots > 1 { slots * rows * vocab * f } else { 0 };
    // Sparse sampling's top-k: up to 64 chunks of 64 (value, index) pairs a
    // row, and the 64 that survive.
    let topk = rows * 65 * 64 * 2 * f;
    // The delta-net stash and the verify's attention scratch sit on every
    // GPU: spec_stash_bytes per layer, plan::scratch_bytes per device.
    head_rows + behind + logits + batched + topk + (32 << 20)
}

/// The delta-net stash one linear-attention layer keeps for a speculative
/// verify (every slot's verified rows), on that layer's GPU, and the updates
/// its state takes late.
pub fn spec_stash_bytes(config: &Config, draft: usize) -> u64 {
    config.ssm.as_ref().map_or(0, |ssm| {
        let per_row = (ssm.qkv_dim() + 2 * ssm.k_dim() + ssm.v_dim() + 2 * ssm.n_v_heads) as u64 * 4;
        config.slots.max(1) as u64 * (draft as u64 + 1) * per_row + crate::runtime::late_state_bytes(ssm)
    })
}

/// Whether the file carries the MTP head's weights (see [`mtp_supported`]).
pub fn mtp_head_present(gguf: &GgufFile, config: &Config) -> bool {
    gguf.tensor(&format!("blk.{}.nextn.eh_proj.weight", config.n_run_layers())).is_some()
}

fn load_mtp_weights(gguf: &Arc<GgufFile>, config: &Config, dev: i32, stream: &Stream) -> Result<MtpWeights> {
    let l = config.n_run_layers();
    let name = |suffix: &str| format!("blk.{l}.{suffix}");
    // Qwen4's head is a hyper-connection block like the others: its mixes
    // take the place of the norms.
    let hc_on = config.hc.is_some();
    let empty = || DeviceBuffer::<f32>::new(dev, 0);
    let layer = LayerWeights {
        device: dev,
        attn_norm: if hc_on { empty()? } else { load_f32(gguf, &name("attn_norm.weight"), dev, stream)? },
        block: Block::Attention(AttentionWeights {
            q: load_packed(gguf, &name("attn_q.weight"), dev, stream, config)?,
            k: load_packed(gguf, &name("attn_k.weight"), dev, stream, config)?,
            v: load_packed(gguf, &name("attn_v.weight"), dev, stream, config)?,
            output: load_packed(gguf, &name("attn_output.weight"), dev, stream, config)?,
            q_norm: load_f32_optional(gguf, &name("attn_q_norm.weight"), dev, stream)?,
            k_norm: load_f32_optional(gguf, &name("attn_k_norm.weight"), dev, stream)?,
            indexer: match &config.indexer {
                Some(ix) if ix.ratio(l) > 0 => Some(IndexerWeights {
                    q: load_packed(gguf, &name("indexer.q_proj.weight"), dev, stream, config)?,
                    k: load_packed(gguf, &name("indexer.k_proj.weight"), dev, stream, config)?,
                    q_norm: load_f32(gguf, &name("indexer.q_norm.weight"), dev, stream)?,
                    k_norm: load_f32(gguf, &name("indexer.k_norm.weight"), dev, stream)?,
                }),
                _ => None,
            },
        }),
        ffn_norm: if hc_on {
            empty()?
        } else {
            load_f32(gguf, &name(&format!("{}.weight", config.ffn_norm_name)), dev, stream)?
        },
        // A MoE model's head is a MoE block too; its experts all stay on the
        // GPU (the planner counted the whole head with the output device).
        ffn: if config.moe.is_some() {
            let shared = if gguf.tensor(&name("ffn_gate_shexp.weight")).is_some() {
                Some(SharedExpert {
                    router: load_packed(gguf, &name("ffn_gate_inp_shexp.weight"), dev, stream, config)?,
                    gate: load_packed(gguf, &name("ffn_gate_shexp.weight"), dev, stream, config)?,
                    up: load_packed(gguf, &name("ffn_up_shexp.weight"), dev, stream, config)?,
                    down: load_packed(gguf, &name("ffn_down_shexp.weight"), dev, stream, config)?,
                })
            } else {
                None
            };
            let experts = |suffix: &str| -> Result<GpuTensor> {
                let n = name(suffix);
                match gguf.tensor(&n) {
                    Some(info) if mtp_experts_q8(gguf, info) => {
                        requantize(gguf, info, airun_gguf::GgmlType::Q8_0, 1.0, dev, stream).map_err(|_| {
                            CoreError::Other(format!("could not requantize {n} to Q8_0; run with \
                                AIRUN_NO_MTP_Q8=1 to keep the MTP head's experts as stored"))
                        })
                    }
                    _ => load_packed(gguf, &n, dev, stream, config),
                }
            };
            FfnWeights::Moe {
                // An F32 router took ~35 us of a draft's ~620, a BF16 one ~8.
                router: load_bf16_exact(gguf, &name("ffn_gate_inp.weight"), dev, stream, config, true)?,
                gate_exps: experts("ffn_gate_exps.weight")?,
                up_exps: experts("ffn_up_exps.weight")?,
                down_exps: experts("ffn_down_exps.weight")?,
                shared,
            }
        } else {
            FfnWeights::Dense {
                gate: load_packed(gguf, &name("ffn_gate.weight"), dev, stream, config)?,
                up: load_packed(gguf, &name("ffn_up.weight"), dev, stream, config)?,
                down: load_packed(gguf, &name("ffn_down.weight"), dev, stream, config)?,
            }
        },
        hc: if hc_on {
            Some((load_hc_mix(gguf, &name("hc_attn"), dev, stream, config, Inject::Bf16)?,
                  load_hc_mix(gguf, &name("hc_ffn"), dev, stream, config, Inject::Bf16)?))
        } else {
            None
        },
        ple: None,
        ram_copies: Vec::new(),
        ffn_cpu: None,
        pool: None,
    };
    let hc_head = if hc_on {
        Some(load_hc_mix(gguf, &name("nextn.hc_head"), dev, stream, config, Inject::None)?)
    } else {
        None
    };
    let head_norm = if hc_on {
        empty()?
    } else if gguf.tensor(&name("nextn.shared_head_norm.weight")).is_some() {
        load_f32(gguf, &name("nextn.shared_head_norm.weight"), dev, stream)?
    } else {
        load_f32(gguf, "output_norm.weight", dev, stream)?
    };
    Ok(MtpWeights {
        layer,
        eh_proj: load_packed(gguf, &name("nextn.eh_proj.weight"), dev, stream, config)?,
        enorm: load_f32(gguf, &name("nextn.enorm.weight"), dev, stream)?,
        hnorm: load_f32(gguf, &name("nextn.hnorm.weight"), dev, stream)?,
        head_norm,
        hc_head,
    })
}

/// Whether the token embedding table stays in pinned RAM instead of VRAM, as
/// llama.cpp keeps it. A decode step reads one row (3.5 KiB for a 5120-wide
/// Q5_K table) over PCIe, while the table itself is ~0.8 GiB of VRAM on a
/// 250k vocabulary -- enough to decide whether a 27B fits one 16 GB card. A
/// tied table is also the output projection, which reads all of it every
/// token, so that one stays on the GPU. AIRUN_EMBED_ON_GPU=1 keeps it there.
pub fn embeds_on_host(config: &Config) -> bool {
    !config.tied_embeddings && std::env::var("AIRUN_EMBED_ON_GPU").map_or(true, |v| v.trim() == "0")
}

/// A tensor's shape and type, with an empty device buffer.
fn describe_packed(gguf: &Arc<GgufFile>, name: &str, device: i32, config: &Config) -> Result<GpuTensor> {
    let info = tensor_info(gguf, name, &config.arch_name)?;
    let k = info.row_size() as usize;
    let layout = info.ty.layout().ok_or_else(|| CoreError::UnsupportedTensorType {
        name: name.to_string(),
        ty: info.ty.to_string(),
    })?;
    Ok(GpuTensor {
        data: DeviceBuffer::<u8>::new(device, 0)?,
        host_experts: None,
        mapped: None,
        ty: info.ty,
        k,
        rows: info.n_rows() as usize,
        row_bytes: (k / layout.elements as usize) * layout.bytes as usize,
        expert_stride: 0,
        n_experts: 1,
        device,
        global_scale: global_scale_of(gguf, name),
        expert_scale: None,
        ram: None,
    })
}

thread_local! {
    /// The allocation the layer being loaded carves its matrices from, and
    /// how much of it is taken (see [`LayerArena`]).
    static ARENA: RefCell<Option<(*const DeviceBuffer<u8>, usize)>> = const { RefCell::new(None) };
}

/// One VRAM allocation for all of a layer's packed matrices while it loads:
/// cudaMalloc rounds each large allocation up to 2 MiB, which over a 27B
/// model's ~500 matrices was some 300 MiB of VRAM that held no weight. Clears
/// the thread's arena on drop, so a failed load leaves no dangling one.
struct LayerArena(Box<DeviceBuffer<u8>>);

impl LayerArena {
    /// None when the allocation fails: the matrices then allocate their own.
    fn open(device: i32, bytes: usize) -> Option<Self> {
        let size = bytes.div_ceil(2 << 20) * (2 << 20);
        let buf = match DeviceBuffer::<u8>::new(device, size) {
            Ok(b) => Box::new(b),
            Err(_) => {
                // SAFETY: only reads and resets the runtime's last-error slot.
                unsafe { airun_cuda::ffi::airun_clear_error() };
                return None;
            }
        };
        ARENA.with(|a| *a.borrow_mut() = Some((&*buf as *const _, 0)));
        Some(Self(buf))
    }

    fn close(self) -> Box<DeviceBuffer<u8>> {
        ARENA.with(|a| *a.borrow_mut() = None);
        // SAFETY: moves the box out; Drop is skipped, the arena already cleared.
        let me = std::mem::ManuallyDrop::new(self);
        unsafe { std::ptr::read(&me.0) }
    }
}

impl Drop for LayerArena {
    fn drop(&mut self) {
        ARENA.with(|a| *a.borrow_mut() = None);
    }
}

/// `bytes` of packed weights in VRAM: out of the open [`LayerArena`] when it
/// is on this device and has the room, else an allocation of their own.
/// Uploads of mapped weights during [`Model::load`], one thread per GPU:
/// each copy from the file mapping is pageable, so it holds its thread until
/// it lands, and one thread loaded the GPUs one after the other. 27B on two
/// 5060 Ti, the second behind PCIe x1: 6.4 GB in 4.6 s, then 8.6 GB in 9.3 s.
/// AIRUN_SERIAL_UPLOAD=1 keeps them on the loading thread.
struct Uploads {
    workers: Vec<(i32, std::sync::mpsc::Sender<UploadJob>, std::thread::JoinHandle<Result<()>>)>,
}

struct UploadJob {
    /// Keeps the mapping `src` points into alive.
    file: Arc<GgufFile>,
    src: *const u8,
    dst: *mut std::ffi::c_void,
    bytes: usize,
    sanitize: bool,
}

// SAFETY: `src` stays valid while `file` is held; `dst` is device memory the
// loading thread does not touch until Uploads::finish has joined the worker.
unsafe impl Send for UploadJob {}

thread_local! {
    /// The running load's workers (Uploads::start), to which upload_mapped
    /// hands its copies.
    static UPLOADS: RefCell<Vec<(i32, std::sync::mpsc::Sender<UploadJob>)>> = const { RefCell::new(Vec::new()) };
}

impl Uploads {
    fn start(devices: &[i32]) -> Self {
        let serial = std::env::var("AIRUN_SERIAL_UPLOAD").is_ok_and(|v| v.trim() != "0");
        let mut workers = Vec::new();
        for &dev in devices.iter().filter(|_| !serial && devices.len() > 1) {
            let (tx, rx) = std::sync::mpsc::channel::<UploadJob>();
            let handle = std::thread::spawn(move || -> Result<()> {
                airun_cuda::device::set_device(dev)?;
                let stream = Stream::new(dev)?;
                // Two pinned blocks: the CPU fills one from the mapping while
                // the other crosses the bus (a pageable copy does one, then the
                // other). Without them, a plain pageable copy.
                const BLOCK: usize = 16 << 20;
                let mut pinned: Vec<airun_cuda::PinnedBuffer<u8>> = (0..2)
                    .map_while(|_| airun_cuda::PinnedBuffer::<u8>::new(BLOCK).ok()).collect();
                if pinned.len() < 2 {
                    pinned.clear();
                    // SAFETY: only reads and resets the runtime's last-error slot.
                    unsafe { airun_cuda::ffi::airun_clear_error() };
                }
                for job in rx {
                    // SAFETY: see UploadJob.
                    let src = unsafe { std::slice::from_raw_parts(job.src, job.bytes) };
                    if pinned.is_empty() {
                        airun_cuda::copy_h2d(job.dst, src.as_ptr().cast(), job.bytes, &stream)?;
                    } else {
                        for (k, part) in src.chunks(BLOCK).enumerate() {
                            let buf = &mut pinned[k % 2];
                            // The block's previous copy (two back) ended at
                            // the last synchronize.
                            buf.as_mut_slice()[..part.len()].copy_from_slice(part);
                            stream.synchronize()?;
                            airun_cuda::copy_h2d(job.dst.wrapping_byte_add(k * BLOCK), buf.as_raw(), part.len(),
                                &stream)?;
                        }
                    }
                    if job.sanitize {
                        airun_cuda::ops::nvfp4_sanitize(job.dst, job.bytes / 36, &stream)?;
                    }
                    stream.synchronize()?;
                    job.file.release_bytes(src);
                }
                Ok(())
            });
            UPLOADS.with(|u| u.borrow_mut().push((dev, tx.clone())));
            workers.push((dev, tx, handle));
        }
        Self { workers }
    }

    /// Waits for every queued copy; the first that failed is the error.
    fn finish(mut self) -> Result<()> {
        self.drain()
    }

    fn drain(&mut self) -> Result<()> {
        UPLOADS.with(|u| u.borrow_mut().clear());
        let mut first = Ok(());
        for (_, tx, handle) in self.workers.drain(..) {
            drop(tx);
            let done = handle.join().unwrap_or_else(|_| Err(CoreError::Other(
                "a weight upload thread panicked; run the load again".into())));
            if first.is_ok() {
                first = done;
            }
        }
        first
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

/// A mapped tensor's bytes into the layer arena on `device`, by that GPU's
/// upload thread when one runs (the copy lands by Uploads::finish), else
/// here. `sanitize` zeroes NVFP4 0x7F run scales after it lands.
fn upload_mapped(gguf: &Arc<GgufFile>, device: i32, bytes: &[u8], sanitize: bool, stream: &Stream)
    -> Result<DeviceBuffer<u8>> {
    let tx = UPLOADS.with(|u| u.borrow().iter().find(|w| w.0 == device).map(|w| w.1.clone()));
    if let Some(tx) = tx {
        if let Some(v) = arena_view(device, bytes.len()) {
            let job = UploadJob { file: Arc::clone(gguf), src: bytes.as_ptr(), dst: v.as_mut_ptr(),
                                  bytes: bytes.len(), sanitize };
            if tx.send(job).is_ok() {
                return Ok(v);
            }
            // The worker stopped on an error, which Uploads::finish reports.
            return Err(CoreError::Other(format!(
                "uploading weights to GPU {device} failed; see the error below, then load again")));
        }
    }
    let data = upload_packed(device, bytes, stream)?;
    if sanitize {
        airun_cuda::ops::nvfp4_sanitize(data.as_mut_ptr(), data.len() / 36, stream)?;
    }
    Ok(data)
}

/// The next `bytes` of the open layer arena, when it is on `device` and has
/// room.
fn arena_view(device: i32, bytes: usize) -> Option<DeviceBuffer<u8>> {
    ARENA.with(|a| {
        let mut a = a.borrow_mut();
        let (arena, used) = a.as_mut()?;
        // SAFETY: the pointer is the live LayerArena's box (cleared on its drop).
        let arena = unsafe { &**arena };
        let end = *used + bytes;
        if arena.device() != device || end > arena.len() {
            return None;
        }
        let at = *used;
        *used = end.div_ceil(256) * 256;
        // SAFETY: the model keeps the arena for as long as its tensors (Model::weight_arenas).
        unsafe { DeviceBuffer::<u8>::view(arena, at, bytes) }.ok()
    })
}

fn upload_packed(device: i32, bytes: &[u8], stream: &Stream) -> Result<DeviceBuffer<u8>> {
    match arena_view(device, bytes.len()) {
        Some(v) => {
            v.copy_from_host_at(0, bytes, stream)?;
            stream.synchronize()?;
            Ok(v)
        }
        None => Ok(DeviceBuffer::<u8>::from_slice(device, bytes, stream)?),
    }
}

/// The per-tensor NVFP4 global scale, stored in these files as a one-element
/// `<base>.scale` F32 sidecar next to `<base>.weight` (the per-block scales
/// alone are ~1e-4 of the true weight magnitude). 1.0 when the file carries
/// no sidecar, which is every non-NVFP4 model.
fn global_scale_of(gguf: &GgufFile, name: &str) -> f32 {
    let Some(base) = name.strip_suffix(".weight") else { return 1.0 };
    let Some(info) = gguf.tensor(&format!("{base}.scale")) else { return 1.0 };
    if info.n_elements() != 1 {
        return 1.0;
    }
    let Ok(bytes) = gguf.tensor_bytes(info) else { return 1.0 };
    let mut v = vec![0f32; 1];
    airun_gguf::dequant::dequantize(info.ty, bytes, 1, &mut v).map(|_| v[0]).unwrap_or(1.0)
}

/// An expert stack's `<base>.scale` when it holds one value per expert (a
/// vllm/ModelOpt export), or None.
fn expert_scales_of(gguf: &GgufFile, name: &str, n_experts: usize) -> Result<Option<Vec<f32>>> {
    let Some(base) = name.strip_suffix(".weight") else { return Ok(None) };
    let Some(info) = gguf.tensor(&format!("{base}.scale")) else { return Ok(None) };
    if info.n_elements() as usize != n_experts {
        return Ok(None);
    }
    let mut v = vec![0f32; n_experts];
    airun_gguf::dequant::dequantize(info.ty, gguf.tensor_bytes(info)?, n_experts, &mut v).map_err(|_| {
        CoreError::Other(format!("cannot read {base}.scale ({}); check the model file with airun inspect", info.ty))
    })?;
    if v.iter().any(|x| !x.is_finite()) {
        return Err(CoreError::Other(format!(
            "{base}.scale holds a value that is not a finite number; the model file is damaged, download it again")));
    }
    Ok(Some(v))
}

/// Moves the power of 2 nearest the geometric mean of an up stack's
/// per-expert scales into its global scale. run_moe puts up's per-expert
/// scales on the routing weights, after the expert's SwiGLU output `h` has
/// been quantized for the down projection with an f16 scale per 32 values
/// (block_q8a): without them `h` is ~1e4 times its real size (the scales are
/// ~1e-4), and the first token of a text starting "#" on Qwen4-35B-A3B NVFP4
/// (a layer-22 activation of 2e7, ~2e3 once scaled) overflowed that f16 to
/// inf and every later logit to NaN. The kernels apply the global scale
/// before the SwiGLU, so `h` keeps about its real size; a power of 2 moves
/// exactly, and the results are otherwise bit for bit the same.
fn fold_expert_scale(per_expert: &mut [f32], global: &mut f32) {
    let logs: Vec<f64> = per_expert.iter().filter(|s| **s > 0.0).map(|&s| f64::from(s).log2()).collect();
    if logs.is_empty() {
        return;
    }
    let c = 2f32.powi((logs.iter().sum::<f64>() / logs.len() as f64).round() as i32);
    for s in per_expert.iter_mut() {
        *s /= c;
    }
    *global *= c;
}

/// An FP8 E4M3 matrix (vllm/ModelOpt exports, with a per-tensor
/// `<base>.scale`): no kernel reads FP8, so it is decoded, multiplied by its
/// scale and re-encoded as Q8_0 on the CPU threads, then uploaded. Q8_0 keeps
/// FP8's byte per weight (8.5 bits) and every fast path, and folding the
/// scale in leaves global_scale at 1, so the fused kernels stay on.
fn load_fp8(gguf: &Arc<GgufFile>, info: &airun_gguf::TensorInfo, device: i32, stream: &Stream)
    -> Result<GpuTensor> {
    if info.dims.len() > 2 {
        return Err(CoreError::Other(format!(
            "{} is an FP8 expert stack, which airun does not load yet; use another quantization of the same \
             model (an NVFP4 or Q4_K_M GGUF, for example)", info.name)));
    }
    let scale = global_scale_of(gguf, &info.name);
    requantize(gguf, info, airun_gguf::GgmlType::Q8_0, scale, device, stream)
}

/// Every MoE kernel reads a layer's gate and up experts with one weight type
/// (the gate's). A file that mixes them -- Qwen3.6-35B-A3B-NVFP4-MTP-HQ has
/// NVFP4 gates and Q4_K ups in layers 32-39 -- decoded the ups as NVFP4 and
/// wrote garbage, so it is refused before anything is uploaded.
fn check_expert_types(gguf: &GgufFile, config: &Config, n_run: usize) -> Result<()> {
    if config.moe.is_none() {
        return Ok(());
    }
    for l in 0..n_run {
        let (g, u) = (format!("blk.{l}.ffn_gate_exps.weight"), format!("blk.{l}.ffn_up_exps.weight"));
        let (Some(gi), Some(ui)) = (gguf.tensor(&g), gguf.tensor(&u)) else { continue };
        if gi.ty != ui.ty {
            return Err(CoreError::Other(format!(
                "layer {l} stores its gate experts as {} and its up experts as {}; airun's MoE kernels need both \
                 in one type, so this file would only write garbage. Use another quantization of the same \
                 model (a Q4_K_M or Q5_K_M GGUF, for example)", gi.ty, ui.ty)));
        }
    }
    Ok(())
}

fn load_packed(
    gguf: &Arc<GgufFile>,
    name: &str,
    device: i32,
    stream: &Stream,
    config: &Config,
) -> Result<GpuTensor> {
    load_cached(gguf, name, device, stream, config, None, None, 0)
}

/// The ranks of a layer's experts that another GPU keeps ([`PoolLayer`]),
/// `pool` of them: the ones after those that fill the layer's own `slots`.
fn pool_ranks(slots: usize, pool: usize) -> std::ops::Range<usize> {
    let own = slots - expert_spares(slots);
    own..own + pool
}

/// The part of a layer's routings to the experts in VRAM that the pool's are
/// to get. Both GPUs then take about as long: what crosses the link costs the
/// pool what the shared expert and the list cost the layer's own GPU.
const POOL_SHARE: f32 = 0.5;

/// Puts the `pool` experts the other GPU is to keep where [`pool_ranks`] takes
/// them from, after the `own` ones of the layer's GPU. `order` ranks the
/// experts by their `shares` of the layer's routings; of the first `own + pool`
/// the pool gets the run of ranks whose shares come closest to POOL_SHARE of
/// theirs all. With the least used of them it had a third of the routings, and
/// the layer waited for its own GPU.
fn rank_pool(order: &mut [usize], shares: &[f32], own: usize, pool: usize) {
    let n = own + pool;
    if pool == 0 || n > order.len() {
        return;
    }
    let share = |r: &[usize]| r.iter().map(|&e| shares[e]).sum::<f32>();
    let want = POOL_SHARE * share(&order[..n]);
    // The share falls as the run moves down the ranks.
    let mut got = share(&order[..pool]);
    let mut from = 0;
    while from < own {
        let next = got - shares[order[from]] + shares[order[from + pool]];
        if (next - want).abs() > (got - want).abs() {
            break;
        }
        got = next;
        from += 1;
    }
    order[from..n].rotate_left(pool);
}

/// `order` ranks an expert stack's experts: the first fill the `slots` VRAM
/// slots, if given, and `pool` more are on another GPU ([`pool_ranks`]).
#[allow(clippy::too_many_arguments)]
fn load_cached(
    gguf: &Arc<GgufFile>, name: &str, device: i32, stream: &Stream,
    config: &Config, slots: Option<usize>, order: Option<&[usize]>, pool: usize,
) -> Result<GpuTensor> {
    let info = tensor_info(gguf, name, &config.arch_name)?;

    if info.ty == airun_gguf::GgmlType::F8_E4M3 {
        return load_fp8(gguf, info, device, stream);
    }
    if !airun_cuda::ops::KernelType(info.ty.id() as i32).is_supported() {
        return Err(CoreError::UnsupportedTensorType {
            name: name.to_string(),
            ty: info.ty.to_string(),
        });
    }

    let k = info.row_size() as usize;
    if k % 32 != 0 {
        return Err(CoreError::ShapeMismatch {
            name: name.to_string(),
            found: info.dims.clone(),
            expected: vec![32],
        });
    }

    let layout = info.ty.layout().expect("supported types have a layout");
    let row_bytes = (k / layout.elements as usize) * layout.bytes as usize;

    let (rows, n_experts) = match info.dims.len() {
        3 => (info.dims[1] as usize, info.dims[2] as usize),
        _ => (info.n_rows() as usize, 1),
    };
    let expert_stride = if n_experts > 1 { rows * row_bytes } else { 0 };
    // vllm/ModelOpt MoE exports give each expert its own scale (F32[n_experts],
    // ~1e-4); ignoring them made the experts' outputs ~1e4 too large (the
    // model wrote "!!!!").
    let per_expert = if n_experts > 1 { expert_scales_of(gguf, name, n_experts)? } else { None };

    if slots.is_none() && dense_q6k(info, n_experts) {
        return requantize(gguf, info, airun_gguf::GgmlType::Q6_K, 1.0, device, stream);
    }

    let mapped_mode = experts_mapped();
    let mut mapped = None;
    let (data, host_experts) = if let Some(slots) = slots.filter(|&s| s < n_experts && mapped_mode) {
        let bytes = gguf.tensor_bytes(info)?;
        // The profile's most routed experts take the VRAM slots; without one,
        // the first `slots` by index do.
        let order: Vec<usize> = match order {
            Some(o) if o.len() == n_experts => o.to_vec(),
            _ => (0..n_experts).collect(),
        };
        let expert = |e: usize| &bytes[e * expert_stride..(e + 1) * expert_stride];
        let mut order = order;
        let away: Vec<usize> = order.drain(pool_ranks(slots, pool)).collect();
        // Slots left empty on both sides for the moves (expert_moves.rs).
        let spare = expert_spares(slots);
        let filled = slots - spare;
        let data = DeviceBuffer::<u8>::new(device, slots * expert_stride)?;
        for (slot, &e) in order[..filled].iter().enumerate() {
            data.copy_from_host_at(slot * expert_stride, expert(e), stream)?;
        }
        let host_slots = order.len() - filled + spare;
        let mut host = airun_cuda::PinnedBuffer::<u8>::new(host_slots * expert_stride).map_err(|e|
            CoreError::Other(format!("cannot pin {} of host memory for the experts that do not fit in VRAM ({e}); \
                raise --ram-reserve (in MiB) so they are read from the model file as they are routed, drop \
                --no-disk-offload if given, or free RAM",
                airun_cuda::human_bytes((host_slots * expert_stride) as u64))))?;
        for (i, &e) in order[filled..].iter().enumerate() {
            host.as_mut_slice()[i * expert_stride..(i + 1) * expert_stride].copy_from_slice(expert(e));
        }
        let mut place = vec![Ok(0); n_experts];
        for (i, &e) in order.iter().enumerate() {
            place[e] = if i < filled { Ok(i) } else { Err(i - filled) };
        }
        for e in away {
            place[e] = Err(AWAY);
        }
        let host_dev = host.device_ptr(device)? as u64;
        let m = MappedExperts {
            host,
            host_dev,
            table: DeviceBuffer::new(device, n_experts)?,
            mirror: RefCell::new(airun_cuda::PinnedBuffer::new(n_experts)?),
            resident: DeviceBuffer::new(device, n_experts)?,
            resident_mirror: RefCell::new(airun_cuda::PinnedBuffer::new(n_experts)?),
            place: RefCell::new(place),
            base: slots,
            spare,
            loans: RefCell::new(Vec::new()),
            home: RefCell::new(vec![usize::MAX; n_experts]),
        };
        m.publish(&data, expert_stride, stream)?;
        // The pinned mirror is reused by the next publish; let this one land.
        stream.synchronize()?;
        mapped = Some(m);
        (data, None)
    } else if let Some(slots) = slots.filter(|&s| s < n_experts) {
        (DeviceBuffer::new(device, slots * expert_stride)?, Some(HostExperts {
            file: Arc::clone(gguf), info: info.clone(), slots: RefCell::new(ExpertSlots::new(slots)),
        }))
    } else {
        // ggml reads a 0x7F NVFP4 run scale as zero and the FP4 tensor cores as
        // NaN; zeroing it keeps every path on ggml's reading.
        let sanitize = info.ty == airun_gguf::GgmlType::NVFP4 && airun_cuda::ops::fp4_supported();
        (upload_mapped(gguf, device, gguf.tensor_bytes(info)?, sanitize, stream)?, None)
    };

    // Expert stacks too: run_moe applies gate's and up's in the expert
    // kernels and folds down's into the routing weights.
    let mut global_scale = global_scale_of(gguf, name);
    let mut per_expert = per_expert;
    if name.ends_with("ffn_up_exps.weight") {
        if let Some(s) = per_expert.as_mut() {
            fold_expert_scale(s, &mut global_scale);
        }
    }
    let expert_scale = match per_expert {
        Some(host) => Some(ExpertScale {
            dev: DeviceBuffer::from_slice(device, &host, stream)?,
            host,
            by_slot: match host_experts.as_ref() {
                Some(_) => Some(DeviceBuffer::<f32>::new(device, (data.len() / expert_stride).max(1))?),
                None => None,
            },
        }),
        None => None,
    };

    Ok(GpuTensor {
        data,
        host_experts,
        mapped,
        ty: info.ty,
        k,
        rows,
        row_bytes,
        expert_stride,
        n_experts,
        device,
        global_scale,
        expert_scale,
        ram: None,
    })
}

/// Whether layer `l`'s expert stacks carry a scale per expert.
pub fn expert_scales_in(gguf: &GgufFile, l: usize) -> bool {
    ["gate", "up", "down"].iter().any(|k| {
        let name = format!("blk.{l}.ffn_{k}_exps.weight");
        gguf.tensor(&name).is_some_and(|t| expert_scales_of(gguf, &name, t.dims.last().map_or(0, |&d| d as usize))
            .map_or(true, |s| s.is_some()))
    })
}

/// Layer `l`'s `experts` on `device` (see [`PoolLayer`]).
fn load_pool(gguf: &Arc<GgufFile>, l: usize, device: i32, stream: &Stream, experts: &[usize], n_experts: usize)
    -> Result<PoolLayer> {
    let one = |kind: &str| -> Result<(DeviceBuffer<u8>, DeviceBuffer<u64>)> {
        let info = tensor_info(gguf, &format!("blk.{l}.ffn_{kind}_exps.weight"), "")?;
        let bytes = gguf.tensor_bytes(info)?;
        let stride = bytes.len() / n_experts;
        let data = DeviceBuffer::<u8>::new(device, experts.len() * stride)?;
        let mut table = vec![0u64; n_experts];
        for (slot, &e) in experts.iter().enumerate() {
            data.copy_from_host_at(slot * stride, &bytes[e * stride..(e + 1) * stride], stream)?;
            table[e] = data.as_ptr() as u64 + (slot * stride) as u64;
        }
        Ok((data, DeviceBuffer::from_slice(device, &table, stream)?))
    };
    let (gate, up, down) = (one("gate")?, one("up")?, one("down")?);
    let mut resident = vec![2u8; n_experts];
    for &e in experts {
        resident[e] = 1;
    }
    Ok(PoolLayer {
        device,
        n: experts.len(),
        data: [gate.0, up.0, down.0],
        table: [gate.1, up.1, down.1],
        resident: DeviceBuffer::from_slice(device, &resident, stream)?,
    })
}

/// A matrix kept in pinned RAM, to be staged to `staged` before use (see
/// [`RamWeights`]).
fn load_ram(gguf: &Arc<GgufFile>, name: &str, device: i32, config: &Config, staged: u64) -> Result<GpuTensor> {
    let info = tensor_info(gguf, name, &config.arch_name)?;
    if info.ty == airun_gguf::GgmlType::F8_E4M3 {
        return Err(fp8_off_gpu(name));
    }
    if !airun_cuda::ops::KernelType(info.ty.id() as i32).is_supported() {
        return Err(CoreError::UnsupportedTensorType { name: name.to_string(), ty: info.ty.to_string() });
    }
    let bytes = gguf.tensor_bytes(info)?;
    let mut host = airun_cuda::PinnedBuffer::<u8>::new(bytes.len()).map_err(|e| CoreError::Other(format!(
        "cannot pin {} of RAM for {name} ({e}); free RAM, raise --ram-reserve (in MiB) so more is read from \
         the SSD instead, drop --no-disk-offload if given, lower --ctx-size so fewer layers stay in RAM, or use \
         --alloc gpu",
        airun_cuda::human_bytes(bytes.len() as u64))))?;
    host.as_mut_slice().copy_from_slice(bytes);
    // As load_cached does on the GPU: ggml reads a 0x7F NVFP4 run scale as
    // zero, the FP4 tensor cores as NaN. Each 36-byte block starts with its
    // four scales.
    if info.ty == airun_gguf::GgmlType::NVFP4 && airun_cuda::ops::fp4_supported() {
        for block in host.as_mut_slice().chunks_exact_mut(36) {
            for d in &mut block[..4] {
                if *d == 0x7F {
                    *d = 0;
                }
            }
        }
    }
    let mut t = describe_packed(gguf, name, device, config)?;
    t.ram = Some(RamWeights { host: HostBytes::Pinned(host), staged });
    Ok(t)
}

/// Layer `l`'s dense feed-forward split at intermediate column
/// `ffn_len - cols`: the first columns' gate and up rows and down column
/// block uploaded to VRAM, the last `cols` in pinned RAM as an [`FfnCpu`]
/// whose copies stage to `stage` (at most `cap` bytes). The two parts'
/// products add up to the feed-forward's.
#[allow(clippy::too_many_arguments)]
fn load_ffn_split(gguf: &Arc<GgufFile>, l: usize, device: i32, stream: &Stream, config: &Config, cols: usize,
                  stage: u64, cap: usize) -> Result<(GpuTensor, GpuTensor, GpuTensor, FfnCpu)> {
    let f = config.ffn_len;
    let keep = f - cols;
    let pin = |bytes: &[u8], what: &str, ty: airun_gguf::GgmlType| -> Result<airun_cuda::PinnedBuffer<u8>> {
        let mut host = airun_cuda::PinnedBuffer::<u8>::new(bytes.len()).map_err(|e| CoreError::Other(format!(
            "cannot pin {} of RAM for {what} ({e}); free RAM, lower --ctx-size so less stays in RAM, or use \
             --alloc gpu", airun_cuda::human_bytes(bytes.len() as u64))))?;
        host.as_mut_slice().copy_from_slice(bytes);
        // As load_ram: a 0x7F NVFP4 run scale reads as zero.
        if ty == airun_gguf::GgmlType::NVFP4 && airun_cuda::ops::fp4_supported() {
            for block in host.as_mut_slice().chunks_exact_mut(36) {
                for d in &mut block[..4] {
                    if *d == 0x7F {
                        *d = 0;
                    }
                }
            }
        }
        Ok(host)
    };
    let upload = |bytes: &[u8], ty: airun_gguf::GgmlType| -> Result<DeviceBuffer<u8>> {
        let data = upload_packed(device, bytes, stream)?;
        if ty == airun_gguf::GgmlType::NVFP4 && airun_cuda::ops::fp4_supported() {
            airun_cuda::ops::nvfp4_sanitize(data.as_mut_ptr(), data.len() / 36, stream)?;
        }
        Ok(data)
    };
    let mut cursor = 0usize;
    let mut copies = Vec::new();
    let mut place = |host: &airun_cuda::PinnedBuffer<u8>| -> Result<u64> {
        let at = stage + cursor as u64;
        if cursor + host.len() > cap {
            return Err(CoreError::Other(format!(
                "layer {l}'s feed-forward columns in RAM do not fit their {} staging slot; this is a bug",
                airun_cuda::human_bytes(cap as u64))));
        }
        copies.push(RamCopy { host: host.as_slice().as_ptr() as usize, dev: at, bytes: host.len(), nvfp4_blocks: 0,
            on_disk: false });
        cursor += host.len().div_ceil(256) * 256;
        Ok(at)
    };
    // Gate and up: the first rows to VRAM, the last `cols` to RAM.
    let mut rows = |kind: &str| -> Result<(GpuTensor, GpuTensor)> {
        let name = format!("blk.{l}.ffn_{kind}.weight");
        let info = tensor_info(gguf, &name, &config.arch_name)?;
        let bytes = gguf.tensor_bytes(info)?;
        let mut gpu = describe_packed(gguf, &name, device, config)?;
        let mut cpu = describe_packed(gguf, &name, device, config)?;
        if gpu.rows != f || bytes.len() != f * gpu.row_bytes {
            return Err(CoreError::ShapeMismatch { name, found: info.dims.clone(), expected: vec![config.n_embd as u64, f as u64] });
        }
        let at = keep * gpu.row_bytes;
        gpu.data = upload(&bytes[..at], info.ty)?;
        gpu.rows = keep;
        let host = pin(&bytes[at..], &name, info.ty)?;
        let staged = place(&host)?;
        cpu.rows = cols;
        cpu.ram = Some(RamWeights { host: HostBytes::Pinned(host), staged });
        Ok((gpu, cpu))
    };
    let (gate, gate_c) = rows("gate")?;
    let (up, up_c) = rows("up")?;
    // Down: each row's first column blocks to VRAM, the rest to RAM.
    let name = format!("blk.{l}.ffn_down.weight");
    let info = tensor_info(gguf, &name, &config.arch_name)?;
    let bytes = gguf.tensor_bytes(info)?;
    let layout = info.ty.layout().ok_or_else(|| CoreError::UnsupportedTensorType { name: name.clone(), ty: info.ty.to_string() })?;
    let mut down = describe_packed(gguf, &name, device, config)?;
    let mut down_c = describe_packed(gguf, &name, device, config)?;
    let el = layout.elements as usize;
    if down.k != f || keep % el != 0 || bytes.len() != down.rows * down.row_bytes {
        return Err(CoreError::ShapeMismatch { name, found: info.dims.clone(), expected: vec![f as u64, config.n_embd as u64] });
    }
    let split = keep / el * layout.bytes as usize;
    let rb = down.row_bytes;
    let mut head = Vec::with_capacity(down.rows * split);
    let mut tail = Vec::with_capacity(down.rows * (rb - split));
    for row in bytes.chunks_exact(rb) {
        head.extend_from_slice(&row[..split]);
        tail.extend_from_slice(&row[split..]);
    }
    down.data = upload(&head, info.ty)?;
    down.k = keep;
    down.row_bytes = split;
    let host = pin(&tail, &name, info.ty)?;
    let staged = place(&host)?;
    down_c.k = cols;
    down_c.row_bytes = rb - split;
    down_c.ram = Some(RamWeights { host: HostBytes::Pinned(host), staged });
    // The uploads read `head` and the file's pages; let them land.
    stream.synchronize()?;
    Ok((gate, up, down, FfnCpu { gate: gate_c, up: up_c, down: down_c, copies, slot: 0 }))
}

/// A matrix left in the model file (`--disk-offload`): nothing is read now;
/// the CPU kernels read the mapping, and a pass on the GPU stages it to
/// `staged` (see [`HostBytes::File`]).
/// FP8 matrices are re-encoded into VRAM at load (load_fp8); a layer that
/// stays in RAM or on disk is copied as stored, which no kernel reads.
fn fp8_off_gpu(name: &str) -> CoreError {
    CoreError::Other(format!(
        "{name} is FP8, which airun only loads into VRAM (as Q8_0), but its layer was planned for RAM or disk; \
         lower --ctx-size or --parallel so every layer's attention fits the GPUs, or use another quantization \
         of the same model (an NVFP4 or Q4_K_M GGUF, for example)"))
}

fn load_disk(gguf: &Arc<GgufFile>, name: &str, device: i32, config: &Config, staged: u64) -> Result<GpuTensor> {
    let info = tensor_info(gguf, name, &config.arch_name)?;
    if info.ty == airun_gguf::GgmlType::F8_E4M3 {
        return Err(fp8_off_gpu(name));
    }
    if !airun_cuda::ops::KernelType(info.ty.id() as i32).is_supported() {
        return Err(CoreError::UnsupportedTensorType { name: name.to_string(), ty: info.ty.to_string() });
    }
    // Bounds-checks the slice now, so HostBytes::as_slice cannot fail later.
    gguf.tensor_bytes(info)?;
    let info = info.clone();
    let mut t = describe_packed(gguf, name, device, config)?;
    t.ram = Some(RamWeights { host: HostBytes::File { file: Arc::clone(gguf), info }, staged });
    Ok(t)
}

/// Set by the loader when the output head is stored at 16 or 32 bits (and
/// not tied): the head is then uploaded as Q8_0.
static HEAD_Q8: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The output head's bytes once requantized to Q8_0 by [`set_head_q8`], or
/// `None` when it stays as stored (tied to the embedding, already quantized,
/// or AIRUN_NO_HEAD_Q8=1).
pub fn head_q8_bytes(gguf: &GgufFile) -> Option<(u64, u64)> {
    use airun_gguf::GgmlType;
    if std::env::var("AIRUN_NO_HEAD_Q8").is_ok_and(|v| v == "1") {
        return None;
    }
    let t = gguf.tensor("output.weight")?;
    if !matches!(t.ty, GgmlType::BF16 | GgmlType::F16 | GgmlType::F32) || t.row_size() % 32 != 0 {
        return None;
    }
    let elems = t.row_size() * t.n_rows();
    Some((t.nbytes, elems / 32 * 34))
}

/// Upload the output head as Q8_0 (see [`head_q8_bytes`]).
pub fn set_head_q8() {
    HEAD_Q8.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// `output.weight` requantized to Q8_0 on the CPU threads, then uploaded.
///
/// A 16-bit head is read whole every token (and again per MTP draft), so
/// Q8_0 halves that read; see the loader for the measurements.
fn load_head_q8(gguf: &Arc<GgufFile>, device: i32, stream: &Stream, config: &Config) -> Result<GpuTensor> {
    let info = tensor_info(gguf, "output.weight", &config.arch_name)?;
    requantize(gguf, info, airun_gguf::GgmlType::Q8_0, 1.0, device, stream).map_err(|_| CoreError::Other(
        "could not requantize output.weight to Q8_0; run with AIRUN_NO_HEAD_Q8=1 to keep it as stored".into()))
}

/// A matrix (or a stack of experts) decoded, multiplied by `scale` and
/// re-encoded as `ty` on the CPU threads, then uploaded.
fn requantize(gguf: &Arc<GgufFile>, info: &airun_gguf::TensorInfo, ty: airun_gguf::GgmlType, scale: f32,
              device: i32, stream: &Stream) -> Result<GpuTensor> {
    let (k, rows) = (info.row_size() as usize, info.n_rows() as usize);
    let n_experts = if info.dims.len() == 3 { info.dims[2] as usize } else { 1 };
    let layout = ty.layout().ok_or_else(|| CoreError::Other(format!("{ty} has no block layout")))?;
    let row_bytes = k / layout.elements as usize * layout.bytes as usize;
    let src = gguf.tensor_bytes(info)?;
    let src_row = src.len() / rows;
    let mut dst = vec![0u8; rows * row_bytes];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = rows.div_ceil(threads);
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|sc| {
        for (i, out) in dst.chunks_mut(per * row_bytes).enumerate() {
            let failed = &failed;
            sc.spawn(move || {
                let mut row = vec![0f32; k];
                let mut buf = Vec::with_capacity(row_bytes);
                for (j, o) in out.chunks_exact_mut(row_bytes).enumerate() {
                    let r = i * per + j;
                    if airun_gguf::dequantize(info.ty, &src[r * src_row..(r + 1) * src_row], k, &mut row).is_err()
                        || {
                            if scale != 1.0 {
                                row.iter_mut().for_each(|v| *v *= scale);
                            }
                            buf.clear();
                            airun_gguf::quantize(ty, &row, k, &mut buf).is_err()
                        }
                    {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    o.copy_from_slice(&buf);
                }
            });
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(CoreError::Other(format!("could not requantize {} from {} to {ty}", info.name, info.ty)));
    }
    gguf.release_bytes(src);
    let rows = rows / n_experts;
    Ok(GpuTensor {
        data: upload_packed(device, &dst, stream)?,
        host_experts: None,
        mapped: None,
        ty,
        k,
        rows,
        row_bytes,
        expert_stride: if n_experts > 1 { rows * row_bytes } else { 0 },
        n_experts,
        device,
        global_scale: 1.0,
        expert_scale: None,
        ram: None,
    })
}

/// AIRUN_DENSE_Q6K=1: the non-expert Q8_0 matrices (attention, delta-net,
/// hyper-connection, shared-expert and output projections) go to VRAM as
/// Q6_K. Decode reads every one of them each token, so on a MoE whose
/// experts mostly miss VRAM they are most of the GPU's bytes.
pub(crate) fn dense_q6k(info: &airun_gguf::TensorInfo, n_experts: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIRUN_DENSE_Q6K").is_ok_and(|v| v.trim() == "1"))
        && info.ty == airun_gguf::GgmlType::Q8_0 && n_experts == 1 && info.dims.len() == 2
        && info.row_size() % 256 == 0
}

/// Set by the loader when --disk-offload finds no RAM for mapped experts.
static STREAM_EXPERTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Experts that do not fit in VRAM are read from the file from now on.
pub fn stream_experts() {
    STREAM_EXPERTS.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Bytes of RAM the streamed experts may keep pinned (see expert_ram.rs).
static EXPERT_RAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set by the loader along with [`stream_experts`]: what is left of the RAM
/// budget for a tier between the VRAM slots and the file.
pub fn set_expert_ram(bytes: u64) {
    EXPERT_RAM.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// The RAM tier's budget in bytes. AIRUN_EXPERT_RAM (MiB) overrides the
/// loader's figure; 0 turns the tier off.
pub fn expert_ram() -> u64 {
    match std::env::var("AIRUN_EXPERT_RAM").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(mib) => mib << 20,
        None => EXPERT_RAM.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// Of `slots` VRAM slots a layer has for its experts, how many stay empty,
/// with as many host copies, so that experts move while passes read them
/// (expert_moves.rs). Each one a layer has under way needs a pair. Two were
/// best in a replay of Qwen4 Flash-Next's routing: one lets too few moves run
/// at once, three or four hold too many slots empty. AIRUN_EXPERT_SPARES sets
/// it, 0 leaves the experts where the load put them.
pub fn expert_spares(slots: usize) -> usize {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let n = N.get_or_init(|| std::env::var("AIRUN_EXPERT_SPARES").ok().and_then(|v| v.trim().parse().ok()))
        .unwrap_or(if slots >= 32 { 2 } else { 1 });
    n.min(airun_cuda::hybrid::MOE_MOVE_RECS).min(slots.saturating_sub(1))
}

/// Whether experts that do not fit in VRAM live in mapped host memory (the
/// default) or are read from the GGUF on each miss (AIRUN_EXPERTS=stream, or
/// --disk-offload with too little RAM).
pub fn experts_mapped() -> bool {
    !STREAM_EXPERTS.load(std::sync::atomic::Ordering::Relaxed)
        && std::env::var("AIRUN_EXPERTS").map_or(true, |v| v.trim() != "stream")
}

/// Uploads a tensor widened to f32. Used for norms and delta-net coefficients.
fn load_f32(gguf: &GgufFile, name: &str, device: i32, stream: &Stream) -> Result<DeviceBuffer<f32>> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| CoreError::MissingTensor {
            name: name.to_string(),
            arch: gguf.architecture().unwrap_or("").to_string(),
        })?;
    let n = info.n_elements() as usize;
    let mut host = vec![0f32; n];
    airun_gguf::dequant::dequantize(info.ty, gguf.tensor_bytes(info)?, n, &mut host)?;
    Ok(DeviceBuffer::<f32>::from_slice(device, &host, stream)?)
}

/// Loads the delta-net decay coefficient, normalized to its negative form.
///
/// The reference formulation is `g = -exp(A_log) * softplus(...)`, but converters
/// disagree about what lands in the file: llama.cpp's applies `-exp()` during
/// conversion and stores the result, while a converter that copies the raw
/// parameter leaves `A_log` behind. The two are told apart by sign -- `A_log` is
/// a log of a positive rate and `-exp(A_log)` is strictly negative.
///
/// Guessing wrong is not a crash. It exponentiates the decay a second time, the
/// state forgets almost everything within a couple of tokens, and the model
/// emits text that is locally fluent and globally meaningless.
fn load_delta_decay_coeff(
    gguf: &GgufFile,
    name: &str,
    device: i32,
    stream: &Stream,
) -> Result<DeviceBuffer<f32>> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| CoreError::MissingTensor {
            name: name.to_string(),
            arch: gguf.architecture().unwrap_or("").to_string(),
        })?;
    let n = info.n_elements() as usize;
    let mut host = vec![0f32; n];
    airun_gguf::dequant::dequantize(info.ty, gguf.tensor_bytes(info)?, n, &mut host)?;

    // AIRUN_SSM_A_IS_LOG=1 overrides the detection and treats the stored values
    // as raw `A_log` even when they are already negative.
    let already_negative =
        host.iter().all(|&v| v < 0.0) && std::env::var("AIRUN_SSM_A_IS_LOG").is_err();
    if !already_negative {
        for v in host.iter_mut() {
            *v = -v.exp();
        }
    }

    Ok(DeviceBuffer::<f32>::from_slice(device, &host, stream)?)
}

fn load_f32_optional(
    gguf: &GgufFile,
    name: &str,
    device: i32,
    stream: &Stream,
) -> Result<Option<DeviceBuffer<f32>>> {
    if gguf.tensor(name).is_none() {
        return Ok(None);
    }
    load_f32(gguf, name, device, stream).map(Some)
}

/// Cross-checks loaded tensor shapes against the config derived from metadata.
fn validate_shapes(cfg: &Config, layers: &[LayerWeights], embd: &GpuTensor) -> Result<()> {
    if embd.k != cfg.n_embd {
        return Err(CoreError::ShapeMismatch {
            name: "token_embd.weight".into(),
            found: vec![embd.k as u64, embd.rows as u64],
            expected: vec![cfg.n_embd as u64, cfg.vocab_size as u64],
        });
    }

    let check = |name: String, found: (usize, usize), expected: (usize, usize)| -> Result<()> {
        if found != expected {
            return Err(CoreError::ShapeMismatch {
                name,
                found: vec![found.0 as u64, found.1 as u64],
                expected: vec![expected.0 as u64, expected.1 as u64],
            });
        }
        Ok(())
    };

    for (i, layer) in layers.iter().enumerate() {
        match &layer.block {
            Block::Attention(a) => {
                // A gated model's q projection carries the gate alongside the
                // queries, so it is twice as wide.
                let q_width = if cfg.attn_output_gate {
                    cfg.q_dim() * 2
                } else {
                    cfg.q_dim()
                };
                check(format!("blk.{i}.attn_q.weight"), (a.q.k, a.q.rows), (cfg.n_embd, q_width))?;
                check(format!("blk.{i}.attn_k.weight"), (a.k.k, a.k.rows), (cfg.n_embd, cfg.kv_dim()))?;
                check(format!("blk.{i}.attn_v.weight"), (a.v.k, a.v.rows), (cfg.n_embd, cfg.kv_dim()))?;
                check(
                    format!("blk.{i}.attn_output.weight"),
                    (a.output.k, a.output.rows),
                    (cfg.q_dim(), cfg.n_embd),
                )?;
            }
            Block::Linear(l) => {
                let ssm = cfg.ssm.as_ref().ok_or_else(|| CoreError::Other(
                    "a linear-attention layer was loaded but the model declares no ssm.* config"
                        .into(),
                ))?;
                check(
                    format!("blk.{i}.attn_qkv.weight"),
                    (l.qkv.k, l.qkv.rows),
                    (cfg.n_embd, ssm.qkv_dim()),
                )?;
                check(
                    format!("blk.{i}.attn_gate.weight"),
                    (l.gate.k, l.gate.rows),
                    (cfg.n_embd, ssm.inner_size),
                )?;
                check(
                    format!("blk.{i}.ssm_out.weight"),
                    (l.out.k, l.out.rows),
                    (ssm.inner_size, cfg.n_embd),
                )?;
                check(
                    format!("blk.{i}.ssm_alpha.weight"),
                    (l.alpha.k, l.alpha.rows),
                    (cfg.n_embd, ssm.n_v_heads),
                )?;
                check(
                    format!("blk.{i}.ssm_beta.weight"),
                    (l.beta.k, l.beta.rows),
                    (cfg.n_embd, ssm.n_v_heads),
                )?;
                if l.conv1d.len() != ssm.qkv_dim() * ssm.conv_kernel {
                    return Err(CoreError::ShapeMismatch {
                        name: format!("blk.{i}.ssm_conv1d.weight"),
                        found: vec![l.conv1d.len() as u64],
                        expected: vec![(ssm.qkv_dim() * ssm.conv_kernel) as u64],
                    });
                }
            }
        }

        match &layer.ffn {
            FfnWeights::Dense { gate, up, down } => {
                // A split feed-forward: its two parts make up the shape.
                let (cg, cu, cd) = layer.ffn_cpu.as_ref().map_or((0, 0, 0), |c| (c.gate.rows, c.up.rows, c.down.k));
                check(format!("blk.{i}.ffn_gate.weight"), (gate.k, gate.rows + cg), (cfg.n_embd, cfg.ffn_len))?;
                check(format!("blk.{i}.ffn_up.weight"), (up.k, up.rows + cu), (cfg.n_embd, cfg.ffn_len))?;
                check(format!("blk.{i}.ffn_down.weight"), (down.k + cd, down.rows), (cfg.ffn_len, cfg.n_embd))?;
            }
            FfnWeights::Moe {
                router,
                gate_exps,
                up_exps,
                down_exps,
                ..
            } => {
                let moe = cfg.moe.as_ref().expect("MoE weights imply a MoE config");
                check(
                    format!("blk.{i}.ffn_gate_inp.weight"),
                    (router.k, router.rows),
                    (cfg.n_embd, moe.n_experts),
                )?;
                for (n, t) in [("gate", gate_exps), ("up", up_exps)] {
                    check(
                        format!("blk.{i}.ffn_{n}_exps.weight"),
                        (t.k, t.rows),
                        (cfg.n_embd, moe.expert_ff),
                    )?;
                    if t.n_experts != moe.n_experts {
                        return Err(CoreError::ShapeMismatch {
                            name: format!("blk.{i}.ffn_{n}_exps.weight"),
                            found: vec![t.n_experts as u64],
                            expected: vec![moe.n_experts as u64],
                        });
                    }
                }
                check(
                    format!("blk.{i}.ffn_down_exps.weight"),
                    (down_exps.k, down_exps.rows),
                    (moe.expert_ff, cfg.n_embd),
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::fold_expert_scale;

    #[test]
    fn fold_expert_scale_moves_a_power_of_two_exactly() {
        let orig = [6.0e-5f32, 1.2e-4, 6.4e-4, 3.3e-4];
        let mut s = orig;
        let mut g = 1.0f32;
        fold_expert_scale(&mut s, &mut g);
        // The geometric mean is 2^-12.3.
        assert_eq!(g, 2f32.powi(-12));
        for (a, b) in s.iter().zip(orig) {
            assert_eq!(a * g, b, "the product must not move");
            assert!((0.125..8.0).contains(a), "{a} should be near 1");
        }
        // Nothing to fold: unchanged.
        let mut z = [0.0f32; 3];
        let mut g = 0.5;
        fold_expert_scale(&mut z, &mut g);
        assert_eq!(g, 0.5);
    }
}
