"""Two-GPU all-reduce through pinned host memory, for PCIe GPUs without peer access (RTX 4090).

vLLM's custom all-reduce and FlashInfer's PCIe all-reduce both need peer access, so on these GPUs every tensor-parallel
all-reduce goes through NCCL's shared-memory transport: about 60 us for one decode step's activations and 6-9 ms for a
2048-token prefill chunk. Here each rank's copy engine writes its partial sum into a host buffer both processes map
(kernel stores to host memory run at only 3.5-4.7 GB/s here, the copy engine at link speed). A kernel then raises this
rank's flag, waits for the peer's, reads the peer's partial (kernel loads from host run at link speed) and adds. FP16
addition is commutative, so both ranks hold bitwise identical results.

Ordering: a call counter in device memory numbers the calls. Before a rank overwrites its buffer it waits for the
peer's "done reading" word for the previous call; the last block to finish reading sets this rank's word. Nothing is
chosen or allocated on the host per call, so CUDA graphs capture it (three nodes: wait, copy, sum).

Measured (RTX 4090, hidden 5120 FP16): on a PCIe 4.0 x16 pair, 18 vs 59 us at one row, 74 vs 141 us at 16 rows and
2.8 vs 8.9 ms at 2048 rows. A pair with a PCIe 3.0 x8 GPU is link-bound either way and only gains up to about 40 KB.
At setup it times itself against NCCL on the actual pair and takes over only the sizes where it is faster.
Enabled for two-rank groups that lack vLLM's custom all-reduce; EXL3_HOST_ALLREDUCE=0 turns it off.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import uuid

import torch

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Control words, device memory: call counter and a done counter for the last-block handoff
struct HarCtrl { unsigned long long seq; unsigned int done; unsigned int pad; unsigned long long cur; unsigned long long go; };
// Host words per rank (each on its own 128-byte line): [0] data published for call n (single-copy path),
// [16] done reading the peer's call n, [32 + 16 c] chunk c of call n published (chunked path)

__device__ __forceinline__ unsigned long long har_ld_acquire(const unsigned long long* p)
{
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void har_st_release(unsigned long long* p, unsigned long long v)
{
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned long long har_ld_acquire_gpu(const unsigned long long* p)
{
    unsigned long long v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void har_st_release_gpu(unsigned long long* p, unsigned long long v)
{
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void har_spin(const unsigned long long* p, unsigned long long target)
{
    long long t0 = clock64();
    while (har_ld_acquire(p) < target)
        if (clock64() - t0 > 100000000000ll) __trap();   // ~40-60 s: the peer is gone
}

// Before this rank overwrites its slot: the peer must have finished reading the previous call's data
__global__ void har_wait_ack(const unsigned long long* peer_words, const HarCtrl* ctrl)
{
    har_spin(peer_words + 16, *((volatile const unsigned long long*) &ctrl->seq));
}

// After the copy engine published this rank's partial: raise the flag, wait for the peer's, read it and add
__global__ void __launch_bounds__(512) har_sum
(
    const uint4* __restrict__ in, uint4* __restrict__ out, int n16, int per_block,
    const uint4* peer, unsigned long long* my_words, const unsigned long long* peer_words, HarCtrl* ctrl
)
{
    __shared__ unsigned long long s_seq;
    if (threadIdx.x == 0)
    {
        s_seq = *((volatile unsigned long long*) &ctrl->seq) + 1ull;
        if (blockIdx.x == 0)
        {
            // Only block 0 polls host memory (many pollers saturate PCIe reads); it relays the peer's flag
            // to the other blocks through device memory
            har_st_release(my_words, s_seq);
            har_spin(peer_words, s_seq);
            har_st_release_gpu(&ctrl->go, s_seq);
        }
        else
        {
            long long t0 = clock64();
            while (har_ld_acquire_gpu(&ctrl->go) < s_seq)
                if (clock64() - t0 > 100000000000ll) __trap();
        }
    }
    __syncthreads();
    const unsigned long long seq = s_seq;
    const int start = blockIdx.x * per_block;
    const int end = min(start + per_block, n16);
    for (int i = start + threadIdx.x; i < end; i += blockDim.x)
    {
        uint4 a = in[i];
        uint4 b = __ldcv(peer + i);
        half2* ah = reinterpret_cast<half2*>(&a);
        const half2* bh = reinterpret_cast<const half2*>(&b);
        #pragma unroll
        for (int k = 0; k < 4; ++k) ah[k] = __hadd2(ah[k], bh[k]);
        out[i] = a;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        unsigned int d = atomicAdd(&ctrl->done, 1u);
        if (d == gridDim.x - 1)   // last block: every block has read the peer's slot
        {
            har_st_release(my_words + 16, seq);
            ctrl->done = 0u;
            *((volatile unsigned long long*) &ctrl->seq) = seq;
            __threadfence();
        }
    }
}

torch::Tensor har_all_reduce
(
    torch::Tensor x, int64_t mine, int64_t peer, int64_t my_words, int64_t peer_words,
    torch::Tensor ctrl, int64_t max_blocks
)
{
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.numel() % 8 == 0);
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = torch::empty_like(x);
    int64_t n16 = x.numel() / 8;
    if (n16 == 0) return out;
    HarCtrl* c = (HarCtrl*) ctrl.data_ptr();
    har_wait_ack<<<1, 1, 0, stream>>>((const unsigned long long*) peer_words, c);
    C10_CUDA_CHECK(cudaMemcpyAsync((void*) mine, x.data_ptr(), n16 * 16, cudaMemcpyDeviceToHost, stream));
    // Spread the reads from host memory over as many SMs as possible: each SM sustains only a few outstanding
    // PCIe reads, so a decode-sized message on 30 wide blocks read at a quarter of the link rate
    int blocks = (int) std::min<int64_t>(max_blocks, std::max<int64_t>(1, (n16 + 31) / 32));
    int per_block = (int) ((n16 + blocks - 1) / blocks);
    int threads = (int) std::min<int64_t>(512, ((per_block + 31) / 32) * 32);
    har_sum<<<blocks, threads, 0, stream>>>
    (
        (const uint4*) x.data_ptr(), (uint4*) out.data_ptr(), (int) n16, per_block, (const uint4*) peer,
        (unsigned long long*) my_words, (const unsigned long long*) peer_words, c
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Chunked path: this rank's partial leaves through the copy engine chunk by chunk on a side stream, each chunk
// followed by its flag, while the sum kernel's blocks read the peer's chunks as their flags arrive. The two PCIe
// directions overlap, which matters on links where either direction alone takes milliseconds.
__global__ void har_begin(const unsigned long long* peer_words, HarCtrl* ctrl)
{
    unsigned long long prev = *((volatile unsigned long long*) &ctrl->seq);
    har_spin(peer_words + 16, prev);                       // the peer has read this rank's previous data
    *((volatile unsigned long long*) &ctrl->cur) = prev + 1ull;
    __threadfence();
}

__global__ void har_flag(unsigned long long* flag, const HarCtrl* ctrl)
{
    __threadfence_system();
    har_st_release(flag, *((volatile const unsigned long long*) &ctrl->cur));
}

__global__ void __launch_bounds__(512) har_sum_chunked
(
    const uint4* __restrict__ in, uint4* __restrict__ out, int n16, int chunk16, int per_block,
    const uint4* peer, unsigned long long* my_words, const unsigned long long* peer_words, HarCtrl* ctrl
)
{
    __shared__ unsigned long long s_cur;
    const int start = blockIdx.x * per_block;
    if (threadIdx.x == 0)
    {
        s_cur = *((volatile unsigned long long*) &ctrl->cur);
        har_spin(peer_words + 32 + 16 * (start / chunk16), s_cur);
    }
    __syncthreads();
    const unsigned long long cur = s_cur;
    const int end = min(start + per_block, n16);
    for (int i = start + threadIdx.x; i < end; i += blockDim.x)
    {
        uint4 a = in[i];
        uint4 b = __ldcv(peer + i);
        half2* ah = reinterpret_cast<half2*>(&a);
        const half2* bh = reinterpret_cast<const half2*>(&b);
        #pragma unroll
        for (int k = 0; k < 4; ++k) ah[k] = __hadd2(ah[k], bh[k]);
        out[i] = a;
    }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        unsigned int d = atomicAdd(&ctrl->done, 1u);
        if (d == gridDim.x - 1)
        {
            har_st_release(my_words + 16, cur);
            ctrl->done = 0u;
            *((volatile unsigned long long*) &ctrl->seq) = cur;
            __threadfence();
        }
    }
}

struct HarSide { cudaStream_t stream = nullptr; cudaEvent_t fork = nullptr, join = nullptr; };

static HarSide& har_side(int device)
{
    static HarSide sides[64];
    HarSide& s = sides[device];
    if (!s.stream)
    {
        C10_CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&s.fork, cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&s.join, cudaEventDisableTiming));
    }
    return s;
}

torch::Tensor har_all_reduce_chunked
(
    torch::Tensor x, int64_t mine, int64_t peer, int64_t my_words, int64_t peer_words,
    torch::Tensor ctrl, int64_t max_blocks, int64_t chunks
)
{
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.numel() % 8 == 0);
    TORCH_CHECK(chunks >= 1 && chunks <= 16);
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    auto out = torch::empty_like(x);
    int64_t n16 = x.numel() / 8;
    if (n16 == 0) return out;
    HarCtrl* c = (HarCtrl*) ctrl.data_ptr();
    // Blocks never straddle chunks: chunk16 is a whole number of per_block slices
    int64_t bpc = std::max<int64_t>(1, max_blocks / chunks);
    int64_t per_block = std::max<int64_t>(256, (n16 + chunks * bpc - 1) / (chunks * bpc));
    int64_t chunk16 = per_block * bpc;
    int64_t nchunks = (n16 + chunk16 - 1) / chunk16;
    int64_t blocks = (n16 + per_block - 1) / per_block;
    HarSide& side = har_side(x.get_device());
    har_begin<<<1, 1, 0, stream>>>((const unsigned long long*) peer_words, c);
    C10_CUDA_CHECK(cudaEventRecord(side.fork, stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(side.stream, side.fork, 0));
    for (int64_t k = 0; k < nchunks; ++k)
    {
        int64_t a = k * chunk16, n = std::min<int64_t>(chunk16, n16 - a);
        C10_CUDA_CHECK(cudaMemcpyAsync((void*) (mine + a * 16), (const char*) x.data_ptr() + a * 16, n * 16,
                                       cudaMemcpyDeviceToHost, side.stream));
        har_flag<<<1, 1, 0, side.stream>>>((unsigned long long*) my_words + 32 + 16 * k, c);
    }
    har_sum_chunked<<<(int) blocks, 512, 0, stream>>>
    (
        (const uint4*) x.data_ptr(), (uint4*) out.data_ptr(), (int) n16, (int) chunk16, (int) per_block,
        (const uint4*) peer, (unsigned long long*) my_words, (const unsigned long long*) peer_words, c
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaEventRecord(side.join, side.stream));
    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, side.join, 0));
    return out;
}

int64_t har_register(int64_t ptr, int64_t size)
{
    void* p = (void*) ptr;
    cudaError_t e = cudaHostRegister(p, (size_t) size, cudaHostRegisterMapped | cudaHostRegisterPortable);
    TORCH_CHECK(e == cudaSuccess, "cudaHostRegister: ", cudaGetErrorString(e));
    void* d = nullptr;
    e = cudaHostGetDevicePointer(&d, p, 0);
    TORCH_CHECK(e == cudaSuccess, "cudaHostGetDevicePointer: ", cudaGetErrorString(e));
    return (int64_t) d;
}
"""

_CPP = r"""
#include <torch/extension.h>
torch::Tensor har_all_reduce(torch::Tensor x, int64_t mine, int64_t peer, int64_t my_words, int64_t peer_words,
                             torch::Tensor ctrl, int64_t max_blocks);
torch::Tensor har_all_reduce_chunked(torch::Tensor x, int64_t mine, int64_t peer, int64_t my_words,
                                     int64_t peer_words, torch::Tensor ctrl, int64_t max_blocks, int64_t chunks);
int64_t har_register(int64_t ptr, int64_t size);
"""

_ext = None


def _load():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline
        _ext = load_inline(name="exl3_host_allreduce_v5", cpp_sources=_CPP, cuda_sources=_CUDA,
                           functions=["har_all_reduce", "har_all_reduce_chunked", "har_register"], extra_cuda_cflags=["-O3"])
    return _ext


# The chunked path deadlocks unless the side stream runs concurrently with the spinning sum kernel, which the GPU's
# work queues do not guarantee (passes with CUDA_LAUNCH_BLOCKING=1, hangs without). Off until restructured.
CHUNKED = os.environ.get("EXL3_HAR_CHUNKED", "0") != "0"


class HostAllReduce:
    """All-reduce of FP16 tensors between the two ranks of `cpu_group`, up to `self.limit` bytes (set by calibrate)."""

    SLOT = 32 << 20          # bytes per rank (a 2048-token prefill chunk at hidden 5120 is 20 MiB)
    MAX_BLOCKS = 128
    WORDS = 4096             # per-rank flag words: 128-byte lines for the data flag, the ack and 16 chunk flags
    CHUNK = 1 << 20          # chunked (overlapped) path above 2 MiB: one chunk per MiB, at most 16

    def __init__(self, cpu_group, rank: int, device: torch.device):
        import torch.distributed as dist

        self.ext = _load()
        self.cpu_group, self.rank = cpu_group, rank
        per_rank = self.SLOT + self.WORDS
        size = 2 * per_rank
        names = [f"/dev/shm/exl3_har_{uuid.uuid4().hex}" if rank == 0 else None]
        dist.broadcast_object_list(names, src=dist.get_global_rank(cpu_group, 0), group=cpu_group)
        if rank == 0:
            fd = os.open(names[0], os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, size)
        dist.barrier(group=cpu_group)
        if rank != 0:
            fd = os.open(names[0], os.O_RDWR)
        self.mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        base = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        with torch.cuda.device(device):
            dbase = self.ext.har_register(base, size)
        dist.barrier(group=cpu_group)
        if rank == 0:
            os.unlink(names[0])   # both processes hold the mapping; the name is no longer needed
        mine, peer = dbase + rank * per_rank, dbase + (1 - rank) * per_rank
        self.args = (mine, peer, mine + self.SLOT, peer + self.SLOT)
        self.ctrl = torch.zeros(4, dtype=torch.int64, device=device)
        self.use = None      # per calibrated size bucket: (upper bytes, use this path), set by calibrate
        self.device = device
        self.limit = self.SLOT

    def should_use(self, x: torch.Tensor) -> bool:
        if not (x.dtype == torch.half and x.is_cuda and x.numel() % 8 == 0 and 0 < x.numel() * 2 <= self.limit):
            return False
        if self.use is None:
            return True
        nbytes = x.numel() * 2
        return next((u for upper, u in self.use if nbytes <= upper), False)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        nbytes = x.numel() * 2
        if CHUNKED and nbytes > 2 * self.CHUNK:
            chunks = min(16, nbytes // self.CHUNK)
            return self.ext.har_all_reduce_chunked(x, *self.args, self.ctrl, self.MAX_BLOCKS, chunks)
        return self.ext.har_all_reduce(x, *self.args, self.ctrl, self.MAX_BLOCKS)

    def calibrate(self, other) -> list[tuple[int, float, float]]:
        """Time this path against `other` (a function all-reducing a tensor) at growing sizes on both ranks, and use
        it up to the largest size before the first one where `other` is faster. Rank 0 decides for both."""
        import time

        import torch.distributed as dist

        rows = []
        for kib in (8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096, 8192, 16384, 32768):
            x = torch.ones(kib * 512, dtype=torch.half, device=self.device)
            n = 200 if kib <= 512 else 20
            times = []
            for fn in (self, other):
                for _ in range(5):
                    fn(x)
                torch.cuda.synchronize()
                dist.barrier(group=self.cpu_group)
                t = time.perf_counter()
                for _ in range(n):
                    fn(x)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t) / n * 1e6)
            rows.append((kib << 10, times[0], times[1]))
        # Per size bucket: use this path where it beat the other one (buckets end at the calibrated sizes)
        use = [(nbytes, host_us < other_us) for nbytes, host_us, other_us in rows]
        decided = [use]
        dist.broadcast_object_list(decided, src=dist.get_global_rank(self.cpu_group, 0), group=self.cpu_group)
        self.use = decided[0]
        self.limit = max((b for b, u in self.use if u), default=0)
        return rows


def _log_calibration(rank: int, rows, limit: int) -> None:
    if rank != 0:
        return
    from vllm.logger import init_logger
    table = "  ".join(f"{b >> 10}K {h:.0f}/{o:.0f}us" for b, h, o in rows)
    init_logger("vllm.exl3").warning("exl3 host all-reduce (host/NCCL): %s -> used for KiB sizes %s", table,
                                     [b >> 10 for b, h, o in rows if h < o] or "none")


def patch_vllm() -> None:
    """Route vLLM's FP16 tensor-parallel all-reduces through HostAllReduce on two-rank groups without peer access."""
    if os.environ.get("EXL3_HOST_ALLREDUCE", "1") == "0":
        return
    try:
        from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    except ImportError:
        return
    original = CudaCommunicator.all_reduce
    if getattr(original, "_exl3", False):
        return

    def all_reduce(self, input_):
        har = getattr(self, "_exl3_har", 0)
        if har == 0:   # first call: collective setup (both ranks reach their first all-reduce together)
            ca = getattr(self, "ca_comm", None)
            usable = self.world_size == 2 and (ca is None or getattr(ca, "disabled", True))
            har = HostAllReduce(self.cpu_group, self.rank_in_group, self.device) if usable else None
            if har is not None:
                rows = har.calibrate(lambda t: original(self, t))
                _log_calibration(self.rank_in_group, rows, har.limit)
                if har.limit == 0:
                    har = None
            self._exl3_har = har
        if har is not None and har.should_use(input_):
            return har(input_)
        return original(self, input_)

    all_reduce._exl3 = True
    CudaCommunicator.all_reduce = all_reduce
