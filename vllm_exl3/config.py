"""EXL3 quantization method for vLLM, running exllamav3's own kernels.

An EXL3 checkpoint stores each quantized linear layer as `trellis` (int16, one 16x16 tile per entry; the tile width
gives the bitrate), `suh` and `svh` (FP16 input and output vectors applied around 128-wide Hadamard transforms) and
`mul1` (codebook marker). vLLM fuses some projections (q/k/v, gate/up, the GDN qkv/z); each part keeps its own EXL3
tensors, runs as its own exllamav3 LinearEXL3, and the outputs are concatenated in shard order. The quantized token
embedding (`trellis` + `signs`, 8 bits) stays quantized on the GPU; each step decodes only the rows it looks up.

Prototype scope: FP16 activations; tensor parallelism slices the EXL3 tensors per rank (see _shard_tensor). The matmul
and the embedding lookup run as the custom ops exl3::linear and exl3::embed so vLLM's torch.compile and CUDA graphs can
include them.
"""
from __future__ import annotations

import json
import os
import traceback
import weakref

import torch
from torch.nn import Parameter

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.utils import set_weight_attrs

logger = init_logger(__name__)

# vLLM layer name -> the checkpoint projections it fuses, in output order (Qwen3.5 / Qwen3-Next families)
PACKED = {
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "gate_up_proj": ["gate_proj", "up_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
}
TENSOR_DTYPES = {"trellis": torch.int16, "suh": torch.half, "svh": torch.half, "su": torch.int16,
                 "sv": torch.int16, "mul1": torch.int32, "mcg": torch.int32}
QKV_ORDER = {"q": 0, "k": 1, "v": 2}

# torch.compile cannot trace into exllamav3's C++ objects, so the matmul is a custom op over a per-process registry:
# layer id -> the layer's LinearEXL3 parts. The fake implementation gives compile the output shape; the kernels run
# on the current stream, so CUDA graphs capture them. The layer owns its parts and the registry only refers to them,
# so a layer vLLM discards (the MTP drafter's copy of the output head, replaced by the target's) frees its tensors.
class _MultiGemm:
    """Fused exl3_mgemm runner for packed projections (gate/up, GDN qkv/z, attn q/k/v) sharing K and codebook.

    Runs in one kernel launch for decode/verification batch sizes (min_m <= m <= max_m) using small per-device static
    scratch buffers so output pointer tables stay constant across CUDA graph captures and calls.
    """

    MAX_M = 24
    _SCRATCH_XH: dict[tuple, torch.Tensor] = {}
    _SCRATCH_OUT: dict[tuple, tuple[list[torch.Tensor], torch.Tensor]] = {}

    def __init__(self, linears: list):
        import math
        from exllamav3.ext import exllamav3_ext as ext

        self._ext = ext
        self.linears = linears
        self.K = linears[0].K
        self.mcg = linears[0].mcg
        self.mul1 = linears[0].mul1
        self.in_features = linears[0].in_features
        self.widths = [lin.out_features for lin in linears]
        dev = linears[0].trellis.device
        n_parts = len(linears)
        self._n_parts = n_parts

        xh_key = (dev, n_parts, self.in_features)
        xh = self._SCRATCH_XH.get(xh_key)
        if xh is None:
            xh = torch.empty((n_parts * self.MAX_M * self.in_features,), dtype=torch.half, device=dev)
            self._SCRATCH_XH[xh_key] = xh
        self._xh = xh

        widths_key = (dev, tuple(self.widths))
        cached_out = self._SCRATCH_OUT.get(widths_key)
        if cached_out is None:
            outs_buf = [torch.empty((self.MAX_M, w), dtype=torch.half, device=dev) for w in self.widths]
            dummy_w = math.gcd(*self.widths) if len(set(self.widths)) > 1 else max(self.widths)
            c_dummy = torch.empty((1, self.MAX_M, dummy_w), dtype=torch.half, device=dev)
            cached_out = (outs_buf, c_dummy)
            self._SCRATCH_OUT[widths_key] = cached_out
        self._outs_buf, self._c_dummy = cached_out

        self._suh_ptrs = torch.tensor([lin.suh.data_ptr() for lin in linears], dtype=torch.int64, device=dev)
        self.max_m = self.MAX_M
        uniform = len(set(self.widths)) == 1
        if uniform:
            # Uniform widths (e.g. gate_up_proj): non-sliced mgemm wins for m >= 3 (m <= 2 prefers int8 GEMV).
            self.sliced = False
            self.min_m = 3 if self.widths[0] >= 4096 else 1
            self._b_ptrs = torch.tensor([lin.trellis.data_ptr() for lin in linears], dtype=torch.int64, device=dev)
            self._svh_ptrs = torch.tensor([lin.svh.data_ptr() for lin in linears], dtype=torch.int64, device=dev)
            self._c_ptrs = torch.tensor([o.data_ptr() for o in self._outs_buf], dtype=torch.int64, device=dev)
            self._size_n = torch.tensor(self.widths, dtype=torch.int32, device=dev)
            self._n_stride = None
            self._had_src = None
            self._num_had_src = 0
        else:
            # Unequal widths (e.g. GDN qkv/z, attn q/k/v): sliced mode splits into equal gcd-wide z-groups so wide
            # matrices don't leave narrow ones idle; wins at every m = 1..24.
            self.sliced = True
            self.min_m = 1
            slice_w = math.gcd(*self.widths)
            sb, ssvh, sc, ssn, sns, shs = [], [], [], [], [], []
            for si, lin in enumerate(linears):
                tile_bytes = lin.trellis.stride(1) * lin.trellis.element_size()
                for so in range(0, lin.out_features, slice_w):
                    sb.append(lin.trellis.data_ptr() + (so // 16) * tile_bytes)
                    ssvh.append(lin.svh.data_ptr() + so * lin.svh.element_size())
                    sc.append(self._outs_buf[si].data_ptr() + so * 2)
                    ssn.append(slice_w)
                    sns.append(lin.out_features)
                    shs.append(si)
            self._b_ptrs = torch.tensor(sb, dtype=torch.int64, device=dev)
            self._svh_ptrs = torch.tensor(ssvh, dtype=torch.int64, device=dev)
            self._c_ptrs = torch.tensor(sc, dtype=torch.int64, device=dev)
            self._size_n = torch.tensor(ssn, dtype=torch.int32, device=dev)
            self._n_stride = torch.tensor(sns, dtype=torch.int32, device=dev)
            self._had_src = torch.tensor(shs, dtype=torch.int32, device=dev)
            self._num_had_src = n_parts

    @classmethod
    def maybe_build(cls, linears: list) -> "_MultiGemm | None":
        if len(linears) < 2 or os.environ.get("EXL3_MGEMM", "0") == "0":
            return None
        import math
        first = linears[0]
        if any(
            lin.K != first.K
            or lin.mcg != first.mcg
            or lin.mul1 != first.mul1
            or lin.in_features != first.in_features
            or lin.trellis.device != first.trellis.device
            or lin.default_out_dtype != torch.half
            or lin.bias is not None
            for lin in linears
        ):
            return None
        if math.gcd(*[lin.out_features for lin in linears]) % 128 != 0:
            return None
        return cls(linears)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = x.shape[0]
        x3 = x.unsqueeze(0)
        # Contiguous (n_parts, m, in_features) view at offset 0: exl3_mgemm addresses slabs as A_had + j * m * k.
        xh = self._xh[: self._n_parts * m * self.in_features].view(self._n_parts, m, self.in_features)
        c_dummy = self._c_dummy[:, :m, :]
        if self.sliced:
            self._ext.exl3_mgemm(
                x3, self._b_ptrs, c_dummy, self._suh_ptrs, xh, self._svh_ptrs,
                None, None, self.K, -1, self.mcg, self.mul1, -1, -1, 0, 1,
                self._size_n, self._c_ptrs, self._n_stride, self._had_src, self._num_had_src,
            )
        else:
            self._ext.exl3_mgemm(
                x3, self._b_ptrs, c_dummy, self._suh_ptrs, xh, self._svh_ptrs,
                None, None, self.K, -1, self.mcg, self.mul1, -1, -1, 0, 1,
                self._size_n, self._c_ptrs,
            )
        return torch.cat([buf[:m] for buf in self._outs_buf], dim=-1)


class _Kernels:
    __slots__ = ("linears", "mgemm", "__weakref__")

    def __init__(self, linears: list):
        self.linears = linears
        self.mgemm = _MultiGemm.maybe_build(linears)


_LAYERS: list[weakref.ref] = []
_TRACE_ROWS = os.environ.get("EXL3_TRACE_ROWS", "0") != "0"   # log output-head calls on more rows than decode uses
_traced: set[int] = set()
_EMBEDDINGS: "weakref.WeakSet" = weakref.WeakSet()
_HOST_EMBEDS: list[tuple[torch.Tensor, int]] = []
_HOST_RESIDENT: dict[tuple, torch.Tensor] = {}

# Tensors already resident, by content. The MTP drafter loads the output head and the embedding from the same checkpoint
# tensors as the target; vLLM then shares the target's modules, but holding one copy from the start keeps the drafter's
# duplicates (about 1.1 GB per GPU) from ever being resident.
_RESIDENT: dict[tuple, torch.Tensor] = {}


def _dedupe(t: torch.Tensor) -> torch.Tensor:
    if t.numel() * t.element_size() < (1 << 20):
        return t
    flat = t.view(-1).view(torch.int16) if t.element_size() == 2 else t.view(-1)
    key = (t.dtype, tuple(t.shape), t.device, int(flat[::max(1, flat.numel() // 65536)].sum(dtype=torch.int64)))
    store = _HOST_RESIDENT if t.device.type == "cpu" else _RESIDENT
    seen = store.get(key)
    if seen is not None and torch.equal(seen, t):
        return seen
    store[key] = t
    return t


def _memory_report() -> str:
    """Live EXL3 tensors (shared ones counted once) and allocator state, for the startup trace."""
    seen, nbytes, live = set(), 0, 0
    tensors = []
    for ref in _LAYERS:
        kernels = ref()
        if kernels is None:
            continue
        live += 1
        for lin in kernels.linears:
            tensors += [getattr(lin, n, None) for n in ("trellis", "suh", "svh", "su", "sv")]
    for emb in _EMBEDDINGS:
        tensors += [emb.trellis, emb.signs]
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            nbytes += t.numel() * t.element_size()
    return (f"{live}/{len(_LAYERS)} EXL3 layers live, {len(_EMBEDDINGS)} quantized embeddings, "
            f"{nbytes / 2**30:.2f} GiB of EXL3 tensors; allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
            f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB")


@torch.library.custom_op("exl3::linear", mutates_args=())
def exl3_linear(x: torch.Tensor, layer_id: int, out_features: int) -> torch.Tensor:
    x = x.contiguous()
    kernels = _LAYERS[layer_id]()
    mg = kernels.mgemm
    if mg is not None and mg.min_m <= x.shape[0] <= mg.max_m:
        return mg.forward(x)
    outs = [lin.forward(x, {}) for lin in kernels.linears]
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)


@exl3_linear.register_fake
def _(x: torch.Tensor, layer_id: int, out_features: int) -> torch.Tensor:
    return x.new_empty((x.shape[0], out_features))


@torch.library.custom_op("exl3::embed", mutates_args=())
def exl3_embed(ids: torch.Tensor, trellis: torch.Tensor, signs: torch.Tensor, bits: int, hidden: int) -> torch.Tensor:
    """Rows `ids` of a quantized embedding table, decoded to FP16."""
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.ngram_codec import GROUP_DIM

    n, groups = ids.shape[0], signs.shape[0]
    out = torch.empty((n * groups, GROUP_DIM), dtype=torch.half, device=ids.device)
    if n:
        rows = trellis.index_select(0, ids)
        ext.ngram_dequant(rows.view(n * groups, -1), bits, None, signs, out, True)
    out = out.view(n, groups * GROUP_DIM)
    return out if out.shape[1] == hidden else out[:, :hidden].contiguous()


@exl3_embed.register_fake
def _(ids: torch.Tensor, trellis: torch.Tensor, signs: torch.Tensor, bits: int, hidden: int) -> torch.Tensor:
    return ids.new_empty((ids.shape[0], hidden), dtype=torch.half)


_GATHER_PINNED_KERNEL = None


def _get_gather_pinned_kernel():
    global _GATHER_PINNED_KERNEL
    if _GATHER_PINNED_KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _gather_pinned_i16(src_ptr, ids_ptr, dst_ptr, n_rows, row_elems: tl.constexpr, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            col_blk = tl.program_id(1)
            if row >= n_rows:
                return
            idx = tl.load(ids_ptr + row).to(tl.int64)
            offs = col_blk * BLOCK + tl.arange(0, BLOCK)
            mask = offs < row_elems
            src = src_ptr.to(tl.pointer_type(tl.int16))
            vals = tl.load(src + idx * row_elems + offs, mask=mask, other=0)
            tl.store(dst_ptr + row * row_elems + offs, vals, mask=mask)

        _GATHER_PINNED_KERNEL = _gather_pinned_i16
    return _GATHER_PINNED_KERNEL


@torch.library.custom_op("exl3::embed_host", mutates_args=())
def exl3_embed_host(ids: torch.Tensor, embed_id: int, signs: torch.Tensor, bits: int, hidden: int) -> torch.Tensor:
    """Rows `ids` of a host-pinned quantized embedding table, gathered over UVA and decoded to FP16."""
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.ngram_codec import GROUP_DIM

    host_tbl, cols = _HOST_EMBEDS[embed_id]
    n, groups = ids.shape[0], signs.shape[0]
    out = torch.empty((n * groups, GROUP_DIM), dtype=torch.half, device=ids.device)
    if n:
        ids = ids.contiguous()
        rows = torch.empty((n, cols), dtype=torch.int16, device=ids.device)
        grid = (n, (cols + 1023) // 1024)
        _get_gather_pinned_kernel()[grid](host_tbl.data_ptr(), ids, rows, n, cols, 1024)
        ext.ngram_dequant(rows.view(n * groups, -1), bits, None, signs, out, True)
    out = out.view(n, groups * GROUP_DIM)
    return out if out.shape[1] == hidden else out[:, :hidden].contiguous()


@exl3_embed_host.register_fake
def _(ids: torch.Tensor, embed_id: int, signs: torch.Tensor, bits: int, hidden: int) -> torch.Tensor:
    return ids.new_empty((ids.shape[0], hidden), dtype=torch.half)


def _shard_key(shard_id):
    """Hashable form of a vLLM shard id (None, an int, 'q'/'k'/'v', or a tuple spanning several shards)."""
    return tuple(shard_id) if isinstance(shard_id, list) else shard_id


def _shard_order(shard_id) -> int:
    if shard_id is None:
        return 0
    if isinstance(shard_id, tuple):
        return _shard_order(shard_id[0])
    if isinstance(shard_id, str):
        return QKV_ORDER[shard_id]
    return int(shard_id)


def _shard_tensor(layer, shard, suffix: str, t: torch.Tensor) -> torch.Tensor:
    """This rank's slice of one EXL3 tensor, as exllamav3's own tensor parallelism slices it.

    Column-parallel layers (and the vocab-parallel head) keep this rank's slice of every logical output shard: svh by
    channel, trellis by 16-wide tile column. Row-parallel layers keep a slice of the inputs: suh by channel, trellis
    by tile row; each rank applies the output transform to its partial sum, and since that transform is linear,
    vLLM's all-reduce still adds up to the full result. Slices fall on 128-channel boundaries, the Hadamard block size.
    """
    from vllm.model_executor.layers.linear import QKVParallelLinear, ReplicatedLinear, RowParallelLinear

    size = getattr(layer, "tp_size", 1)
    if size == 1 or isinstance(layer, ReplicatedLinear) or suffix in ("mul1", "mcg"):
        return t
    rank = layer.tp_rank

    def ranges(total, sizes):
        out, base = [], 0
        for s in sizes:
            if s % (128 * size):
                raise ValueError(f"exl3: shard of {s} channels does not split into 128-aligned parts for TP={size}")
            per = s // size
            out.append((base + rank * per, base + (rank + 1) * per))
            base += s
        if base != total:
            raise ValueError(f"exl3: logical shards {sizes} do not cover {total} channels")
        return out

    if isinstance(layer, RowParallelLinear):
        if suffix == "suh":
            (a, b), = ranges(t.shape[0], [t.shape[0]])
            return t[a:b]
        if suffix == "trellis":
            (a, b), = ranges(t.shape[0] * 16, [t.shape[0] * 16])
            return t[a // 16:b // 16]
        if suffix in ("su", "sv"):
            raise NotImplementedError("exl3: packed su/sv with tensor parallelism")
        return t
    if suffix not in ("svh", "trellis"):
        if suffix in ("su", "sv"):
            raise NotImplementedError("exl3: packed su/sv with tensor parallelism")
        return t
    if isinstance(layer, QKVParallelLinear) and shard in ("k", "v") and layer.num_kv_head_replicas > 1:
        raise NotImplementedError("exl3: replicated KV heads (num_kv_heads < tensor parallel size)")
    if isinstance(layer, ParallelLMHead) and layer.num_embeddings_per_partition * size != layer.num_embeddings_padded:
        raise NotImplementedError("exl3: vocab padding with tensor parallelism")
    total = t.shape[0] if suffix == "svh" else t.shape[1] * 16
    sizes = [layer.output_sizes[i] for i in shard] if isinstance(shard, tuple) else [total]
    pieces = ranges(total, sizes)
    if suffix == "svh":
        return torch.cat([t[a:b] for a, b in pieces])
    return torch.cat([t[:, a // 16:b // 16] for a, b in pieces], dim=1)


def _load_weight_map(model_name: str) -> tuple[dict[str, str], str]:
    """Return (tensor_name -> relative_safetensors_file, source_path) for a local sharded or single-file checkpoint."""
    index = os.path.join(model_name, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"], index
    single = os.path.join(model_name, "model.safetensors")
    if os.path.exists(single):
        from safetensors import safe_open

        with safe_open(single, framework="pt", device="cpu") as f:
            return {k: "model.safetensors" for k in f.keys()}, single
    if os.path.isdir(model_name):
        shards = sorted(f for f in os.listdir(model_name) if f.endswith(".safetensors"))
        if shards:
            from safetensors import safe_open

            weight_map: dict[str, str] = {}
            for shard in shards:
                with safe_open(os.path.join(model_name, shard), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        weight_map[k] = shard
            return weight_map, model_name
    raise ValueError(
        f"exl3: no safetensors checkpoint found in {model_name!r}; "
        "the EXL3 method needs a local checkpoint directory containing model.safetensors.index.json or *.safetensors"
    )


@register_quantization_config("exl3")
class Exl3Config(QuantizationConfig):

    def __init__(self, raw: dict):
        super().__init__()
        self.raw = raw
        self.suffixes: dict[str, set[str]] = {}   # projection name stored as EXL3 -> its tensor suffixes
        self.quantized_embedding = False

    def __repr__(self) -> str:
        return (f"Exl3Config(bits={self.raw.get('bits')}, head_bits={self.raw.get('head_bits')}, "
                f"projections={sorted(self.suffixes)})")

    def get_name(self) -> str:
        return "exl3"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "Exl3Config":
        return cls(config)

    def maybe_update_config(self, model_name: str, hf_config=None, revision=None):
        """Learn from the checkpoint safetensors headers which projections are EXL3 (e.g. GDN in_proj_a/b are plain)."""
        weight_map, source = _load_weight_map(model_name)
        by_leaf: dict[str, set[str]] = {}
        for name in weight_map:
            module, _, suffix = name.rpartition(".")
            if module.startswith("model.visual"):
                continue
            if module.endswith("embed_tokens"):
                self.quantized_embedding |= suffix == "trellis"
                continue
            by_leaf.setdefault(module.rsplit(".", 1)[-1], set()).add(suffix)
        self.suffixes = {leaf: s for leaf, s in by_leaf.items() if "trellis" in s}
        mixed = [leaf for leaf, s in self.suffixes.items() if "weight" in s]
        if mixed:
            raise ValueError(f"exl3: projections stored both quantized and unquantized: {mixed}")
        logger.info("exl3: %d EXL3 projection types from %s (quantized embedding: %s)", len(self.suffixes), source,
                    self.quantized_embedding)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if not isinstance(layer, (LinearBase, ParallelLMHead)):
            return None
        if not self.suffixes:
            raise RuntimeError("exl3: the checkpoint index was not read (maybe_update_config did not run)")
        leaf = prefix.rsplit(".", 1)[-1]
        parts = PACKED.get(leaf, [leaf])
        stored = [p in self.suffixes for p in parts]
        if all(stored):
            return Exl3LinearMethod(set().union(*(self.suffixes[p] for p in parts)))
        if any(stored):
            raise ValueError(f"exl3: {prefix} fuses EXL3 and unquantized projections {parts}")
        return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None


class Exl3LinearMethod(LinearMethodBase):
    """Linear layer (possibly fused) whose parts are EXL3 tensors run by exllamav3's LinearEXL3."""

    def __init__(self, suffixes: set[str]):
        self.suffixes = sorted(s for s in suffixes if s in TENSOR_DTYPES)

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        layer.exl3_in = input_size_per_partition
        layer.exl3_out = sum(output_partition_sizes)
        layer.exl3_parts = {}

        # Placeholders: each part's tensors have their own shapes (the bitrate varies by projection), so the loader
        # files them by shard id and process_weights_after_loading builds the kernels.
        def load(param, loaded_weight, loaded_shard_id=None):
            shard = _shard_key(getattr(loaded_weight, "shard_id", loaded_shard_id))
            piece = _shard_tensor(layer, shard, param.exl3_suffix, loaded_weight)
            piece = _dedupe(piece.to(param.device).contiguous())
            layer.exl3_parts.setdefault(shard, {})[param.exl3_suffix] = piece

        for suffix in self.suffixes:
            param = Parameter(torch.empty(0, dtype=TENSOR_DTYPES[suffix]), requires_grad=False)
            set_weight_attrs(param, {"weight_loader": load, "exl3_suffix": suffix})
            layer.register_parameter(suffix, param)

    def process_weights_after_loading(self, layer) -> None:
        from exllamav3.modules.quant.exl3 import LinearEXL3

        parts = sorted(layer.exl3_parts.items(), key=lambda kv: _shard_order(kv[0]))
        if not parts:
            raise RuntimeError(f"exl3: no tensors were loaded into {type(layer).__name__}")
        linears = []
        for shard, t in parts:
            suh, svh = t.get("suh"), t.get("svh")
            in_features = suh.shape[0] if suh is not None else t["su"].shape[0] * 16
            out_features = svh.shape[0] if svh is not None else t["sv"].shape[0] * 16
            if in_features != layer.exl3_in:
                raise ValueError(f"exl3: shard {shard} has {in_features} inputs, layer expects {layer.exl3_in}")
            linears.append(LinearEXL3(None, in_features, out_features, su=t.get("su"), sv=t.get("sv"), suh=suh,
                                      svh=svh, trellis=t["trellis"], mcg=t.get("mcg"), mul1=t.get("mul1"),
                                      out_dtype=torch.half, key=f"{type(layer).__name__}[{shard}]"))
        total = sum(lin.out_features for lin in linears)
        if total != layer.exl3_out:
            raise ValueError(f"exl3: parts produce {total} outputs, layer expects {layer.exl3_out}")
        layer.exl3_kernels = _Kernels(linears)
        if isinstance(layer, ParallelLMHead) and os.environ.get("EXL3_DRAFT_VOCAB") and len(linears) == 1:
            _build_sparse_head(layer, linears[0], os.environ["EXL3_DRAFT_VOCAB"])
        layer.exl3_id = len(_LAYERS)
        _LAYERS.append(weakref.ref(layer.exl3_kernels))
        layer.exl3_parts = None

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if x2.shape[0] == 0:
            return x.new_empty(*shape[:-1], layer.exl3_out)
        if _TRACE_ROWS and layer.exl3_out >= 65536 and x2.shape[0] > 144 and x2.shape[0] not in _traced:
            _traced.add(x2.shape[0])
            logger.warning("exl3: output head on %d rows (%s) from\n%s", x2.shape[0], _memory_report(),
                           "".join(traceback.format_stack(limit=24)[:-1]))
        if x2.dtype != torch.half:
            x2 = x2.half()
        y = torch.ops.exl3.linear(x2, layer.exl3_id, layer.exl3_out)
        if bias is not None:
            y = y + bias
        return y.view(*shape[:-1], y.shape[-1])


_SPARSE: dict = {}


def _build_sparse_head(layer, lin, vocab_path: str) -> None:
    """Dense FP16 columns of the output head for a fixed token subset, on every rank, for drafting.

    The MTP drafter shares the target's EXL3 head and normally runs all 248k vocabulary columns (vocab-parallel,
    then a reduction across ranks) for every draft token. exllamav3 drafts through a sparse head of the most frequent
    tokens instead; this is the static counterpart: the ids in `vocab_path` (see tools/build_draft_vocab.py).
    Each rank decodes the columns from the full head in the checkpoint, so loading needs no collective (a 168 MB NCCL
    all-reduce at load time failed intermittently with "resource already mapped"). Verification still runs the full
    head, so the subset only limits which tokens can be drafted.
    """
    import numpy as np
    from safetensors import safe_open
    from vllm.config import get_current_vllm_config
    from exllamav3.modules.quant.exl3 import LinearEXL3

    device = lin.trellis.device
    key = (vocab_path, str(device))
    if key not in _SPARSE:
        model_dir = get_current_vllm_config().model_config.model
        index, _ = _load_weight_map(model_dir)
        t = {}
        for name in ("trellis", "suh", "svh", "mul1"):
            k = f"lm_head.{name}"
            if k in index:
                with safe_open(os.path.join(model_dir, index[k]), "pt", device="cpu") as f:
                    t[name] = f.get_tensor(k).to(device)
        full = LinearEXL3(None, t["suh"].shape[0], t["svh"].shape[0], suh=t["suh"], svh=t["svh"],
                          trellis=t["trellis"], mul1=t.get("mul1"), out_dtype=torch.half)
        ids = torch.from_numpy(np.load(vocab_path)).to(torch.int64).to(device)
        w = torch.empty((full.in_features, len(ids)), dtype=torch.half, device=device)
        full.reconstruct_columns(ids, w)
        del full, t
        torch.cuda.empty_cache()
        _SPARSE[key] = (w, ids)
        logger.warning("exl3: sparse draft head with %d tokens from %s", len(ids), vocab_path)
    layer.exl3_sparse_w, layer.exl3_sparse_ids = _SPARSE[key]


def _patch_mtp_sparse_head() -> None:
    """Qwen3.5 MTP drafting through the sparse head (used when the speculative config sets
    use_local_argmax_reduction, which routes greedy drafting through get_top_tokens)."""
    try:
        from vllm.models.qwen3_5.nvidia.mtp import Qwen3_5MTP
    except ImportError:
        return
    original = Qwen3_5MTP.get_top_tokens
    if getattr(original, "_exl3", False):
        return

    def get_top_tokens(self, hidden_states, spec_step_idx: int = 0):
        w = getattr(self.lm_head, "exl3_sparse_w", None)
        if w is None:
            return original(self, hidden_states, spec_step_idx)
        logits = torch.matmul(hidden_states.to(w.dtype), w)
        return self.lm_head.exl3_sparse_ids[logits.argmax(dim=-1)]

    get_top_tokens._exl3 = True
    Qwen3_5MTP.get_top_tokens = get_top_tokens


class Exl3EmbeddingMethod(QuantizeMethodBase):
    """Token embedding kept as exllamav3's quantized row trellis (vocab-parallel); lookups decode their rows.

    With EXL3_HOST_EMBED=1 the quantized row trellis stays in pinned host memory (~640 MiB/GPU freed for KV cache at
    TP=2) and each step gathers only the looked-up rows over UVA (~4.5 us for decode, CUDA-graph safe).
    """

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size, output_size,
                       params_dtype, **extra_weight_attrs):
        rows = sum(output_partition_sizes)
        use_host = os.environ.get("EXL3_HOST_EMBED", "0") != "0"
        layer._exl3_use_host = use_host
        layer._exl3_host_trellis = None

        def load(param, loaded_weight, loaded_shard_id=None):
            if param.exl3_suffix == "signs":
                param.data = loaded_weight.to(param.device, torch.half).contiguous()
                return
            si = layer.shard_indices   # this rank's vocabulary slice; padding rows stay zero and are never looked up
            piece = loaded_weight[si.org_vocab_start_index:si.org_vocab_end_index]
            if use_host:
                data = torch.zeros((rows, piece.shape[1]), dtype=torch.int16, pin_memory=True)
                data[:piece.shape[0]].copy_(piece)
                layer._exl3_host_trellis = _dedupe(data)
                return
            data = torch.zeros((rows, piece.shape[1]), dtype=torch.int16, device=param.device)
            data[:piece.shape[0]] = piece.to(param.device)
            param.data = _dedupe(data)

        for suffix, dtype in (("trellis", torch.int16), ("signs", torch.half)):
            param = Parameter(torch.empty(0, dtype=dtype), requires_grad=False)
            set_weight_attrs(param, {"weight_loader": load, "exl3_suffix": suffix})
            layer.register_parameter(suffix, param)

    def process_weights_after_loading(self, layer) -> None:
        _EMBEDDINGS.add(layer)
        groups = layer.signs.shape[0]
        tbl = layer._exl3_host_trellis if layer._exl3_use_host else layer.trellis
        layer.exl3_bits = (tbl.shape[1] // groups - 1) // 16
        if tbl.shape[1] != groups * (1 + 16 * layer.exl3_bits):
            raise ValueError(f"exl3: unexpected embedding row width {tbl.shape[1]} for {groups} groups")
        if layer._exl3_use_host:
            layer.exl3_host_id = len(_HOST_EMBEDS)
            _HOST_EMBEDS.append((tbl, tbl.shape[1]))
            logger.warning("exl3: host-pinned embedding (%.1f MiB freed from GPU)", tbl.numel() * tbl.element_size() / (1 << 20))

    def embedding(self, layer, input_: torch.Tensor) -> torch.Tensor:
        if layer._exl3_use_host:
            y = torch.ops.exl3.embed_host(input_.reshape(-1), layer.exl3_host_id, layer.signs, layer.exl3_bits, layer.embedding_dim)
        else:
            y = torch.ops.exl3.embed(input_.reshape(-1), layer.trellis, layer.signs, layer.exl3_bits, layer.embedding_dim)
        return y.view(*input_.shape, y.shape[-1])

    def apply(self, layer, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError("exl3: a quantized input embedding is not an output head")


def _patch_embedding_init() -> None:
    """Give input embeddings built without a quant_config (Qwen3.5 and its MTP drafter build theirs that way) the EXL3
    method when the active checkpoint stores the embedding quantized."""
    from vllm.config import get_current_vllm_config

    original = VocabParallelEmbedding.__init__
    if getattr(original, "_exl3", False):
        return

    def __init__(self, num_embeddings, embedding_dim, *args, **kwargs):
        if (not args and not isinstance(self, ParallelLMHead) and kwargs.get("quant_config") is None
                and kwargs.get("quant_method") is None):
            cfg = get_current_vllm_config().quant_config
            if isinstance(cfg, Exl3Config) and cfg.quantized_embedding:
                kwargs["quant_method"] = Exl3EmbeddingMethod()
        original(self, num_embeddings, embedding_dim, *args, **kwargs)

    __init__._exl3 = True
    VocabParallelEmbedding.__init__ = __init__


def _patch_prompt_logprob_chunk() -> None:
    """vLLM computes prompt log-probabilities 1024 rows at a time and sizes the KV cache to leave room for that peak:
    1024 x 248k-vocab FP32 logits is 1 GB, which with allocator growth kept 1.9 GiB per GPU out of the KV cache.
    Smaller chunks (EXL3_PROMPT_LOGPROB_CHUNK, default 128; 0 keeps vLLM's) only slow prompt_logprobs requests."""
    chunk = int(os.environ.get("EXL3_PROMPT_LOGPROB_CHUNK", "128"))
    if chunk <= 0:
        return
    try:
        from vllm.v1.worker.gpu.sample import prompt_logprob
    except ImportError:
        return
    if getattr(prompt_logprob, "CHUNK_SIZE", 0) > chunk:
        prompt_logprob.CHUNK_SIZE = chunk


def _patch_draft_attention_window() -> None:
    """EXL3_DRAFT_ATTN_WINDOW=N: give the MTP drafter's attention an N-token sliding window at runtime without
    splitting it into a separate KV cache group (unlike setting per_layer_sliding_window in Attention.__init__, which
    cut KV capacity from 402k to 332k tokens). The drafter stays in the full-attention KV group, while its own
    FlashInfer metadata builder (for both draft prefill and draft decode) plans with window_left = N - 1."""
    window = int(os.environ.get("EXL3_DRAFT_ATTN_WINDOW", "0"))
    if window <= 0:
        return
    try:
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
        from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
    except ImportError:
        return

    original = DraftModelSpeculator.set_attn
    if getattr(original, "_exl3", False):
        return

    def set_attn(self, model_state, kv_cache_config, block_tables, target_input_buffers, target_attn_groups):
        layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase, list(self.draft_attn_layer_names))
        patched = []
        for name, layer in layers.items():
            impl = getattr(layer, "impl", None)
            if impl is not None and hasattr(impl, "sliding_window"):
                impl.sliding_window = (window - 1, 0)
                if hasattr(impl, "window_left"):
                    impl.window_left = window - 1
                patched.append(name)
        if patched:
            # Draft prefill must build its own windowed metadata instead of reusing target's window_left=-1 metadata.
            self.can_reuse_target_attn_metadata = False
            logger.warning("exl3: draft attention window=%d (shared KV group) on %s", window, patched)
        return original(self, model_state, kv_cache_config, block_tables, target_input_buffers, target_attn_groups)

    set_attn._exl3 = True
    DraftModelSpeculator.set_attn = set_attn


def _patch_cache_decode_mamba() -> None:
    """EXL3_CACHE_DECODE_MAMBA=S (stride in blocks, e.g. 1 = every 448-token block): retain linear-attention state
    checkpoints produced during decode, even when --prefix-cache-retention-interval is sparse (e.g. 17920 for prefill).
    Returning agent turns then reuse the previous reply up to its last aligned block instead of re-prefilling it."""
    stride = int(os.environ.get("EXL3_CACHE_DECODE_MAMBA", "0"))
    if stride <= 0:
        return
    try:
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    except ImportError:
        return

    original = MambaManager.cache_blocks
    if getattr(original, "_exl3", False):
        return

    def cache_blocks(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        if (
            retention_interval is not None
            and self.mamba_cache_mode == "align"
            and num_tokens > request.num_prompt_tokens
        ):
            prompt_blocks = request.num_prompt_tokens // self.block_size
            num_cached = self.num_cached_block.get(request.request_id, 0)
            num_hashed = len(request.block_hashes) * self.block_pool.hash_block_size
            num_full = min(num_tokens, num_hashed) // self.block_size
            start_b = max(num_cached, prompt_blocks)
            if num_full > start_b:
                extra = [
                    (b + 1) * self.block_size
                    for b in range(start_b, num_full)
                    if (b - prompt_blocks) % stride == 0
                ]
                if extra:
                    replay_boundaries = (*replay_boundaries, *extra)
        return original(self, request, num_tokens, retention_interval=retention_interval, replay_boundaries=replay_boundaries)

    cache_blocks._exl3 = True
    MambaManager.cache_blocks = cache_blocks
    logger.warning("exl3: retaining decode linear-attention checkpoints every %d block(s)", stride)


def _patch_kv_margin() -> None:
    """EXL3_KV_MARGIN_MIB=N: vLLM sizes the KV cache after warmup and keeps max(1 GiB, 0.75 x transient peak) free as
    a safety margin. With the plugin's transient peak at ~0.3 GiB the 1 GiB floor is what binds; a smaller floor
    gives the KV cache the difference."""
    mib = int(os.environ.get("EXL3_KV_MARGIN_MIB", "0"))
    if mib <= 0:
        return
    try:
        from vllm.v1.worker import extensible_kv_cache as ekv
    except ImportError:
        logger.debug("exl3: extensible_kv_cache unavailable in this vLLM build; ignoring EXL3_KV_MARGIN_MIB")
        return

    fn = ekv.measure_kv_cache_bytes
    if fn.__kwdefaults__ and "margin_floor_bytes" in fn.__kwdefaults__:
        fn.__kwdefaults__["margin_floor_bytes"] = mib << 20
    elif fn.__defaults__:
        import inspect
        names = [p.name for p in inspect.signature(fn).parameters.values() if p.default is not inspect._empty]
        if "margin_floor_bytes" in names:
            defaults = list(fn.__defaults__)
            defaults[names.index("margin_floor_bytes")] = mib << 20
            fn.__defaults__ = tuple(defaults)


def _patch_offload_shm_dir() -> None:
    """EXL3_OFFLOAD_SHM_DIR=<dir>: store vLLM's CPU KV offload mmap file under <dir> instead of /dev/shm (e.g. /tmp,
    a separate 124 GiB tmpfs on this host, so four servers can each hold 38-44 GiB of RAM KV cache without root)."""
    shm_dir = os.environ.get("EXL3_OFFLOAD_SHM_DIR", "").rstrip("/")
    if not shm_dir or shm_dir == "/dev/shm":
        return
    try:
        from vllm.v1.kv_offload.cpu import shared_offload_region as sor
    except ImportError:
        return
    if getattr(sor, "_exl3_shm_dir", None) == shm_dir:
        return

    def _rewrite(path):
        if isinstance(path, str) and path.startswith("/dev/shm/vllm_offload_"):
            return shm_dir + path[len("/dev/shm"):]
        return path

    class _OsProxy:
        def __getattr__(self, name):
            return getattr(os, name)

        def open(self, path, *args, **kwargs):
            return os.open(_rewrite(path), *args, **kwargs)

        def unlink(self, path, *args, **kwargs):
            return os.unlink(_rewrite(path), *args, **kwargs)

    orig_check = sor.check_shm_free_space

    def _check_space(required_bytes, shm_path="/dev/shm", **kwargs):
        if shm_path == "/dev/shm":
            shm_path = shm_dir
        return orig_check(required_bytes, shm_path=shm_path, **kwargs)

    sor.os = _OsProxy()
    sor.check_shm_free_space = _check_space
    sor._exl3_shm_dir = shm_dir
    logger.warning("exl3: redirecting CPU KV offload mmap dir to %s", shm_dir)


_patch_embedding_init()
_patch_prompt_logprob_chunk()
_patch_kv_margin()
_patch_mtp_sparse_head()
_patch_draft_attention_window()
_patch_cache_decode_mamba()
_patch_offload_shm_dir()


def _decode_table(trellis: torch.Tensor, signs: torch.Tensor, hidden_size: int | None) -> torch.Tensor:
    """Decode exllamav3's quantized token embedding (row trellis + per-group signs) to a dense FP16 table."""
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.ngram_codec import GROUP_DIM

    groups = signs.shape[0]
    words = trellis.shape[1] // groups
    k = (words - 1) // 16
    if trellis.shape[1] != groups * (1 + 16 * k):
        raise ValueError(f"exl3: unexpected embedding row width {trellis.shape[1]} for {groups} groups")
    device = torch.device("cuda", torch.cuda.current_device())
    signs_d = signs.to(device, torch.half).contiguous()
    table = torch.empty((trellis.shape[0], groups * GROUP_DIM), dtype=torch.half)
    for start in range(0, trellis.shape[0], 16384):
        rows = trellis[start:start + 16384].to(device).contiguous()
        n = rows.shape[0]
        out = torch.empty((n * groups, GROUP_DIM), dtype=torch.half, device=device)
        ext.ngram_dequant(rows.view(n * groups, -1), k, None, signs_d, out, True)
        table[start:start + n] = out.view(n, -1).cpu()
    return table if hidden_size in (None, table.shape[1]) else table[:, :hidden_size].contiguous()
