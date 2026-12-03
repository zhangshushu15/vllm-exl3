# vllm-exl3

Out-of-tree [vLLM](https://github.com/vllm-project/vllm) plugin that adds the `exl3` quantization method, running [ExLlamaV3](https://github.com/turboderp-org/exllamav3)'s CUDA kernels inside vLLM without forking vLLM.

## Features

- **EXL3 linear layers (`exl3::linear`)**: Loads `trellis`, `suh`, `svh`, `mul1`/`mcg` tensors into ExLlamaV3 `LinearEXL3` kernels via `torch.library` custom ops (compatible with `torch.compile` and CUDA graphs). Handles fused vLLM projections (`qkv_proj`, `gate_up_proj`, `in_proj_qkvz`, `in_proj_ba`) and leaves unquantized projections (such as GDN `in_proj_a`/`in_proj_b`) untouched.
- **Fused multi-GEMM (`EXL3_MGEMM=1`)**: Optionally runs `exl3_mgemm` across fused projections in a single kernel launch for small decode/verification batches.
- **Tensor parallelism**: Shards EXL3 weights on 128-channel Hadamard boundaries across TP ranks, matching ExLlamaV3's own TP slicing.
- **Quantized token embeddings (`exl3::embed` / `exl3::embed_host`)**: Keeps 8-bit row-trellis embeddings quantized on GPU or pinned in host RAM (gathered over UVA with a Triton kernel via `EXL3_HOST_EMBED=1`) and decodes only looked-up rows.
- **Two-GPU host-memory all-reduce**: Automatically calibrates a pinned host-memory FP16 all-reduce against NCCL on 2-GPU PCIe setups without P2P access (e.g., RTX 4090s), using it only for tensor sizes where it beats NCCL.
- **MTP speculative decoding optimizations**: Supports EXL3-quantized MTP layers, optional static sparse draft head (`EXL3_DRAFT_VOCAB`), and a shared-KV-group sliding attention window for the drafter (`EXL3_DRAFT_ATTN_WINDOW`).
- **LRU-bounded filesystem KV offload tier (`bounded_fs`)**: Subclass of vLLM's `FileSystemTierManager` with a strict per-server byte cap, active-prefix protection, and lookup invalidation so NVMe offload doesn't fill the disk.

## Requirements & Tested Versions

- NVIDIA GPU with compute capability **8.0+** (Ampere, Ada, Hopper, etc.) and CUDA toolkit (`CUDA_HOME` set for JIT extension compilation).
- **Tested with:** `vllm 0.34.0`, `exllamav3 1.6.7`, `torch 2.14.0+cu130` (Python 3.12, RTX 4090s).
- `vllm` and `exllamav3` are intentionally not pinned in `pyproject.toml` so `pip install` does not overwrite your CUDA-matched PyTorch/vLLM environment.

## Installation

Install into the same Python environment as vLLM, and make `exllamav3` importable in vLLM worker processes (either installed in that venv or via `PYTHONPATH`):

```bash
# 1. Install vllm-exl3 into your vLLM environment
pip install --no-build-isolation -e .

# 2. Make exllamav3 available (either install it without overwriting torch, or export PYTHONPATH=/path/to/exllamav3)
```

vLLM automatically discovers the plugin via the `vllm.general_plugins` entry point (`exl3 = "vllm_exl3:register"`). On first run, ExLlamaV3 JIT-compiles `exllamav3_ext` against vLLM's PyTorch/CUDA build (set `TORCH_EXTENSIONS_DIR` if you want to keep that build cache separate from another PyTorch environment).

## Quickstart

### Single GPU

```bash
export CUDA_HOME=/usr/local/cuda
export PYTHONPATH=/path/to/exllamav3           # if exllamav3 is not installed in the vLLM venv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False

vllm serve /path/to/local-exl3-checkpoint \
  --dtype float16 \
  --max-model-len 16384 \
  --max-num-seqs 16
```

> **Note:** Setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` prevents `exllamav3`'s import from changing vLLM's CUDA memory allocator settings. For multimodal checkpoints (e.g., Qwen3.5/Qwen3.8) served text-only, add `--limit-mm-per-prompt '{"image":0,"video":0}'`.

### Two GPUs (TP=2) with MTP, FlashInfer & Bounded NVMe Offload

For long-context hybrid models (e.g., Qwen3.5 / Qwen3.8 with MTP drafting):

```bash
export CUDA_HOME=/usr/local/cuda
export PYTHONPATH=/path/to/exllamav3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export EXL3_MGEMM=1
export EXL3_HOST_EMBED=1
export EXL3_DRAFT_ATTN_WINDOW=8192
export EXL3_CACHE_DECODE_MAMBA=1
export EXL3_KV_MARGIN_MIB=640
# Optional sparse 16k draft head generated with tools/build_draft_vocab.py:
# export EXL3_DRAFT_VOCAB=/path/to/draft_vocab_16k.npy

vllm serve /path/to/local-exl3-checkpoint \
  --dtype float16 \
  --tensor-parallel-size 2 \
  --max-model-len 262144 \
  --max-num-seqs 8 \
  --max-cudagraph-capture-size 24 \
  --mamba-ssm-cache-dtype float16 \
  --attention-backend FLASHINFER \
  --enable-prefix-caching \
  --prefix-cache-retention-interval 17920 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"use_local_argmax_reduction":true}' \
  --kv-offloading-size 40 \
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","offload_prompt_only":false,"secondary_tiers":[{"type":"bounded_fs","root_dir":"/nvme/vllm_kv","max_gib":160}]}}'
```

> **Tip:** When using MTP with vLLM at long context, use `--attention-backend FLASHINFER` or `TRITON_ATTN` (FlashAttention 2 does not split long KV caches across thread blocks for multi-token verification queries).

## Environment Variables

Because `vllm.general_plugins` runs in every vLLM process once installed, note the two defaults marked below that apply process-wide unless disabled.

| Variable | Default | Description |
|---|---:|---|
| `EXL3_MGEMM` | `0` | Set to `1` to fuse packed projections via `exl3_mgemm` for small batches (`m <= 24`). |
| `EXL3_HOST_EMBED` | `0` | Set to `1` to keep quantized `embed_tokens` in pinned host RAM and gather over UVA. |
| `EXL3_HOST_ALLREDUCE` | `1` | Calibrated 2-GPU host-memory FP16 all-reduce when P2P is unavailable. Set to `0` to disable globally. |
| `EXL3_PROMPT_LOGPROB_CHUNK` | `128` | Reduces vLLM's prompt-logprob chunk size (default `1024`) to save KV cache headroom on large vocabularies. Set to `0` to keep vLLM's default. |
| `EXL3_KV_MARGIN_MIB` | `0` | Override vLLM's KV cache margin floor in MiB (e.g., `640`) when `> 0`. |
| `EXL3_DRAFT_VOCAB` | unset | Path to a 1D `int64` `.npy` array of token IDs for sparse MTP drafting (see `tools/build_draft_vocab.py`). |
| `EXL3_DRAFT_ATTN_WINDOW` | `0` | Sliding attention window (in tokens, e.g., `8192`) for the MTP drafter while keeping it in the target's KV group. |
| `EXL3_CACHE_DECODE_MAMBA` | `0` | Retain aligned linear-attention checkpoints every `N` blocks during decode when `--prefix-cache-retention-interval` is sparse. |
| `EXL3_OFFLOAD_SHM_DIR` | unset | Redirect vLLM's CPU KV offload mmap directory from `/dev/shm` to another tmpfs (e.g., `/tmp`). |
| `EXL3_TRACE_ROWS` | `0` | Set to `1` to log stack traces when the output head runs on `> 144` rows. |

## Building a Sparse Draft Vocabulary

To build a custom `.npy` token subset for `EXL3_DRAFT_VOCAB` from recorded assistant trajectories:

```bash
python tools/build_draft_vocab.py /path/to/local-exl3-checkpoint draft_vocab_16k.npy traj1.json traj2.json --k 16384
```

## Testing

CPU unit tests (no GPU or checkpoint required):

```bash
pytest
```

GPU / checkpoint verification scripts (requires a local EXL3 checkpoint and `exllamav3` importable):

```bash
EXL3_TEST_MODEL=/path/to/local-exl3-checkpoint python tests/test_layers.py
EXL3_TEST_MODEL=/path/to/local-exl3-checkpoint python tests/test_tp.py
EXL3_TEST_MODEL=/path/to/local-exl3-checkpoint python tests/test_embed.py
CUDA_VISIBLE_DEVICES=0,1 python tests/test_host_allreduce.py
```

## Current Limitations

- **Local checkpoints only:** `Exl3Config` scans local `model.safetensors.index.json` or `*.safetensors` headers; Hugging Face Hub repo IDs must be downloaded locally first.
- **FP16 activations:** Only `--dtype float16` is supported.
- **Tensor parallelism constraints:** Partition sizes must be divisible by `128 * tp_size`; packed `su`/`sv` tensors, replicated KV heads (`num_kv_heads < tp_size`), and padded vocab partitions under TP are not implemented.
- **Private vLLM hooks:** Optional features (`bounded_fs`, `EXL3_DRAFT_ATTN_WINDOW`, `EXL3_CACHE_DECODE_MAMBA`, `EXL3_KV_MARGIN_MIB`, `EXL3_OFFLOAD_SHM_DIR`, `EXL3_DRAFT_VOCAB`) hook internal `vllm.v1` / model classes tested on vLLM 0.34.0 and degrade gracefully if unavailable in other versions.

## License

MIT — see [LICENSE](LICENSE).
