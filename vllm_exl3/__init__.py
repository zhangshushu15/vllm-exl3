"""vLLM plugin that serves EXL3 checkpoints with exllamav3's kernels.

vLLM calls register() in every process through the `vllm.general_plugins` entry point. exllamav3 must be importable
(for example PYTHONPATH=<exllamav3 repo>) in the worker processes; its CUDA extension is built for vLLM's torch on
first use. Set PYTORCH_CUDA_ALLOC_CONF so that importing exllamav3 leaves vLLM's allocator settings alone.
"""


def register():
    from . import config  # noqa: F401  (registers the "exl3" quantization method)
    from .host_allreduce import patch_vllm

    try:
        from .bounded_fs import register_tier
    except ImportError:
        pass
    else:
        register_tier()  # registers the LRU-bounded "bounded_fs" NVMe secondary tier
    patch_vllm()   # two-GPU all-reduce through host memory where GPUs lack peer access
