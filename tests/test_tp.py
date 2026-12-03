"""Tensor-parallel slicing test for the vLLM EXL3 method: emulate 2 ranks in one process on real EXL3 tensors.

Each rank's slice runs through Exl3LinearMethod on a real vLLM layer class (built without its distributed __init__),
then the outputs are recombined as vLLM would: column-parallel outputs per logical shard, rank 0's piece then rank 1's;
row-parallel outputs summed (what the all-reduce does). The result is compared with the unsharded LinearEXL3 output.
Run in the vLLM environment:
  EXL3_TEST_MODEL=/path/to/model python tests/test_tp.py
"""
import argparse

import torch
from vllm.model_executor.layers.linear import (ColumnParallelLinear, MergedColumnParallelLinear, QKVParallelLinear,
                                               RowParallelLinear)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm_exl3.config import Exl3LinearMethod

from test_layers import CASES, configure_model, in_features, inputs, reference, tensors

TP = 2
KIND = {'attn.qkv_proj': QKVParallelLinear, 'attn.o_proj': RowParallelLinear,
        'gdn.in_proj_qkvz': MergedColumnParallelLinear, 'gdn.out_proj': RowParallelLinear,
        'mlp.gate_up_proj': MergedColumnParallelLinear, 'mlp.down_proj': RowParallelLinear,
        'mtp.fc': ColumnParallelLinear, 'lm_head': ParallelLMHead}
GDN_LOGICAL = [2048, 2048, 6144, 6144]   # in_proj_qkvz output_sizes for Qwen3.8-27B: key, key, value, value


def logical_sizes(name, parts):
    """Full sizes of the layer's logical output shards, in output order."""
    if name == 'gdn.in_proj_qkvz':
        return GDN_LOGICAL
    return [tensors(m)['svh'].shape[0] for m, _ in parts]


def fake_layer(cls, rank, name, parts):
    layer = object.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.tp_rank, layer.tp_size = rank, TP
    sizes = logical_sizes(name, parts)
    layer.output_sizes = sizes
    layer.num_kv_head_replicas = 1
    layer.num_embeddings_per_partition = sum(sizes) // TP
    layer.num_embeddings_padded = sum(sizes)
    return layer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default=None, help='Path to local EXL3 checkpoint (default: $EXL3_TEST_MODEL)')
    args = ap.parse_args()
    configure_model(args.model)

    worst = 0.0
    for name, parts in CASES.items():
        cls = KIND[name]
        xs = inputs(in_features(parts))
        full = reference(parts, xs)
        sizes = logical_sizes(name, parts)
        k = xs[0].shape[1]
        row = cls is RowParallelLinear
        rank_outs = []
        for rank in range(TP):
            layer = fake_layer(cls, rank, name, parts)
            method = Exl3LinearMethod(set().union(*(tensors(m).keys() for m, _ in parts)))
            with torch.device('cuda'):
                # row-parallel layers produce the full output on every rank (summed by the all-reduce)
                method.create_weights(layer, k // TP if row else k, sizes if row else [s // TP for s in sizes], k,
                                      sum(sizes), torch.half)
            for module, shard in parts:
                for suffix, t in tensors(module).items():
                    if shard is not None:
                        t.shard_id = shard
                    param = getattr(layer, suffix)
                    param.weight_loader(param, t)
            method.process_weights_after_loading(layer)
            xr = [x[:, rank * k // TP:(rank + 1) * k // TP].contiguous() for x in xs] if row else xs
            rank_outs.append([method.apply(layer, x) for x in xr])
        for i, x in enumerate(xs):
            if row:
                y = sum(r[i].float() for r in rank_outs)
            else:   # per logical shard: rank 0's piece, then rank 1's
                pieces, offs = [], [0] * TP
                for s in sizes:
                    for r in range(TP):
                        pieces.append(rank_outs[r][i][:, offs[r]:offs[r] + s // TP])
                        offs[r] += s // TP
                y = torch.cat(pieces, dim=-1).float()
            ref = full[i].float()
            err = ((y - ref).norm() / ref.norm()).item()   # RMS: single-row kernels carry ~1% FP16 noise
            worst = max(worst, err)
            print(f'{name:18s} {cls.__name__:28s} rows {x.shape[0]:4d}  rel RMS diff {err:.2e}'
                  + ('' if row else f'  (exact: {torch.equal(y.half(), full[i])})'))
    ok = worst < 2e-2
    print('TP OK' if ok else f'TP MISMATCH (worst {worst:.2e})')   # see check_rowsplit.py for FP32 arbitration
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
