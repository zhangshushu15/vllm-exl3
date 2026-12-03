"""Arbitrate the row-parallel outlier: unsharded kernel vs 2-rank split, both against FP32 x @ W (W reconstructed).

Run in the vLLM environment:
  EXL3_TEST_MODEL=/path/to/model python tests/check_rowsplit.py
"""
import argparse

import torch
from test_layers import L, configure_model, inputs, tensors


def main():
    from exllamav3.modules.quant.exl3 import LinearEXL3

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default=None, help='Path to local EXL3 checkpoint (default: $EXL3_TEST_MODEL)')
    args = ap.parse_args()
    configure_model(args.model)

    for module in (f'{L}.0.linear_attn.out_proj', f'{L}.3.mlp.down_proj', f'{L}.3.self_attn.o_proj'):
        t = {k: v.cuda() for k, v in tensors(module).items()}
        k, n = t['suh'].shape[0], t['svh'].shape[0]
        full = LinearEXL3(None, k, n, suh=t['suh'], svh=t['svh'], trellis=t['trellis'], mul1=t.get('mul1'), out_dtype=torch.half)
        w = full.get_weight_tensor().float()
        w = w if w.shape == (k, n) else w.t()
        h = k // 2
        ranks = [LinearEXL3(None, h, n, suh=t['suh'][r * h:(r + 1) * h].contiguous(), svh=t['svh'],
                            trellis=t['trellis'][r * h // 16:(r + 1) * h // 16].contiguous(), mul1=t.get('mul1'),
                            out_dtype=torch.half) for r in range(2)]
        for x in inputs(k):
            truth = x.float() @ w
            y_full = full.forward(x, {}).float()
            y_tp = sum(ranks[r].forward(x[:, r * h:(r + 1) * h].contiguous(), {}).float() for r in range(2))
            rel = lambda y: ((y - truth).norm() / truth.norm()).item()
            print(f'{module.split(".", 3)[-1]:26s} rows {x.shape[0]:4d}  rel RMS error vs FP32: unsharded {rel(y_full):.2e}  2-rank {rel(y_tp):.2e}')


if __name__ == '__main__':
    main()
