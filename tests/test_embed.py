"""exl3::embed (on-the-fly decode of looked-up rows) against the dense table decode on an EXL3 checkpoint.

Run in the vLLM environment:
  EXL3_TEST_MODEL=/path/to/model python tests/test_embed.py
"""
import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from vllm_exl3.config import _decode_table, exl3_embed  # noqa: F401


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default=None, help='Path to local EXL3 checkpoint (default: $EXL3_TEST_MODEL)')
    args = ap.parse_args()
    raw = args.model or os.environ.get('EXL3_TEST_MODEL')
    if not raw:
        raise RuntimeError('Set EXL3_TEST_MODEL or pass --model pointing to a local EXL3 checkpoint directory.')
    model_dir = Path(raw)
    idx = json.loads((model_dir / 'model.safetensors.index.json').read_text())['weight_map']
    t = {}
    for s in ('trellis', 'signs'):
        k = f'model.language_model.embed_tokens.{s}'
        with safe_open(model_dir / idx[k], 'pt') as f:
            t[s] = f.get_tensor(k)
    vocab_size = t['trellis'].shape[0]
    ids = torch.tensor([i for i in (0, 1, 7, 151643, 248045, vocab_size - 1, 7, 0) if i < vocab_size])
    hidden = 5120
    dense = _decode_table(t['trellis'][ids], t['signs'], hidden)
    groups = t['signs'].shape[0]
    bits = (t['trellis'].shape[1] // groups - 1) // 16
    trellis = t['trellis'].cuda()
    y = torch.ops.exl3.embed(ids.cuda(), trellis, t['signs'].cuda().half(), bits, hidden).cpu()
    print('bits', bits, 'shape', tuple(y.shape), 'equal', torch.equal(y, dense))
    y0 = torch.ops.exl3.embed(ids[:0].cuda(), trellis, t['signs'].cuda().half(), bits, hidden)
    print('empty', tuple(y0.shape))
    ok = torch.equal(y, dense) and y0.shape == (0, hidden)
    print('EMBED OK' if ok else 'EMBED MISMATCH')
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
