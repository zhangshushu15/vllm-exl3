"""Layer test for the vLLM EXL3 method against exllamav3, on real EXL3 Qwen3.5/Qwen3.8 checkpoint tensors.

Set EXL3_TEST_MODEL (or pass --model) to a local EXL3 checkpoint directory:
  EXL3_TEST_MODEL=/path/to/model python tests/test_layers.py --ref   # optional: write cross-env reference outputs
  EXL3_TEST_MODEL=/path/to/model python tests/test_layers.py         # compare Exl3LinearMethod vs LinearEXL3

Covers every layer kind the plugin builds (fused attention q/k/v, fused GDN qkv/z, fused gate/up, plain projections,
mtp.fc, lm_head) at 1, 7 and 300 rows (GEMV, GEMM and the reconstruct-then-cuBLAS path above 144 rows). Fused parts
are loaded in reverse order to test the shard ordering. The vLLM run also checks the embedding decode on the GPU
against exllamav3's CPU decoder.
"""
import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

REF = Path(__file__).resolve().parent / 'layer_ref.pt'
L = 'model.language_model.layers'
# vLLM layer -> (checkpoint projection, shard id as vLLM's mapper attaches it), in output order
CASES = {
    'attn.qkv_proj': [(f'{L}.3.self_attn.q_proj', 'q'), (f'{L}.3.self_attn.k_proj', 'k'), (f'{L}.3.self_attn.v_proj', 'v')],
    'attn.o_proj': [(f'{L}.3.self_attn.o_proj', None)],
    'gdn.in_proj_qkvz': [(f'{L}.0.linear_attn.in_proj_qkv', (0, 1, 2)), (f'{L}.0.linear_attn.in_proj_z', 3)],
    'gdn.out_proj': [(f'{L}.0.linear_attn.out_proj', None)],
    'mlp.gate_up_proj': [(f'{L}.3.mlp.gate_proj', 0), (f'{L}.3.mlp.up_proj', 1)],
    'mlp.down_proj': [(f'{L}.3.mlp.down_proj', None)],
    'mtp.fc': [('mtp.fc', None)],
    'lm_head': [('lm_head', None)],
}
ROWS = (1, 7, 300)

_MODEL: Path | None = None
_INDEX: dict[str, str] | None = None


def configure_model(model_dir: str | Path | None = None) -> tuple[Path, dict[str, str]]:
    global _MODEL, _INDEX
    raw = model_dir or os.environ.get('EXL3_TEST_MODEL')
    if not raw:
        raise RuntimeError('Set EXL3_TEST_MODEL or pass --model pointing to a local EXL3 checkpoint directory.')
    path = Path(raw)
    if _MODEL != path or _INDEX is None:
        _MODEL = path
        _INDEX = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
    return _MODEL, _INDEX


def tensors(module):
    model, index = configure_model()
    out = {}
    for suffix in ('trellis', 'suh', 'svh', 'mul1', 'mcg', 'su', 'sv'):
        name = f'{module}.{suffix}'
        if name in index:
            with safe_open(model / index[name], 'pt') as f:
                out[suffix] = f.get_tensor(name)
    return out


def reference(parts, xs):
    """Each part through exllamav3's LinearEXL3, concatenated in output order."""
    from exllamav3.modules.quant.exl3 import LinearEXL3
    lins = []
    for module, _ in parts:
        t = {k: v.cuda() for k, v in tensors(module).items()}
        lins.append(LinearEXL3(None, t['suh'].shape[0], t['svh'].shape[0], suh=t['suh'], svh=t['svh'],
                               trellis=t['trellis'], mul1=t.get('mul1'), mcg=t.get('mcg'), out_dtype=torch.half))
    return [torch.cat([lin.forward(x, {}) for lin in lins], dim=-1) for x in xs]


def inputs(in_features):
    g = torch.Generator(device='cuda').manual_seed(in_features)
    return [torch.randn(r, in_features, generator=g, device='cuda', dtype=torch.half) for r in ROWS]


def in_features(parts):
    return tensors(parts[0][0])['suh'].shape[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=None, help='Path to local EXL3 checkpoint (default: $EXL3_TEST_MODEL)')
    ap.add_argument('--ref', action='store_true', help='Generate cross-environment reference tensor file')
    ap.add_argument('--ref-path', type=Path, default=REF, help='Path to reference tensor file')
    args = ap.parse_args()

    model, index = configure_model(args.model)

    if args.ref:
        torch.save({name: [y.cpu() for y in reference(parts, inputs(in_features(parts)))]
                    for name, parts in CASES.items()}, args.ref_path)
        print('wrote', args.ref_path)
        raise SystemExit

    from vllm_exl3.config import Exl3LinearMethod, _decode_table
    ref = torch.load(args.ref_path) if args.ref_path.exists() else None
    if ref is None:
        print(f'note: {args.ref_path} not found; comparing against in-process LinearEXL3 only')
    ok = True
    for name, parts in CASES.items():
        xs = inputs(in_features(parts))
        same_env = reference(parts, xs)
        sufs = set().union(*(tensors(m).keys() for m, _ in parts))
        method = Exl3LinearMethod(sufs)
        layer = torch.nn.Module()
        outs = [tensors(m)['svh'].shape[0] for m, _ in parts]
        with torch.device('cuda'):
            method.create_weights(layer, xs[0].shape[1], outs, xs[0].shape[1], sum(outs), torch.half)
        for module, shard in reversed(parts):                 # out of order on purpose
            for suffix, t in tensors(module).items():
                if shard is not None:
                    t.shard_id = shard
                param = getattr(layer, suffix)
                param.weight_loader(param, t)
        method.process_weights_after_loading(layer)
        ref_ys = ref[name] if ref is not None else [None] * len(xs)
        for x, y_same, y_ref in zip(xs, same_env, ref_ys):
            y = method.apply(layer, x)
            exact = torch.equal(y, y_same)
            if y_ref is not None:
                diff = (y.float().cpu() - y_ref.float()).abs().max().item()
                ok &= exact and diff == 0.0
                ref_msg = f'  max |diff| vs exllamav3 env: {diff:.3g}'
            else:
                ok &= exact
                ref_msg = ''
            print(f'{name:18s} rows {x.shape[0]:4d} -> {tuple(y.shape)}  equal to LinearEXL3: {exact}{ref_msg}')

    from exllamav3.modules.quant.exl3_lib.ngram_codec import dequant_rows, mul1_codebook
    name = 'model.language_model.embed_tokens'
    rows = torch.tensor([0, 1, 2, 100, 1000, 50000, 151643, 248044, 248319])
    with safe_open(model / index[f'{name}.trellis'], 'pt') as f:
        trellis = torch.stack([f.get_slice(f'{name}.trellis')[int(r):int(r) + 1][0] for r in rows])
    with safe_open(model / index[f'{name}.signs'], 'pt') as f:
        signs = f.get_tensor(f'{name}.signs')
    dense = _decode_table(trellis, signs, None)
    groups = signs.shape[0]
    k = (trellis.shape[1] // groups - 1) // 16
    cpu = dequant_rows(trellis.reshape(len(rows) * groups, -1), k, mul1_codebook(torch.device('cpu')),
                       signs=signs.float().repeat(len(rows), 1)).half().view(len(rows), -1)
    ediff = (dense.float() - cpu.float()).abs().max().item()
    ok &= ediff <= 1e-3
    print(f'embedding decode {tuple(dense.shape)}: max |diff| GPU vs CPU decoder {ediff:.3g}')
    print('ALL OK' if ok else 'MISMATCH')
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
