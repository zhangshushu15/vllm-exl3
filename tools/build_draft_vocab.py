"""Token set for the sparse MTP draft head: the most frequent tokens in real agent replies.

Counts tokens over every assistant turn of the given Terminal-Bench agent trajectories (reasoning, reply text and
tool calls rendered in the model's qwen3_coder XML format), adds the tokenizer's special tokens, and writes the top K
ids (ascending) to an .npy file. The draft head proposes only these tokens; verification still uses the full head.
  python build_draft_vocab.py <model dir> <out.npy> <trajectory.json> ... [--k 16384]
"""
import argparse, collections, json
import numpy as np
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('trajectories', nargs='+')
ap.add_argument('--k', type=int, default=16384)
args = ap.parse_args()
tok = Tokenizer.from_file(f'{args.model}/tokenizer.json')
counts = collections.Counter()
turns = 0
for path in args.trajectories:
    try:
        msgs = json.load(open(path))['messages']
    except (OSError, ValueError, KeyError):
        continue
    for m in msgs:
        if m.get('role') != 'assistant':
            continue
        turns += 1
        text = '<think>\n' + (m.get('reasoning_content') or '').strip() + '\n</think>\n\n' + (m.get('content') or '')
        for c in m.get('tool_calls') or []:
            f = c.get('function') or {}
            try:
                a = json.loads(f.get('arguments') or '{}')
            except ValueError:
                a = {}
            text += f"\n<tool_call>\n<function={f.get('name')}>\n" + ''.join(
                f'<parameter={k}>\n{v}\n</parameter>\n' for k, v in a.items()) + '</function>\n</tool_call>'
        counts.update(tok.encode(text + '<|im_end|>', add_special_tokens=False).ids)
special = [i for t, i in tok.get_vocab(with_added_tokens=True).items() if tok.id_to_token(i) and
           tok.get_added_tokens_decoder().get(i) is not None] if hasattr(tok, 'get_added_tokens_decoder') else []
top = [i for i, _ in counts.most_common(args.k)]
ids = sorted(set(top[:args.k - len(special)] + special))[:args.k]
total = sum(counts.values())
covered = sum(counts[i] for i in ids)
np.save(args.out, np.array(ids, dtype=np.int64))
print(f'{turns} assistant turns, {total} tokens, {len(counts)} distinct; kept {len(ids)} ids '
      f'({len(special)} special) covering {covered / total:.5f} of tokens -> {args.out}')
