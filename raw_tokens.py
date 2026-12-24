"""Gives a packed test file the tokens of the same raw tokenizer.json that made the training tokens (word/pack_word.py). AutoTokenizer, used by pack.py, reads some tokenizers differently (Mistral-Nemo).  python raw_tokens.py <packed .npz> <test.json> <model folder>"""
import json, sys, numpy as np
from tokenizers import Tokenizer


def main(npz, src, mdir):
    z = dict(np.load(npz)); d = json.load(open(src)); tk = Tokenizer.from_file(mdir + '/tokenizer.json'); tk.no_truncation(); tk.no_padding(); t = [r['text'] for r in d]; assert len(t) == len(z['offsets']) - 1
    ids = [np.array(e.ids, z['ids'].dtype) for k in range(0, len(t), 400) for e in tk.encode_batch(t[k:k + 400], add_special_tokens=False)]; o = z['offsets']; bad = [i for i, v in enumerate(ids) if not np.array_equal(v, z['ids'][o[i]:o[i + 1]]) and len(v)]
    print('test texts with other tokens than from the raw tokenizer:', len(bad), 'of', len(t), '| tokens', len(z['ids']), 'raw', sum(map(len, ids)), flush=True)
    if bad: z['ids'] = np.concatenate([v if len(v) else z['ids'][o[i]:o[i + 1]] for i, v in enumerate(ids)]); z['offsets'] = np.concatenate([[0], np.cumsum([max(1, len(v)) for v in ids])]).astype(o.dtype); assert z['offsets'][-1] == len(z['ids']); np.savez(npz, **z)


if __name__ == '__main__': main(*sys.argv[1:4])
