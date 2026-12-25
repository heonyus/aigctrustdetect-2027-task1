"""Tokenize every text on its own, without truncation, and pack to compact arrays.

  python pack.py train <train.json> <out.npz>
  python pack.py test  <any test file with id/text records> <out.npz>
No special tokens are stored; train.py adds them per window. Nothing is computed across documents.
Texts with markdown markers (** or #) also get a marker-free token sequence, used only as training augmentation.
"""
import json, os, re, sys
from pathlib import Path
import numpy as np

MODEL = os.environ.get('R10_MODEL', 'FacebookAI/xlm-roberta-large')
MARK = re.compile(r'\*\*|#+ ?')


def enc(tok, texts):
    ids = []
    for k in range(0, len(texts), 2000):
        ids += tok(texts[k:k + 2000], add_special_tokens=False, truncation=False)['input_ids']
    ids = [i if len(i) else [tok.unk_token_id] for i in ids]
    off = np.concatenate([[0], np.cumsum([len(i) for i in ids])]).astype(np.int64)
    return np.concatenate([np.asarray(i, np.int32) for i in ids]), off


def distance(h, t, ns=(2, 3, 4, 5)):
    """How much of the polished text is new: share of its character n-grams absent from its source, longer n-grams weigh more."""
    h, t = (' '.join(MARK.sub('', s).split()) for s in (h, t))
    v = []
    for n in ns:
        a, b = {h[i:i + n] for i in range(len(h) - n + 1)}, [t[i:i + n] for i in range(len(t) - n + 1)]
        v.append(sum(g not in a for g in b) / max(1, len(b)))
    return float(np.average(v, weights=ns))


def main(kind, src, dst):
    from transformers import AutoTokenizer
    from common import COLS, TRAIN_SHA, sha256
    from lang import LANGS, lang_of
    tok = AutoTokenizer.from_pretrained(MODEL)
    nz = lambda *v: next((i for i in v if i is not None), -1)  # decoder LLMs have no cls/sep token
    base = dict(pad_id=nz(tok.pad_token_id, tok.eos_token_id), bos_id=nz(tok.cls_token_id), eos_id=nz(tok.sep_token_id, tok.eos_token_id),
                model=MODEL, source_sha256=sha256(src))
    rows = json.loads(Path(src).read_bytes())
    if kind == 'test':
        assert all(set(r) == {'id', 'text'} and type(r['text']) is str for r in rows)
        ids, off = enc(tok, [r['text'] for r in rows])
        np.savez_compressed(dst, ids=ids, offsets=off, record_id=np.array([r['id'] for r in rows]), **base)
    else:
        here = Path(__file__).resolve().parent
        assert base['source_sha256'] == TRAIN_SHA
        sp = json.loads((here / 'split.json').read_text())
        code = {g: k for k, n in enumerate(('train', 'dev', 'holdout')) for g in sp[n]}
        sel = json.loads((here / 'topic_holdout.json').read_text())
        out = {i for t in json.loads((here / 'topics.json').read_text()) for i, c in zip(t['ix'], t['cluster']) if c in sel[t['lang']]}
        texts = [g[c] for g in rows for c in COLS]
        ids, off = enc(tok, texts)
        mi = [i for i, t in enumerate(texts) if MARK.search(t)]
        sids, soff = enc(tok, [MARK.sub('', texts[i]) for i in mi])
        rep = lambda a, t: np.repeat(np.array(a, t), 3)
        extent = np.array([v for g in rows for v in (0., 1., distance(g[COLS[0]], g[COLS[2]]))], np.float32)
        np.savez_compressed(dst, extent=extent, ids=ids, offsets=off, strip_ids=sids, strip_offsets=soff, strip_index=np.array(mi, np.int64),
                            labels=np.tile(np.arange(3, dtype=np.int8), len(rows)), group=rep(range(len(rows)), np.int32),
                            split=rep([code[g['group_id']] for g in rows], np.int8),
                            lang=rep([LANGS.index(lang_of(g[COLS[0]])) for g in rows], np.int8), langs=np.array(LANGS),
                            topic_out=rep([i in out for i in range(len(rows))], bool), **base)
        print('marker texts by label', np.bincount(np.array(mi) % 3, minlength=3).tolist())
    n = np.diff(off)
    print(kind, 'texts', len(n), 'tokens p50/p90/p99', np.percentile(n, [50, 90, 99]).astype(int).tolist(),
          'over 510:', round(float((n > 510).mean()), 3))


if __name__ == '__main__':
    main(*sys.argv[1:4])
