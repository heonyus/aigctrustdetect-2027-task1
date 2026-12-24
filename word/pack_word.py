"""Word labels per token for one tokenizer, split T and dev only (no holdout).  python word/pack_word.py <tokenizer folder> <data .npz> <labels .npz>
Makes the data file (same content as out/s_data.npz) if it does not exist; otherwise the token ids must be equal. A token is 1 if it touches a new unit, 0 if it touches only kept units, -1 without a unit. The marker-free versions of the texts get labels too."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizers import Tokenizer
from common import COLS, load_train, sha256
from pack import MARK
from word.labels import UNIT


def chars(text, value):
    lab = np.full(len(text), -1, np.int8)
    for m in UNIT.finditer(text): lab[m.start():m.end()] = value
    for m in MARK.finditer(text): lab[m.start():m.end()] = -1
    return lab


def tokens(tk, texts, labs):
    ids, out = [], []
    for k in range(0, len(texts), 400):
        for e, l in zip(tk.encode_batch(texts[k:k + 400], add_special_tokens=False), labs[k:k + 400]):
            o = np.array(e.offsets, np.int64).reshape(-1, 2); c = [np.concatenate([[0], np.cumsum(l == v)]) for v in (0, 1)]; n0, n1 = (x[o[:, 1]] - x[o[:, 0]] for x in c)
            ids.append(np.array(e.ids, np.int32)); out.append(np.where(n1 > 0, 1, np.where(n0 > 0, 0, -1)).astype(np.int8))
    return ids, out


def main(tokdir, data, labels):
    t0 = time.time(); q = np.load('out/train_q.npz'); w = np.load('out/word_chars.npz'); assert int(w['every']) == 1; lab, off = w['lab'], w['offsets']; i = np.flatnonzero(q['split'] != 2); d = load_train(); tk = Tokenizer.from_file(tokdir + '/tokenizer.json'); tk.no_truncation(); tk.no_padding()
    text = [d[k // 3][COLS[k % 3]] for k in i.tolist()]; L = [lab[off[k // 3]:off[k // 3 + 1]] if k % 3 == 2 else chars(t, k % 3) for k, t in zip(i.tolist(), text)]; assert all(len(l) == len(t) for l, t in zip(L, text))
    ids, wl = tokens(tk, text, L); m = [j for j, t in enumerate(text) if MARK.search(t)]; keep = []
    for j in m:
        k = np.ones(len(text[j]), bool)
        for x in MARK.finditer(text[j]): k[x.start():x.end()] = False
        keep.append(k)
    st = [MARK.sub('', text[j]) for j in m]; sids, swl = tokens(tk, st, [L[j][k] for j, k in zip(m, keep)]); cat = lambda v: (np.concatenate(v), np.concatenate([[0], np.cumsum([len(x) for x in v])]).astype(np.int64))
    a, ao = cat(ids); s, so = cat(sids)
    if not Path(data).exists():
        c = json.load(open(tokdir + '/config.json')); c = c.get('text_config', c); eos = c['eos_token_id']; eos = eos[0] if isinstance(eos, list) else eos
        np.savez_compressed(data, ids=a, offsets=ao, strip_ids=s, strip_offsets=so, strip_index=np.array(m, np.int64), orig=i, **{k: q[k][i] for k in ('labels', 'group', 'split', 'lang', 'topic_out', 'extent')}, langs=q['langs'], pad_id=c.get('pad_token_id') if c.get('pad_token_id') is not None else eos, bos_id=-1, eos_id=eos, model=tokdir, source_sha256=q['source_sha256'])
    z = np.load(data); assert np.array_equal(z['ids'], a) and np.array_equal(z['offsets'], ao) and np.array_equal(z['strip_ids'], s) and np.array_equal(z['strip_offsets'], so) and np.array_equal(z['orig'], i), 'the data file has other tokens'
    W, SW = np.concatenate(wl), np.concatenate(swl); np.savez_compressed(labels, wlab=W, strip_wlab=SW, data_sha256=sha256(data)); y = np.repeat(i % 3, np.diff(ao))
    print(len(i), 'texts,', len(a), 'tokens equal to', data, '|', {n: {'kept': round(float((W[y == k] == 0).mean()), 3), 'new': round(float((W[y == k] == 1).mean()), 3), 'none': round(float((W[y == k] == -1).mean()), 3)} for k, n in enumerate(('human', 'generated', 'polished'))}, '| marker-free texts', len(m), '|', round(time.time() - t0), 's')


if __name__ == '__main__': main(*sys.argv[1:4])
