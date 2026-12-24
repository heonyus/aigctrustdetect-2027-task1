"""Edit labels inside the two texts of an official pair, for the second word head. In a polished text: new word 1, kept word 0. In its human text: word that the polishing removed or replaced 1, kept word 0. No label (-1): generated texts, pairs with an edit share of .5 and more, white space and markers, and what word/labels.py leaves out.
  python word/pack_edits.py <tokenizer folder> <data.npz> <labels.npz of pack_word.py> <out.npz> [procs]      same rows and tokens as the data file"""
import difflib, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizers import Tokenizer
from common import COLS, load_train
from pack import MARK
from word.labels import LARGE, SMALL, UNIT
from word.pack_word import tokens
LIGHT = .5


def human(q):
    """Labels per character of the human text; the same matching of units as word/labels.py, read from the other side."""
    h, p = q; u = [(m.start(), m.end()) for m in UNIT.finditer(h)]; a, b = [h[i:j] for i, j in u], UNIT.findall(p); ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes(); lab = np.full(len(h), -1, np.int8)
    for k, (t, i1, i2, _, _) in enumerate(ops):
        c = 0 if t == 'equal' else 1
        if t == 'equal' and i2 - i1 <= SMALL and 0 < k < len(ops) - 1 and min(ops[k - 1][2] - ops[k - 1][1], ops[k + 1][2] - ops[k + 1][1]) >= LARGE: c = -1
        for s, e in u[i1:i2]: lab[s:e] = c
    for m in MARK.finditer(h): lab[m.start():m.end()] = -1
    return lab


def main(tokdir, data, words, out, procs='4'):
    t0 = time.time(); z = np.load(data); w = np.load(words); orig, off, so = z['orig'], z['offsets'], z['strip_offsets']; n = len(orig); d = load_train(); assert n % 3 == 0 and (orig[0::3] % 3 == 0).all() and (orig[2::3] == orig[0::3] + 2).all(), 'rows come in groups of three'
    light = np.repeat(z['extent'][2::3] < LIGHT, 3); H = np.flatnonzero((orig % 3 == 0) & light); g = [d[k // 3] for k in orig[H].tolist()]
    with mp.Pool(int(procs)) as pool: L = pool.map(human, [(x[COLS[0]], x[COLS[2]]) for x in g], chunksize=16)
    tk = Tokenizer.from_file(tokdir + '/tokenizer.json'); tk.no_truncation(); tk.no_padding(); text = [x[COLS[0]] for x in g]; ids, lab = tokens(tk, text, L); e = np.full(len(z['ids']), -1, np.int8); se = np.full(len(z['strip_ids']), -1, np.int8); I = z['ids']; y = orig % 3
    for j, t, l in zip(H.tolist(), ids, lab): assert np.array_equal(I[off[j]:off[j + 1]], t), 'other tokens than in the data file'; e[off[j]:off[j + 1]] = l
    P = np.repeat((y == 2) & light, np.diff(off)); e[P] = w['wlab'][P]; at = {j: k for k, j in enumerate(H.tolist())}; S = z['strip_index']; J = [(m, at[j]) for m, j in enumerate(S.tolist()) if j in at]; keep = []
    for _, k in J:
        q = np.ones(len(text[k]), bool)
        for x in MARK.finditer(text[k]): q[x.start():x.end()] = False
        keep.append(q)
    ids, lab = tokens(tk, [MARK.sub('', text[k]) for _, k in J], [L[k][q] for (_, k), q in zip(J, keep)]); SI = z['strip_ids']
    for (m, _), t, l in zip(J, ids, lab): assert np.array_equal(SI[so[m]:so[m + 1]], t), 'other tokens than in the data file'; se[so[m]:so[m + 1]] = l
    P = np.repeat(((y == 2) & light)[S], np.diff(so)); se[P] = w['strip_wlab'][P]; np.savez_compressed(out, elab=e, strip_elab=se); k = np.repeat(np.where(light, y, 9), np.diff(off)); print(n, 'texts,', int(light.sum()) // 3, 'light pairs |', {m: dict(kept=int((e[k == c] == 0).sum()), changed=int((e[k == c] == 1).sum()), none=int((e[k == c] == -1).sum())) for c, m in ((0, 'human'), (2, 'polished'))}, '| marker-free human texts', len(J), '|', round(time.time() - t0), 's')


if __name__ == '__main__': main(*sys.argv[1:])
