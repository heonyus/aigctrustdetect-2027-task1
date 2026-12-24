"""Word-level edit labels from the official pairs (human text -> its polished version), stored per character so that any tokenizer can use them.  python word/labels.py [--every n]   -> out/word_chars.npz
Units: words, single Han characters, single punctuation marks. Per character of the polished text: 1 = the unit is new (replaced or inserted), 0 = kept from the human text, -1 = no label (white space, the markers ** and #, and single kept units squeezed between two large rewritten stretches, where the match is most likely chance).
Whole human texts are 0, whole generated texts are 1 (as in MixDetect, arXiv 2609.32625, "Full"); they need no file. Deleted words leave no label.
Check for every pair: human text plus the stored edit script gives back the polished text, character by character."""
import argparse, difflib, json, multiprocessing as mp, re, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import COLS, load_train
from pack import MARK
UNIT = re.compile(r'[\u3400-\u9fff]|[^\W\u3400-\u9fff]+|[^\w\s]')
SMALL, LARGE = 1, 6  # a kept run of one unit between two changed runs of at least six new units is not trusted


def pair(q):
    h, p = q; u, v = ([(m.start(), m.end()) for m in UNIT.finditer(s)] for s in (h, p)); a, b = [h[i:j] for i, j in u], [p[i:j] for i, j in v]
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes(); lab = np.full(len(p), -1, np.int8); places = deleted = 0
    for k, (t, i1, i2, j1, j2) in enumerate(ops):
        c = 0 if t == 'equal' else 1; places += c; deleted += (i2 - i1) if t == 'delete' else 0
        if t == 'equal' and j2 - j1 <= SMALL and 0 < k < len(ops) - 1 and min(ops[k - 1][4] - ops[k - 1][3], ops[k + 1][4] - ops[k + 1][3]) >= LARGE: c = -1
        for s, e in v[j1:j2]: lab[s:e] = c
    # edit script: kept units come from the human text, everything else from the stored insertions
    keep = {j1 + x: i1 + x for t, i1, i2, j1, j2 in ops if t == 'equal' for x in range(j2 - j1)}; ins = {j: b[j] for j in range(len(b)) if j not in keep}; order = [keep[j] for j in sorted(keep)]
    gaps = [p[x:y] for x, y in zip([0] + [e for _, e in v], [s for s, _ in v] + [len(p)])]; back = gaps[0] + ''.join((a[keep[j]] if j in keep else ins[j]) + gaps[j + 1] for j in range(len(b)))
    new = np.array([j not in keep for j in range(len(b))]); ok = back == p and order == sorted(set(order)) and all((lab[s:e] == 1).all() == bool(n) for (s, e), n in zip(v, new))
    for m in MARK.finditer(p): lab[m.start():m.end()] = -1
    return lab, (ok, len(a), len(b), int(new.sum()), places, deleted, int((lab == -1).sum()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--every', type=int, default=1); p.add_argument('--procs', type=int, default=2); p.add_argument('--out', default='out/word_chars.npz'); a = p.parse_args(); t = time.time(); d = load_train()[::a.every]
    with mp.Pool(a.procs) as pool: r = pool.map(pair, [(g[COLS[0]], g[COLS[2]]) for g in d], chunksize=16)
    s = np.array([x[1] for x in r], np.int64); assert s[:, 0].all(), f'{(s[:, 0] == 0).sum()} pairs are not rebuilt'
    np.savez_compressed(a.out, lab=np.concatenate([x[0] for x in r]), offsets=np.concatenate([[0], np.cumsum([len(x[0]) for x in r])]), stats=s, stat_names=['rebuilt', 'units_human', 'units_polished', 'units_new', 'edited_places', 'units_only_deleted', 'chars_without_label'], every=a.every)
    n = s[:, 3] / np.maximum(1, s[:, 2]); print(len(d), 'pairs, all rebuilt; share of new units, quantiles 5/25/50/75/95:', np.quantile(n, [.05, .25, .5, .75, .95]).round(3).tolist(), '| edited places', np.quantile(s[:, 4], [.05, .25, .5, .75]).tolist(), '| pairs without any new unit', int((s[:, 3] == 0).sum()), 'of these identical', int(sum(g[COLS[0]] == g[COLS[2]] for g in d)), '|', round(time.time() - t), 's')
