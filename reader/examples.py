"""Examples for the version "examples" of reader.py -> examples.json. Per language two groups (beginning of the human, the refined and the generated text) and 30 single replacements.
All come from official training groups that the detector S was trained on, so none of them is in dev or holdout. Fixed seeds; the texts to be judged play no part. Prints lengths only."""
import difflib, json, os, sys
import numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, '.')
from common import COLS, load_train
from lang import lang_of
from word.labels import UNIT


def units(t): return [(m.start(), m.end()) for m in UNIT.finditer(t)]
def replacements(h, p):
    a, b = units(h), units(p); out = []
    for o, i, j, k, l in difflib.SequenceMatcher(None, [h[s:e] for s, e in a], [p[s:e] for s, e in b], autojunk=False).get_opcodes():
        if o == 'replace' and j - i <= 8 and l - k <= 8 and i > 1 and k > 1:
            x, y = h[a[i - 1][0]:a[j - 1][1]], p[b[k - 1][0]:b[l - 1][1]]
            if '\n' not in x + y: out.append(f'{x.strip()} => {y.strip()}')
    return out
def beginning(h, p, lo):
    """Both sides cut behind the first unchanged words after lo characters, so that they end at the same place."""
    a, b = units(h), units(p)
    for i, k, n in difflib.SequenceMatcher(None, [h[s:e] for s, e in a], [p[s:e] for s, e in b], autojunk=False).get_matching_blocks():
        for c in range(1, n):
            x, y = a[i + c][1], b[k + c][1]
            if x >= lo and (h[x - 1] in '.!?\u3002\uff01\uff1f\u061f' or x > 1.6 * lo): return h[:x].strip(), p[:y].strip()
def cut(t, lo):
    e = next((n + 1 for n in range(lo, min(len(t), int(1.6 * lo))) if t[n] in '.!?\u3002\uff01\uff1f\u061f'), int(1.6 * lo)); return t[:e].strip()


z = np.load('out/s_data.npz'); y, g, x, s = z['labels'], z['group'], z['extent'], z['split']; o = np.random.default_rng(2027).permutation(np.unique(g[s == 0])); assert len(o) == 15200
T = np.flatnonzero((y == 2) & (s == 0) & np.isin(g, o[:13706])); share = dict(zip(g[T].tolist(), x[T].tolist())); d = load_train(); L, B = {}, {}
for k in np.random.default_rng(29).permutation(T).tolist(): i = int(g[k]); L.setdefault(lang_of(d[i][COLS[0]]), []).append(i)
for l in ('ar', 'zh', 'pt', 'fr', 'de', 'en'):
    lo = 250 if l == 'zh' else 600; P, used, E = [], set(), []; r = np.random.default_rng(30)
    for i in L[l]:
        if len(P) == 2: break
        if .12 < share[i] < .4:
            v = beginning(d[i][COLS[0]], d[i][COLS[2]], lo)
            if v and v[0] != v[1] and max(map(len, v)) < 2.2 * lo and len(replacements(*v)) >= 3 and len(d[i][COLS[1]]) > lo: P.append('<human>\n%s\n</human>\n<refined>\n%s\n</refined>\n<generated>\n%s\n</generated>' % (*v, cut(d[i][COLS[1]], lo))); used.add(i)
    for i in [i for i in L[l] if i not in used and share[i] < .45][:200]:
        e = replacements(d[i][COLS[0]], d[i][COLS[2]])
        if e: E.append(e[int(r.integers(len(e)))])
    assert len(P) == 2 and len(E) >= 30; B[l] = '\n\n'.join(P) + '\n\nReplacements:\n' + '\n'.join(E[:30]); print(l, 'characters', len(B[l]))
os.umask(0o077); json.dump(B, open('reader/examples.json', 'w'), ensure_ascii=False)
