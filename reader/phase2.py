"""The reader in Phase 2: it reads the unsure texts of every language except English; English texts keep the label of the mean of L, S and W.
Leaving out English was decided after the check (weigh.py check) had missed its rule in English. It is a decision, not a result of that rule (technical report, "Decision after the check").

  python phase2.py recheck <folder with the answers of the check>                    numbers of the check if English keeps its labels
  python phase2.py zone <test file> <items.json> <probs.npz> [<probs.npz> ...]       unsure texts that are not English
  python phase2.py ask <items.json> <answers.jsonl>                                  one call per text (reader.py, "examples"), at most 300 calls
  python phase2.py apply <items.json> <answers.jsonl> <out.npz> <probs.npz> [<probs.npz> ...]     frozen numbers of weights_phase2.json, each text on its own

English: lang.py, from this single text alone, says "en" or "other" (in the check, too, "other" counted as English). A text without an answer keeps its label."""
import collections, json, os, sys
from pathlib import Path
import numpy as np
import reader, weigh
from reader import language

HERE = Path(__file__).resolve().parent
KEEP, CALLS = ('en', 'other'), 300


def zone(test, out, files):
    P, ids = weigh.members(files); u, _, _ = weigh.unsure(P); T = {r['id']: r['text'] for r in json.load(open(test))}; assert set(ids) == set(T) and len(ids) == len(T)
    read = [i for i, k in zip(ids, u) if k and language(T[i]) not in KEEP]; json.dump(dict(file=os.path.relpath(os.path.abspath(test), HERE), ids=read), open(out, 'w'))
    print(out, len(ids), 'texts,', int(u.sum()), 'unsure,', len(read), 'of them not English')


def ask(items, out):
    folder = Path(os.path.abspath(out)).parent; before = sum(sum(1 for _ in open(p)) for p in folder.glob('*.jsonl') if p.name != Path(out).name)
    reader.MAX_CALLS = min(reader.MAX_CALLS, before + CALLS); return reader.ask_all(reader.load(items), out, 'examples', json.load(open(HERE / 'examples.json')))


def apply(items, log, out, files):
    w = json.load(open(HERE / 'weights_phase2.json')); A, m = weigh.answers(log); assert m == w['mark'], 'other instruction or model than in the check'; P, ids = weigh.members(files); u, p, _ = weigh.unsure(P)
    listed = set(json.load(open(items))['ids']); assert set(A) <= listed <= {i for i, k in zip(ids, u) if k}; n = np.array([i in A for i in ids]); q = p.copy(); q[n] = weigh.combine(p[n], np.array([A[i] for i, k in zip(ids, n) if k], float), w); assert np.isfinite(q).all() and np.abs(q.sum(1) - 1).max() < 2e-3
    np.savez(out, probs=q, members=q[None], record_id=np.array(ids), read=n); print(out, len(ids), 'texts,', len(listed), 'listed,', int(n.sum()), 'read,', int((q.argmax(1) != p.argmax(1)).sum()), 'labels differ from the mean of the detectors')


def recheck(folder):
    """The same leave-one-language-out weights as in the check; only the texts that are English by the rule above keep the label of the detectors."""
    T = weigh.table(); s, i, p, y, l = T['set'], T['id'], T['p'], T['label'], T['lang']; A, _ = weigh.answers(f'{folder}/check_examples.jsonl'); have = np.array([k in A for k in i.tolist()]); r = np.array([A.get(k, [1, 1, 1]) for k in i.tolist()], float); hard = np.isin(s, ('A', 'B')); b = p.argmax(1); e = b.copy()
    for k in weigh.LANGS: f = have & (l != k) & (hard | (s == 'G')); n = have & (l == k); e[n] = weigh.combine(p[n], r[n], weigh.fit(p[f], r[f], y[f], hard[f])).argmax(1)
    D = json.load(open(HERE / json.load(open(HERE / 'lists/check.json'))['file'])); tag = np.array([language(D[k // 3][reader.COLS[k % 3]]) for k in i.tolist()]); full = e.copy(); e = np.where(np.isin(tag, KEEP), b, e); E = lambda h, m: int((h[m] != y[m]).sum())
    print('rows whose own tag is not that of their group:', int(((np.isin(tag, KEEP)) != (l == 'en')).sum()), 'of', len(i))
    print('A and B, errors: detectors', E(b, hard), '| reader everywhere', E(full, hard), '| English keeps its labels', E(e, hard), '| corrected', int((hard & (b != y) & (e == y)).sum()), 'broken', int((hard & (b == y) & (e != y)).sum()))
    for k in weigh.LANGS: print('  ', k, [E(h, hard & (l == k)) for h in (b, full, e)])
    print('   languages and subjects left out of the training of the detectors', [E(h, hard & T['new']) for h in (b, full, e)])
    P, ids, yd = weigh.dev_system(); h = P.argmax(1); at = {k: n for n, k in enumerate(ids)}; c = np.flatnonzero(s == 'C')
    for name, v in (('detectors', b), ('reader everywhere', full), ('English keeps its labels', e)):
        d = h.copy(); d[[at[int(i[n])] for n in c]] = v[c]; print('dev, L, S and W,', name, '| errors', int((d != yd).sum()), 'macro-F1', round(weigh.f1(yd, d), 5), '| in the zone', E(v, s == 'C'), 'by language', {k: E(v, (s == 'C') & (l == k)) for k in weigh.LANGS})


if __name__ == '__main__':
    os.umask(0o077); what, a = sys.argv[1], sys.argv[2:]
    if what == 'recheck': recheck(a[0])
    if what == 'zone': zone(a[0], a[1], a[2:])
    if what == 'ask': sys.exit(ask(a[0], a[1]))
    if what == 'apply': apply(a[0], a[1], a[2], a[3:])
