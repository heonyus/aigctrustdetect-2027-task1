"""When the three detectors are unsure, and how much the reader (reader.py) counts there. All numbers come from official training texts that the scoring models had not seen.

  python weigh.py lists                                    texts for the pilot and for the check  -> lists/pilot.json, lists/check.json, table.npz
  python weigh.py pilot <folder with the answers>          which instruction is used              -> pilot.json
  python weigh.py check <folder with the answers>          the one look: go or no-go, weights     -> check.json, weights.json
  python weigh.py items <test file> <items.json> <probs.npz> [<probs.npz> ...]                  unsure texts of a test file
  python weigh.py apply <answers.jsonl> <out.npz> <probs.npz> [<probs.npz> ...]                 frozen weights on new texts, each text on its own
  python weigh.py test                                     invented numbers only

Unsure: the detectors do not agree, or the largest mean probability is less than e^2 = 7.4 times the second.
Rule for an unsure text with mean probabilities p and answer r of the reader (both H, G, R):
  odds of G against the rest  = pG / (pH + pR) * exp(b2 * logit(rG) + d2)
  log odds of R against H     = a * log(pR / pH) + b1 * log(rR / rH) + d1"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BAND, CUT, H, G, R = 2., .02, 0, 1, 2          # H human, G generated, R refined = labels 0, 1, 2
LANGS = ('ar', 'zh', 'pt', 'fr', 'de', 'en')
ROOT = HERE.parent
SHIFT_DEV = ('run_e3/probs_dev.npz', 'run_shift/probs_dev_ep2.00.npz')      # 4B model and encoder, trained without Portuguese, Arabic and one subject per other language
SHIFT_HOLDOUT = ('run_shift/probs_holdout_ep2.00.npz',)                                 # the same encoder on the holdout
SYSTEM_DEV = ('run_m8/probs_dev_whole.npz', 'run_s/probs_dev.npz', 'run_w/probs_dev.npz')   # L, S, W


def members(files, ids=None):
    """Probabilities of every model in the same order: (models, texts, 3)."""
    P = []
    for f in files:
        z = np.load(f); k = z['record_id' if 'record_id' in z.files else 'idx'].tolist(); ids = k if ids is None else ids; at = {i: n for n, i in enumerate(k)}; P.append(z['probs'].astype(float)[[at[i] for i in ids]])
    return np.stack(P), ids


def unsure(P):
    p = P.mean(0); s = np.sort(p, 1); gap = np.log(s[:, 2] + 1e-9) - np.log(s[:, 1] + 1e-9); h = P.argmax(2)
    return (h != h[0]).any(0) | (gap < BAND), p, gap


def logistic(X, t, w):
    """Weighted logistic regression by Newton steps; the tiny ridge only keeps the solution finite."""
    c = np.zeros(X.shape[1])
    for _ in range(100):
        q = 1 / (1 + np.exp(-np.clip(X @ c, -30, 30))); g = X.T @ (w * (q - t)) + 1e-3 * c; s = np.linalg.solve((X * (w * q * (1 - q))[:, None]).T @ X + 1e-3 * np.eye(len(c)), g); c -= s
        if np.abs(s).max() < 1e-10: break
    return c


share = lambda r: np.clip(r / r.sum(1, keepdims=True), CUT, 1 - CUT)
log_g = lambda r: (lambda q: np.log(q / (1 - q)))(share(r)[:, G])
log_r = lambda r: (lambda q: np.log(q[:, R] / q[:, H]))(share(r))
log_p = lambda p: np.clip(np.log(p[:, R] + 1e-9) - np.log(p[:, H] + 1e-9), -6, 6)
one = lambda n: np.ones(n)


def balance(t, odds):
    """Weights that give the rows with t = 1 'odds' times the weight of the others; the mean weight is 1."""
    w = np.where(t == 1, odds / max(1, (t == 1).sum()), 1 / max(1, (t == 0).sum())); return w * len(t) / w.sum()


def fit(p, r, y, zone):
    """Two steps. (1) The reader alone, classes in balance: what its number on R against H, and its number on G, say about the truth. (2) In the unsure texts: how much this counts beside the detectors, without an offset,
    because an offset fitted here would copy the habits of the weaker detectors of the check. Rows outside zone are the added generated texts; they only serve step 1 for G."""
    t = (y == G).astype(float); b2, d2 = logistic(np.c_[log_g(r), one(len(y))], t, balance(t, .5)); d2 -= np.log(.5)
    k = zone & (y != G); t = (y[k] == R).astype(float); v = balance(t, 1.); b1, d1 = logistic(np.c_[log_r(r[k]), one(k.sum())], t, v); a, c = logistic(np.c_[log_p(p[k]), b1 * log_r(r[k]) + d1], t, v)
    return dict(a=float(a), b1=float(c * b1), d1=float(c * d1), b2=float(b2), d2=float(d2))


def combine(p, r, w):
    g = p[:, G] / (p[:, H] + p[:, R]) * np.exp(w['b2'] * log_g(r) + w['d2']); g = g / (1 + g); s = 1 / (1 + np.exp(-np.clip(w['a'] * log_p(p) + w['b1'] * log_r(r) + w['d1'], -30, 30)))
    return np.c_[(1 - g) * (1 - s), g, (1 - g) * s]


def f1(y, h): C = np.zeros((3, 3)); np.add.at(C, (y, h), 1); return float((2 * np.diag(C) / np.maximum(1, C.sum(0) + C.sum(1))).mean())
def area(s, t): o = np.r_[s[t == 1], s[t == 0]]; k = np.argsort(np.argsort(o, kind='stable'), kind='stable') + 1.; [k.__setitem__(o == v, k[o == v].mean()) for v in np.unique(o)]; n, m = int((t == 1).sum()), int((t == 0).sum()); return float((k[:n].sum() - n * (n + 1) / 2) / (n * m))


def answers(path, version=None):
    """First valid answer of every text; one version of the instruction per file."""
    A, V = {}, set()
    for l in open(path):
        x = json.loads(l)
        if x['answer'] is not None: A.setdefault(x['id'], [x['answer'][k] for k in 'HGR']); V.add(x['mark'])
    assert len(V) == 1, V; return A, V.pop()


def official():
    """Label, language and group of the official training texts, by 3 * position of the group + label."""
    z = np.load(ROOT / 'out/train_q.npz'); l = z['langs'][z['lang']]; l = np.where(l == 'es', 'pt', np.where(l == 'other', 'en', l)); return z['labels'].astype(int), l, z['topic_out'] | np.isin(l, ('pt', 'ar'))


def lists():
    y, l, new = official(); T = dict(set=[], id=[], p=[]); os.makedirs(HERE / 'lists', exist_ok=True); band = {}
    for name, files in (('A', SHIFT_DEV), ('B', SHIFT_HOLDOUT), ('C', SYSTEM_DEV)):
        P, ids = members([ROOT / f for f in files]); u, p, gap = unsure(P); ids = np.array(ids); T['set'] += [name] * int(u.sum()); T['id'] += ids[u].tolist(); T['p'].append(p[u]); band[name] = ids[~u & (gap < 3)]
        print(name, 'texts', len(ids), 'unsure', int(u.sum()), 'wrong there', int((p.argmax(1) != y[ids])[u].sum()), {k: (int((u & (l[ids] == k)).sum()), int((u & (l[ids] == k) & (p.argmax(1) != y[ids])).sum())) for k in LANGS})
        if name == 'B': order = ids[np.argsort(gap, kind='stable')]; order = order[(y[order] == G) & ~np.isin(order, ids[u])]
    gen, pilot = [], []; taken = set(T['id'])
    for k in LANGS: o = order[l[order] == k]; gen += o[:20].tolist(); pilot += o[20:22].tolist()
    q = np.random.default_rng(29).permutation(np.unique(np.r_[band['A'], band['B']]))
    for k in LANGS:
        for c in (H, R): v = [i for i in q.tolist() if l[i] == k and y[i] == c and i not in taken][:10]; assert len(v) == 10, (k, c, len(v)); pilot += v
    T['set'] += ['G'] * len(gen); T['id'] += gen; T['p'].append(np.full((len(gen), 3), 1 / 3)); i = np.array(T['id']); np.savez(HERE / 'table.npz', set=np.array(T['set']), id=i, p=np.concatenate(T['p']), label=y[i], lang=l[i], new=new[i])
    check = np.random.default_rng(2027).permutation(np.unique(i)).tolist(); assert not set(check) & set(pilot); f = os.path.relpath(ROOT / 'data/train.json', HERE)
    for n, v in (('pilot', np.random.default_rng(3).permutation(pilot).tolist()), ('check', check)): json.dump(dict(file=f, ids=v), open(HERE / f'lists/{n}.json', 'w')); print(n, len(v), 'texts, classes', np.bincount(y[v], minlength=3).tolist())


def pilot(folder):
    ids = json.load(open(HERE / 'lists/pilot.json'))['ids']; y, l, _ = official(); L, Z = {}, {}
    for v in ('plain', 'examples'):
        if not os.path.exists(f'{folder}/pilot_{v}.jsonl'): continue
        A, m = answers(f'{folder}/pilot_{v}.jsonl'); k = np.array([i for i in ids if i in A]); r = np.array([A[i] for i in k.tolist()], float); c = y[k]; hr = c != G; t = (c[hr] == R).astype(float); x = log_r(r[hr]); w = logistic(np.c_[x, one(len(x))], t, one(len(x))); q = 1 / (1 + np.exp(-(x * w[0] + w[1]))); z = -np.log(np.where(t == 1, q, 1 - q))
        L[v] = dict(zip(k[hr].tolist(), z)); Z[v] = dict(mark=m, answered=len(k), area_R_against_H=round(area(x, t), 3), log_loss=round(float(z.mean()), 4), largest_number_right=[int((r.argmax(1) == c)[c == j].sum()) for j in range(3)], of=np.bincount(c, minlength=3).tolist(), slope=round(float(w[0]), 2), offset=round(float(w[1]), 2))
    use = 'plain'
    if len(L) == 2: b = [i for i in L['plain'] if i in L['examples']]; d = np.array([L['plain'][i] - L['examples'][i] for i in b]); s = d.std(ddof=1) / np.sqrt(len(d)); Z['gain_of_examples'] = dict(log_loss=round(float(d.mean()), 4), standard_error=round(float(s), 4)); use = 'examples' if d.mean() > 1.64 * s else 'plain'
    Z.update(use=use, go_on=bool(Z[use]['area_R_against_H'] >= .60)); return Z


def judge(T, A, dev):
    """T: rows of the table, A: answers, dev: (probabilities of L, S, W on all dev texts, ids, labels). Every row is decided by weights that never saw its language."""
    s, i, p, y, l = T['set'], T['id'], T['p'], T['label'], T['lang']; have = np.array([k in A for k in i.tolist()]); r = np.array([A.get(k, [1, 1, 1]) for k in i.tolist()], float); b = p.argmax(1); e = b.copy(); alone = np.full(len(i), -1); hard = np.isin(s, ('A', 'B')); W = {}
    for k in LANGS:
        o = have & (l != k); f = o & (hard | (s == 'G')); W[k] = fit(p[f], r[f], y[f], hard[f]); n = have & (l == k); q = combine(p[n], r[n], W[k]); e[n] = q.argmax(1); alone[n] = combine(np.full((n.sum(), 3), 1 / 3), r[n], W[k]).argmax(1)
    f = have & (hard | (s == 'G')); w = fit(p[f], r[f], y[f], hard[f]); E = lambda h, m: int((h[m] != y[m]).sum()); pair = lambda m: dict(texts=int(m.sum()), errors=[E(b, m), E(e, m)], corrected=int(((b != y) & (e == y) & m).sum()), broken=int(((b == y) & (e != y) & m).sum()), reader_alone=E(alone, m & have))
    P, ids, yd = dev; h = P.argmax(1); d = h.copy(); at = {k: n for n, k in enumerate(ids)}
    for n in np.flatnonzero(s == 'C').tolist(): d[at[int(i[n])]] = e[n]
    g = np.unique(i[hard] // 3, return_inverse=True)[1]; c = np.zeros((g.max() + 1, 2)); np.add.at(c, g, np.c_[b[hard] != y[hard], e[hard] != y[hard]]); q = np.random.default_rng(7007).multinomial(len(c), np.full(len(c), 1 / len(c)), size=5000) @ c; lo, hi = np.quantile(1 - q[:, 1] / q[:, 0], (.05, .95))
    X = dict(answered=int(have.sum()), rows=len(i), zone=pair(hard), fewer_errors=round(1 - E(e, hard) / max(1, E(b, hard)), 3), interval90=[round(float(lo), 3), round(float(hi), 3)], by_language={k: pair(hard & (l == k)) for k in LANGS}, shifted_dev=pair(s == 'A'), shifted_holdout=pair(s == 'B'), only_new_languages_and_subjects=pair(hard & T['new']), system_zone_on_dev=pair(s == 'C'), generated_texts_found_without_detectors=[int((alone[s == 'G'] == G).sum()), int((s == 'G').sum())],
             dev=dict(errors=[int((h != yd).sum()), int((d != yd).sum())], macro_f1=[round(f1(yd, h), 5), round(f1(yd, d), 5)]), changes={f'{"HGR"[u]}->{"HGR"[v]}': [int((hard & (b == u) & (e == v)).sum()), int((hard & (b == u) & (e == v) & (y == v)).sum())] for u in range(3) for v in range(3) if u != v}, area_R_against_H=round(area(log_r(r[hard & have & (y != G)]), (y[hard & have & (y != G)] == R).astype(float)), 3), weights=w, weights_without={k: {a: round(v, 2) for a, v in W[k].items()} for k in LANGS})
    B = X['by_language'].values(); X['conditions'] = dict(fifth_fewer=E(e, hard) <= .8 * E(b, hard), better_in_four_languages=sum(v['errors'][1] < v['errors'][0] for v in B) >= 4, no_language_more_than_two_worse=max(v['errors'][1] - v['errors'][0] for v in B) <= 2, no_loss_on_dev=f1(yd, d) >= f1(yd, h), nine_of_ten_answered=bool(have.mean() >= .9)); X['go'] = all(X['conditions'].values()); return X


def table(): z = np.load(HERE / 'table.npz'); return {k: z[k] for k in z.files}
def dev_system(): P, ids = members([ROOT / f for f in SYSTEM_DEV]); y, _, _ = official(); return P.mean(0), ids, y[np.array(ids)]


if __name__ == '__main__':
    what, a = sys.argv[1], sys.argv[2:]
    if what == 'lists': lists()
    if what == 'pilot': Z = pilot(a[0]); json.dump(Z, open(HERE / 'pilot.json', 'w'), indent=1); print(json.dumps(Z, indent=1))
    if what == 'check':
        assert not (HERE / 'check.json').exists(), 'the one look was already taken'; A, m = answers(f'{a[0]}/check_{json.load(open(HERE / "pilot.json"))["use"]}.jsonl'); X = judge(table(), A, dev_system()); X['mark'] = m; json.dump(X, open(HERE / 'check.json', 'w'), indent=1); json.dump(dict(X['weights'], mark=m, go=X['go']), open(HERE / 'weights.json', 'w'), indent=1); print(json.dumps(X, indent=1))
    if what == 'items':
        P, ids = members(a[2:]); u, _, _ = unsure(P); json.dump(dict(file=os.path.relpath(os.path.abspath(a[0]), HERE), ids=[i for i, k in zip(ids, u) if k]), open(a[1], 'w')); print(a[1], int(u.sum()), 'of', len(ids), 'texts are unsure')
    if what == 'apply':
        w = json.load(open(HERE / 'weights.json')); assert w['go']; A, m = answers(a[0]); assert m == w['mark'], 'other instruction or model than in the check'; P, ids = members(a[2:]); u, p, _ = unsure(P); n = np.array([bool(k) and i in A for i, k in zip(ids, u)]); q = p.copy(); q[n] = combine(p[n], np.array([A[i] for i, k in zip(ids, n) if k], float), w); assert np.isfinite(q).all()
        np.savez(a[1], probs=q.astype(np.float32), members=q[None].astype(np.float32), record_id=np.array(ids), read=n); print(a[1], len(ids), 'texts,', int(u.sum()), 'unsure,', int(n.sum()), 'read,', int((q.argmax(1) != p.argmax(1)).sum()), 'labels differ from the mean of the detectors')
    if what == 'test':
        T = table(); y = T['label']; dev = dev_system(); rng = np.random.default_rng(5)
        for name, skill, trick in (('knows nothing', 0., ''), ('weak', .7, ''), ('good', 1.6, ''), ('good, but calls Arabic refined', 1.6, 'ar')):
            u = {}
            for i in np.unique(T['id']).tolist(): c = i % 3; z = rng.normal(0, 1, 3); z[c] += skill * (2 if c == G else 1); z = z + (np.array([0, 0, 4.]) if trick and T['lang'][T['id'] == i][0] == trick else 0); q = np.exp(z) / np.exp(z).sum(); u[i] = np.maximum(0, np.round(100 * q)).tolist()
            X = judge(T, u, dev); print(name, '| zone', X['zone'], 'fewer', X['fewer_errors'], X['interval90'], '| dev', X['dev'], '| G', X['generated_texts_found_without_detectors'], '| go', X['go'], X['conditions'], {k: round(v, 2) for k, v in X['weights'].items()})
