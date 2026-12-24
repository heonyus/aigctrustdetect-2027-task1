"""Gate for the second model S. C = equal mean of L (first 8B, texts read whole) and S (read whole), against L, on dev.
  STRONG: macro-F1 of C at least .001 above L and the lower end of the 90% group bootstrap interval above 0.   WEAK: not below L.   HARM: below L.
  python decide_s.py <run folder with probs_dev.npz> [--data out/s_data.npz] [--members gpu_results]"""
import argparse, json
import numpy as np
from common import confusion, f1s
mf = lambda y, h: float(f1s(confusion(y, h)).mean())


def rule(new, data, members):
    z = np.load(data); org = z['orig']; rd = lambda f: (lambda q: dict(zip(q['idx'].tolist(), q['probs'].astype(float))))(np.load(f'{members}/run_m8/{f}.npz')); L = rd('probs_dev') | rd('probs_devlong')
    m = np.flatnonzero((z['split'] == 1) & np.isin(org, list(new))); o = org[m].tolist(); y = z['labels'][m].astype(int); lang = z['langs'][z['lang'][m]]; l, s = (np.array([d[k] for k in o], float) for d in (L, new)); P = dict(L=l.argmax(1), S=s.argmax(1), C=((l + s) / 2).argmax(1)); e = {k: p != y for k, p in P.items()}
    u, v = np.unique(z['group'][m], return_inverse=True); W = np.random.default_rng(7007).multinomial(len(u), np.full(len(u), 1 / len(u)), size=5000); f = lambda M: (lambda c: (2 * np.einsum('nii->ni', c) / np.maximum(1, c.sum(1) + c.sum(2))).mean(1))(M.reshape(-1, 3, 3)); K = {k: np.zeros((len(u), 9)) for k in 'LC'}
    for k in 'LC': np.add.at(K[k], (v, y * 3 + P[k]), 1)
    d = f(W @ K['C']) - f(W @ K['L']); gain = mf(y, P['C']) - mf(y, P['L']); lo, hi = (float(np.quantile(d, q)) for q in (.05, .95))
    return dict(texts=len(m), f1={k: round(mf(y, p), 4) for k, p in P.items()}, errors={k: int(x.sum()) for k, x in e.items()}, both_wrong=int((e['L'] & e['S']).sum()), corrected=int((e['L'] & ~e['C']).sum()), broken=int((~e['L'] & e['C']).sum()), errors_by_language={str(g): [int(e['L'][lang == g].sum()), int(e['C'][lang == g].sum())] for g in np.unique(lang)}, gain=round(gain, 4), interval90=[round(lo, 4), round(hi, 4)], verdict='STRONG' if gain >= .001 and lo > 0 else 'WEAK' if gain >= 0 else 'HARM')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('run'); p.add_argument('--data', default='out/s_data.npz'); p.add_argument('--members', default='gpu_results'); a = p.parse_args(); q = np.load(a.run + '/probs_dev.npz'); print(json.dumps(rule(dict(zip(q['idx'].tolist(), q['probs'])), a.data, a.members), indent=1))
