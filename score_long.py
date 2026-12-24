"""Dev texts longer than one window, read whole: one window of up to 3,068 tokens instead of the mean over 767-token windows. Same frozen model.
  python score_long.py <run folder with lora.pt> <base model> <out.npz> [--max-minutes 12] [--data out/train_q.npz | --test packed.npz]"""
import argparse, time
import numpy as np, torch
import train_llm as T
from train import Packed
a = argparse.ArgumentParser(); a.add_argument('run'); a.add_argument('base'); a.add_argument('out'); a.add_argument('--max-minutes', type=float, default=12); a.add_argument('--data', default='out/train_q.npz'); a.add_argument('--test'); a.add_argument('--W', type=int, default=3068); a.add_argument('--tokens', type=int, default=12288); a.add_argument('--limit', type=int); a = a.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); net = T.Detector(a.base, 16, 32, dev, torch.bfloat16); par = net.trained(); c = torch.load(f'{a.run}/lora.pt', map_location='cpu'); assert set(c) == set(par)
with torch.no_grad():
    for n, p in par.items(): p.copy_(c[n])
net.eval(); d = Packed(a.test or a.data, a.W); L = np.diff(d.offsets); i = np.flatnonzero(L > 767) if a.test else np.flatnonzero((d.z['split'] == 1) & (L > 767))
if a.limit: i = i[::len(i) // a.limit]
w = sorted(((j, s) for j, k in enumerate(i) for s in d.eval_windows(int(k), 4)), key=lambda t: -len(t[1]))  # longest first, so a time limit keeps the texts that matter most
p, n = np.zeros((len(i), 3)), np.zeros(len(i)); tot = np.bincount([j for j, _ in w], minlength=len(i)); t0 = time.time(); k = 0
with torch.no_grad():
    while k < len(w) and (time.time() - t0) / 60 < a.max_minutes:
        b = w[k:k + max(1, a.tokens // (len(w[k][1]) + 1))]; x, last = T.collate([s for _, s in b], d.pad, d.eos, dev); q = torch.softmax(net(x, last)[0].float(), -1).cpu().numpy(); k += len(b)
        for (j, _), v in zip(b, q): p[j] += v; n[j] += 1
ok = n == tot; np.savez(a.out, idx=i[ok], probs=(p[ok] / n[ok][:, None]).astype(np.float32), **({'record_id': d.z['record_id'][i[ok]]} if a.test else {})); print(f'{ok.sum()} of {len(i)} texts, {(time.time() - t0) / 60:.1f} min, longest first')
