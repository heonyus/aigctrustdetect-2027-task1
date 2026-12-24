"""Second model S for the mean with L: Ministral 3 8B Base with the recipe of the first 8B (split T, windows of 767 tokens, one pass), then dev and, after the gate, Phase 1, texts read whole.
  python train_second.py --end <epoch seconds> --out run_s [--base ...] [--data s_data.npz] [--p1 s_p1.npz] [--members .]
Everything must be finished --reserve-min minutes before --end. The clock decides only how many training groups are used (all 15,200 if they fit; otherwise a random part, always whole groups). Run again with the same --out it goes on from the last checkpoint."""
import argparse, json, math, sys, time, traceback
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from decide_s import rule
from train import Packed, log
from train_llm import Detector, collate, set_gc
a = argparse.ArgumentParser(); a.add_argument('--end', type=float, required=True); a.add_argument('--out', required=True); a.add_argument('--base', default='mistralai/Ministral-3-8B-Base-2512'); a.add_argument('--data', default='s_data.npz'); a.add_argument('--p1', default='s_p1.npz'); a.add_argument('--members', default='.')
a.add_argument('--reserve-min', type=float, default=6); a.add_argument('--lr', type=float, default=1e-4); a.add_argument('--texts', type=int, default=16, help='texts per step'); a.add_argument('--micro-tokens', type=int, default=1536); a.add_argument('--window', type=int, default=767); a.add_argument('--whole', type=int, default=3068); a.add_argument('--eval-tokens', type=int, default=12288); a.add_argument('--seed', type=int, default=2027)
a.add_argument('--min-groups', type=int, default=10000); a.add_argument('--limit-gib', type=float, default=22.6); a.add_argument('--copy-wait', type=float, default=150); a.add_argument('--ckpt-min', type=float, default=15); a.add_argument('--part-min', type=float, default=45); a.add_argument('--device', default='cuda')
a.add_argument('--warm', help='go on from a copied part.pt: with its optimizer if it has one, otherwise with a fresh one and 25 steps of new warm-up'); a.add_argument('--warm-groups', type=int, default=0); a.add_argument('--warm-keep', type=int, default=32640); a.add_argument('--warm-speed', type=float, default=4150, help='scoring tokens per second measured before')
a.add_argument('--test-rule', choices=['pass'], help='tests only: act as if the gate held'); a.add_argument('--test-speed', type=float, default=0, help='tests only: planned training tokens per second'); a.add_argument('--test-crash', type=int, default=0, help='tests only: stop with an error at this step, once'); a.add_argument('--test-dev', type=int, default=0, help='tests only: score every n-th dev and Phase 1 text'); a = a.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); T0 = time.time(); dev = torch.device(a.device); cu = dev.type == 'cuda'; left = lambda: (a.end - time.time()) / 60; sync = lambda: torch.cuda.synchronize() if cu else None
[(out / f).unlink(missing_ok=True) for f in ('DONE', 'result.json')]


def main():
    torch.manual_seed(a.seed); d = Packed(a.data, a.window); full = Packed(a.data, a.whole); p1 = Packed(a.p1, a.whole); y, ext, split = d.z['labels'].astype(np.int64), d.z['extent'].astype(np.float32), d.z['split']; L = np.diff(d.offsets); T = np.flatnonzero(split == 0); D = np.flatnonzero(split == 1); P = np.arange(len(p1.offsets) - 1)
    assert len(T) == 45600 and len(D) == 4800 and set(split.tolist()) == {0, 1}, 'training split T and dev only'; assert not set(d.z['group'][T].tolist()) & set(d.z['group'][D].tolist())
    if a.test_dev: D, P = D[::a.test_dev], P[::a.test_dev]
    net = Detector(a.base, 16, 32, dev, torch.bfloat16); par = net.trained(); nl = len(net.lm.layers); assert len(par) == nl * 14 + 4; net.train(); ck = out / 'ckpt.pt'; c = torch.load(ck, map_location='cpu', weights_only=False) if ck.exists() else None; fresh = 0
    if a.warm and not c:
        c = torch.load(a.warm, map_location='cpu', weights_only=False); assert set(c['par']) == set(par) and c['step'] > 0; g = np.random.default_rng(a.seed).permutation(np.unique(d.z['group'][T])); fresh = 0 if 'opt' in c else c['step']; c = dict(dict(groups=g[:a.warm_groups], keep=a.warm_keep, u=a.warm_speed), **c); c.update(start=time.time(), stop=time.time()); assert len(c['groups']) >= 1
    log(out, event='loaded', minutes_left=round(left(), 1), layers=nl, trainable=sum(p.numel() for p in par.values()), start_token=net.bos, resumed_at=c and c['step'], torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if cu else None); keep = [c['keep'] if c else nl * 3 // 4 * 1536]  # layer x token products whose activations fit

    def micro(s, i, n):
        x, last = collate(s, d.pad, d.eos, dev); set_gc(net, nl - min(nl, keep[0] // x.numel())); q, e = net(x, last)
        l1 = F.cross_entropy(q, torch.from_numpy(y[i]).to(dev), reduction='sum'); l2 = F.binary_cross_entropy_with_logits(e, torch.from_numpy(ext[i]).to(dev), reduction='sum'); ((l1 + l2) / n).backward(); return l1.detach(), l2.detach()

    def batches(texts, rng):
        """Texts in random order; inside blocks of 32 steps similar lengths go together (at most --micro-tokens with padding, or one text); steps of at least --texts texts."""
        o = rng.permutation(texts); s = [d.train_window(int(i), rng) for i in o]; q = []
        for k in range(0, len(o), a.texts * 32):
            cur = []
            for j in sorted(range(k, min(k + a.texts * 32, len(o))), key=lambda j: len(s[j])):
                if cur and (len(cur) + 1) * (len(s[j]) + 1) > a.micro_tokens: q.append(cur); cur = []
                cur.append(j)
            q.append(cur)
        st = [[]]; n = 0
        for b in rng.permutation(len(q)):
            st[-1].append(([s[j] for j in q[b]], o[q[b]])); n += len(q[b])
            if n >= a.texts: st.append([]); n = 0
        return [b for b in st if b]

    def update(opt, step):
        n = sum(len(i) for _, i in step); r = [micro(s, i, n) for s, i in step]; g = float(torch.nn.utils.clip_grad_norm_(par.values(), 1.0)); assert math.isfinite(g), 'non-finite gradient'; opt.step(); opt.zero_grad(set_to_none=True); return n, sum(float(u) for u, _ in r), sum(float(v) for _, v in r), g

    @torch.no_grad()
    def score(data, idx, keep_going=lambda: True):
        """Mean probability over the windows of one text (one window up to 3,068 tokens). Longest first."""
        net.eval(); w = sorted(((j, s) for j, k in enumerate(idx) for s in data.eval_windows(int(k), 4)), key=lambda t: -len(t[1])); p, n, k = np.zeros((len(idx), 3)), np.zeros(len(idx)), 0
        while k < len(w):
            assert keep_going(), 'no time left while scoring'; b = w[k:k + max(1, a.eval_tokens // (len(w[k][1]) + 1))]; x, last = collate([s for _, s in b], data.pad, data.eos, dev); q = torch.softmax(net(x, last)[0].float(), -1).cpu().numpy(); k += len(b)
            for (j, _), v in zip(b, q): p[j] += v; n[j] += 1
        net.train(); return (p / n[:, None]).astype(np.float32)

    need = lambda z, i: sum(sum(map(len, z.eval_windows(int(k), 4))) for k in i); u = c['u'] if c else 0
    if not c:
        # 1. Probe (lr 0, the weights stay as they are): memory with the longest windows, training speed, scoring speed
        t = time.time(); rng = np.random.default_rng(1); opt = torch.optim.AdamW(par.values(), lr=0., fused=cu); before = {n: p.detach().clone() for n, p in par.items()}; big = [i for i in T[:9000] if L[i] >= a.window][:4]
        for _ in range(7):
            try:
                if cu: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                for _ in range(2): update(opt, [([d.tokens(i)[:a.window] for i in b], np.array(b)) for b in (big[:2], big[2:])])
                gib = torch.cuda.max_memory_reserved() / 2**30 if cu else 0
            except torch.OutOfMemoryError: gib = 99; opt.zero_grad(set_to_none=True)
            log(out, event='probe memory', layer_tokens=keep[0], gib=round(gib, 2))
            if gib <= a.limit_gib: break
            keep[0] = int(keep[0] * .85)
        else: raise RuntimeError('memory does not fit')
        st = batches(rng.permutation(T)[:176], rng); sync(); t1 = time.time(); [update(opt, s) for s in st]; sync(); v = sum(len(w) + 1 for s in st for m, _ in s for w in m) / (time.time() - t1); r = rng.permutation(D)[:32]; score(full, r[:4]); sync(); t1 = time.time(); score(full, r); sync(); u = need(full, r) / (time.time() - t1)
        assert all(torch.equal(before[n], p) for n, p in par.items()), 'the probe changed the weights'; del opt, before; v = a.test_speed or v
        # 2. Plan
        after = 1.08 * (need(full, D) + need(p1, P)) / u / 60; minutes = left() - after - a.reserve_min - a.copy_wait / 60; g = np.unique(d.z['group'][T]); g = np.random.default_rng(a.seed).permutation(g); tk = np.bincount(np.searchsorted(np.sort(g), d.z['group'][T]), np.minimum(L[T], a.window) + 1)[np.searchsorted(np.sort(g), g)]; cost = np.cumsum(tk); n = int(np.searchsorted(cost, .97 * v * 60 * max(0, minutes), side='right'))
        log(out, event='plan', probe_minutes=round((time.time() - t) / 60, 1), minutes_left=round(left(), 1), train_tokens_per_s=round(v), score_tokens_per_s=round(u), scoring_minutes=round(after, 1), train_minutes=round(minutes, 1), groups=n, of=len(g), tokens=int(cost[n - 1]) if n else 0)
        if n < a.min_groups: return dict(verdict='ABORT: fewer than the minimum of training groups fit')
        c = dict(step=0, groups=g[:n], start=time.time(), stop=time.time() + minutes * 60, keep=keep[0], u=u)
    # 3. Training: one pass, warm-up 5%, cosine to zero over the steps or over the planned time, whichever is further
    tr = T[np.isin(d.z['group'][T], c['groups'])]; assert len(tr) == 3 * len(c['groups']) and (np.bincount(y[tr]) == len(c['groups'])).all(); st = batches(tr, np.random.default_rng(a.seed + 1)); N = len(st); warm = max(1, int(.05 * N)); opt = torch.optim.AdamW(par.values(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01, fused=cu); step = c['step']; stop = min(c['stop'] if not step else time.time() + (left() - 1.08 * (need(full, D) + need(p1, P)) / u / 60 - a.reserve_min - a.copy_wait / 60) * 60, a.end)
    if step:
        with torch.no_grad(): [p.copy_(c['par'][n]) for n, p in par.items()]
        if 'opt' in c: opt.load_state_dict(c['opt'])
    if cu: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    cpu = lambda: {n: p.detach().cpu() for n, p in par.items()}
    def put(x, f): torch.save(x, out / 'tmp.pt'); (out / 'tmp.pt').replace(out / f)
    log(out, event='start', step=step, steps=N, fresh_optimizer=bool(fresh), texts=len(tr), args=vars(a), training_ends_by=time.strftime('%H:%M:%S', time.gmtime(stop)) + ' UTC'); t1 = last = lastp = time.time(); tot = [0, 0., 0.]; tok = 0; s0 = step; rest = sum(len(w) + 1 for b in st[step:] for m, _ in b for w in m)
    while step < N and time.time() < stop:
        if a.test_crash == step and step and not (out / 'CRASHED').exists(): (out / 'CRASHED').touch(); raise RuntimeError('test crash')
        q = max((step - warm) / max(1, N - warm), (time.time() - c['start']) / max(1, stop - c['start']) * 1.05 - .05, 0)
        for g in opt.param_groups: g['lr'] = a.lr * min((step + 1) / warm, .5 * (1 + math.cos(math.pi * min(1, q)))) * (min(1, (step - fresh + 1) / 25) if fresh else 1)
        n, l1, l2, gn = update(opt, st[step]); tot[0] += n; tot[1] += l1; tot[2] += l2; tok += sum(len(w) + 1 for m, _ in st[step] for w in m); step += 1
        if step % 25 == 0 or step in (1, N): w = tok / (time.time() - t1); log(out, event='train', step=step, total=N, ce=round(tot[1] / tot[0], 4), extent=round(tot[2] / tot[0], 4), grad_norm=round(gn, 2), lr=round(opt.param_groups[0]['lr'], 7), tokens_per_s=round(w), eta_min=round((rest - tok) / w / 60, 1), minutes_to_stop=round((stop - time.time()) / 60, 1), gib=round(torch.cuda.max_memory_reserved() / 2**30, 1) if cu else None); tot = [0, 0., 0.]
        if time.time() - last > a.ckpt_min * 60: put(dict(c, step=step, par=cpu(), opt=opt.state_dict()), 'ckpt.pt'); last = time.time()
        if time.time() - lastp > a.part_min * 60: put(dict(c, step=step, par=cpu(), opt=opt.state_dict()), 'part.pt'); (out / 'PART').write_text(str(step)); lastp = time.time()
    if step < N: log(out, event='training ended by the clock', step=step, total=N)
    put(dict(c, step=step, par=cpu(), opt=opt.state_dict()), 'ckpt.pt'); put(cpu(), 'lora.pt'); np.save(out / 'train_groups.npy', c['groups']); del opt; log(out, event='saved', steps=step, minutes_left=round(left(), 1)); (out / 'SAVED').touch(); torch.cuda.empty_cache() if cu else None; w = time.time()
    while not (out / 'COPIED').exists() and time.time() - w < a.copy_wait: time.sleep(1)
    log(out, event='copy marker', copied=(out / 'COPIED').exists(), waited_s=round(time.time() - w))
    # 4. Dev, texts read whole, then the gate; 5. Phase 1 only after the gate
    res = dict(steps=step, planned=N, texts=len(tr)); t1 = time.time(); p = score(full, D, lambda: left() > 1); np.savez(out / 'probs_dev.npz', idx=d.z['orig'][D], probs=p); r = rule(dict(zip(d.z['orig'][D].tolist(), p)), a.data, a.members); res['dev'] = r; log(out, event='dev', minutes=round((time.time() - t1) / 60, 1), minutes_left=round(left(), 1), **r)
    if r['verdict'] == 'HARM' and not a.test_rule: return res | dict(verdict='HARM')
    res['verdict'] = r['verdict']
    if need(p1, P) / u / 60 * 1.05 + 2 > left(): return res | dict(phase1='no time')
    p = score(p1, P, lambda: left() > 1); np.savez(out / 'probs_p1.npz', probs=p, members=p[None], record_id=p1.z['record_id'][P]); return res | dict(phase1='scored', minutes_left=round(left(), 1))


try: r = main()
except BaseException as e: traceback.print_exc(); r = dict(verdict='FAILED', error=repr(e)[:500])
r['minutes'] = round((time.time() - T0) / 60, 1); (out / 'result.json').write_text(json.dumps(r, indent=1)); log(out, event='finished', **r); (out / 'DONE').touch(); sys.exit(r['verdict'].startswith(('FAILED', 'ABORT')))
