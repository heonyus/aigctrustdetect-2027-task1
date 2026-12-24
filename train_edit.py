"""Made from train_dd.py, with a second word head: new words inside polished texts, removed words inside human texts.
Third model W on two T4 cards, second session and scoring: the recipe of train_second.py with word heads, 4-bit base weights, fp16 with loss scaling, one copy of the model per card, gradients summed over the cards.
  python train_edit.py --end <epoch seconds> --out <folder> --base <model> --data w_data.npz --words w_labels.npz --p1 w_p1.npz --ranks 2 --four-bit [--resume <ckpt.pt>] [--probe-only]
The steps are the same for any number of cards: the micro-batches of a step are shared out by size. The clock of card 0 decides. Dev and Phase 1 are both scored; no labels of Phase 1 exist, and a rule on dev, fixed before, decides whether the Phase 1 scores are used.
Run again with the same --out (or --resume) it goes on from the last checkpoint."""
import argparse, gc, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, torch.distributed as dist
from train import Packed, log, macro_f1
from train_llm import collate, set_gc
from word_model import word_loss
from edit_model import EditDetector as WordDetector, PackedE as PackedW


def args():
    a = argparse.ArgumentParser(); a.add_argument('--end', type=float, required=True); a.add_argument('--out', required=True); a.add_argument('--base', required=True); a.add_argument('--data', default='w_data.npz'); a.add_argument('--words', default='w_labels.npz'); a.add_argument('--p1', default='w_p1.npz'); a.add_argument('--resume'); a.add_argument('--edits', default='w_edits.npz'); a.add_argument('--edit-weight', type=float, default=1.); a.add_argument('--edit-lr', type=float, default=10., help='rate of the second word head as a multiple of the common rate'); a.add_argument('--class-weight', type=float, default=1.); a.add_argument('--also', type=int, default=0, help='pairs with an edit share under .4 from the last groups of the random order, which no training step has seen; only their raw scores are stored'); a.add_argument('--rows', help='npz with the arrays dev and p1: positions of the texts to score, instead of all')
    a.add_argument('--ranks', type=int, default=1); a.add_argument('--four-bit', action='store_true'); a.add_argument('--device', default='cuda'); a.add_argument('--dtype', choices=['auto', 'bf16', 'fp16'], default='auto'); a.add_argument('--word-weight', type=float, default=1.); a.add_argument('--port', default='29517')
    a.add_argument('--reserve-min', type=float, default=8); a.add_argument('--lr', type=float, default=1e-4); a.add_argument('--texts', type=int, default=16); a.add_argument('--micro-tokens', type=int, default=1536); a.add_argument('--window', type=int, default=767); a.add_argument('--whole', type=int, default=3068); a.add_argument('--eval-tokens', type=int, default=6144); a.add_argument('--seed', type=int, default=2027)
    a.add_argument('--min-groups', type=int, default=10000); a.add_argument('--limit-gib', type=float, default=13.6); a.add_argument('--ckpt-min', type=float, default=20); a.add_argument('--probe-only', action='store_true'); a.add_argument('--init', help='start from these trained parts (lora.pt of an earlier model); parts it does not have stay as they are'); a.add_argument('--texts-file', help='npy with the rows of --data to train on, instead of split T'); a.add_argument('--dev-only', action='store_true'); a.add_argument('--score', help='only score --p1 with these trained parts (lora.pt)'); a.add_argument('--part', action='store_true', help='first of several sessions: all groups, the rate follows the steps, stops with a checkpoint at the end of the time, scores nothing'); a.add_argument('--test-stop', type=int, default=0); a.add_argument('--total-min', type=float, default=0, help='with --part: minutes of all sessions together, scoring included; decides the number of groups')
    a.add_argument('--test-speed', type=float, default=0); a.add_argument('--test-crash', type=int, default=0); a.add_argument('--test-dev', type=int, default=0); a.add_argument('--test-groups', type=int, default=0); return a.parse_args()


@torch.no_grad()
def score_all(net, data, idx, tokens, R, rank, dev, total, keep=None):
    """Mean probability over the windows of one text (one window up to 3,068 tokens), longest first, the batches shared out between the cards.
    keep: beginning of a file name; every card then also stores the raw scores of its windows (classes, edit share, one score per token), which the model computes anyway. They change nothing in the result."""
    raw = []; net.eval(); w = sorted(((j, s) for j, k in enumerate(idx) for s in data.eval_windows(int(k), 4)), key=lambda t: -len(t[1])); p, k, b = torch.zeros((len(idx), 4), dtype=torch.float64), 0, 0
    while k < len(w):
        q = w[k:k + max(1, tokens // (len(w[k][1]) + 1))]; k += len(q); b += 1
        if (b - 1) % R != rank: continue
        x, last = collate([s for _, s in q], data.pad, data.eos, dev); c, e, h, g = net(x, last, words=True); v = torch.softmax(c.float(), -1).cpu().double()
        if keep: h = h.float().cpu().numpy().astype(np.float16); g = g.float().cpu().numpy().astype(np.float16); raw += [(j, len(s), *c[i].float().tolist(), float(e[i]), h[i, :len(s)], g[i, :len(s)]) for i, (j, s) in enumerate(q)]
        for (j, _), u in zip(q, v): p[j, :3] += u; p[j, 3] += 1
    if keep:
        try: np.savez(f'{keep}_raw{rank}.npz', text=np.array([r[0] for r in raw], np.int32), tokens=np.array([r[1] for r in raw], np.int32), scores=np.array([r[2:6] for r in raw], np.float32), words=np.concatenate([r[6] for r in raw]) if raw else np.zeros(0, np.float16), edits=np.concatenate([r[7] for r in raw]) if raw else np.zeros((0, 2), np.float16))
        except Exception as x: print('raw scores not stored:', type(x).__name__, flush=True)
    p = total(p.to(dev)).cpu().numpy(); assert np.isfinite(p).all() and (p[:, 3] > 0).all(); return (p[:, :3] / p[:, 3:]).astype(np.float32)


def score_only(a, rank, dev, total, say, left):
    p1 = Packed(a.p1, a.whole); half = a.dtype == 'fp16' or a.dtype == 'auto' and a.device == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False); net = WordDetector(a.base, 16, 32, dev, torch.float16 if half else torch.bfloat16, a.four_bit); par = net.trained(); c = torch.load(a.score, map_location='cpu'); c.update(torch.load(Path(a.score).with_name('edit.pt'), map_location='cpu')); assert set(c) == set(par), 'the weights do not belong to this model'
    with torch.no_grad(): [p.copy_(c[n]) for n, p in par.items()]
    say(event='loaded', minutes_left=round(left(), 1)); p = score_all(net, p1, np.arange(len(p1.offsets) - 1), a.eval_tokens, a.ranks, rank, dev, total, Path(a.out) / 'p1')
    if rank == 0: np.savez(Path(a.out) / 'probs_p1.npz', probs=p, members=p[None], record_id=p1.z['record_id'])
    say(event='scored', texts=len(p), minutes_left=round(left(), 1)); return dict(verdict='SCORED', texts=len(p))


def work(rank, a):
    R, boss, out = a.ranks, rank == 0, Path(a.out); cu = a.device == 'cuda'; dev = torch.device(f'cuda:{rank}' if cu else 'cpu'); left = lambda: (a.end - time.time()) / 60; T0 = time.time()
    if cu: torch.cuda.set_device(dev)
    if R > 1: os.environ.update(MASTER_ADDR='127.0.0.1', MASTER_PORT=a.port); dist.init_process_group('nccl' if cu else 'gloo', rank=rank, world_size=R)
    say = lambda **k: log(out, **k) if boss else None; sync = lambda: torch.cuda.synchronize() if cu else None
    def total(t, op=dist.ReduceOp.SUM):
        if R > 1: dist.all_reduce(t, op=op)
        return t
    def number(x, op=None): return float(total(torch.tensor([float(x)], device=dev, dtype=torch.float64), op or dist.ReduceOp.SUM)[0]) if R > 1 else float(x)
    def tell(x):  # card 0 tells the others
        if R == 1: return x
        o = [x]; dist.broadcast_object_list(o, 0, device=dev if cu else None); return o[0]
    now = lambda: number(time.time() if boss else 0)
    if a.score: return score_only(a, rank, dev, total, say, left)
    torch.manual_seed(a.seed); d = PackedW(a.data, a.window, a.words, a.edits); full = Packed(a.data, a.whole); p1 = Packed(a.p1, a.whole); y, ext, split = d.z['labels'].astype(np.int64), d.z['extent'].astype(np.float32), d.z['split']; L = np.diff(d.offsets); T = np.flatnonzero(split == 0); D = np.flatnonzero(split == 1); P = np.arange(len(p1.offsets) - 1)
    assert len(T) == 45600 and len(D) == 4800 and set(split.tolist()) in ({0, 1, 3}, {0, 1}), 'training split T, dev and, for X, texts made from T only'; assert not set(d.z['group'][split != 1].tolist()) & set(d.z['group'][D].tolist()); rows = np.load(a.texts_file) if a.texts_file else None; assert rows is None or not (split[rows] == 1).any()
    if a.test_dev: D, P = D[::a.test_dev], P[::a.test_dev]
    if a.rows: q = np.load(a.rows); D, P = D[q['dev']], P[q['p1']]
    if a.also: o = np.random.default_rng(2027).permutation(np.unique(d.z['group'][T])); g = d.z['group']; lp = T[(y[T] == 2) & (ext[T] < .4)]; o = np.array([k for k in o[13706:] if k in set(g[lp].tolist())])[-a.also:]; A = T[np.isin(g[T], o) & (y[T] != 1)]; assert len(A) == 2 * a.also  # S never saw these groups either
    else: A = T[:0]
    half = a.dtype == 'fp16' or a.dtype == 'auto' and cu and not torch.cuda.is_bf16_supported(including_emulation=False); net = WordDetector(a.base, 16, 32, dev, torch.float16 if half else torch.bfloat16, a.four_bit); par = net.trained(); names = list(par); nl = len(net.lm.layers); assert len(par) == 2 * net.n_lora + 11; net.train(); ck = Path(a.resume) if a.resume else out / 'ckpt.pt'; c = torch.load(ck, map_location='cpu', weights_only=False) if ck.exists() else None
    if a.init:
        q = torch.load(a.init, map_location='cpu'); assert set(q) <= set(par) and not [k for k in par if k not in q and not k.startswith(('word', 'wnorm', 'feat', 'edit'))], 'the start weights belong to another model'
        with torch.no_grad(): [par[k].copy_(v) for k, v in q.items()]
    for p in par.values(): dist.broadcast(p.data, 0) if R > 1 else None
    still = set() if a.word_weight else {q for q in par if q.startswith(('word', 'wnorm', 'feat'))}  # without a word loss the word parts stay out of it (feat is zero, so they change no score)
    size = sum(p.numel() for p in par.values()); flat = torch.zeros(size, device=dev); st8 = dict(keep=c['keep'] if c else nl // 2 * 1536, scale=c['scale'] if c else 1024. if half else 1., good=0, skipped=0)
    say(event='loaded', minutes=round((time.time() - T0) / 60, 1), minutes_left=round(left(), 1), layers=nl, lora=net.n_lora, trainable=size, start_token=net.bos, dtype='fp16' if half else 'bf16', four_bit=a.four_bit, attention=net.kernel, cards=R, resumed_at=c and c['step'], torch=torch.__version__, gpu=torch.cuda.get_device_name(dev) if cu else None, gib=round(torch.cuda.memory_allocated() / 2**30, 2) if cu else None)

    def micro(s, i, n):
        s, w, v = zip(*s); x, last = collate(s, d.pad, d.eos, dev); set_gc(net, nl - min(nl, st8['keep'] // x.numel())); q, e, h, g = net(x, last, words=True); l3 = word_loss(h, w); l4 = word_loss(g[torch.arange(len(x), device=dev), :, torch.from_numpy((y[i] == 0).astype(np.int64)).to(dev)], v)  # human texts teach the second number, polished texts the first
        l1 = F.cross_entropy(q, torch.from_numpy(y[i]).to(dev), reduction='sum'); l2 = F.binary_cross_entropy_with_logits(e, torch.from_numpy(ext[i]).to(dev), reduction='sum'); ((a.class_weight * (l1 + l2) + a.word_weight * l3 + a.edit_weight * l4) / n * st8['scale']).backward(); return torch.stack([l1, l2, l3, l4]).detach().double()

    def batches(texts, rng):
        """As in train_second.py: random order, inside blocks of 32 steps similar lengths together, steps of at least --texts texts."""
        o = rng.permutation(texts); s = [d.train_window(int(i), rng) for i in o]; q = []
        for k in range(0, len(o), a.texts * 32):
            cur = []
            for j in sorted(range(k, min(k + a.texts * 32, len(o))), key=lambda j: len(s[j][0])):
                if cur and (len(cur) + 1) * (len(s[j][0]) + 1) > a.micro_tokens: q.append(cur); cur = []
                cur.append(j)
            q.append(cur)
        st = [[]]; n = 0
        for b in rng.permutation(len(q)):
            st[-1].append(([s[j] for j in q[b]], o[q[b]])); n += len(q[b])
            if n >= a.texts: st.append([]); n = 0
        return [b for b in st if b]

    def share(step):
        """The micro-batches of this card: the largest first, each to the card with the least work so far."""
        load, mine = [0] * R, []
        for b in sorted(step, key=lambda b: -len(b[0]) * max(len(s[0]) for s in b[0])): k = load.index(min(load)); load[k] += len(b[0]) * (max(len(s[0]) for s in b[0]) + 1); mine += [b] if k == rank else []
        return mine

    def update(opt, step):
        n = sum(len(i) for _, i in step); t = torch.zeros(4, device=dev, dtype=torch.float64)
        for s, i in share(step): t += micro(s, i, n)
        k = 0; flat.zero_()
        for q, p in par.items():
            if p.grad is not None and q not in still: flat[k:k + p.numel()] = p.grad.reshape(-1)
            k += p.numel()
        total(flat); total(t); flat.div_(st8['scale']); g = float(flat.norm())
        if not math.isfinite(g):
            assert half and st8['scale'] > 1e-3, 'non-finite gradient'; st8.update(scale=st8['scale'] / 2, good=0, skipped=st8['skipped'] + 1); opt.zero_grad(set_to_none=True); return [n, *t.tolist()], g
        flat.mul_(min(1., 1. / (g + 1e-6))); k = 0
        for p in par.values(): p.grad = flat[k:k + p.numel()].reshape(p.shape).clone(); k += p.numel()
        opt.step(); opt.zero_grad(set_to_none=True); st8['good'] += 1
        if half and st8['good'] >= 200: st8.update(scale=min(65536., st8['scale'] * 2), good=0)
        return [n, *t.tolist()], g

    def score(data, idx, keep=None): p = score_all(net, data, idx, a.eval_tokens, R, rank, dev, total, keep and out / keep); net.train(); return p

    need = lambda z, i: sum(sum(map(len, z.eval_windows(int(k), 4))) for k in i); u = c['u'] if c else 0; ntok = lambda st: sum(len(w[0]) + 1 for b in st for m, _ in b for w in m); peak = lambda: torch.cuda.max_memory_reserved() / 2**30 if cu else 0
    if not c:
        # 1. Probe (lr 0, the weights stay as they are): memory with the longest windows on every card, training speed, scoring speed
        t = time.time(); rng = np.random.default_rng(1); opt = torch.optim.AdamW(par.values(), lr=0., fused=cu); before = {n: p.detach().clone() for n, p in par.items()}; big = [i for i in T[:9000] if L[i] >= a.window][:2]
        def need_gib(keep):
            """Memory of two rounds with the longest windows; raises if it does not fit. After a failed backward pass the memory is not given back, so the search below goes from small to large."""
            st8['keep'] = keep
            if cu: gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            for _ in range(2): micro([(d.tokens(i)[:a.window], d.word_labels(i)[:a.window], d.edit_labels(i)[:a.window]) for i in big], np.array(big), 4)
            opt.zero_grad(set_to_none=True); g = number(peak(), dist.ReduceOp.MAX); say(event='probe memory', layer_tokens=keep, gib=round(g, 2)); return g
        one = 1536; lo, hi = need_gib(0), need_gib(5 * one); slope = max((hi - lo) / 5, .01); k = int(max(0, min(nl, (a.limit_gib - .6 - lo) / slope))); st8['keep'] = k * one
        while cu and k > 5 and need_gib(k * one) > a.limit_gib: k = int(k * .85)
        st8['keep'] = k * one
        st = batches(rng.permutation(T)[:176], rng); sync(); t1 = now(); r = [update(opt, s) for s in st]; sync(); v = ntok(st) / (now() - t1); i = rng.permutation(D)[:48]; score(full, i[:4]); t1 = now(); ps = score(full, i); u = need(full, i) / (now() - t1)
        assert all(torch.equal(before[n], p) for n, p in par.items()), 'the probe changed the weights'; del opt, before; say(event='probe', train_tokens_per_s=round(v), score_tokens_per_s=round(u), right_at_start=round(float((ps.argmax(1) == y[i]).mean()), 3), loss=[round(sum(q[0][k] for q in r) / sum(q[0][0] for q in r), 4) for k in (1, 2, 3, 4)], grad_norm=[round(q[1], 2) for q in r][:6], skipped=st8['skipped'], scale=st8['scale'], gib=round(number(peak(), dist.ReduceOp.MAX), 2)); v = a.test_speed or v
        # 2. Plan
        after = 1.08 * (need(full, D) + need(p1, P) + need(full, A)) / u / 60; minutes = left() - (0 if a.part else after) - a.reserve_min; total_min = a.total_min - after - a.reserve_min - 45 if a.part and a.total_min else minutes; g = np.unique(d.z['group'][T]); g = np.random.default_rng(a.seed).permutation(g); tk = np.bincount(np.searchsorted(np.sort(g), d.z['group'][T]), np.minimum(L[T], a.window) + 1)[np.searchsorted(np.sort(g), g)]; cost = np.cumsum(tk); n = int(np.searchsorted(cost, .97 * v * 60 * max(0, total_min), side='right'))
        if rows is not None: cost = np.cumsum(np.minimum(L[rows], a.window) + 1); g = rows; a.min_groups = min(a.min_groups, 4500); n = int(np.searchsorted(cost, .97 * v * 60 * max(0, minutes), side='right'))
        n = a.test_groups or (len(g) if a.part and not a.total_min else n); plan = tell(dict(n=n, minutes=minutes, start=time.time(), u=u)); n = plan['n']; say(event='plan', probe_minutes=round((time.time() - t) / 60, 1), minutes_left=round(left(), 1), scoring_minutes=round(after, 1), train_minutes=round(minutes, 1), groups=n, of=len(g), tokens=int(cost[n - 1]) if n else 0, all_tokens=int(cost[-1]), hours_for_all=round(cost[-1] / v / 3600 + (after + a.reserve_min) / 60, 2))
        if a.probe_only: return dict(verdict='PROBE')
        if n < a.min_groups and not a.test_groups: return dict(verdict='ABORT: fewer than the minimum of training groups fit')
        c = dict(step=0, groups=g[:n], start=plan['start'], stop=plan['start'] + plan['minutes'] * 60, u=plan['u'])
    # 3. Training: one pass, warm-up 5%, cosine to zero over the steps or over the planned time, whichever is further
    u = c['u']; tr = np.asarray(c['groups']) if rows is not None else T[np.isin(d.z['group'][T], c['groups'])]; assert rows is not None or len(tr) == 3 * len(c['groups']) and (np.bincount(y[tr]) == len(c['groups'])).all(); st = batches(tr, np.random.default_rng(a.seed + 1)); N = len(st); warm = max(1, int(.05 * N)); old = [p for q, p in par.items() if not q.startswith('edit')]; new = [p for q, p in par.items() if q.startswith('edit')]; assert len(new) == 2 and [id(p) for p in par.values()] == [id(p) for p in old + new]; opt = torch.optim.AdamW([dict(params=old, factor=1.)], lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01, fused=cu); step = c['step']; stop = tell(min(c['stop'] if not step else time.time() + (left() - (0 if a.part else 1.08 * (need(full, D) + need(p1, P) + need(full, A)) / u / 60) - a.reserve_min) * 60, a.end))
    if step:
        first = 'edit.weight' not in c['par']; assert set(par) - set(c['par']) == ({'edit.weight', 'edit.bias'} if first else set())
        with torch.no_grad(): [p.copy_(c['par'][n]) for n, p in par.items() if n in c['par']]
        if first: opt.load_state_dict(c['opt']); opt.param_groups[0]['factor'] = 1.; opt.add_param_group(dict(params=new, factor=a.edit_lr))
        else: opt.add_param_group(dict(params=new, factor=a.edit_lr)); opt.load_state_dict(c['opt'])
        say(event='resumed', step=step, second_head='new' if first else 'from the checkpoint', groups=[len(g['params']) for g in opt.param_groups])
    else: opt.add_param_group(dict(params=new, factor=a.edit_lr))
    if cu: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    cpu = lambda: {n: p.detach().cpu() for n, p in par.items()}
    def put(x, f): torch.save(x, out / 'tmp.pt'); (out / 'tmp.pt').replace(out / f)
    def save():
        s = sum(float(p.detach().double().sum()) for p in par.values()); assert number(s, dist.ReduceOp.MAX) == number(s, dist.ReduceOp.MIN), 'the cards have different weights'
        if boss: put(dict(c, step=step, par=cpu(), opt=opt.state_dict(), keep=st8['keep'], scale=st8['scale']), 'ckpt.pt')
    say(event='start', step=step, steps=N, texts=len(tr), args=vars(a), training_ends_by=time.strftime('%H:%M:%S', time.gmtime(stop)) + ' UTC'); t1 = last = now(); tot = np.zeros(5); tok = 0; rest = ntok(st[step:]); t = t1
    while step < N and t < stop:
        if a.test_crash == step and step and not (out / f'CRASHED{rank}').exists(): (out / f'CRASHED{rank}').touch(); raise RuntimeError('test crash')
        if a.test_stop and step == a.test_stop: break
        q = max((step - warm) / max(1, N - warm), 0 if a.part else (t - c['start']) / max(1, stop - c['start']) * 1.05 - .05, 0)
        for g in opt.param_groups: g['lr'] = g['factor'] * a.lr * min((step + 1) / warm, .5 * (1 + math.cos(math.pi * min(1, q))))
        r, gn = update(opt, st[step]); tot += r; tok += ntok(st[step:step + 1]); step += 1; t = now()
        if step % 25 == 0 or step in (1, N): w = tok / (t - t1); say(event='train', step=step, total=N, ce=round(tot[1] / tot[0], 4), extent=round(tot[2] / tot[0], 4), words=round(tot[3] / tot[0], 4), edits=round(tot[4] / tot[0], 4), grad_norm=round(gn, 2), lr=round(opt.param_groups[0]['lr'], 7), tokens_per_s=round(w), eta_min=round((rest - tok) / w / 60, 1), minutes_to_stop=round((stop - t) / 60, 1), scale=st8['scale'], skipped=st8['skipped'], gib=round(peak(), 1)); tot[:] = 0
        if t - last > a.ckpt_min * 60: save(); last = t
    if step < N: say(event='training ended by the clock', step=step, total=N)
    if a.part and step < N: save(); say(event='session over', step=step, total=N, minutes_left=round(left(), 1)); return dict(verdict='PAUSED', steps=step, planned=N)
    save(); boss and (put({n: p for n, p in cpu().items() if not n.startswith('edit')}, 'lora.pt'), put({n: p for n, p in cpu().items() if n.startswith('edit')}, 'edit.pt'), np.save(out / 'train_groups.npy', c['groups'])); say(event='saved', steps=step, minutes_left=round(left(), 1)); del opt; torch.cuda.empty_cache() if cu else None
    # 4. Dev and Phase 1, texts read whole
    p = score(full, D, 'dev'); boss and np.savez(out / 'probs_dev.npz', idx=d.z['orig'][D], probs=p); res = dict(verdict='DONE', steps=step, planned=N, texts=len(tr), dev_f1=round(float(macro_f1(y[D], p.argmax(1))), 4), dev_errors=int((p.argmax(1) != y[D]).sum())); say(event='dev', minutes_left=round(left(), 1), **res)
    p = score(p1, P, 'p1'); boss and np.savez(out / 'probs_p1.npz', probs=p, members=p[None], record_id=p1.z['record_id'][P]); say(event='phase1', minutes_left=round(left(), 1))
    if len(A):
        try: score(full, A, 'also'); boss and np.savez(out / 'also_rows.npz', idx=d.z['orig'][A], group=d.z['group'][A]); say(event='also', texts=len(A), minutes_left=round(left(), 1))
        except Exception as x: print('additional texts not scored:', repr(x)[:300], flush=True)
    return res


def run(rank, a):
    r = work(rank, a)
    if rank == 0: (Path(a.out) / 'result.json').write_text(json.dumps(r, indent=1))
    if a.ranks > 1: dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    a = args(); o = Path(a.out); o.mkdir(parents=True, exist_ok=True); [(o / f).unlink(missing_ok=True) for f in ('DONE', 'result.json')]; t = time.time()
    try: torch.multiprocessing.spawn(run, (a,), nprocs=a.ranks) if a.ranks > 1 else run(0, a)
    except BaseException as e: traceback.print_exc(); (o / 'result.json').write_text(json.dumps(dict(verdict='FAILED', error=repr(e)[-900:])))
    r = json.loads((o / 'result.json').read_text()); log(o, event='finished', **r, total_minutes=round((time.time() - t) / 60, 1)); (o / 'DONE').touch(); sys.exit(r['verdict'].startswith(('FAILED', 'ABORT')))
