"""LoRA fine-tuning of a decoder LLM: 3-way head plus an edit-extent head. One text in, one label out.

  fold: python train_llm.py --mode fold --data train_q.npz --out run_e3 --drop-langs pt,ar --drop-topic
  full: python train_llm.py --mode full --data train_q.npz --p1 p1_q.npz --out run_q
  pred: python train_llm.py --mode pred --data train_q.npz --split 2 --out run_e3 --tag holdout   (or --p1 file)
Extent target: 0 human, 1 generated, character n-gram distance to its own source for polished (training labels only).
Right padding with causal attention: padding cannot reach the text, so no mask is passed. Base weights stay frozen.
"""
import argparse, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train import Packed, log, macro_f1

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        d = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=d))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=d))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A.to(x.dtype)), self.B.to(x.dtype)) * self.scale


class Detector(nn.Module):
    def __init__(self, name, r, alpha, device, dtype=torch.bfloat16):
        super().__init__()
        from transformers import AutoModel
        lm, self.bos = AutoModel.from_pretrained(name, dtype=dtype, attn_implementation='sdpa'), None
        if lm.config.model_type == 'mistral3':  # Ministral 3: only the text part; Mistral models expect their start token
            lm, self.bos = lm.language_model, 1
        self.lm = lm.to(device)
        self.lm.requires_grad_(False)
        self.lm.config.use_cache = False
        for m in list(self.lm.modules()):
            for n, c in list(m.named_children()):
                if n in TARGETS and isinstance(c, nn.Linear):
                    setattr(m, n, LoRA(c, r, alpha))
        h = self.lm.config.hidden_size
        self.norm, self.head = nn.LayerNorm(h, device=device), nn.Linear(h, 4, device=device)
        nn.init.normal_(self.head.weight, std=0.01); nn.init.zeros_(self.head.bias)

    def forward(self, x, last):
        if self.bos is not None:
            x, last = torch.cat([torch.full_like(x[:, :1], self.bos), x], 1), last + 1
        s = self.lm(input_ids=x, use_cache=False).last_hidden_state
        o = self.head(self.norm(s[torch.arange(len(x), device=x.device), last].float()))
        return o[:, :3], o[:, 3]

    def trained(self):
        return {n: p for n, p in self.named_parameters() if p.requires_grad}


def set_gc(model, n):
    """Recompute activations in the first n decoder layers (n < 0: in all). Changes memory and speed, not the gradients."""
    model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
    for k, l in enumerate(model.lm.layers):
        l.gradient_checkpointing = n < 0 or k < n


def collate(seqs, pad, eos, device):
    L = max(map(len, seqs)) + 1
    x = np.full((len(seqs), L), pad, np.int64)
    for j, s in enumerate(seqs):
        x[j, :len(s)], x[j, len(s)] = s, eos
    return torch.from_numpy(x).to(device), torch.tensor([len(s) for s in seqs], device=device)


@torch.no_grad()
def predict(model, data, idx, device, bs, kmax):
    """Mean probability over up to kmax windows of one text; also the mean extent."""
    model.eval()
    w = [(j, s) for j, i in enumerate(idx) for s in data.eval_windows(int(i), kmax)]
    w.sort(key=lambda t: len(t[1]))
    p, n = np.zeros((len(idx), 4)), np.zeros(len(idx))
    for k in range(0, len(w), bs):
        x, last = collate([s for _, s in w[k:k + bs]], data.pad, data.eos, device)
        c, e = model(x, last)
        for (j, _), a in zip(w[k:k + bs], torch.cat([F.softmax(c.float(), -1), torch.sigmoid(e.float())[:, None]], 1).cpu().numpy()):
            p[j] += a; n[j] += 1
    model.train()
    p = (p / n[:, None]).astype(np.float32)
    return p[:, :3], p[:, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['fold', 'full', 'pred'], required=True)
    ap.add_argument('--data', required=True); ap.add_argument('--p1'); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen3-4B-Base')
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--alpha', type=int, default=32)
    ap.add_argument('--micro', type=int, default=16); ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--window', type=int, default=511); ap.add_argument('--kmax', type=int, default=4); ap.add_argument('--eval-bs', type=int, default=32)
    ap.add_argument('--extent-weight', type=float, default=1.0); ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('--drop-langs', default=''); ap.add_argument('--drop-topic', action='store_true')
    ap.add_argument('--ckpt-min', type=float, default=10); ap.add_argument('--no-gc', action='store_true')
    ap.add_argument('--gc-layers', type=int, default=-1, help='recompute activations in the first N layers only (-1: all, unless --no-gc)')
    ap.add_argument('--split', type=int, default=1); ap.add_argument('--tag', default='')
    ap.add_argument('--limit-train', type=int, default=0); ap.add_argument('--limit-eval', type=int, default=0); ap.add_argument('--device', default='cuda')
    ap.add_argument('--dtype', choices=['auto', 'bf16', 'fp16'], default='auto', help='auto: bf16 where the GPU has it, else fp16 with loss scaling (T4)')
    ap.add_argument('--stop-file'); ap.add_argument('--max-minutes', type=float, default=1e9)  # both save a checkpoint first; exit 75 / 76
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); dev = torch.device(a.device); torch.manual_seed(a.seed)
    data = Packed(a.data, a.window)
    kind = a.dtype if a.dtype != 'auto' else 'fp16' if dev.type == 'cuda' and not torch.cuda.is_bf16_supported(including_emulation=False) else 'bf16'
    model = Detector(a.model, a.rank, a.alpha, dev, torch.float16 if kind == 'fp16' else torch.bfloat16)
    scaler = torch.amp.GradScaler(dev.type, enabled=kind == 'fp16', init_scale=1024.)
    par = model.trained()

    def score(idx, d, name):
        if a.limit_eval:
            idx = idx[::max(1, len(idx) // a.limit_eval)]
        p, e = predict(model, d, idx, dev, a.eval_bs, a.kmax)
        extra = dict(record_id=d.z['record_id'][idx]) if 'record_id' in d.z else {}
        np.savez(out / f'probs_{name}.npz', idx=idx, probs=p, extent=e, **extra)
        res = dict(dev_macro_f1=macro_f1(d.z['labels'][idx].astype(int), p.argmax(1))) if name == 'dev' else {}
        log(out, event='scored', name=name, n=int(len(idx)), minutes=round((time.time() - t0) / 60, 1), **res)

    if a.mode == 'pred':
        c = torch.load(out / 'lora.pt', map_location='cpu')
        assert set(c) == set(par)
        with torch.no_grad():
            for n, p in par.items():
                p.copy_(c[n])
        d = Packed(a.p1, a.window) if a.p1 else data
        score(np.arange(len(d.offsets) - 1) if a.p1 else np.flatnonzero(d.z['split'] == a.split), d, a.tag)
        return

    y, ext = data.z['labels'].astype(np.int64), data.z['extent'].astype(np.float32)
    tr = np.flatnonzero(data.z['split'] == 0) if a.mode == 'fold' else np.arange(len(y))
    drop = np.isin(data.z['lang'], [list(data.z['langs']).index(l) for l in a.drop_langs.split(',') if l])
    if a.drop_topic:
        drop |= data.z['topic_out']
    tr = tr[~drop[tr]]
    if a.limit_train:
        tr = np.random.default_rng(0).permutation(tr)[:a.limit_train]
    if not a.no_gc:
        set_gc(model, a.gc_layers)
    model.train()
    opt = torch.optim.AdamW(par.values(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01, fused=dev.type == 'cuda')
    B = a.micro * a.accum
    per = len(tr) // B; total = max(1, round(per * a.epochs)); warm = max(1, int(.05 * total))
    lr_at = lambda s: min((s + 1) / warm, .5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, total - warm))))
    step, ck = 0, out / 'ckpt.pt'
    if ck.exists():
        c = torch.load(ck, map_location='cpu', weights_only=False)
        with torch.no_grad():
            for n, p in par.items():
                p.copy_(c['par'][n])
        opt.load_state_dict(c['opt']); step = c['step']
        if c.get('scaler'):
            scaler.load_state_dict(c['scaler'])
    log(out, event='start', dtype=kind, step=step, args=vars(a), train_texts=int(len(tr)), steps_total=total, trainable=sum(p.numel() for p in par.values()),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else None)

    def order_of(e):
        rng = np.random.default_rng(a.seed + 1000 * e)
        o = rng.permutation(tr)[:per * B]; s = [data.train_window(i, rng) for i in o]
        q = []
        for k in range(0, len(o), B * 32):
            r = sorted(range(k, min(k + B * 32, len(o))), key=lambda j: len(s[j]))
            q += [r[b:b + a.micro] for b in range(0, len(r), a.micro)]
        return [([s[j] for j in q[b]], o[q[b]]) for b in rng.permutation(len(q))]

    t1 = last = time.time(); n = 0; L = [0., 0., 0]; cur = -1; bad = 0
    while step < total:
        if step // per != cur:
            cur = step // per; order = order_of(cur)
        for g in opt.param_groups:
            g['lr'] = a.lr * lr_at(step)
        for k in range(a.accum):
            s, i = order[(step - cur * per) * a.accum + k]
            x, lst = collate(s, data.pad, data.eos, dev)
            c, e = model(x, lst)
            l1 = F.cross_entropy(c, torch.from_numpy(y[i]).to(dev))
            l2 = F.binary_cross_entropy_with_logits(e, torch.from_numpy(ext[i]).to(dev))
            scaler.scale((l1 + a.extent_weight * l2) / a.accum).backward()
            L[0] += float(l1.detach()); L[1] += float(l2.detach()); L[2] += 1; n += len(s)
        scaler.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(par.values(), 1.0))
        bad = 0 if math.isfinite(gn) else bad + 1  # fp16 may skip single steps while the loss scale settles
        assert bad == 0 or (kind == 'fp16' and bad < 10 and math.isfinite(L[0])), 'non-finite gradient'
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
        if step % 25 == 0 or step == 1:
            v = n / (time.time() - t1)
            log(out, event='train', step=step, total=total, ce=round(L[0] / L[2], 4), extent=round(L[1] / L[2], 4), grad_norm=round(gn, 2),
                texts_per_s=round(v, 2), eta_min=round((total - step) * B / v / 60, 1), mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1) if dev.type == 'cuda' else None)
            L = [0., 0., 0]
        stop = bool(a.stop_file) and os.path.exists(a.stop_file); over = (time.time() - t0) / 60 > a.max_minutes
        if stop or over or step >= total or time.time() - last > a.ckpt_min * 60:
            torch.save(dict(par={k: p.detach().cpu() for k, p in par.items()}, opt=opt.state_dict(), step=step, scaler=scaler.state_dict()), out / 'ckpt.tmp')
            (out / 'ckpt.tmp').replace(ck); last = time.time()
            if (stop or over) and step < total:
                log(out, event='stopped', reason='STOP file' if stop else 'time limit', step=step); sys.exit(75 if stop else 76)
    torch.save({k: p.detach().cpu() for k, p in par.items()}, out / 'lora.pt')
    log(out, event='saved', minutes=round((time.time() - t0) / 60, 1))
    if a.mode == 'fold':
        score(np.flatnonzero(data.z['split'] == 1), data, 'dev')
    if a.p1:
        p1 = Packed(a.p1, a.window); score(np.arange(len(p1.offsets) - 1), p1, 'p1')


if __name__ == '__main__':
    main()
