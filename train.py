"""Fine-tune a multilingual encoder for 3-way classification on pre-tokenized data.

One text in, one label out: every example is a single tokenized document; no cross-document input.

  python train.py --mode fold --data packed_train.npz --p1 packed_p1.npz --out run_fold
      trains on split 0 (T), stores dev (1) and holdout (2) probabilities after the last step, then Phase 1 if --p1.
  python train.py --mode full --data packed_train.npz --p1 packed_p1.npz --out run_full
      trains on all official training texts, scores Phase 1, saves fp16 weights for later inference.

Resumable: a checkpoint is written every --ckpt-min minutes and on STOP / time limit; rerunning the
same command continues from it. Exit 75 = stopped by STOP file, 76 = time limit reached.
"""
import argparse, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def log(out, **kw):
    kw['time'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    line = json.dumps(kw)
    print(line, flush=True)
    with open(out / 'train_log.jsonl', 'a') as f:
        f.write(line + '\n')


class Packed:
    """Untruncated token ids per text. A text longer than the window is cut to windows of W tokens."""
    def __init__(self, path, window):
        z = np.load(path, allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.ids, self.offsets = self.z['ids'], self.z['offsets']
        self.pad, self.bos, self.eos = (int(self.z[k]) for k in ('pad_id', 'bos_id', 'eos_id'))
        self.W = window
        self.round_len, self.remap = 0, None
        self.strip = {int(i): j for j, i in enumerate(self.z['strip_index'])} if 'strip_index' in self.z else {}

    def tokens(self, i):
        return self.ids[self.offsets[i]:self.offsets[i + 1]]

    def train_window(self, i, rng):
        """Head window or a random window (equal odds); marker-free variant with probability 0.5."""
        t = self.tokens(i)
        if int(i) in self.strip and rng.random() < 0.5:
            o, j = self.z['strip_offsets'], self.strip[int(i)]
            t = self.z['strip_ids'][o[j]:o[j + 1]]
        if len(t) > self.W and rng.random() < 0.5:
            a = int(rng.integers(0, len(t) - self.W + 1))
            return t[a:a + self.W]
        return t[:self.W]

    def eval_windows(self, i, kmax):
        t = self.tokens(i)
        k = min(kmax, -(-len(t) // self.W))
        return [t[a:a + self.W] for a in np.linspace(0, max(0, len(t) - self.W), k).round().astype(int)]

    def collate(self, seqs, device):
        L = max(len(s) for s in seqs) + 2
        if self.round_len:
            L = min(self.W + 2, -(-L // self.round_len) * self.round_len)
        x = np.full((len(seqs), L), self.pad, dtype=np.int64)
        m = np.zeros((len(seqs), L), dtype=np.int64)
        for j, s in enumerate(seqs):
            x[j, 0], x[j, 1:len(s) + 1], x[j, len(s) + 1] = self.bos, s, self.eos
            m[j, :len(s) + 2] = 1
        if self.remap is not None:
            x = self.remap[x]
            assert x.min() >= 0, 'token outside the trimmed word table'
        return torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)


def used_tokens(data, rows):
    """Token ids that can occur in training windows of these texts (marker-free variants included), plus the special ids."""
    m = np.zeros(int(data.ids.max()) + 1, bool)
    m[[0, 1, 2, 3, data.pad, data.bos, data.eos]] = True
    for i in rows:
        m[data.tokens(i)] = True
        if int(i) in data.strip:
            o, j = data.z['strip_offsets'], data.strip[int(i)]
            m[data.z['strip_ids'][o[j]:o[j + 1]]] = True
    return np.flatnonzero(m)


def set_table(model, weight):
    e = model.get_input_embeddings()
    e.weight = torch.nn.Parameter(weight)
    e.num_embeddings = len(weight)


@torch.no_grad()
def predict(model, data, idx, device, amp, bs=64, kmax=4, dtype=torch.bfloat16):
    """Mean class probability over up to kmax windows of the same text. Texts never interact."""
    model.eval()
    w = [(j, s) for j, i in enumerate(idx) for s in data.eval_windows(int(i), kmax)]
    w.sort(key=lambda t: len(t[1]))  # length order for speed only
    p, n = np.zeros((len(idx), 3)), np.zeros(len(idx))
    for k in range(0, len(w), bs):
        x, m = data.collate([s for _, s in w[k:k + bs]], device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
            logits = model(input_ids=x, attention_mask=m).logits
        for (j, _), row in zip(w[k:k + bs], F.softmax(logits.float(), -1).cpu().numpy()):
            p[j] += row
            n[j] += 1
    model.train()
    return (p / n[:, None]).astype(np.float32)


def macro_f1(y, p):
    m = np.zeros((3, 3))
    np.add.at(m, (y, p), 1)
    d = m.sum(0) + m.sum(1)
    return float(np.mean(np.where(d > 0, 2 * m.diagonal() / np.maximum(d, 1), 0)))


def save_ckpt(path, model, opt, sched, state, scaler=None, slim=False, keep_free_gb=0):
    tmp = path.with_suffix('.tmp')
    tmp.unlink(missing_ok=True)
    od = opt.state_dict()
    if slim:  # optimizer moments as bf16: 4.5 instead of 6.7 GB; the weights stay fp32
        od = dict(od, state={k: {n: v.to(torch.bfloat16) if torch.is_tensor(v) and v.ndim else v for n, v in s.items()} for k, s in od['state'].items()})
    if keep_free_gb and path.exists() and shutil.disk_usage(path.parent).free - path.stat().st_size < keep_free_gb * 1e9:
        path.unlink()  # no room for two copies within the disk rule
    torch.save(dict(model=model.state_dict(), opt=od, sched=sched.state_dict(), state=state, scaler=scaler.state_dict() if scaler else None,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None), tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['fold', 'full'], required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--p1', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='FacebookAI/xlm-roberta-large')
    ap.add_argument('--epochs', type=float, default=2.0)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--micro', type=int, default=8)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--warmup', type=float, default=0.06)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--seed', type=int, default=2027)
    ap.add_argument('--ckpt-min', type=float, default=20.0)
    ap.add_argument('--max-minutes', type=float, default=1e9)
    ap.add_argument('--stop-file', default=None)
    ap.add_argument('--limit-train', type=int, default=0, help='smoke test: use only the first N training texts')
    ap.add_argument('--limit-eval', type=int, default=0, help='smoke test: score only N texts per split')
    ap.add_argument('--window', type=int, default=510, help='text tokens per window, without special tokens')
    ap.add_argument('--drop-langs', default='', help='shift check: comma list of languages removed from training')
    ap.add_argument('--drop-topic', action='store_true', help='shift check: remove held-out topic clusters from training')
    ap.add_argument('--eval-each-epoch', action='store_true', help='default: score dev and holdout only after the last step')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--log-every', type=int, default=50)
    ap.add_argument('--amp', choices=['auto', 'bf16', 'fp16', 'none'], default='auto', help='auto: bf16 where the GPU has it, else fp16 with loss scaling (T4)')
    ap.add_argument('--slim-ckpt', action='store_true', help='optimizer moments in bf16 inside the checkpoint')
    ap.add_argument('--keep-free-gb', type=float, default=0, help='replace the old checkpoint first when two copies would leave less free disk')
    ap.add_argument('--eval-splits', default='dev,holdout')
    ap.add_argument('--eval-reserve', type=float, default=0, help='minutes the scoring needs; with less left before --max-minutes, stop and score in the next run')
    ap.add_argument('--trim-vocab', action='store_true', help='keep word-table rows without any training token off the GPU; same training (they only get weight decay, applied at the end)')
    ap.add_argument('--round-len', type=int, default=0, help='pad batches to a multiple of this (fewer tensor shapes on MPS); padding is masked')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    kind = args.amp
    if kind == 'auto':
        kind = 'none' if device.type != 'cuda' else 'bf16' if torch.cuda.is_bf16_supported(including_emulation=False) else 'fp16'
    amp, dtype = kind != 'none', torch.float16 if kind == 'fp16' else torch.bfloat16
    scaler = torch.amp.GradScaler(device.type, enabled=kind == 'fp16', init_scale=2.**13)
    if device.type == 'mps' and os.environ.get('R10_MPS_CAP_GIB'):  # an allocation above this fails instead of pushing the machine into swap
        torch.mps.set_per_process_memory_fraction(float(os.environ['R10_MPS_CAP_GIB']) * 2**30 / torch.mps.recommended_max_memory())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    data = Packed(args.data, args.window)
    data.round_len = args.round_len
    labels = data.z['labels'].astype(np.int64)
    split = data.z['split']
    train_idx = np.flatnonzero(split == 0) if args.mode == 'fold' else np.arange(len(labels))
    drop = np.isin(data.z['lang'], [list(data.z['langs']).index(l) for l in args.drop_langs.split(',') if l])
    if args.drop_topic:
        drop |= data.z['topic_out']
    train_idx = train_idx[~drop[train_idx]]
    if args.limit_train:
        train_idx = np.random.default_rng(0).permutation(train_idx)[:args.limit_train]
    eval_sets = {'dev': np.flatnonzero(split == 1), 'holdout': np.flatnonzero(split == 2)} if args.mode == 'fold' else {}
    eval_sets = {k: v for k, v in eval_sets.items() if k in args.eval_splits.split(',')}
    if args.limit_eval:
        eval_sets = {k: v[::max(1, len(v) // args.limit_eval)] for k, v in eval_sets.items()}

    from transformers import AutoConfig, AutoModelForSequenceClassification
    ckpt = out / 'ckpt.pt'
    if ckpt.exists():  # every weight comes from the checkpoint, so the downloaded weights are not needed any more
        model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(args.model, num_labels=3), attn_implementation='sdpa').float()
    else:
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3, attn_implementation='sdpa').float()
    if args.trim_vocab:
        assert data.pad == 1  # position ids are built from pad id 1, which keeps its place because ids 0 to 3 are always kept
        used = used_tokens(data, train_idx)
        table = out / 'word_table.pt'  # original rows, so the downloaded weights can be deleted after the first checkpoint
        if not table.exists():
            assert not ckpt.exists()
            torch.save(model.get_input_embeddings().weight.detach().clone(), out / 'word_table.tmp')
            os.replace(out / 'word_table.tmp', table)
        full = torch.load(table, map_location='cpu', mmap=True)
        data.remap = np.full(len(full), -1, np.int64)
        data.remap[used] = np.arange(len(used))
        set_table(model, full[torch.from_numpy(used)].clone())
        del full
    model.to(device)
    model.train()
    no_decay = ('bias', 'LayerNorm.weight', 'layer_norm.weight', 'LayerNorm.bias')
    groups = [
        dict(params=[p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], weight_decay=args.wd),
        dict(params=[p for n, p in model.named_parameters() if any(k in n for k in no_decay)], weight_decay=0.0)]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-6, fused=device.type == 'cuda', foreach=False if device.type != 'cuda' else None)  # off CUDA: one tensor at a time
    per_epoch = len(train_idx) // (args.micro * args.accum)
    total = max(1, int(round(per_epoch * args.epochs)))
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))

    state = dict(step=0, epochs_done=[], args=vars(args))
    if ckpt.exists():
        c = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
        model.load_state_dict(c['model'])
        opt.load_state_dict(c['opt'])
        sched.load_state_dict(c['sched'])
        state = c['state']
        torch.set_rng_state(c['torch_rng'])
        if c.get('scaler'):
            scaler.load_state_dict(c['scaler'])
        if c.get('cuda_rng') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(c['cuda_rng'])
        del c
        log(out, event='resumed', step=state['step'])
    log(out, event='start', mode=args.mode, device=str(device), amp=kind, train_texts=int(len(train_idx)),
        steps_total=total, per_epoch=per_epoch, eff_batch=args.micro * args.accum,
        gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        torch=torch.__version__, mps_pipe=os.environ.get('CUDA_MPS_PIPE_DIRECTORY'))

    def full_table():
        """Whole word table: trained rows, and unused rows after the weight decay they would have received."""
        w = torch.load(out / 'word_table.pt', map_location='cpu', mmap=True).clone()
        w *= float(np.prod([1 - args.lr * sched.lr_lambdas[0](s) * args.wd for s in range(state['step'])]))
        w[torch.from_numpy(used)] = model.get_input_embeddings().weight.detach().float().cpu()
        return w

    def epoch_order(e):
        # Windows are drawn per epoch, then micro-batches group similar lengths inside shuffled pools.
        rng = np.random.default_rng(args.seed + 1000 * e)
        order = rng.permutation(train_idx)[:per_epoch * args.micro * args.accum]
        seqs = [data.train_window(i, rng) for i in order]
        pool = args.micro * args.accum * 32
        batches = []
        for a in range(0, len(order), pool):
            q = sorted(range(a, min(a + pool, len(order))), key=lambda j: len(seqs[j]))
            batches += [q[b:b + args.micro] for b in range(0, len(q), args.micro)]
        return [([seqs[j] for j in batches[b]], labels[order[batches[b]]]) for b in rng.permutation(len(batches))]

    last_ckpt = time.time()
    run_start = time.time()
    seen_this_run = 0
    loss_acc, n_acc = 0.0, 0
    step = state['step']
    def run_eval():
        tag = f'ep{step / per_epoch:.2f}'
        if not eval_sets or tag in state['epochs_done'] or (step < total and not args.eval_each_epoch):
            return
        if args.eval_reserve and (time.time() - t0) / 60 > args.max_minutes - args.eval_reserve and time.time() - t0 > 240:
            save_ckpt(ckpt, model, opt, sched, state, scaler, args.slim_ckpt, args.keep_free_gb)
            log(out, event='stopped', reason='scoring in the next run', step=step)
            sys.exit(76)
        res = {}
        if args.trim_vocab:
            assert step >= total  # scoring needs the whole table; training does not continue after it
            if seen_this_run:
                save_ckpt(ckpt, model, opt, sched, state, scaler, args.slim_ckpt, args.keep_free_gb)
            opt.state.clear()
            set_table(model, full_table().to(device))
            data.remap = None
        for name, idx in eval_sets.items():
            p = predict(model, data, idx, device, amp, dtype=dtype)
            np.savez(out / f'probs_{name}_{tag}.npz', idx=idx, probs=p)
            if name == 'dev':  # holdout is saved but not scored here
                res['dev_macro_f1'] = macro_f1(labels[idx], p.argmax(1))
        state['epochs_done'].append(tag)
        log(out, event='eval', tag=tag, **res)
        if args.trim_vocab:
            return  # the checkpoint before scoring stays; a rerun would only score again
        save_ckpt(ckpt, model, opt, sched, state, scaler, args.slim_ckpt, args.keep_free_gb)

    if step > 0 and (step % per_epoch == 0 or step >= total):
        run_eval()  # an epoch boundary reached just before a stop
    while step < total:
        e = step // per_epoch
        order = epoch_order(e)
        k0 = (step - e * per_epoch) * args.accum
        for k in range(k0, per_epoch * args.accum, args.accum):
            for a in range(args.accum):
                b, yb = order[k + a]
                x, m = data.collate(b, device)
                y = torch.from_numpy(yb).to(device)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                    logits = model(input_ids=x, attention_mask=m).logits
                loss = F.cross_entropy(logits.float(), y) / args.accum
                scaler.scale(loss).backward()
                loss_acc += float(loss.detach()) * args.accum
                n_acc += 1
                seen_this_run += len(b)
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            state['step'] = step
            if step % args.log_every == 0 or step == 1:
                el = time.time() - run_start
                rate = seen_this_run / max(el, 1e-9)
                remain = (total - step) * args.micro * args.accum / max(rate, 1e-9)
                log(out, event='train', step=step, total=total, loss=round(loss_acc / max(n_acc, 1), 4),
                    grad_norm=round(float(gn), 3), lr=sched.get_last_lr()[0], texts_per_s=round(rate, 2),
                    eta_min=round(remain / 60, 1), elapsed_min=round((time.time() - t0) / 60, 1),
                    mem_gb=round((torch.cuda.max_memory_allocated() if device.type == 'cuda' else torch.mps.driver_allocated_memory() if device.type == 'mps' else 0) / 2**30, 2), scale=scaler.get_scale() if kind == 'fp16' else None)
                loss_acc, n_acc = 0.0, 0
            stop = args.stop_file and os.path.exists(args.stop_file)
            over = (time.time() - t0) / 60 > args.max_minutes
            if stop or over or time.time() - last_ckpt > args.ckpt_min * 60:
                save_ckpt(ckpt, model, opt, sched, state, scaler, args.slim_ckpt, args.keep_free_gb)
                last_ckpt = time.time()
                log(out, event='checkpoint', step=step)
                if stop or over:
                    log(out, event='stopped', reason='STOP file' if stop else 'time limit', step=step)
                    sys.exit(75 if stop else 76)
            if step >= total or step % per_epoch == 0:
                break
        # End of an epoch (or of training): score dev and holdout in fold mode.
        if step % per_epoch == 0 or step >= total:
            run_eval()
            last_ckpt = time.time()

    if args.trim_vocab and data.remap is not None:
        opt.state.clear()
        set_table(model, full_table().to(device))
        data.remap = None
    if args.p1:
        p1 = Packed(args.p1, args.window)
        idx = np.arange(len(p1.offsets) - 1)
        if args.limit_eval:
            idx = idx[:args.limit_eval]
        p = predict(model, p1, idx, device, amp, dtype=dtype)
        np.savez(out / 'probs_p1.npz', idx=idx, probs=p, record_id=p1.z['record_id'][idx])
        log(out, event='p1_scored', n=int(len(idx)))
    if args.mode == 'full' or os.environ.get('R10_SAVE_MODEL'):
        sd = {k: v.detach().to(torch.float16).cpu().contiguous() for k, v in model.state_dict().items()}
        from safetensors.torch import save_file
        save_file(sd, str(out / 'model_fp16.safetensors'))
        model.config.to_json_file(str(out / 'config.json'))
        log(out, event='model_saved')
    log(out, event='done', minutes=round((time.time() - t0) / 60, 2))
    (out / 'DONE').write_text('ok\n')


if __name__ == '__main__':
    main()
