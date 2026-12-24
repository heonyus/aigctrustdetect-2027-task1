"""Scores one 8B member (L or S) on two T4 cards as a two-stage pipeline: unchanged base weights in fp16, the first half of the layers on card 0, the second half on card 1, and card 0 already reads the next batch while card 1 finishes the last one.
Same windows, same start and end token, same averaging over windows as predict_system.py. Several files are scored with one loading of the model.
  python score_pipe.py <base folder> <lora.pt> <window> <packed 1 .npz>=<out 1 .npz> [<packed 2>=<out 2> ...] [--device cpu] [--tokens 12288]
Before any file is scored, two texts go through the untouched model of the library and through the pipeline; the probabilities must agree."""
import copy, json, queue, sys, threading, time, numpy as np, torch, torch.nn as nn
import t4
import train_llm as T
from train import Packed


class Pipe(nn.Module):
    trained = T.Detector.trained

    def __init__(self, name, r, alpha, cards):
        super().__init__(); print('attention', t4.fix('cpu' if cards[0] == 'cpu' else 'cuda'), flush=True); from transformers import AutoConfig, AutoModel
        c = AutoConfig.from_pretrained(name); m3 = c.model_type == 'mistral3'; t = c.text_config if m3 else c; n = t.num_hidden_layers; q = 'language_model.' if m3 else ''; self.cards, self.n = cards, n
        d = {q + 'embed_tokens': cards[0], q + 'rotary_emb': cards[0], q + 'norm': cards[1], **{f'{q}layers.{i}': cards[i * 2 // n] for i in range(n)}, **({'vision_tower': 'cpu', 'multi_modal_projector': 'cpu'} if m3 else {})}
        lm = AutoModel.from_pretrained(name, dtype=torch.float16 if cards[0] != 'cpu' else torch.float32, attn_implementation='sdpa', device_map=d if cards[0] != 'cpu' else None); self.bos = 1 if m3 else None; self.lm = lm.language_model if m3 else lm; self.lm.requires_grad_(False); self.lm.config.use_cache = False
        for m in list(self.lm.modules()):
            for k, x in list(m.named_children()):
                if k in T.TARGETS and isinstance(x, nn.Linear): setattr(m, k, T.LoRA(x, r, alpha))
        h = self.lm.config.hidden_size; self.norm, self.head = nn.LayerNorm(h, device=cards[1]), nn.Linear(h, 4, device=cards[1]); self.half = None

    def whole(self, x, last):
        """The library's own forward pass, for the check."""
        if self.bos is not None: x, last = torch.cat([torch.full_like(x[:, :1], self.bos), x], 1), last + 1
        s = self.lm(input_ids=x, use_cache=False).last_hidden_state.to(self.cards[1]); last = last.to(self.cards[1]); return torch.softmax(self.head(self.norm(s[torch.arange(len(x), device=s.device), last].float()))[:, :3].float(), -1)

    def cut(self):
        """Two shallow copies of the model that share its weights: one with the first half of the layers and no final norm, one with the second half."""
        if hasattr(self.lm, '_hf_hook') or self.cards[0] != 'cpu': from accelerate.hooks import remove_hook_from_module; remove_hook_from_module(self.lm, recurse=True)
        L = list(self.lm.layers); k = sum(i * 2 // self.n == 0 for i in range(self.n)); a, b = copy.copy(self.lm), copy.copy(self.lm); a._modules, b._modules = dict(self.lm._modules), dict(self.lm._modules); [m.__dict__.pop('forward', None) for m in (a, b)]  # a removed hook leaves a forward that belongs to the whole model
        a.layers, a.norm = nn.ModuleList(L[:k]), nn.Identity(); b.layers, b.embed_tokens, b.rotary_emb = nn.ModuleList(L[k:]), None, copy.deepcopy(self.lm.rotary_emb).to(self.cards[1]); self.half = [a, b]
        self.top = [torch.zeros((), device=c) for c in self.cards]  # largest hidden value on each card, read only at the end so that no card waits
        for j, m in enumerate(self.half):
            for l in m.layers: l.register_forward_hook(lambda m, i, o, j=j: self.top.__setitem__(j, torch.maximum(self.top[j], (o[0] if isinstance(o, tuple) else o).abs().amax().float())))

    def first(self, x, last):
        if self.bos is not None: x, last = torch.cat([torch.full_like(x[:, :1], self.bos), x], 1), last + 1
        return self.half[0](input_ids=x, use_cache=False).last_hidden_state.to(self.cards[1]), last.to(self.cards[1])

    def second(self, h, last):
        s = self.half[1](inputs_embeds=h, use_cache=False).last_hidden_state; return torch.softmax(self.head(self.norm(s[torch.arange(len(s), device=s.device), last].float()))[:, :3].float(), -1)


def score(net, d, tokens):
    w = sorted(((j, s) for j in range(len(d.offsets) - 1) for s in d.eval_windows(j, 4)), key=lambda q: -len(q[1])); p = np.zeros((len(d.offsets) - 1, 4)); B = []; k = 0
    while k < len(w): B.append(w[k:k + max(1, tokens // (len(w[k][1]) + 1))]); k += len(B[-1])
    q, bad = queue.Queue(2), []; t1 = last = time.time(); tok = done = 0; print(len(p), 'texts', len(w), 'windows', sum(len(s) for _, s in w), 'tokens', len(B), 'batches', flush=True)

    def feed():
        try:
            with torch.no_grad():
                for b in B: q.put((b, *net.first(*T.collate([s for _, s in b], d.pad, d.eos, net.cards[0]))))
        except BaseException as e: bad.append(e)
        q.put(None)
    threading.Thread(target=feed, daemon=True).start()  # a daemon does not keep the program alive after an error in the second half
    with torch.no_grad():
        while (v := q.get()) is not None:
            b, h, e = v; u = net.second(h, e).double().cpu().numpy(); del v, h; tok += sum(len(s) for _, s in b); done += len(b)
            for (j, _), r in zip(b, u): p[j, :3] += r; p[j, 3] += 1
            if time.time() - last > 60: last = time.time(); print(done, 'windows', round(tok / (last - t1)), 'tokens/s', flush=True)
    if bad: raise bad[0]
    assert np.isfinite(p).all() and (p[:, 3] > 0).all() and int(p[:, 3].sum()) == len(w), 'scores are not finite or not complete'; return (p[:, :3] / p[:, 3:]).astype(np.float32), tok / (time.time() - t1)


def main(base, lora, window, pairs, cards, tokens):
    t = time.time(); net = Pipe(base, 16, 32, cards).eval(); par = net.trained(); c = torch.load(lora, map_location='cpu'); assert set(c) == set(par), 'the weights do not belong to this model'
    with torch.no_grad(): [p.copy_(c[n]) for n, p in par.items()]
    print('loaded', round(time.time() - t), 's', flush=True); d = Packed(pairs[0][0], window)
    with torch.no_grad(): i = np.argsort(np.diff(d.offsets), kind='stable')[[len(d.offsets) // 4, len(d.offsets) // 2]]; x = T.collate([d.eval_windows(int(j), 4)[0] for j in i], d.pad, d.eos, cards[0]); a = net.whole(*x).cpu(); net.cut(); b = net.second(*net.first(*x)).cpu(); diff = float((a - b).abs().max()); print('pipeline against the library, largest probability difference', round(diff, 6), flush=True); assert diff < 1e-3, 'the pipeline computes something else'
    for f, out in pairs:
        d = Packed(f, window); p, v = score(net, d, tokens); np.savez(out, probs=p, members=p[None], record_id=d.z['record_id']); print(json.dumps(dict(texts=len(p), tokens_per_s=round(v), minutes=round((time.time() - t) / 60, 1), largest_hidden_value=[round(float(q), 1) for q in net.top], gib=[round(torch.cuda.max_memory_reserved(i) / 2**30, 1) for i in range(torch.cuda.device_count())])), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]; cpu = '--device' in a; k = int(a[a.index('--tokens') + 1]) if '--tokens' in a else 12288; f = [v for v in a[3:] if '=' in v]
    try: main(a[0], a[1], int(a[2]), [v.split('=') for v in f], ['cpu', 'cpu'] if cpu else [0, 1], k)
    except BaseException: import traceback; traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); import os; os._exit(1)
