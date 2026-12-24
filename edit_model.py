"""Word detector with a second word head: per token how likely the word is new inside a polished text (first number) and how likely polishing would remove it from a human text (second number). Everything else is WordDetector."""
import numpy as np, torch, torch.nn as nn
from word_model import PackedW, WordDetector


class EditDetector(WordDetector):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.edit = nn.Linear(self.lm.config.hidden_size, 2, device=self.word.weight.device); nn.init.normal_(self.edit.weight, std=0.01); nn.init.zeros_(self.edit.bias)

    def forward(self, x, last, words=False):
        """As WordDetector.forward; with words=True also the two numbers of the second head."""
        y = x if self.bos is None else torch.cat([torch.full_like(x[:, :1], self.bos), x], 1); k = dict(inputs_embeds=self.lm.embed_tokens(y.cpu()).to(y.device)) if self.far else dict(input_ids=y); s = self.lm(**k, use_cache=False).last_hidden_state[:, y.shape[1] - x.shape[1]:]
        o = self.head(self.norm(s[torch.arange(len(x), device=x.device), last].float())); v = self.wnorm(s.float()); w = self.word(v).squeeze(-1)
        m = torch.arange(x.shape[1], device=x.device)[None] < last[:, None]; q = torch.sigmoid(w) * m; n = last.clamp(min=1); k = min(16, x.shape[1])
        c = o[:, :3] + self.feat(torch.stack([q.sum(1) / n, q.topk(k, 1).values.sum(1) / n.clamp(max=k)], 1)); return (c, o[:, 3], w, self.edit(v)) if words else (c, o[:, 3])


class PackedE(PackedW):
    def __init__(self, path, window, words, edits):
        super().__init__(path, window, words); z = np.load(edits); self.elab, self.selab = z['elab'], z['strip_elab']; assert len(self.elab) == len(self.ids) and len(self.selab) == len(self.z['strip_ids'])

    def edit_labels(self, i): return self.elab[self.offsets[i]:self.offsets[i + 1]]

    def train_window(self, i, rng):
        """The window of PackedW.train_window (same random numbers) with the edit labels as third part."""
        t, l, e = self.tokens(i), self.word_labels(i), self.edit_labels(i)
        if int(i) in self.strip and rng.random() < 0.5: o, j = self.z['strip_offsets'], self.strip[int(i)]; t, l, e = (v[o[j]:o[j + 1]] for v in (self.z['strip_ids'], self.swlab, self.selab))
        a = int(rng.integers(0, len(t) - self.W + 1)) if len(t) > self.W and rng.random() < 0.5 else 0; return t[a:a + self.W], l[a:a + self.W], e[a:a + self.W]
