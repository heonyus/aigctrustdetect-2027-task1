"""Detector with a word head, and training windows that carry word labels. Used by train_dd.py and train_edit.py."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import t4
from train import Packed
from train_llm import TARGETS, Detector, LoRA
START = dict(mistral3=1, mistral=1, gemma4_unified=2, gemma4=2, apertus=1)  # models that expect a start token; Qwen and Granite do not get one


def shrink(lm, s=1 / 16):
    """Gemma's hidden states can grow beyond the range of fp16. Every part added to them passes a norm first and every reader starts with a norm that ignores the scale, so embedding and added parts can be made smaller by the same factor without changing the function."""
    if not lm.config.model_type.startswith('gemma4'): return
    assert lm.config.hidden_size_per_layer_input == 0
    with torch.no_grad():
        lm.embed_tokens.embed_scale.mul_(s)
        for l in lm.layers: l.post_attention_layernorm.weight.mul_(s); l.post_feedforward_layernorm.weight.mul_(s)


class WordDetector(Detector):
    def __init__(self, name, r, alpha, device, dtype=torch.bfloat16, four_bit=False):
        nn.Module.__init__(self); self.kernel = t4.fix(device); from transformers import AutoModel, BitsAndBytesConfig
        k = dict(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype), device_map={'': device}) if four_bit else {}
        lm = AutoModel.from_pretrained(name, dtype=dtype, attn_implementation='sdpa', **k); self.bos = START.get(lm.config.model_type); lm = getattr(lm, 'language_model', lm)  # only the text part
        self.lm = lm if four_bit else lm.to(device); self.lm.requires_grad_(False); self.lm.config.use_cache = False; n = 0
        for m in list(self.lm.layers.modules()):
            for k, c in list(m.named_children()):
                if k in TARGETS and isinstance(c, nn.Linear): setattr(m, k, LoRA(c, r, alpha)); n += 1
        self.n_lora = n; dtype == torch.float16 and shrink(self.lm); h = self.lm.config.hidden_size
        self.far = four_bit and device.type == 'cuda'  # the word table (2 GB for Gemma) stays in the main memory, only the rows of the current tokens go to the card
        if self.far: self.lm.embed_tokens.to('cpu'); torch.cuda.empty_cache()
        self.norm, self.head, self.wnorm, self.word, self.feat = nn.LayerNorm(h, device=device), nn.Linear(h, 4, device=device), nn.LayerNorm(h, device=device), nn.Linear(h, 1, device=device), nn.Linear(2, 3, bias=False, device=device)
        for m in (self.head, self.word): nn.init.normal_(m.weight, std=0.01); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.feat.weight)

    def forward(self, x, last, words=False):
        """Class scores and edit share as in Detector; with words=True also one score per token of x (positions from the end token on mean nothing)."""
        y = x if self.bos is None else torch.cat([torch.full_like(x[:, :1], self.bos), x], 1); k = dict(inputs_embeds=self.lm.embed_tokens(y.cpu()).to(y.device)) if self.far else dict(input_ids=y); s = self.lm(**k, use_cache=False).last_hidden_state[:, y.shape[1] - x.shape[1]:]
        o = self.head(self.norm(s[torch.arange(len(x), device=x.device), last].float())); w = self.word(self.wnorm(s.float())).squeeze(-1)
        m = torch.arange(x.shape[1], device=x.device)[None] < last[:, None]; q = torch.sigmoid(w) * m; n = last.clamp(min=1); k = min(16, x.shape[1])
        c = o[:, :3] + self.feat(torch.stack([q.sum(1) / n, q.topk(k, 1).values.sum(1) / n.clamp(max=k)], 1)); return (c, o[:, 3], w) if words else (c, o[:, 3])


def word_loss(h, labels):
    """Sum over the texts of the mean loss over the labelled tokens of one text."""
    t = np.full(h.shape, -1, np.float32)
    for j, l in enumerate(labels): t[j, :len(l)] = l
    t = torch.from_numpy(t).to(h.device); m = t >= 0; return (F.binary_cross_entropy_with_logits(h.float(), t.clamp(min=0), reduction='none') * m).sum(1).div(m.sum(1).clamp(min=1)).sum()


class PackedW(Packed):
    def __init__(self, path, window, words):
        super().__init__(path, window); z = np.load(words); self.wlab, self.swlab = z['wlab'], z['strip_wlab']; assert len(self.wlab) == len(self.ids) and len(self.swlab) == len(self.z['strip_ids'])

    def word_labels(self, i): return self.wlab[self.offsets[i]:self.offsets[i + 1]]

    def train_window(self, i, rng):
        """The window of Packed.train_window (same random numbers) together with its word labels."""
        t, l = self.tokens(i), self.word_labels(i)
        if int(i) in self.strip and rng.random() < 0.5: o, j = self.z['strip_offsets'], self.strip[int(i)]; t, l = self.z['strip_ids'][o[j]:o[j + 1]], self.swlab[o[j]:o[j + 1]]
        a = int(rng.integers(0, len(t) - self.W + 1)) if len(t) > self.W and rng.random() < 0.5 else 0; return t[a:a + self.W], l[a:a + self.W]
