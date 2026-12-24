"""Shared constants and helpers. Standard library plus NumPy only."""
from pathlib import Path
import hashlib, json, re, unicodedata
import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = HERE / 'data/train.json'
TRAIN_SHA = '621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b'
P1 = HERE / 'data/testp1.json'
P1_SHA = 'be880a3f5bc35b39d9d97018a7ccea9cbdb8b909dcfd1a8c6d7ee9499b72bf79'
COLS = ('human_written_text', 'llm_generated_text', 'llm_refined_text')  # labels 0, 1, 2
NAMES = ('human', 'generated', 'polished')
SPLIT_SEED = 10010

# Four disjoint ranges (Latin, Arabic, Cyrillic, Han). Diagnostic only.
RANGES = (r"[a-zA-ZÀ-ÖØ-öø-ÿ]", r"[\u0620-\u064a\u066e-\u06d3]", r"[\u0400-\u052f]", r"[\u3400-\u9fff]")
PATTERNS = tuple(re.compile(s) for s in RANGES)
SCRIPTS = ('Latin', 'Arabic', 'Cyrillic', 'Han')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_train():
    assert sha256(TRAIN) == TRAIN_SHA, 'train.json digest mismatch'
    data = json.loads(TRAIN.read_bytes())
    assert len(data) == 19200
    for g in data:
        assert set(g) == {'group_id', *COLS}
    return data


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def script_of(text):
    """Dominant script of one text: a range with >=80% of counted chars and >=40 chars, else Mixed."""
    c = [len(p.findall(text)) for p in PATTERNS]
    t = sum(c)
    k = int(np.argmax(c))
    if t >= 40 and c[k] >= 0.8 * t:
        return SCRIPTS[k]
    return 'Mixed_or_other'


def confusion(y, p):
    m = np.zeros((3, 3), dtype=np.int64)
    np.add.at(m, (np.asarray(y), np.asarray(p)), 1)
    return m


def f1s(m):
    m = np.asarray(m, dtype=np.float64)
    denom = m.sum(0) + m.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(denom > 0, 2 * m.diagonal() / denom, 0.0)
    return f


def summary(y, p):
    m = confusion(y, p)
    f = f1s(m)
    return dict(n=int(len(y)), macro_f1=float(f.mean()), human_f1=float(f[0]), generated_f1=float(f[1]),
                polished_f1=float(f[2]), polished_to_human=int(m[2, 0]), human_to_polished=int(m[0, 2]),
                accuracy=float(m.diagonal().sum() / max(1, m.sum())), confusion=m.tolist())


def paired_bootstrap(y, pa, pb, groups, draws=10000, seed=7007):
    """Macro-F1(b) - macro-F1(a), resampling whole groups with replacement, same draw for both arms."""
    y, pa, pb, groups = map(np.asarray, (y, pa, pb, groups))
    uniq, inv = np.unique(groups, return_inverse=True)
    G = len(uniq)
    # Per-group 3x3 confusion contributions for each arm.
    ca = np.zeros((G, 3, 3), dtype=np.int32)
    cb = np.zeros((G, 3, 3), dtype=np.int32)
    np.add.at(ca, (inv, y, pa), 1)
    np.add.at(cb, (inv, y, pb), 1)
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(draws):
        w = np.bincount(rng.integers(G, size=G), minlength=G).astype(np.float64)
        ma = np.tensordot(w, ca, axes=1)
        mb = np.tensordot(w, cb, axes=1)
        out[i] = f1s(mb).mean() - f1s(ma).mean()
    point = f1s(confusion(y, pb)).mean() - f1s(confusion(y, pa)).mean()
    lo, hi = np.quantile(out, [0.025, 0.975])
    return dict(delta=float(point), ci95=[float(lo), float(hi)], draws=draws, seed=seed, groups=int(G))
