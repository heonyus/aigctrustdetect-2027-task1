"""How often the features behind our fixed rules occur in the official training texts. Prints counts only, no texts.  python reader/train_statistics.py
1. Language tag of every text (lang.py, each text on its own), by class. Texts tagged "en" or "other" never go to the reader (phase2.py).
2. Share of new words in the refined texts (word diff of word/labels.py), as stated in the instruction of the reader (reader.py).
3. Texts with the markers ** or #, by class.
How often the three models are unsure on dev, and how often they are wrong there, by language: python reader/weigh.py lists."""
import collections, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import COLS, load_train
from lang import lang_of
from pack import MARK
from word.labels import pair


def one(g):
    s = pair((g[COLS[0]], g[COLS[2]]))[1]; return [lang_of(g[c]) for c in COLS], [bool(MARK.search(g[c])) for c in COLS], s[3] / max(1, s[2])


if __name__ == '__main__':
    with Pool(3) as p: r = p.map(one, load_train(), chunksize=64)
    names = ('human', 'generated', 'refined'); tag, mark, new = [x[0] for x in r], np.array([x[1] for x in r]), np.array([x[2] for x in r]); human = np.array([t[0] for t in tag])
    for k, n in enumerate(names): print(f'1. {n}:', dict(collections.Counter(t[k] for t in tag).most_common()))
    print('1. texts tagged en or other:', [sum(t[k] in ('en', 'other') for t in tag) for k in range(3)], 'of', len(tag), 'per class')
    q = lambda v: f'median {np.median(v):.2f}, lowest tenth under {np.quantile(v, .1):.2f}'
    print('2. share of new words in refined texts:', q(new), '| by language of the human text:', {l: q(new[human == l]) for l in ('ar', 'zh', 'pt', 'fr', 'de', 'en')})
    print('3. texts with ** or #:', dict(zip(names, mark.sum(0).tolist())))
