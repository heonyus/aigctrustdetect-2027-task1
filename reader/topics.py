"""Subjects of the training groups, for the check with languages and subjects left out: k-means (k = 5) per language on the human training texts.
  python reader/topics.py    -> topics.json (position of the group and number of its cluster; no words of the texts)
topic_holdout.json names the one cluster per language that the two shifted models did not train on. It was fixed before any score of theirs existed."""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = '1'
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from common import COLS, load_train
from lang import lang_of


def topics(a):
    l, ix, texts = a
    v = TfidfVectorizer(analyzer='char', ngram_range=(2, 2), min_df=20, max_df=.3) if l == 'zh' else TfidfVectorizer(token_pattern=r'[^\W\d_]{3,}', min_df=10, max_df=.3, max_features=30000)
    z = normalize(TruncatedSVD(40, random_state=0).fit_transform(v.fit_transform(texts))); return dict(lang=l, ix=ix, cluster=KMeans(5, n_init=3, random_state=0).fit_predict(z).tolist())


if __name__ == '__main__':
    d = load_train(); tag = np.array([lang_of(g[COLS[0]]) for g in d]); jobs = [(l, np.flatnonzero(tag == l).tolist()) for l in ('ar', 'zh', 'en', 'fr', 'de', 'pt')]
    with Pool(3) as p: r = p.map(topics, [(l, i, [d[k][COLS[0]] for k in i]) for l, i in jobs], chunksize=1)
    (ROOT / 'topics.json').write_text(json.dumps(r)); print({x['lang']: np.bincount(x['cluster']).tolist() for x in r})
