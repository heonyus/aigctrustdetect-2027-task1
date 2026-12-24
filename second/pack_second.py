"""Tokens of the second model for training split T and dev (no holdout), everything else copied from out/train_q.npz.  python second/pack_second.py   -> out/s_data.npz, out/s_p1.npz"""
import os, subprocess, sys
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)) + '/..'); sys.path.insert(0, '.')
from transformers import AutoTokenizer
from common import COLS, load_train
from pack import MARK, enc
q = np.load('out/train_q.npz'); i = np.flatnonzero(q['split'] != 2); d = load_train(); t = [d[k // 3][COLS[k % 3]] for k in i.tolist()]; tok = AutoTokenizer.from_pretrained('second/tok'); assert (q['labels'][i] == i % 3).all() and (q['group'][i] == i // 3).all()
ids, off = enc(tok, t); m = [j for j, s in enumerate(t) if MARK.search(s)]; sids, soff = enc(tok, [MARK.sub('', t[j]) for j in m]); assert tok.pad_token_id == 11 and tok.eos_token_id == 2 and tok.bos_token_id == 1
np.savez_compressed('out/s_data.npz', ids=ids, offsets=off, strip_ids=sids, strip_offsets=soff, strip_index=np.array(m, np.int64), orig=i, **{k: q[k][i] for k in ('labels', 'group', 'split', 'lang', 'topic_out', 'extent')}, langs=q['langs'], pad_id=11, bos_id=-1, eos_id=2, model='mistralai/Ministral-3-8B-Base-2512@d4883f9b36aa2e5d775730d3fdba3d30de51a8ef', source_sha256=q['source_sha256'])
if not os.path.exists('out/s_p1.npz'): subprocess.run([sys.executable, 'pack.py', 'test', 'data/testp1.json', 'out/s_p1.npz'], check=True, env=dict(os.environ, R10_MODEL='second/tok'))
L, s = np.diff(off), q['split'][i]; print(len(i), 'texts, split', np.bincount(s), '| tokens in training windows of 767', np.minimum(L[s == 0], 767).sum(), '| dev whole', L[s == 1].sum(), '| Phase 1', np.diff(np.load('out/s_p1.npz')['offsets']).sum())
Q = np.diff(q['offsets'])[i]; print('the same with the Qwen tokenizer', np.minimum(Q[s == 0], 767).sum(), Q[s == 1].sum())
