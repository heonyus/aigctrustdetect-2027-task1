"""Dev probabilities of L as the system uses them: texts over 767 tokens read whole (score_long.py), all others from train_llm.py.  python reader/l_dev.py run_m8   -> run_m8/probs_dev_whole.npz"""
import sys
import numpy as np
d = sys.argv[1]; a, b = (np.load(f'{d}/{f}.npz') for f in ('probs_dev', 'probs_devlong')); whole = dict(zip(b['idx'].tolist(), b['probs']))
np.savez(f'{d}/probs_dev_whole.npz', idx=a['idx'], probs=np.stack([whole.get(i, p) for i, p in zip(a['idx'].tolist(), a['probs'])])); print(len(whole), 'of', len(a['idx']), 'dev texts read whole')
