"""The split of split.py as one number per group in the order of train.json (0 training, 1 dev, 2 holdout), for prep_kaggle.py.  python split_code.py   -> split_code.npy"""
import json
import numpy as np
from common import load_train

s = json.load(open('split.json'))
code = {g: k for k, n in enumerate(('train', 'dev', 'holdout')) for g in s[n]}
c = np.array([code[g['group_id']] for g in load_train()], np.int8)
np.save('split_code.npy', c)
print('groups per part', np.bincount(c).tolist())
