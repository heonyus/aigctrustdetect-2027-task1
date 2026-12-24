"""Group split: train (T), dev (D, settings/epoch/ensemble weight), holdout (H, final number only).

Rules: the three versions of one text stay together. Groups linked by an identical normalized text
(NFKC, casefold, whitespace collapse), within or across groups, are kept in T only, so no exact
duplicate crosses into D or H. Remaining groups are permuted with seed 10010.
"""
import json
import numpy as np
from common import HERE, COLS, SPLIT_SEED, TRAIN_SHA, load_train, norm

N_HOLDOUT, N_DEV = 2400, 1600


def main():
    data = load_train()
    parent = list(range(len(data)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    internal = set()
    for i, g in enumerate(data):
        keys = [norm(g[c]) for c in COLS]
        if len(set(keys)) < 3:
            internal.add(i)
        for k in keys:
            if k in first:
                a, b = find(i), find(first[k])
                if a != b:
                    parent[a] = b
            else:
                first[k] = i
    roots = [find(i) for i in range(len(data))]
    size = np.bincount(roots, minlength=len(data))
    linked = {i for i in range(len(data)) if size[roots[i]] > 1}
    forced = sorted(internal | linked)
    clean = [i for i in range(len(data)) if i not in internal and i not in linked]
    order = np.random.default_rng(SPLIT_SEED).permutation(len(clean))
    clean = [clean[j] for j in order]
    holdout = sorted(clean[:N_HOLDOUT])
    dev = sorted(clean[N_HOLDOUT:N_HOLDOUT + N_DEV])
    train = sorted(clean[N_HOLDOUT + N_DEV:] + forced)
    assert len(set(holdout) | set(dev) | set(train)) == len(data)
    assert not (set(holdout) & set(dev)) and not (set(holdout) & set(train)) and not (set(dev) & set(train))
    # Check: no normalized text shared across splits.
    def texts(ix):
        return {norm(data[i][c]) for i in ix for c in COLS}
    th, td, tt = texts(holdout), texts(dev), texts(train)
    assert not (th & td) and not (th & tt) and not (td & tt)
    gid = [g['group_id'] for g in data]
    out = dict(seed=SPLIT_SEED, train_sha256=TRAIN_SHA,
               counts=dict(train=len(train), dev=len(dev), holdout=len(holdout)),
               internal_duplicate_groups=len(internal), cross_linked_groups=len(linked),
               normalized_text_overlap_between_splits=0,
               train=[gid[i] for i in train], dev=[gid[i] for i in dev], holdout=[gid[i] for i in holdout])
    (HERE / 'split.json').write_text(json.dumps(out))
    print({k: v for k, v in out.items() if k not in ('train', 'dev', 'holdout')})


if __name__ == '__main__':
    main()
