"""Data of W, made inside the GPU session: official files from the organisers' release, hashes checked, then tokens, edit share and word labels for one tokenizer. Nothing of this is written to the results.  python prep_kaggle.py <model folder> <procs>"""
import multiprocessing as mp, os, subprocess, sys, time, urllib.request
import numpy as np
from common import COLS, P1, P1_SHA, TRAIN, TRAIN_SHA, load_train, sha256
from pack import distance
REL = 'https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/'


def ext(g): return distance(g[COLS[0]], g[COLS[2]])


if __name__ == '__main__':
    mdir, n = sys.argv[1], int(sys.argv[2]); t = time.time(); TRAIN.parent.mkdir(parents=True, exist_ok=True); os.makedirs('out', exist_ok=True)
    for f, u, h in ((TRAIN, 'task1-training-v1/train.json', TRAIN_SHA), (P1, 'task1-phase1-v1/testp1.json', P1_SHA)):
        for k in range(5):
            if f.exists() and sha256(f) == h: break
            try: urllib.request.urlretrieve(REL + u, f)
            except OSError as e: print(e); time.sleep(10)
        assert sha256(f) == h, f
    print('official files, hashes right', round(time.time() - t), 's', flush=True)
    if not os.path.exists('out/train_q.npz'):
        d = load_train(); code = np.load('split_code.npy'); assert len(code) == len(d); rep = lambda a: np.repeat(a, 3)
        with mp.Pool(n) as pool: e = pool.map(ext, d, chunksize=32)
        x = np.zeros(3 * len(d), np.float32); x[1::3] = 1; x[2::3] = e; z = np.zeros(3 * len(d), np.int8)
        np.savez('out/train_q.npz', labels=np.tile(np.arange(3, dtype=np.int8), len(d)), group=rep(np.arange(len(d), dtype=np.int32)), split=rep(code), lang=z, topic_out=z.astype(bool), extent=x, langs=np.array(['-']), source_sha256=TRAIN_SHA); print('edit share', round(time.time() - t), 's', flush=True)
    if not os.path.exists('out/word_chars.npz'): subprocess.run([sys.executable, 'word/labels.py', '--procs', str(n)], check=True)
    for f in ('w_data.npz', 'w_labels.npz', 'w_p1.npz'): os.path.exists('out/' + f) and os.remove('out/' + f)
    subprocess.run([sys.executable, 'word/pack_word.py', mdir, 'out/w_data.npz', 'out/w_labels.npz'], check=True); subprocess.run([sys.executable, 'pack.py', 'test', str(P1), 'out/w_p1.npz'], check=True, env=dict(os.environ, R10_MODEL=mdir)); subprocess.run([sys.executable, 'raw_tokens.py', 'out/w_p1.npz', str(P1), mdir], check=True); print('data ready', round(time.time() - t), 's', flush=True)
