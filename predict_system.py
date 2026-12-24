"""One command for the averaged system: test file with id/text records -> validated ZIP. Nothing is uploaded.

  python predict_system.py <test.json> <system.json> <new output dir> [--name x.zip] [--device auto]
system.json: {"members": [{"kind": "encoder", "dir": "..."}, {"kind": "llm", "dir": "...", "base": "Qwen/Qwen3-4B-Base", "window": 767}, {"kind": "probs", "dir": "gpu/probs.npz", "index": 0}], "bias": [0, 0, 0]}
Every text is scored on its own by each frozen model; class probabilities are averaged (equal weights unless a member has "weight"), then the fixed class bias is added in log space.
"""
import argparse, gc, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from common import sha256
from make_zip import validate, write_zip
from train import Packed, predict


def pack(test, out, model):
    if not out.exists():
        here = Path(__file__).resolve().parent
        subprocess.run([sys.executable, str(here / 'pack.py'), 'test', test, str(out)], check=True, env=dict(os.environ, R10_MODEL=model))


def encoder(m, test, out, dev, k):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification
    d = Path(m['dir']).resolve(); pack(test, out / f'packed_{k}.npz', str(d)); w = d / 'model_fp16.safetensors'
    half = dev.type == 'mps'
    net = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(d), attn_implementation='sdpa', dtype=torch.float16 if half else torch.float32)
    r = net.load_state_dict(load_file(w) if half else {n: v.float() for n, v in load_file(w).items()}, strict=False, assign=half)
    assert not r.missing_keys and not r.unexpected_keys, r
    data = Packed(str(out / f'packed_{k}.npz'), 510)
    return data.z['record_id'], predict(net.to(dev), data, np.arange(len(data.offsets) - 1), dev, dev.type == 'cuda', bs=32), sha256(w)


def llm(m, test, out, dev, k):
    import train_llm as T
    d = Path(m['dir']).resolve(); pack(test, out / f'packed_{k}.npz', m['base'])
    net = T.Detector(m['base'], 16, 32, dev, torch.bfloat16); par = net.trained(); c = torch.load(d / 'lora.pt', map_location='cpu')
    assert set(c) == set(par)
    with torch.no_grad():
        for n, p in par.items(): p.copy_(c[n])
    data = Packed(str(out / f'packed_{k}.npz'), m['window'])
    return data.z['record_id'], T.predict(net, data, np.arange(len(data.offsets) - 1), dev, 4 if m['window'] > 767 else 8, 4)[0], sha256(d / 'lora.pt')


def probs(m, test, out, dev, k):
    """A member that was scored on another machine with this same script: its probs.npz and the position of the member in it."""
    e = np.load(m['dir']); return e['record_id'], e['members'][m['index']], sha256(m['dir'])


def main():
    ap = argparse.ArgumentParser()
    for k in ('test', 'system', 'out'): ap.add_argument(k)
    ap.add_argument('--name', default='coling-task1.zip'); ap.add_argument('--device', default='auto'); a = ap.parse_args()
    cfg = json.loads(Path(a.system).read_text()); here = Path(__file__).resolve().parent
    cfg['members'] = [dict(m, dir=str(here / m['dir'])) for m in cfg['members']]  # member folders are relative to this script
    out = Path(a.out); out.mkdir(parents=True)  # refuses an existing directory
    dev = torch.device(a.device if a.device != 'auto' else 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    P, info, ids = [], [], None
    for k, m in enumerate(cfg['members']):
        t = time.time(); r, p, h = dict(encoder=encoder, llm=llm, probs=probs)[m['kind']](m, a.test, out, dev, k)
        assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=2e-3) and (ids is None or (r == ids).all())
        ids = r; P.append(p); info.append(dict(m, sha256=h, minutes=round((time.time() - t) / 60, 2)))
        gc.collect(); torch.mps.empty_cache() if dev.type == 'mps' else torch.cuda.empty_cache() if dev.type == 'cuda' else None
    q = np.average(P, 0, weights=[m.get('weight', 1) for m in cfg['members']]); s = np.log(q + 1e-9) + np.array(cfg['bias'], float)
    np.savez(out / 'probs.npz', probs=q, members=np.stack(P), record_id=ids)
    write_zip(ids.tolist(), s.argmax(1), out / a.name)
    v = validate(out / a.name, a.test) | dict(members=info, bias=cfg['bias'], device=str(dev), torch=torch.__version__)
    (out / 'validation.json').write_text(json.dumps(v, indent=2)); print(json.dumps(v))


if __name__ == '__main__':
    main()
