"""One command: a test file with id/text records -> validated submission ZIP. Nothing is uploaded.

  python make_zip.py <test.json> <model dir with model_fp16.safetensors + config.json> <new output dir> [--name x.zip] [--device auto]
Each text is tokenized, cut to at most 4 windows, scored and labelled on its own with frozen weights.
"""
import argparse, json, os, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
from common import sha256

NAME = 'prediction.json'


def strict(pairs):
    assert len(pairs) == len(dict(pairs)), 'duplicate key'
    return dict(pairs)


def validate(zpath, src):
    """Checks of the archive."""
    with zipfile.ZipFile(zpath) as z:
        assert z.namelist() == [NAME] and z.testzip() is None
        m = z.infolist()[0]
        assert not m.is_dir() and not m.flag_bits & 1
        body = z.read(m)
    pred = json.loads(body.decode('utf-8'), object_pairs_hook=strict)
    rows = json.loads(Path(src).read_bytes())
    assert type(pred) is list and len(pred) == len(rows) > 0 and len({a['id'] for a in pred}) == len(rows)
    for a, r in zip(pred, rows, strict=True):
        assert set(a) == {'id', 'label'} and type(a['label']) is int and a['label'] in (0, 1, 2)
        assert type(a['id']) is type(r['id']) and a['id'] == r['id']
    return dict(records=len(rows), crc_ok=True, root_only_prediction_json=True, exact_keys=True, unique_ids=True,
                exact_order=True, integer_labels_0_1_2=True, zip_sha256=sha256(zpath), input_sha256=sha256(src))


def write_zip(ids, labels, zpath):
    body = json.dumps([dict(id=i, label=int(l)) for i, l in zip(ids, labels, strict=True)], ensure_ascii=False,
                      separators=(',', ':'), allow_nan=False).encode()
    e = zipfile.ZipInfo(NAME, (2026, 12, 22, 0, 0, 0))
    e.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(zpath, 'w') as f:
        f.writestr(e, body)


def main():
    ap = argparse.ArgumentParser()
    for k in ('test', 'model', 'out'):
        ap.add_argument(k)
    ap.add_argument('--name', default='coling-task1.zip')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--batch', type=int, default=32)
    a = ap.parse_args()
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification
    from train import Packed, predict
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True)  # refuses an existing directory
    here = Path(__file__).resolve().parent
    env = dict(os.environ)
    if (Path(a.model) / 'tokenizer.json').exists():  # offline: tokenizer shipped next to the weights
        env['R10_MODEL'] = str(Path(a.model).resolve())
    subprocess.run([sys.executable, str(here / 'pack.py'), 'test', a.test, str(out / 'packed.npz')], check=True, env=env)
    dev = a.device if a.device != 'auto' else 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    dev = torch.device(dev)
    w = Path(a.model) / 'model_fp16.safetensors'
    half = dev.type == 'mps'  # stay in half precision there: no 32-bit copy in memory
    model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(a.model), attn_implementation='sdpa', dtype=torch.float16 if half else torch.float32)
    missing = model.load_state_dict(load_file(w) if half else {k: v.float() for k, v in load_file(w).items()}, strict=False, assign=half)
    assert not missing.missing_keys and not missing.unexpected_keys, missing
    model.to(dev)
    data = Packed(str(out / 'packed.npz'), 510)
    p = predict(model, data, np.arange(len(data.offsets) - 1), dev, dev.type == 'cuda', bs=a.batch)
    assert np.isfinite(p).all()
    np.savez(out / 'probs.npz', probs=p, record_id=data.z['record_id'])
    write_zip(data.z['record_id'].tolist(), p.argmax(1), out / a.name)
    v = validate(out / a.name, a.test) | dict(model_sha256=sha256(w), device=str(dev), torch=torch.__version__, minutes=round((time.time() - t0) / 60, 2))
    (out / 'validation.json').write_text(json.dumps(v, indent=2))
    print(json.dumps(v))


if __name__ == '__main__':
    main()
