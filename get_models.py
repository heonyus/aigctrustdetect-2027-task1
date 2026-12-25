"""Downloads the three public base models at the revisions we used, into base/L, base/S and base/W.  python get_models.py [--check] [--small]
--check: instead the base models of the two detectors in the check of the reader, into base/E and base/Q.   --small: only the configuration and tokenizer files (enough for the data preparation)."""
import sys
from huggingface_hub import snapshot_download

MODELS = dict(L=('Qwen/Qwen3-8B-Base', '49e3418fbbbca6ecbdf9608b4d22e5a407081db4'),
              S=('mistralai/Ministral-3-8B-Base-2512', 'd4883f9b36aa2e5d775730d3fdba3d30de51a8ef'),
              W=('mistralai/Mistral-Nemo-Base-2407', 'a4477a2f977929a969745b69bbd62e03043551a5'))
CHECK = dict(E=('FacebookAI/xlm-roberta-large', 'c23d21b0620b635a76227c604d44e43a9f0ee389'),
             Q=('Qwen/Qwen3-4B-Base', '906bfd4b4dc7f14ee4320094d8b41684abff8539'))

for k, (name, revision) in (CHECK if '--check' in sys.argv else MODELS).items():
    files = ['*.json'] if '--small' in sys.argv else ['*.json', '*.safetensors']
    print(k, snapshot_download(name, revision=revision, local_dir=f'base/{k}', allow_patterns=files, ignore_patterns=['consolidated*', 'tekken*']))
