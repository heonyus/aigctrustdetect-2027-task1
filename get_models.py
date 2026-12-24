"""Downloads the three public base models at the revisions we used, into base/L, base/S and base/W.  python get_models.py [--small]
--small: only the configuration and tokenizer files (enough for the data preparation)."""
import sys
from huggingface_hub import snapshot_download

MODELS = dict(L=('Qwen/Qwen3-8B-Base', '49e3418fbbbca6ecbdf9608b4d22e5a407081db4'),
              S=('mistralai/Ministral-3-8B-Base-2512', 'd4883f9b36aa2e5d775730d3fdba3d30de51a8ef'),
              W=('mistralai/Mistral-Nemo-Base-2407', 'a4477a2f977929a969745b69bbd62e03043551a5'))

for k, (name, revision) in MODELS.items():
    files = ['*.json'] if '--small' in sys.argv else ['*.json', '*.safetensors']
    print(k, snapshot_download(name, revision=revision, local_dir=f'base/{k}', allow_patterns=files, ignore_patterns=['consolidated*', 'tekken*']))
