#!/usr/bin/env bash
# Build the Python 3.8 environment for simcse_orig/ and download the pretrained models.
#
# Usage: bash env/setup_orig.sh [model ...]        (default: bert-base)
#   models: bert-base, roberta-base, roberta-large
# Environment variables:
#   VENV        where to put the environment   (default /kaggle/temp/venv-orig)
#   MODELS_DIR  where to put the models        (default /kaggle/temp/models)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VENV="${VENV:-/kaggle/temp/venv-orig}"
MODELS_DIR="${MODELS_DIR:-/kaggle/temp/models}"
[ $# -gt 0 ] || set -- bert-base

# 1. A separate Python 3.8: Kaggle's own Python is too new for torch 1.7.1 and tokenizers 0.9.4.
#    Not 3.9: there torch 1.7.1 can crash when Python exits after training (pytorch issue 50014).
python3 -m pip install -q uv
[ -x "$VENV/bin/python" ] || python3 -m uv venv -q --python 3.8 "$VENV"
python3 -m uv pip install -q --python "$VENV/bin/python" --only-binary :all: -r "$HERE/requirements-orig.txt"

# 2. Models are downloaded with Kaggle's current huggingface_hub, at fixed revisions, and then loaded
#    from a folder. transformers 4.2.1's own downloader predates the way huggingface.co redirects today.
#    The folder names must keep "bert" or "roberta", because train.py picks the model class from the path.
mkdir -p "$MODELS_DIR"
for name in "$@"; do
  case "$name" in
    bert-base)     repo=google-bert/bert-base-uncased;  rev=86b5e0934494bd15c9632b12f734a8a67f723594 ;;
    roberta-base)  repo=FacebookAI/roberta-base;        rev=e2da8e2f811d1448a5b465c236feacd80ffbac7b ;;
    roberta-large) repo=FacebookAI/roberta-large;       rev=722cf37b1afa9454edce342e7895e588b6ff1d59 ;;
    *) echo "unknown model: $name" >&2; exit 2 ;;
  esac
  python3 - "$repo" "$rev" "$MODELS_DIR/$name" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, revision, folder = sys.argv[1:]
snapshot_download(repo, revision=revision, local_dir=folder,
                  allow_patterns=["config.json", "pytorch_model.bin", "tokenizer*.json", "vocab.*", "merges.txt"])
PY
  echo "model ready: $MODELS_DIR/$name"
done

# 3. Show what was built.
"$VENV/bin/python" - <<'PY'
import sys, torch, transformers, tokenizers, datasets, scipy, numpy
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| tokenizers", tokenizers.__version__, "| datasets", datasets.__version__, "| scipy", scipy.__version__,
      "| numpy", numpy.__version__)
print("CUDA visible:", torch.cuda.is_available(), "| GPUs:",
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY
