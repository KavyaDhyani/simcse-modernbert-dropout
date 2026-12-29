# Environment for the original code (Kaggle, Python 3.8)

The authors wrote SimCSE for transformers 4.2.1 and PyTorch 1.7.1. Those releases have no builds for the Python that Kaggle runs today, so `simcse_orig/` gets its own Python 3.8 next to it. Kaggle's own packages are not touched.

## Steps

In a Kaggle notebook with *GPU T4 x2* and the internet on:

```bash
bash data/unpack.sh simcse_orig                  # training and test data, with checksums
bash env/setup_orig.sh bert-base                 # environment and model; add roberta-base, roberta-large as needed
bash scripts/train_orig.sh bert-base unsup 42    # one full training run
```

`notebooks/train_orig.ipynb` does all of this, then scores the checkpoint.

## What `setup_orig.sh` does

1. Installs `uv`, a fast package installer that can also fetch a standalone Python.
2. Creates a Python 3.8 environment in `/kaggle/temp/venv-orig` and installs the exact versions in `requirements-orig.txt`.
3. Downloads the pretrained models at fixed revisions into `/kaggle/temp/models/`.
4. Prints the versions and the GPUs PyTorch can see.

## Why these choices

| Choice | Reason |
| --- | --- |
| Python 3.8 | torch 1.7.1 and tokenizers 0.9.4 have no builds after Python 3.9, and on 3.9 torch 1.7.1 can crash when Python exits after training ([pytorch issue 50014](https://github.com/pytorch/pytorch/issues/50014)) |
| torch 1.7.1 from PyPI | This build uses CUDA 10.2, which supports the T4. A P100 also works; newer GPUs do not |
| scipy 1.5.4, numpy 1.19.5 | The authors' `setup.py` asks for scipy below 1.6 and numpy below 1.20 |
| Every other package capped at 2022-04-01 | Stops a newer, incompatible release from slipping in |
| Models downloaded separately, loaded from a folder | transformers 4.2.1's downloader predates how huggingface.co redirects files today; fixed revisions also mean everyone starts from the same weights |

## Sanity check

`CHECK_ONLY = True` in `notebooks/train_orig.ipynb` trains 20 steps, scores the STS-B development set, times 500 steps, keeps a 200-step checkpoint, scores the authors' released model against the paper, and runs 20 steps on two GPUs. The measured numbers are in `docs/original_code.md`.
