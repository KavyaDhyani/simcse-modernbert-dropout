# Environment for the port (Kaggle's own Python)

The port runs on the packages already in Kaggle's image. Only `prettytable` is added, for the evaluation script.

## Steps

In a Kaggle notebook with *GPU T4 x2* and the internet on:

```bash
pip install -q prettytable
bash data/unpack.sh simcse_port                                  # training and test data, with checksums
bash scripts/train_port.sh bert-base unsup 42                    # one full training run
bash scripts/train_port.sh modernbert-base unsup 42 --dropout_p 0.1
```

`notebooks/train_port.ipynb` does all of this, with the code from an attached Kaggle dataset or from the repository. With `CHECK_ONLY = True` it runs only the smoke tests.

## Keep in mind

- transformers must be 4.48 or newer, the first version with ModernBERT.
- Pin the notebook to its environment (*Notebook options → Environment*), so every run uses the same versions. The notebook prints them; they go in `requirements-port.txt`.
- One process must see one GPU. `train_port.sh` takes care of this. Two single-GPU runs can share a T4 x2 session, and the notebook does that.
- ModernBERT always needs `--dropout_p`, because its released config has every rate at 0.0. The script refuses to start without it.
- The T4 has no bfloat16 and cannot run FlashAttention 2, so runs use fp16 (or full precision) and SDPA attention.
