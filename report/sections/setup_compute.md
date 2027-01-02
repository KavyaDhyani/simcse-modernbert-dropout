# Setup and compute

What the models were trained on, which code and libraries ran, and what it cost in GPU time. All numbers here come from the working notes in `docs/`, the setup scripts in `env/` and the result files in `results/runs/`.

## Data

We use the SimCSE authors' released files unchanged, because a reproduction needs the same data. All three files are in `data/`, and their SHA-256 sums match the originals.

| File | Contents | Used for |
| --- | --- | --- |
| `wiki1m_for_simcse.txt` | 1,000,000 English Wikipedia sentences | Unsupervised training |
| `nli_for_simcse.csv` | 275,601 rows of `sent0`, `sent1` and `hard_neg` from SNLI and MultiNLI | Supervised training |
| SentEval task data | STS12 to STS16, STS-B and SICK-R, plus the transfer tasks | Testing |

- **One sentence holds a hidden line-break character,** so the authors' code reads 1,000,001 rows instead of 1,000,000. We left it, because the authors trained on the same file.
- **25,990 Wikipedia lines repeat an earlier line,** and no line is empty.
- **Sentences are cut at 32 tokens,** as in the authors' scripts. On a sample of 50,000 Wikipedia sentences that affects about 31% of them.
- **The test sets are never used for training or for choosing a checkpoint.**

## Code and environments

Two code paths are in the repository, and each run records which one produced it.

| | Original code (`simcse_orig/`) | Port (`simcse_port/`) |
| --- | --- | --- |
| Source | The authors' repository at commit `102d450` | The same loss and pooling on current libraries |
| Python | 3.8, in its own environment | The Kaggle notebook's Python |
| Libraries | torch 1.7.1, transformers 4.2.1, scipy 1.5.4, numpy 1.19.5, other packages capped at 2022-04-01 | torch 2.11.0, transformers 5.20.2, numpy 2.1.3, scipy 1.16.3 |
| Used for | Every reproduction row, including all RoBERTa runs | The ModernBERT extension and the BERT-base comparison runs |

- **The original environment exists because the 2021 releases have no builds for current Python.** Python 3.8 is the last version torch 1.7.1 and tokenizers 0.9.4 install on without trouble. `env/setup_orig.sh` installs `uv`, creates the environment at `/kaggle/temp/venv-orig`, and downloads the pretrained models at fixed revisions into `/kaggle/temp/models/`.
- **The authors' code is unchanged apart from two options.** `--dropout_p` and `--same_dropout_mask` were added for the dropout experiments, and `simcse_orig/CHANGES.md` lists every file that differs. The port keeps the authors' loss and pooling and replaces the training loop with the standard `Trainer`; its changes are in `simcse_port/CHANGES.md`.
- **Training runs take the code from the attached private Kaggle dataset** at commit `2d31285`, not from GitHub, so every run of a given commit is the same code.
- **Hardware is a Kaggle `GPU T4 x2` session** with the internet on. Each T4 has 15,360 MiB, of which 14.56 GB is usable by programs.

## Training settings

Settings are the paper's (Table A.1), already filled in by `scripts/train_orig.sh`. Every run uses dropout 0.1, maximum length 32, temperature 0.05 and fp16.

| Run | Batch | Learning rate | Epochs | Scored with | Paper's average |
| --- | --- | --- | --- | --- | --- |
| `bert-base_unsup_p0.1_orig` | 64 | 3e-5 | 1 | `cls_before_pooler` | 76.25 |
| `bert-base_sup_p0.1_orig` | 512 | 5e-5 | 3 | `cls` | 81.57 |
| `roberta-base_unsup_p0.1_orig` | 512 | 1e-5 | 1 | `cls_before_pooler` | 76.57 |
| `roberta-base_sup_p0.1_orig` | 512 | 5e-5 | 3 | `cls` | 82.52 |
| `roberta-large_unsup_p0.1_orig` | 512 | 3e-5 | 1 | `cls_before_pooler` | 78.90 |
| `roberta-large_sup_p0.1_orig` | 512 | 1e-5 | 3 | `cls` | 83.76 |

Unsupervised runs train the encoder with the extra projection layer (`--mlp_only_train`); supervised runs train it too. Dropout is applied to both copies of a sentence, with an independent mask unless `--same_dropout_mask` is given.

## Fitting a batch of 512 on T4 GPUs

The batch size is not a free parameter. The other sentences in a batch are the negatives in the loss, so a smaller batch is a different experiment and the rows would stop being comparable with the paper. The batch therefore stays at 512 for every supervised run and for both RoBERTa unsupervised runs.

Measured on a T4 (`notebooks/memory_test.ipynb`), with the current libraries:

| Model | Mode | Batch per GPU | Checkpointing | Training peak | Fits |
| --- | --- | --- | --- | --- | --- |
| bert-base | unsup | 512 | no | out of memory | no |
| bert-base | unsup | 512 | yes | 7.00 GB | yes |
| bert-base | sup | 512 | no | out of memory | no |
| bert-base | sup | 512 | yes | 9.13 GB | yes |
| roberta-base | unsup | 512 | yes | 7.17 GB | yes |
| roberta-base | sup | 512 | yes | 9.30 GB | yes |
| roberta-large | unsup | 512 | yes | one pass only | no |
| roberta-large | sup | 512 | yes | out of memory | no |
| roberta-large | sup | 256 | yes | one pass only | no |

- **Without checkpointing, 512 never fits on one T4,** for any of the three models.
- **With checkpointing, 512 fits on one T4 for the base models.**
- **RoBERTa-large does not train safely at 512 on one T4,** and the supervised case is tight on two GPUs as well.

The recipe for every batch-512 run is therefore two GPUs with 256 each, using DDP, plus gradient checkpointing:

```bash
bash scripts/train_orig.sh <model> <mode> <seed> --nproc 2 --grad_checkpointing
```

Each result file records it as `per_device_batch` 256, `num_gpus` 2 and `grad_checkpointing` true. A 100-step check in the original environment confirmed it: two GPUs at 256 each with checkpointing finished 100 steps in 10.2 minutes at 4.66 GB per GPU (6.18 s per step), against 17.6 minutes for one GPU at 512 with checkpointing (10.54 s per step), and two GPUs without checkpointing ran out of memory in the first step. The similarity table stays 512 x 1024 on each GPU, so splitting the batch keeps all the negatives.

Checkpointing is not free: a step takes 6.18 s against 1.67 s for the same per-GPU batch without it. A likely reason is that torch 1.7.1 recomputes the checkpointed layers in full precision instead of fp16; version 1.8.0 does not. How much of the gap this explains has not been measured.

## Choosing checkpoints

The STS-B development split decides everything, and the seven test sets decide nothing. Every 125 steps the model is scored on the development pairs, and the best checkpoint is kept and scored once on the test sets at the end. The authors' appendix says 250 steps, but their published scripts use 125, and we follow the scripts. The development score of the chosen checkpoint is in each result file as `stsb_dev_best`.

## GPU time

Kaggle counts a two-GPU session's hours once, so the totals below are session hours, not GPU-hours per card.

| Group of runs | Runs | Hours |
| --- | --- | --- |
| Unsupervised BERT-base, including the eight-point dropout curve | 10 | 37.2 |
| Supervised BERT-base, seeds 42, 43, 44 | 3 | 9.3 |
| RoBERTa-base, unsupervised and supervised, three seeds each | 6 | 16.7 |
| All original-code runs | 19 | 63.2 |
| Port runs so far (BERT-base seeds 42 to 44, ModernBERT at two rates) | 5 | 7.2 |

- **Per-run times, original code:** supervised BERT-base 3.02, 3.02 and 3.24 hours; unsupervised RoBERTa-base 2.62, 2.41 and 2.67; supervised RoBERTa-base 3.33, 2.95 and 2.68.
- **The projection held.** The 100-step check predicted about 3.3 hours per supervised BERT-base seed, and the three runs came in at 3.02 to 3.24.
- **Two runs can share a session.** Each run gets its own copy of the code and data folders and sees one GPU, so two runs side by side are the same experiment as two runs on their own, at half the session hours.
