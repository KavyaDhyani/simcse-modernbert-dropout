# Original code: working notes

Running the authors' 2021 SimCSE code in the old library versions it was written for, with two options added for the dropout experiments.

## Status

| Piece | State |
| --- | --- |
| `simcse_orig/`, the authors' code | done |
| Python 3.8 environment | done |
| `scripts/train_orig.sh` | done |
| `notebooks/train_orig.ipynb` | done |
| Timing and smoke checkpoint | done |
| Batch 512 on two GPUs | works with `--grad_checkpointing`; out of memory without it |
| Dropout options, `--dropout_p` and `--same_dropout_mask` | done |
| Unsupervised BERT-base, seeds 42, 43, 44 | running |
| Dropout curve, seed 42: 0.0, 0.01, 0.05 | running |
| Dropout curve, seed 42: 0.15, 0.2, 0.5, same mask | not started |

## Decisions

- **The authors' code does what it always did unless a dropout option is given.** It is their repository at commit `102d450`. `simcse_orig/CHANGES.md` lists the files left out, the two added options and how they were checked.
- **Evaluation every 125 steps.** The paper's appendix says 250, but the authors' published scripts use 125, and we follow the scripts.
- **One process sees one GPU.** On a two-GPU machine the Hugging Face Trainer would otherwise turn batch 64 into 128 without an error. `--nproc 2` starts one process per GPU and splits the batch instead.
- **The authors' full evaluation is kept,** although most of a run's time goes into it (see the table below).
- **Two runs side by side, one per GPU.** Kaggle counts a two-GPU session's hours once, so this halves the GPU hours. Each run has its own copy of the code and data folders and sees one GPU, so the experiment is the same as a run on its own.
- **Seeds 42, 43 and 44.** The authors' scripts set no seed, so they use the Trainer's default, 42.
- **Scoring works on a copy of the checkpoint,** because the authors' converter overwrites the files it is given.

## Numbers

The authors' released model `princeton-nlp/unsup-simcse-bert-base-uncased`, scored in this environment (Spearman x 100; the same on CPU at commit `e0cf44b` and on a T4 at `d9b4070`):

| | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | Average |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper | 68.40 | 82.41 | 74.38 | 80.91 | 78.56 | 76.85 | 72.23 | 76.25 |
| Ours | 68.40 | 82.41 | 74.38 | 80.91 | 78.56 | 76.85 | 72.23 | 76.25 |

So the environment, the test data and the scoring match the paper. This checks scoring only, not training.

Short unsupervised BERT-base runs on one Kaggle T4 (batch 64, seed 42, commit `d9b4070`). These are checks, not results:

| Run | STS-B dev | Average of 7 test sets |
| --- | --- | --- |
| 20 steps | 44.32 | not scored |
| 200 steps (smoke checkpoint) | 63.33 | 57.19 |
| 500 steps | 68.38 | not scored |
| Paper, full run (15,625 steps) | 82.5 | 76.25 |

Time for one full unsupervised BERT-base run on one T4, projected from those runs:

| Part | Time |
| --- | --- |
| 15,625 training steps at 3.38 steps per second | 1.3 h |
| 126 evaluations with saving, about 76 s each | 2.6 h |
| The authors' 7 classification tasks after training | about 0.2 h |
| **Total** | **about 4.1 h** |

The authors' trainer repeats the last evaluation when training ends, which is why there are 126 and not 125. Most of the time is evaluation. Each one encodes the train, dev and test splits of STS-B and SICK-R, 18,555 sentence pairs, but only the 2,000 dev pairs are used to choose the best checkpoint.

Two runs side by side do not slow each other down. With 250 steps and 3 evaluations each, they took 292 s and 272 s. The single-run numbers above predict about 302 s.

## Shared outputs

- **Smoke checkpoint:** unsupervised BERT-base after 200 steps, in the authors' own format (before `simcse_to_huggingface.py`). It is a private Kaggle dataset named *SimCSE smoke checkpoint*. In this environment it scores 57.19 on average with `cls_before_pooler`, so another evaluation tool can be compared against that number.

## Problems

- **Python crashed after training had finished.** On Python 3.9 every short test run saved its results and then ended with a segmentation fault: PyTorch 1.7.1's gradient thread is still closing while Python shuts down ([pytorch issue 50014](https://github.com/pytorch/pytorch/issues/50014)). With the same packages, 16 of 16 short CPU runs crashed on Python 3.9 and 0 of 16 on Python 3.8, with the same training losses. The environment therefore uses Python 3.8.
- **Batch 512 runs out of memory on two T4s.** `train_orig.sh bert-base sup 42 --nproc 2` starts correctly (512 = 2 x 256) but fails in the first step, in the similarity line of `cl_forward` (`models.py`, line 194). The encoder had already filled 12.9 of 14.6 GB. PyTorch 1.7.1's cosine similarity then compares all 512 x 512 pairs at 768 numbers each, which needs another 768 MB at once. The optimizer has not even stored its own values yet at that point. Lowering the batch size would change the experiment, so `train_orig.sh` has the option `--grad_checkpointing` instead. With it, 20 supervised steps at 2 x 256 ran at 7.0 GB per GPU (as `nvidia-smi` shows it) and about 5.1 s per step. A longer check of 100 steps, in `docs/supervised_and_roberta.md`, measured 6.18 s per step, so plan with that: about 3.2 h for a full supervised BERT-base run (1,617 steps) on two T4s.
- **Gradient checkpointing gives the same gradients, but not the same first steps under fp16.** In full precision, one batch gave identical gradients with and without it, so the dropout masks are recomputed correctly, and 20 training steps gave identical losses. Under fp16 the losses differ from step 2 on. PyTorch 1.7.1 recomputes the checkpointed layers in full precision (`torch/utils/checkpoint.py` does not restore autocast until 1.8), so gradients do not overflow. Without checkpointing they overflow at the starting loss scale, and the trainer skips the first few updates until the scale has dropped. In a full run this is a handful of steps out of more than a thousand. Use the same setting for every run in a comparison, and record it in `grad_checkpointing`.
