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
| Unsupervised BERT-base, seeds 42, 43, 44 | done: mean 74.49, **1.76 below the paper, outside our 1.0-point limit** |
| The same model with the port, seeds 42, 43, 44 | done: mean 76.20, 0.05 below the paper |
| Dropout curve, seed 42, all eight settings | done: same shape as the paper's curve |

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
| Paper, full run (15,626 steps) | 82.5 | 76.25 |

Time for one full unsupervised BERT-base run on one T4, projected from those runs:

| Part | Time |
| --- | --- |
| 15,626 training steps at 3.38 steps per second | 1.3 h |
| 125 evaluations with saving, about 76 s each | 2.6 h |
| The authors' 7 classification tasks after training | about 0.2 h |
| **Total** | **about 4.1 h** |

The six full runs took 3.5 to 4.3 h. The training file has 1,000,000 lines, but one sentence contains a hidden line-break character and is read as two, so there are 1,000,001 rows and 15,626 steps. Most of the time is evaluation. Each one encodes the train, dev and test splits of STS-B and SICK-R, 18,555 sentence pairs, but only the 2,000 dev pairs are used to choose the best checkpoint.

Two runs side by side do not slow each other down. With 250 steps and 3 evaluations each, they took 292 s and 272 s. The single-run numbers above predict about 302 s.

### Unsupervised BERT-base, three seeds

Full runs at dropout 0.1, commit `86c694e`. STS-B dev chooses the checkpoint; the other columns are test scores.

| | STS-B dev | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | Average |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seed 42 | 82.00 | 67.88 | 79.74 | 72.06 | 79.53 | 77.21 | 76.63 | 70.99 | 74.86 |
| Seed 43 | 81.05 | 65.10 | 77.76 | 70.68 | 79.77 | 77.28 | 75.90 | 69.98 | 73.78 |
| Seed 44 | 81.39 | 67.42 | 81.18 | 72.70 | 79.01 | 76.61 | 75.85 | 70.96 | 74.82 |
| **Mean** | **81.48** | 66.80 | 79.56 | 71.81 | 79.44 | 77.03 | 76.13 | 70.64 | **74.49** |
| Standard deviation | 0.48 | 1.49 | 1.72 | 1.03 | 0.39 | 0.37 | 0.44 | 0.57 | 0.61 |
| Paper | 82.5 | 68.40 | 82.41 | 74.38 | 80.91 | 78.56 | 76.85 | 72.23 | 76.25 |
| Difference | -1.02 | -1.60 | -2.85 | -2.57 | -1.47 | -1.53 | -0.72 | -1.59 | -1.76 |

**By our rule (mean within 1.0 point of the paper) this row is not reproduced.** No seed reaches the limit on its own either.

What we ruled out:

- **Data:** the training file has the same SHA-256 as the one the authors publish.
- **Settings:** batch size, learning rate, evaluation steps, temperature, pooler and fp16 are those of the authors' `run_unsup_example.sh`.
- **Scoring:** the same scoring gives exactly 76.25 for the authors' released model.
- **Checkpoint choice:** in every run the saved model is the one with the best dev score.

Two explanations are left. We have not tested either on its own:

- **Chance.** The authors used one seed, the library's default 42, and say that seeds, hardware and evaluation steps change the result ([SimCSE issue 63](https://github.com/princeton-nlp/SimCSE/issues/63)). Their README adds that they used RTX 3090 GPUs with CUDA 11 and that other devices may give slightly different scores.
  A separate reimplementation trained this model with 50 seeds: mean 75.11, lowest 73.16, highest 76.70 ([simple-simcse](https://github.com/hppRC/simple-simcse)). Our three scores are inside that range.
  Another paper reran it with 5 seeds: 75.74 with a standard deviation of 0.90 ([arXiv 2209.09433](https://arxiv.org/abs/2209.09433)).
- **Something in the old library versions, or in how they run on a T4.** With current libraries the same training reaches the paper's average on the same kind of GPU (next section). So the T4 by itself is not the reason. The old environment is not wrong in general either: it reproduces supervised BERT-base (81.61 against 81.57, `docs/supervised_and_roberta.md`).

### The same model trained with the port

`simcse_port/` trains the same model with the same settings, but with current libraries, also on one T4 per run. The same seed number does not give the same run in the two codebases, because the sentence order and the dropout noise differ. So compare the means, not seed with seed.

| | Seed 42 | Seed 43 | Seed 44 | Mean | Standard deviation | Mean minus paper |
| --- | --- | --- | --- | --- | --- | --- |
| Test average, original code | 74.86 | 73.78 | 74.82 | 74.49 | 0.61 | -1.76 |
| Test average, port | 76.50 | 75.76 | 76.33 | **76.20** | 0.39 | -0.05 |
| STS-B dev, original code | 82.00 | 81.05 | 81.39 | 81.48 | 0.48 | -1.02 |
| STS-B dev, port | 82.84 | 81.38 | 83.86 | 82.69 | 1.25 | +0.19 |

- **The port scores 1.71 points higher on the test average, and the difference is probably real.** Every port run is above every run of the original code. With only three runs each it is not precise: the 95% interval is 0.5 to 3.0 points (Welch's t-test, p = 0.02).
- **Seeds 43 and 44 are a fair check.** We ran them because seed 42 had scored high, and decided beforehand to report the mean whatever it turned out to be. On their own they are still 1.56 points above the original code.
- **We have not found the cause.** The differences we know of are listed in `simcse_port/CHANGES.md`, and none of them should matter this much.
- **The reproduction row stays the original code's: not reproduced.** The port is our own update of that code, so it is reported next to that row and does not replace it.
- **ModernBERT must be compared with BERT-base trained with the port.** Comparing it with the original code's runs would mix the change of model with the change of code.
- **Scoring is not the reason.** For seeds 43 and 44, `eval/evaluate.py` and `simcse_port/evaluation.py` give the same score on every task. Seed 42 has only been scored with the second one so far.

### Dropout curve

One seed (42) per setting, so small differences mean little. The paper's Table 3 is measured on STS-B dev. The first four rows are from commit `86c694e`, the other four from `08d1df1`.

| Dropout | STS-B dev, paper | STS-B dev, ours | Difference | Our test average | Best checkpoint at step |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 71.1 | 69.43 | -1.67 | 59.16 | 14,250 |
| 0.01 | 72.6 | 74.83 | +2.23 | 67.61 | 2,125 |
| 0.05 | 81.1 | 81.85 | +0.75 | 73.78 | 3,000 |
| 0.1 | 82.5 | 82.00 | -0.50 | 74.86 | 5,500 |
| 0.15 | 81.4 | 82.46 | +1.06 | 76.95 | 2,875 |
| 0.2 | 80.5 | 82.31 | +1.81 | 76.96 | 2,125 |
| 0.5 | 71.0 | 70.47 | -0.53 | 63.83 | 1,500 |
| 0.1, same mask for both copies | 43.6 | 49.10 | +5.50 | 45.15 | 14,125 |

- **The shape matches the paper:** too little dropout and too much dropout are both about 12 points worse than the middle.
- **The same-mask run supports the paper's main claim.** With one mask for both copies, the two embeddings are identical and the score drops to 49.10, far below every other setting. So the gain comes from the difference between the two dropout masks, not from dropout as such. Our score is 5.5 points above the paper's, the largest gap in the table.
- **We cannot name a best rate.** The paper's peak is at 0.1. Ours is at 0.15, but 0.05 to 0.2 all lie within 0.61 points on dev, and seeds alone differ by up to 0.95 at dropout 0.1.
- **The test averages are for information only.** Rates are compared on dev, as in the paper. The test averages of 0.15 and 0.2 are about 2 points above the seed 42 run at 0.1, while their dev scores are within 0.5 points of it. One run per setting cannot show whether that is the dropout rate or chance.
- **Training peaks early.** At dropout 0.1 the best checkpoints are at steps 5,000 to 6,000 of 15,626, and the dev score then falls by 1.6 to 4.9 points by the last evaluation. At 0.5 it falls by 8.6 points. Keeping the best checkpoint is therefore an important part of the recipe.

## Shared outputs

- **Seed 42 checkpoint at dropout 0.1:** `bert-base_unsup_p0.1_orig_seed42`, in the authors' own format (before `simcse_to_huggingface.py`), for the analysis and for the comparison with the port. It is the private Kaggle dataset *simcse-ckpt-bert-base-unsup-p0-1-orig-seed42*. Open it through its link, because shared private datasets may not show up in Kaggle's lists. With `cls_before_pooler` it scores 74.86 on average.
- **Trained checkpoints:** all ten are in the outputs of the four private Kaggle notebooks that trained them, under `runs/<run_id>/`.
- **Smoke checkpoint:** unsupervised BERT-base after 200 steps, in the authors' own format (before `simcse_to_huggingface.py`). It is a private Kaggle dataset named *SimCSE smoke checkpoint*. In this environment it scores 57.19 on average with `cls_before_pooler`, so another evaluation tool can be compared against that number.

## Problems

- **Python crashed after training had finished.** On Python 3.9 every short test run saved its results and then ended with a segmentation fault: PyTorch 1.7.1's gradient thread is still closing while Python shuts down ([pytorch issue 50014](https://github.com/pytorch/pytorch/issues/50014)). With the same packages, 16 of 16 short CPU runs crashed on Python 3.9 and 0 of 16 on Python 3.8, with the same training losses. The environment therefore uses Python 3.8.
- **Batch 512 runs out of memory on two T4s.** `train_orig.sh bert-base sup 42 --nproc 2` starts correctly (512 = 2 x 256) but fails in the first step, in the similarity line of `cl_forward` (`models.py`, line 194). The encoder had already filled 12.9 of 14.6 GB. PyTorch 1.7.1's cosine similarity then compares all 512 x 512 pairs at 768 numbers each, which needs another 768 MB at once. The optimizer has not even stored its own values yet at that point. Lowering the batch size would change the experiment, so `train_orig.sh` has the option `--grad_checkpointing` instead. With it, 20 supervised steps at 2 x 256 ran at 7.0 GB per GPU (as `nvidia-smi` shows it) and about 5.1 s per step. A longer check of 100 steps, in `docs/supervised_and_roberta.md`, measured 6.18 s per step, so plan with that: about 3.2 h for a full supervised BERT-base run (1,617 steps) on two T4s.
- **Gradient checkpointing gives the same gradients, but not the same first steps under fp16.** In full precision, one batch gave identical gradients with and without it, so the dropout masks are recomputed correctly, and 20 training steps gave identical losses. Under fp16 the losses differ from step 2 on. PyTorch 1.7.1 recomputes the checkpointed layers in full precision (`torch/utils/checkpoint.py` does not restore autocast until 1.8), so gradients do not overflow. Without checkpointing they overflow at the starting loss scale, and the trainer skips the first few updates until the scale has dropped. In a full run this is a handful of steps out of more than a thousand. Use the same setting for every run in a comparison, and record it in `grad_checkpointing`.
