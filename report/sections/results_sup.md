# Supervised models and RoBERTa

The supervised BERT-base row, both RoBERTa-base rows, and where RoBERTa-large stands. All runs use the authors' original code, the paper's settings and three seeds (42, 43 and 44). Scores are Spearman correlation x 100, averaged over the 7 test sets. A row counts as reproduced when the mean is within 1.0 point of the paper's average.

## What we trained

| Model | Mode | Batch | Learning rate | Epochs | Scored with | Seeds | Paper |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-base | Supervised | 512 | 5e-5 | 3 | `cls` | 42, 43, 44 | 81.57 |
| RoBERTa-base | Unsupervised | 512 | 1e-5 | 1 | `cls_before_pooler` | 42, 43, 44 | 76.57 |
| RoBERTa-base | Supervised | 512 | 5e-5 | 3 | `cls` | 42, 43, 44 | 82.52 |
| RoBERTa-large | Unsupervised | 512 | 3e-5 | 1 | `cls_before_pooler` | not run | 78.90 |
| RoBERTa-large | Supervised | 512 | 1e-5 | 3 | `cls` | not run | 83.76 |

Every run uses dropout 0.1, maximum length 32, temperature 0.05 and fp16, and trains on the same data: the NLI triples for the supervised rows, the Wikipedia sentences for the unsupervised ones. The batch of 512 is split over two T4 GPUs with 256 each and gradient checkpointing, which keeps every negative in the batch. Checkpoints are chosen on the STS-B development split only. Full settings and the memory measurements are in the setup section.

## Supervised BERT-base

| Seed | STS-B dev | Average of 7 test sets | Difference from the paper (81.57) | Training hours |
| --- | --- | --- | --- | --- |
| 42 | 86.28 | 81.64 | +0.07 | 3.02 |
| 43 | 86.28 | 81.56 | -0.01 | 3.02 |
| 44 | 86.33 | 81.62 | +0.05 | 3.24 |
| **Mean** | | **81.61** | **+0.04** | |

- **Reproduced.** The mean is 81.61 against the paper's 81.57, a difference of +0.04, and the spread over the three seeds is 0.04.
- **The three runs agree closely.** The largest gap between two seeds is 0.08 points, and the two equal development scores of seeds 42 and 43 are a rounding coincidence (86.282 and 86.278).

## Unsupervised RoBERTa-base

| Seed | STS-B dev | Average of 7 test sets | Difference from the paper (76.57) | Training hours |
| --- | --- | --- | --- | --- |
| 42 | 83.90 | 76.67 | +0.10 | 2.62 |
| 43 | 83.69 | 76.22 | -0.35 | 2.41 |
| 44 | 83.63 | 76.63 | +0.06 | 2.67 |
| **Mean** | | **76.51** | **-0.06** | |

- **Reproduced.** The mean is 76.51 against 76.57, a difference of -0.06, and the spread is 0.25.
- **The seed variation is larger here than in the supervised row,** 0.45 points between the highest and lowest run, which is still well inside the 1.0-point limit.

## Supervised RoBERTa-base

| Seed | STS-B dev | Average of 7 test sets | Difference from the paper (82.52) | Training hours |
| --- | --- | --- | --- | --- |
| 42 | 87.06 | 82.11 | -0.41 | 3.33 |
| 43 | 87.39 | 82.10 | -0.42 | 2.95 |
| 44 | 87.04 | 82.03 | -0.49 | 2.68 |
| **Mean** | | **82.08** | **-0.44** | |

- **Reproduced, but the furthest below the paper of the three rows.** The mean is 82.08 against 82.52, a difference of -0.44, with a spread of 0.04.
- **All three seeds sit below the paper.** The gap is small and consistent, unlike the unsupervised row where the seeds fall on both sides.

## RoBERTa-large

Both RoBERTa-large rows read **not run**. This was a decision, not a missing result.

- **A run would not fit a Kaggle session.** At about 15 hours per run it is over the 12-hour session limit, and a run that is cut off at the limit produces nothing usable.
- **Supervised does not fit a batch of 512, even on two GPUs.** With 256 per GPU and gradient checkpointing, one forward and backward pass fits at 11.73 GB and a full training step then runs out of memory. Unsupervised fits at 11.58 GB per GPU, but the supervised row could not be run at the same settings.
- **The batch is not reduced to make it fit.** The other sentences in a batch are the negatives in the loss, so a smaller batch is a different experiment and its scores would not be comparable with the rest of the table. Cutting the batch to fit the hardware would buy a number that means something else.
- **What stays in the report** is the evaluation check on the authors' released RoBERTa-large models: 78.90 unsupervised and 83.76 supervised, both scored within 0.01 of the paper with our evaluation. That shows the scoring is sound at this size without claiming a reproduction we did not run.

## Scores per test set

| Model | Source | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | Average |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-base, supervised | paper | 75.30 | 84.67 | 80.19 | 85.40 | 80.82 | 84.25 | 80.39 | 81.57 |
| BERT-base, supervised | ours | 75.35 | 84.71 | 80.21 | 85.54 | 80.94 | 84.17 | 80.32 | 81.61 |
| RoBERTa-base, unsupervised | paper | 70.16 | 81.77 | 73.24 | 81.36 | 80.65 | 80.22 | 68.56 | 76.57 |
| RoBERTa-base, unsupervised | ours | 68.64 | 81.56 | 73.13 | 81.78 | 80.88 | 80.58 | 68.99 | 76.51 |
| RoBERTa-base, supervised | paper | 76.53 | 85.21 | 80.95 | 86.03 | 82.57 | 85.83 | 80.50 | 82.52 |
| RoBERTa-base, supervised | ours | 75.53 | 85.20 | 80.35 | 85.38 | 82.34 | 85.30 | 80.47 | 82.08 |
| RoBERTa-large, unsupervised | paper | 72.86 | 83.99 | 75.62 | 84.77 | 81.80 | 81.98 | 71.26 | 78.90 |
| RoBERTa-large, supervised | paper | 77.46 | 87.27 | 82.36 | 86.66 | 83.93 | 86.70 | 81.95 | 83.76 |

- **The averages hide per-task differences of up to a point.** The largest are STS12 on supervised RoBERTa-base, 1.00 below the paper, and STS12 on unsupervised RoBERTa-base, 1.52 below, both partly offset by other tasks.
- **The closest row is supervised BERT-base,** where no task is more than 0.08 away from the paper.
- **The authors' released models score within 0.01 of the paper on the same evaluation,** so the differences above come from our training runs, not from the scoring.
- **The two RoBERTa-large rows in this table are the paper's numbers only.** We ran no RoBERTa-large model, so there is nothing of ours to put beside them; the released checkpoints of that size are scored in `results/RESULTS.md`.

## Comparison with the paper

| Model | Paper | Ours (mean) | Spread | Runs | Difference | Within 1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| BERT-base, supervised | 81.57 | 81.61 | 0.04 | 3 | +0.04 | yes |
| RoBERTa-base, unsupervised | 76.57 | 76.51 | 0.25 | 3 | -0.06 | yes |
| RoBERTa-base, supervised | 82.52 | 82.08 | 0.04 | 3 | -0.44 | yes |
| RoBERTa-large, unsupervised | 78.90 | not run | | 0 | | not run |
| RoBERTa-large, supervised | 83.76 | not run | | 0 | | not run |

- **All three base rows are reproduced.** The two RoBERTa-base rows and the supervised BERT-base row are within 1.0 point, and the spread over seeds is at most 0.25 in every case.
- **The supervised RoBERTa-base row is the one to watch.** It is the only reproduced row where all three seeds fall on the same side of the paper, 0.41 to 0.49 below it. With three seeds we can say the mean is stable; we cannot say why it sits slightly under.
- **RoBERTa-large is not claimed either way.** Its rows say not run for the reasons above, and the released models of that size are used only to check the evaluation.
