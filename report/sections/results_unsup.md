# Unsupervised BERT-base and the dropout curve

All scores are Spearman correlation x 100 (see the evaluation section). Test scores are on the seven STS test sets. The development score ("dev") is on the development split of STS-B, which chooses the checkpoint of each run.

## Reproduction with the authors' code

We trained unsupervised BERT-base with the authors' code, settings and data, in the library versions they used, with three seeds.

| | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | Average | Average without STS-B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Seed 42 | 67.88 | 79.74 | 72.06 | 79.53 | 77.21 | 76.63 | 70.99 | 74.86 | 74.57 |
| Seed 43 | 65.10 | 77.76 | 70.68 | 79.77 | 77.28 | 75.90 | 69.98 | 73.78 | 73.43 |
| Seed 44 | 67.42 | 81.18 | 72.70 | 79.01 | 76.61 | 75.85 | 70.96 | 74.82 | 74.65 |
| Mean | 66.80 | 79.56 | 71.81 | 79.44 | 77.03 | 76.13 | 70.64 | **74.49** | 74.22 |
| Standard deviation | 1.49 | 1.72 | 1.03 | 0.39 | 0.37 | 0.44 | 0.57 | 0.61 | 0.68 |
| Paper | 68.40 | 82.41 | 74.38 | 80.91 | 78.56 | 76.85 | 72.23 | 76.25 | 76.15 |
| Difference | -1.60 | -2.85 | -2.57 | -1.47 | -1.53 | -0.72 | -1.59 | -1.76 | -1.93 |

**This row is not reproduced.** The mean is 74.49 (standard deviation 0.61, 3 seeds), 1.76 points below the paper, and our limit is 1.0. No single seed reaches the limit either: the best one scores 74.86. Our mean is lower on all seven test sets, by 0.72 (STS-B) to 2.85 (STS13) points. Without STS-B, whose development split chose the checkpoints, the gap is 1.93 points, so it is not limited to that test set. The development score is lower as well: 81.48 against the paper's 82.5.

We ruled out the data (the training file has the same SHA-256 checksum as the authors'), the settings (those of the authors' example script), the scoring (it gives exactly 76.25 for the authors' released model) and the checkpoint choice (every run keeps its best development checkpoint). The same environment also reproduces supervised BERT-base (81.61 against 81.57; see Supervised models and RoBERTa), so it is not broken in general. The authors' scripts use the library's default seed, and the authors note in their code repository that seeds and hardware change the result, so chance is one possible explanation. The next subsection points to a second one.

## The same model trained with current libraries

To run ModernBERT, the authors' code had to be moved to current library versions (our port; see the ModernBERT section). We trained unsupervised BERT-base with the port, with the same settings and on the same kind of GPU. The same seed number gives different runs in the two versions, because the sentence order and the dropout masks are drawn differently. We therefore compare means.

| | Seed 42 | Seed 43 | Seed 44 | Mean | Standard deviation | Mean minus paper |
| --- | --- | --- | --- | --- | --- | --- |
| Test average, original code | 74.86 | 73.78 | 74.82 | 74.49 | 0.61 | -1.76 |
| Test average, port | 76.50 | 75.76 | 76.33 | **76.20** | 0.39 | -0.05 |
| Dev, original code | 82.00 | 81.05 | 81.39 | 81.48 | 0.48 | -1.02 |
| Dev, port | 82.84 | 81.38 | 83.86 | 82.69 | 1.25 | +0.19 |

- **The port matches the paper, and it scores 1.71 points above the original code.** Every port run is above every run of the original code. With three runs each the size of the gap is uncertain: the 95% confidence interval is 0.5 to 3.0 points (Welch's t-test, p = 0.02).
- **Seeds 43 and 44 are a fair check.** We ran them because seed 42 of the port had scored high, and we decided beforehand to report the mean whatever it would be. These two seeds alone are still 1.56 points above the original code.
- **We have not found the cause.** The known differences between the two versions, such as the random-number streams, the optimizer's handling of a small constant and the attention implementation, are listed in `simcse_port/CHANGES.md`. None of them should matter this much. The type of GPU is not the cause, since both versions ran on T4s.
- **What follows.** The reproduction result stays that of the original code, not reproduced; the port is our own update of that code, so it is reported next to the result and does not replace it. ModernBERT is compared with BERT-base trained with the port, so that only the model changes.

## The dropout curve

One run (seed 42) per setting with the original code, scored on the STS-B development split like the paper's Table 3. The test averages are given for information only; settings are compared on dev.

| Dropout | Dev, paper | Dev, ours | Difference | Test average, ours |
| --- | --- | --- | --- | --- |
| 0.0 | 71.1 | 69.43 | -1.67 | 59.16 |
| 0.01 | 72.6 | 74.83 | +2.23 | 67.61 |
| 0.05 | 81.1 | 81.85 | +0.75 | 73.78 |
| 0.1 | 82.5 | 82.00 | -0.50 | 74.86 |
| 0.15 | 81.4 | 82.46 | +1.06 | 76.95 |
| 0.2 | 80.5 | 82.31 | +1.81 | 76.96 |
| 0.5 | 71.0 | 70.47 | -0.53 | 63.83 |
| 0.1, same mask for both copies | 43.6 | 49.10 | +5.50 | 45.15 |

- **The shape matches the paper.** No dropout (69.43) and heavy dropout (70.47) are both about 12 points below the middle of the curve.
- **We cannot name a best rate.** The paper's curve peaks at 0.1. Ours is highest at 0.15, but the rates from 0.05 to 0.2 all lie within 0.61 points on dev, while three seeds at 0.1 alone differ by up to 0.95. Showing that one rate is best would need several runs per setting.
- **Sharing one mask gives by far the lowest score,** 49.10. Dropout is still active in that run, but both copies get the same noise, so the two vectors are identical. This supports the paper's claim that the gain comes from the difference between the two masks, not from dropout as such. Our score is 5.50 points above the paper's, the largest difference in the table; both are single runs.
- **Test averages do not decide the rate.** At 0.15 and 0.2 the test averages are 76.95 and 76.96, against 74.86 for seed 42 at 0.1, while the dev scores are within 0.5 points of each other. With one run per setting we cannot tell whether this comes from the rate or from chance, and choosing by test score would mean tuning on the test set.

