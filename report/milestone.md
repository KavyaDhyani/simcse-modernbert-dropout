# Milestone: where we stand on 2 January 2027

**In short.** The data is checked and in use, the baselines are run, and the first results are in.

- Supervised BERT-base is reproduced: 81.61 against the paper's 81.57.
- Unsupervised RoBERTa-base is reproduced: 76.51 against the paper's 76.57.
- Supervised RoBERTa-base is reproduced: 82.08 against the paper's 82.52.
- Unsupervised BERT-base is **not** reproduced with the authors' original code: 74.49 against 76.25, and our limit is 1.0 point. Our version of the code for current libraries does reach the paper's score, with 76.20.
- The dropout curve of BERT-base has the same shape as the paper's.
- The first two ModernBERT runs show that dropout matters for that model as well.

| The course asks for | Where we are | Section |
| --- | --- | --- |
| Data cleaned | Done: all files checked, oddities recorded | 1 |
| Baseline run | Done: the authors' released models and the untrained models | 2 |
| A first result | Done: 24 models trained, all 4 main rows complete | 3 |

**The question.** SimCSE trains sentence embeddings by encoding the same sentence twice with different dropout noise (Gao et al., 2021). We reproduce that result. Then we test whether it still holds for ModernBERT, which was pretrained with almost no dropout (Warner et al., 2024).

Scores are Spearman correlation x 100. "Average" is over the 7 STS test sets. "Dev" is the STS-B development set, which is used to choose checkpoints and to compare dropout rates. We count a model as reproduced when the mean of our runs is within 1.0 point of the paper.

## 1. Data

We use the SimCSE authors' files without changing them, because a reproduction needs the same data. So "cleaning" here means checking the files and recording what is odd in them.

| File | Contents | What we checked |
| --- | --- | --- |
| Wikipedia sentences | 1,000,000 sentences, for unsupervised training | SHA-256 matches; no empty lines; 25,990 lines repeat an earlier line |
| NLI triples | 275,601 groups of three sentences, for supervised training | SHA-256 matches; no empty fields, no broken rows, no repeated rows |
| STS test sets | STS12 to STS16, STS-B and SICK-R | SHA-256 matches; the authors' released models get the paper's scores on them |

- **One sentence contains a hidden line-break character.** The original code therefore reads 1,000,001 rows instead of 1,000,000. We left it, because the authors trained on the same file.
- **Long sentences are cut at 32 tokens,** as in the authors' scripts. That affects about 31% of the Wikipedia sentences (our count on a sample of 50,000).
- **The test sets are never used for training or for choosing anything.**

## 2. Baselines

The main baseline is the paper's own numbers. Before training anything, we scored the authors' released models with our evaluation to make sure it can be trusted:

| Released model | Paper | Our scoring |
| --- | --- | --- |
| BERT-base, unsupervised | 76.25 | 76.25 |
| RoBERTa-base, unsupervised | 76.57 | 76.56 |
| RoBERTa-large, unsupervised | 78.90 | 78.90 |
| BERT-base, supervised | 81.57 | 81.58 |
| RoBERTa-base, supervised | 82.52 | 82.51 |
| RoBERTa-large, supervised | 83.76 | 83.76 |

The second baseline is the same models without SimCSE training:

| Untrained model | First-last average | [CLS] vector |
| --- | --- | --- |
| BERT-base | 56.70 (paper: 56.70) | 31.39 |
| ModernBERT-base | 49.83 | 21.38 |

Our unsupervised models are scored with the [CLS] vector. ModernBERT starts lower than BERT, so we measure its gain from its own starting point.

## 3. First results

### Reproduction with the authors' original code

| Model | Paper | Ours (mean) | Spread | Runs | Difference | Within 1.0 |
| --- | --- | --- | --- | --- | --- | --- |
| BERT-base, unsupervised | 76.25 | 74.49 | 0.61 | 3 | -1.76 | **no** |
| BERT-base, supervised | 81.57 | 81.61 | 0.04 | 3 | +0.04 | yes |
| RoBERTa-base, unsupervised | 76.57 | 76.51 | 0.25 | 3 | -0.06 | yes |
| RoBERTa-base, supervised | 82.52 | 82.08 | 0.04 | 3 | -0.44 | yes |
| RoBERTa-large (optional) | 78.90 / 83.76 | pending | | 0 | | pending |

"Spread" is the standard deviation over seeds. Scores for each test set are in [`results/RESULTS.md`](../results/RESULTS.md).

### The same model with our updated code

ModernBERT does not run on the 2021 libraries, so we moved the authors' code to current ones ("the port"). Unsupervised BERT-base, same settings, same kind of GPU:

| | Seed 42 | Seed 43 | Seed 44 | Mean | Spread | Difference from the paper |
| --- | --- | --- | --- | --- | --- | --- |
| Original code | 74.86 | 73.78 | 74.82 | 74.49 | 0.61 | -1.76 |
| Port | 76.50 | 75.76 | 76.33 | 76.20 | 0.39 | -0.05 |

Every run of the port is above every run of the original code. With three runs each, the difference of 1.71 is probably real, but we have not found its cause. We ruled out the data, the settings, the scoring and the type of GPU. Details are in [`docs/original_code.md`](../docs/original_code.md).

### Dropout

Unsupervised training, best dev score, seed 42, one run per setting:

| Dropout | BERT-base, paper | BERT-base, ours | ModernBERT-base, ours |
| --- | --- | --- | --- |
| 0.0 | 71.1 | 69.43 | 36.49 |
| 0.01 | 72.6 | 74.83 | pending |
| 0.05 | 81.1 | 81.85 | pending |
| 0.1 | 82.5 | 82.00 | 78.79 |
| 0.15 | 81.4 | 82.46 | pending |
| 0.2 | 80.5 | 82.31 | pending |
| 0.5 | 71.0 | 70.47 | pending |
| 0.1, same mask for both copies | 43.6 | 49.10 | pending |

The BERT-base runs use the original code, the ModernBERT runs use the port.

- **BERT-base shows the paper's pattern.** Too little and too much dropout both hurt, and giving both copies the same mask is by far the worst.
- **We cannot name a best rate for BERT-base.** The rates from 0.05 to 0.2 lie within 0.61 points, and at 0.1 the seeds alone differ by up to 0.95.
- **Dropout matters for ModernBERT too.** Without it the dev score is 36.49, with 0.1 it is 78.79. These are single runs, and the best rate is still open.

## 4. What did not go as planned

- **Our main unsupervised row misses the paper.** We report it as "not reproduced". The port's better result is shown next to it and does not replace it.
- **The two versions of the code do not agree within 1 point.** The proposal asked for that. The port agrees with the paper (0.05 below), but it is 1.71 above the original code. So we will compare ModernBERT only with BERT-base models trained with the port.
- **We added two runs that were not in the proposal:** seeds 43 and 44 of BERT-base with the port. Seed 42 alone could have been luck. We decided before running them to report the mean whatever it was.
- **A batch of 512 does not fit on one free GPU without help.** We split it over two GPUs and use gradient checkpointing. All negatives in the batch are kept.

## 5. Plan for the rest

| Work | State | Who |
| --- | --- | --- |
| ModernBERT, the other 6 dropout settings | running | Yash |
| ModernBERT at its best rate, seeds 43 and 44 | after the sweep; the rate is chosen on dev only | Yash |
| Port results in the tables; port seed 42 scored with the shared evaluation | next | Aadi |
| Alignment and uniformity analysis, plots | next | Aadi |
| RoBERTa-large | decided at the end of Day 8: all base runs are done, and it needs at least 15 GPU-hours left | Navjeet |
| Introduction, method and unsupervised results sections; report assembly | started | Kavya |
| Report and demo | after the results are frozen | all four |

**The main comparison is fixed in advance:** ModernBERT at its best dropout rate against BERT-base, both trained with the port, 3 seeds each.

**If GPU time runs short,** we drop RoBERTa-large. All base models already have their 3 runs.

## 6. Where everything is

| What | Where |
| --- | --- |
| All result tables | [`results/RESULTS.md`](../results/RESULTS.md) |
| One file per trained or scored model | [`results/runs/`](../results/runs/) |
| Data, checksums, licences | [`data/README.md`](../data/README.md) |
| Notes on the original code, the supervised and RoBERTa runs, the port, and the evaluation | [`docs/`](../docs/) |
| Credits | [`references.md`](references.md) |
