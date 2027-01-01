# Evaluation: working notes

How every model is scored, and how the scores become tables.

## Status

| Piece | State |
| --- | --- |
| Result format (`results/README.md`, `results/schema.json`) and `eval/validate_result.py` | done |
| `eval/evaluate.py` and `notebooks/evaluate.ipynb` | done |
| Released checkpoints against the paper | done: all six averages within 0.01 |
| Original-code smoke checkpoint | done: same scores as in the original environment |
| ModernBERT checkpoints from the port | done: same development scores as in training |
| Untrained baselines | done |
| `eval/aggregate.py` | done: reproduction, per-task, dropout curve and reference tables |
| Test of sharing a private Kaggle dataset | not started |

## Decisions

- **The scoring is the authors' own.** `eval/evaluate.py` runs the SentEval copy from the SimCSE repository at commit `102d450`. Only the model loading is ours, because the old checkpoints and ModernBERT must both load in current libraries.
- **Checkpoints are converted in memory.** The files stay as they are. Only a prefix at the start of a weight name is dropped, and loading stops with an error if any weight is missing or left over.
- **The paper's "first-last average" is called `avg_static_last`.** It averages the embedding layer with the last layer. The authors' current `avg_first_last` uses the first transformer layer instead, so the two need different names.
- **Short test runs cannot become results.** `evaluate.py` refuses to write a result file for a checkpoint whose `run_info.json` has a tag; `--scores_only` scores it without one.

## Numbers

One Kaggle run on a T4 (commit `e3c9bd0`, torch 2.11.0, transformers 5.20.2, numpy 2.1.3, scipy 1.16.3). All scores per task are in `results/RESULTS.md`.

**Smoke checkpoint** (BERT-base after 200 steps; a test of the evaluation, not a result):

| | Average of 7 | STS-B test | STS-B dev |
| --- | --- | --- | --- |
| Original environment | 57.19 | 52.50 | 63.33 |
| `evaluate.py`, its own conversion | 57.19 | 52.50 | 63.33 |
| `evaluate.py`, after the authors' `simcse_to_huggingface.py` | 57.19 | 52.50 | 63.33 |

**Released models:** the six averages in the paper's Table 5 are matched within 0.01, and every single task within 0.01. Our limit was 0.1.

**Untrained models,** average of 7:

| Pooler | BERT-base | ModernBERT-base |
| --- | --- | --- |
| `avg_static_last` (paper: 56.70 for BERT-base) | 56.70 | 49.83 |
| `avg_first_last` | 60.73 | 51.11 |
| `cls_before_pooler` | 31.39 | 21.38 |

ModernBERT starts lower than BERT with all three poolers, so its gain from SimCSE must be measured from its own untrained score.

**Cross-check of trained runs** (commit `58f66e7`; scored again from the shared checkpoints, pooler `cls_before_pooler`, seed 42):

| Run | STS-B dev in training | STS-B dev here | Average of 7 here |
| --- | --- | --- | --- |
| BERT-base, dropout 0.1, original code | 82.00 | 82.00 | 74.86 |
| ModernBERT-base, dropout 0.0, port | 36.49 | 36.49 | 29.24 |
| ModernBERT-base, dropout 0.1, port | 78.79 | 78.79 | 73.72 |

For the BERT-base run, the average also equals the one measured in the original environment, and no task differs by more than 0.01.

**Time:** 43 minutes for the whole notebook: 16 scorings (one model with one pooler each), four of them with large models.

## Shared outputs

- Result files of the 8 released and 2 untrained models, in `results/runs/`.

## Problems

None yet.
