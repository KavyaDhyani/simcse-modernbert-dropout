# Evaluation: working notes

How every model is scored, and how the scores become tables.

## Status

| Piece | State |
| --- | --- |
| Result format (`results/README.md`, `results/schema.json`) and `eval/validate_result.py` | done |
| `eval/evaluate.py` and `notebooks/evaluate.ipynb` | written; Kaggle check not run yet |
| Released checkpoints against the paper | not started |
| Untrained baselines | not started |
| `eval/aggregate.py` | not started |

## Decisions

- **The scoring is the authors' own.** `eval/evaluate.py` runs the SentEval copy from the SimCSE repository at commit `102d450`. Only the model loading is ours, because the old checkpoints and ModernBERT must both load in current libraries.
- **Checkpoints are converted in memory.** The files stay as they are. Only a prefix at the start of a weight name is dropped, and loading stops with an error if any weight is missing or left over.
- **The paper's "first-last average" is called `avg_static_last`.** It averages the embedding layer with the last layer. The authors' current `avg_first_last` uses the first transformer layer instead, so the two need different names.
- **Short test runs cannot become results.** `evaluate.py` refuses to write a result file for a checkpoint whose `run_info.json` has a tag; `--scores_only` scores it without one.

## Numbers

None yet.

## Shared outputs

None yet.

## Problems

None yet.
