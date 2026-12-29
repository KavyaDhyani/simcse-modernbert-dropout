# Supervised models and RoBERTa: working notes

Training the supervised BERT-base models and the RoBERTa models with the authors' original code. Most of these runs use a batch of 512, which does not fit on a Kaggle T4 without extra care, so the memory recipe comes first.

## Status

| Piece | State |
| --- | --- |
| Batch-512 memory test (`notebooks/memory_test.ipynb`, part 1) | pending |
| 100 training steps at batch 512 in the original environment (part 2) | pending |
| Batch-512 memory recipe | pending |
| Report skeleton, section stubs, references | in progress |
| Supervised BERT-base, seeds 42, 43, 44 | not started |
| Unsupervised RoBERTa-base, seeds 42, 43, 44 | not started |
| Supervised RoBERTa-base, seeds 42, 43, 44 | not started |
| RoBERTa-large, unsupervised and supervised, seed 42 | optional; go or no-go at the end of Day 8 |

## The runs

Settings are the paper's (Table A.1), already filled in by `scripts/train_orig.sh`. All runs use dropout 0.1, max length 32, temperature 0.05, fp16, and an STS-B development score every 125 steps to pick the best checkpoint.

| Run names | Batch | Learning rate | Epochs | Scored with pooler | Paper's average |
| --- | --- | --- | --- | --- | --- |
| `bert-base_sup_p0.1_orig_seed{42,43,44}` | 512 | 5e-5 | 3 | `cls` | 81.57 |
| `roberta-base_unsup_p0.1_orig_seed{42,43,44}` | 512 | 1e-5 | 1 | `cls_before_pooler` | 76.57 |
| `roberta-base_sup_p0.1_orig_seed{42,43,44}` | 512 | 5e-5 | 3 | `cls` | 82.52 |
| `roberta-large_unsup_p0.1_orig_seed42` (optional) | 512 | 3e-5 | 1 | `cls_before_pooler` | 78.90 |
| `roberta-large_sup_p0.1_orig_seed42` (optional) | 512 | 1e-5 | 3 | `cls` | 83.76 |

A row counts as reproduced when our mean is within 1.0 point of the paper's average.

## Contracts these runs follow

- **Run names:** `<model>_<mode>_<dropout>_<code>_seed<seed>`.
- **Results:** one JSON per run in `results/runs/`, checked with `python eval/validate_result.py <file>` before it is pushed. `hparams` records the batch per GPU, the number of GPUs and whether gradient checkpointing was on.
- **Test sets are never used to choose anything.** Checkpoints are picked on the STS-B development split only.
- **The batch size stays at 512.** The other sentences in the batch are the negatives in the loss, so a smaller batch would be a different experiment. If GPU time runs short, seeds are cut instead.
- **Not in git:** model weights, unpacked data, notebook outputs.

## Decisions

- **RoBERTa-large rule.** Go only if all base runs are done at the end of Day 8 and at least 15 GPU-hours are left. Otherwise no-go.
- **RoBERTa-base seeds.** Any seed not finished by the end of Day 8 is dropped, and the row says how many runs it has.

## Numbers

Pending: the memory test and the training check.

## Shared outputs

- `report/README.md`: how the report is put together. `report/references.md`: full credits.

## Problems

None yet.
