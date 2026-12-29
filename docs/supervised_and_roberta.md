# Supervised models and RoBERTa: working notes

Training the supervised BERT-base models and the RoBERTa models with the authors' original code. Most of these runs use a batch of 512, which does not fit on a Kaggle T4 without extra care, so the memory recipe comes first.

## Status

| Piece | State |
| --- | --- |
| Batch-512 memory test (`notebooks/memory_test.ipynb`, part 1) | done |
| 100 training steps at batch 512 in the original environment (part 2) | done |
| Batch-512 memory recipe | done: two GPUs, 256 each, with gradient checkpointing |
| Report skeleton, section stubs, references | done |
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

- **Batch-512 recipe: two GPUs with 256 each (DDP), plus gradient checkpointing.** It is the setting for every batch-512 run in this lane:

  ```bash
  bash scripts/train_orig.sh <model> <mode> <seed> --nproc 2 --grad_checkpointing
  ```

  DDP alone runs out of memory. One GPU with checkpointing also fits, but each step takes 1.7 times as long, and Kaggle counts a two-GPU session's hours once, so two GPUs also use less of the quota. In the result file: `per_device_batch` 256, `num_gpus` 2, `grad_checkpointing` true.
- **RoBERTa needs a short check first.** Only BERT-base was tested in the original environment. RoBERTa-base needs about as much memory in the memory test, so it should fit. RoBERTa-large must pass a 20-step check before its go or no-go.
- **RoBERTa-large rule.** Go only if all base runs are done at the end of Day 8 and at least 15 GPU-hours are left. Otherwise no-go.
- **RoBERTa-base seeds.** Any seed not finished by the end of Day 8 is dropped, and the row says how many runs it has.

## Numbers

### Memory test, Kaggle's normal environment

One Tesla T4, torch 2.11.0, transformers 5.20.2, 32 tokens, fp16. A "16 GB" T4 has 14.56 GB that programs can use (1 GB = 2^30 bytes here), and "fits" means fits in that. "One pass" is one forward and one backward. "Training" is three full steps with the AdamW optimizer, which stores two extra numbers per weight. Batch 256 is one GPU's share when two GPUs split the 512. Copying gradients between two GPUs takes some more memory, which this test does not include.

| Model | Mode | Batch on the GPU | Checkpointing | One pass, peak GB | Training, peak GB | Fits | Seconds per step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bert-base-uncased | unsup | 512 | no | out of memory | out of memory | no |  |
| bert-base-uncased | unsup | 512 | yes | 6.17 | 6.18 | yes | 1.77 |
| bert-base-uncased | unsup | 256 | no | 11.58 | 11.58 | yes | 0.83 |
| bert-base-uncased | unsup | 256 | yes | 5.56 | 6.38 | yes | 1.01 |
| bert-base-uncased | sup | 512 | no | out of memory | out of memory | no |  |
| bert-base-uncased | sup | 512 | yes | 8.31 | 8.31 | yes | 2.82 |
| bert-base-uncased | sup | 256 | no | out of memory | out of memory | no |  |
| bert-base-uncased | sup | 256 | yes | 7.38 | 8.20 | yes | 1.62 |
| roberta-base | unsup | 512 | no | out of memory | out of memory | no |  |
| roberta-base | unsup | 512 | yes | 6.24 | 7.17 | yes | 1.89 |
| roberta-base | unsup | 256 | no | 11.64 | 12.58 | yes | 0.83 |
| roberta-base | unsup | 256 | yes | 5.62 | 6.55 | yes | 1.05 |
| roberta-base | sup | 512 | no | out of memory | out of memory | no |  |
| roberta-base | sup | 512 | yes | 8.37 | 9.30 | yes | 2.99 |
| roberta-base | sup | 256 | no | out of memory | out of memory | no |  |
| roberta-base | sup | 256 | yes | 7.44 | 8.37 | yes | 1.69 |
| roberta-large | unsup | 512 | no | out of memory | out of memory | no |  |
| roberta-large | unsup | 512 | yes | 10.51 | 13.16 | yes | 5.95 |
| roberta-large | unsup | 256 | no | out of memory | out of memory | no |  |
| roberta-large | unsup | 256 | yes | 8.93 | 11.58 | yes | 3.30 |
| roberta-large | sup | 512 | no | out of memory | out of memory | no |  |
| roberta-large | sup | 512 | yes | out of memory | out of memory | no |  |
| roberta-large | sup | 256 | no | out of memory | out of memory | no |  |
| roberta-large | sup | 256 | yes | 11.73 | out of memory | one pass only |  |

- **Without checkpointing, 512 on one T4 never fits,** for any of the three models.
- **With checkpointing, 512 on one T4 fits,** except for supervised RoBERTa-large.
- **Supervised RoBERTa-large is the tight one.** Even at 256 per GPU with checkpointing, one pass fits (11.73 GB) but a full training step runs out of memory.

### 100 training steps in the original environment

`scripts/train_orig.sh bert-base sup 42 --max_steps 100` on Kaggle T4s, Python 3.8, torch 1.7.1, transformers 4.2.1, code at commit `6292cf0`. These are checks, not results.

| Setup | 100 steps done | Peak GB per GPU | Seconds per step | Time for 100 steps | Similarity table | Loss, first and last 10 steps |
| --- | --- | --- | --- | --- | --- | --- |
| Two GPUs, 256 each | no, out of memory in step 1 | | | | | |
| Two GPUs, 256 each, checkpointing | yes | 4.66 | 6.18 | 10.2 min | 512 x 1024 | 2.97, 1.00 |
| One GPU, 512, checkpointing | yes | 6.87 | 10.54 | 17.6 min | 512 x 1024 | 3.02, 1.05 |

The similarity table is 512 x 1024 on each GPU: every sentence is compared with all 512 candidate matches and all 512 hard negatives. So splitting the batch over two GPUs keeps all the negatives.

## Shared outputs

- `report/README.md`: how the report is put together. `report/references.md`: full credits.

## Problems

- **Checkpointed steps are slow in the original environment.** A step takes 6.18 s, against 1.62 s for the same batch per GPU in the memory test with current libraries. A likely reason: PyTorch 1.7.1 recomputes the checkpointed layers in full precision instead of fp16. Its `torch/utils/checkpoint.py` does not switch fp16 back on for the recomputation; version 1.8.0 does. The gradients are still correct, only slower to compute. How much of the gap this explains has not been measured.
- **Time per supervised BERT-base run, projected:** 1,617 steps at 6.18 s is 2.8 h, and 12 evaluations at 113.5 s (measured in `docs/original_code.md`) add 0.4 h, so about 3.2 h per seed and 9.5 h for three. The six RoBERTa-base runs come on top, so the week's 30 GPU-hours will be tight unless the steps get faster.
- **A warning that is harmless here.** After training, the log says "None of the inputs have requires_grad=True. Gradients will be None". It comes from the final evaluation, which needs no gradients. If it ever shows up before "Training completed", the encoder is not learning and the run is invalid.
