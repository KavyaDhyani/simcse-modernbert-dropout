# Supervised models and RoBERTa: working notes

Training the supervised BERT-base models and the RoBERTa models with the authors' original code. Most of these runs use a batch of 512, which does not fit on a Kaggle T4 without extra care, so the memory recipe comes first.

## Status

| Piece | State |
| --- | --- |
| Batch-512 memory test (`notebooks/memory_test.ipynb`, part 1) | done |
| 100 training steps at batch 512 in the original environment (part 2) | done |
| Batch-512 memory recipe | done: two GPUs, 256 each, with gradient checkpointing |
| Report skeleton, section stubs, references | done |
| 20-step rehearsal of the training notebook | done: trains, scores and writes a valid result file |
| Supervised BERT-base, seeds 42, 43, 44 | done: averages 81.64, 81.56 and 81.62, mean 81.61; reproduced |
| Unsupervised RoBERTa-base, seeds 42, 43, 44 | done: averages 76.67, 76.22 and 76.63, mean 76.51; reproduced |
| Supervised RoBERTa-base, seeds 42, 43, 44 | done: averages 82.11, 82.10 and 82.03, mean 82.08; reproduced |
| RoBERTa-large, unsupervised and supervised | not run: about 15 hours per run, over Kaggle's 12-hour session limit, and supervised does not fit batch 512 even on two GPUs |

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
- **The recipe is agreed and fixed.** Every later batch-512 run uses it, so the results stay comparable.
- **Kaggle runs take the code from the attached private dataset** *SimCSE capstone code*, at commit `2d31285`, not from GitHub. Its `scripts/`, `env/` and `simcse_orig/` are the same as on `main`.
- **RoBERTa needs a short check first.** RoBERTa-base passed a 20-step check in the original environment in both modes before its real runs. RoBERTa-large would have taken the same check before any run, and it never got that far because the decision was no-go.
- **RoBERTa-large rule, and its answer.** Go only if all base runs are done at the end of Day 8 and at least 15 GPU-hours are left. The answer is no-go: at about 15 hours per run it is over Kaggle's 12-hour session limit, and supervised does not fit a batch of 512 even on two GPUs. The batch is not reduced to make it fit, because the other sentences in a batch are the negatives in the loss, so a smaller batch would be a different experiment. The released RoBERTa-large models stay in the report as the evaluation check.
- **RoBERTa-base seeds.** Any seed not finished by the end of Day 8 is dropped, and the row says how many runs it has.

## Numbers

### Memory test, Kaggle's normal environment

Run on 2026-12-30 at 19:31 UTC, on one of the two GPUs of a Kaggle *GPU T4 x2* session. `nvidia-smi` in that session: `Tesla T4, 15360 MiB, driver 580.178.04`, twice. torch 2.11.0, transformers 5.20.2, 32 tokens, fp16.

A "16 GB" T4 has 14.56 GB that programs can use (1 GB = 2^30 bytes here), and "fits" means that full training steps fit in that. "One pass" is one forward and one backward. "Training" is three full steps with the AdamW optimizer, which stores two extra numbers per weight. Batch 256 is one GPU's share when two GPUs split the 512. Copying gradients between two GPUs takes some more memory, which this test does not include.

| Model | Mode | Batch on the GPU | Checkpointing | One pass, peak GB | Training, peak GB | Fits | Seconds per step |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bert-base-uncased | unsup | 512 | no | out of memory | out of memory | no |  |
| bert-base-uncased | unsup | 512 | yes | 6.17 | 7.00 | yes | 1.84 |
| bert-base-uncased | unsup | 256 | no | 11.58 | 12.41 | yes | 0.80 |
| bert-base-uncased | unsup | 256 | yes | 5.56 | 6.38 | yes | 1.03 |
| bert-base-uncased | sup | 512 | no | out of memory | out of memory | no |  |
| bert-base-uncased | sup | 512 | yes | 8.31 | 9.13 | yes | 2.91 |
| bert-base-uncased | sup | 256 | no | out of memory | out of memory | no |  |
| bert-base-uncased | sup | 256 | yes | 7.38 | 8.20 | yes | 1.67 |
| roberta-base | unsup | 512 | no | out of memory | out of memory | no |  |
| roberta-base | unsup | 512 | yes | 6.24 | 7.17 | yes | 1.90 |
| roberta-base | unsup | 256 | no | 11.64 | 12.58 | yes | 0.83 |
| roberta-base | unsup | 256 | yes | 5.62 | 6.55 | yes | 1.07 |
| roberta-base | sup | 512 | no | out of memory | out of memory | no |  |
| roberta-base | sup | 512 | yes | 8.37 | 9.30 | yes | 3.08 |
| roberta-base | sup | 256 | no | out of memory | out of memory | no |  |
| roberta-base | sup | 256 | yes | 7.44 | 8.37 | yes | 1.75 |
| roberta-large | unsup | 512 | no | out of memory | out of memory | no |  |
| roberta-large | unsup | 512 | yes | 10.51 | out of memory | one pass only |  |
| roberta-large | unsup | 256 | no | out of memory | out of memory | no |  |
| roberta-large | unsup | 256 | yes | 8.93 | 11.58 | yes | 3.25 |
| roberta-large | sup | 512 | no | out of memory | out of memory | no |  |
| roberta-large | sup | 512 | yes | out of memory | out of memory | no |  |
| roberta-large | sup | 256 | no | out of memory | out of memory | no |  |
| roberta-large | sup | 256 | yes | 11.73 | out of memory | one pass only |  |

- **Without checkpointing, 512 on one T4 never fits,** for any of the three models.
- **With checkpointing, 512 on one T4 fits for the base models.**
- **RoBERTa-large does not train safely at 512 on one T4.** Supervised, not even one pass fits. Unsupervised, one pass fits, but this run ran out of memory in a full step. Two earlier runs of the same case just fitted, at 13.16 GB, so there is no margin.
- **Supervised RoBERTa-large is tight on two GPUs as well.** At 256 per GPU with checkpointing, one pass fits (11.73 GB) but a full training step runs out of memory.

The test ran three times on T4s. All one-pass peaks were identical each time. In the first two runs some training peaks were too low, by the size of the optimizer's memory: the fp16 scaler had skipped every update, so the optimizer never stored anything. The notebook now prevents this, and the table is from the corrected run.

### 100 training steps in the original environment

`scripts/train_orig.sh bert-base sup 42 --max_steps 100` on Kaggle T4s, Python 3.8, torch 1.7.1, transformers 4.2.1, code at commit `6292cf0`. These are checks, not results.

| Setup | 100 steps done | Peak GB per GPU | Seconds per step | Time for 100 steps | Similarity table | Loss, first and last 10 steps |
| --- | --- | --- | --- | --- | --- | --- |
| Two GPUs, 256 each | no, out of memory in step 1 | | | | | |
| Two GPUs, 256 each, checkpointing | yes | 4.66 | 6.18 | 10.2 min | 512 x 1024 | 2.97, 1.00 |
| One GPU, 512, checkpointing | yes | 6.87 | 10.54 | 17.6 min | 512 x 1024 | 3.02, 1.05 |

The similarity table is 512 x 1024 on each GPU: every sentence is compared with all 512 candidate matches and all 512 hard negatives. So splitting the batch over two GPUs keeps all the negatives.

### Supervised BERT-base results

Spearman x 100 on the STS test sets, pooler `cls`, two Tesla T4s, code at commit `2d31285`. The checkpoint was picked on the STS-B development split. Full scores are in `results/runs/`.

| Seed | STS-B dev | Average of 7 test sets | Difference from the paper (81.57) | Training hours |
| --- | --- | --- | --- | --- |
| 42 | 86.28 | 81.64 | +0.07 | 3.02 |
| 43 | 86.28 | 81.56 | -0.01 | 3.02 |
| 44 | 86.33 | 81.62 | +0.05 | 3.24 |

Mean of the three seeds: 81.61, standard deviation 0.04. The paper reports 81.57, so the difference is +0.04 and the row counts as reproduced (the limit is 1.0 point). The equal development scores of seeds 42 and 43 are a rounding coincidence (86.282 and 86.278).

### RoBERTa-base results

Same setup as the BERT-base runs: batch 512 as 2 x 256 with gradient checkpointing, code at commit `2d31285`. Unsupervised models are scored with `cls_before_pooler`, supervised ones with `cls`. The paper's averages are 76.57 and 82.52.

| Mode | Seed | STS-B dev | Average of 7 test sets | Difference from the paper | Training hours |
| --- | --- | --- | --- | --- | --- |
| Unsupervised | 42 | 83.90 | 76.67 | +0.10 | 2.62 |
| Unsupervised | 43 | 83.69 | 76.22 | -0.35 | 2.41 |
| Unsupervised | 44 | 83.63 | 76.63 | +0.06 | 2.67 |
| Supervised | 42 | 87.06 | 82.11 | -0.41 | 3.33 |
| Supervised | 43 | 87.39 | 82.10 | -0.42 | 2.95 |
| Supervised | 44 | 87.04 | 82.03 | -0.49 | 2.68 |

- Unsupervised: mean of the three seeds 76.51, standard deviation 0.25, paper 76.57, difference -0.06. The row is reproduced (the limit is 1.0 point).
- Supervised: mean of the three seeds 82.08, standard deviation 0.04, paper 82.52, difference -0.44. The row is reproduced (the limit is 1.0 point).
- A 20-step check of both modes in the original environment passed first: no memory errors, 4.60 s per step unsupervised and 6.07 s supervised.

**RoBERTa-large: not run.** The go or no-go rule was fixed in advance, and the answer is no.

- **A run does not fit a Kaggle session.** At about 15 hours per run it is over the 12-hour session limit, and a run cut off at the limit produces nothing usable.
- **Supervised does not fit a batch of 512, even on two GPUs.** At 256 per GPU with checkpointing, one pass fits at 11.73 GB and a full training step then runs out of memory. Unsupervised fits at 11.58 GB per GPU, but the supervised row could not be run at the same settings.
- **The batch is not reduced to make it fit.** The other sentences in a batch are the negatives in the loss, so a smaller batch is a different experiment and its scores would not be comparable with the rest of the table.
- **What stays is the evaluation check.** The authors' released RoBERTa-large models score 78.90 unsupervised and 83.76 supervised with our evaluation, within 0.01 of the paper. That shows the scoring is sound at this size without claiming a reproduction we did not run.

The two RoBERTa-large rows in `results/RESULTS.md` therefore say "not run", and `eval/aggregate.py` prints the same reasons under the table.

## Shared outputs

- `report/README.md`: how the report is put together. `report/references.md`: full credits.

## Problems

- **Checkpointed steps are slow in the original environment.** A step takes 6.18 s, against 1.67 s for the same batch per GPU in the memory test with current libraries. A likely reason: PyTorch 1.7.1 recomputes the checkpointed layers in full precision instead of fp16. Its `torch/utils/checkpoint.py` does not switch fp16 back on for the recomputation; version 1.8.0 does. The gradients are still correct, only slower to compute. How much of the gap this explains has not been measured.
- **Time per supervised BERT-base run, measured:** 3.02, 3.02 and 3.24 training hours, 9.27 in total, close to the 3.3 h per seed projected from the 100-step check and the rehearsal. The six RoBERTa-base runs come on top, so the GPU quota will be tight.
- **A warning that is harmless during evaluation.** The log says "None of the inputs have requires_grad=True. Gradients will be None" when the model is scored on the development set, from step 125 on. Scoring needs no gradients. In the finished runs it never appears in the first 124 training steps, and the loss keeps falling. If it ever shows up before the first evaluation, the encoder is not learning and the run is invalid.
