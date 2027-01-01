# Port and ModernBERT: working notes

The 2021 SimCSE code on current libraries, and the dropout experiment on ModernBERT.

## Status

| Piece | State |
| --- | --- |
| `simcse_port/`, the port with ModernBERT and the dropout flags | written, tested on a CPU and a T4 |
| `scripts/train_port.sh`, `notebooks/train_port.ipynb` | written; smoke tests and a full run done on Kaggle |
| Smoke test (a): BERT-base on 10,000 sentences, T4 | passed |
| Smoke test (b): ModernBERT, 100 steps in fp16, T4 | passed, loss finite throughout |
| Precision for ModernBERT | **fp16** |
| Port check: BERT-base, full run, seed 42 | **passed** |

## Decisions

- **The standard Trainer replaces the authors' copy of the training loop.** The loss and the pooling are the authors' code. Every change is in `simcse_port/CHANGES.md`.
- **Same-mask setting:** each sentence is encoded once and the output is used for both copies. This equals sharing one dropout mask, and does not depend on how a library draws its masks.
- **NaN losses are shown.** By default the Trainer hides them from the log, so `train_port.sh` turns that filter off. Otherwise the fp16 smoke test could pass by mistake.
- **ModernBERT runs refuse to start without `--dropout_p`**, because its own config has every rate at 0.0.
- **ModernBERT trains in fp16.** In smoke test (b) every logged loss and gradient norm was finite.
- **Evaluation during training encodes only the dev pairs.** The authors' code also encodes the train and test pairs of STS-B and SICK-R each time and never uses those scores. The dev scores are identical either way, so the same checkpoint is chosen.

## Numbers

Smoke tests on one Kaggle T4 (transformers 5.20.2, batch 64, seed 42, p 0.1, fp16). These are checks, not results:

| | BERT-base, 10,000 sentences | ModernBERT-base, 100 steps |
| --- | --- | --- |
| Best STS-B dev | 59.12, 59.10 and 58.83 (three runs) | not evaluated |
| Loss at the last log | 0.0099 | 0.0873 (from 5.115) |
| Average of the 7 STS test sets | 53.75 and 53.68 (last two runs) | not evaluated |
| Steps per second | about 5 without evaluations | 2.89 |
| Peak GPU memory | 3.02 GB | 4.55 GB |

- ModernBERT was loaded from revision `8949b909ec900327062f0ebf497f51aef5e6f0c8`. Only the new MLP was missing from the checkpoint, and only the masked-language-model head was left out.
- `check_flags.py` passes on both real models. With `--dropout_p 0.1`, BERT has 37 dropout layers at 0.1 and ModernBERT has 45, including a real attention-output dropout layer in all 22 layers.
- The 7 classification tasks after training took about 8 minutes.
- One BERT evaluation takes about 6 s on the dev pairs. It took about 59 s on all 18,555 pairs.
- The third run used the current code. The best checkpoint was reloaded without warnings, and the final STS-B dev equals the best one (0.5883).
- Projected for one full run: BERT-base about 1.2 h, ModernBERT about 2 h.
- For comparison, the original code reached 44.32 after 20 steps and 63.33 after 200 (`docs/original_code.md`). The BERT run here had 157 steps. The learning-rate schedules differ, so this is only a rough match. The real port check is the full run.
- One ModernBERT epoch is 15,625 steps, about 1.5 h of training on one T4. Its evaluation time is not measured yet.

Checks on a CPU, with tiny randomly initialised models (3 layers, width 128). They test the code and say nothing about SimCSE's quality.

| Check | Result |
| --- | --- |
| 50 optimizer steps, original code (torch 1.7.1, transformers 4.2.1) against the port, same weights and batches, dropout off | Largest loss difference 0.00005 unsupervised, 0.00025 supervised; first-step loss equal to 6 decimals |
| `check_flags.py` on BERT, RoBERTa and ModernBERT, with transformers 5.27.1 and 4.57.6 | All pass |
| Loss on 2 processes with gathered negatives against 1 process on the full batch | Equal (4.52919) |
| Best checkpoint reloaded at the end of training | Final STS-B dev equals the best one |
| Converted checkpoint against the trained one | Identical encoder output, BERT and ModernBERT |

Port check, `bert-base_unsup_p0.1_port_seed42` (full epoch, fp16, one T4, 1.02 h of training):

| | Ours | Paper | Allowed | Verdict |
| --- | --- | --- | --- | --- |
| Best STS-B dev | 82.84 | 82.5 | within 1.0 | pass |
| Average of the 7 STS test sets | 76.50 | 76.25 | within 1.0 | pass |

| STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | Average |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 69.76 | 81.66 | 74.61 | 81.30 | 78.91 | 77.79 | 71.50 | 76.50 |

Scored with SimCSE's own `evaluation.py`, pooler `cls_before_pooler`.

ModernBERT dropout sweep, best STS-B dev (full epoch, fp16, one T4). One seed so far, so these are first numbers and not conclusions:

| Dropout | Seed 42 | Training time | Peak GPU memory |
| --- | --- | --- | --- |
| 0.0 | 36.49 | 1.87 h | 4.40 GB |
| 0.1 | 78.79 | 2.01 h | 4.55 GB |

## Shared outputs

- ModernBERT smoke checkpoint, for testing the evaluation wrapper: `runs/modernbert-base_unsup_p0.1_port_seed42__smoke100_fp16/` in the smoke-test notebook's output. Not shared as a Kaggle dataset yet.
- Checkpoints are saved as `model.safetensors` and load directly with `AutoModel.from_pretrained`. The SimCSE MLP is then left out, which is right for `cls_before_pooler`. For the `cls` pooler, run `simcse_to_huggingface.py` first.

## Problems

- SentEval's transfer tasks failed on Python 3.13 (`inspect.getargspec` was removed). Fixed in the port. The evaluation wrapper would hit the same error if it runs those tasks from an unpatched copy.
- **The best BERT checkpoint was not fully reloaded.** The released `bert-base-uncased` file uses old names for its LayerNorm weights (`gamma`, `beta`). transformers 5 saved our checkpoints under those names again, and the Trainer's reload at the end skipped them with only a warning. The final model was then the best checkpoint with the last step's LayerNorms. The Kaggle smoke test showed the warning, but its score was not affected because its best step was also its last. Reproduced on a CPU with Kaggle's versions (final 0.2909, best 0.2935), and fixed: both are now 0.2935. The reload now stops on any mismatch, and training stops if the final score differs from the best. ModernBERT was not affected. **Full BERT runs made with the earlier code must be repeated.**
