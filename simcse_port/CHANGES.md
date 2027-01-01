# Changes from the authors' code

Base: princeton-nlp/SimCSE at commit `102d4506f1c7b516948698c392954756e6269492`, without its `demo/`, `figure/`, `slides/` and `.github/` folders. Tested with transformers 5.20.2 (Kaggle), 5.27.1 and 4.57.6 on Python 3.13.

**Not changed:** the contrastive loss, the temperature, the pooling, the MLP head, the negatives gathered across GPUs, the evaluation tasks, and keeping the checkpoint with the best STS-B development score.

## Updates for current libraries

| File | Change | Why |
| --- | --- | --- |
| `simcse/trainers.py` | The 2021 copy of `Trainer.train()` is gone. `CLTrainer` is now the standard Trainer with its own `evaluate` (SentEval) and `_save_checkpoint` (best model only, written to the output folder) | The copy used internals that no longer exist (`_model_unwrap`, `reissue_pt_warnings`, `transformers.file_utils`) |
| `simcse/trainers.py` | Evaluation uses the model's forward from before the fp16 wrapping | The authors evaluated in full precision |
| `simcse/trainers.py` | Evaluation encodes only the dev pairs of STS-B and SICK-R, not the train and test pairs | Only the dev scores were ever used, so the scores and the chosen checkpoint are the same; about 9 times less encoding per evaluation |
| `simcse/trainers.py`, `train.py` | Weights are saved under their current names; reloading the best model stops on any mismatch; training stops if the final STS-B dev differs from the best one | transformers 5 saved bert-base-uncased's LayerNorms under their old names (`gamma`, `beta`), and the reload then skipped them |
| `simcse/trainers.py` | The optimizer state is no longer saved with the best model | Saves disk; runs are not resumed |
| `simcse/models.py` | Removed unused imports and `head_mask` (always empty); `init_weights()` became `post_init()`; the unused read of `outputs.pooler_output` is gone | Removed or renamed in newer versions; ModernBERT has no `pooler_output` |
| `train.py` | Removed the custom device setup; `--overwrite_output_dir` is defined here; `use_auth_token` is passed as `token` | Same |
| `train.py` | `--eval_strategy` replaces `--evaluation_strategy`; `--load_best_model_at_end` needs `--save_strategy best` | Renamed; the Trainer now has this policy built in |
| `train.py` | The model class is chosen by the config's model type, not by the path | "bert" is also in "modernbert" |
| `train.py` | Weights are always loaded as float32 | transformers 5 keeps the dtype stored in the checkpoint |
| `train.py` | Token embeddings are resized only if the tokenizer needs more rows | Never cuts pretrained rows |
| `train.py` | Training from a local model folder no longer tries to resume from it | The Trainer now fails if the folder has no training state |
| `train.py` | Logs peak GPU memory | For the smoke tests |
| `evaluation.py` | Calls the tokenizer directly; a clear error when a model has no pooler | `batch_encode_plus` was removed |
| `SentEval/senteval/utils.py` | `inspect.getargspec` became `inspect.getfullargspec` | Removed in Python 3.11 |
| `simcse_to_huggingface.py` | Reads safetensors; strips only a leading prefix; saves ModernBERT's MLP to `mlp_head.bin` | Replacing `bert.` or `mlp` anywhere in a key would break ModernBERT's keys |
| `requirements.txt`, `run_*_example.sh` | Updated to match | |

## Additions

| Addition | What it does |
| --- | --- |
| `--dropout_p P` | Sets every encoder dropout rate on the config before the model is built. BERT and RoBERTa: `hidden_dropout_prob`, `attention_probs_dropout_prob`. ModernBERT: `attention_dropout`, `embedding_dropout`, `mlp_dropout`. Not given: the config is unchanged |
| `--same_dropout_mask` | Encodes each sentence once and uses that output for both copies (z2 = z1) |
| `ModernBertForCL` | `BertForCL` for ModernBERT: encoder named `model`, `cls` pooling with the MLP, SDPA attention, no `token_type_ids` |
| `check_flags.py` | Checks the flags on a real model |

## Differences to know about

- Sentence order and dropout noise come from different random streams than in the 2021 libraries, so the same seed does not give the same run in both codebases. Compare scores, not loss curves.
- Attention uses PyTorch's SDPA for every model. It computes the same function as the 2021 attention code.
- `torch.optim.AdamW` adds epsilon after the bias correction, where the 2021 AdamW added it before. The effect is tiny.
- transformers 5 also evaluates at the very last step. For one epoch of 1,000,000 sentences at batch 64 this changes nothing, because step 15,625 is already a multiple of 125.
