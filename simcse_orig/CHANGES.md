# Changes to the authors' code

Source: https://github.com/princeton-nlp/SimCSE at commit `102d4506f1c7b516948698c392954756e6269492` (MIT licence, kept in `LICENSE`).

## Left out of the copy

Not needed for training or evaluation, and two of the files are over 5 MB:

- `slides/`, `figure/`, `demo/`, `.github/`

## Code changes

Two options were added for the dropout experiments. Without them the code does what the authors' code does.

| Option | File | What it does |
| --- | --- | --- |
| `--dropout_p P` | `train.py` | Sets `hidden_dropout_prob` and `attention_probs_dropout_prob` to `P`. The two values go into the config before the model is built, because dropout layers read their rate only when they are created. If the option is not given, the model's own config is kept (0.1 for BERT and RoBERTa). |
| `--same_dropout_mask` | `train.py`, `simcse/models.py` | Encodes each sentence once and uses that output for both copies, so z2 = z1. This is the same as giving both copies one dropout mask. It stops with an error if the two copies are not identical, for example with supervised data, or if `--do_mlm` is on. |

`scripts/train_orig.sh` passes both options on and names the run after them. `scripts/check_dropout_flags.py` shows their effect on one batch.
