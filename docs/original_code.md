# Original code: working notes

Running the authors' 2021 SimCSE code unchanged, in the old library versions it was written for.

## Status

| Piece | State |
| --- | --- |
| `simcse_orig/`, the authors' code | in progress |
| Python 3.8 environment | in progress |
| `scripts/train_orig.sh` | in progress |
| `notebooks/train_orig.ipynb` | in progress |
| Timing and smoke checkpoint | in progress |

## Decisions

## Numbers

## Shared outputs

## Problems

- **Python crashed after training had finished.** On Python 3.9 every short test run saved its results and then ended with a segmentation fault: PyTorch 1.7.1's gradient thread is still closing while Python shuts down ([pytorch issue 50014](https://github.com/pytorch/pytorch/issues/50014)). With the same packages, 16 of 16 short CPU runs crashed on Python 3.9 and 0 of 16 on Python 3.8, with the same training losses. The environment therefore uses Python 3.8.
