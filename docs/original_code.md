# Original code: working notes

Running the authors' 2021 SimCSE code unchanged, in the old library versions it was written for.

## Status

| Piece | State |
| --- | --- |
| `simcse_orig/`, the authors' code | done |
| Python 3.8 environment | done |
| `scripts/train_orig.sh` | done |
| `notebooks/train_orig.ipynb` | done |
| Timing, smoke checkpoint and two-GPU check | in progress |

## Decisions

- **The authors' code is unchanged.** It is their repository at commit `102d450`; `simcse_orig/CHANGES.md` lists the files left out.
- **Evaluation every 125 steps.** The paper's appendix says 250, but the authors' published scripts use 125, and we follow the scripts.
- **One process sees one GPU.** On a two-GPU machine the Hugging Face Trainer would otherwise turn batch 64 into 128 without an error. `--nproc 2` starts one process per GPU and splits the batch instead.
- **Seeds 42, 43 and 44.** The authors' scripts set no seed, so they use the Trainer's default, 42.
- **Scoring works on a copy of the checkpoint,** because the authors' converter overwrites the files it is given.

## Numbers

The authors' released model `princeton-nlp/unsup-simcse-bert-base-uncased`, scored in this environment (Spearman x 100, commit `e0cf44b`, on CPU):

| | STS12 | STS13 | STS14 | STS15 | STS16 | STS-B | SICK-R | Average |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper | 68.40 | 82.41 | 74.38 | 80.91 | 78.56 | 76.85 | 72.23 | 76.25 |
| Ours | 68.40 | 82.41 | 74.38 | 80.91 | 78.56 | 76.85 | 72.23 | 76.25 |

So the environment, the test data and the scoring match the paper. This checks scoring only, not training.

## Shared outputs

## Problems

- **Python crashed after training had finished.** On Python 3.9 every short test run saved its results and then ended with a segmentation fault: PyTorch 1.7.1's gradient thread is still closing while Python shuts down ([pytorch issue 50014](https://github.com/pytorch/pytorch/issues/50014)). With the same packages, 16 of 16 short CPU runs crashed on Python 3.9 and 0 of 16 on Python 3.8, with the same training losses. The environment therefore uses Python 3.8.
