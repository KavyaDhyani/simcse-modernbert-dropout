# Result files

One JSON file per run in `runs/`, named `<run_id>.json`. The exact format is in [`schema.json`](schema.json). Check a file before pushing it:

```bash
python eval/validate_result.py results/runs/<run_id>.json
```

The validator needs only plain Python. Besides the format, it checks that the run name agrees with the fields, that the averages match the task scores, and that the right pooler was used.

`RESULTS.md` is generated from these files. Never edit it by hand.

## Run names

`<model>_<mode>_<dropout>_<code>_seed<seed>`, for example `bert-base_unsup_p0.1_orig_seed42`.

| Part | Values |
| --- | --- |
| model | `bert-base`, `roberta-base`, `roberta-large`, `modernbert-base`; `bert-large` only for a released checkpoint |
| mode | `unsup`, `sup`, `untrained` |
| dropout | `p0.0`, `p0.01`, `p0.05`, `p0.1`, `p0.15`, `p0.2`, `p0.5`, `samemask0.1`; `pNA` for untrained models |
| code | `orig`, `port`, `released`; `none` for untrained models |
| seed | `seed42`, `seed43`, `seed44`; `seedNA` for released and untrained models |

## Fields

All fields are required except `extra_poolers`. Our own runs (`orig` and `port`) must fill in everything; released and untrained models may use `null` where the table says so.

| Field | Meaning |
| --- | --- |
| `run_id` | The run name; also the file name |
| `stage` | Project stage of the run, 1 to 5 |
| `model`, `mode`, `code` | As in the run name |
| `hf_model` | Hugging Face id: the starting model, or the released model itself |
| `dropout` | Number; `null` for untrained models |
| `same_mask` | `true` for `samemask0.1` runs |
| `git_commit` | Commit of this repo that trained the model; for released and untrained models, the commit that scored it |
| `seed` | 42, 43 or 44; `null` for released and untrained models |
| `hparams` | `batch_size` (total), `per_device_batch`, `num_gpus`, `lr`, `epochs`, `max_len`, `temp`, `pooler_type`, `mlp_only_train`, `fp16`, `grad_checkpointing`; `null` for released and untrained models |
| `stsb_dev_best` | STS-B development score of the chosen checkpoint |
| `test` | `STS12`, `STS13`, `STS14`, `STS15`, `STS16`, `STSBenchmark`, `SICKRelatedness`, `avg7` (all seven) and `avg6_no_stsb` (without STS-B) |
| `eval_pooler` | Pooler behind `test`, fixed by the mode (below) |
| `extra_poolers` | Optional: the same scores with other poolers, keyed by pooler |
| `gpu` | GPUs used for training, for example `1 x Tesla T4`; or `null` |
| `train_hours` | Training time in hours; or `null` |
| `checkpoint_location` | Where the checkpoint is kept |
| `notes` | Anything a reader must know; may be empty |

Scores are Spearman correlation x 100 with 2 decimals. The averages are computed from the rounded task scores, as the authors' script does.

## Poolers

| Name | Sentence embedding | Main pooler for |
| --- | --- | --- |
| `cls_before_pooler` | `[CLS]` vector of the last layer | `unsup` |
| `cls` | `[CLS]` vector after the extra trained layer | `sup` |
| `avg_static_last` | Average of the embedding layer and the last layer, over all tokens (the paper's "first-last avg.") | `untrained` |
| `avg_first_last` | Average of the first transformer layer and the last layer (what the authors' code does today) | |
| `avg`, `avg_top2` | Average of the last layer, or of the last two layers | |
