# How the report is put together

The report is written as one Markdown file per section in `report/sections/`, then joined into `report/report.md`. Each file has one writer, so nobody edits the same file at the same time.

## Sections, in report order

| # | File | What it covers | Writer |
| --- | --- | --- | --- |
| 1 | `sections/intro.md` | The question, SimCSE in short, what we test | Kavya |
| 2 | `sections/method.md` | The contrastive loss, dropout as augmentation, the dropout experiments | Kavya |
| 3 | `sections/setup_compute.md` | Data, code, environments, training settings, the batch-512 recipe, GPU time | Navjeet |
| 4 | `sections/evaluation.md` | The 7 test sets, the metric, the check on released models | Aadi |
| 5 | `sections/results_unsup.md` | Unsupervised BERT-base and the dropout curve | Kavya |
| 6 | `sections/results_sup.md` | Supervised BERT-base, and RoBERTa | Navjeet |
| 7 | `sections/modernbert.md` | The extension: the port, ModernBERT settings and results | Yash |
| 8 | `sections/analysis.md` | Alignment and uniformity, what the results mean | Aadi |
| 9 | `sections/deviations_limitations.md` | What we did differently from the paper, and what our results cannot show | Navjeet |
| 10 | `references.md` | Full credits | Navjeet |

Two more files are not sections: `milestone.md` (the milestone pack) and `report.md` (the assembled report), both by Kavya. The contributions part of `report.md` says who did what.

## Rules for a section file

- Start with one `#` heading, the section title. Use `##` and `###` below it.
- No names inside section files; they go in the table above and in the contributions part.
- Copy numbers only from `results/RESULTS.md` or `results/runs/`. Write "pending" where a result is missing; never estimate one.
- Scores are Spearman x 100 with 2 decimals. Say how many seeds a mean has, and give the spread.
- Put figures in `figures/` and link them as `../figures/<name>.png`, the path that works from `report/report.md`.
- Cite with the short name from `references.md`, for example (Gao et al., 2021).

## Assembling

Sections are due at the end of Day 12. Then, from the top folder of the repo:

```bash
cd report
for part in sections/{intro,method,setup_compute,evaluation,results_unsup,results_sup,modernbert,analysis,deviations_limitations}.md references.md; do
  cat "$part"; echo
done > report.md
```

The title, the summary and the contributions part are then added by hand at the top and the end. After that, fix wording in the section file and in `report.md` together, so they do not drift apart.

## Checks before submission

- Every number matches the final tables.
- Every source we used is in `references.md`.
- Misses, dropped seeds and changes from the plan are stated openly.
- Every link and figure opens.
