#!/usr/bin/env python3
"""Build results/RESULTS.md from the result files in results/runs/. Needs only plain Python.

Usage: python eval/aggregate.py [--runs DIR] [--out FILE]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

from validate_result import TASKS, check_result

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = TASKS + ["avg7"]
HEADER = ["STS12", "STS13", "STS14", "STS15", "STS16", "STS-B", "SICK-R", "Average"]
PASS_WITHIN = 1.0          # points; fixed by the project plan
SEEDS = 3
# Table 5 of the paper, in the order of COLUMNS.
PAPER = {
    ("unsup", "bert-base"): [68.40, 82.41, 74.38, 80.91, 78.56, 76.85, 72.23, 76.25],
    ("unsup", "roberta-base"): [70.16, 81.77, 73.24, 81.36, 80.65, 80.22, 68.56, 76.57],
    ("unsup", "roberta-large"): [72.86, 83.99, 75.62, 84.77, 81.80, 81.98, 71.26, 78.90],
    ("sup", "bert-base"): [75.30, 84.67, 80.19, 85.40, 80.82, 84.25, 80.39, 81.57],
    ("sup", "roberta-base"): [76.53, 85.21, 80.95, 86.03, 82.57, 85.83, 80.50, 82.52],
    ("sup", "roberta-large"): [77.46, 87.27, 82.36, 86.66, 83.93, 86.70, 81.95, 83.76],
}
PAPER_UNTRAINED_BERT = 56.70

# Runs we decided against. A row here says "not run", never "pending", and the reason is printed under the table.
# RoBERTa-large is over Kaggle's 12-hour session limit at about 15 hours per run, and its supervised mode does not
# fit a batch of 512 even on two GPUs. The batch is part of the experiment, so it is not reduced to make it fit.
NOT_RUN = {
    ("unsup", "roberta-large"): "about 15 hours per run, over Kaggle's 12-hour session limit",
    ("sup", "roberta-large"): "about 15 hours per run, over Kaggle's 12-hour session limit, and batch 512 does not fit even on two GPUs",
}
# Table 3 of the paper: unsupervised BERT-base, STS-B development set.
PAPER_DROPOUT = {"p0.0": 71.1, "p0.01": 72.6, "p0.05": 81.1, "p0.1": 82.5, "p0.15": 81.4, "p0.2": 80.5, "p0.5": 71.0,
                 "samemask0.1": 43.6}
NAMES = {"bert-base": "BERT-base", "bert-large": "BERT-large", "roberta-base": "RoBERTa-base",
         "roberta-large": "RoBERTa-large", "modernbert-base": "ModernBERT-base"}
MODES = {"unsup": "unsupervised", "sup": "supervised", "untrained": "untrained"}


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def load(folder):
    """All result files by run name. Stops if one is wrong, so a bad file never reaches the tables."""
    runs, bad = {}, []
    for path in sorted(folder.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        errors = check_result(result, path.stem)
        bad += [f"{path.name}: {error}" for error in errors]
        runs[path.stem] = result
    if bad:
        sys.exit("fix these files first:\n  - " + "\n  - ".join(bad))
    return runs


def ours(runs, mode, model, code="orig"):
    """Our runs at the paper's dropout, by seed: the original code unless told otherwise."""
    names = [f"{model}_{mode}_p0.1_{code}_seed{seed}" for seed in (42, 43, 44)]
    return [runs[name] for name in names if name in runs]


def mean(results, column):
    return statistics.mean(r["test"][column] for r in results)


def reproduction(runs):
    rows = []
    for (mode, model), paper in PAPER.items():
        found, target = ours(runs, mode, model), paper[-1]
        name = f"{NAMES[model]}, {MODES[mode]}"
        if not found and (mode, model) in NOT_RUN:
            rows.append([name, f"{target:.2f}", "not run", "", 0, "", "not run"])
            continue
        if not found:
            rows.append([name, f"{target:.2f}", "pending", "", "", "", "pending"])
            continue
        average = mean(found, "avg7")
        spread = f"{statistics.stdev(r['test']['avg7'] for r in found):.2f}" if len(found) > 1 else "1 run"
        difference = round(average - target, 2)
        verdict = "yes" if abs(difference) <= PASS_WITHIN else "no"
        if len(found) < SEEDS:
            verdict += " (so far)"
        rows.append([name, f"{target:.2f}", f"{average:.2f}", spread, len(found), f"{difference:+.2f}", verdict])
    return table(["Model", "Paper", "Ours (mean)", "Spread", "Runs", "Difference", "Within 1.0"], rows)


def not_run_note():
    """The reason line under the reproduction table, built from NOT_RUN so the table and the note cannot drift."""
    lines = [f"- **{NAMES[model]}, {MODES[mode]}:** not run, {reason}." for (mode, model), reason in NOT_RUN.items()]
    if not lines:
        return ""
    return ("\n**Not run.** These rows are empty on purpose. The batch stays at 512 because the other sentences in a "
            "batch are the negatives in the loss, so a smaller batch would be a different experiment.\n\n"
            + "\n".join(lines) + "\n")


def per_task(runs):
    rows = []
    for (mode, model), paper in PAPER.items():
        name, found = f"{NAMES[model]}, {MODES[mode]}", ours(runs, mode, model)
        rows.append([name, "paper"] + [f"{value:.2f}" for value in paper])
        missing = "not run" if (mode, model) in NOT_RUN else "pending"
        rows.append([name, "ours"] + ([f"{mean(found, c):.2f}" for c in COLUMNS] if found else [missing] * len(COLUMNS)))
    return table(["Model", "Source", *HEADER], rows)


def both_codes(runs):
    """Unsupervised BERT-base with the original code and with the port: each seed, then each task."""
    paper = PAPER["unsup", "bert-base"]
    seeds, tasks = [], [["Paper", *(f"{value:.2f}" for value in paper)]]
    for name, code in (("Original code", "orig"), ("Port", "port")):
        found = ours(runs, "unsup", "bert-base", code)
        by_seed = {r["seed"]: r for r in found}
        cells = [f"{by_seed[s]['test']['avg7']:.2f}" if s in by_seed else "pending" for s in (42, 43, 44)]
        if found:
            average = mean(found, "avg7")
            spread = f"{statistics.stdev(r['test']['avg7'] for r in found):.2f}" if len(found) > 1 else "1 run"
            dev = statistics.mean(r["stsb_dev_best"] for r in found)
            cells += [f"{average:.2f}", spread, f"{round(average - paper[-1], 2):+.2f}", f"{dev:.2f}"]
            tasks.append([f"{name}, mean", *(f"{mean(found, c):.2f}" for c in COLUMNS)])
        else:
            cells += [""] * 4
            tasks.append([f"{name}, mean", *["pending"] * len(COLUMNS)])
        seeds.append([name, *cells])
    return (table(["Code", "Seed 42", "Seed 43", "Seed 44", "Mean", "Spread", "Difference from paper", "STS-B dev (mean)"], seeds)
            + "\n\nPer task:\n\n" + table(["Code", *HEADER], tasks))


def dropout_curve(runs):
    """STS-B dev at each dropout setting, seed 42 only, so that every point is one run."""
    rows = []
    for setting, paper in PAPER_DROPOUT.items():
        bert = runs.get(f"bert-base_unsup_{setting}_orig_seed42")
        modernbert = runs.get(f"modernbert-base_unsup_{setting}_port_seed42")
        rows.append(["0.1, same mask for both copies" if setting.startswith("samemask") else setting[1:],
                     f"{paper:.1f}",
                     f"{bert['stsb_dev_best']:.2f}" if bert else "pending",
                     f"{bert['stsb_dev_best'] - paper:+.2f}" if bert else "",
                     f"{modernbert['stsb_dev_best']:.2f}" if modernbert else "pending"])
    return table(["Dropout", "BERT-base, paper", "BERT-base, ours", "Difference", "ModernBERT-base, ours"], rows)


def released(runs):
    rows = []
    for mode in ("unsup", "sup"):
        for model in ("bert-base", "bert-large", "roberta-base", "roberta-large"):
            result = runs.get(f"{model}_{mode}_p0.1_released_seedNA")
            paper = PAPER.get((mode, model))
            rows.append([f"{NAMES[model]}, {MODES[mode]}"]
                        + ([f"{result['test'][c]:.2f}" for c in COLUMNS] if result else ["pending"] * len(COLUMNS))
                        + [f"{paper[-1]:.2f}" if paper else "not reported"])
    return table(["Model", *HEADER, "Paper's average"], rows)


def untrained(runs):
    rows = []
    for model in ("bert-base", "modernbert-base"):
        result = runs.get(f"{model}_untrained_pNA_none_seedNA")
        if not result:
            rows.append([NAMES[model], "pending"] + [""] * len(COLUMNS))
            continue
        for pooler, scores in {result["eval_pooler"]: result["test"], **result.get("extra_poolers", {})}.items():
            rows.append([NAMES[model], f"`{pooler}`"] + [f"{scores[c]:.2f}" for c in COLUMNS])
    return table(["Model", "Pooler", *HEADER], rows)


def build(runs):
    return f"""# Results

Generated by `python eval/aggregate.py` from the files in `runs/`. Do not edit by hand.

All scores are Spearman correlation x 100. "Average" is over the 7 test sets.

## Reproduction

Our runs with the authors' original code against the paper (Table 5). "Spread" is the standard deviation over seeds. A model counts as reproduced when the mean is within {PASS_WITHIN} point of the paper.

{reproduction(runs)}
{not_run_note()}
## Reproduction, per task

{per_task(runs)}

## The same model with the port

Unsupervised BERT-base at dropout 0.1, trained with the original code and with the port to current libraries. The settings are the same. Scores are the average over the 7 test sets unless the column says otherwise. The reproduction table above uses the original code only. ModernBERT is trained with the port, so it is compared with the port's BERT-base.

{both_codes(runs)}

## Dropout curve

Unsupervised training at each dropout rate, scored on the STS-B **development** set (the paper's Table 3). These are not test scores. Every point of ours is one run with seed 42, so small differences mean little. BERT-base uses the original code, ModernBERT-base uses the port.

{dropout_curve(runs)}

## Reference: the authors' released models

Scored with our evaluation, to check the evaluation itself.

{released(runs)}

## Reference: models without SimCSE training

The paper reports {PAPER_UNTRAINED_BERT:.2f} for BERT-base with the average of the embedding layer and the last layer (`avg_static_last`). The poolers are explained in [`README.md`](README.md).

{untrained(runs)}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "RESULTS.md")
    args = parser.parse_args()
    runs = load(args.runs)
    args.out.write_text(build(runs), encoding="utf-8", newline="\n")
    print(f"wrote {args.out} from {len(runs)} result files")


if __name__ == "__main__":
    main()
