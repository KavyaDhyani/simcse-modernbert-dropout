#!/usr/bin/env python3
"""Check result files against results/schema.json and the run-name rules. Needs only plain Python.

Usage: python eval/validate_result.py results/runs/<run_id>.json [more files]
Exits with 1 if any file is wrong.
"""
import json
import re
import sys
from pathlib import Path

SCHEMA = json.loads((Path(__file__).resolve().parent.parent / "results" / "schema.json").read_text(encoding="utf-8"))
TASKS = ["STS12", "STS13", "STS14", "STS15", "STS16", "STSBenchmark", "SICKRelatedness"]
# The pooler that the main scores must use, by training mode.
MAIN_POOLER = {"unsup": "cls_before_pooler", "sup": "cls", "untrained": "avg_static_last"}


def parse_run_id(run_id):
    """Split a run name into its fields; None if the name does not follow the pattern."""
    match = re.search(SCHEMA["properties"]["run_id"]["pattern"], run_id)
    if not match:
        return None
    model, mode, dropout, code, seed = match.groups()
    same_mask = dropout.startswith("samemask")
    rate = dropout[len("samemask"):] if same_mask else dropout[1:]
    return {"model": model, "mode": mode, "dropout": None if rate == "NA" else float(rate), "same_mask": same_mask,
            "code": code, "seed": None if seed == "seedNA" else int(seed[4:])}


def add_averages(scores):
    """Add avg7 and avg6_no_stsb, computed from the rounded task scores as the authors' script does."""
    scores = {task: scores[task] for task in TASKS}
    avg7 = round(sum(scores.values()) / 7, 2)
    avg6 = round(sum(v for task, v in scores.items() if task != "STSBenchmark") / 6, 2)
    return {**scores, "avg7": avg7, "avg6_no_stsb": avg6}


def is_type(value, name):
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if isinstance(value, bool):            # Python counts True as a number; JSON does not
        return False
    if name == "number":                   # x - x is 0 for every number except NaN and infinity
        return isinstance(value, (int, float)) and value - value == 0
    return isinstance(value, {"integer": int, "string": str, "object": dict}[name])


def check_schema(value, schema, where):
    """The part of JSON Schema that schema.json uses."""
    if "$ref" in schema:
        schema = SCHEMA["$defs"][schema["$ref"].rsplit("/", 1)[1]]
    types = schema.get("type", [])
    types = [types] if isinstance(types, str) else types
    if types and not any(is_type(value, t) for t in types):
        return [f"{where}: {value!r} should be {' or '.join(types)}"]
    errors = []
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{where}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, str) and "pattern" in schema and not re.search(schema["pattern"], value):
        errors.append(f"{where}: {value!r} does not match the pattern {schema['pattern']}")
    if is_type(value, "number"):
        if value < schema.get("minimum", value) or value > schema.get("maximum", value):
            errors.append(f"{where}: {value} is out of range")
    if isinstance(value, dict):
        errors += [f"{where}: field '{key}' is missing" for key in schema.get("required", []) if key not in value]
        for key, item in value.items():
            errors += check_schema(key, schema.get("propertyNames", {}), f"{where} name")
            rule = schema.get("properties", {}).get(key, schema.get("additionalProperties", True))
            if rule is False:
                errors.append(f"{where}: field '{key}' is not in the format")
            elif isinstance(rule, dict):
                errors += check_schema(item, rule, f"{where}.{key}")
    return errors


def check_scores(scores, where):
    errors = [f"{where}.{key}: {value} has more than 2 decimals" for key, value in scores.items()
              if abs(value - round(value, 2)) > 1e-9]
    for key, expected in add_averages(scores).items():
        if abs(scores[key] - expected) > 0.011:      # allows for the last digit rounding either way
            errors.append(f"{where}.{key}: {scores[key]} but the task scores give {expected}")
    return errors


def check_result(result, file_stem=None):
    """Return a list of problems; empty means the result is fine."""
    errors = check_schema(result, SCHEMA, "result")
    if errors:
        return errors                      # the checks below need a well-formed file
    if file_stem is not None and file_stem != result["run_id"]:
        errors.append(f"the file is named {file_stem}.json but run_id is {result['run_id']}")
    for key, expected in parse_run_id(result["run_id"]).items():
        if result[key] != expected:
            errors.append(f"{key}: {result[key]!r} but the run name says {expected!r}")

    trained_here = result["code"] in ("orig", "port")
    if (result["mode"] == "untrained") != (result["code"] == "none"):
        errors.append("mode 'untrained' and code 'none' go together")
    if (result["mode"] == "untrained") != (result["dropout"] is None):
        errors.append("dropout is null (pNA) for untrained models, and only for them")
    if trained_here != (result["seed"] is not None):
        errors.append("our own runs need a seed; released and untrained models have none (seedNA)")
    if trained_here:
        errors += [f"{key}: must be filled in for our own runs"
                   for key in ("hparams", "stsb_dev_best", "gpu", "train_hours") if result[key] is None]
        if not result["checkpoint_location"]:
            errors.append("checkpoint_location: must say where the checkpoint is")
    hparams = result["hparams"]
    if hparams and hparams["per_device_batch"] * hparams["num_gpus"] != hparams["batch_size"]:
        errors.append("hparams: per_device_batch x num_gpus is not batch_size")
    if result["eval_pooler"] != MAIN_POOLER[result["mode"]]:
        errors.append(f"eval_pooler: {result['mode']} models are scored with {MAIN_POOLER[result['mode']]}")
    errors += check_scores(result["test"], "test")
    for pooler, scores in result.get("extra_poolers", {}).items():
        errors += check_scores(scores, f"extra_poolers.{pooler}")
    return errors


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    failed = False
    for name in sys.argv[1:]:
        path = Path(name)
        try:
            errors = check_result(json.loads(path.read_text(encoding="utf-8")), path.stem)
        except (OSError, ValueError) as error:
            errors = [str(error)]
        print(f"{'FAIL' if errors else 'ok  '} {path}")
        for error in errors:
            print(f"     - {error}")
        failed = failed or bool(errors)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
