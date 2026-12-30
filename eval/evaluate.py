#!/usr/bin/env python3
"""Score one sentence-embedding model on the 7 STS test sets and the STS-B development set.

Runs in Kaggle's normal environment (current torch and transformers). It loads three kinds of model:
  - a checkpoint folder written by the original SimCSE code or by the port (converted in memory; the files are not changed)
  - a checkpoint folder already in Hugging Face format
  - a Hugging Face model id
The scoring is the authors' own: their SentEval, with sentences encoded as in their evaluation.py.

Write or update a result file:
  python eval/evaluate.py --model <folder or id> --run_id <run_id> --simcse_dir <SimCSE code with the data unpacked>
Only score, for a short test run that is not a result:
  python eval/evaluate.py --model <folder> --scores_only scores.json --pooler cls_before_pooler --simcse_dir <...>
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from validate_result import MAIN_POOLER, TASKS, add_averages, check_result, parse_run_id

ROOT = Path(__file__).resolve().parent.parent
HF_IDS = {"bert-base": "google-bert/bert-base-uncased", "bert-large": "google-bert/bert-large-uncased",
          "roberta-base": "FacebookAI/roberta-base", "roberta-large": "FacebookAI/roberta-large",
          "modernbert-base": "answerdotai/ModernBERT-base"}
POOLERS = ["cls", "cls_before_pooler", "avg", "avg_top2", "avg_first_last", "avg_static_last"]


def convert_state_dict(state):
    """SimCSE weight names -> Hugging Face names: drop the leading encoder prefix, and call the MLP layer 'pooler'.

    Only a prefix at the start is dropped. The authors' converter deletes 'bert.' anywhere in a name.
    """
    converted = {}
    for name, weight in state.items():
        for prefix in ("bert.", "roberta.", "model."):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        else:
            if name.startswith("mlp."):
                name = "pooler." + name[len("mlp."):]
        converted[name] = weight
    return converted


def load_simcse_checkpoint(folder, config):
    if (folder / "model.safetensors").exists():
        from safetensors.torch import load_file
        state = load_file(folder / "model.safetensors")
    else:
        state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model = AutoModel.from_config(config).float()
    outcome = model.load_state_dict(convert_state_dict(state), strict=False)
    # Old checkpoints also store position_ids (a constant). ModernBERT has no pooler, so its MLP layer has no place to go.
    has_pooler = getattr(model, "pooler", None) is not None
    unexpected = [k for k in outcome.unexpected_keys
                  if not k.endswith("position_ids") and (has_pooler or not k.startswith("pooler."))]
    missing = [k for k in outcome.missing_keys if not k.endswith("position_ids")]
    if missing or unexpected:
        raise ValueError(f"the checkpoint does not fit the model. Missing: {missing[:5]} Unexpected: {unexpected[:5]}")
    return model


def load_model(name):
    config = AutoConfig.from_pretrained(name)
    if hasattr(config, "reference_compile"):
        config.reference_compile = False       # ModernBERT: no torch.compile, sentence lengths change all the time
    simcse_format = Path(name).is_dir() and any(a.endswith("ForCL") for a in config.architectures or [])
    if simcse_format:
        model = load_simcse_checkpoint(Path(name), config)
    else:
        model = AutoModel.from_pretrained(name, config=config, dtype=torch.float32)
    print(f"loaded {name} as {type(model).__name__}" + (" (converted from the SimCSE format)" if simcse_format else ""))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), AutoTokenizer.from_pretrained(name)


def pool(outputs, mask, pooler):
    last = outputs.last_hidden_state
    if pooler == "cls":
        if getattr(outputs, "pooler_output", None) is None:
            raise ValueError("this model has no pooler layer; use cls_before_pooler")
        return outputs.pooler_output
    if pooler == "cls_before_pooler":
        return last[:, 0]
    hidden = outputs.hidden_states
    mixed = {"avg": lambda: last,
             "avg_top2": lambda: (hidden[-2] + last) / 2,
             "avg_first_last": lambda: (hidden[1] + last) / 2,          # first transformer layer: the authors' current code
             "avg_static_last": lambda: (hidden[0] + last) / 2}[pooler]()   # embedding layer: the paper's 56.70
    mask = mask.unsqueeze(-1)
    return (mixed * mask).sum(1) / mask.sum(1)


def score(model, tokenizer, pooler, simcse_dir):
    """Return (scores on the 7 test sets, STS-B development score), Spearman x 100."""
    senteval_dir = Path(simcse_dir) / "SentEval"
    if str(senteval_dir) not in sys.path:
        sys.path.insert(0, str(senteval_dir))
    import senteval

    @torch.no_grad()
    def batcher(params, batch):
        sentences = [" ".join(words) for words in batch]
        inputs = tokenizer(sentences, return_tensors="pt", padding=True).to(model.device)
        outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        return pool(outputs, inputs["attention_mask"], pooler).cpu().numpy()

    params = {"task_path": str(senteval_dir / "data"), "usepytorch": True, "kfold": 10}
    test = {}
    for task in TASKS:
        result = senteval.engine.SE(params, batcher).eval(task)
        if task == "STSBenchmark":
            dev = round(float(result["dev"]["spearman"][0]) * 100, 2)
        spearman = result["test"]["spearman"][0] if "test" in result else result["all"]["spearman"]["all"]
        test[task] = round(float(spearman) * 100, 2)
        print(f"  {pooler:18} {task:16} {test[task]:.2f}", flush=True)
    test = add_averages(test)
    print(f"  {pooler:18} {'average of 7':16} {test['avg7']:.2f}   (STS-B dev {dev:.2f})", flush=True)
    return test, dev


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint folder or Hugging Face id")
    parser.add_argument("--simcse_dir", required=True, help="SimCSE code folder with the data unpacked into it")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--run_id", help="write or update results/runs/<run_id>.json")
    target.add_argument("--scores_only", metavar="FILE", help="write only the scores to FILE; not a result")
    parser.add_argument("--pooler", choices=POOLERS, help="default: the one our rules give for the run's mode")
    parser.add_argument("--extra_poolers", nargs="*", choices=POOLERS, default=[], help="also recorded, under extra_poolers")
    parser.add_argument("--out_dir", default=str(ROOT / "results" / "runs"))
    parser.add_argument("--stage", type=int, help="default: keep the file's value, else 1")
    parser.add_argument("--train_hours", type=float)
    parser.add_argument("--train_gpu", help="GPU used for training, for example '1 x Tesla T4'")
    parser.add_argument("--checkpoint_location")
    parser.add_argument("--notes")
    args = parser.parse_args()

    folder = Path(args.model)
    run_info = read_json(folder / "run_info.json")              # written by the training scripts
    trainer_state = read_json(folder / "trainer_state.json")    # written by the Trainer
    if args.run_id:
        fields = parse_run_id(args.run_id)
        if fields is None:
            parser.error(f"{args.run_id} does not follow the run-name pattern (see results/README.md)")
        if run_info.get("tag"):
            parser.error(f"this checkpoint is a short test run (tag {run_info['tag']}), not a result; use --scores_only")
        if run_info and run_info["run_id"] != args.run_id:
            parser.error(f"the checkpoint says it is {run_info['run_id']}")
        main_pooler = MAIN_POOLER[fields["mode"]]
        if args.pooler and args.pooler != main_pooler:
            parser.error(f"{fields['mode']} models are scored with {main_pooler}; list others under --extra_poolers")
    else:
        if not args.pooler:
            parser.error("--scores_only needs --pooler")
        main_pooler = args.pooler

    model, tokenizer = load_model(args.model)
    test, dev = score(model, tokenizer, main_pooler, args.simcse_dir)
    extra = {p: score(model, tokenizer, p, args.simcse_dir)[0] for p in args.extra_poolers if p != main_pooler}

    # The Trainer scored the same checkpoint on the same split, so the two numbers should agree.
    dev_in_training = trainer_state.get("best_metric")
    if dev_in_training is not None:
        dev_in_training = round(dev_in_training * 100, 2)
        verdict = "agree" if abs(dev - dev_in_training) <= 0.1 else "DO NOT AGREE, look into it"
        print(f"STS-B dev: {dev:.2f} here, {dev_in_training:.2f} during training: they {verdict}")

    if args.scores_only:
        write_json(Path(args.scores_only), {"model": args.model, "eval_pooler": main_pooler, "stsb_dev": dev,
                                            "stsb_dev_in_training": dev_in_training, "test": test, "extra_poolers": extra})
        return

    path = Path(args.out_dir) / f"{args.run_id}.json"
    old = read_json(path)

    def first(*options):
        return next((o for o in options if o is not None), None)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    result = {
        "run_id": args.run_id,
        "stage": first(args.stage, old.get("stage"), 1),
        "model": fields["model"],
        "hf_model": HF_IDS[fields["model"]] if fields["code"] != "released" else args.model,
        "mode": fields["mode"], "dropout": fields["dropout"], "same_mask": fields["same_mask"], "code": fields["code"],
        # For our own runs this is the commit that trained the model; otherwise the commit that scored it.
        "git_commit": first(run_info.get("git_commit"), old.get("git_commit"), commit),
        "seed": fields["seed"],
        "hparams": first(run_info.get("hparams"), old.get("hparams")),
        "stsb_dev_best": first(dev_in_training, old.get("stsb_dev_best"), dev),
        "test": test, "eval_pooler": main_pooler,
        "extra_poolers": {**old.get("extra_poolers", {}), **extra},
        "gpu": first(args.train_gpu, old.get("gpu")),
        "train_hours": first(args.train_hours, old.get("train_hours")),
        "checkpoint_location": first(args.checkpoint_location, old.get("checkpoint_location"),
                                     f"Hugging Face: {args.model}" if not folder.is_dir() else ""),
        "notes": first(args.notes, old.get("notes"), ""),
    }
    if not result["extra_poolers"]:
        del result["extra_poolers"]
    write_json(path, result)
    errors = check_result(result, path.stem)
    if errors:
        sys.exit("the result file is not complete yet:\n  - " + "\n  - ".join(errors))


if __name__ == "__main__":
    main()
