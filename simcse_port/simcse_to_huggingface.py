"""
Convert SimCSE's checkpoints to Huggingface style.

Works on model.safetensors (current transformers) and pytorch_model.bin (older versions). Only a
leading prefix is removed from each key, because "bert." also appears inside other names. For BERT
and RoBERTa the SimCSE MLP becomes the pooler. ModernBERT has no pooler, so its MLP is written to
mlp_head.bin next to the model.
"""

import argparse
import torch
import os
import json

from safetensors.torch import load_file, save_file

PREFIXES = {"bert": "bert.", "roberta": "roberta.", "modernbert": "model."}


def convert(state_dict, model_type):
    """Return (encoder weights, SimCSE MLP weights that the plain model has no place for)."""
    prefix = PREFIXES[model_type]
    encoder, leftover = {}, {}
    for key, param in state_dict.items():
        if key.startswith(prefix):
            encoder[key[len(prefix):]] = param
        elif key.startswith("mlp."):
            if model_type == "modernbert":
                leftover[key] = param
            else:
                encoder["pooler." + key[len("mlp."):]] = param
        else:
            encoder[key] = param
    return encoder, leftover


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True, help="Path of SimCSE checkpoint folder")
    args = parser.parse_args()

    print("SimCSE checkpoint -> Huggingface checkpoint for {}".format(args.path))

    config_path = os.path.join(args.path, "config.json")
    with open(config_path) as f:
        config = json.load(f)
    if not any("ForCL" in name for name in config["architectures"]):
        print("Already converted, nothing to do.")
        return

    safe_path = os.path.join(args.path, "model.safetensors")
    bin_path = os.path.join(args.path, "pytorch_model.bin")
    if os.path.exists(safe_path):
        encoder, leftover = convert(load_file(safe_path), config["model_type"])
        save_file(encoder, safe_path, metadata={"format": "pt"})
    else:
        encoder, leftover = convert(torch.load(bin_path, map_location="cpu"), config["model_type"])
        torch.save(encoder, bin_path)
    if leftover:
        torch.save(leftover, os.path.join(args.path, "mlp_head.bin"))

    # Change architectures in config.json
    config["architectures"] = [name.replace("ForCL", "Model") for name in config["architectures"]]
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    main()
