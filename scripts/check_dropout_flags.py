"""Show what the dropout options of simcse_orig/train.py do, on one batch and without training.

Usage: cd simcse_orig && <python of the original environment> ../scripts/check_dropout_flags.py <any train.py arguments>

It runs the real train.py up to the point where training would start. Then it sends one batch through the model in
training mode and prints one JSON line:
  dropout_layers   how many dropout layers the model has at each rate
  max_difference   the largest absolute difference between z1 and z2, the two embeddings of the same sentence
  loss             the contrastive loss of that batch
"""
import collections
import json
import os
import sys

import torch

sys.path.insert(0, os.getcwd())
import train  # noqa: E402  (simcse_orig/train.py)


def inspect(trainer, model_path=None, trial=None):
    model = trainer.model.to(trainer.args.device).train()
    seen = {}
    # The similarity layer is called with z1 as (batch, 1, hidden) and z2 as (1, batch, hidden).
    model.sim.register_forward_hook(lambda module, inputs, output: seen.update(z1=inputs[0].squeeze(1), z2=inputs[1].squeeze(0)))
    batch = {k: v.to(trainer.args.device) for k, v in next(iter(trainer.get_train_dataloader())).items()}
    with torch.no_grad():
        loss = model(**batch).loss
    rates = collections.Counter(m.p for m in model.modules() if isinstance(m, torch.nn.Dropout))
    print("CHECK " + json.dumps({"dropout_layers": {str(p): n for p, n in sorted(rates.items())},
                                 "max_difference": (seen["z1"] - seen["z2"]).abs().max().item(),
                                 "loss": loss.item(), "sentences": len(seen["z1"])}), flush=True)
    sys.exit(0)


train.CLTrainer.train = inspect
train.main()
