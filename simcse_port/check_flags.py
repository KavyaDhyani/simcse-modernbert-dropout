"""
Check the dropout flags on a real model. Run it from this folder:
    python check_flags.py answerdotai/ModernBERT-base
    python check_flags.py google-bert/bert-base-uncased
"""

import argparse

import torch
from transformers import AutoConfig

from simcse.models import BertForCL, ModernBertForCL, RobertaForCL
from train import DROPOUT_FIELDS, ModelArguments, set_dropout

CLASSES = {"bert": BertForCL, "roberta": RobertaForCL, "modernbert": ModernBertForCL}


def build(path, **flags):
    model_args = ModelArguments(pooler_type="cls", mlp_only_train=True, **flags)
    config = AutoConfig.from_pretrained(path)
    set_dropout(config, model_args.dropout_p)
    torch.manual_seed(0)
    model, info = CLASSES[config.model_type].from_pretrained(
        path, config=config, model_args=model_args, attn_implementation="sdpa", output_loading_info=True)
    return model.float(), info


def embeddings(model, ids, mask):
    """Embeddings of the two copies, as cl_forward sees them just before the similarity."""
    seen = {}
    handle = model.sim.register_forward_hook(lambda _, inputs, __: seen.update(z1=inputs[0][:, 0], z2=inputs[1][0]))
    torch.manual_seed(0)
    model.train()
    loss = model(input_ids=ids, attention_mask=mask).loss
    handle.remove()
    return seen["z1"], seen["z2"], loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    path = parser.parse_args().model

    default = AutoConfig.from_pretrained(path)
    fields = DROPOUT_FIELDS[default.model_type]
    ids = torch.randint(1000, 5000, (4, 1, 12)).repeat(1, 2, 1)
    mask = torch.ones_like(ids)

    # 1. No flags: the config is unchanged, and only the new MLP is missing from the checkpoint.
    model, info = build(path)
    assert all(getattr(model.config, name) == getattr(default, name) for name in fields)
    missing = sorted(info["missing_keys"])
    assert missing == ["mlp.dense.bias", "mlp.dense.weight"], missing
    std = model.mlp.dense.weight.std().item()
    assert abs(std - default.initializer_range) < 0.002 and not model.mlp.dense.bias.any(), std
    print("ok  no flags: config unchanged, pretrained encoder loaded, new MLP std %.4f" % std)

    # 2. --dropout_p 0.1: every field is set, and the layers really have that rate.
    model, _ = build(path, dropout_p=0.1)
    print("    config:", {name: getattr(model.config, name) for name in fields})
    assert all(getattr(model.config, name) == 0.1 for name in fields)
    rates = {name: m.p for name, m in model.named_modules() if isinstance(m, torch.nn.Dropout)}
    assert rates and set(rates.values()) == {0.1}, rates
    if default.model_type == "modernbert":
        assert all(isinstance(layer.attn.out_drop, torch.nn.Dropout) for layer in model.model.layers)
        print("    attention-output dropout: a real dropout layer in all %d layers" % len(model.model.layers))
    z1, z2, _ = embeddings(model, ids, mask)
    assert not torch.allclose(z1, z2)
    print("ok  --dropout_p 0.1: %d dropout layers at 0.1, and the two copies differ" % len(rates))

    # 3. --dropout_p 0.0: no noise, so the two copies are equal up to rounding.
    model, _ = build(path, dropout_p=0.0)
    z1, z2, _ = embeddings(model, ids, mask)
    assert torch.allclose(z1, z2, atol=1e-4)
    print("ok  --dropout_p 0.0: the two copies are the same")

    # 4. --same_dropout_mask: dropout is on, but both copies share it.
    model, _ = build(path, dropout_p=0.1, same_dropout_mask=True)
    z1, z2, loss = embeddings(model, ids, mask)
    assert torch.equal(z1, z2) and torch.isfinite(loss)
    loss.backward()
    model.eval()
    with torch.no_grad():
        clean = model(input_ids=ids[:, 0], attention_mask=mask[:, 0], sent_emb=True).last_hidden_state[:, 0]
    assert not torch.allclose(z1, torch.tanh(model.mlp.dense(clean)), atol=1e-3)
    print("ok  --same_dropout_mask: z1 equals z2, and dropout is still active")


if __name__ == "__main__":
    main()
