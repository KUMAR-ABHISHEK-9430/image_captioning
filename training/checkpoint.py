import os

import torch


def save(path, model, optimizer=None, **extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    enc = getattr(model, "encoder", None)
    keep_enc = enc is not None and any(p.requires_grad for p in enc.parameters())
    sd = {k: v for k, v in model.state_dict().items() if keep_enc or not k.startswith("encoder.")}
    state = {"model": sd, **extra}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, path)


def load(path, model, map_location="cpu"):
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"], strict=False)
    return state
