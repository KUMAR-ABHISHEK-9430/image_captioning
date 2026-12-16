import torch.nn.functional as F


def caption_loss(logits, targets, pad_id, label_smoothing=0.0):
    """Mean token-level CE over non-PAD targets. logits (B, T, V), targets (B, T)."""
    return F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), ignore_index=pad_id,
                           label_smoothing=label_smoothing)
