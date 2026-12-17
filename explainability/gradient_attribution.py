import torch


def grad_x_input(ex, feats, ids, t):
    """|grad * input| of the word-t logit w.r.t. encoder output tokens -> (N,).

    Caveat: after 12 ViT layers token i is not purely patch i, so this is token-level, not pixel-level.
    """
    f = feats.clone().requires_grad_(True)
    logits = ex.model(f, ex.prefix(ids[:t]))[:, -1]
    logits[0, ids[t]].backward()
    return (f.grad * f).sum(-1).abs()[0].detach()
