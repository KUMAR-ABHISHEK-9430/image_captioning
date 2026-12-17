import torch


def occlusion_map(ex, pixels, ids, t, window=32, stride=16, fill=127):
    """Drop in P(word t) when a window x window square is greyed out. Returns (H', W') map."""
    _, _, h, w = pixels.shape
    ys, xs = range(0, h - window + 1, stride), range(0, w - window + 1, stride)
    variants = pixels.repeat(len(ys) * len(xs), 1, 1, 1)
    k = 0
    for y in ys:
        for x in xs:
            variants[k, :, y : y + window, x : x + window] = fill
            k += 1
    base = ex.word_prob(ex.features(pixels), ids, t)
    occ = ex.word_prob(ex.features(variants), ids, t)
    return (base - occ).reshape(len(ys), len(xs)), base.item()


def patch_occlusion_scores(ex, pixels, ids, t, patch=16, fill=127):
    """Probability drop per single patch (g*g,), used to rank patches for the deletion test."""
    g = pixels.shape[-1] // patch
    variants = pixels.repeat(g * g, 1, 1, 1)
    for k in range(g * g):
        y, x = divmod(k, g)
        variants[k, :, y * patch : (y + 1) * patch, x * patch : (x + 1) * patch] = fill
    base = ex.word_prob(ex.features(pixels), ids, t)
    return base - ex.word_prob(ex.features(variants), ids, t)
