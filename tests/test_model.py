import torch

from models.attention import MultiHeadAttention
from models.caption_model import CaptionModel
from models.projection import VisualProjection
from models.transformer_decoder import TransformerDecoder

B, T, N, V = 2, 7, 197, 50


def small_model(**kw):
    return CaptionModel(V, max_len=16, d_vis=768, d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0, **kw)


def test_projection_shape():
    assert VisualProjection(768, 512)(torch.randn(B, N, 768)).shape == (B, N, 512)


def test_attention_paths_agree():
    mha = MultiHeadAttention(64, 4).eval()
    x, mem = torch.randn(B, T, 64), torch.randn(B, N, 64)
    for kv, causal in [(None, True), (mem, False)]:
        fast, _ = mha(x, kv, causal=causal)
        slow, w = mha(x, kv, causal=causal, need_weights=True)
        torch.testing.assert_close(fast, slow, atol=1e-5, rtol=1e-4)
    assert w.shape == (B, 4, T, N)
    torch.testing.assert_close(w.sum(-1), torch.ones(B, 4, T))


def test_causal_mask_blocks_future():
    dec = TransformerDecoder(V, 16, 64, 2, 4, 128, 0.0).eval()
    mem = torch.randn(B, N, 64)
    a = torch.randint(4, V, (B, T))
    b = a.clone()
    b[:, 4:] = torch.randint(4, V, (B, T - 4))
    torch.testing.assert_close(dec(a, mem)[:, :4], dec(b, mem)[:, :4])
    assert not torch.allclose(dec(a, mem)[:, 4:], dec(b, mem)[:, 4:])


def test_self_attention_weights_are_lower_triangular():
    mha = MultiHeadAttention(64, 4).eval()
    _, w = mha(torch.randn(B, T, 64), causal=True, need_weights=True)
    assert torch.all(w.triu(1) == 0)


def test_cross_attention_uses_image():
    m = small_model().eval()
    tokens = torch.randint(4, V, (B, T))
    f = torch.randn(B, N, 768)
    assert not torch.allclose(m(f, tokens), m(f + torch.randn_like(f), tokens))


def test_visual_token_modes():
    f = torch.randn(B, N, 768)
    assert small_model(visual_tokens="cls").encode(f).shape == (B, 1, 64)
    assert small_model(visual_tokens="patches").encode(f).shape == (B, 196, 64)


def test_gradients_reach_all_params():
    m = small_model()
    logits = m(torch.randn(B, N, 768), torch.randint(4, V, (B, T)))
    logits.sum().backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not missing, missing


def test_generate_shape():
    out = small_model().eval().generate(torch.randn(B, N, 768), 1, 2, max_len=5)
    assert out.shape[0] == B and out.shape[1] <= 5


def test_initial_loss_near_uniform():
    import math

    from training.losses import caption_loss

    torch.manual_seed(0)
    m = CaptionModel(1000, 16, 768, dropout=0.0).eval()
    t = torch.randint(4, 1000, (8, 12))
    loss = caption_loss(m(torch.randn(8, N, 768) * 0.2, t[:, :-1]), t[:, 1:], 0)
    assert abs(loss.item() - math.log(1000)) < 1.0


def test_inverse_index_matches_repeated_images():
    m = small_model().eval()
    f = torch.randn(3, N, 768)
    inv = torch.tensor([0, 0, 1, 2, 2, 2])
    t = torch.randint(4, V, (6, T))
    torch.testing.assert_close(m(f, t, inv), m(f[inv], t))


def test_unfreeze_last_blocks():
    import pytest

    pytest.importorskip("transformers")
    from transformers import ViTConfig, ViTModel

    from models.vision_encoder import ViTEncoder

    enc = ViTEncoder.__new__(ViTEncoder)
    torch.nn.Module.__init__(enc)
    enc.vit = ViTModel(ViTConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64), add_pooling_layer=False)
    enc.freeze()
    enc.unfreeze_last(2)
    blocks = enc.vit.layers if hasattr(enc.vit, "layers") else enc.vit.encoder.layer
    trains = [all(p.requires_grad for p in b.parameters()) for b in blocks]
    assert trains == [False, False, True, True]
    assert not any(p.requires_grad for p in enc.vit.embeddings.parameters())


def test_lstm_decoder_shapes_and_attention():
    m = small_model(decoder="lstm").eval()
    f, t = torch.randn(B, N, 768), torch.randint(4, V, (B, T))
    logits, w = m(f, t, need_weights=True)
    assert logits.shape == (B, T, V) and w[0].shape == (B, 1, T, N)
    torch.testing.assert_close(w[0].sum(-1), torch.ones(B, 1, T))


def test_lstm_is_causal():
    m = small_model(decoder="lstm").eval()
    f = torch.randn(B, N, 768)
    a = torch.randint(4, V, (B, T))
    b = a.clone()
    b[:, 4:] = torch.randint(4, V, (B, T - 4))
    torch.testing.assert_close(m(f, a)[:, :4], m(f, b)[:, :4])


def test_rope_scores_depend_only_on_relative_position():
    from models.attention import apply_rope, rope_cache

    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)
    cos, sin = rope_cache(12, 16, "cpu")

    def score(m, n):
        return (apply_rope(q, cos[m : m + 1], sin[m : m + 1]) * apply_rope(k, cos[n : n + 1], sin[n : n + 1])).sum()

    torch.testing.assert_close(score(5, 2), score(9, 6))
    assert not torch.allclose(score(5, 2), score(5, 4))


def test_rope_decoder_causal_and_paths_agree():
    dec = TransformerDecoder(V, 16, 64, 2, 4, 128, 0.0, pos_encoding="rope").eval()
    assert dec.pos is None
    mem = torch.randn(B, N, 64)
    a = torch.randint(4, V, (B, T))
    b = a.clone()
    b[:, 4:] = torch.randint(4, V, (B, T - 4))
    torch.testing.assert_close(dec(a, mem)[:, :4], dec(b, mem)[:, :4])
    mha = MultiHeadAttention(64, 4, rope=True).eval()
    x = torch.randn(B, T, 64)
    torch.testing.assert_close(mha(x, causal=True)[0], mha(x, causal=True, need_weights=True)[0], atol=1e-5, rtol=1e-4)


def test_beam_one_equals_greedy_and_beam_not_worse():
    torch.manual_seed(0)
    m = small_model().eval()
    f = torch.randn(3, N, 768)
    g = m.generate(f, 1, 2, max_len=6)
    b1 = m.beam_search(f, 1, 2, max_len=6, beam=1)
    for x, y in zip(g, b1):
        n = min(len(x), len(y))
        assert torch.equal(x[:n], y[:n])

    def logp(seq):
        full = torch.cat([torch.ones(len(seq), 1, dtype=torch.long), seq], 1)
        lp = m(f, full[:, :-1]).log_softmax(-1).gather(-1, full[:, 1:, None]).squeeze(-1)
        mask = torch.cat([torch.ones(len(seq), 1, dtype=torch.bool), (full[:, 1:-1] != 2).cumprod(1).bool()], 1)
        return (lp * mask).sum(1)

    b4 = m.beam_search(f, 1, 2, max_len=6, beam=4)
    n = min(g.shape[1], b4.shape[1])
    assert torch.all(logp(b4[:, :n]) >= logp(g[:, :n]) - 1e-4)
