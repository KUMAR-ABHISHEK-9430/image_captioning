from data.tokenizer import WordTokenizer, normalize


def test_normalize():
    assert normalize("A Dog, playing!  in the park.") == ["a", "dog", "playing", "in", "the", "park"]


def test_roundtrip_and_unk():
    tok = WordTokenizer.build(["a dog runs", "a dog sits", "a cat"], min_freq=2)
    assert tok.itos[:4] == ["<PAD>", "<START>", "<END>", "<UNK>"]
    ids = tok.encode("a dog flies")
    assert ids[0] == tok.start_id and ids[-1] == tok.end_id and tok.unk_id in ids
    assert tok.decode(ids) == "a dog <UNK>"


def test_truncation_keeps_end():
    tok = WordTokenizer.build(["a b c d"] * 5, min_freq=1)
    ids = tok.encode("a b c d", max_len=2)
    assert len(ids) == 4 and ids[-1] == tok.end_id
