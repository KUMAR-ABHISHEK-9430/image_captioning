import json
import re
from collections import Counter

PAD, START, END, UNK = "<PAD>", "<START>", "<END>", "<UNK>"
SPECIALS = [PAD, START, END, UNK]

_word = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def normalize(text: str) -> list[str]:
    """Lowercase, drop punctuation, split into words."""
    return _word.findall(text.lower())


class WordTokenizer:
    """Word-level vocab; ids 0..3 are PAD, START, END, UNK."""

    def __init__(self, itos: list[str]):
        assert itos[:4] == SPECIALS
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}
        self.pad_id, self.start_id, self.end_id, self.unk_id = 0, 1, 2, 3

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, captions, min_freq: int = 5):
        counts = Counter(w for c in captions for w in normalize(c))
        words = sorted((w for w, n in counts.items() if n >= min_freq), key=lambda w: (-counts[w], w))
        return cls(SPECIALS + words)

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        """START + words (truncated to max_len) + END."""
        ids = [self.stoi.get(w, self.unk_id) for w in normalize(text)]
        if max_len is not None:
            ids = ids[:max_len]
        return [self.start_id, *ids, self.end_id]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == self.end_id:
                break
            if i in (self.pad_id, self.start_id):
                continue
            out.append(self.itos[i])
        return " ".join(out)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))
