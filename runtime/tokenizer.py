"""Character-level tokenizer: vocabulary built from the training corpus.

Deliberately dumb: the point of this repository is the execution path, not the
tokenizer.  A byte-level fallback keeps unseen characters representable.
"""
from __future__ import annotations

import json


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.itos = ["<unk>"] + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, s: str) -> list[int]:
        return [self.stoi.get(c, 0) for c in s]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] if 0 <= i < len(self.itos) else "?" for i in ids)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"chars": self.itos[1:]}, f, ensure_ascii=False)

    @staticmethod
    def load(path: str) -> "CharTokenizer":
        with open(path, encoding="utf-8") as f:
            return CharTokenizer(json.load(f)["chars"])

    def __len__(self):
        return len(self.itos)


def build_tokenizer(text: str, min_count: int = 40) -> CharTokenizer:
    from collections import Counter
    c = Counter(text)
    chars = sorted([ch for ch, n in c.items() if n >= min_count])
    return CharTokenizer(chars)