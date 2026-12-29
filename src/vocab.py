from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Vocab:
    def __init__(self, stoi: dict[str, int]):
        self.stoi = stoi
        self.itos = {i: s for s, i in stoi.items()}
        self.pad_id = stoi[PAD]
        self.unk_id = stoi[UNK]
        self.bos_id = stoi[BOS]
        self.eos_id = stoi[EOS]

    def __len__(self) -> int:
        return len(self.stoi)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.bos_id]
        for tok in tokenize(text)[: max_len - 2]:
            ids.append(self.stoi.get(tok, self.unk_id))
        ids.append(self.eos_id)
        if len(ids) < max_len:
            ids.extend([self.pad_id] * (max_len - len(ids)))
        return ids

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.stoi), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        stoi = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(stoi)

    @classmethod
    def build(cls, captions: list[str], min_freq: int = 2) -> "Vocab":
        counts: Counter[str] = Counter()
        for cap in captions:
            counts.update(tokenize(cap))
        stoi = {PAD: 0, UNK: 1, BOS: 2, EOS: 3}
        for tok, freq in counts.most_common():
            if freq >= min_freq:
                stoi[tok] = len(stoi)
        return cls(stoi)
