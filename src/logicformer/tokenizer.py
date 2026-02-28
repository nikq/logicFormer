from __future__ import annotations


class CharTokenizer:
    def __init__(self, alphabet: str):
        if len(alphabet) == 0:
            raise ValueError("alphabet must not be empty")
        if len(set(alphabet)) != len(alphabet):
            raise ValueError("alphabet characters must be unique")
        self._alphabet = alphabet
        self._char_to_id = {char: idx for idx, char in enumerate(alphabet)}

    @property
    def vocab_size(self) -> int:
        return len(self._alphabet)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for char in text:
            if char not in self._char_to_id:
                raise ValueError(f"unknown character for tokenizer: {char!r}")
            ids.append(self._char_to_id[char])
        return ids

    def decode(self, ids: list[int]) -> str:
        decoded: list[str] = []
        for idx in ids:
            if idx < 0 or idx >= self.vocab_size:
                raise ValueError(f"token id out of range: {idx}")
            decoded.append(self._alphabet[idx])
        return "".join(decoded)
