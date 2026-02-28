import pytest

from logicformer.train import build_tokenizer
from logicformer.tokenizer import CharTokenizer


def test_encode_decode_roundtrip() -> None:
    tokenizer = build_tokenizer("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    text = "<EXPR> A&B <DEF> A=1, B=0 <SCRATCH> A&B = 1&0 = 0 <ANSWER> 0\n"
    token_ids = tokenizer.encode(text)
    assert tokenizer.decode(token_ids) == text


def test_unknown_character_raises() -> None:
    tokenizer = CharTokenizer("ab")
    with pytest.raises(ValueError, match="unknown character"):
        tokenizer.encode("ac")
