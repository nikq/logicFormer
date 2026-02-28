from random import Random

from logicformer.dataset import LogicFormulaDataset
from logicformer.train import build_tokenizer


def test_sample_text_matches_tagged_format() -> None:
    tokenizer = build_tokenizer("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    dataset = LogicFormulaDataset(
        tokenizer=tokenizer,
        variables="AB",
        sequence_length=64,
        max_formula_depth=3,
        stop_probability=0.4,
        seed=0,
    )
    text = dataset._sample_text(Random(0))
    assert text.startswith("<EXPR> ")
    assert " <DEF> " in text
    assert " <SCRATCH> " in text
    assert " <ANSWER> " in text
    assert "A=" in text
    assert "B=" in text
    assert text.endswith("\n")
