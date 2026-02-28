from random import Random

import torch

from logicformer.dataset import (
    LogicFormulaDataset,
    build_fixed_test_samples,
)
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


def test_fixed_test_samples_are_unique_and_deterministic() -> None:
    samples_a = build_fixed_test_samples(
        variables="AB",
        max_formula_depth=3,
        stop_probability=0.4,
        seed=123,
        test_set_size=32,
    )
    samples_b = build_fixed_test_samples(
        variables="AB",
        max_formula_depth=3,
        stop_probability=0.4,
        seed=123,
        test_set_size=32,
    )
    assert samples_a == samples_b
    assert len(samples_a) == 32
    assert len(set(samples_a)) == 32


def test_train_stream_skips_holdout_samples() -> None:
    tokenizer = build_tokenizer("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    baseline = LogicFormulaDataset(
        tokenizer=tokenizer,
        variables="AB",
        sequence_length=24,
        max_formula_depth=3,
        stop_probability=0.4,
        seed=0,
    )
    rng = Random(0)
    first = baseline._sample_text(rng)
    second = baseline._sample_text(rng)

    filtered = LogicFormulaDataset(
        tokenizer=tokenizer,
        variables="AB",
        sequence_length=24,
        max_formula_depth=3,
        stop_probability=0.4,
        seed=0,
        excluded_texts=frozenset({first}),
    )
    batch = next(iter(filtered))
    window_ids = torch.cat([batch["input_ids"], batch["labels"][-1:]]).tolist()
    window_text = tokenizer.decode(window_ids)
    assert window_text == second[:25]
