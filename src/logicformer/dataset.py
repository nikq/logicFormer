from __future__ import annotations

from random import Random

import torch
from torch.utils.data import IterableDataset, get_worker_info

from logicformer.formula import (
    evaluate_formula,
    render_assigned_formula,
    render_formula,
    sample_formula,
)
from logicformer.tokenizer import CharTokenizer


def sample_logic_example(
    rng: Random,
    variables: tuple[str, ...],
    max_formula_depth: int,
    stop_probability: float,
) -> str:
    assignment = {var: bool(rng.getrandbits(1)) for var in variables}
    formula = sample_formula(
        rng=rng,
        variables=variables,
        max_depth=max_formula_depth,
        stop_probability=stop_probability,
    )
    expression_text = render_formula(formula)
    substituted_text = render_assigned_formula(formula, assignment)
    value = evaluate_formula(formula, assignment)
    value_char = "1" if value else "0"
    definitions = ", ".join(f"{var}={'1' if assignment[var] else '0'}" for var in variables)
    return (
        f"<EXPR> {expression_text} <DEF> {definitions} <SCRATCH> "
        f"{expression_text} = {substituted_text} = {value_char} <ANSWER> {value_char}\n"
    )


def build_fixed_test_samples(
    variables: str,
    max_formula_depth: int,
    stop_probability: float,
    seed: int,
    test_set_size: int,
) -> tuple[str, ...]:
    rng = Random(seed)
    variable_tuple = tuple(variables)
    samples: list[str] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = test_set_size * 100

    while len(samples) < test_set_size:
        if attempts >= max_attempts:
            raise ValueError(
                "failed to build unique fixed test set; increase formula complexity or reduce test_set_size"
            )
        sample = sample_logic_example(
            rng=rng,
            variables=variable_tuple,
            max_formula_depth=max_formula_depth,
            stop_probability=stop_probability,
        )
        attempts += 1
        if sample in seen:
            continue
        seen.add(sample)
        samples.append(sample)

    return tuple(samples)


class LogicFormulaDataset(IterableDataset):
    def __init__(
        self,
        tokenizer: CharTokenizer,
        variables: str,
        sequence_length: int,
        max_formula_depth: int,
        stop_probability: float,
        seed: int,
        excluded_texts: frozenset[str] | None = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.variables = tuple(variables)
        self.sequence_length = sequence_length
        self.max_formula_depth = max_formula_depth
        self.stop_probability = stop_probability
        self.seed = seed
        self.excluded_texts = excluded_texts

    def __iter__(self):
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        rng = Random(self.seed + worker_id)
        buffer: list[int] = []

        while True:
            while len(buffer) < self.sequence_length + 1:
                sample_text = self._sample_text(rng)
                if self.excluded_texts is not None and sample_text in self.excluded_texts:
                    continue
                buffer.extend(self.tokenizer.encode(sample_text))

            window = buffer[: self.sequence_length + 1]
            del buffer[: self.sequence_length + 1]

            input_ids = torch.tensor(window[:-1], dtype=torch.long)
            labels = torch.tensor(window[1:], dtype=torch.long)
            yield {"input_ids": input_ids, "labels": labels}

    def _sample_text(self, rng: Random) -> str:
        return sample_logic_example(
            rng=rng,
            variables=self.variables,
            max_formula_depth=self.max_formula_depth,
            stop_probability=self.stop_probability,
        )


class FixedTextStreamDataset(IterableDataset):
    def __init__(
        self,
        tokenizer: CharTokenizer,
        sequence_length: int,
        samples: tuple[str, ...],
    ):
        super().__init__()
        if len(samples) == 0:
            raise ValueError("samples must not be empty")
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.samples = samples

    def __iter__(self):
        buffer: list[int] = []
        index = 0
        sample_count = len(self.samples)

        while True:
            while len(buffer) < self.sequence_length + 1:
                sample_text = self.samples[index]
                index = (index + 1) % sample_count
                buffer.extend(self.tokenizer.encode(sample_text))

            window = buffer[: self.sequence_length + 1]
            del buffer[: self.sequence_length + 1]

            input_ids = torch.tensor(window[:-1], dtype=torch.long)
            labels = torch.tensor(window[1:], dtype=torch.long)
            yield {"input_ids": input_ids, "labels": labels}
