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


class LogicFormulaDataset(IterableDataset):
    def __init__(
        self,
        tokenizer: CharTokenizer,
        variables: str,
        sequence_length: int,
        max_formula_depth: int,
        stop_probability: float,
        seed: int,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.variables = tuple(variables)
        self.sequence_length = sequence_length
        self.max_formula_depth = max_formula_depth
        self.stop_probability = stop_probability
        self.seed = seed

    def __iter__(self):
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        rng = Random(self.seed + worker_id)
        buffer: list[int] = []

        while True:
            while len(buffer) < self.sequence_length + 1:
                sample_text = self._sample_text(rng)
                buffer.extend(self.tokenizer.encode(sample_text))

            window = buffer[: self.sequence_length + 1]
            del buffer[: self.sequence_length + 1]

            input_ids = torch.tensor(window[:-1], dtype=torch.long)
            labels = torch.tensor(window[1:], dtype=torch.long)
            yield {"input_ids": input_ids, "labels": labels}

    def _sample_text(self, rng: Random) -> str:
        assignment = {var: bool(rng.getrandbits(1)) for var in self.variables}

        formula = sample_formula(
            rng=rng,
            variables=self.variables,
            max_depth=self.max_formula_depth,
            stop_probability=self.stop_probability,
        )
        expression_text = render_formula(formula)
        substituted_text = render_assigned_formula(formula, assignment)
        value = evaluate_formula(formula, assignment)
        value_char = "1" if value else "0"
        definitions = ", ".join(
            f"{var}={'1' if assignment[var] else '0'}" for var in self.variables
        )
        return (
            f"<EXPR> {expression_text} <DEF> {definitions} <SCRATCH> "
            f"{expression_text} = {substituted_text} = {value_char} <ANSWER> {value_char}\n"
        )
