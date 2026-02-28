from __future__ import annotations

import string
from dataclasses import dataclass

VARIABLE_SET = string.ascii_uppercase


@dataclass(slots=True)
class TrainConfig:
    seed: int = 0
    device: str = "auto"
    batch_size: int = 32
    sequence_length: int = 128
    max_steps: int = 1000
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    log_interval: int = 20
    eval_interval: int = 0
    eval_batches: int = 20
    test_set_size: int = 512
    variables: str = VARIABLE_SET
    active_variables: int = 6
    max_formula_depth: int = 4
    stop_probability: float = 0.35
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.sequence_length <= 1:
            raise ValueError("sequence_length must be > 1")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be > 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if self.log_interval <= 0:
            raise ValueError("log_interval must be > 0")
        if self.eval_interval < 0:
            raise ValueError("eval_interval must be >= 0")
        if self.eval_batches <= 0:
            raise ValueError("eval_batches must be > 0")
        if self.test_set_size <= 0:
            raise ValueError("test_set_size must be > 0")
        if self.variables != VARIABLE_SET:
            raise ValueError("variables must be exactly A-Z")
        if self.active_variables <= 0 or self.active_variables > len(self.variables):
            raise ValueError("active_variables must be in [1, 26]")
        if self.max_formula_depth <= 0:
            raise ValueError("max_formula_depth must be > 0")
        if not (0.0 < self.stop_probability < 1.0):
            raise ValueError("stop_probability must be in (0.0, 1.0)")
        if self.d_model <= 0:
            raise ValueError("d_model must be > 0")
        if self.nhead <= 0:
            raise ValueError("nhead must be > 0")
        if self.d_model % self.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be > 0")
        if self.dim_feedforward <= 0:
            raise ValueError("dim_feedforward must be > 0")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0.0, 1.0)")
