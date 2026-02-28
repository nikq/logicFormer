from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from logicformer.config import TrainConfig
from logicformer.dataset import (
    FixedTextStreamDataset,
    LogicFormulaDataset,
    build_fixed_test_samples,
)
from logicformer.model import CausalTransformer
from logicformer.tokenizer import CharTokenizer


def build_tokenizer(variables: str) -> CharTokenizer:
    alphabet = "<EXPR> <DEF> <SCRATCH> <ANSWER>,=01~&|^()\n" + variables
    unique_alphabet = "".join(dict.fromkeys(alphabet))
    return CharTokenizer(unique_alphabet)


def _loss_and_counts(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, int, int]:
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
    )
    predictions = logits.argmax(dim=-1)
    correct = int((predictions == labels).sum().item())
    total = labels.numel()
    return loss, correct, total


def _resolve_device(requested_device: str) -> str:
    if requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("device=cuda requested, but CUDA is unavailable")
    return requested_device


def _evaluate(
    model: CausalTransformer,
    dataloader: Iterable[dict[str, torch.Tensor]],
    device: str,
    batches: int,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    with torch.no_grad():
        for step, batch in enumerate(dataloader, start=1):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            logits = model(input_ids)
            loss, correct, count = _loss_and_counts(logits, labels)
            total_loss += loss.item() * count
            total_correct += correct
            total_tokens += count
            if step >= batches:
                break

    model.train()
    mean_loss = total_loss / total_tokens
    accuracy = total_correct / total_tokens
    return mean_loss, accuracy


def _auto_eval_interval(max_steps: int, target_evals: int = 8) -> int:
    raw_interval = max_steps / target_evals
    if raw_interval <= 1:
        return 1

    exponent = int(math.floor(math.log10(raw_interval)))
    magnitude = 10**exponent
    candidates = [magnitude, 2 * magnitude, 5 * magnitude, 10 * magnitude]
    return min(candidates, key=lambda value: (abs(value - raw_interval), -value))


def train(config: TrainConfig) -> None:
    config.validate()
    torch.manual_seed(config.seed)
    device = _resolve_device(config.device)
    eval_interval = (
        config.eval_interval
        if config.eval_interval > 0
        else _auto_eval_interval(config.max_steps)
    )
    print(f"device={device}")
    print(f"eval_interval={eval_interval}")
    active_variables = config.variables[: config.active_variables]

    tokenizer = build_tokenizer(config.variables)
    test_samples = build_fixed_test_samples(
        variables=active_variables,
        max_formula_depth=config.max_formula_depth,
        stop_probability=config.stop_probability,
        seed=config.seed + 10_000,
        test_set_size=config.test_set_size,
    )
    test_sample_set = frozenset(test_samples)
    print(f"test_set_size={len(test_samples)}")

    train_dataset = LogicFormulaDataset(
        tokenizer=tokenizer,
        variables=active_variables,
        sequence_length=config.sequence_length,
        max_formula_depth=config.max_formula_depth,
        stop_probability=config.stop_probability,
        seed=config.seed,
        excluded_texts=test_sample_set,
    )
    test_dataset = FixedTextStreamDataset(
        tokenizer=tokenizer,
        sequence_length=config.sequence_length,
        samples=test_samples,
    )

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, num_workers=0)

    model = CausalTransformer(
        vocab_size=tokenizer.vocab_size,
        sequence_length=config.sequence_length,
        d_model=config.d_model,
        nhead=config.nhead,
        num_layers=config.num_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    for step, batch in enumerate(train_loader, start=1):
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        loss, _, _ = _loss_and_counts(logits, labels)
        loss.backward()
        optimizer.step()

        if step == 1 or step % config.log_interval == 0 or step == config.max_steps:
            print(f"step={step} train_loss={loss.item():.4f}")

        if step % eval_interval == 0 or step == config.max_steps:
            test_loss, test_accuracy = _evaluate(
                model=model,
                dataloader=test_loader,
                device=device,
                batches=config.eval_batches,
            )
            print(f"step={step} test_loss={test_loss:.4f} test_acc={test_accuracy:.4f}")

        if step >= config.max_steps:
            break
