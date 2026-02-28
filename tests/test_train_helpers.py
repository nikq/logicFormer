import torch
import pytest

from logicformer.train import _auto_eval_interval, _loss_and_counts, _resolve_device


def test_auto_eval_interval_picks_nice_value() -> None:
    assert _auto_eval_interval(1000) == 100
    assert _auto_eval_interval(87) == 10
    assert _auto_eval_interval(12) == 2
    assert _auto_eval_interval(10) == 1


def test_loss_and_counts_returns_accuracy_parts() -> None:
    logits = torch.tensor(
        [
            [[5.0, 1.0, 0.0], [0.0, 4.0, 2.0]],
            [[1.0, 3.0, 0.5], [0.5, 0.2, 2.5]],
        ]
    )
    labels = torch.tensor([[0, 1], [1, 2]])
    loss, correct, total = _loss_and_counts(logits, labels)
    assert loss.item() > 0
    assert correct == 4
    assert total == 4


def test_resolve_device_auto_prefers_cuda(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _resolve_device("auto") == "cuda"


def test_resolve_device_auto_falls_back_to_cpu(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _resolve_device("auto") == "cpu"


def test_resolve_device_explicit_cuda_requires_cuda(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        _resolve_device("cuda")
