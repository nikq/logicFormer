from __future__ import annotations

import argparse

from logicformer.config import TrainConfig
from logicformer.train import train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train causal transformer on logic formulas.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Training device. auto picks cuda when available, else cpu.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=0,
        help="Evaluation interval in steps. Use 0 to auto-select a nice interval.",
    )
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--test-set-size", type=int, default=512)
    parser.add_argument("--active-variables", type=int, default=6)
    parser.add_argument("--max-formula-depth", type=int, default=4)
    parser.add_argument("--stop-probability", type=float, default=0.35)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dim-feedforward", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    config = TrainConfig(
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        eval_batches=args.eval_batches,
        test_set_size=args.test_set_size,
        active_variables=args.active_variables,
        max_formula_depth=args.max_formula_depth,
        stop_probability=args.stop_probability,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
    )
    train(config)


if __name__ == "__main__":
    main()
