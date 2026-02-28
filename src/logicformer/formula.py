from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Sequence


@dataclass(frozen=True, slots=True)
class Formula:
    op: str
    value: str | None = None
    left: "Formula | None" = None
    right: "Formula | None" = None


_BINARY_OPS = ("and", "or", "xor", "imp")
_BINARY_SYMBOLS = {
    "and": "&",
    "or": "|",
    "xor": "^",
    "imp": ">",
}


def sample_formula(
    rng: Random,
    variables: Sequence[str],
    max_depth: int,
    stop_probability: float,
) -> Formula:
    return _sample_formula(rng, variables, max_depth, stop_probability, depth=0)


def _sample_formula(
    rng: Random,
    variables: Sequence[str],
    max_depth: int,
    stop_probability: float,
    depth: int,
) -> Formula:
    if depth >= max_depth or rng.random() < stop_probability:
        return Formula(op="var", value=rng.choice(variables))

    if rng.random() < 0.25:
        child = _sample_formula(rng, variables, max_depth, stop_probability, depth + 1)
        return Formula(op="not", left=child)

    op = rng.choice(_BINARY_OPS)
    left = _sample_formula(rng, variables, max_depth, stop_probability, depth + 1)
    right = _sample_formula(rng, variables, max_depth, stop_probability, depth + 1)
    return Formula(op=op, left=left, right=right)


def render_formula(formula: Formula) -> str:
    return _render_formula(formula=formula, assignment=None, wrap_binary=False)


def render_assigned_formula(formula: Formula, assignment: dict[str, bool]) -> str:
    return _render_formula(formula=formula, assignment=assignment, wrap_binary=False)


def _render_formula(
    formula: Formula,
    assignment: dict[str, bool] | None,
    wrap_binary: bool,
) -> str:
    if formula.op == "var":
        if formula.value is None:
            raise ValueError("var formula requires value")
        if assignment is None:
            return formula.value
        return "1" if assignment[formula.value] else "0"

    if formula.op == "not":
        if formula.left is None:
            raise ValueError("not formula requires left child")
        child = _render_formula(
            formula=formula.left,
            assignment=assignment,
            wrap_binary=formula.left.op != "var",
        )
        if formula.left.op == "var":
            return f"~{child}"
        return f"~{child}"

    if formula.op in _BINARY_SYMBOLS:
        if formula.left is None or formula.right is None:
            raise ValueError(f"{formula.op} formula requires left and right children")
        left = _render_formula(
            formula=formula.left,
            assignment=assignment,
            wrap_binary=formula.left.op in _BINARY_SYMBOLS,
        )
        right = _render_formula(
            formula=formula.right,
            assignment=assignment,
            wrap_binary=formula.right.op in _BINARY_SYMBOLS,
        )
        body = f"{left}{_BINARY_SYMBOLS[formula.op]}{right}"
        if wrap_binary:
            return f"({body})"
        return body

    raise ValueError(f"unsupported op: {formula.op}")


def evaluate_formula(formula: Formula, assignment: dict[str, bool]) -> bool:
    if formula.op == "var":
        if formula.value is None:
            raise ValueError("var formula requires value")
        return assignment[formula.value]

    if formula.op == "not":
        if formula.left is None:
            raise ValueError("not formula requires left child")
        return not evaluate_formula(formula.left, assignment)

    if formula.op == "and":
        if formula.left is None or formula.right is None:
            raise ValueError("and formula requires left and right children")
        return evaluate_formula(formula.left, assignment) and evaluate_formula(
            formula.right, assignment
        )

    if formula.op == "or":
        if formula.left is None or formula.right is None:
            raise ValueError("or formula requires left and right children")
        return evaluate_formula(formula.left, assignment) or evaluate_formula(
            formula.right, assignment
        )

    if formula.op == "xor":
        if formula.left is None or formula.right is None:
            raise ValueError("xor formula requires left and right children")
        return evaluate_formula(formula.left, assignment) ^ evaluate_formula(
            formula.right, assignment
        )

    if formula.op == "imp":
        if formula.left is None or formula.right is None:
            raise ValueError("imp formula requires left and right children")
        left = evaluate_formula(formula.left, assignment)
        right = evaluate_formula(formula.right, assignment)
        return (not left) or right

    raise ValueError(f"unsupported op: {formula.op}")
