from random import Random

from logicformer.formula import Formula, evaluate_formula, render_formula, sample_formula


def test_render_and_evaluate_manual_formula() -> None:
    formula = Formula(
        op="and",
        left=Formula(op="var", value="A"),
        right=Formula(op="not", left=Formula(op="var", value="B")),
    )
    assert render_formula(formula) == "A&~B"
    assert evaluate_formula(formula, {"A": True, "B": False}) is True
    assert evaluate_formula(formula, {"A": True, "B": True}) is False


def test_sample_formula_uses_allowed_variables() -> None:
    rng = Random(1)
    variables = ("A", "B", "C")
    formula = sample_formula(
        rng=rng,
        variables=variables,
        max_depth=4,
        stop_probability=0.3,
    )
    rendered = render_formula(formula)
    symbols_in_formula = {char for char in rendered if char.isalpha()}
    assert symbols_in_formula.issubset(set(variables))
