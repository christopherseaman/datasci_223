"""Regression checks for the fixed BMI script."""

from pathlib import Path
from runpy import run_path

import pytest


bmi = run_path(str(Path(__file__).with_name("03a_fixed_bmi.py")))


def test_bmi_uses_squared_height():
    assert bmi["calculate_bmi"](70, 1.75) == pytest.approx(22.8571428571)


@pytest.mark.parametrize(
    ("value", "category"),
    [(18.4, "Underweight"), (18.5, "Normal weight"), (25, "Overweight"), (30, "Obese")],
)
def test_category_boundaries(value, category):
    assert bmi["get_bmi_category"](value) == category


def test_recommendation_uses_requested_ids_once(capsys):
    bmi["print_recommendations"]([4, 1, 3, 2])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines == [
        "Recommendations:",
        "1. Consult healthcare provider for weight management",
        "2. Consider consulting a nutritionist",
        "3. Focus on balanced diet and exercise",
        "4. Keep up the healthy habits",
    ]
