#!/usr/bin/env python3
"""Corrected BMI calculation and display for the synthetic debugging examples."""


def calculate_bmi(weight, height):
    """Calculate BMI from kilograms and metres."""
    return weight / height**2


def get_bmi_category(bmi):
    """Return the category used in the exercise."""
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal weight"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def print_recommendations(category_ids):
    """Print one example recommendation per category ID, numbered from 1."""
    recommendations = [
        "Consider consulting a nutritionist",
        "Keep up the healthy habits",
        "Focus on balanced diet and exercise",
        "Consult healthcare provider for weight management",
    ]
    print("\nRecommendations:")
    for number, category_id in enumerate(category_ids, start=1):
        print(f"{number}. {recommendations[category_id - 1]}")


def main():
    examples = [
        ("Alice", 70, 1.75),
        ("Bob", 90, 1.80),
        ("Carol", 55, 1.60),
    ]
    for name, weight, height in examples:
        bmi = calculate_bmi(weight, height)
        print(f"{name}: BMI {bmi:.1f} ({get_bmi_category(bmi)})")
    print_recommendations([1, 2, 3, 4])
    print("Analysis complete!")


if __name__ == "__main__":
    main()
