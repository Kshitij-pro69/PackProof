from pathlib import Path
import pytest

from src.labellens.nutrient_model import estimate_nutrients
from src.labellens.rules import check_product

SUGARS_MODEL = Path("models/nutrient/sugars.txt")


def test_estimate_never_produces_does_not_match():
    prod = {
        "labels_tags": ["en:low-sugar", "en:no-sugar", "en:low-fat", "en:high-proteins"],
        "ingredients_tags": [],
        "ingredients_text": "Sugar, glucose syrup, cocoa butter, palm oil",
        "categories_tags": ["en:chocolates"],
        "coarse_category": "chocolate_confectionery",
        "is_beverage": False,
        "region": "eu",
        "sugars": None,
        "fat": None,
        "proteins": None,
        "carbohydrates": None,
        "energy_kcal": None,
        "estimated_nutrients": {"sugars": 55.0, "fat": 30.0, "proteins": 3.0, "energy_kcal": 520.0},
    }
    verdicts = check_product(prod)
    assert len(verdicts) == 4
    for v in verdicts:
        assert v["verdict"] == "cannot_check"
        assert "Estimated from ingredients:" in v["evidence"]
        assert "not from the label" in v["evidence"]


@pytest.mark.skipif(not SUGARS_MODEL.exists(), reason="models/nutrient/sugars.txt not found")
def test_sugar_first_gets_higher_estimate_than_no_sugar():
    sweet = estimate_nutrients(
        "Sugar, wheat flour, cocoa butter, whole milk powder",
        coarse_category="biscuits",
        is_beverage=False,
    )
    plain = estimate_nutrients(
        "Wholegrain oats, water, salt, sunflower oil",
        coarse_category="biscuits",
        is_beverage=False,
    )
    assert sweet["sugars"] > plain["sugars"]
    assert sweet["sugars"] - plain["sugars"] > 10.0

    # Also verify live estimate inside check_product still stays cannot_check.
    res = check_product({
        "labels_tags": ["en:low-sugar"],
        "ingredients_tags": [],
        "ingredients_text": "Sugar, wheat flour, cocoa butter, whole milk powder",
        "categories_tags": ["en:biscuits"],
        "is_beverage": False,
        "region": "eu",
        "sugars": None,
    })
    assert res[0]["verdict"] == "cannot_check"
    assert "likely above the limit" in res[0]["evidence"]
