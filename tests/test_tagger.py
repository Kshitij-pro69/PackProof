from pathlib import Path
import pytest

from src.labellens.tagger import classify_items, split_ingredients, tagger_available

MODEL_PATH = Path("models/tagger/model.onnx")


def test_split_ingredients_positions_and_percentages():
    items = split_ingredients("Wheat flour (wheat, niacin) 60%, sugar 12.5%; salt")
    assert [(it["text"], it["position"]) for it in items] == [
        ("Wheat flour", 1),
        ("wheat", 1),
        ("niacin", 1),
        ("sugar", 2),
        ("salt", 3),
    ]


@pytest.mark.skipif(
    not MODEL_PATH.exists() or not tagger_available(),
    reason="models/tagger/model.onnx or onnxruntime not available",
)
@pytest.mark.parametrize(
    "text,expected",
    [
        ("sirop de glucose", "added_sugar"),
        ("Weizenmehl", "refined_flour"),
        ("farine complète", "whole_grain"),
        ("jus de citron", "other"),
    ],
)
def test_onnx_tagger_predictions(text, expected):
    out = classify_items([{"text": text, "position": 1}])
    assert len(out) == 1
    assert out[0]["label"] == expected
    assert out[0]["source"] == "tagger"
    assert 0.0 <= out[0]["confidence"] <= 1.0
