import pytest
from src.labellens.ingredient_classes import id_to_class


@pytest.mark.parametrize(
    "tag_id,expected",
    [
        ("en:high-fructose-corn-syrup", "added_sugar"),
        ("en:e955", "sweetener"),
        ("en:e420i", "sweetener"),
        ("en:sweetener", "sweetener"),
        ("en:saccharina-japonica", "other"),
        ("en:whole-goat-milk", "other"),
        ("en:carob-seed-flour", "other"),
        ("en:brown-rice-flour", "whole_grain"),
        ("en:lactose", "added_sugar"),
        ("en:sweet-potato", "other"),
        ("en:concentrated-lemon-juice", "other"),
        ("en:wheat-flour", "refined_flour"),
        ("en:isomalto-oligosaccharide", "debatable_sugar"),
        ("en:barley-malt-extract", "debatable_sugar"),
        ("en:flour-treatment-agent", "other"),
        ("en:sugar-coating", "added_sugar"),
        ("en:dextrose", "added_sugar"),
        ("en:sucrose", "added_sugar"),
        ("en:rosemary", "other"),
        ("en:rose-hip", "other"),
        ("en:roselle-flower", "other"),
        ("en:sweetened-condensed-milk", "added_sugar"),
        ("en:trehalose", "added_sugar"),
        ("en:concentrated-mushroom-juice", "other"),
        ("en:graham-flour", "whole_grain"),
    ],
)
def test_id_to_class(tag_id, expected):
    assert id_to_class(tag_id) == expected
