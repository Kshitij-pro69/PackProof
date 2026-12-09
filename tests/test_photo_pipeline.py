import pytest
from src.labellens.claim_detector import detect_claims_from_text
from src.labellens.nutrition_parser import parse_nutrition
from src.labellens.ocr import extract_ingredients_section


@pytest.mark.parametrize(
    "text,expected_in,expected_not_in",
    [
        ("Sans sucres ajoutés! Riche en protéines", ["no_added_sugar", "high_protein"], ["sugar_free"]),
        ("Ohne Zuckerzusatz & Vollkorn", ["no_added_sugar", "wholegrain"], ["sugar_free"]),
        ("Sin azúcares añadidos, bajo en grasas", ["no_added_sugar", "low_fat"], ["sugar_free"]),
        ("Senza zuccheri aggiunti, fonte di proteine", ["no_added_sugar", "source_of_protein"], []),
        ("Zonder toegevoegde suikers - 0% vet", ["no_added_sugar", "fat_free"], []),
        ("Sugar-free, 30% less fat, multigrain atta", ["sugar_free", "reduced_fat", "wholegrain"], ["low_fat"]),
        ("Low sugar, 50% weniger Zucker", ["reduced_sugar"], ["low_sugar"]),
    ],
)
def test_detect_claims_from_text_multilingual(text, expected_in, expected_not_in):
    got = detect_claims_from_text(text)
    for c in expected_in:
        assert c in got
    for c in expected_not_in:
        assert c not in got


def test_parse_nutrition_english_two_columns():
    snippet = """
    Nutrition Information   Per 100g   Per 30g serving
    Energy                  1850kJ / 442kcal   555kJ / 133kcal
    Fat                     14.5g      4.4g
    of which saturates      3.2g       1.0g
    Carbohydrate            62.0g      18.6g
    of which sugars         <0.5g      <0.5g
    Fibre                   7.8g       2.3g
    Protein                 11.2g      3.4g
    Salt                    0.85g      0.26g
    """
    parsed = parse_nutrition(snippet)
    out = parsed["values"]
    assert parsed["basis"] == "per_100g"
    assert out["energy_kcal"] == 442.0
    assert out["fat"] == 14.5
    assert out["carbohydrates"] == 62.0
    assert out["sugars"] == 0.5
    assert out["fiber"] == 7.8
    assert out["proteins"] == 11.2
    assert out["salt"] == 0.85


def test_parse_nutrition_french_commas_and_kj_only():
    snippet = """
    Valeurs nutritionnelles moyennes pour 100 g | par portion (25 g)
    Énergie 1674 kJ | 418 kJ
    Matières grasses 12,4 g | 3,1 g
    dont acides gras saturés 2,1 g | 0,5 g
    Glucides 58,0 g | 14,5 g
    dont sucres 4,8 g | 1,2 g
    Fibres alimentaires 6,5 g | 1,6 g
    Protéines 9,2 g | 2,3 g
    Sel 0,60 g | 0,15 g
    """
    parsed = parse_nutrition(snippet)
    out = parsed["values"]
    assert parsed["basis"] == "per_100g"
    assert out["energy_kcal"] == pytest.approx(400.1, abs=0.2)
    assert out["fat"] == 12.4
    assert out["carbohydrates"] == 58.0
    assert out["sugars"] == 4.8
    assert out["fiber"] == 6.5
    assert out["proteins"] == 9.2
    assert out["salt"] == 0.6


def test_parse_nutrition_german_table():
    snippet = """
    Durchschnittliche Nährwerte pro 100 g   pro Portion
    Brennwert 1520 kJ / 360 kcal            456 kJ / 108 kcal
    Fett 3,5 g                              1,1 g
    davon gesättigte Fettsäuren 0,8 g       0,2 g
    Kohlenhydrate 64,2 g                    19,3 g
    davon Zucker 11,5 g                     3,5 g
    Ballaststoffe 9,0 g                     2,7 g
    Eiweiß 13,4 g                           4,0 g
    Salz 1,1 g                              0,33 g
    """
    parsed = parse_nutrition(snippet)
    out = parsed["values"]
    assert parsed["basis"] == "per_100g"
    assert out["energy_kcal"] == 360.0
    assert out["fat"] == 3.5
    assert out["carbohydrates"] == 64.2
    assert out["sugars"] == 11.5
    assert out["fiber"] == 9.0
    assert out["proteins"] == 13.4
    assert out["salt"] == 1.1


def test_parse_nutrition_spanish_and_dutch_ocr_noisy():
    es_snippet = """
    Información nutricional por 100 ml   por 250 ml
    Valor energético 180 kJ / 43 kcal    450 kJ / 108 kcal
    Grasas < 0,5 g                       < 0,5 g
    de las cuales saturadas 0,1 g        0,2 g
    Hidratos de carbono 10,2 g           25,5 g
    de los cuales azúcares 9,8 g         24,5 g
    Fibra alimentaria 0,4 g              1,0 g
    Proteínas 0,6 g                      1,5 g
    Sal 0,02 g                           0,05 g
    """
    es = parse_nutrition(es_snippet)["values"]
    assert es["energy_kcal"] == 43.0
    assert es["fat"] == 0.5
    assert es["carbohydrates"] == 10.2
    assert es["sugars"] == 9.8
    assert es["fiber"] == 0.4
    assert es["proteins"] == 0.6
    assert es["salt"] == 0.02

    nl_snippet = """
    Voedingswaarde per 100 g
    Energie 210 kcal
    Vetten 8,0 g
    waarvan verzadigde vetzuren 1,2 g
    Koolhydraten 20,5 g
    waarvan suikers 2,4 g
    Voedingsvezels 4,1 g
    Eiwitten 12,0 g
    Zout 0,9 g
    """
    nl = parse_nutrition(nl_snippet)["values"]
    assert nl["energy_kcal"] == 210.0
    assert nl["fat"] == 8.0
    assert nl["carbohydrates"] == 20.5
    assert nl["sugars"] == 2.4
    assert nl["fiber"] == 4.1
    assert nl["proteins"] == 12.0
    assert nl["salt"] == 0.9


def test_parse_nutrition_hot_tamales_real_ocr():
    # Real PaddleOCR output from eval/samples/hot_tamales_nutrition.png
    snippet = """
    lutrition Facts
    erving Size 20 pieces (40g)
    ervings Per Container about 3.5
    nount Per Serving
    alories 140 Calories from Fat 0
    % Daily Value*
    otal Fat Og 0%
    Saturated Fat Og 0%
    Trans Fat Og
    Cholesterol Omg 0%
    Sodlum 30mg 1%
    Total Carbohydrate 36g 12%
    Sugars 25g
    Protein Og
    Not a significant source of Fiber,
    Vitamin A, Vitamin C. Calcium,
    and Iron
    """
    parsed = parse_nutrition(snippet)
    out = parsed["values"]
    assert parsed["basis"] == "converted_from_serving"
    assert parsed["serving_g"] == 40.0
    assert out["energy_kcal"] == 350.0
    assert out["fat"] == 0.0
    assert out["carbohydrates"] == 90.0
    assert out["sugars"] == 62.5
    assert out["proteins"] == 0.0
    assert out["salt"] == pytest.approx(0.19, abs=0.01)


def test_parse_nutrition_ocr_zero_next_to_digits_and_dot():
    snippet = """
    Nutrition per 100g
    Energy 14O kcal
    Fat O.5g
    Carbohydrates 2Og
    Sugars O.5g
    Protein 1Og
    """
    out = parse_nutrition(snippet)["values"]
    assert out["energy_kcal"] == 140.0
    assert out["fat"] == 0.5
    assert out["carbohydrates"] == 20.0
    assert out["sugars"] == 0.5
    assert out["proteins"] == 10.0


def test_extract_ingredients_section():
    full = (
        "WILD FOREST HONEY. Ingredients: Raw honey, cinnamon. "
        "Nutritional values per 100g: Energy 304 kcal. Store in a cool dry place."
    )
    assert extract_ingredients_section(full) == "Raw honey, cinnamon."
    assert extract_ingredients_section("Oats, water, salt") == "Oats, water, salt"
    de = "Bio Hafer. Zutaten: Vollkornhaferflocken, Rosinen. Mindestens haltbar bis Ende."
    assert extract_ingredients_section(de) == "Vollkornhaferflocken, Rosinen."
