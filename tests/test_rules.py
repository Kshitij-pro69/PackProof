from src.labellens import check_product, detect_claims


def _base(**overrides) -> dict:
    prod = {
        "labels_tags": [],
        "ingredients_tags": [],
        "ingredients_text": "",
        "categories_tags": [],
        "is_beverage": False,
        "region": "eu",
        "sugars": None,
        "fat": None,
        "proteins": None,
        "carbohydrates": None,
        "polyols": None,
        "fiber": None,
        "energy_kcal": None,
    }
    prod.update(overrides)
    return prod


def test_lemon_juice_not_flagged():
    res = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_tags=["en:apple", "en:lemon-juice", "en:concentrated-lemon-juice"],
    ))
    assert res[0]["verdict"] == "matches"


def test_maltodextrin_worth_knowing():
    res = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_tags=["en:oats", "en:maltodextrin"],
    ))
    assert res[0]["verdict"] == "worth_knowing"


def test_apple_juice_concentrate_biscuit_vs_juice():
    biscuit = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_tags=["en:wheat", "en:concentrated-apple-juice"],
        categories_tags=["en:biscuits"],
    ))
    assert biscuit[0]["verdict"] == "does_not_match"

    juice = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_tags=["en:apple-juice", "en:concentrated-apple-juice"],
        categories_tags=["en:fruit-juices"],
    ))
    assert juice[0]["verdict"] == "matches"


def test_comparative_suppresses_low_sugar():
    detected = detect_claims(["en:reduced-sugar", "en:low-sugar", "en:low-or-no-sugar"])
    assert detected["claims"] == []
    assert detected["comparative"] == ["reduced_sugar"]

    res = check_product(_base(
        labels_tags=["en:reduced-sugar", "en:low-sugar"],
        sugars=18.0,
    ))
    assert len(res) == 1
    assert res[0]["verdict"] == "comparative"


def test_low_sugar_drink_vs_solid():
    drink = check_product(_base(
        labels_tags=["en:low-sugar"],
        is_beverage=True,
        sugars=2.0,
    ))
    assert drink[0]["verdict"] == "matches"

    solid = check_product(_base(
        labels_tags=["en:low-sugar"],
        is_beverage=False,
        sugars=6.0,
    ))
    assert solid[0]["verdict"] == "does_not_match"


def test_diet_drink_not_inconsistent():
    res = check_product(_base(
        labels_tags=["en:no-sugar"],
        is_beverage=True,
        sugars=0.0,
        fat=0.0,
        proteins=0.0,
        carbohydrates=0.0,
        energy_kcal=1.0,
    ))
    assert res[0]["verdict"] == "matches"


def test_impossible_kcal_inconsistent_data():
    res = check_product(_base(
        labels_tags=["en:high-proteins"],
        proteins=20.0,
        energy_kcal=1475.0,
    ))
    assert res[0]["verdict"] == "inconsistent_data"


def test_high_protein_ratio_below_threshold():
    res = check_product(_base(
        labels_tags=["en:high-proteins"],
        proteins=17.0,
        carbohydrates=60.0,
        fat=10.0,
        energy_kcal=400.0,
    ))
    assert res[0]["verdict"] == "does_not_match"


def test_wholegrain_first_ingredient():
    bad = check_product(_base(
        labels_tags=["en:whole-grain"],
        ingredients_text="Maida, sugar, oats",
    ))
    assert bad[0]["verdict"] == "does_not_match"

    good = check_product(_base(
        labels_tags=["en:100-whole-grain"],
        ingredients_text="Whole wheat flour (atta), sugar",
    ))
    assert good[0]["verdict"] == "matches"


def test_missing_sugars_cannot_check():
    res = check_product(_base(
        labels_tags=["en:low-sugar"],
        sugars=None,
    ))
    assert res[0]["verdict"] == "cannot_check"


def test_us_region_note_and_keyword_fallback():
    res = check_product(_base(
        labels_tags=["en:low-sugar", "en:no-added-sugar"],
        region="us",
        sugars=3.0,
        ingredients_text="Oats, honey, salt",
    ))
    by_claim = {r["claim"]: r for r in res}
    assert "US rules measure per serving" in by_claim["low_sugar"]["rule"]
    assert by_claim["no_added_sugar"]["verdict"] == "does_not_match"
    assert "honey" in by_claim["no_added_sugar"]["evidence"].lower()


def test_polyols_gum_not_inconsistent():
    res = check_product(_base(
        labels_tags=["en:no-sugar"],
        sugars=0.0,
        fat=0.0,
        proteins=0.0,
        carbohydrates=60.0,
        polyols=55.0,
        energy_kcal=135.0,
    ))
    assert res[0]["verdict"] == "matches"


def test_colouring_concentrate_not_flagged():
    res = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_tags=["en:apple", "en:concentrated-black-carrot-juice"],
    ))
    assert res[0]["verdict"] == "matches"


def test_wholegrain_html_and_colon_brackets_cleaned():
    html_res = check_product(_base(
        labels_tags=["en:whole-grain"],
        ingredients_text='<span class="allergen">Wheat flour</span>, sugar',
    ))
    assert html_res[0]["verdict"] == "does_not_match"

    colon_res = check_product(_base(
        labels_tags=["en:whole-grain"],
        ingredients_text="Bagel half: (organic wheat flour, water)",
    ))
    assert colon_res[0]["verdict"] == "does_not_match"


def test_lemon_and_lime_concentrates_not_flagged():
    for tag in ("en:lime-juice-concentrate", "en:carbonated-water-lemon-juice-from-concentrate"):
        res = check_product(_base(
            labels_tags=["en:no-added-sugar"],
            ingredients_tags=["en:water", tag],
        ))
        assert res[0]["verdict"] == "matches"


def test_disclaimer_and_negation_phrases_not_flagged():
    for text in (
        "Apples, Contient des sucres naturellement présents",
        "Contient des sucres naturellement présents",
        "Apples, sans sucres ajoutés",
        "sans sucres ajoutés",
    ):
        res = check_product(_base(
            labels_tags=["en:no-added-sugar"],
            ingredients_text=text,
        ))
        assert res[0]["verdict"] == "matches"


def test_pineapple_syrup_barcode_path_flagged():
    res = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_tags=["en:oats", "en:pineapple-syrup"],
    ))
    assert res[0]["verdict"] == "does_not_match"


def test_caramel_worth_knowing_and_lemon_polydextrose_ignored():
    caramel = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_text="Water, plain caramel",
    ))
    assert caramel[0]["verdict"] == "worth_knowing"

    lemon = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_text="Água, sumo de limão concentrado",
    ))
    assert lemon[0]["verdict"] == "matches"

    poly = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_text="Whey protein, Polydextrosesirup",
    ))
    assert poly[0]["verdict"] == "matches"


def test_final_tagger_fixes_drops_never_flag_and_beverage_concentrate():
    for text in (
        "Milk, Restlaktosegehalt",
        "Oats, kann Spuren von Rohrzucker enthalten",
        "Beef, Rinderfleischfondkonzentrat",
        "Hazelnuts, poudre de lactosérum sucré",
    ):
        res = check_product(_base(
            labels_tags=["en:no-added-sugar"],
            ingredients_text=text,
        ))
        assert res[0]["verdict"] == "matches", f"unexpected flag for: {text}"

    bev_paste = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_text="Water, apple juice concentrate",
        categories_tags=["en:beverages"],
        is_beverage=True,
    ))
    assert bev_paste[0]["verdict"] == "worth_knowing"
    assert "juice concentrate in a drink" in bev_paste[0]["evidence"]

    bev_barcode = check_product(_base(
        labels_tags=["en:no-added-sugar"],
        ingredients_tags=["en:water", "en:concentrated-apple-juice"],
        categories_tags=["en:beverages"],
        is_beverage=True,
    ))
    assert bev_barcode[0]["verdict"] == "worth_knowing"
    assert "juice concentrate in a drink" in bev_barcode[0]["evidence"]
