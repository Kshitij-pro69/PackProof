from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer

from .ingredient_classes import id_to_class

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "nutrient"
TARGETS = ("sugars", "fat", "proteins", "energy_kcal")
_MODEL_STATE: dict = {"loaded": False, "models": {}}

NON_OTHER_CLASSES = [
    "added_sugar",
    "juice_concentrate",
    "debatable_sugar",
    "sweetener",
    "refined_flour",
    "whole_grain",
]

# Ordered coarse category rules (first match wins).
COARSE_CATEGORY_RULES = [
    ("baby_food", ("baby-food", "baby-milk", "infant-formula")),
    ("sports_protein", ("protein-bar", "protein-powder", "sports-drink", "dietary-supplement", "bodybuilding")),
    ("yogurts", ("yogurt", "yoghurt", "skyr", "kefir", "fermented-milk")),
    ("cheese", ("cheese", "fromage")),
    ("dairy", ("dairies", "dairy", "milk", "cream", "butter")),
    ("beverages", ("beverage", "drink", "water", "juice", "soda", "tea", "coffee", "nectar", "smoothie", "beer", "wine", "alcoholic")),
    ("breakfast_cereals", ("breakfast-cereal", "muesli", "granola", "oatmeal", "porridge", "cereal-flake")),
    ("biscuits", ("biscuit", "cookie", "cake", "pastr", "wafer", "cracker", "rusk")),
    ("chocolate_confectionery", ("chocolate", "candies", "candy", "confectioner", "sweet", "chewing-gum", "bonbon", "marshmallow", "caramel", "praline")),
    ("desserts_ice_cream", ("dessert", "ice-cream", "sorbet", "pudding", "custard", "mousse", "compote")),
    ("bread", ("bread", "bun", "baguette", "tortilla", "wrap", "croissant", "brioche", "bakery")),
    ("pasta_rice_grains", ("pasta", "noodle", "rice", "grain", "flour", "couscous", "quinoa", "oat", "cereal")),
    ("snacks_crisps", ("snack", "chip", "crisp", "popcorn", "pretzel", "appetizer")),
    ("sauces_condiments", ("sauce", "condiment", "dressing", "ketchup", "mayonnaise", "mustard", "vinegar", "spice", "seasoning", "pickle", "pesto", "salsa")),
    ("spreads", ("spread", "jam", "marmalade", "honey", "nut-butter", "peanut-butter", "hummus", "pate")),
    ("oils_fats", ("oil", "fat", "margarine", "ghee", "shortening")),
    ("soups", ("soup", "broth", "bouillon", "gazpacho")),
    ("ready_meals", ("meal", "pizza", "sandwich", "burger", "salad", "lasagna", "quiche", "prepared-")),
    ("fish", ("fish", "seafood", "tuna", "salmon", "sardine", "shrimp", "mackerel", "crustacean", "mollusc")),
    ("meat", ("meat", "poultry", "chicken", "beef", "pork", "sausage", "ham", "charcuterie", "bacon", "turkey", "lamb")),
    ("nuts_seeds", ("nut", "seed", "almond", "peanut", "walnut", "hazelnut", "cashew", "pistachio")),
    ("fruits_vegetables", ("fruit", "vegetable", "legume", "bean", "lentil", "chickpea", "mushroom", "potato", "tomato", "olive")),
]
PLANT_BASED_TAGS = {
    "en:plant-based-milk-alternatives",
    "en:meat-analogues",
    "en:dairy-substitutes",
    "en:plant-based-spreads",
}
COARSE_CATEGORIES = [name for name, _ in COARSE_CATEGORY_RULES] + ["plant_based", "other"]

N_HASH_FEATURES = 2**16

CLASS_FEATURE_NAMES = [
    f"{prefix}_{cls}"
    for cls in NON_OTHER_CLASSES
    for prefix in ("has", "pos", "cnt")
]
STRUCTURED_FEATURE_NAMES = (
    CLASS_FEATURE_NAMES
    + ["n_ingredients", "is_beverage"]
    + [f"cat_{c}" for c in COARSE_CATEGORIES]
)


BROAD_UMBRELLA_TAGS = {
    "en:plant-based-foods-and-beverages",
    "en:plant-based-foods",
}


def map_coarse_category(categories_tags: list[str] | None) -> str:
    if not categories_tags:
        return "other"
    lowered = [t.lower() for t in categories_tags if t and t.lower() not in BROAD_UMBRELLA_TAGS]
    if not lowered:
        return "other"
    joined = " ".join(lowered)
    for name, keywords in COARSE_CATEGORY_RULES:
        if any(kw in joined for kw in keywords):
            return name
    # Checked last and matched strictly against specific alternative tags (not broad plant-based-foods).
    if any(t in PLANT_BASED_TAGS for t in lowered):
        return "plant_based"
    return "other"


def extract_ingredient_features(parsed_items: list[dict] | None) -> dict[str, int]:
    items = parsed_items or []
    feats: dict[str, int] = {}
    for cls in NON_OTHER_CLASSES:
        feats[f"has_{cls}"] = 0
        feats[f"pos_{cls}"] = 0
        feats[f"cnt_{cls}"] = 0

    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        cls = id_to_class(item.get("id") or "")
        if cls == "other":
            continue
        feats[f"has_{cls}"] = 1
        if feats[f"pos_{cls}"] == 0:
            feats[f"pos_{cls}"] = idx
        feats[f"cnt_{cls}"] += 1

    feats["n_ingredients"] = len(items)
    return feats


def build_features(df) -> sparse.csr_matrix:
    vec = HashingVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        n_features=N_HASH_FEATURES,
        dtype=np.float32,
    )
    texts = df["ingredients_text"].fillna("").astype(str).tolist()
    X_text = vec.transform(texts)

    n = len(df)
    dense_cols = [df[col].to_numpy(dtype=np.float32) for col in CLASS_FEATURE_NAMES]
    dense_cols.append(df["n_ingredients"].to_numpy(dtype=np.float32))
    dense_cols.append(df["is_beverage"].to_numpy(dtype=np.float32))

    cats = df["coarse_category"].fillna("other").astype(str).to_numpy()
    for c in COARSE_CATEGORIES:
        dense_cols.append((cats == c).astype(np.float32))

    X_dense = sparse.csr_matrix(np.column_stack(dense_cols), dtype=np.float32)
    return sparse.hstack([X_text, X_dense], format="csr", dtype=np.float32)


def feature_name_at(idx: int) -> str:
    if idx < N_HASH_FEATURES:
        return "text_ngram"
    return STRUCTURED_FEATURE_NAMES[idx - N_HASH_FEATURES]


def _load_models() -> dict:
    if _MODEL_STATE["loaded"]:
        return _MODEL_STATE["models"]
    _MODEL_STATE["loaded"] = True

    try:
        import lightgbm as lgb
    except ImportError:
        return {}

    models = {}
    for target in TARGETS:
        path = MODEL_DIR / f"{target}.txt"
        if path.exists():
            models[target] = lgb.Booster(model_file=str(path))
    _MODEL_STATE["models"] = models
    return models


def _features_from_tagged(tagged: list[dict]) -> dict[str, int]:
    feats: dict[str, int] = {}
    for cls in NON_OTHER_CLASSES:
        feats[f"has_{cls}"] = 0
        feats[f"pos_{cls}"] = 0
        feats[f"cnt_{cls}"] = 0

    for it in tagged:
        cls = it.get("label", "other")
        if cls not in NON_OTHER_CLASSES:
            continue
        pos = int(it.get("position", 1))
        feats[f"has_{cls}"] = 1
        if feats[f"pos_{cls}"] == 0 or pos < feats[f"pos_{cls}"]:
            feats[f"pos_{cls}"] = pos
        feats[f"cnt_{cls}"] += 1

    feats["n_ingredients"] = max((int(it.get("position", 0)) for it in tagged), default=0)
    return feats


def estimate_nutrients(
    ingredients_text: str,
    coarse_category: str = "other",
    is_beverage: bool = False,
) -> dict[str, float]:
    text = (ingredients_text or "").strip()
    if not text:
        return {}
    models = _load_models()
    if not models:
        return {}

    from .tagger import classify_items, split_ingredients

    tagged = classify_items(split_ingredients(text))
    row = _features_from_tagged(tagged)
    cat = coarse_category if coarse_category in COARSE_CATEGORIES else "other"
    row.update({
        "ingredients_text": text,
        "is_beverage": bool(is_beverage),
        "coarse_category": cat,
    })
    X = build_features(pd.DataFrame([row]))

    out: dict[str, float] = {}
    for target, booster in models.items():
        hi = 900.0 if target == "energy_kcal" else 100.0
        val = float(np.clip(booster.predict(X)[0], 0.0, hi))
        out[target] = round(val, 1)
    return out
