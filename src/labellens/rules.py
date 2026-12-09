import html
import re
from .claims import detect_claims
from .ingredient_classes import id_to_class
from .tagger import classify_items, split_ingredients

EU_SOURCE = "EU Regulation 1924/2006 Annex"
WHOLEGRAIN_SOURCE = "Own rule, not a legal standard"
US_NOTE = " US rules measure per serving; this uses EU per-100 g limits."

REFINED_FLOUR_TERMS = [
    "maida", "refined wheat flour", "wheat flour",
    "farine de blé", "weizenmehl", "harina de trigo",
]
WHOLE_GRAIN_TERMS = [
    "whole", "wholemeal", "wholewheat", "atta",
    "complet", "complète", "vollkorn", "integral", "integrale",
]

# Avoid ignoring beet-sugar or fondant while excluding beet/beetroot colouring juices and broths/stocks.
_NEVER_FLAG_RE = re.compile(
    r"lemon|lime|citron|citrón|limón|limão|limone|zitrone|"
    r"carrot|carotte|karotte|zanahoria|cenoura|carota|"
    r"beet(?!-?\s*sugar)|betterave|rote\s+bete|remolacha|radish|spirulina|"
    r"fond(?!ant)|bouillon|brühe|stock|caldo|brodo|"
    r"açafrão|curcuma|turmeric|kurkuma|whey|lactosérum|molke|suero",
    re.IGNORECASE,
)
_CARAMEL_RE = re.compile(r"caramel|karamel", re.IGNORECASE)
_IGNORE_ITEM_RE = re.compile(r"polydextrose|lactase", re.IGNORECASE)
_JUICE_TEXT_RE = re.compile(
    r"juice|jus|saft|zumo|jugo|succo|sumo|nectar|nektar|smoothie",
    re.IGNORECASE,
)


def clean_ingredients(text: str) -> str:
    no_html = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(no_html)).strip()


def _has_inconsistent_energy(product: dict) -> str | None:
    kcal = product.get("energy_kcal")
    if kcal is not None and kcal > 900:
        return f"energy_kcal={kcal} exceeds 900 kcal/100 g"
    p = product.get("proteins")
    c = product.get("carbohydrates")
    f = product.get("fat")
    if kcal is not None and p is not None and c is not None and f is not None:
        polyols = product.get("polyols") if product.get("polyols") is not None else 0.0
        fiber = product.get("fiber") if product.get("fiber") is not None else 0.0
        calc = 4 * p + 4 * (c - polyols) + 2.4 * polyols + 9 * f + 2 * fiber
        diff = abs(kcal - calc)
        if diff > 20 and (kcal <= 0 or diff > 0.35 * kcal):
            return f"energy_kcal={kcal} vs macro estimate {calc:.1f}"
    return None


def _is_juice_like(cats: list[str], first_item: str | None) -> bool:
    if any(k in c.lower() for c in cats for k in ("juice", "nectar", "smoothie")):
        return True
    if first_item and _JUICE_TEXT_RE.search(first_item):
        return True
    return False


def evaluate_no_added_sugar_tagged(
    tagged: list[dict], cats: list[str], is_beverage: bool = False
) -> dict:
    rule = "No added sugars, syrups, honey, or non-juice-category juice concentrates"
    first_text = tagged[0]["text"] if tagged else None
    juice_like = _is_juice_like(cats, first_text) or (
        bool(tagged) and tagged[0]["label"] == "juice_concentrate"
    )

    worth_knowing_ev = None
    for it in tagged:
        txt = it["text"]
        if _IGNORE_ITEM_RE.search(txt) or _NEVER_FLAG_RE.search(txt):
            continue
        if _CARAMEL_RE.search(txt):
            if worth_knowing_ev is None:
                worth_knowing_ev = f"{txt}: could be caramel colour or caramelised sugar"
            continue

        lbl = it["label"]
        conf = float(it.get("confidence", 1.0))
        if lbl == "added_sugar":
            if conf >= 0.8:
                return {
                    "claim": "no_added_sugar",
                    "verdict": "does_not_match",
                    "rule": rule,
                    "evidence": f"{txt} ({conf:.2f})",
                    "source": EU_SOURCE,
                }
            if conf >= 0.5 and worth_knowing_ev is None:
                worth_knowing_ev = f"possible added sugar: {txt} ({conf:.2f})"
        elif lbl == "juice_concentrate" and not juice_like:
            if is_beverage:
                if conf >= 0.5 and worth_knowing_ev is None:
                    worth_knowing_ev = f"{txt}: juice concentrate in a drink: often the main fruit ingredient"
            elif conf >= 0.8:
                return {
                    "claim": "no_added_sugar",
                    "verdict": "does_not_match",
                    "rule": rule,
                    "evidence": f"{txt} ({conf:.2f})",
                    "source": EU_SOURCE,
                }
            elif conf >= 0.5 and worth_knowing_ev is None:
                worth_knowing_ev = f"possible added sugar: {txt} ({conf:.2f})"
        elif lbl == "debatable_sugar" and conf >= 0.5 and worth_knowing_ev is None:
            worth_knowing_ev = f"{txt} ({conf:.2f})"

    if worth_knowing_ev is not None:
        return {
            "claim": "no_added_sugar",
            "verdict": "worth_knowing",
            "rule": rule,
            "evidence": worth_knowing_ev,
            "source": EU_SOURCE,
        }
    return {
        "claim": "no_added_sugar",
        "verdict": "matches",
        "rule": rule,
        "evidence": "No added-sugar ingredients found",
        "source": EU_SOURCE,
    }


def _check_no_added_sugar(product: dict, classifier=None) -> dict:
    tags = product.get("ingredients_tags") or []
    cats = product.get("categories_tags") or []
    is_bev = bool(product.get("is_beverage"))
    rule = "No added sugars, syrups, honey, or non-juice-category juice concentrates"

    if tags:
        first_item = tags[0]
        raw_text = (product.get("ingredients_text") or "").strip()
        if raw_text:
            first_raw = clean_ingredients(raw_text).split(",")[0].strip()
            if _JUICE_TEXT_RE.search(first_raw):
                first_item = first_raw
        juice_like = _is_juice_like(cats, first_item)

        worth_knowing_ev = None
        for tag in tags:
            if _IGNORE_ITEM_RE.search(tag) or _NEVER_FLAG_RE.search(tag):
                continue
            if _CARAMEL_RE.search(tag):
                if worth_knowing_ev is None:
                    worth_knowing_ev = f"{tag}: could be caramel colour or caramelised sugar"
                continue
            cls = id_to_class(tag)
            if cls == "added_sugar":
                return {
                    "claim": "no_added_sugar",
                    "verdict": "does_not_match",
                    "rule": rule,
                    "evidence": tag,
                    "source": EU_SOURCE,
                }
            if cls == "juice_concentrate" and not juice_like:
                if is_bev:
                    if worth_knowing_ev is None:
                        worth_knowing_ev = f"{tag}: juice concentrate in a drink: often the main fruit ingredient"
                else:
                    return {
                        "claim": "no_added_sugar",
                        "verdict": "does_not_match",
                        "rule": rule,
                        "evidence": tag,
                        "source": EU_SOURCE,
                    }
            if cls == "debatable_sugar" and worth_knowing_ev is None:
                worth_knowing_ev = tag

        if worth_knowing_ev is not None:
            return {
                "claim": "no_added_sugar",
                "verdict": "worth_knowing",
                "rule": rule,
                "evidence": worth_knowing_ev,
                "source": EU_SOURCE,
            }
        return {
            "claim": "no_added_sugar",
            "verdict": "matches",
            "rule": rule,
            "evidence": "No added-sugar ingredients found",
            "source": EU_SOURCE,
        }

    raw_text = (product.get("ingredients_text") or "").strip()
    if not raw_text:
        return {
            "claim": "no_added_sugar",
            "verdict": "cannot_check",
            "rule": rule,
            "evidence": "Missing ingredients",
            "source": EU_SOURCE,
        }

    items = split_ingredients(raw_text)
    if not items:
        return {
            "claim": "no_added_sugar",
            "verdict": "matches",
            "rule": rule,
            "evidence": "No added-sugar ingredients found",
            "source": EU_SOURCE,
        }
    clf = classifier or classify_items
    return evaluate_no_added_sugar_tagged(clf(items), cats, is_beverage=is_bev)


def _check_wholegrain(product: dict, classifier=None) -> dict:
    tags = product.get("ingredients_tags") or []
    rule = "First ingredient should not be a refined flour without a whole-grain term"
    raw_text = product.get("ingredients_text") or ""
    text = clean_ingredients(raw_text)
    if not text:
        return {"claim": "wholegrain", "verdict": "cannot_check", "rule": rule, "evidence": "Missing ingredients", "source": WHOLEGRAIN_SOURCE}

    first = text.split(",")[0].strip()
    if ":" in first:
        first = first.split(":", 1)[1].strip()
    first = re.sub(r"[()\[\]{}]", "", first).strip()

    has_whole = any(re.search(rf"\b{re.escape(t)}\b", first.lower()) for t in WHOLE_GRAIN_TERMS)
    if has_whole:
        return {"claim": "wholegrain", "verdict": "matches", "rule": rule, "evidence": f"{first} (keyword)", "source": WHOLEGRAIN_SOURCE}

    has_refined = any(re.search(rf"\b{re.escape(t)}\b", first.lower()) for t in REFINED_FLOUR_TERMS)
    if has_refined:
        return {"claim": "wholegrain", "verdict": "does_not_match", "rule": rule, "evidence": f"{first} (keyword)", "source": WHOLEGRAIN_SOURCE}

    if not tags:
        items = split_ingredients(raw_text)
        if items:
            clf = classifier or classify_items
            first_tagged = clf([items[0]])[0]
            ev = f"{first_tagged['text']} (tagger {first_tagged['confidence']:.2f})"
            if first_tagged["label"] == "refined_flour" and first_tagged["confidence"] >= 0.5:
                return {"claim": "wholegrain", "verdict": "does_not_match", "rule": rule, "evidence": ev, "source": WHOLEGRAIN_SOURCE}
            return {"claim": "wholegrain", "verdict": "matches", "rule": rule, "evidence": ev, "source": WHOLEGRAIN_SOURCE}

    return {"claim": "wholegrain", "verdict": "matches", "rule": rule, "evidence": f"{first} (keyword)", "source": WHOLEGRAIN_SOURCE}


def _get_estimates(product: dict, cache: dict) -> dict[str, float]:
    if "estimates" in cache:
        return cache["estimates"]
    if isinstance(product.get("estimated_nutrients"), dict):
        cache["estimates"] = product["estimated_nutrients"]
        return cache["estimates"]

    text = clean_ingredients(product.get("ingredients_text") or "")
    if not text:
        cache["estimates"] = {}
        return {}
    try:
        from .nutrient_model import estimate_nutrients, map_coarse_category
    except ImportError:
        cache["estimates"] = {}
        return {}

    cat = product.get("coarse_category") or map_coarse_category(product.get("categories_tags"))
    cache["estimates"] = estimate_nutrients(text, coarse_category=cat, is_beverage=bool(product.get("is_beverage")))
    return cache["estimates"]


def _check_numeric(claim: str, product: dict, energy_err: str | None, est_cache: dict) -> dict:
    is_bev = bool(product.get("is_beverage"))
    sugars, fat = product.get("sugars"), product.get("fat")
    proteins, kcal = product.get("proteins"), product.get("energy_kcal")

    limits = {
        "low_sugar": ("sugars", sugars, 2.5 if is_bev else 5.0, "sugars <= {lim} g/100 g"),
        "sugar_free": ("sugars", sugars, 0.5, "sugars <= {lim} g/100 g"),
        "low_fat": ("fat", fat, 1.5 if is_bev else 3.0, "fat <= {lim} g/100 g"),
        "fat_free": ("fat", fat, 0.5, "fat <= {lim} g/100 g"),
    }
    if claim in limits:
        nutr_key, val, lim, tmpl = limits[claim]
        rule = tmpl.format(lim=lim)
        if energy_err:
            v, ev = "inconsistent_data", energy_err
        elif val is None:
            v = "cannot_check"
            est_val = _get_estimates(product, est_cache).get(nutr_key)
            if est_val is not None:
                status = "likely within the limit" if est_val <= lim else "likely above the limit"
                ev = f"Estimated from ingredients: ~{est_val:.1f} g/100 g (not from the label) — {status}."
            else:
                ev = "Missing nutrient value"
        else:
            v, ev = ("matches" if val <= lim else "does_not_match"), f"{val} g/100 g"
    else:
        thresh = 0.20 if claim == "high_protein" else 0.12
        rule = f"protein energy >= {int(thresh * 100)}% of kcal"
        if energy_err:
            v, ev = "inconsistent_data", energy_err
        elif proteins is None or kcal is None or kcal <= 0:
            v = "cannot_check"
            est = _get_estimates(product, est_cache)
            p_use = proteins if proteins is not None else est.get("proteins")
            k_use = kcal if (kcal is not None and kcal > 0) else est.get("energy_kcal")
            if p_use is not None and k_use is not None and k_use > 0:
                ratio = (p_use * 4.0) / k_use
                status = "likely within the limit" if ratio >= thresh else "likely below the limit"
                ev = (
                    f"Estimated from ingredients: ~{p_use:.1f} g/100 g protein, "
                    f"~{k_use:.0f} kcal/100 g (not from the label) — {status}."
                )
            else:
                ev = "Missing protein or energy_kcal"
        else:
            ratio = (proteins * 4.0) / kcal
            v, ev = ("matches" if ratio >= thresh else "does_not_match"), f"ratio {ratio:.2f}"

    if product.get("region") == "us":
        rule += US_NOTE
    return {"claim": claim, "verdict": v, "rule": rule, "evidence": ev, "source": EU_SOURCE}


def check_product(product: dict, classifier=None) -> list[dict]:
    detected = detect_claims(product.get("labels_tags"))
    energy_err = _has_inconsistent_energy(product)
    est_cache: dict = {}
    results = []

    for claim in detected["claims"]:
        if claim == "no_added_sugar":
            results.append(_check_no_added_sugar(product, classifier=classifier))
        elif claim == "wholegrain":
            results.append(_check_wholegrain(product, classifier=classifier))
        else:
            results.append(_check_numeric(claim, product, energy_err, est_cache))

    for comp in detected["comparative"]:
        results.append({
            "claim": comp,
            "verdict": "comparative",
            "rule": "Comparative claim: cannot be verified from this label alone",
            "evidence": comp,
            "source": EU_SOURCE,
        })
    return results
