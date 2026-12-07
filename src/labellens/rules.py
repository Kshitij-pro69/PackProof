import html
import re
from .claims import detect_claims
from .sugar_terms import (
    FLAG_KEYWORDS, FLAG_TAGS,
    JUICE_CONCENTRATE_KEYWORDS, is_juice_concentrate_tag, is_never_tag,
    NEVER_KEYWORDS,
    NOTE_KEYWORDS, NOTE_TAGS,
)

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


def _keyword_matches(text: str, keywords: list[str]) -> list[str]:
    low = text.lower()
    return [kw for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", low)]


def _check_no_added_sugar(product: dict) -> dict:
    tags = product.get("ingredients_tags") or []
    cats = product.get("categories_tags") or []
    juice_cat = any("juice" in c or "nectar" in c for c in cats)
    rule = "No added sugars, syrups, honey, or non-juice-category juice concentrates"

    if tags:
        active = [t for t in tags if not is_never_tag(t)]
        flagged = [t for t in active if t in FLAG_TAGS]
        if flagged:
            return {"claim": "no_added_sugar", "verdict": "does_not_match", "rule": rule, "evidence": flagged[0], "source": EU_SOURCE}
        if not juice_cat:
            conc = [t for t in active if is_juice_concentrate_tag(t)]
            if conc:
                return {"claim": "no_added_sugar", "verdict": "does_not_match", "rule": rule, "evidence": conc[0], "source": EU_SOURCE}
        noted = [t for t in active if t in NOTE_TAGS]
        if noted:
            return {"claim": "no_added_sugar", "verdict": "worth_knowing", "rule": rule, "evidence": noted[0], "source": EU_SOURCE}
        return {"claim": "no_added_sugar", "verdict": "matches", "rule": rule, "evidence": "No added-sugar ingredients found", "source": EU_SOURCE}

    text = clean_ingredients(product.get("ingredients_text") or "")
    if not text:
        return {"claim": "no_added_sugar", "verdict": "cannot_check", "rule": rule, "evidence": "Missing ingredients", "source": EU_SOURCE}

    # Strip NEVER phrases before keyword matching so e.g. "lemon juice" doesn't trigger anything.
    cleaned = text.lower()
    for kw in sorted(NEVER_KEYWORDS, key=len, reverse=True):
        cleaned = re.sub(rf"\b{re.escape(kw)}\b", " ", cleaned)

    flagged = _keyword_matches(cleaned, FLAG_KEYWORDS)
    if flagged:
        return {"claim": "no_added_sugar", "verdict": "does_not_match", "rule": rule, "evidence": flagged[0], "source": EU_SOURCE}
    if not juice_cat:
        conc = _keyword_matches(cleaned, JUICE_CONCENTRATE_KEYWORDS)
        if conc:
            return {"claim": "no_added_sugar", "verdict": "does_not_match", "rule": rule, "evidence": conc[0], "source": EU_SOURCE}
    noted = _keyword_matches(cleaned, NOTE_KEYWORDS)
    if noted:
        return {"claim": "no_added_sugar", "verdict": "worth_knowing", "rule": rule, "evidence": noted[0], "source": EU_SOURCE}
    return {"claim": "no_added_sugar", "verdict": "matches", "rule": rule, "evidence": "No added-sugar keywords found", "source": EU_SOURCE}


def _check_wholegrain(product: dict) -> dict:
    text = clean_ingredients(product.get("ingredients_text") or "")
    rule = "First ingredient should not be a refined flour without a whole-grain term"
    if not text:
        return {"claim": "wholegrain", "verdict": "cannot_check", "rule": rule, "evidence": "Missing ingredients", "source": WHOLEGRAIN_SOURCE}
    first = text.split(",")[0].strip()
    if ":" in first:
        first = first.split(":", 1)[1].strip()
    first = re.sub(r"[()\[\]{}]", "", first).strip()
    has_refined = any(re.search(rf"\b{re.escape(t)}\b", first.lower()) for t in REFINED_FLOUR_TERMS)
    has_whole = any(re.search(rf"\b{re.escape(t)}\b", first.lower()) for t in WHOLE_GRAIN_TERMS)
    verdict = "does_not_match" if (has_refined and not has_whole) else "matches"
    return {"claim": "wholegrain", "verdict": verdict, "rule": rule, "evidence": first, "source": WHOLEGRAIN_SOURCE}


def _check_numeric(claim: str, product: dict, energy_err: str | None) -> dict:
    is_bev = bool(product.get("is_beverage"))
    sugars, fat = product.get("sugars"), product.get("fat")
    proteins, kcal = product.get("proteins"), product.get("energy_kcal")

    limits = {
        "low_sugar": (sugars, 2.5 if is_bev else 5.0, "sugars <= {lim} g/100 g"),
        "sugar_free": (sugars, 0.5, "sugars <= {lim} g/100 g"),
        "low_fat": (fat, 1.5 if is_bev else 3.0, "fat <= {lim} g/100 g"),
        "fat_free": (fat, 0.5, "fat <= {lim} g/100 g"),
    }
    if claim in limits:
        val, lim, tmpl = limits[claim]
        rule = tmpl.format(lim=lim)
        if energy_err:
            v, ev = "inconsistent_data", energy_err
        elif val is None:
            v, ev = "cannot_check", "Missing nutrient value"
        else:
            v, ev = ("matches" if val <= lim else "does_not_match"), f"{val} g/100 g"
    else:
        thresh = 0.20 if claim == "high_protein" else 0.12
        rule = f"protein energy >= {int(thresh * 100)}% of kcal"
        if energy_err:
            v, ev = "inconsistent_data", energy_err
        elif proteins is None or kcal is None or kcal <= 0:
            v, ev = "cannot_check", "Missing protein or energy_kcal"
        else:
            ratio = (proteins * 4.0) / kcal
            v, ev = ("matches" if ratio >= thresh else "does_not_match"), f"ratio {ratio:.2f}"

    if product.get("region") == "us":
        rule += US_NOTE
    return {"claim": claim, "verdict": v, "rule": rule, "evidence": ev, "source": EU_SOURCE}


def check_product(product: dict) -> list[dict]:
    detected = detect_claims(product.get("labels_tags"))
    energy_err = _has_inconsistent_energy(product)
    results = []

    for claim in detected["claims"]:
        if claim == "no_added_sugar":
            results.append(_check_no_added_sugar(product))
        elif claim == "wholegrain":
            results.append(_check_wholegrain(product))
        else:
            results.append(_check_numeric(claim, product, energy_err))

    for comp in detected["comparative"]:
        results.append({
            "claim": comp,
            "verdict": "comparative",
            "rule": "Comparative claim: cannot be verified from this label alone",
            "evidence": comp,
            "source": EU_SOURCE,
        })
    return results
