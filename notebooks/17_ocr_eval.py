from collections import Counter
from pathlib import Path
import re
import sys
import time

import duckdb
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.nutrition_parser import parse_nutrition
from src.labellens.ocr import extract_ingredients_section, ocr_text_with_status
from src.labellens.region import EU_COUNTRIES
from src.labellens.rules import check_product, clean_ingredients

SRC = "data/raw/food.parquet"
IMG_DIR = Path("data/ocr_eval")
OUT_CSV = Path("eval/ocr_eval_results.csv")
EU_LANGS = ("fr", "de", "es", "it", "nl", "en")
SEED = 42
NUTRIENT_TARGETS = [
    ("sugars", "sugars_100g"),
    ("fat", "fat_100g"),
    ("proteins", "proteins_100g"),
    ("energy_kcal", "energy_kcal_100g"),
]
ERR_CATEGORIES = ("not_found", "per_serving", "kj_as_kcal", "decimal_lost", "other")


def _as_list(val) -> list:
    if isinstance(val, (list, tuple, np.ndarray)):
        return list(val)
    return []


def _norm_for_cer(text: str) -> str:
    return re.sub(r"\s+", " ", clean_ingredients(text or "").lower()).strip()


def _cer(ref: str, hyp: str) -> float:
    r = _norm_for_cer(ref)
    h = _norm_for_cer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return Levenshtein.distance(r, h) / len(r)


def _best_match_cer(ref: str, hyp: str) -> float:
    r = _norm_for_cer(ref)
    h = _norm_for_cer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    if not h:
        return 1.0
    if len(r) <= len(h):
        al = fuzz.partial_ratio_alignment(r, h)
        sub = h[al.dest_start : al.dest_end] if al is not None else h
        return Levenshtein.distance(r, sub) / len(r)
    return Levenshtein.distance(r, h) / len(r)


def _pick_image(images: list[dict], prefix: str, pref_lang: str) -> tuple[str, int, str] | None:
    candidates = [
        im for im in (images or [])
        if isinstance(im, dict)
        and str(im.get("key") or "").startswith(prefix)
        and im.get("rev") is not None
    ]
    if not candidates:
        return None
    exact = f"{prefix}{pref_lang}"
    for im in candidates:
        if im["key"] == exact:
            return im["key"], int(im["rev"]), pref_lang
    im = candidates[0]
    lg = im["key"].split("_", 1)[1] if "_" in im["key"] else (pref_lang or "en")
    return im["key"], int(im["rev"]), lg


def _pick_ing_text(ing_structs: list[dict], target_lang: str, fallback_lang: str) -> str:
    non_empty = [
        s for s in (ing_structs or [])
        if isinstance(s, dict) and s.get("text") and str(s["text"]).strip()
    ]
    for lg in (target_lang, fallback_lang):
        for s in non_empty:
            if s.get("lang") == lg:
                return str(s["text"]).strip()
    return str(non_empty[0]["text"]).strip() if non_empty else ""


def _parse_serving_g(val) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    m = re.search(r"(\d+(?:[.,]\d+)?)", str(val))
    if not m:
        return None
    v = float(m.group(1).replace(",", "."))
    return v if v > 0 else None


def _load_cached_products() -> pd.DataFrame:
    ing_codes = {
        p.name.removesuffix("_ingredients.jpg")
        for p in IMG_DIR.glob("*_ingredients.jpg")
        if p.stat().st_size > 0
    }
    nutr_codes = {
        p.name.removesuffix("_nutrition.jpg")
        for p in IMG_DIR.glob("*_nutrition.jpg")
        if p.stat().st_size > 0
    }
    codes = sorted(ing_codes & nutr_codes)
    if not codes:
        return pd.DataFrame()

    con = duckdb.connect()
    eu_list = sorted(EU_COUNTRIES)
    df = con.sql(f"""
        SELECT
            code,
            lang,
            countries_tags,
            categories_tags,
            images,
            ingredients_text,
            serving_quantity,
            serving_size,
            list_filter(nutriments, lambda x: x.name = 'sugars')[1]."100g"      AS sugars_100g,
            list_filter(nutriments, lambda x: x.name = 'fat')[1]."100g"         AS fat_100g,
            list_filter(nutriments, lambda x: x.name = 'proteins')[1]."100g"    AS proteins_100g,
            list_filter(nutriments, lambda x: x.name = 'energy-kcal')[1]."100g" AS energy_kcal_100g,
            COALESCE(list_contains(categories_tags, 'en:beverages'), false)     AS is_beverage,
            CASE
                WHEN list_contains(countries_tags, 'en:india') THEN 'in'
                WHEN list_has_any(countries_tags, {eu_list}) THEN 'eu'
                ELSE 'other'
            END AS "group"
        FROM '{SRC}'
        WHERE code IN {codes}
        ORDER BY code
    """).df()
    return df


def _within_tol(pred: float | None, true_val: float) -> bool:
    if pred is None:
        return False
    return abs(pred - true_val) <= max(0.10 * abs(true_val), 0.5)


def _classify_nutr_error(
    pred: float | None,
    db_val: float,
    serving_candidates: list[float],
) -> str:
    if pred is None:
        return "not_found"
    if _within_tol(pred, db_val):
        return "correct"
    if db_val > 0:
        if abs(pred - 4.184 * db_val) <= 0.10 * (4.184 * db_val):
            return "kj_as_kcal"
        for sg in serving_candidates:
            if sg and abs(sg - 100.0) > 1.0:
                exp_serv = db_val * sg / 100.0
                if abs(pred - exp_serv) <= max(0.10 * exp_serv, 0.5):
                    return "per_serving"
        if (
            abs(pred - 10.0 * db_val) <= 0.10 * (10.0 * db_val)
            or abs(pred - 100.0 * db_val) <= 0.10 * (100.0 * db_val)
        ):
            return "decimal_lost"
    return "other"


def _ocr_cached(img_path: Path, lang: str) -> tuple[str, str, float]:
    cache_path = img_path.with_suffix(".ocr.txt")
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8"), "ok", 0.0
    t0 = time.perf_counter()
    txt, st = ocr_text_with_status(img_path, lang=lang)
    dt = time.perf_counter() - t0
    if st == "ok":
        cache_path.write_text(txt, encoding="utf-8")
    return txt, st, dt


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    print("Loading cached downloaded products from data/ocr_eval/ and food.parquet...", flush=True)
    sample_df = _load_cached_products()
    print(f"Found {len(sample_df)} cached image pairs: {sample_df['group'].value_counts().to_dict()}", flush=True)

    rows = []
    skip_reasons: Counter[str] = Counter()
    ocr_times: list[float] = []

    for r in tqdm(sample_df.itertuples(index=False), total=len(sample_df), desc="Evaluating cached photos"):
        code = str(r.code).strip()
        lang = str(r.lang or "en")
        ing_path = IMG_DIR / f"{code}_ingredients.jpg"
        nutr_path = IMG_DIR / f"{code}_nutrition.jpg"
        if not (ing_path.exists() and ing_path.stat().st_size > 0 and nutr_path.exists() and nutr_path.stat().st_size > 0):
            skip_reasons["not_downloaded"] += 1
            continue

        imgs = _as_list(r.images)
        ing_pick = _pick_image(imgs, "ingredients_", lang)
        nutr_pick = _pick_image(imgs, "nutrition_", lang)
        ing_lg = ing_pick[2] if ing_pick else lang
        nutr_lg = nutr_pick[2] if nutr_pick else lang

        db_ing = _pick_ing_text(_as_list(r.ingredients_text), ing_lg, lang)
        if not db_ing:
            skip_reasons["empty_db_ingredients"] += 1
            continue

        ing_ocr_lang = "en" if ing_lg == "en" else "latin"
        nutr_ocr_lang = "en" if nutr_lg == "en" else "latin"

        ocr_ing, st_ing, t_ing = _ocr_cached(ing_path, lang=ing_ocr_lang)
        if st_ing != "ok":
            skip_reasons[f"ocr_ing_error:{st_ing}"] += 1
            continue
        if t_ing > 0:
            ocr_times.append(t_ing)

        ocr_nutr, st_nutr, t_nutr = _ocr_cached(nutr_path, lang=nutr_ocr_lang)
        if st_nutr != "ok":
            skip_reasons[f"ocr_nutr_error:{st_nutr}"] += 1
            continue
        if t_nutr > 0:
            ocr_times.append(t_nutr)

        ocr_ing_section = extract_ingredients_section(ocr_ing)
        cer_full = _cer(db_ing, ocr_ing)
        cer_section = _cer(db_ing, ocr_ing_section)
        cer_best = _best_match_cer(db_ing, ocr_ing)

        cats = _as_list(r.categories_tags)
        is_bev = bool(r.is_beverage)
        base_prod = {
            "labels_tags": ["en:no-added-sugar"],
            "ingredients_tags": [],
            "categories_tags": cats,
            "is_beverage": is_bev,
            "region": r.group,
        }
        v_db = check_product({**base_prod, "ingredients_text": db_ing})[0]["verdict"]
        v_ocr = check_product({**base_prod, "ingredients_text": ocr_ing_section})[0]["verdict"]

        parsed = parse_nutrition(ocr_nutr)
        vals = parsed["values"]
        serving_candidates = [
            s for s in (
                parsed.get("serving_g"),
                _parse_serving_g(r.serving_quantity),
                _parse_serving_g(r.serving_size),
            )
            if s is not None
        ]

        row = {
            "code": code,
            "group": r.group,
            "lang": lang,
            "ing_lang": ing_lg,
            "nutr_lang": nutr_lg,
            "cer_full": round(cer_full, 4),
            "cer_section": round(cer_section, 4),
            "cer_best": round(cer_best, 4),
            "db_verdict": v_db,
            "ocr_verdict": v_ocr,
            "verdict_agree": v_db == v_ocr,
            "nutr_basis": parsed["basis"],
            "t_ing_s": round(t_ing, 2),
            "t_nutr_s": round(t_nutr, 2),
            "db_ing_preview": _norm_for_cer(db_ing)[:120],
            "ocr_sec_preview": _norm_for_cer(ocr_ing_section)[:120],
        }
        for target, db_col in NUTRIENT_TARGETS:
            db_v = float(getattr(r, db_col))
            pr_v = vals[target]
            err_cat = _classify_nutr_error(pr_v, db_v, serving_candidates)
            row[f"db_{target}"] = db_v
            row[f"ocr_{target}"] = pr_v
            row[f"ok_{target}"] = err_cat == "correct"
            row[f"err_{target}"] = err_cat

        rows.append(row)

    res = pd.DataFrame(rows)
    res.to_csv(OUT_CSV, index=False)

    print(f"\nEvaluated: {len(res)} / {len(sample_df)} | Skipped: {len(sample_df) - len(res)}")
    if skip_reasons:
        print(f"Skip reasons: {dict(skip_reasons)}")
    if len(res) == 0:
        return

    print("\n=== Ingredient CER Metrics (medians) & Best-Match CER < 0.1 ===")
    cer_rows = []
    for label, sub in [("overall", res), ("in", res[res["group"] == "in"]), ("eu", res[res["group"] == "eu"])]:
        if len(sub) == 0:
            continue
        cer_rows.append({
            "group": label,
            "n": len(sub),
            "med_cer_full": round(float(sub["cer_full"].median()), 4),
            "med_cer_section": round(float(sub["cer_section"].median()), 4),
            "med_cer_best": round(float(sub["cer_best"].median()), 4),
            "best_lt_0_1_pct": round(100.0 * float((sub["cer_best"] < 0.1).mean()), 1),
        })
    print(pd.DataFrame(cer_rows).to_string(index=False))

    agree_pct = 100.0 * res["verdict_agree"].mean()
    print(f"\nNo-added-sugar verdict agreement (extracted section vs DB text): {agree_pct:.1f}% ({res['verdict_agree'].sum()}/{len(res)})")

    print("\n=== Nutrition Parse Accuracy (within 10% or 0.5) ===")
    nutr_rows = []
    for target, _ in NUTRIENT_TARGETS:
        found = res[f"ocr_{target}"].notna()
        ok = res[f"ok_{target}"]
        nutr_rows.append({
            "nutrient": target,
            "accuracy_all_pct": round(100.0 * ok.mean(), 1),
            "accuracy_when_found_pct": round(100.0 * ok[found].mean(), 1) if found.any() else 0.0,
            "missing_n": int((~found).sum()),
            "missing_pct": round(100.0 * (~found).mean(), 1),
        })
    print(pd.DataFrame(nutr_rows).to_string(index=False))

    print("\n=== Nutrition Error Breakdown (counts by category x nutrient) ===")
    err_tbl = {}
    for target, _ in NUTRIENT_TARGETS:
        vc = res[f"err_{target}"].value_counts()
        err_tbl[target] = {cat: int(vc.get(cat, 0)) for cat in ERR_CATEGORIES}
    err_df = pd.DataFrame(err_tbl).reindex(ERR_CATEGORIES)
    err_df["total"] = err_df.sum(axis=1)
    print(err_df.to_string())

    if ocr_times:
        print(f"\nMedian OCR time per photo: {float(np.median(ocr_times)):.2f}s (n={len(ocr_times)} photos)")

    print("\n=== 5 Worst Section CER Examples ===")
    worst = res.sort_values("cer_section", ascending=False).head(5)
    for w in worst.itertuples(index=False):
        print(f"  code={w.code} ({w.group}, lang={w.ing_lang}) cer_sec={w.cer_section:.3f} cer_best={w.cer_best:.3f}")
        print(f"    DB : {w.db_ing_preview}")
        print(f"    SEC: {w.ocr_sec_preview}")

    print(f"\nSaved per-product results to {OUT_CSV}")


if __name__ == "__main__":
    main()
