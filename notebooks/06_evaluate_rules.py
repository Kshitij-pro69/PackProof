from pathlib import Path
import sys
import time
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.rules import check_product

t0 = time.perf_counter()
df = pd.read_parquet("data/processed/claims.parquet")


def _num(v):
    return None if pd.isna(v) else float(v)


def _tags(v):
    return list(v) if v is not None else []


rows = []
for r in df.itertuples(index=False):
    product = {
        "labels_tags": _tags(r.labels_tags),
        "ingredients_tags": _tags(r.ingredients_tags),
        "ingredients_text": "" if pd.isna(r.ingredients) else str(r.ingredients),
        "categories_tags": _tags(r.categories_tags),
        "is_beverage": bool(r.is_beverage),
        "region": r.region,
        "sugars": _num(r.sugars_100g),
        "fat": _num(r.fat_100g),
        "proteins": _num(r.proteins_100g),
        "carbohydrates": _num(r.carbohydrates_100g),
        "polyols": _num(r.polyols_100g),
        "fiber": _num(r.fiber_100g),
        "energy_kcal": _num(r.energy_kcal_100g),
    }
    for v in check_product(product):
        rows.append({
            "code": r.code,
            "region": r.region,
            "claim": v["claim"],
            "verdict": v["verdict"],
            "rule": v["rule"],
            "evidence": v["evidence"],
        })

vdf = pd.DataFrame(rows)
vdf.to_parquet("data/processed/verdicts.parquet", index=False)


def _dnm_pct(sub: pd.DataFrame) -> pd.Series:
    m = sub.get("matches", 0)
    d = sub.get("does_not_match", 0)
    denom = m + d
    return (100.0 * d / denom.replace(0, float("nan"))).round(1)


eu = vdf[vdf["region"] == "eu"]
eu_ct = pd.crosstab(eu["claim"], eu["verdict"])
eu_ct["does_not_match_pct"] = _dnm_pct(eu_ct)
print("=== EU: claim x verdict ===")
print(eu_ct.to_string())

all_ct = pd.crosstab(vdf["claim"], vdf["verdict"])
all_summary = pd.DataFrame({
    "matches": all_ct.get("matches", 0),
    "does_not_match": all_ct.get("does_not_match", 0),
    "does_not_match_pct": _dnm_pct(all_ct),
})
print("\n=== All Regions: does_not_match % ===")
print(all_summary.to_string())

nas_dnm = vdf[(vdf["claim"] == "no_added_sugar") & (vdf["verdict"] == "does_not_match")]
print("\n=== no_added_sugar: top 15 does_not_match evidence ===")
print(nas_dnm["evidence"].value_counts().head(15).to_string())

wg_dnm = vdf[(vdf["claim"] == "wholegrain") & (vdf["verdict"] == "does_not_match")]
print("\n=== wholegrain: 3 example does_not_match ===")
print(wg_dnm[["code", "region", "evidence"]].head(3).to_string(index=False))

print(f"\nElapsed: {time.perf_counter() - t0:.2f}s")
