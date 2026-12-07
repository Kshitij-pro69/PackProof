from pathlib import Path
import pandas as pd

CLAIMS = [
    "no_added_sugar",
    "sugar_free",
    "low_sugar",
    "low_fat",
    "fat_free",
    "high_protein",
    "source_of_protein",
    "wholegrain",
]

verdicts = pd.read_parquet("data/processed/verdicts.parquet")
claims = pd.read_parquet(
    "data/processed/claims.parquet",
    columns=["code", "product_name", "sugars_100g", "fat_100g", "proteins_100g", "energy_kcal_100g"],
)
merged = verdicts.merge(claims, on="code", how="left")

samples = []
for claim in CLAIMS:
    for verdict, k in [("does_not_match", 5), ("matches", 3)]:
        sub = merged[(merged["claim"] == claim) & (merged["verdict"] == verdict)]
        if len(sub) > 0:
            samples.append(sub.sample(n=min(k, len(sub)), random_state=42))

out = pd.concat(samples, ignore_index=True)
out["url"] = "https://world.openfoodfacts.org/product/" + out["code"].astype(str).str.strip()
out["my_label"] = ""
out["notes"] = ""

cols = [
    "code", "url", "product_name", "region", "claim", "verdict", "evidence",
    "sugars_100g", "fat_100g", "proteins_100g", "energy_kcal_100g", "my_label", "notes",
]
Path("eval").mkdir(parents=True, exist_ok=True)
out[cols].to_csv("eval/handcheck.csv", index=False)
print(f"Wrote {len(out)} rows to eval/handcheck.csv")
print("\n".join(out["url"].head(3)))
