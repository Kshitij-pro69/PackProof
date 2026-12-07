from pathlib import Path
import duckdb

SRC = "data/raw/food.parquet"
DST = "data/processed/claims.parquet"

CLAIMS = {
    "claim_no_added_sugar": ["en:no-added-sugar"],
    "claim_sugar_free": ["en:no-sugar"],
    "claim_low_sugar": ["en:low-sugar"],
    "claim_low_fat": ["en:low-fat"],
    "claim_fat_free": ["en:no-fat"],
    "claim_high_protein": ["en:high-proteins"],
    "claim_source_of_protein": ["en:source-of-proteins"],
    "claim_wholegrain": ["en:whole-grain", "en:100-whole-grain"],
}
ALL_TAGS = [tag for tags in CLAIMS.values() for tag in tags]
NUTRIENTS = ["sugars", "fat", "saturated-fat", "proteins", "energy-kcal", "salt", "fiber"]

nutrient_cols = ",\n    ".join(
    f'list_filter(nutriments, lambda x: x.name = \'{n}\')[1]."100g" AS {n.replace("-", "_")}_100g'
    for n in NUTRIENTS
)
claim_cols = ",\n    ".join(
    f"list_has_any(labels_tags, {tags}) AS {col}"
    for col, tags in CLAIMS.items()
)

def pick_text(col: str) -> str:
    # Prefer the entry matching the product's primary lang, falling back to any non-empty text.
    non_empty = "x.text IS NOT NULL AND length(trim(x.text)) > 0"
    return (
        f"COALESCE("
        f"list_filter({col}, lambda x: x.lang = lang AND {non_empty})[1].text, "
        f"list_filter({col}, lambda x: {non_empty})[1].text)"
    )

Path(DST).parent.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()

con.sql(f"""
COPY (
    SELECT
        code,
        lang,
        countries_tags,
        categories_tags,
        labels_tags,
        ingredients_tags,
        with_sweeteners,
        {pick_text("product_name")} AS product_name,
        {pick_text("ingredients_text")} AS ingredients,
        ingredients_text AS ingredients_all,
        {nutrient_cols},
        COALESCE(list_contains(categories_tags, 'en:beverages'), false) AS is_beverage,
        {claim_cols}
    FROM '{SRC}'
    WHERE len(list_filter(ingredients_text,
            lambda x: x.text IS NOT NULL AND length(trim(x.text)) > 0)) > 0
      AND list_has_any(labels_tags, {ALL_TAGS})
) TO '{DST}' (FORMAT PARQUET)
""")

total = con.sql(f"SELECT COUNT(*) FROM '{DST}'").fetchall()[0][0]
print(f"Total rows: {total:,}\n")

missing_exprs = ", ".join(
    f"ROUND(100.0 * COUNT(*) FILTER ({n.replace('-', '_')}_100g IS NULL) / COUNT(*), 1) AS {n.replace('-', '_')}_miss_pct"
    for n in NUTRIENTS
)
claim_queries = " UNION ALL ".join(
    f"SELECT '{c}' AS claim, COUNT(*) AS n, {missing_exprs} FROM '{DST}' WHERE {c}"
    for c in CLAIMS
)
print(con.sql(claim_queries).df().to_string(index=False))
