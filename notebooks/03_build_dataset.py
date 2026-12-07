from pathlib import Path
import duckdb

SRC = "data/raw/food.parquet"
DST = "data/processed/claims.parquet"

CLAIMS = {
    "claim_no_added_sugar": ["en:no-added-sugar"],
    "claim_sugar_free": ["en:no-sugar"],
    "claim_low_sugar_naive": ["en:low-sugar"],
    "claim_low_fat_naive": ["en:low-fat"],
    "claim_fat_free": ["en:no-fat"],
    "claim_high_protein": ["en:high-proteins"],
    "claim_source_of_protein": ["en:source-of-proteins"],
    "claim_wholegrain": ["en:whole-grain", "en:100-whole-grain"],
}
ALL_TAGS = [tag for tags in CLAIMS.values() for tag in tags]
NUTRIENTS = ["sugars", "fat", "saturated-fat", "proteins", "carbohydrates", "polyols", "energy-kcal", "salt", "fiber"]
EU_TAGS = [
    "en:austria", "en:belgium", "en:bulgaria", "en:croatia", "en:cyprus",
    "en:czech-republic", "en:czechia", "en:denmark", "en:estonia", "en:finland",
    "en:france", "en:germany", "en:greece", "en:hungary", "en:ireland", "en:italy",
    "en:latvia", "en:lithuania", "en:luxembourg", "en:malta", "en:netherlands",
    "en:poland", "en:portugal", "en:romania", "en:slovakia", "en:slovenia",
    "en:spain", "en:sweden", "en:united-kingdom", "en:switzerland", "en:norway",
]

nutrient_cols = ",\n        ".join(
    f'list_filter(nutriments, lambda x: x.name = \'{n}\')[1]."100g" AS {n.replace("-", "_")}_100g'
    for n in NUTRIENTS
)
claim_cols = ",\n        ".join(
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

calc_kcal = "(4*proteins_100g + 4*carbohydrates_100g + 9*fat_100g)"
con.sql(f"""
COPY (
    WITH base AS (
        SELECT
            code, lang, countries_tags, categories_tags, labels, labels_tags, ingredients_tags, with_sweeteners,
            {pick_text("product_name")} AS product_name,
            {pick_text("ingredients_text")} AS ingredients,
            ingredients_text AS ingredients_all,
            {nutrient_cols},
            COALESCE(list_contains(categories_tags, 'en:beverages'), false) AS is_beverage,
            CASE
                WHEN list_has_any(countries_tags, ['en:united-states', 'en:canada']) THEN 'us'
                WHEN list_contains(countries_tags, 'en:india') THEN 'in'
                WHEN list_has_any(countries_tags, {EU_TAGS}) THEN 'eu'
                ELSE 'other'
            END AS region,
            {claim_cols},
            len(list_filter(labels_tags, lambda x: regexp_matches(x, 'reduced-sugar|[0-9]+-less-sugar'))) > 0 AS has_reduced_sugar_tag,
            len(list_filter(labels_tags, lambda x: regexp_matches(x, 'reduced-fat|[0-9]+-less-fat'))) > 0 AS has_reduced_fat_tag
        FROM '{SRC}'
        WHERE len(list_filter(ingredients_text,
                lambda x: x.text IS NOT NULL AND length(trim(x.text)) > 0)) > 0
          AND list_has_any(labels_tags, {ALL_TAGS})
    )
    SELECT *,
        claim_low_sugar_naive AND NOT has_reduced_sugar_tag AS claim_low_sugar,
        claim_low_fat_naive AND NOT has_reduced_fat_tag AS claim_low_fat,
        COALESCE(
            energy_kcal_100g > 0 AND proteins_100g IS NOT NULL
            AND carbohydrates_100g IS NOT NULL AND fat_100g IS NOT NULL
            AND abs(energy_kcal_100g - {calc_kcal}) / energy_kcal_100g > 0.35
            AND abs(energy_kcal_100g - {calc_kcal}) > 20,
            false
        ) AS energy_mismatch,
        COALESCE(energy_kcal_100g > 900, false) AS energy_impossible
    FROM base
) TO '{DST}' (FORMAT PARQUET)
""")

total = con.sql(f"SELECT COUNT(*) FROM '{DST}'").fetchall()[0][0]
print(f"Total rows: {total:,}\n")
summary_claims = [c.replace("_naive", "") for c in CLAIMS]
missing_exprs = ", ".join(
    f"ROUND(100.0 * COUNT(*) FILTER ({n.replace('-', '_')}_100g IS NULL) / COUNT(*), 1) AS {n.replace('-', '_')}_miss_pct"
    for n in NUTRIENTS
)
print(con.sql(" UNION ALL ".join(
    f"SELECT '{c}' AS claim, COUNT(*) AS n, {missing_exprs} FROM '{DST}' WHERE {c}" for c in summary_claims
)).df().to_string(index=False))
