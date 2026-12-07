import duckdb

SRC = "data/processed/claims.parquet"
con = duckdb.connect()

ROWS = [
    ("low sugar naive", "claim_low_sugar_naive", "sugars_100g", "sugars_100g > IF(is_beverage, 2.5, 5.0)"),
    ("low sugar strict", "claim_low_sugar", "sugars_100g", "sugars_100g > IF(is_beverage, 2.5, 5.0)"),
    ("low fat naive", "claim_low_fat_naive", "fat_100g", "fat_100g > IF(is_beverage, 1.5, 3.0)"),
    ("low fat strict", "claim_low_fat", "fat_100g", "fat_100g > IF(is_beverage, 1.5, 3.0)"),
]

table_sql = " UNION ALL ".join(
    f"""
    SELECT
        '{label}' AS claim,
        COUNT(*) AS eligible,
        COUNT(*) FILTER ({viol}) AS flagged,
        ROUND(100.0 * COUNT(*) FILTER ({viol}) / NULLIF(COUNT(*), 0), 1) AS flagged_pct,
        ROUND(median({col}) FILTER ({viol}), 2) AS median_flagged
    FROM '{SRC}'
    WHERE region = 'eu' AND {claim} AND {col} IS NOT NULL
    """
    for label, claim, col, viol in ROWS
)
print(con.sql(table_sql).df().to_string(index=False))

reduced_counts = con.sql(f"""
    SELECT
        COUNT(*) FILTER (claim_low_sugar_naive AND sugars_100g IS NOT NULL AND sugars_100g > IF(is_beverage, 2.5, 5.0) AND has_reduced_sugar_tag) AS low_sugar_naive_flagged_with_reduced,
        COUNT(*) FILTER (claim_low_fat_naive AND fat_100g IS NOT NULL AND fat_100g > IF(is_beverage, 1.5, 3.0) AND has_reduced_fat_tag) AS low_fat_naive_flagged_with_reduced
    FROM '{SRC}'
    WHERE region = 'eu'
""").df()
print("\nNaive-flagged EU products with reduced tag:")
print(reduced_counts.to_string(index=False))

viol_sugar = "sugars_100g > IF(is_beverage, 2.5, 5.0)"
for status, cond in [("flagged", viol_sugar), ("passed", f"NOT ({viol_sugar})")]:
    print(f"\n--- EU naive low-sugar ({status}) top 15 labels_tags containing 'sugar' ---")
    print(con.sql(f"""
        SELECT tag, COUNT(*) AS n
        FROM (
            SELECT unnest(labels_tags) AS tag
            FROM '{SRC}'
            WHERE region = 'eu' AND claim_low_sugar_naive AND sugars_100g IS NOT NULL AND {cond}
        )
        WHERE regexp_matches(tag, 'sugar')
        GROUP BY tag
        ORDER BY n DESC
        LIMIT 15
    """).df().to_string(index=False))
