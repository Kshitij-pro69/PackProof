import duckdb

SRC = "data/processed/claims.parquet"
con = duckdb.connect()

RULES = [
    ("claim_low_sugar", "sugars_100g IS NOT NULL",
     "sugars_100g > IF(is_beverage, 2.5, 5.0)", "is_beverage, sugars_100g"),
    ("claim_sugar_free", "sugars_100g IS NOT NULL",
     "sugars_100g > 0.5", "sugars_100g"),
    ("claim_low_fat", "fat_100g IS NOT NULL",
     "fat_100g > IF(is_beverage, 1.5, 3.0)", "is_beverage, fat_100g"),
    ("claim_fat_free", "fat_100g IS NOT NULL",
     "fat_100g > 0.5", "fat_100g"),
    ("claim_high_protein",
     "proteins_100g IS NOT NULL AND energy_kcal_100g IS NOT NULL AND energy_kcal_100g != 0",
     "(proteins_100g * 4.0 / energy_kcal_100g) < 0.20",
     "proteins_100g, energy_kcal_100g, ROUND(proteins_100g * 4.0 / energy_kcal_100g, 3) AS ratio"),
    ("claim_source_of_protein",
     "proteins_100g IS NOT NULL AND energy_kcal_100g IS NOT NULL AND energy_kcal_100g != 0",
     "(proteins_100g * 4.0 / energy_kcal_100g) < 0.12",
     "proteins_100g, energy_kcal_100g, ROUND(proteins_100g * 4.0 / energy_kcal_100g, 3) AS ratio"),
]
REGIONS = ["eu", "us", "in", "other"]

print("=== Flagged % by Region ===")
t1 = " UNION ALL ".join(
    f"SELECT '{claim}' AS claim, " + ", ".join(
        f"COUNT(*) FILTER (region = '{r}') AS {r}_n, "
        f"ROUND(100.0 * COUNT(*) FILTER (region = '{r}' AND ({viol})) / NULLIF(COUNT(*) FILTER (region = '{r}'), 0), 1) AS {r}_pct"
        for r in REGIONS
    ) + f" FROM '{SRC}' WHERE {claim} AND {elig}"
    for claim, elig, viol, _ in RULES
)
print(con.sql(t1).df().to_string(index=False))

print("\n=== EU Only (excluding energy_mismatch) ===")
t2 = " UNION ALL ".join(
    f"SELECT '{claim}' AS claim, COUNT(*) AS eligible, COUNT(*) FILTER ({viol}) AS flagged, "
    f"ROUND(100.0 * COUNT(*) FILTER ({viol}) / NULLIF(COUNT(*), 0), 1) AS flagged_pct "
    f"FROM '{SRC}' WHERE {claim} AND {elig} AND region = 'eu' AND NOT energy_mismatch"
    for claim, elig, viol, _ in RULES
)
print(con.sql(t2).df().to_string(index=False))

print("\n=== Energy Mismatch by Region ===")
print(con.sql(f"""
    SELECT region, COUNT(*) AS total, COUNT(*) FILTER (energy_mismatch) AS mismatch,
           ROUND(100.0 * COUNT(*) FILTER (energy_mismatch) / COUNT(*), 1) AS mismatch_pct
    FROM '{SRC}'
    GROUP BY region
    ORDER BY total DESC
""").df().to_string(index=False))

print("\n=== EU Flagged Examples (2 per claim) ===")
for claim, elig, viol, cols in RULES:
    print(f"\n[{claim}]")
    print(con.sql(f"""
        SELECT code, product_name, {cols}
        FROM '{SRC}'
        WHERE {claim} AND {elig} AND {viol} AND region = 'eu'
        LIMIT 2
    """).df().to_string(index=False))
