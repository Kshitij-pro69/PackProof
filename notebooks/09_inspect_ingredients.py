import duckdb

SRC = "data/raw/food.parquet"
con = duckdb.connect()

non_null = con.sql(f"SELECT COUNT(*) FROM '{SRC}' WHERE ingredients IS NOT NULL").fetchall()[0][0]
print(f"Products with non-null ingredients: {non_null:,}\n")

for lang in ("fr", "de", "en"):
    rows = con.sql(f"""
        SELECT code, ingredients
        FROM '{SRC}'
        WHERE ingredients IS NOT NULL AND lang = '{lang}'
        LIMIT 1
    """).fetchall()
    print(f"=== lang={lang} ===")
    if rows:
        code, raw = rows[0]
        print(f"code: {code}")
        print(str(raw)[:1500])
    else:
        print("(none found)")
    print()
