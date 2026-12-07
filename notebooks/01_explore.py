import duckdb

con = duckdb.connect()
FILE = "data/raw/food.parquet"

# 1. How many products in total
print(con.sql(f"SELECT COUNT(*) AS total FROM '{FILE}'"))

# 2. Every column and its type: one line each, saved to a file
schema = con.sql(f"DESCRIBE SELECT * FROM '{FILE}'").df()

with open("notebooks/schema.txt", "w", encoding="utf-8") as f:
    for name, ctype in zip(schema["column_name"], schema["column_type"]):
        line = f"{name:40} {ctype[:150]}"
        print(line)
        f.write(line + "\n")