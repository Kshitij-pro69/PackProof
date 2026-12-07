import duckdb

con = duckdb.connect()
FILE = "data/raw/food.parquet"

# A view with just the columns we care about.
# nutriments is a list of {name, 100g, ...}, so we pull out each nutrient by name.
con.sql(f"""
CREATE OR REPLACE VIEW products AS
SELECT
    code,
    lang,
    labels_tags,
    len(list_filter(ingredients_text,
        lambda x: x.text IS NOT NULL AND length(trim(x.text)) > 0)) > 0   AS has_ingredients,
    list_filter(nutriments, lambda x: x.name = 'sugars')[1]."100g"       AS sugars_100g,
    list_filter(nutriments, lambda x: x.name = 'fat')[1]."100g"          AS fat_100g,
    list_filter(nutriments, lambda x: x.name = 'proteins')[1]."100g"     AS proteins_100g,
    list_filter(nutriments, lambda x: x.name = 'energy-kcal')[1]."100g"  AS energy_kcal_100g
FROM '{FILE}'
""")

# 1. How much usable data is there?
print("=== 1. Coverage ===")
print(con.sql("""
SELECT
    COUNT(*)                                                  AS total,
    COUNT(*) FILTER (has_ingredients)                         AS with_ingredients,
    COUNT(*) FILTER (sugars_100g IS NOT NULL
                     AND fat_100g IS NOT NULL
                     AND proteins_100g IS NOT NULL)           AS with_nutrition,
    COUNT(*) FILTER (len(labels_tags) > 0)                    AS with_labels,
    COUNT(*) FILTER (has_ingredients
                     AND sugars_100g IS NOT NULL
                     AND len(labels_tags) > 0)                AS all_three
FROM products
""").df().to_string())

# 2. What do claim tags related to our 5 claims actually look like?
print("\n=== 2. Claim-like label tags ===")
print(con.sql("""
SELECT tag, COUNT(*) AS n
FROM (SELECT unnest(labels_tags) AS tag FROM products)
WHERE regexp_matches(tag, 'sugar|sucre|zucker|azucar|fat|gras|fett|protein|grain|complet|integral|vollkorn')
GROUP BY tag
ORDER BY n DESC
LIMIT 60
""").df().to_string())

# 3. Which languages dominate among usable products?
print("\n=== 3. Top languages (products with ingredients + labels) ===")
print(con.sql("""
SELECT lang, COUNT(*) AS n
FROM products
WHERE has_ingredients AND len(labels_tags) > 0
GROUP BY lang
ORDER BY n DESC
LIMIT 15
""").df().to_string())