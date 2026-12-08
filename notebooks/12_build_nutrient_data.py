from pathlib import Path
import sys
import duckdb
import orjson
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.nutrient_model import extract_ingredient_features, map_coarse_category
from src.labellens.rules import clean_ingredients

SRC = "data/raw/food.parquet"
OUT_ALL = Path("data/processed/nutrients.parquet")
OUT_DIR = Path("data/processed/nutrients")
SAMPLE_N = 300_000
SEED = 42


def main() -> None:
    OUT_ALL.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    non_empty = "x.text IS NOT NULL AND length(trim(x.text)) > 0"
    pick_ing = (
        f"COALESCE("
        f"list_filter(ingredients_text, lambda x: x.lang = lang AND {non_empty})[1].text, "
        f"list_filter(ingredients_text, lambda x: {non_empty})[1].text)"
    )
    calc_kcal = (
        "(4*proteins_100g + 4*(carbohydrates_100g - COALESCE(polyols_100g, 0)) "
        "+ 2.4*COALESCE(polyols_100g, 0) + 9*fat_100g + 2*COALESCE(fiber_100g, 0))"
    )

    print("Filtering eligible products from food.parquet with DuckDB...")
    query = f"""
        WITH base AS (
            SELECT
                code,
                categories_tags,
                ingredients,
                {pick_ing} AS ingredients_text,
                list_filter(nutriments, lambda x: x.name = 'sugars')[1]."100g"        AS sugars_100g,
                list_filter(nutriments, lambda x: x.name = 'fat')[1]."100g"           AS fat_100g,
                list_filter(nutriments, lambda x: x.name = 'proteins')[1]."100g"      AS proteins_100g,
                list_filter(nutriments, lambda x: x.name = 'carbohydrates')[1]."100g" AS carbohydrates_100g,
                list_filter(nutriments, lambda x: x.name = 'polyols')[1]."100g"       AS polyols_100g,
                list_filter(nutriments, lambda x: x.name = 'fiber')[1]."100g"         AS fiber_100g,
                list_filter(nutriments, lambda x: x.name = 'energy-kcal')[1]."100g"   AS energy_kcal_100g,
                COALESCE(list_contains(categories_tags, 'en:beverages'), false)       AS is_beverage
            FROM '{SRC}'
            WHERE ingredients IS NOT NULL
        )
        SELECT
            code, categories_tags, ingredients, ingredients_text, is_beverage,
            sugars_100g, fat_100g, proteins_100g, energy_kcal_100g
        FROM base
        WHERE ingredients_text IS NOT NULL
          AND sugars_100g BETWEEN 0 AND 100
          AND fat_100g BETWEEN 0 AND 100
          AND proteins_100g BETWEEN 0 AND 100
          AND energy_kcal_100g BETWEEN 0 AND 900
          AND NOT (
              carbohydrates_100g IS NOT NULL
              AND abs(energy_kcal_100g - {calc_kcal}) > 20
              AND (energy_kcal_100g <= 0 OR abs(energy_kcal_100g - {calc_kcal}) > 0.35 * energy_kcal_100g)
          )
    """

    records = []
    seen_texts: set[str] = set()
    eligible_count = 0
    reader = con.sql(query).fetch_arrow_reader(batch_size=25_000)
    pbar = tqdm(unit="prod", desc="Parsing eligible products")
    for batch in reader:
        cols = {name: batch.column(name).to_pylist() for name in batch.schema.names}
        n_batch = len(cols["code"])
        eligible_count += n_batch
        pbar.update(n_batch)
        for i in range(n_batch):
            cleaned = clean_ingredients(cols["ingredients_text"][i])
            if len(cleaned) < 2:
                continue
            key = cleaned.lower()
            if key in seen_texts:
                continue
            try:
                parsed = orjson.loads(cols["ingredients"][i])
            except orjson.JSONDecodeError:
                continue
            if not isinstance(parsed, list) or not parsed:
                continue

            seen_texts.add(key)
            cats = cols["categories_tags"][i] or []
            feats = extract_ingredient_features(parsed)
            feats.update({
                "code": cols["code"][i],
                "ingredients_text": cleaned,
                "is_beverage": bool(cols["is_beverage"][i]),
                "coarse_category": map_coarse_category(cats),
                "sugars_100g": float(cols["sugars_100g"][i]),
                "fat_100g": float(cols["fat_100g"][i]),
                "proteins_100g": float(cols["proteins_100g"][i]),
                "energy_kcal_100g": float(cols["energy_kcal_100g"][i]),
            })
            records.append(feats)
    pbar.close()
    print(f"Eligible rows before dedup: {eligible_count:,}")

    df = pd.DataFrame(records)
    print(f"Unique cleaned recipes after dedup: {len(df):,}")

    if len(df) > SAMPLE_N:
        df = df.sample(n=SAMPLE_N, random_state=SEED).reset_index(drop=True)
    else:
        df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    df.to_parquet(OUT_ALL, index=False)

    n = len(df)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    df.iloc[:n_train].to_parquet(OUT_DIR / "train.parquet", index=False)
    df.iloc[n_train : n_train + n_val].to_parquet(OUT_DIR / "val.parquet", index=False)
    df.iloc[n_train + n_val :].to_parquet(OUT_DIR / "test.parquet", index=False)

    print(f"Saved {n:,} rows to {OUT_ALL} (train={n_train:,}, val={n_val:,}, test={n - n_train - n_val:,})")
    print("\nTop 10 coarse categories:")
    print(df["coarse_category"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
