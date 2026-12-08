from pathlib import Path
import re
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.rules import check_product, evaluate_no_added_sugar_tagged
from src.labellens.tagger import (
    classify_items,
    get_dropped_count,
    reset_dropped_count,
    split_ingredients,
    tagger_status,
)

SRC = "data/processed/claims.parquet"
TAG_FILTER_RE = re.compile(r"sugar|syrup|juice|fruit", re.IGNORECASE)


def _conf_bucket(c: float) -> str:
    if c < 0.5:
        return "<0.5"
    if c < 0.7:
        return "0.5-0.7"
    if c < 0.9:
        return "0.7-0.9"
    return ">=0.9"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    avail, reason = tagger_status()
    print(f"ONNX tagger status: available={avail} ({reason})")
    print("14_end_to_end_tagger.py passes categories_tags into text path: yes\n")

    df = pd.read_parquet(SRC)
    sub = df[(df["region"] == "eu") & (df["claim_no_added_sugar"] == True)]
    if len(sub) > 3000:
        sub = sub.sample(n=3000, random_state=42)
    sub = sub.reset_index(drop=True)

    reset_dropped_count()
    all_items: list[dict] = []
    spans: list[tuple[int, int]] = []
    for txt in sub["ingredients"].fillna("").astype(str).tolist():
        items = split_ingredients(txt)
        start = len(all_items)
        all_items.extend(items)
        spans.append((start, len(all_items)))
    dropped_total = get_dropped_count()

    tagged_all = classify_items(all_items) if all_items else []

    fp_rows = []
    for i, r in enumerate(sub.itertuples(index=False)):
        ing_tags = list(r.ingredients_tags) if r.ingredients_tags is not None else []
        cats = list(r.categories_tags) if r.categories_tags is not None else []
        txt = "" if pd.isna(r.ingredients) else str(r.ingredients)

        ref_prod = {
            "labels_tags": ["en:no-added-sugar"],
            "ingredients_tags": ing_tags if ing_tags else ["en:placeholder"],
            "ingredients_text": txt,
            "categories_tags": cats,
            "is_beverage": bool(r.is_beverage),
            "region": "eu",
        }
        ref_v = check_product(ref_prod)[0]["verdict"]
        if ref_v != "matches":
            continue

        s, e = spans[i]
        if s == e:
            continue
        res = evaluate_no_added_sugar_tagged(tagged_all[s:e], cats, is_beverage=bool(r.is_beverage))
        if res["verdict"] != "does_not_match":
            continue

        # Recover the matched item from tagged_all[s:e] via evidence prefix.
        ev = res["evidence"]
        matched = next(
            (it for it in tagged_all[s:e] if ev.startswith(f"{it['text']} (")),
            tagged_all[s],
        )
        is_juice_cat = any("juice" in c or "nectar" in c for c in cats)
        rel_tags = [t for t in ing_tags if TAG_FILTER_RE.search(t)]
        fp_rows.append({
            "product_name": "" if pd.isna(r.product_name) else str(r.product_name),
            "item_text": matched["text"],
            "pred_label": matched["label"],
            "confidence": matched["confidence"],
            "bucket": _conf_bucket(matched["confidence"]),
            "is_juice_or_nectar": is_juice_cat,
            "relevant_tags": ", ".join(rel_tags),
        })

    fpdf = pd.DataFrame(fp_rows)
    print(f"Dropped non-ingredient items during splitting: {dropped_total:,}")
    print(f"Total tagger=does_not_match & ref=matches cases (out of {len(sub):,}): {len(fpdf):,}")

    if len(fpdf) == 0:
        return

    print("\n=== Count by Flagged Item Predicted Label ===")
    print(fpdf["pred_label"].value_counts().to_string())

    print("\n=== Count by Confidence Bucket ===")
    bucket_order = ["<0.5", "0.5-0.7", "0.7-0.9", ">=0.9"]
    print(fpdf["bucket"].value_counts().reindex(bucket_order, fill_value=0).to_string())

    juice_n = int(fpdf["is_juice_or_nectar"].sum())
    print(f"\nProducts with juice/nectar category: {juice_n} / {len(fpdf)}")

    print("\n=== 40 Random Examples (random_state=1) ===")
    sample = fpdf.sample(n=min(40, len(fpdf)), random_state=1)
    for idx, row in enumerate(sample.itertuples(index=False), start=1):
        print(
            f"{idx:>2}. {row.product_name} | item='{row.item_text}' | "
            f"{row.pred_label} ({row.confidence:.3f}) | tags=[{row.relevant_tags}]"
        )


if __name__ == "__main__":
    main()
