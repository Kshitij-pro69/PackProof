from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.baseline import keyword_classify
from src.labellens.ocr_noise import add_ocr_noise
from src.labellens.rules import check_product
from src.labellens.tagger import classify_items, split_ingredients, tagger_available

SRC = "data/processed/claims.parquet"
MAX_PER_CLAIM = 3000
SEED = 42


def _keyword_batch(items: list[dict]) -> list[dict]:
    return [
        {
            "text": it["text"],
            "position": it["position"],
            "label": keyword_classify(it["text"]),
            "confidence": 1.0,
            "source": "keywords",
        }
        for it in items
    ]


def _score(ref: list[str], pred: list[str]) -> tuple[float, float, float]:
    acc = sum(r == p for r, p in zip(ref, pred)) / len(ref) if ref else 0.0
    tp = sum(r == "does_not_match" and p == "does_not_match" for r, p in zip(ref, pred))
    fp = sum(r != "does_not_match" and p == "does_not_match" for r, p in zip(ref, pred))
    fn = sum(r == "does_not_match" and p != "does_not_match" for r, p in zip(ref, pred))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return acc, prec, rec


def _verdict_from_tagged(claim: str, tagged: list[dict], cats: list[str]) -> str:
    if not tagged:
        return "cannot_check"
    if claim == "wholegrain":
        return "does_not_match" if tagged[0]["label"] == "refined_flour" else "matches"
    juice_cat = any("juice" in c or "nectar" in c for c in cats)
    if any(it["label"] == "added_sugar" for it in tagged):
        return "does_not_match"
    if not juice_cat and any(it["label"] == "juice_concentrate" for it in tagged):
        return "does_not_match"
    if any(it["label"] == "debatable_sugar" for it in tagged):
        return "worth_knowing"
    return "matches"


def _run_batch_verdicts(claim: str, texts: list[str], cats_list: list[list[str]], clf) -> list[str]:
    # Batch all split items across products into one classifier call for speed.
    all_items: list[dict] = []
    spans: list[tuple[int, int]] = []
    for txt in texts:
        items = split_ingredients(txt)
        start = len(all_items)
        all_items.extend(items)
        spans.append((start, len(all_items)))

    tagged_all = clf(all_items) if all_items else []
    return [
        _verdict_from_tagged(claim, tagged_all[s:e], cats)
        for (s, e), cats in zip(spans, cats_list)
    ]


def main() -> None:
    print(f"ONNX tagger available: {tagger_available()}")
    df = pd.read_parquet(SRC)
    eu = df[df["region"] == "eu"]

    configs = [
        ("no_added_sugar", "claim_no_added_sugar", "en:no-added-sugar"),
        ("wholegrain", "claim_wholegrain", "en:whole-grain"),
    ]

    for claim, col, label_tag in configs:
        sub = eu[eu[col] == True]
        if len(sub) > MAX_PER_CLAIM:
            sub = sub.sample(n=MAX_PER_CLAIM, random_state=SEED)
        sub = sub.reset_index(drop=True)

        ref_verdicts = []
        clean_texts = []
        noisy_texts = []
        cats_list = []

        for i, r in enumerate(sub.itertuples(index=False)):
            ing_tags = list(r.ingredients_tags) if r.ingredients_tags is not None else []
            cats = list(r.categories_tags) if r.categories_tags is not None else []
            txt = "" if pd.isna(r.ingredients) else str(r.ingredients)

            # Reference uses ingredients_tags (and existing wholegrain text rule when tags exist).
            ref_prod = {
                "labels_tags": [label_tag],
                "ingredients_tags": ing_tags if ing_tags else ["en:placeholder"],
                "ingredients_text": txt,
                "categories_tags": cats,
                "is_beverage": bool(r.is_beverage),
                "region": "eu",
            }
            ref_v = check_product(ref_prod)[0]["verdict"]
            ref_verdicts.append(ref_v)
            clean_texts.append(txt)
            noisy_texts.append(add_ocr_noise(txt, rate=0.1, seed=SEED + i))
            cats_list.append(cats)

        rows = []
        for mode, txts, clf in [
            ("tagger clean", clean_texts, classify_items),
            ("tagger noisy", noisy_texts, classify_items),
            ("keywords clean", clean_texts, _keyword_batch),
            ("keywords noisy", noisy_texts, _keyword_batch),
        ]:
            preds = _run_batch_verdicts(claim, txts, cats_list, clf)
            acc, prec, rec = _score(ref_verdicts, preds)
            rows.append({
                "mode": mode,
                "accuracy": round(acc, 4),
                "dnm_precision": round(prec, 4),
                "dnm_recall": round(rec, 4),
            })

        print(f"\n=== {claim} (EU, n={len(sub):,}) ===")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
