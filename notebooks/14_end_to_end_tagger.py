from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.baseline import keyword_classify
from src.labellens.ocr_noise import add_ocr_noise
from src.labellens.rules import check_product, evaluate_no_added_sugar_tagged
from src.labellens.tagger import (
    classify_items,
    get_dropped_count,
    reset_dropped_count,
    split_ingredients,
    tagger_status,
)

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


def _run_batch_verdicts(
    claim: str, label_tag: str, texts: list[str], cats_list: list[list[str]], bev_list: list[bool], clf
) -> list[str]:
    all_items: list[dict] = []
    spans: list[tuple[int, int]] = []
    for txt in texts:
        items = split_ingredients(txt)
        start = len(all_items)
        all_items.extend(items)
        spans.append((start, len(all_items)))

    tagged_all = clf(all_items) if all_items else []
    verdicts = []
    for txt, (s, e), cats, is_bev in zip(texts, spans, cats_list, bev_list):
        if claim == "no_added_sugar":
            if not txt.strip():
                verdicts.append("cannot_check")
            elif s == e:
                verdicts.append("matches")
            else:
                verdicts.append(
                    evaluate_no_added_sugar_tagged(tagged_all[s:e], cats, is_beverage=is_bev)["verdict"]
                )
        else:
            # Use a single-item precomputed classifier so check_product runs the exact hybrid rule.
            first_res = tagged_all[s : s + 1]
            prod = {
                "labels_tags": [label_tag],
                "ingredients_tags": [],
                "ingredients_text": txt,
                "categories_tags": cats,
                "is_beverage": is_bev,
                "region": "eu",
            }
            verdicts.append(check_product(prod, classifier=lambda _: first_res)[0]["verdict"])
    return verdicts


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    avail, reason = tagger_status()
    print(f"ONNX tagger status: available={avail} ({reason})")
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
        bev_list = []

        for i, r in enumerate(sub.itertuples(index=False)):
            ing_tags = list(r.ingredients_tags) if r.ingredients_tags is not None else []
            cats = list(r.categories_tags) if r.categories_tags is not None else []
            txt = "" if pd.isna(r.ingredients) else str(r.ingredients)
            is_bev = bool(r.is_beverage)

            ref_prod = {
                "labels_tags": [label_tag],
                "ingredients_tags": ing_tags if ing_tags else ["en:placeholder"],
                "ingredients_text": txt,
                "categories_tags": cats,
                "is_beverage": is_bev,
                "region": "eu",
            }
            ref_v = check_product(ref_prod)[0]["verdict"]
            ref_verdicts.append(ref_v)
            clean_texts.append(txt)
            noisy_texts.append(add_ocr_noise(txt, rate=0.1, seed=SEED + i))
            cats_list.append(cats)
            bev_list.append(is_bev)

        rows = []
        for mode, txts, clf in [
            ("tagger clean", clean_texts, classify_items),
            ("tagger noisy", noisy_texts, classify_items),
            ("keywords clean", clean_texts, _keyword_batch),
            ("keywords noisy", noisy_texts, _keyword_batch),
        ]:
            reset_dropped_count()
            preds = _run_batch_verdicts(claim, label_tag, txts, cats_list, bev_list, clf)
            dropped = get_dropped_count()
            acc, prec, rec = _score(ref_verdicts, preds)
            rows.append({
                "mode": mode,
                "accuracy": round(acc, 4),
                "dnm_precision": round(prec, 4),
                "dnm_recall": round(rec, 4),
                "dropped_items": dropped,
            })

        print(f"\n=== {claim} (EU, n={len(sub):,}) ===")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
