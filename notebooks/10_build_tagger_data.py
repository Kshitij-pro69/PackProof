from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import sys

import orjson
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.baseline import keyword_classify
from src.labellens.ingredient_classes import CLASSES, id_to_class
from src.labellens.ocr_noise import add_ocr_noise

SRC = "data/raw/food.parquet"
OUT_DIR = Path("data/processed/tagger")
OTHER_CAP_PER_LANG = 15_000
SEED = 42


def _clean_text(raw: str) -> str:
    return " ".join(raw.replace("_", "").replace("*", "").split())


def _f1_scores(y_true: list[str], y_pred: list[str], labels: list[str]) -> tuple[float, dict[str, float]]:
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            tp[yt] += 1
        else:
            fp[yp] += 1
            fn[yt] += 1
    per_class: dict[str, float] = {}
    for c in labels:
        denom = 2 * tp[c] + fp[c] + fn[c]
        per_class[c] = (2 * tp[c] / denom) if denom > 0 else 0.0
    macro = sum(per_class.values()) / len(labels) if labels else 0.0
    return macro, per_class


def _evaluate(df: pd.DataFrame, title: str, top_langs: list[str]) -> None:
    y_true = df["label"].tolist()
    y_pred = [keyword_classify(t) for t in df["text"].tolist()]
    macro, per_class = _f1_scores(y_true, y_pred, CLASSES)

    print(f"\n=== Baseline Evaluation: {title} (n={len(df):,}) ===")
    print(f"Macro F1: {macro:.4f}")
    print("Per-class F1:")
    for c in CLASSES:
        print(f"  {c:<20} {per_class[c]:.4f}")

    print("Per-language Macro F1 (top 6 languages):")
    langs = df["lang"].tolist()
    for lg in top_langs:
        lt = [yt for yt, l in zip(y_true, langs) if l == lg]
        lp = [yp for yp, l in zip(y_pred, langs) if l == lg]
        present = sorted(set(lt) | set(lp))
        lmacro, _ = _f1_scores(lt, lp, present)
        print(f"  {lg:<10} n={len(lt):<7,} macro_f1={lmacro:.4f}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(SRC)
    total_products = pf.metadata.num_rows

    seen: dict[str, tuple[str, str, str, str]] = {}
    conflicts: set[str] = set()
    id_counts: dict[str, Counter[str]] = defaultdict(Counter)
    id_cache: dict[str, str] = {}
    total_before_dedup = 0

    pbar = tqdm(total=total_products, unit="prod", desc="Reading food.parquet")
    for batch in pf.iter_batches(batch_size=50_000, columns=["code", "lang", "ingredients"]):
        langs = batch.column("lang").to_pylist()
        ings = batch.column("ingredients").to_pylist()
        pbar.update(len(ings))

        for lang_val, raw_ing in zip(langs, ings):
            if not raw_ing:
                continue
            try:
                items = orjson.loads(raw_ing)
            except orjson.JSONDecodeError:
                continue
            if not isinstance(items, list):
                continue

            lang = lang_val or "unknown"
            stack = list(reversed(items))
            while stack:
                item = stack.pop()
                if not isinstance(item, dict):
                    continue
                sub = item.get("ingredients")
                if isinstance(sub, list) and sub:
                    stack.extend(reversed(sub))

                if item.get("is_in_taxonomy") != 1:
                    continue
                raw_text = item.get("text")
                if not isinstance(raw_text, str):
                    continue
                text = _clean_text(raw_text)
                if len(text) < 2:
                    continue

                tag_id = item.get("id") or ""
                label = id_cache.get(tag_id)
                if label is None:
                    label = id_to_class(tag_id)
                    id_cache[tag_id] = label

                total_before_dedup += 1
                id_counts[label][tag_id] += 1

                key = text.lower()
                if key in conflicts:
                    continue
                prev = seen.get(key)
                if prev is None:
                    seen[key] = (text, label, lang, tag_id)
                elif prev[1] != label:
                    del seen[key]
                    conflicts.add(key)
    pbar.close()

    total_after_dedup = len(seen)
    print(f"\nTotal taxonomy items before dedup : {total_before_dedup:,}")
    print(f"Texts dropped for conflicting labels: {len(conflicts):,}")
    print(f"Total unique texts after dedup     : {total_after_dedup:,}")

    # Cap "other" at 15,000 per language; keep all rows for non-other classes.
    rng = random.Random(SEED)
    other_by_lang: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    kept: list[tuple[str, str, str, str]] = []
    for rec in seen.values():
        if rec[1] == "other":
            other_by_lang[rec[2]].append(rec)
        else:
            kept.append(rec)

    for lang in sorted(other_by_lang):
        bucket = other_by_lang[lang]
        if len(bucket) > OTHER_CAP_PER_LANG:
            kept.extend(rng.sample(bucket, OTHER_CAP_PER_LANG))
        else:
            kept.extend(bucket)

    print(f"Total rows after capping 'other'   : {len(kept):,}")

    # Stratified 80/10/10 split by label (every row already has a unique lowercased text).
    by_label: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for rec in kept:
        by_label[rec[1]].append(rec)

    train_rows, val_rows, test_rows = [], [], []
    for label in CLASSES:
        group = by_label[label]
        rng.shuffle(group)
        n = len(group)
        n_train = int(0.8 * n)
        n_val = int(0.1 * n)
        train_rows.extend(group[:n_train])
        val_rows.extend(group[n_train : n_train + n_val])
        test_rows.extend(group[n_train + n_val :])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    cols = ["text", "label", "lang", "id"]
    splits = {
        "train": pd.DataFrame(train_rows, columns=cols),
        "val": pd.DataFrame(val_rows, columns=cols),
        "test": pd.DataFrame(test_rows, columns=cols),
    }
    for name, sdf in splits.items():
        sdf.to_parquet(OUT_DIR / f"{name}.parquet", index=False)

    test_df = splits["test"]
    noisy_df = test_df.copy()
    noisy_df["text"] = [
        add_ocr_noise(t, rate=0.1, seed=SEED + i) for i, t in enumerate(test_df["text"].tolist())
    ]
    noisy_df.to_parquet(OUT_DIR / "test_noisy.parquet", index=False)

    print("\n=== Class counts per split ===")
    class_tbl = pd.DataFrame({
        name: sdf["label"].value_counts().reindex(CLASSES, fill_value=0)
        for name, sdf in splits.items()
    })
    print(class_tbl.to_string())

    print("\n=== Top 10 languages per split ===")
    for name, sdf in splits.items():
        top10 = ", ".join(f"{lg}:{cnt:,}" for lg, cnt in sdf["lang"].value_counts().head(10).items())
        print(f"  {name:<5}: {top10}")

    print("\n=== Top 25 IDs per non-other class ===")
    for c in CLASSES:
        if c == "other":
            continue
        print(f"\n[{c}]")
        for tag_id, cnt in id_counts[c].most_common(25):
            print(f"  {tag_id:<45} {cnt:,}")

    suspect_re = re.compile(r"sugar|syrup|sweet|flour|ose|malt")
    other_suspects = [
        (tag_id, cnt) for tag_id, cnt in id_counts["other"].items() if suspect_re.search(tag_id)
    ]
    other_suspects.sort(key=lambda x: x[1], reverse=True)
    print("\n=== Top 40 'other' IDs matching sugar|syrup|sweet|flour|ose|malt ===")
    for tag_id, cnt in other_suspects[:40]:
        print(f"  {tag_id:<45} {cnt:,}")

    top6_langs = test_df["lang"].value_counts().head(6).index.tolist()
    _evaluate(test_df, "test (clean)", top6_langs)
    _evaluate(noisy_df, "test_noisy (OCR rate=0.1)", top6_langs)


if __name__ == "__main__":
    main()
