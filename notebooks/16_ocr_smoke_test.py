from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens.ocr import ocr_text_with_status

DEFAULT_IMAGES = [
    "eval/samples/hot_tamales_ingredients.png",
    "eval/samples/hot_tamales_nutrition.png",
]


def _run_benchmark(images: list[str], lang: str, model_size: str) -> None:
    print(f"\n================ {model_size.upper()} ({lang}) ================")
    for img_path in images:
        # First call warms up and ensures the model is loaded.
        _, st1 = ocr_text_with_status(img_path, lang=lang, model_size=model_size)
        if st1 != "ok":
            print(f"[{img_path}] Error: {st1}")
            continue
        t0 = time.perf_counter()
        text, st2 = ocr_text_with_status(img_path, lang=lang, model_size=model_size)
        elapsed = time.perf_counter() - t0
        print(f"\n--- {img_path} | 2nd run: {elapsed:.2f}s ---")
        if st2 != "ok":
            print(f"Status: {st2}")
        print(text)


def main() -> None:
    args = sys.argv[1:]
    lang = "en"
    if args and args[-1] in ("en", "latin"):
        lang = args.pop()
    images = args if args else DEFAULT_IMAGES

    for size in ("mobile", "medium"):
        _run_benchmark(images, lang=lang, model_size=size)


if __name__ == "__main__":
    main()
