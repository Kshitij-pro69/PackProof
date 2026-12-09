import os
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from pathlib import Path
import re
import numpy as np

DEFAULT_MODEL_SIZE = os.environ.get("PACKPROOF_OCR_MODEL_SIZE", "mobile")

_ING_START_RE = re.compile(
    r"(?<!\w)(?:ingredients|ingr[eé]dients|ingredientes|ingredienti|zutaten|"
    r"ingredi[eë]nten|sk[lł]adniki|ingredienser|sastojci|सामग्री)\s*:?\s*",
    re.IGNORECASE,
)
_ING_STOP_RE = re.compile(
    r"(?<!\w)(?:nutritional|nutrition|valeurs\s+nutritionnelles|n[aä]hrwert|"
    r"informaci[oó]n\s+nutricional|valori\s+nutrizionali|store|conserver|"
    r"conservare|aufbewahren|net\b|best\s+before|[aà]\s+consommer|mindestens|"
    r"allergen|manufactured|packed)",
    re.IGNORECASE,
)

_OCR_CACHE: dict[tuple[str, str], object] = {}
_OCR_ERRORS: dict[tuple[str, str], str] = {}


def _to_rgb_array(image) -> np.ndarray | None:
    if image is None:
        return None
    if isinstance(image, dict):
        image = image.get("composite") if image.get("composite") is not None else image.get("background")
        if image is None:
            return None
    if isinstance(image, (str, Path)):
        from PIL import Image
        image = np.array(Image.open(image))
    elif not isinstance(image, np.ndarray):
        image = np.array(image)

    if image.size == 0:
        return None
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    return np.ascontiguousarray(image, dtype=np.uint8)


def _preprocess_for_ocr(arr: np.ndarray) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        return arr

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    h, w = gray.shape[:2]
    if w > 0 and w < 1000:
        scale = 1000.0 / w
        gray = cv2.resize(gray, (1000, max(1, int(round(h * scale)))), interpolation=cv2.INTER_CUBIC)
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest > 1600:
        scale = 1600.0 / longest
        gray = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)


def _load_ocr(lang: str, model_size: str = DEFAULT_MODEL_SIZE):
    lang_key = "latin" if lang == "latin" else "en"
    size_key = "medium" if model_size == "medium" else "mobile"
    cache_key = (lang_key, size_key)
    if cache_key in _OCR_CACHE:
        return _OCR_CACHE[cache_key], "ok"
    if cache_key in _OCR_ERRORS:
        return None, _OCR_ERRORS[cache_key]

    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        msg = f"PaddleOCR could not be loaded ({exc})."
        _OCR_ERRORS[cache_key] = msg
        return None, msg

    kwargs: dict = {
        "lang": lang_key,
        "device": "cpu",
        "enable_mkldnn": False,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
    }
    if size_key == "mobile":
        kwargs["text_detection_model_name"] = "PP-OCRv5_mobile_det"
        kwargs["text_recognition_model_name"] = (
            "latin_PP-OCRv5_mobile_rec" if lang_key == "latin" else "en_PP-OCRv5_mobile_rec"
        )
    else:
        kwargs["text_detection_model_name"] = "PP-OCRv6_medium_det"
        kwargs["text_recognition_model_name"] = "PP-OCRv6_medium_rec"

    # Try PaddleOCR 3.x CPU init first, then fall back to 2.x kwargs.
    try:
        engine = PaddleOCR(**kwargs)
    except TypeError:
        try:
            engine = PaddleOCR(lang=lang_key, use_angle_cls=False, use_gpu=False, enable_mkldnn=False, show_log=False)
        except Exception as exc:
            msg = f"Could not initialize PaddleOCR ({exc})."
            _OCR_ERRORS[cache_key] = msg
            return None, msg
    except Exception as exc:
        msg = f"Could not initialize PaddleOCR ({exc})."
        _OCR_ERRORS[cache_key] = msg
        return None, msg

    _OCR_CACHE[cache_key] = engine
    return engine, "ok"


def _sort_reading_order(boxes_and_texts: list[tuple[np.ndarray, str]]) -> str:
    if not boxes_and_texts:
        return ""

    entries = []
    heights = []
    for box, txt in boxes_and_texts:
        t = (txt or "").strip()
        if not t:
            continue
        pts = np.asarray(box, dtype=float)
        if pts.ndim == 2 and pts.shape[0] >= 2:
            x_min = float(np.min(pts[:, 0]))
            y_min = float(np.min(pts[:, 1]))
            y_max = float(np.max(pts[:, 1]))
            y_mid = 0.5 * (y_min + y_max)
            h = max(1.0, y_max - y_min)
        else:
            x_min, y_mid, h = 0.0, 0.0, 20.0
        heights.append(h)
        entries.append((y_mid, x_min, t))

    if not entries:
        return ""

    entries.sort(key=lambda e: (e[0], e[1]))
    line_tol = max(10.0, 0.5 * float(np.median(heights)))

    lines: list[list[tuple[float, float, str]]] = []
    for item in entries:
        if not lines or abs(item[0] - lines[-1][0][0]) > line_tol:
            lines.append([item])
        else:
            lines[-1].append(item)

    joined_lines = [
        " ".join(t for _, _, t in sorted(line, key=lambda e: e[1]))
        for line in lines
    ]
    return "\n".join(joined_lines)


def _extract_boxes_and_texts(raw) -> list[tuple[np.ndarray, str]]:
    items: list[tuple[np.ndarray, str]] = []
    if not raw:
        return items

    # PaddleOCR 3.x: list of dict-like Result objects with rec_texts & dt_polys / rec_polys.
    first = raw[0]
    if isinstance(first, dict) or hasattr(first, "get"):
        for res in raw:
            texts = res.get("rec_texts") or []
            polys = res.get("rec_polys")
            if polys is None:
                polys = res.get("dt_polys")
            if polys is None:
                polys = [np.zeros((4, 2))] * len(texts)
            for poly, txt in zip(polys, texts):
                items.append((np.asarray(poly), str(txt)))
        return items

    # PaddleOCR 2.x: [[[box, (text, score)], ...]]
    for page in raw:
        if not page:
            continue
        for entry in page:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                box, rec = entry[0], entry[1]
                txt = rec[0] if isinstance(rec, (list, tuple)) else str(rec)
                items.append((np.asarray(box), str(txt)))
    return items


def ocr_text_with_status(image, lang: str = "en", model_size: str = DEFAULT_MODEL_SIZE) -> tuple[str, str]:
    arr = _to_rgb_array(image)
    if arr is None:
        return "", "No image provided."

    engine, status = _load_ocr(lang, model_size=model_size)
    if engine is None:
        return "", status

    prepped = _preprocess_for_ocr(arr)
    try:
        if hasattr(engine, "predict"):
            raw = list(engine.predict(prepped))
        else:
            raw = engine.ocr(prepped, cls=True)
    except Exception as exc:
        return "", f"OCR failed ({exc})."

    text = _sort_reading_order(_extract_boxes_and_texts(raw))
    return text, "ok"


def ocr_text(image, lang: str = "en", model_size: str = DEFAULT_MODEL_SIZE) -> str:
    text, _ = ocr_text_with_status(image, lang=lang, model_size=model_size)
    return text


def extract_ingredients_section(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return ""
    m_start = _ING_START_RE.search(raw)
    if not m_start:
        return raw
    tail = raw[m_start.end() :]
    m_stop = _ING_STOP_RE.search(tail)
    end = min(m_stop.start(), 400) if m_stop else 400
    section = tail[:end].strip(" \t\r\n:;-–—")
    return section if section else raw
