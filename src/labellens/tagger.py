import html
import json
from pathlib import Path
import re
import numpy as np

from .baseline import keyword_classify

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "tagger"
MAX_LENGTH = 32

_STATE: dict = {
    "loaded": False,
    "session": None,
    "tokenizer": None,
    "labels": None,
    "input_names": [],
    "reason": "not loaded",
}
_STATS: dict[str, int] = {"dropped_items": 0}

_PCT_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")
_BRACKET_SPLIT_RE = re.compile(r"[\(\)\[\]\{\}]")
_SUB_SPLIT_RE = re.compile(r"[,;:]|(?<!\d)\.(?!\d)")
_CLAIM_OR_NEGATION_RE = re.compile(
    r"gehalt\b|"
    r"\b(?:sans|sin|senza|ohne|without|no|zero|free|ei|bez|zonder|utan|uden|uten|nie|não|sem|"
    r"naturally|naturellement|naturalmente|von\s+natur|natural|naturligt|naturlig|"
    r"contains|contient|contiene|enthält|bevat|innehåller|"
    r"content|teneur|contenido|contenuto|traces?|tracce|trazas|spuren|stopy|kann|"
    r"may\s+contain|peut\s+contenir|puede\s+contener|può\s+contenere)\b",
    re.IGNORECASE,
)


def get_dropped_count() -> int:
    return _STATS["dropped_items"]


def reset_dropped_count() -> None:
    _STATS["dropped_items"] = 0


def _load_model() -> None:
    if _STATE["loaded"]:
        return
    _STATE["loaded"] = True

    model_path = MODEL_DIR / "model.onnx"
    tok_path = MODEL_DIR / "tokenizer.json"
    labels_path = MODEL_DIR / "labels.json"
    missing = [str(p) for p in (model_path, tok_path, labels_path) if not p.exists()]
    if missing:
        _STATE["reason"] = f"missing files: {', '.join(missing)}"
        return

    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        _STATE["reason"] = f"import error: {exc}"
        return

    try:
        tokenizer = Tokenizer.from_file(str(tok_path))
        pad_id = tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = 0
        tokenizer.enable_truncation(max_length=MAX_LENGTH)
        tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")

        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _STATE["reason"] = f"load error: {exc}"
        return

    _STATE["session"] = session
    _STATE["tokenizer"] = tokenizer
    _STATE["labels"] = labels
    _STATE["input_names"] = [inp.name for inp in session.get_inputs()]
    _STATE["reason"] = f"loaded from {MODEL_DIR}"


def tagger_status() -> tuple[bool, str]:
    _load_model()
    return _STATE["session"] is not None, _STATE["reason"]


def tagger_available() -> bool:
    return tagger_status()[0]


def _clean_item(text: str) -> str:
    s = _PCT_RE.sub(" ", text)
    s = s.replace("_", "").replace("*", "")
    s = re.sub(r"\s+", " ", s).strip(" \t\r\n.,;:-–—•/\\")
    return s


def split_ingredients(text: str) -> list[dict]:
    if not text:
        return []
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = html.unescape(cleaned)
    cleaned = _PCT_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []

    # Split top-level items on commas, semicolons, colons, and sentence periods outside brackets.
    top_chunks: list[str] = []
    buf: list[str] = []
    depth = 0
    n = len(cleaned)
    for i, ch in enumerate(cleaned):
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and (
            ch in ",;:"
            or (ch == "." and not (i > 0 and i + 1 < n and cleaned[i - 1].isdigit() and cleaned[i + 1].isdigit()))
        ):
            top_chunks.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf:
        top_chunks.append("".join(buf))

    items: list[dict] = []
    pos = 0
    for chunk in top_chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        pos += 1
        parts = []
        for seg in _BRACKET_SPLIT_RE.split(chunk):
            parts.extend(_SUB_SPLIT_RE.split(seg))

        for part in parts:
            item_text = _clean_item(part)
            if len(item_text) < 2:
                continue
            if len(item_text.split()) > 8 or _CLAIM_OR_NEGATION_RE.search(item_text):
                _STATS["dropped_items"] += 1
                continue
            items.append({"text": item_text, "position": pos})

    return items


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def classify_items(items: list[dict] | list[str], batch_size: int = 256) -> list[dict]:
    if not items:
        return []

    norm = [
        {"text": it, "position": i + 1} if isinstance(it, str) else it
        for i, it in enumerate(items)
    ]

    _load_model()
    session = _STATE["session"]
    if session is None:
        return [
            {
                "text": it["text"],
                "position": it["position"],
                "label": keyword_classify(it["text"]),
                "confidence": 1.0,
                "source": "keywords",
            }
            for it in norm
        ]

    tokenizer = _STATE["tokenizer"]
    labels = _STATE["labels"]
    input_names = _STATE["input_names"]

    results: list[dict] = []
    for start in range(0, len(norm), batch_size):
        chunk = norm[start : start + batch_size]
        texts = [it["text"] for it in chunk]
        encs = tokenizer.encode_batch(texts)

        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        feed = {}
        if "input_ids" in input_names:
            feed["input_ids"] = input_ids
        if "attention_mask" in input_names:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        logits = session.run(None, feed)[0]
        probs = _softmax(logits)
        pred_ids = np.argmax(probs, axis=-1)

        for it, pid, prob_row in zip(chunk, pred_ids, probs):
            results.append({
                "text": it["text"],
                "position": it["position"],
                "label": labels[int(pid)],
                "confidence": round(float(prob_row[int(pid)]), 4),
                "source": "tagger",
            })
    return results
