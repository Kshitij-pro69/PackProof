import re
import unicodedata
from rapidfuzz import fuzz

_NUM_RE = re.compile(r"<?\s*(\d+(?:[.,]\d+)?)")
_KCAL_RE = re.compile(r"<?\s*(\d+(?:[.,]\d+)?)\s*kcal\b", re.IGNORECASE)
_KJ_RE = re.compile(r"<?\s*(\d+(?:[.,]\d+)?)\s*kj\b", re.IGNORECASE)
_PER_100_RE = re.compile(r"\b100\s*(?:g|ml)\b")
_SERVING_NUM_RE = re.compile(r"\(?\s*(\d+(?:[.,]\d+)?)\s*(?:g|ml)\b")
_SERVING_LINE_RE = re.compile(
    r"(?:s?erving\s+size|per\s+serving|par\s+portion|pro\s+portion|por\s+porcion|\bportion\b)"
)
# Convert OCR O/o to 0 when next to a digit or directly before g, mg, kcal, kj, % or .
_OCR_ZERO_UNIT_RE = re.compile(r"(?<![a-z])o(?=\s*(?:mg|g|kcal|kj)\b|\s*%|\.)")
_OCR_ZERO_AFTER_DIGIT_RE = re.compile(r"(?<=\d)o(?=$|[^a-z]|(?:mg|g|kcal|kj)\b)")
_OCR_ZERO_BEFORE_DIGIT_RE = re.compile(r"(?<![a-z])o(?=\d)")

_SAT_OR_TRANS_RE = re.compile(
    r"saturat|satures?|gesattigt|saturadas?|saturi|verzadigd|\btrans\b|from\s+fat"
)
_ENERGY_LABEL_RE = re.compile(
    r"\b(?:energy|energie|brennwert|valor\s+energetico|energia|valore\s+energetico|calories)\b"
)
_SODIUM_RE = re.compile(r"\b(?:sodium|natrium|sodio)\b")

_NUTRIENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "sugars",
        re.compile(
            r"(?:of\s+which\s+sugars?|dont\s+sucres?|davon\s+zucker|"
            r"de\s+los\s+cuales\s+azucares|di\s+cui\s+zuccheri|waarvan\s+suikers?|"
            r"\bsugars?\b|\bsucres?\b|\bzucker\b|\bazucares?\b|\bzuccheri\b|\bsuikers?\b)"
        ),
    ),
    (
        "fat",
        re.compile(
            r"(?:total\s+fat|matieres?\s+grasses?|\blipides?\b|\bfett\b|"
            r"\bgrasas?\b|\bgrassi\b|\bvetten\b|\bvet\b|\bfat\b)"
        ),
    ),
    (
        "carbohydrates",
        re.compile(
            r"(?:total\s+carbohydrates?|\bcarbohydrates?\b|\bcarbs?\b|\bglucides?\b|"
            r"\bkohlenhydrate\b|hidratos\s+de\s+carbono|\bcarbohidratos?\b|"
            r"\bcarboidrati\b|\bkoolhydraten\b)"
        ),
    ),
    (
        "proteins",
        re.compile(
            r"(?:\bproteins?\b|\bproteines?\b|\beiwei[sß]+\b|\bproteinas?\b|\bproteine\b|\beiwitten\b)"
        ),
    ),
    (
        "fiber",
        re.compile(
            r"(?:dietary\s+fib(?:re|er)|fibres?\s+alimentaires?|\bfibres?\b|\bfibers?\b|"
            r"\bballaststoffe?\b|fibra\s+alimentaria|\bfibra\b|\bvoedingsvezels?\b|\bvezels?\b)"
        ),
    ),
    (
        "salt",
        re.compile(r"(?:\bsalt\b|\bsel\b|\bsalz\b|\bsal\b|\bsale\b|\bzout\b)"),
    ),
]

# Fuzzy fallback labels (checked via rapidfuzz partial_ratio >= 85 on text before the number).
_FUZZY_LABELS: list[tuple[str, list[str]]] = [
    ("energy_kcal", ["calories", "energy", "energie", "brennwert", "energia"]),
    ("sugars", ["sugars", "sucres", "zucker", "azucares", "zuccheri", "suikers"]),
    ("fat", ["total fat", "matieres grasses", "lipides", "grasas", "grassi", "vetten"]),
    ("carbohydrates", ["total carbohydrate", "carbohydrates", "glucides", "kohlenhydrate", "carbohidratos", "carboidrati", "koolhydraten"]),
    ("proteins", ["protein", "proteins", "proteines", "eiweiss", "proteinas", "proteine", "eiwitten"]),
    ("fiber", ["dietary fiber", "dietary fibre", "fibres alimentaires", "ballaststoffe", "fibra alimentaria", "voedingsvezels"]),
    ("sodium", ["sodium", "natrium", "sodio"]),
    ("salt", ["salt", "salz", "sale", "zout"]),
]


def _norm(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    for _ in range(2):
        plain = _OCR_ZERO_UNIT_RE.sub("0", plain)
        plain = _OCR_ZERO_AFTER_DIGIT_RE.sub("0", plain)
        plain = _OCR_ZERO_BEFORE_DIGIT_RE.sub("0", plain)
    return plain


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "."))


def _fuzzy_match(prefix: str, target: str) -> bool:
    if len(prefix) < 4:
        return False
    # Require prefix length to be reasonably close to target so long unrelated lines don't match short labels.
    if len(prefix) < len(target) - 2 or len(prefix) > len(target) + 5:
        return False
    if fuzz.partial_ratio(prefix, target) >= 85:
        return True
    # Also allow l<->i OCR confusion (e.g. "sodlum" <-> "sodium").
    return fuzz.partial_ratio(prefix.replace("l", "i"), target.replace("l", "i")) >= 85


def _detect_serving_g(lines: list[str]) -> float | None:
    for line in lines:
        if _SERVING_LINE_RE.search(line) or _fuzzy_match(line[:20].strip(), "serving size"):
            m = _SERVING_NUM_RE.search(line)
            if m:
                val = _to_float(m.group(1))
                if val > 0:
                    return val
    return None


def _extract_after_match(line: str, match: re.Match[str], next_line: str = "") -> float | None:
    tail = line[match.end() :]
    m = _NUM_RE.search(tail)
    if m:
        return _to_float(m.group(1))
    if next_line:
        m2 = _NUM_RE.match(next_line.strip())
        if m2:
            return _to_float(m2.group(1))
    return None


def parse_nutrition(text: str) -> dict:
    values: dict[str, float | None] = {
        "energy_kcal": None,
        "fat": None,
        "carbohydrates": None,
        "sugars": None,
        "proteins": None,
        "fiber": None,
        "salt": None,
    }
    if not text:
        return {"values": values, "basis": "per_100g", "serving_g": None}

    lines = [_norm(ln).strip() for ln in text.splitlines() if ln.strip()]
    joined = "\n".join(lines)
    has_per_100 = bool(_PER_100_RE.search(joined))
    serving_g = _detect_serving_g(lines)

    # 1. Energy: explicit kcal, or "calories <num>", else kJ / 4.184.
    kj_fallback: float | None = None
    for idx, line in enumerate(lines):
        nxt = lines[idx + 1] if idx + 1 < len(lines) else ""
        has_energy_lbl = bool(_ENERGY_LABEL_RE.search(line))
        m_kcal = _KCAL_RE.search(line)
        if m_kcal and (has_energy_lbl or values["energy_kcal"] is None):
            values["energy_kcal"] = _to_float(m_kcal.group(1))
            if has_energy_lbl:
                break
        if has_energy_lbl and values["energy_kcal"] is None:
            m_kcal_nxt = _KCAL_RE.search(nxt)
            if m_kcal_nxt:
                values["energy_kcal"] = _to_float(m_kcal_nxt.group(1))
                break
        m_cal = re.search(r"\bcalories\b", line)
        if m_cal and values["energy_kcal"] is None and not re.search(r"calories\s+from\s+fat", line[: m_cal.end() + 10]):
            val = _extract_after_match(line, m_cal, nxt)
            if val is not None:
                values["energy_kcal"] = val
                break
        m_kj = _KJ_RE.search(line)
        if m_kj and kj_fallback is None:
            kj_fallback = _to_float(m_kj.group(1))
        elif has_energy_lbl and kj_fallback is None:
            m_kj_nxt = _KJ_RE.search(nxt)
            if m_kj_nxt:
                kj_fallback = _to_float(m_kj_nxt.group(1))

    # 2. Exact regex pass for standard multilingual labels.
    sodium_salt_fallback: float | None = None
    for idx, line in enumerate(lines):
        nxt = lines[idx + 1] if idx + 1 < len(lines) else ""
        for key, pat in _NUTRIENT_PATTERNS:
            if values[key] is not None:
                continue
            if key == "fat" and _SAT_OR_TRANS_RE.search(line) and not re.search(
                r"^(?:total\s+)?(?:fat|matieres?\s+grasses?|lipides?|fett|grasas?|grassi|vetten|vet)\b",
                line,
            ):
                continue
            m = pat.search(line)
            if not m:
                continue
            val = _extract_after_match(line, m, nxt)
            if val is not None:
                values[key] = val

        if values["salt"] is None and sodium_salt_fallback is None:
            msod = _SODIUM_RE.search(line)
            if msod:
                val = _extract_after_match(line, msod, nxt)
                if val is not None:
                    tail = line[msod.end() :]
                    sodium_salt_fallback = round(val * 2.5 / 1000.0, 3) if "mg" in tail else round(val * 2.5, 3)

    # 3. Fuzzy fallback (rapidfuzz partial_ratio >= 85) on text before the first number.
    for line in lines:
        m_num = _NUM_RE.search(line)
        if not m_num:
            continue
        prefix = re.sub(r"[^a-z\s]", " ", line[: m_num.start()]).strip()
        prefix = re.sub(r"\s+", " ", prefix)
        if not prefix:
            continue
        val = _to_float(m_num.group(1))
        tail_after = line[m_num.end() : m_num.end() + 6]

        for key, candidates in _FUZZY_LABELS:
            if key == "sodium":
                if values["salt"] is not None or sodium_salt_fallback is not None:
                    continue
            elif values[key] is not None:
                continue

            if key == "fat" and _SAT_OR_TRANS_RE.search(prefix):
                continue
            if key == "energy_kcal" and (_SAT_OR_TRANS_RE.search(prefix) or "kj" in tail_after):
                continue

            if any(_fuzzy_match(prefix, cand) for cand in candidates):
                if key == "sodium":
                    sodium_salt_fallback = round(val * 2.5 / 1000.0, 3) if "mg" in tail_after else round(val * 2.5, 3)
                else:
                    values[key] = val
                break

    if values["energy_kcal"] is None and kj_fallback is not None:
        values["energy_kcal"] = round(kj_fallback / 4.184, 1)
    if values["salt"] is None and sodium_salt_fallback is not None:
        values["salt"] = sodium_salt_fallback

    basis = "per_100g"
    if not has_per_100 and serving_g is not None and serving_g > 0:
        factor = 100.0 / serving_g
        values = {
            k: (round(v * factor, 2) if v is not None else None)
            for k, v in values.items()
        }
        basis = "converted_from_serving"

    return {"values": values, "basis": basis, "serving_g": serving_g}
