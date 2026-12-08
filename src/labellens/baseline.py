import re
from .sugar_terms import (
    COLOURING_TERMS,
    FLAG_KEYWORDS,
    JUICE_CONCENTRATE_KEYWORDS,
    NEVER_KEYWORDS,
    NOTE_KEYWORDS,
)

SWEETENER_KEYWORDS = [
    "sucralose", "aspartame", "aspartam", "acesulfame", "acésulfame", "acesulfam",
    "saccharin", "saccharine", "sacarina", "saccarina", "cyclamate", "cyclamat",
    "ciclamato", "stevia", "stévia", "steviol", "stéviol", "sorbitol", "sorbit",
    "maltitol", "maltit", "xylitol", "xylit", "erythritol", "érythritol", "erythrit",
    "eritritol", "eritritolo", "isomalt", "lactitol", "lactit", "mannitol", "mannit",
    "polyols", "polyol", "sweetener", "édulcorant", "süßungsmittel", "edulcorante",
    "edulcoranti", "e950", "e951", "e952", "e954", "e955", "e960", "e965", "e967", "e968",
]

WHOLEGRAIN_EXACT = [
    "wholemeal", "wholegrain", "whole-grain", "whole grain", "whole wheat", "wholewheat",
    "whole oat", "whole oats", "whole rye", "whole spelt", "whole barley", "whole rice",
    "whole corn", "whole buckwheat", "atta", "vollkorn", "vollkornmehl", "volkoren",
    "farine complète", "farine complete", "farine intégrale", "farine integrale",
    "blé complet", "ble complet", "seigle complet", "avoine complète", "épeautre complet",
    "harina integral", "trigo integral", "grano integral", "avena integral",
    "farina integrale", "grano integrale", "frumento integrale",
]

WHOLE_MODIFIERS = ("whole", "complet", "complète", "complete", "intégral", "intégrale", "integral", "integrale")
GRAIN_WORDS = (
    "grain", "flour", "wheat", "oat", "oats", "rye", "spelt", "barley", "rice", "corn",
    "maize", "cereal", "cereals", "buckwheat", "farine", "blé", "ble", "avoine", "seigle",
    "mehl", "weizen", "roggen", "dinkel", "hafer", "harina", "trigo", "avena", "farina", "grano",
)

REFINED_FLOUR_KEYWORDS = [
    "flour", "maida", "farine", "mehl", "harina", "farina", "bloem", "mąka", "mjöl",
]

CONCENTRATE_WORDS = ("concentrate", "concentrated", "concentré", "concentre", "konzentrat", "concentrado", "concentrato")
JUICE_WORDS = ("juice", "jus", "saft", "zumo", "jugo", "succo")
NEVER_JUICE_WORDS = COLOURING_TERMS + ("lemon", "lime", "citron", "zitrone", "limón", "limon", "limone", "karotte", "möhre", "carotte", "rote bete", "betterave")


def _compile_word_re(words: list[str]) -> re.Pattern[str]:
    ordered = sorted(set(words), key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in ordered) + r")\b")


_NEVER_RE = _compile_word_re(NEVER_KEYWORDS)
_NOTE_RE = _compile_word_re(NOTE_KEYWORDS)
_FLAG_RE = _compile_word_re(FLAG_KEYWORDS)
_JUICE_CONC_RE = _compile_word_re(JUICE_CONCENTRATE_KEYWORDS)
_SWEETENER_RE = _compile_word_re(SWEETENER_KEYWORDS)
_WHOLEGRAIN_RE = _compile_word_re(WHOLEGRAIN_EXACT)
_WHOLE_MOD_RE = _compile_word_re(list(WHOLE_MODIFIERS))
_GRAIN_WORD_RE = _compile_word_re(list(GRAIN_WORDS))
_REFINED_FLOUR_RE = _compile_word_re(REFINED_FLOUR_KEYWORDS)
# German compound suffixes/stems (e.g. Rohrzucker, Glukosesirup, Weizenvollkornmehl, Weizenmehl).
_DE_SUGAR_COMPOUND_RE = re.compile(r"(?:zucker|sirup)\b")
_DE_WHOLE_COMPOUND_RE = re.compile(r"vollkorn|volkoren")
_DE_FLOUR_COMPOUND_RE = re.compile(r"mehl\b")


def keyword_classify(text: str) -> str:
    if not text:
        return "other"
    low = text.lower().strip()
    cleaned = _NEVER_RE.sub(" ", low)

    if _NOTE_RE.search(cleaned):
        return "debatable_sugar"
    if _FLAG_RE.search(cleaned) or _DE_SUGAR_COMPOUND_RE.search(cleaned):
        return "added_sugar"

    has_never_juice = any(w in low for w in NEVER_JUICE_WORDS)
    if not has_never_juice and (
        _JUICE_CONC_RE.search(cleaned)
        or (any(c in cleaned for c in CONCENTRATE_WORDS) and any(j in cleaned for j in JUICE_WORDS))
    ):
        return "juice_concentrate"

    if _SWEETENER_RE.search(cleaned):
        return "sweetener"

    if (
        _WHOLEGRAIN_RE.search(cleaned)
        or _DE_WHOLE_COMPOUND_RE.search(cleaned)
        or (_WHOLE_MOD_RE.search(cleaned) and _GRAIN_WORD_RE.search(cleaned))
    ):
        return "whole_grain"

    if _REFINED_FLOUR_RE.search(cleaned) or _DE_FLOUR_COMPOUND_RE.search(cleaned):
        return "refined_flour"

    return "other"
