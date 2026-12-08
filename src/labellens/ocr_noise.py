import random
import unicodedata

SINGLE_CONFUSIONS = {
    "l": ["1", "I"],
    "1": ["l", "I"],
    "I": ["l", "1"],
    "O": ["0"],
    "0": ["O"],
    "e": ["c"],
    "c": ["e"],
    "u": ["v"],
    "v": ["u"],
    "S": ["5"],
    "5": ["S"],
    "B": ["8"],
    "8": ["B"],
    "m": ["rn"],
    "d": ["cl"],
}

PAIR_CONFUSIONS = {
    "rn": "m",
    "cl": "d",
}


def _strip_accent(ch: str) -> str:
    decomposed = unicodedata.normalize("NFKD", ch)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    return stripped or ch


def add_ocr_noise(text: str, rate: float = 0.1, seed: int | None = None) -> str:
    if not text or rate <= 0:
        return text

    rng = random.Random(seed)
    out: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        pair = text[i : i + 2]

        if rng.random() >= rate:
            out.append(ch)
            i += 1
            continue

        # Multi-character confusions (rn->m, cl->d) when available.
        if pair in PAIR_CONFUSIONS and rng.random() < 0.5:
            out.append(PAIR_CONFUSIONS[pair])
            i += 2
            continue

        plain = _strip_accent(ch)
        ops = ["drop", "double", "space"]
        if ch in SINGLE_CONFUSIONS:
            ops.extend(["confuse", "confuse"])
        if plain != ch:
            ops.extend(["accent", "accent"])

        op = rng.choice(ops)
        if op == "confuse":
            out.append(rng.choice(SINGLE_CONFUSIONS[ch]))
        elif op == "accent":
            out.append(plain)
        elif op == "drop":
            pass
        elif op == "double":
            out.append(ch)
            out.append(ch)
        elif op == "space":
            if ch == " ":
                pass
            else:
                out.append(ch)
                out.append(" ")
        i += 1

    result = "".join(out)
    return result if result.strip() else text
