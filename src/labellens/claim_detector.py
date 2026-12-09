import re
import unicodedata


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    no_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", no_accents.lower()).strip()


def _compile(phrases: list[str]) -> re.Pattern[str]:
    ordered = sorted(set(phrases), key=len, reverse=True)
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in ordered) + r")(?![a-z0-9])")


_NO_ADDED_SUGAR_RE = _compile([
    "no added sugar", "no added sugars", "without added sugar", "without added sugars",
    "zero added sugar", "zero added sugars", "0% added sugar", "0% added sugars",
    "sans sucres ajoutes", "sans sucre ajoute",
    "ohne zuckerzusatz", "ohne zugesetzten zucker", "kein zuckerzusatz",
    "sin azucares anadidos", "sin azucar anadido",
    "senza zuccheri aggiunti", "senza zucchero aggiunto",
    "zonder toegevoegde suikers", "zonder toegevoegde suiker",
    "sem acucares adicionados", "sem acucar adicionado",
])

_SUGAR_FREE_RE = _compile([
    "sugar free", "sugar-free", "sugarfree", "zero sugar", "zero sugars",
    "0% sugar", "0% sugars", "0g sugar", "no sugar", "no sugars",
    "sans sucres", "sans sucre",
    "zuckerfrei", "ohne zucker", "0% zucker",
    "sin azucares", "sin azucar", "cero azucar", "0% azucar",
    "senza zuccheri", "senza zucchero", "0% zuccheri",
    "suikervrij", "zonder suiker", "zonder suikers",
    "sem acucar", "sem acucares",
])

_REDUCED_SUGAR_RE = _compile([
    "reduced sugar", "reduced sugars", "less sugar", "less sugars",
    "moins de sucre", "moins de sucres", "allege en sucre", "allege en sucres",
    "zuckerreduziert", "weniger zucker",
    "reducido en azucares", "reducido en azucar", "menos azucar", "menos azucares",
    "ridotto contenuto di zuccheri", "meno zuccheri", "meno zucchero",
    "minder suiker", "minder suikers", "verlaagd suikergehalte",
    "menos acucar", "menos acucares",
])

_LOW_SUGAR_RE = _compile([
    "low sugar", "low-sugar", "low in sugar", "low in sugars",
    "peu de sucre", "peu de sucres", "pauvre en sucres", "faible teneur en sucres",
    "zuckerarm", "wenig zucker",
    "bajo en azucares", "bajo en azucar", "bajo contenido en azucares",
    "basso contenuto di zuccheri", "a basso contenuto di zuccheri", "povero di zuccheri",
    "laag in suikers", "weinig suiker", "suikerarm",
    "baixo teor de acucares", "baixo em acucar",
])

_REDUCED_FAT_RE = _compile([
    "reduced fat", "reduced-fat", "less fat",
    "allege en matieres grasses", "allege en matiere grasse", "moins de matieres grasses",
    "fettreduziert", "weniger fett",
    "reducido en grasas", "reducido en grasa", "menos grasa", "menos grasas",
    "ridotto contenuto di grassi", "meno grassi",
    "minder vet", "verlaagd vetgehalte",
    "menos gordura",
])

_LOW_FAT_RE = _compile([
    "low fat", "low-fat", "low in fat",
    "pauvre en matieres grasses", "faible teneur en matieres grasses", "peu de matieres grasses",
    "fettarm", "wenig fett",
    "bajo en grasas", "bajo en grasa", "bajo contenido en grasas",
    "basso contenuto di grassi", "a basso contenuto di grassi",
    "vetarm", "laag in vet", "weinig vet",
    "baixo teor de gordura", "baixo em gordura",
])

_FAT_FREE_RE = _compile([
    "fat free", "fat-free", "fatfree", "0% fat", "zero fat", "no fat",
    "sans matieres grasses", "sans matiere grasse", "0% matieres grasses", "0% mg", "0% m.g",
    "fettfrei", "ohne fett", "0% fett",
    "sin grasas", "sin grasa", "0% grasa", "0% grasas",
    "senza grassi", "0% grassi",
    "vetvrij", "0% vet", "zonder vet",
    "sem gordura", "0% gordura",
])

_HIGH_PROTEIN_RE = _compile([
    "high protein", "high-protein", "high in protein", "high in proteins", "rich in protein",
    "riche en proteines", "riche en proteine", "hyperproteine", "haute teneur en proteines",
    "proteinreich", "viel protein", "hoher proteingehalt", "reich an protein", "reich an eiweiss",
    "alto en proteinas", "alto contenido en proteinas", "rico en proteinas",
    "ricco di proteine", "alto contenuto di proteine", "ad alto contenuto di proteine",
    "rijk aan eiwitten", "hoog in eiwitten", "eiwitrijk",
    "alto teor de proteina", "rico em proteinas",
])

_SOURCE_OF_PROTEIN_RE = _compile([
    "source of protein", "source of proteins", "protein source",
    "source de proteines", "source de proteine",
    "proteinquelle", "eiweissquelle",
    "fuente de proteinas", "fuente de proteina",
    "fonte di proteine", "fonte di proteina",
    "bron van eiwitten", "bron van eiwit",
    "fonte de proteina", "fonte de proteinas",
])

_WHOLEGRAIN_RE = _compile([
    "wholegrain", "whole grain", "whole-grain", "wholemeal", "whole wheat", "wholewheat",
    "multigrain", "multi-grain", "multi grain", "atta", "100% whole",
    "ble complet", "cereales completes", "farine complete", "grain entier", "grains entiers",
    "vollkorn", "mehrkorn",
    "grano integral", "trigo integral", "harina integral", "cereales integrales", "multicereales",
    "farina integrale", "grano integrale", "cereali integrali", "integrale",
    "volkoren", "meergranen",
])


def detect_claims_from_text(text: str) -> list[str]:
    norm = _normalize(text)
    if not norm:
        return []

    claims: list[str] = []

    # Strip matched "no added sugar" spans before checking "sugar free" so phrases like
    # "sans sucres ajoutes" or "no added sugar" do not also trigger sugar_free.
    rem = norm
    if _NO_ADDED_SUGAR_RE.search(rem):
        claims.append("no_added_sugar")
        rem = _NO_ADDED_SUGAR_RE.sub(" ", rem)

    if _SUGAR_FREE_RE.search(rem):
        claims.append("sugar_free")

    has_reduced_sugar = bool(_REDUCED_SUGAR_RE.search(rem))
    if has_reduced_sugar:
        claims.append("reduced_sugar")
    elif _LOW_SUGAR_RE.search(rem):
        claims.append("low_sugar")

    if _FAT_FREE_RE.search(rem):
        claims.append("fat_free")

    has_reduced_fat = bool(_REDUCED_FAT_RE.search(rem))
    if has_reduced_fat:
        claims.append("reduced_fat")
    elif _LOW_FAT_RE.search(rem):
        claims.append("low_fat")

    if _HIGH_PROTEIN_RE.search(rem):
        claims.append("high_protein")
    if _SOURCE_OF_PROTEIN_RE.search(rem):
        claims.append("source_of_protein")
    if _WHOLEGRAIN_RE.search(rem):
        claims.append("wholegrain")

    return claims
