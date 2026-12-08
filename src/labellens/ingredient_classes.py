import re

CLASSES = [
    "added_sugar",
    "juice_concentrate",
    "debatable_sugar",
    "sweetener",
    "refined_flour",
    "whole_grain",
    "other",
]

_OTHER_EXCLUSIONS = (
    "sweet-potato", "sweet-whey", "sweetcorn",
    "semi-sweet", "saccharina", "flour-treatment",
)
# Token-initial "rose" excludes rosemary/rose-hip/roselle without matching dextrose or sucrose.
_ROSE_RE = re.compile(r"(?:^|[-:])rose")
_WHOLE_NON_GRAIN_RE = re.compile(r"whole-(?:.*-)?(?:milk|egg|protein)")

_SWEETENER_SUBSTRINGS = (
    "sweetener", "sucralose", "aspartame", "acesulfame", "saccharin",
    "cyclamate", "stevia", "steviol", "sorbitol", "maltitol", "xylitol",
    "erythritol", "lactitol", "mannitol", "polyol", "neotame", "advantame",
)
# Token-bound isomalt so isomalto-oligosaccharide and isomaltose fall through to their own classes.
_ISOMALT_RE = re.compile(r"(?:^|[-:])isomalt(?:$|[-:])")
_SWEETENER_E_RE = re.compile(r"(?:^|[-:])e(?:420|421|95[0-9]|96[0-9])(?:i{1,2}|[a-z])?(?:$|[-:])")

_DEBATABLE_SUGAR_TERMS = (
    "maltodextrin", "oligofructose", "isomalto-oligosaccharide", "malt-extract",
)

_JUICE_CONC_EXCL = (
    "lemon", "lime", "carrot", "beet", "radish",
    "celery", "tomato", "sweet-potato", "spirulina", "mushroom",
)

_ADDED_SUGAR_TERMS = (
    "sugar", "syrup", "dextrose", "glucose", "fructose", "sucrose",
    "honey", "molasses", "jaggery", "treacle", "caramel", "lactose",
    "maltose", "invert", "sweetened-condensed", "trehalose",
)

_WHOLE_MARKERS = ("whole", "wholemeal", "wholegrain", "integral")
_GRAIN_WORD_RE = re.compile(
    r"(?:^|[-:])(?:wheat|oats?|rye|spelt|barley|rice|corn|maize|grains?|"
    r"cereals?|durum|buckwheat|millet|sorghum|flours?)(?:$|[-:])"
)

_NON_REFINED_FLOUR_RE = re.compile(
    r"(?:^|[-:])(?:carob|soya?|chickpeas?|peas?|beans?|lentils?|peanuts?|"
    r"almonds?|coconuts?|potato(?:es)?|tapioca|cassava|chestnuts?|bananas?|"
    r"oats?|buckwheat)(?:$|[-:])"
)
_REFINED_CEREAL_RE = re.compile(
    r"(?:^|[-:])(?:wheat|durum|spelt|rye|barley|corn|maize|rice)(?:$|[-:])|type-"
)


def id_to_class(tag_id: str) -> str:
    if not tag_id:
        return "other"
    tag = tag_id.strip().lower()

    # 1. Explicit "other" exclusions first.
    if (
        any(ex in tag for ex in _OTHER_EXCLUSIONS)
        or _ROSE_RE.search(tag)
        or _WHOLE_NON_GRAIN_RE.search(tag)
    ):
        return "other"

    # 2. Sweeteners (names + E420-E421, E950-E969).
    if (
        any(s in tag for s in _SWEETENER_SUBSTRINGS)
        or _ISOMALT_RE.search(tag)
        or _SWEETENER_E_RE.search(tag)
    ):
        return "sweetener"

    # 3. Debatable sugars.
    if any(t in tag for t in _DEBATABLE_SUGAR_TERMS):
        return "debatable_sugar"

    # 4. Juice concentrates (excluding citrus / vegetable / colouring juices).
    if "juice" in tag and "concentrat" in tag:
        if any(ex in tag for ex in _JUICE_CONC_EXCL):
            return "other"
        return "juice_concentrate"

    # 5. Added sugars.
    if any(t in tag for t in _ADDED_SUGAR_TERMS):
        return "added_sugar"

    # 6. Whole grain.
    if tag in ("en:atta", "en:graham-flour") or "brown-rice-flour" in tag:
        return "whole_grain"
    if any(m in tag for m in _WHOLE_MARKERS) and (
        "wholegrain" in tag or _GRAIN_WORD_RE.search(tag)
    ):
        return "whole_grain"

    # 7. Refined flours.
    if _NON_REFINED_FLOUR_RE.search(tag):
        return "other"
    if tag in ("en:flour", "en:maida"):
        return "refined_flour"
    if ("flour" in tag or "semolina" in tag) and _REFINED_CEREAL_RE.search(tag):
        return "refined_flour"

    return "other"
