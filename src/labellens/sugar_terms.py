FLAG_TAGS = {
    "en:sugar", "en:added-sugar", "en:cane-sugar", "en:brown-sugar",
    "en:glucose", "en:glucose-syrup", "en:fructose", "en:glucose-fructose-syrup",
    "en:invert-sugar", "en:dextrose", "en:sucrose", "en:syrup", "en:rice-syrup",
    "en:corn-syrup", "en:honey", "en:molasses", "en:jaggery", "en:agave-syrup",
    "en:caramelised-sugar",
}

NOTE_TAGS = {
    "en:maltodextrin", "en:oligofructose", "en:isomalto-oligosaccharide",
}

NEVER_TAGS = {
    "en:lemon-juice", "en:lime-juice", "en:concentrated-lemon-juice",
    "en:lemon-juice-from-concentrate", "en:black-carrot-juice",
    "en:beetroot-juice", "en:carrot-juice", "en:contains-naturally-occurring-sugars",
}

COLOURING_TERMS = (
    "carrot", "beetroot", "beet", "radish",
    "sweet-potato", "purple-potato", "spirulina",
)

FLAG_KEYWORDS = [
    "sugar", "cane sugar", "brown sugar", "invert sugar", "caramelised sugar", "caramelized sugar",
    "glucose", "glucose syrup", "fructose", "glucose fructose syrup", "dextrose", "sucrose",
    "syrup", "rice syrup", "corn syrup", "honey", "molasses", "jaggery", "agave syrup", "agave",
    "sucre", "sirop de glucose", "sirop", "miel", "mélasse",
    "zucker", "glukosesirup", "sirup", "honig", "melasse",
    "azúcar", "azucar", "jarabe de glucosa", "jarabe", "melaza",
    "zucchero", "sciroppo di glucosio", "sciroppo", "miele", "melassa",
    "gur", "shakkar", "shahad",
]

JUICE_CONCENTRATE_KEYWORDS = [
    "juice concentrate", "concentrated juice", "juice from concentrate",
    "jus concentré", "fruchtsaftkonzentrat", "zumo concentrado", "succo concentrato",
]

NOTE_KEYWORDS = [
    "maltodextrin", "maltodextrine", "oligofructose",
    "isomalto-oligosaccharide", "isomaltooligosaccharide",
]

NEVER_KEYWORDS = [
    "lemon juice", "lime juice", "concentrated lemon juice",
    "lemon juice from concentrate", "black carrot juice", "beetroot juice", "carrot juice",
]


def is_never_tag(tag: str) -> bool:
    return tag in NEVER_TAGS or any(term in tag for term in COLOURING_TERMS)


def is_juice_concentrate_tag(tag: str) -> bool:
    return ("concentrate" in tag or tag.startswith("en:concentrated-")) and "juice" in tag
