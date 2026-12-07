import re

CLAIM_TAGS = {
    "no_added_sugar": ["en:no-added-sugar"],
    "sugar_free": ["en:no-sugar"],
    "low_sugar": ["en:low-sugar"],
    "low_fat": ["en:low-fat"],
    "fat_free": ["en:no-fat"],
    "high_protein": ["en:high-proteins"],
    "source_of_protein": ["en:source-of-proteins"],
    "wholegrain": ["en:whole-grain", "en:100-whole-grain"],
}

REDUCED_SUGAR_RE = re.compile(r"reduced-sugar|[0-9]+-less-sugar")
REDUCED_FAT_RE = re.compile(r"reduced-fat|[0-9]+-less-fat")


def detect_claims(labels_tags: list[str] | None) -> dict[str, list[str]]:
    tags = labels_tags or []
    tag_set = set(tags)

    comp_sugar = any(REDUCED_SUGAR_RE.search(t) for t in tags)
    comp_fat = any(REDUCED_FAT_RE.search(t) for t in tags)

    claims = []
    for claim, target_tags in CLAIM_TAGS.items():
        if claim == "low_sugar" and comp_sugar:
            continue
        if claim == "low_fat" and comp_fat:
            continue
        if any(t in tag_set for t in target_tags):
            claims.append(claim)

    comparative = []
    if comp_sugar:
        comparative.append("reduced_sugar")
    if comp_fat:
        comparative.append("reduced_fat")

    return {"claims": claims, "comparative": comparative}
