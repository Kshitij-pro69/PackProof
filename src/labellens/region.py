EU_COUNTRIES = {
    "en:austria", "en:belgium", "en:bulgaria", "en:croatia", "en:cyprus",
    "en:czech-republic", "en:czechia", "en:denmark", "en:estonia", "en:finland",
    "en:france", "en:germany", "en:greece", "en:hungary", "en:ireland", "en:italy",
    "en:latvia", "en:lithuania", "en:luxembourg", "en:malta", "en:netherlands",
    "en:poland", "en:portugal", "en:romania", "en:slovakia", "en:slovenia",
    "en:spain", "en:sweden", "en:united-kingdom", "en:switzerland", "en:norway",
}


def detect_region(countries_tags: list[str] | None) -> str:
    tags = set(countries_tags or [])
    if "en:united-states" in tags or "en:canada" in tags:
        return "us"
    if "en:india" in tags:
        return "in"
    if tags & EU_COUNTRIES:
        return "eu"
    return "other"
