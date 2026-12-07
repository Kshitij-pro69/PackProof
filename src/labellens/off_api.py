import requests
from .region import detect_region

API_URL = "https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
HEADERS = {"User-Agent": "PackProof/0.1 (github.com/Kshitij-pro69/PackProof)"}


def fetch_product(barcode: str) -> tuple[dict | None, str | None]:
    code = (barcode or "").strip()
    if not code:
        return None, "Please enter a barcode."
    try:
        resp = requests.get(API_URL.format(barcode=code), headers=HEADERS, timeout=10)
        if resp.status_code == 404:
            return None, f"Product `{code}` was not found."
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        return None, f"Network error while contacting Open Food Facts: {exc}"
    except ValueError:
        return None, "Received an invalid response from Open Food Facts."

    if data.get("status") == 0 or not data.get("product"):
        return None, f"Product `{code}` was not found."
    return data, None


def to_product_dict(api_json: dict) -> dict:
    product = api_json.get("product") or api_json
    lang = product.get("lang") or ""
    ingredients_text = (
        product.get(f"ingredients_text_{lang}") if lang else None
    ) or product.get("ingredients_text") or ""
    categories = product.get("categories_tags") or []
    nutr = product.get("nutriments") or {}

    return {
        "labels_tags": product.get("labels_tags") or [],
        "ingredients_tags": product.get("ingredients_tags") or [],
        "ingredients_text": ingredients_text,
        "categories_tags": categories,
        "is_beverage": "en:beverages" in categories,
        "region": detect_region(product.get("countries_tags")),
        "sugars": nutr.get("sugars_100g"),
        "fat": nutr.get("fat_100g"),
        "proteins": nutr.get("proteins_100g"),
        "carbohydrates": nutr.get("carbohydrates_100g"),
        "energy_kcal": nutr.get("energy-kcal_100g"),
        "polyols": nutr.get("polyols_100g"),
        "fiber": nutr.get("fiber_100g"),
    }
