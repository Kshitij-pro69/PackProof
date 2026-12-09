import io
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import gradio as gr
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.labellens.claim_detector import detect_claims_from_text
from src.labellens.nutrient_model import estimate_nutrients, map_coarse_category
from src.labellens.nutrition_parser import parse_nutrition
from src.labellens.ocr import extract_ingredients_section, ocr_text_with_status
from src.labellens.off_api import fetch_product, to_product_dict
from src.labellens.rules import check_product
from src.labellens.tagger import classify_items, split_ingredients, tagger_status

CLAIM_TO_TAG = {
    "no added sugar": "en:no-added-sugar",
    "no_added_sugar": "en:no-added-sugar",
    "sugar-free": "en:no-sugar",
    "sugar free": "en:no-sugar",
    "sugar_free": "en:no-sugar",
    "low sugar": "en:low-sugar",
    "low_sugar": "en:low-sugar",
    "low fat": "en:low-fat",
    "low_fat": "en:low-fat",
    "fat-free": "en:no-fat",
    "fat free": "en:no-fat",
    "fat_free": "en:no-fat",
    "high protein": "en:high-proteins",
    "high_protein": "en:high-proteins",
    "source of protein": "en:source-of-proteins",
    "source_of_protein": "en:source-of-proteins",
    "wholegrain": "en:whole-grain",
    "whole grain": "en:whole-grain",
    "whole_grain": "en:whole-grain",
    "reduced sugar": "en:reduced-sugar",
    "reduced_sugar": "en:reduced-sugar",
    "reduced fat": "en:reduced-fat",
    "reduced_fat": "en:reduced-fat",
}


class CheckRequest(BaseModel):
    claims: list[str] = Field(default_factory=list)
    ingredients_text: str = ""
    sugars: float | None = None
    fat: float | None = None
    proteins: float | None = None
    carbohydrates: float | None = None
    energy_kcal: float | None = None
    polyols: float | None = None
    fiber: float | None = None
    is_beverage: bool = False
    is_juice: bool = False
    product_type: str = "other"
    region: str = "other"


def _normalize_claim_tags(claims: list[str]) -> list[str]:
    tags: list[str] = []
    for c in claims:
        raw = (c or "").strip()
        if not raw:
            continue
        if raw.startswith("en:"):
            tags.append(raw)
        else:
            mapped = CLAIM_TO_TAG.get(raw.lower())
            if mapped:
                tags.append(mapped)
    return tags


async def _read_upload_array(upload: UploadFile | None) -> np.ndarray | None:
    if upload is None:
        return None
    raw = await upload.read()
    if not raw:
        return None
    return np.array(Image.open(io.BytesIO(raw)).convert("RGB"))


api = FastAPI(
    title="PackProof API",
    description="Check food nutrition and ingredient claims against EU rules.",
    version="0.1.0",
)


@api.get("/health")
def health() -> dict[str, Any]:
    avail, reason = tagger_status()
    return {"status": "ok", "tagger_available": avail, "tagger_reason": reason}


@api.get("/api/barcode/{code}")
def api_barcode(code: str) -> dict[str, Any]:
    data, err = fetch_product(code)
    if err:
        status = 404 if "not found" in err.lower() else 502
        raise HTTPException(status_code=status, detail=err)

    raw_prod = data["product"]
    pdict = to_product_dict(data)
    cat = map_coarse_category(pdict["categories_tags"])
    pdict["coarse_category"] = cat

    needs_est = any(pdict.get(k) is None for k in ("sugars", "fat", "proteins", "energy_kcal"))
    estimates = (
        estimate_nutrients(pdict["ingredients_text"], coarse_category=cat, is_beverage=pdict["is_beverage"])
        if needs_est and pdict["ingredients_text"]
        else {}
    )
    pdict["estimated_nutrients"] = estimates

    return {
        "code": code,
        "product_name": raw_prod.get("product_name") or raw_prod.get("product_name_en") or "Unknown product",
        "image_url": raw_prod.get("image_front_url") or raw_prod.get("image_url"),
        "region": pdict["region"],
        "coarse_category": cat,
        "nutrients": {
            "energy_kcal": pdict["energy_kcal"],
            "fat": pdict["fat"],
            "carbohydrates": pdict["carbohydrates"],
            "sugars": pdict["sugars"],
            "proteins": pdict["proteins"],
            "polyols": pdict["polyols"],
            "fiber": pdict["fiber"],
        },
        "estimates": estimates,
        "verdicts": check_product(pdict),
    }


@api.post("/api/check")
def api_check(req: CheckRequest) -> dict[str, Any]:
    categories: list[str] = []
    if req.is_beverage:
        categories.append("en:beverages")
    if req.is_juice:
        categories.append("en:fruit-juices")

    cat = req.product_type or "other"
    needs_est = any(v is None for v in (req.sugars, req.fat, req.proteins, req.energy_kcal))
    estimates = (
        estimate_nutrients(req.ingredients_text, coarse_category=cat, is_beverage=req.is_beverage)
        if needs_est and req.ingredients_text.strip()
        else {}
    )

    product = {
        "labels_tags": _normalize_claim_tags(req.claims),
        "ingredients_tags": [],
        "ingredients_text": req.ingredients_text,
        "categories_tags": categories,
        "coarse_category": cat,
        "is_beverage": req.is_beverage,
        "region": req.region,
        "sugars": req.sugars,
        "fat": req.fat,
        "proteins": req.proteins,
        "carbohydrates": req.carbohydrates,
        "energy_kcal": req.energy_kcal,
        "polyols": req.polyols,
        "fiber": req.fiber,
        "estimated_nutrients": estimates,
    }
    tagged = classify_items(split_ingredients(req.ingredients_text))
    return {
        "verdicts": check_product(product),
        "ingredients": tagged,
        "estimates": estimates,
    }


@api.post("/api/ocr")
async def api_ocr(
    front: UploadFile | None = File(default=None),
    ingredients: UploadFile | None = File(default=None),
    nutrition: UploadFile | None = File(default=None),
    lang: str = Form(default="en"),
) -> dict[str, Any]:
    ocr_lang = "latin" if lang == "latin" else "en"
    statuses: dict[str, str] = {}
    raw_text: dict[str, str] = {}

    claims: list[str] = []
    front_arr = await _read_upload_array(front)
    if front_arr is not None:
        txt, st = ocr_text_with_status(front_arr, lang=ocr_lang)
        statuses["front"] = st
        raw_text["front"] = txt
        if txt:
            claims = detect_claims_from_text(txt)

    ing_section = ""
    ing_arr = await _read_upload_array(ingredients)
    if ing_arr is not None:
        txt, st = ocr_text_with_status(ing_arr, lang=ocr_lang)
        statuses["ingredients"] = st
        raw_text["ingredients"] = txt
        if txt:
            ing_section = extract_ingredients_section(txt)

    parsed_nutr = parse_nutrition("")
    nutr_arr = await _read_upload_array(nutrition)
    if nutr_arr is not None:
        txt, st = ocr_text_with_status(nutr_arr, lang=ocr_lang)
        statuses["nutrition"] = st
        raw_text["nutrition"] = txt
        if txt:
            parsed_nutr = parse_nutrition(txt)

    return {
        "claims": claims,
        "ingredients_text": ing_section,
        "nutrition": parsed_nutr,
        "raw_text": raw_text,
        "statuses": statuses,
    }


from app.app import THEME, demo  # noqa: E402

app = gr.mount_gradio_app(api, demo, path="/", theme=THEME)
