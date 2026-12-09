import html
import os
from pathlib import Path
import sys
import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens import check_product, fetch_product, to_product_dict
from src.labellens.barcode import read_barcode
from src.labellens.claim_detector import detect_claims_from_text
from src.labellens.nutrient_model import COARSE_CATEGORIES, estimate_nutrients, map_coarse_category
from src.labellens.nutrition_parser import parse_nutrition
from src.labellens.ocr import extract_ingredients_section, ocr_text_with_status
from src.labellens.tagger import classify_items, split_ingredients

THEME = gr.themes.Soft(primary_hue="teal", neutral_hue="slate")

NUTRIENT_ROWS = [
    ("Energy (kcal)", "energy-kcal_100g", "energy_kcal"),
    ("Fat (g)", "fat_100g", "fat"),
    ("Saturated fat (g)", "saturated-fat_100g", None),
    ("Carbohydrates (g)", "carbohydrates_100g", None),
    ("Sugars (g)", "sugars_100g", "sugars"),
    ("Proteins (g)", "proteins_100g", "proteins"),
    ("Salt (g)", "salt_100g", None),
]
CLAIM_LABELS = {
    "no_added_sugar": "No added sugar",
    "sugar_free": "Sugar-free",
    "low_sugar": "Low sugar",
    "low_fat": "Low fat",
    "fat_free": "Fat-free",
    "high_protein": "High protein",
    "source_of_protein": "Source of protein",
    "wholegrain": "Wholegrain",
    "reduced_sugar": "Reduced sugar",
    "reduced_fat": "Reduced fat",
}
PASTE_CLAIM_TAGS = {
    "No added sugar": "en:no-added-sugar",
    "Sugar-free": "en:no-sugar",
    "Low sugar": "en:low-sugar",
    "Low fat": "en:low-fat",
    "Fat-free": "en:no-fat",
    "High protein": "en:high-proteins",
    "Source of protein": "en:source-of-proteins",
    "Wholegrain": "en:whole-grain",
    "Reduced sugar": "en:reduced-sugar",
    "Reduced fat": "en:reduced-fat",
}
VERDICT_LABELS = {
    "matches": "Matches the rule",
    "does_not_match": "Doesn't match the rule",
    "worth_knowing": "Worth knowing",
    "cannot_check": "Can't check: missing data",
    "comparative": "Comparative claim: can't be verified from this label alone",
    "inconsistent_data": "Nutrition data looks inconsistent",
}
VERDICT_BADGE_STYLES = {
    "matches": ("#166534", "#dcfce7", "#86efac"),
    "does_not_match": ("#991b1b", "#fee2e2", "#fca5a5"),
    "worth_knowing": ("#92400e", "#fef3c7", "#fcd34d"),
    "cannot_check": ("#334155", "#f1f5f9", "#cbd5e1"),
    "comparative": ("#334155", "#f1f5f9", "#cbd5e1"),
    "inconsistent_data": ("#334155", "#f1f5f9", "#cbd5e1"),
}

HOW_IT_WORKS_MD = """
- **Claims checked:** No added sugar, Sugar-free, Low sugar, Low fat, Fat-free, High protein, Source of protein, and Wholegrain (plus comparative Reduced sugar / Reduced fat notices).
- **Rules used:** Numeric limits and added-sugar rules follow **EU Regulation 1924/2006 Annex** (including stricter beverage thresholds). Wholegrain uses our own first-ingredient rule, not a legal standard.
- **ML models:** An ONNX multilingual ingredient tagger classifies pasted or OCR-read ingredients; LightGBM models estimate missing per-100 g nutrients from the ingredient list; PaddleOCR mobile models read cropped packet photos.
- **Limits:** Comparative claims ("30% less sugar") cannot be verified from a single pack. US labels use per-serving rules, whereas checks apply EU per-100 g limits. OCR readings and missing-nutrient estimates are indicative only and never produce a mismatch verdict.
"""


def _format_other_labels(labels_tags: list[str]) -> str:
    if not labels_tags:
        return ""
    readable = [t.removeprefix("en:").replace("-", " ") for t in labels_tags]
    return "\n\nOther labels on this product (not checked): " + ", ".join(readable)


def render_verdict_cards(verdicts: list[dict]) -> str:
    cards = []
    for v in verdicts:
        claim = html.escape(CLAIM_LABELS.get(v["claim"], v["claim"]))
        verdict_key = v["verdict"]
        label = html.escape(VERDICT_LABELS.get(verdict_key, verdict_key))
        fg, bg, border = VERDICT_BADGE_STYLES.get(verdict_key, ("#334155", "#f1f5f9", "#cbd5e1"))
        why_raw = f"{v['rule']} ({v['evidence']})" if v.get("evidence") else v["rule"]
        why = html.escape(why_raw)
        source = html.escape(v.get("source") or "")
        cards.append(
            f'<div style="border:1px solid {border};border-left:5px solid {fg};'
            f'border-radius:10px;padding:12px 14px;margin-bottom:10px;background:#ffffff;">'
            f'<div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">'
            f'<span style="font-weight:600;font-size:1rem;color:#0f172a;">{claim}</span>'
            f'<span style="background:{bg};color:{fg};border:1px solid {border};'
            f'padding:2px 10px;border-radius:999px;font-size:0.82rem;font-weight:600;">{label}</span>'
            f'</div>'
            f'<div style="margin-top:6px;font-size:0.92rem;color:#1e293b;">{why}</div>'
            f'<div style="margin-top:4px;font-size:0.78rem;color:#64748b;">Source: {source}</div>'
            f'</div>'
        )
    return "<div>" + "".join(cards) + "</div>"


def format_verdicts(verdicts: list[dict], labels_tags: list[str] | None = None):
    if not verdicts:
        msg = (
            "This product makes none of the claims LabelLens checks "
            "(no added sugar, sugar-free, low sugar, low fat, fat-free, "
            "high protein, source of protein, wholegrain)."
            + _format_other_labels(labels_tags or [])
        )
        return (
            gr.update(value="", visible=False),
            gr.update(value=[], visible=False),
            gr.update(value=msg, visible=True),
        )
    rows = [
        [
            CLAIM_LABELS.get(v["claim"], v["claim"]),
            VERDICT_LABELS.get(v["verdict"], v["verdict"]),
            f"{v['rule']} ({v['evidence']})" if v.get("evidence") else v["rule"],
            v["source"],
        ]
        for v in verdicts
    ]
    return (
        gr.update(value=render_verdict_cards(verdicts), visible=True),
        gr.update(value=rows, visible=True),
        gr.update(value="", visible=False),
    )


def _build_nutrient_table(label_values: dict, estimates: dict[str, float]) -> list[list]:
    rows = []
    for label, api_key, est_key in NUTRIENT_ROWS:
        val = label_values.get(api_key)
        if val is not None:
            rows.append([label, val, "—"])
        else:
            est = estimates.get(est_key) if est_key else None
            rows.append([label, "—", f"~{est:.1f}" if est is not None else "—"])
    return rows


def check_barcode(barcode: str):
    data, err = fetch_product(barcode)
    if err:
        return (
            err,
            None,
            [],
            gr.update(value="", visible=False),
            gr.update(value=[], visible=False),
            gr.update(value="", visible=False),
        )
    product = data["product"]
    name = product.get("product_name") or product.get("product_name_en") or "Unknown product"
    image_url = product.get("image_front_url") or product.get("image_url")
    nutr = product.get("nutriments") or {}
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

    nutr_rows = _build_nutrient_table(nutr, estimates)
    cards_upd, table_upd, msg_upd = format_verdicts(check_product(pdict), pdict["labels_tags"])
    return f"### {name}", image_url, nutr_rows, cards_upd, table_upd, msg_upd


def check_pasted_label(
    ingredients_text: str, sugars, fat, proteins, carbohydrates, energy_kcal, polyols, fiber,
    selected_claims: list[str], is_drink: bool, is_juice: bool, coarse_category: str = "other",
):
    categories = []
    if is_drink:
        categories.append("en:beverages")
    if is_juice:
        categories.append("en:fruit-juices")

    cat = coarse_category or "other"
    needs_est = any(v is None for v in (sugars, fat, proteins, energy_kcal))
    estimates = (
        estimate_nutrients(ingredients_text or "", coarse_category=cat, is_beverage=bool(is_drink))
        if needs_est and (ingredients_text or "").strip()
        else {}
    )

    product = {
        "labels_tags": [PASTE_CLAIM_TAGS[c] for c in (selected_claims or []) if c in PASTE_CLAIM_TAGS],
        "ingredients_tags": [],
        "ingredients_text": ingredients_text or "",
        "categories_tags": categories,
        "coarse_category": cat,
        "is_beverage": bool(is_drink),
        "region": "other",
        "sugars": sugars,
        "fat": fat,
        "proteins": proteins,
        "carbohydrates": carbohydrates,
        "energy_kcal": energy_kcal,
        "polyols": polyols,
        "fiber": fiber,
        "estimated_nutrients": estimates,
    }
    cards_upd, table_upd, msg_upd = format_verdicts(check_product(product), product["labels_tags"])
    tagged = classify_items(split_ingredients(ingredients_text or ""))
    ing_rows = [[it["position"], it["text"], it["label"], f"{it['confidence']:.2f}"] for it in tagged]
    nutr_rows = _build_nutrient_table(
        {
            "energy-kcal_100g": energy_kcal,
            "fat_100g": fat,
            "saturated-fat_100g": None,
            "carbohydrates_100g": carbohydrates,
            "sugars_100g": sugars,
            "proteins_100g": proteins,
            "salt_100g": None,
        },
        estimates,
    )
    return cards_upd, table_upd, msg_upd, nutr_rows, ing_rows


def scan_photo_barcode(photo):
    if photo is None:
        return (
            "Please upload a photo first.",
            None,
            [],
            gr.update(value="", visible=False),
            gr.update(value=[], visible=False),
            gr.update(value="", visible=False),
        )
    code = read_barcode(photo)
    if not code:
        return (
            "No barcode detected in this photo. Use Step 2 below to read the pack with OCR.",
            None,
            [],
            gr.update(value="", visible=False),
            gr.update(value=[], visible=False),
            gr.update(value="", visible=False),
        )
    title, img, nutr_rows, cards_upd, table_upd, msg_upd = check_barcode(code)
    if not title.startswith("### "):
        title = f"Detected barcode `{code}`, but {title} Use Step 2 below to read the pack with OCR."
    else:
        title = f"{title} (`{code}`)"
    return title, img, nutr_rows, cards_upd, table_upd, msg_upd


def read_pack_photos(front_img, ing_img, nutr_img, lang_choice: str):
    lang = "latin" if lang_choice == "European languages" else "en"
    raw_parts = []
    statuses = []

    claims_selected: list[str] = []
    if front_img is not None:
        front_txt, st = ocr_text_with_status(front_img, lang=lang)
        if st != "ok":
            statuses.append(f"Front: {st}")
        if front_txt:
            raw_parts.append(f"[Front of pack]\n{front_txt}")
            detected = detect_claims_from_text(front_txt)
            claims_selected = [CLAIM_LABELS[c] for c in detected if c in CLAIM_LABELS]

    ing_txt = ""
    if ing_img is not None:
        raw_ing_txt, st = ocr_text_with_status(ing_img, lang=lang)
        if st != "ok":
            statuses.append(f"Ingredients: {st}")
        if raw_ing_txt:
            raw_parts.append(f"[Ingredients]\n{raw_ing_txt}")
            ing_txt = extract_ingredients_section(raw_ing_txt)

    nutr = {"sugars": None, "fat": None, "proteins": None, "carbohydrates": None, "energy_kcal": None, "fiber": None}
    basis_note_upd = gr.update(value="", visible=False)
    if nutr_img is not None:
        nutr_txt, st = ocr_text_with_status(nutr_img, lang=lang)
        if st != "ok":
            statuses.append(f"Nutrition: {st}")
        if nutr_txt:
            raw_parts.append(f"[Nutrition table]\n{nutr_txt}")
            parsed = parse_nutrition(nutr_txt)
            nutr = parsed["values"]
            if parsed["basis"] == "converted_from_serving" and parsed["serving_g"]:
                sg = f"{parsed['serving_g']:g}"
                basis_note_upd = gr.update(
                    value=f"Values converted from per serving ({sg} g) to per 100 g — check before continuing.",
                    visible=True,
                )

    if statuses:
        status_md = "OCR status: " + " | ".join(statuses)
    elif raw_parts:
        status_md = "OCR complete. Review or edit the fields below, then click **Check**."
    else:
        status_md = "Upload at least one photo above (front, ingredients, or nutrition table)."

    return (
        status_md,
        "\n\n".join(raw_parts),
        claims_selected,
        ing_txt,
        nutr["sugars"],
        nutr["fat"],
        nutr["proteins"],
        nutr["carbohydrates"],
        nutr["energy_kcal"],
        nutr["fiber"],
        basis_note_upd,
    )


def _paste_example_sugar_free():
    return (
        "Water, aloe vera pulp, glucose syrup, citric acid, natural flavouring",
        5.2, 0.0, 0.0, 5.8, 24.0, None, 0.0,
        ["Sugar-free"], True, False, "beverages",
    )


def _paste_example_high_protein():
    return (
        "Milk protein concentrate, wholegrain oats, cocoa powder, salt",
        2.1, 4.5, 24.0, 52.0, 355.0, None, 7.0,
        ["High protein"], False, False, "sports_protein",
    )


def _paste_example_no_added_sugar():
    return (
        "Wholegrain oats, honey, sunflower oil, dark chocolate chips",
        None, 12.0, 9.0, 62.0, 410.0, None, 6.5,
        ["No added sugar", "Low sugar"], False, False, "breakfast_cereals",
    )


with gr.Blocks(title="PackProof") as demo:
    gr.Markdown(
        "# PackProof: does the front of the pack match the back?\n"
        "Upload a packet photo, look up a barcode, or paste a label to check nutrition and ingredient claims against EU rules."
    )
    with gr.Accordion("How it works", open=False):
        gr.Markdown(HOW_IT_WORKS_MD)

    with gr.Tab("Photo"):
        gr.Markdown("### Step 1: Scan a barcode photo")
        with gr.Row():
            photo_barcode_in = gr.Image(type="numpy", label="Upload any photo", height=240)
            photo_scan_btn = gr.Button("Scan barcode", variant="primary")
        photo_title_out = gr.Markdown()
        photo_img_out = gr.Image(label="Product Image", height=220)
        photo_barcode_cards = gr.HTML(visible=False)
        photo_barcode_msg = gr.Markdown(visible=False)
        with gr.Accordion("Details", open=False):
            photo_barcode_verdicts = gr.Dataframe(
                headers=["Claim", "Verdict", "Why", "Source"], interactive=False, visible=False,
            )
        photo_nutr_out = gr.Dataframe(
            headers=["Nutrient", "Per 100 g", "Estimate (not from label)"], interactive=False,
        )
        photo_scan_btn.click(
            scan_photo_barcode, inputs=photo_barcode_in,
            outputs=[
                photo_title_out, photo_img_out, photo_nutr_out,
                photo_barcode_cards, photo_barcode_verdicts, photo_barcode_msg,
            ],
        )
        photo_barcode_in.change(
            scan_photo_barcode, inputs=photo_barcode_in,
            outputs=[
                photo_title_out, photo_img_out, photo_nutr_out,
                photo_barcode_cards, photo_barcode_verdicts, photo_barcode_msg,
            ],
        )

        gr.Markdown("### Step 2: Or read pack photos with OCR (crop each area if needed)")
        with gr.Row():
            front_ed = gr.ImageEditor(
                label="Front of pack (optional)", type="numpy",
                transforms=("crop",), eraser=False, brush=False, layers=False, height=280,
            )
            ing_ed = gr.ImageEditor(
                label="Ingredients (optional)", type="numpy",
                transforms=("crop",), eraser=False, brush=False, layers=False, height=280,
            )
            nutr_ed = gr.ImageEditor(
                label="Nutrition table (optional)", type="numpy",
                transforms=("crop",), eraser=False, brush=False, layers=False, height=280,
            )
        with gr.Row():
            ocr_lang_in = gr.Radio(
                choices=["English", "European languages"],
                value="English",
                label="OCR Language",
            )
            read_photos_btn = gr.Button("Read photos", variant="secondary")
        ocr_status_out = gr.Markdown()
        with gr.Accordion("Raw OCR text", open=False):
            raw_ocr_out = gr.Textbox(label="Recognised text", lines=8, interactive=False)

        p_claims_in = gr.CheckboxGroup(choices=list(PASTE_CLAIM_TAGS.keys()), label="Detected claims (editable)")
        p_ing_in = gr.Textbox(label="Ingredients (editable)", lines=3)
        with gr.Row():
            p_sugars_in = gr.Number(value=None, label="Sugars (g/100 g)")
            p_fat_in = gr.Number(value=None, label="Fat (g/100 g)")
            p_proteins_in = gr.Number(value=None, label="Proteins (g/100 g)")
            p_carbs_in = gr.Number(value=None, label="Carbohydrates (g/100 g)")
        with gr.Row():
            p_kcal_in = gr.Number(value=None, label="Energy (kcal/100 g)")
            p_polyols_in = gr.Number(value=None, label="Polyols (g/100 g)")
            p_fiber_in = gr.Number(value=None, label="Fibre (g/100 g)")
        p_basis_note_out = gr.Markdown(visible=False)
        with gr.Row():
            p_drink_in = gr.Checkbox(label="This is a drink")
            p_juice_in = gr.Checkbox(label="This is a fruit juice")
            p_cat_in = gr.Dropdown(choices=COARSE_CATEGORIES, value="other", label="Product type (optional)")
        photo_check_btn = gr.Button("Check", variant="primary")
        photo_cards_out = gr.HTML(visible=False)
        photo_msg_out = gr.Markdown(visible=False)
        with gr.Accordion("Details", open=False):
            photo_verdicts_out = gr.Dataframe(
                headers=["Claim", "Verdict", "Why", "Source"], interactive=False,
            )
        photo_est_nutr_out = gr.Dataframe(
            headers=["Nutrient", "Per 100 g", "Estimate (not from label)"],
            interactive=False,
            label="Nutrients",
        )
        photo_ing_out = gr.Dataframe(
            headers=["Pos", "Ingredient", "Class", "Confidence"],
            interactive=False,
            label="Detected Ingredients",
        )

        read_photos_btn.click(
            lambda: "Reading photos… (about 10 seconds)",
            outputs=ocr_status_out,
        ).then(
            read_pack_photos,
            inputs=[front_ed, ing_ed, nutr_ed, ocr_lang_in],
            outputs=[
                ocr_status_out, raw_ocr_out, p_claims_in, p_ing_in,
                p_sugars_in, p_fat_in, p_proteins_in, p_carbs_in, p_kcal_in, p_fiber_in,
                p_basis_note_out,
            ],
        )
        photo_check_btn.click(
            check_pasted_label,
            inputs=[
                p_ing_in, p_sugars_in, p_fat_in, p_proteins_in, p_carbs_in,
                p_kcal_in, p_polyols_in, p_fiber_in, p_claims_in, p_drink_in, p_juice_in, p_cat_in,
            ],
            outputs=[photo_cards_out, photo_verdicts_out, photo_msg_out, photo_est_nutr_out, photo_ing_out],
        )

    with gr.Tab("Barcode"):
        with gr.Row():
            barcode_in = gr.Textbox(label="Barcode", placeholder="e.g. 0884941002121")
            check_btn = gr.Button("Check", variant="primary")
        with gr.Row():
            ex_bc_1 = gr.Button('Example: "Sugar-free" mismatch (0884941002121)', size="sm")
            ex_bc_2 = gr.Button('Example: Correct "High protein" (00104364)', size="sm")
            ex_bc_3 = gr.Button('Example: "No added sugar" mismatch (5902431561622)', size="sm")
        title_out = gr.Markdown()
        img_out = gr.Image(label="Front Image", height=240)
        barcode_cards_out = gr.HTML(visible=False)
        barcode_msg_out = gr.Markdown(visible=False)
        with gr.Accordion("Details", open=False):
            barcode_verdicts_out = gr.Dataframe(
                headers=["Claim", "Verdict", "Why", "Source"], interactive=False,
            )
        nutr_out = gr.Dataframe(
            headers=["Nutrient", "Per 100 g", "Estimate (not from label)"], interactive=False,
        )

        bc_outputs = [title_out, img_out, nutr_out, barcode_cards_out, barcode_verdicts_out, barcode_msg_out]
        check_btn.click(check_barcode, inputs=barcode_in, outputs=bc_outputs)
        barcode_in.submit(check_barcode, inputs=barcode_in, outputs=bc_outputs)
        ex_bc_1.click(lambda: "0884941002121", outputs=barcode_in)
        ex_bc_2.click(lambda: "00104364", outputs=barcode_in)
        ex_bc_3.click(lambda: "5902431561622", outputs=barcode_in)

    with gr.Tab("Paste a label"):
        with gr.Row():
            ex_p_1 = gr.Button('Example: "Sugar-free" mismatch', size="sm")
            ex_p_2 = gr.Button('Example: Correct "High protein"', size="sm")
            ex_p_3 = gr.Button('Example: "No added sugar" + missing sugars', size="sm")
        ing_in = gr.Textbox(label="Ingredients", lines=3, placeholder="Paste ingredients list...")
        with gr.Row():
            sugars_in = gr.Number(value=None, label="Sugars (g/100 g)")
            fat_in = gr.Number(value=None, label="Fat (g/100 g)")
            proteins_in = gr.Number(value=None, label="Proteins (g/100 g)")
            carbs_in = gr.Number(value=None, label="Carbohydrates (g/100 g)")
        with gr.Row():
            kcal_in = gr.Number(value=None, label="Energy (kcal/100 g)")
            polyols_in = gr.Number(value=None, label="Polyols (g/100 g)")
            fiber_in = gr.Number(value=None, label="Fibre (g/100 g)")
        claims_in = gr.CheckboxGroup(choices=list(PASTE_CLAIM_TAGS.keys()), label="Claims on pack")
        with gr.Row():
            drink_in = gr.Checkbox(label="This is a drink")
            juice_in = gr.Checkbox(label="This is a fruit juice")
            cat_in = gr.Dropdown(choices=COARSE_CATEGORIES, value="other", label="Product type (optional)")
        paste_btn = gr.Button("Check label", variant="primary")
        paste_cards_out = gr.HTML(visible=False)
        paste_msg_out = gr.Markdown(visible=False)
        with gr.Accordion("Details", open=False):
            paste_verdicts_out = gr.Dataframe(
                headers=["Claim", "Verdict", "Why", "Source"], interactive=False,
            )
        paste_nutr_out = gr.Dataframe(
            headers=["Nutrient", "Per 100 g", "Estimate (not from label)"],
            interactive=False,
            label="Nutrients",
        )
        paste_ing_out = gr.Dataframe(
            headers=["Pos", "Ingredient", "Class", "Confidence"],
            interactive=False,
            label="Detected Ingredients",
        )

        paste_inputs = [
            ing_in, sugars_in, fat_in, proteins_in, carbs_in,
            kcal_in, polyols_in, fiber_in, claims_in, drink_in, juice_in, cat_in,
        ]
        paste_btn.click(
            check_pasted_label,
            inputs=paste_inputs,
            outputs=[paste_cards_out, paste_verdicts_out, paste_msg_out, paste_nutr_out, paste_ing_out],
        )
        ex_p_1.click(_paste_example_sugar_free, outputs=paste_inputs)
        ex_p_2.click(_paste_example_high_protein, outputs=paste_inputs)
        ex_p_3.click(_paste_example_no_added_sugar, outputs=paste_inputs)

    gr.Markdown(
        "---\n"
        "*Data from [Open Food Facts](https://world.openfoodfacts.org/), available under the Open Database License (ODbL). "
        "Information only, not health advice. This tool does not check allergens. Always read the pack. "
        "[GitHub repository](https://github.com/Kshitij-pro69/PackProof)*"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), theme=THEME)
