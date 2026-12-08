import os
from pathlib import Path
import sys
import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.labellens import check_product, fetch_product, to_product_dict
from src.labellens.tagger import classify_items, split_ingredients

NUTRIENT_ROWS = [
    ("Energy (kcal)", "energy-kcal_100g"),
    ("Fat (g)", "fat_100g"),
    ("Saturated fat (g)", "saturated-fat_100g"),
    ("Carbohydrates (g)", "carbohydrates_100g"),
    ("Sugars (g)", "sugars_100g"),
    ("Proteins (g)", "proteins_100g"),
    ("Salt (g)", "salt_100g"),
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


def _format_other_labels(labels_tags: list[str]) -> str:
    if not labels_tags:
        return ""
    readable = [t.removeprefix("en:").replace("-", " ") for t in labels_tags]
    return "\n\nOther labels on this product (not checked): " + ", ".join(readable)


def format_verdicts(verdicts: list[dict], labels_tags: list[str] | None = None):
    if not verdicts:
        msg = (
            "This product makes none of the claims LabelLens checks "
            "(no added sugar, sugar-free, low sugar, low fat, fat-free, "
            "high protein, source of protein, wholegrain)."
            + _format_other_labels(labels_tags or [])
        )
        return gr.update(value=[], visible=False), gr.update(value=msg, visible=True)
    rows = [
        [
            CLAIM_LABELS.get(v["claim"], v["claim"]),
            VERDICT_LABELS.get(v["verdict"], v["verdict"]),
            f"{v['rule']} ({v['evidence']})" if v.get("evidence") else v["rule"],
            v["source"],
        ]
        for v in verdicts
    ]
    return gr.update(value=rows, visible=True), gr.update(value="", visible=False)


def check_barcode(barcode: str):
    data, err = fetch_product(barcode)
    if err:
        return err, None, [], gr.update(value=[], visible=False), gr.update(value="", visible=False)
    product = data["product"]
    name = product.get("product_name") or product.get("product_name_en") or "Unknown product"
    image_url = product.get("image_front_url") or product.get("image_url")
    nutr = product.get("nutriments") or {}
    nutr_rows = [
        [label, nutr.get(key) if nutr.get(key) is not None else "—"]
        for label, key in NUTRIENT_ROWS
    ]
    pdict = to_product_dict(data)
    verdicts_upd, msg_upd = format_verdicts(check_product(pdict), pdict["labels_tags"])
    return f"### {name}", image_url, nutr_rows, verdicts_upd, msg_upd


def check_pasted_label(
    ingredients_text: str, sugars, fat, proteins, carbohydrates, energy_kcal, polyols, fiber,
    selected_claims: list[str], is_drink: bool, is_juice: bool,
):
    categories = []
    if is_drink:
        categories.append("en:beverages")
    if is_juice:
        categories.append("en:fruit-juices")
    product = {
        "labels_tags": [PASTE_CLAIM_TAGS[c] for c in (selected_claims or []) if c in PASTE_CLAIM_TAGS],
        "ingredients_tags": [],
        "ingredients_text": ingredients_text or "",
        "categories_tags": categories,
        "is_beverage": bool(is_drink),
        "region": "other",
        "sugars": sugars,
        "fat": fat,
        "proteins": proteins,
        "carbohydrates": carbohydrates,
        "energy_kcal": energy_kcal,
        "polyols": polyols,
        "fiber": fiber,
    }
    verdicts_upd, msg_upd = format_verdicts(check_product(product), product["labels_tags"])
    tagged = classify_items(split_ingredients(ingredients_text or ""))
    ing_rows = [[it["position"], it["text"], it["label"], f"{it['confidence']:.2f}"] for it in tagged]
    return verdicts_upd, msg_upd, ing_rows


with gr.Blocks(title="PackProof") as demo:
    gr.Markdown("# PackProof\nCheck nutrition and ingredient claims against EU rules.")
    with gr.Tab("Barcode"):
        with gr.Row():
            barcode_in = gr.Textbox(label="Barcode", placeholder="e.g. 3017620422003")
            check_btn = gr.Button("Check", variant="primary")
        title_out = gr.Markdown()
        img_out = gr.Image(label="Front Image", height=240)
        nutr_out = gr.Dataframe(headers=["Nutrient", "Per 100 g"], interactive=False)
        barcode_verdicts_out = gr.Dataframe(
            headers=["Claim", "Verdict", "Why", "Source"], interactive=False,
        )
        barcode_msg_out = gr.Markdown(visible=False)
        check_btn.click(
            check_barcode, inputs=barcode_in,
            outputs=[title_out, img_out, nutr_out, barcode_verdicts_out, barcode_msg_out],
        )
        barcode_in.submit(
            check_barcode, inputs=barcode_in,
            outputs=[title_out, img_out, nutr_out, barcode_verdicts_out, barcode_msg_out],
        )

    with gr.Tab("Paste a label"):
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
        paste_btn = gr.Button("Check label", variant="primary")
        paste_verdicts_out = gr.Dataframe(
            headers=["Claim", "Verdict", "Why", "Source"], interactive=False,
        )
        paste_msg_out = gr.Markdown(visible=False)
        paste_ing_out = gr.Dataframe(
            headers=["Pos", "Ingredient", "Class", "Confidence"],
            interactive=False,
            label="Detected Ingredients",
        )
        paste_btn.click(
            check_pasted_label,
            inputs=[ing_in, sugars_in, fat_in, proteins_in, carbs_in, kcal_in, polyols_in, fiber_in, claims_in, drink_in, juice_in],
            outputs=[paste_verdicts_out, paste_msg_out, paste_ing_out],
        )

    gr.Markdown(
        "*Data from Open Food Facts, available under the Open Database License (ODbL). "
        "Information only, not health advice. This tool does not check allergens. Always read the pack.*"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
