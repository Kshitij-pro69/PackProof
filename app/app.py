import os
import re
import gradio as gr
import os
import requests

API_URL = "https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
HEADERS = {"User-Agent": "PackProof/0.1 (github.com/Kshitij-pro69/PackProof)"}

CLAIM_MAP = [
    ("en:no-added-sugar", "No added sugar"),
    ("en:no-sugar", "Sugar-free"),
    ("en:low-sugar", "Low sugar"),
    ("en:low-fat", "Low fat"),
    ("en:no-fat", "Fat-free"),
    ("en:high-proteins", "High protein"),
    ("en:source-of-proteins", "Source of protein"),
    ("en:whole-grain", "Wholegrain"),
    ("en:100-whole-grain", "Wholegrain"),
]
NUTRIENTS = [
    ("Energy (kcal)", "energy-kcal_100g"),
    ("Fat (g)", "fat_100g"),
    ("Saturated fat (g)", "saturated-fat_100g"),
    ("Carbohydrates (g)", "carbohydrates_100g"),
    ("Sugars (g)", "sugars_100g"),
    ("Proteins (g)", "proteins_100g"),
    ("Salt (g)", "salt_100g"),
]


def extract_claims(tags: list[str]) -> str:
    tag_set = set(tags)
    reduced_sugar = any(re.search(r"reduced-sugar|\d+-less-sugar", t) for t in tags)
    reduced_fat = any(re.search(r"reduced-fat|\d+-less-fat", t) for t in tags)

    claims = []
    for tag, label in CLAIM_MAP:
        if tag == "en:low-sugar" and reduced_sugar:
            continue
        if tag == "en:low-fat" and reduced_fat:
            continue
        if tag in tag_set and label not in claims:
            claims.append(label)

    lines = [f"- {c}" for c in claims] if claims else ["No tracked claims detected."]
    if reduced_sugar or reduced_fat:
        lines.append("\n- Comparative claim: can't be verified from this label alone")
    return "\n".join(lines)


def check_product(barcode: str):
    code = (barcode or "").strip()
    if not code:
        return "Please enter a barcode.", None, [], ""

    try:
        resp = requests.get(API_URL.format(barcode=code), headers=HEADERS, timeout=10)
        if resp.status_code == 404:
            return f"Product `{code}` was not found.", None, [], ""
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        return f"Network error while contacting Open Food Facts: {exc}", None, [], ""
    except ValueError:
        return "Received an invalid response from Open Food Facts.", None, [], ""

    if data.get("status") == 0 or not data.get("product"):
        return f"Product `{code}` was not found.", None, [], ""

    product = data["product"]
    name = product.get("product_name") or product.get("product_name_en") or "Unknown product"
    image_url = product.get("image_front_url") or product.get("image_url")
    nutr = product.get("nutriments") or {}
    rows = [
        [label, nutr.get(key) if nutr.get(key) is not None else "—"]
        for label, key in NUTRIENTS
    ]
    claims_md = extract_claims(product.get("labels_tags") or [])
    return f"### {name}", image_url, rows, claims_md


with gr.Blocks(title="PackProof") as demo:
    gr.Markdown("# PackProof\nCheck product nutrition claims from an Open Food Facts barcode.")
    with gr.Row():
        barcode_in = gr.Textbox(label="Barcode", placeholder="e.g. 3017620422003")
        check_btn = gr.Button("Check", variant="primary")
    title_out = gr.Markdown()
    with gr.Row():
        img_out = gr.Image(label="Front Image", height=260)
        claims_out = gr.Markdown(label="Detected Claims")
    nutr_out = gr.Dataframe(headers=["Nutrient", "Per 100 g"], interactive=False)
    gr.Markdown(
        "*Data from Open Food Facts, available under the Open Database License (ODbL). "
        "Information only, not health advice.*"
    )

    check_btn.click(check_product, inputs=barcode_in, outputs=[title_out, img_out, nutr_out, claims_out])
    barcode_in.submit(check_product, inputs=barcode_in, outputs=[title_out, img_out, nutr_out, claims_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
