# PackProof: does the front of the pack match the back?

PackProof checks whether front-of-pack food claims such as "no added sugar", "low fat" or "high protein" hold up against the product's own ingredient list and nutrition table. Open Food Facts already shows what is inside a product; PackProof checks whether its **marketing claims** are honest, in any language Open Food Facts covers.

**Live demo:** https://packproof-648830783360.asia-south1.run.app
*(The first visit after a quiet period takes a little while: the server starts from zero to keep hosting free.)*

<!-- Add a 60-second demo GIF here: ![PackProof demo](docs/demo.gif) -->

---

## Results at a glance

| What | Result |
|---|---|
| Ingredient tagger (XLM-RoBERTa), macro F1 on OCR-noised text | **0.82** vs 0.43 for keyword matching |
| Ingredient tagger after int8 compression | 279 MB (from 1,112 MB), F1 0.81 on noisy text, ~15 ms per ingredient on CPU |
| "No added sugar" problems found on OCR-noised text (recall) | **73%** with the tagger vs 33% with keywords |
| Nutrient estimator (LightGBM), sugar error per 100 g | **4.93 g** vs 9.46 g for a category-median baseline |
| Photo → OCR → verdict, agreement with database text (96 real packet photos) | **87.5%** |
| Hand-checked precision of rule flags (16 flagged verdicts) | 80% (12 of 15 judged) |

---

## How it works

```mermaid
flowchart LR
    A[Barcode photo] -->|zxing-cpp| B[Open Food Facts API]
    C[Pack photos<br/>front · ingredients · nutrition] -->|crop + PaddleOCR| D[OCR text]
    E[Pasted label text] --> F
    D --> F[User confirms<br/>claims, ingredients, nutrients]
    B --> G[Product data]
    F --> G
    G --> H[Claim detector<br/>multilingual phrases]
    G --> I[Ingredient tagger<br/>XLM-R, ONNX int8]
    G --> J[Nutrient estimator<br/>LightGBM, only if a value is missing]
    H --> K[Rules engine<br/>EU 1924/2006 thresholds]
    I --> K
    J --> K
    K --> L[Verdict per claim<br/>with rule, evidence and source]
```

**Three ways in:** scan a barcode (looked up in Open Food Facts), photograph the pack (OCR), or paste the label text.

**Components**

| Component | What it does | Type |
|---|---|---|
| Rules engine | Applies each claim's threshold and explains the verdict | Rules, no ML |
| Claim detector | Finds claims in front-of-pack text in several languages | NLP, phrase matching |
| Ingredient tagger | Classifies each ingredient as added sugar, juice concentrate, debatable sugar, sweetener, refined flour, whole grain or other, including in OCR text with typos | Fine-tuned XLM-RoBERTa (DL + NLP) |
| Nutrient estimator | Estimates sugar, fat, protein and energy from the ingredient list when the nutrition table is missing or unreadable | LightGBM + SHAP (ML) |
| OCR and barcode reading | Turns photos into text and barcodes into lookups | Pretrained PaddleOCR (mobile) and zxing-cpp |

**Verdicts are never "safe" or "unsafe".** Each claim gets one of: *Matches the rule*, *Doesn't match the rule*, *Worth knowing*, *Can't check (missing data)*, *Comparative claim (can't be verified from this label alone)* or *Nutrition data looks inconsistent*. Every verdict shows the rule, the evidence and its source. Estimated nutrients are labelled as estimates and never trigger a "doesn't match".

---

## Claims checked

Thresholds follow the Annex of EU Regulation 1924/2006; full definitions, sources and edge cases are in [RULES.md](RULES.md).

| Claim | Doesn't match when |
|---|---|
| No added sugar | An ingredient is a sugar or syrup, or a fruit-juice concentrate in a product that isn't itself a juice |
| Sugar-free | Sugars > 0.5 g/100 g |
| Low sugar | Sugars > 5 g/100 g (drinks: > 2.5 g/100 ml) |
| Fat-free | Fat > 0.5 g/100 g |
| Low fat | Fat > 3 g/100 g (drinks: > 1.5 g/100 ml) |
| Source of protein | Protein < 12% of energy |
| High protein | Protein < 20% of energy |
| Wholegrain | Refined flour (e.g. maida) is the first ingredient *(own rule, not a legal standard)* |

Comparative claims ("reduced sugar", "30% less fat") are reported as unverifiable, because checking them needs a reference product.

---

## Data

- **Open Food Facts** product database (4,833,806 products, Parquet export), available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/). Used to build three datasets from one file:
  - **Claims set:** 29,742 products with a claim and ingredient text, for testing the rules.
  - **Tagger set:** 104,525 unique ingredient texts in dozens of languages, labelled from Open Food Facts' own parsed ingredient IDs, split by unique text so no test text was seen in training.
  - **Nutrient set:** 300,000 products with ingredients and a nutrition table, deduplicated by recipe.
- **Live lookups** use the Open Food Facts API, one barcode at a time.

---

## Evaluation

### 1. Finding the right claim definitions

A naive check flagged **64% of "low sugar"** and **47% of "low fat"** claims in EU products, which is not believable. I tested three explanations in turn:

1. **Country rules:** US labels use per-serving rules. Separating regions helped, but EU rates stayed near 64%.
2. **Bad data:** kJ entered as kcal, drink powders measured dry. An energy sanity check catches these, but wasn't the main cause.
3. **Tag inheritance (the cause):** in Open Food Facts' label taxonomy, "reduced sugar" products inherit the "low sugar" tag. 708 of the 766 flagged products carried `en:reduced-sugar`.

| EU claim | Naive flag rate | After fixing definitions |
|---|---|---|
| Low sugar | 64.4% | **16.2%** |
| Low fat | 46.5% | **8.4%** |

The strict definition keeps fewer products (1,190 → 357 for low sugar): a deliberate choice of precision over coverage, since a false "doesn't match" accuses a brand of misleading people.

### 2. Ingredient tagger

Macro F1 over 7 classes, on ingredient texts never seen in training:

| Model | Clean text | OCR-noised text |
|---|---|---|
| Keyword baseline | 0.70 | 0.43 |
| XLM-R, clean training | **0.92** | 0.80 |
| XLM-R, noise-augmented training (selected) | 0.89 | **0.82** |
| Selected model, int8 ONNX (deployed) | 0.89 | 0.81 |

- The deployed model was chosen on **noisy validation** data before looking at test results, because the photo path produces noisy text.
- Noise augmentation trades 2.6 points on clean text for 2.3 points on noisy text.
- Dutch, the weakest language for the baseline (0.28), reaches 0.65–0.78.
- Training: about 25 minutes per run on a free Kaggle T4 GPU, tracked in MLflow.

### 3. Verdict-level test: "no added sugar" from text alone

3,000 EU products, comparing verdicts from ingredient text against verdicts from Open Food Facts' parsed ingredient IDs:

| Path | Precision | Recall |
|---|---|---|
| Tagger, clean text | 0.59 | 0.77 |
| Keywords, clean text | 0.57 | 0.64 |
| Tagger, OCR-noised text | 0.35 | **0.73** |
| Keywords, OCR-noised text | 0.43 | 0.33 |

On noisy text the tagger finds more than twice as many real problems. A manual audit of 40 disagreements showed that about half were misses in the **reference**: Open Food Facts' parser often drops "from concentrate" or doesn't recognise an ingredient, so the measured precision understates the real one.

### 4. Nutrient estimator

Test error (MAE per 100 g), with L1 loss chosen on validation for 3 of 4 nutrients:

| Nutrient | LightGBM | Category-median baseline |
|---|---|---|
| Sugars | **4.93 g** | 9.46 g |
| Fat | **5.14 g** | 9.48 g |
| Protein | **2.77 g** | 4.69 g |
| Energy | **61.4 kcal** | 112.2 kcal |

SHAP shows the strongest signal for sugar is **where the first added sugar appears in the ingredient list**. Ingredient lists are ordered by weight, so this matches how labels work.

### 5. OCR on real packet photos

96 real photos from Open Food Facts (20 Indian, 76 European):

| Measure | Result |
|---|---|
| "No added sugar" verdict agreement, photo vs database text | **87.5%** |
| Median reading error (best-match character error rate), EU | 0.15 |
| Median reading error, India | 0.40 |
| Nutrition values correct when found | 71–81% |
| Time per photo (laptop CPU, mobile models) | ~7 s |

Because OCR is imperfect, the app shows what it read and asks the user to confirm before checking.

### 6. Hand check

16 flagged verdicts checked against product photos: 12 correct, 2 caused by wrong Open Food Facts tags, 1 caused by a rule bug (lime juice concentrate, used for acidity, was flagged as a sweetener; now fixed), 1 unclear. **Precision 80%** on a small sample.

---

## What didn't work

<!-- Rewrite this section in your own words. It is the most convincing part of the README. -->

- **Open Food Facts tags are not ground truth.** Some are wrong (coleslaw tagged "source of protein"), and the taxonomy's inheritance made naive claim definitions flag 64% of low-sugar claims.
- **My first energy sanity check was biased against the products I was testing.** Sugar-free sweets use polyols (2.4 kcal/g, not 4), so the check called 600 sugar-free products "inconsistent". Adding polyols and fibre to the formula cut that to 143.
- **The tagger saw sentences it was never trained on.** Phrases like "contains naturally occurring sugars" were split into "ingredients" and flagged. Filtering claim and negation phrases before tagging cut false flags from 468 to 160 in 3,000 products.
- **Refined flour and sweeteners remain the tagger's weakest classes** on noisy text (F1 0.71 and 0.73): short items like "flour" or "E955" are easily damaged by typos.
- **Indian labels are read about 2.7× worse than European ones** by OCR (glossy packs, small fonts, mixed scripts), and Indian products are rare in Open Food Facts, so the FSSAI angle is weakly tested.
- **The nutrient estimator loses to the baseline in near-zero-sugar categories** (meat, fish, soups), where "always guess the median" is hard to beat.
- **Wholegrain has only about 350 labelled products**, too few for reliable precision and recall.
- **Train/serve mismatch:** the nutrient estimator was trained on Open Food Facts' parsed ingredient classes, but in the app those features come from the tagger, so tagger mistakes feed into estimates.

---

## Run it yourself

Requires Docker. Both models are downloaded from Hugging Face during the build.

```bash
git clone https://github.com/Kshitij-pro69/PackProof.git && cd PackProof
docker build -t packproof .
docker run -p 8080:8080 packproof
```

Open http://localhost:8080 for the app and http://localhost:8080/docs for the API.

**Models:** [ingredient tagger](https://huggingface.co/KshitijKadyan/packproof-ingredient-tagger) · [nutrient estimator](https://huggingface.co/KshitijKadyan/packproof-nutrient-estimator)

**API endpoints:** `GET /api/barcode/{code}`, `POST /api/check`, `POST /api/ocr`, `GET /health`

---

## Repository structure

```
app/            Gradio interface
src/labellens/  rules engine, claim detector, tagger, nutrient model, OCR, API
notebooks/      data building, EDA, training and evaluation scripts (numbered in order)
tests/          unit and API tests
eval/           evaluation results and samples
Dockerfile      one container serving the API and the interface
```

## Tech stack

pandas, DuckDB, Polars · scikit-learn, LightGBM, SHAP · PyTorch, Hugging Face Transformers, ONNX Runtime · PaddleOCR, zxing-cpp, OpenCV · MLflow · FastAPI, Gradio · Docker, Google Cloud Run · Kaggle (training GPU)

---

## Disclaimer and credits

PackProof provides **information only, not health advice**. It does not check allergens: always read the pack. Verdicts depend on the data entered or read from photos, which can be wrong.

Product data from [Open Food Facts](https://world.openfoodfacts.org), available under the Open Database License (ODbL). Nutrition-claim thresholds from EU Regulation (EC) No 1924/2006.
