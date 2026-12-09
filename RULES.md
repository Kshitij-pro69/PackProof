# How PackProof judges a claim

This file explains every rule PackProof uses, where each one comes from, and the judgement calls I made along the way. If you disagree with a verdict, this is the place to see why the app decided what it did.

The thresholds come from the Annex of **EU Regulation (EC) No 1924/2006** on nutrition claims, which sets the conditions a product must meet before it may carry a claim like "low fat". The wholegrain rule is my own and is marked as such. PackProof gives information, not health advice.

---

## 1. The six possible verdicts

Every claim on a product gets exactly one of these:

| Verdict | What it means |
|---|---|
| **Matches the rule** | The product meets the condition for this claim. |
| **Doesn't match the rule** | The numbers or ingredients break the condition. The app shows which value or ingredient caused it. |
| **Worth knowing** | Nothing clearly breaks the rule, but there's something a careful shopper might want to know (for example maltodextrin in a "no added sugar" product). |
| **Can't check** | A value the rule needs is missing. If the app can estimate it from the ingredients, it shows the estimate, but an estimate never turns into "doesn't match". |
| **Comparative claim** | Claims like "reduced sugar" or "30% less fat" compare the product with another one, which the label doesn't name, so they can't be checked from the label alone. |
| **Data looks inconsistent** | The nutrition numbers don't add up, so any verdict would be unreliable (see section 7). |

The app never calls a product "safe", "unsafe", "healthy" or "unhealthy". It only says whether a claim matches its rule.

---

## 2. Claims based on numbers

All values are per 100 g, or per 100 ml for drinks.

| Claim | The product matches when… | Drinks |
|---|---|---|
| **Sugar-free** | sugars are at most 0.5 g | same |
| **Low sugar** | sugars are at most 5 g | at most 2.5 g per 100 ml |
| **Fat-free** | fat is at most 0.5 g | same |
| **Low fat** | fat is at most 3 g | at most 1.5 g per 100 ml |
| **Source of protein** | at least 12% of the energy comes from protein | same |
| **High protein** | at least 20% of the energy comes from protein | same |

**How the protein share is worked out:** each gram of protein gives about 4 kcal, so the share is 4 × protein (g) ÷ total kcal. A cereal with 12 g of protein and 371 kcal gets only 13% of its energy from protein: enough for "source of protein", not enough for "high protein".

**Whether something is a drink** comes from the product's category in Open Food Facts, or from the "This is a drink" box when you enter a label yourself.

---

## 3. "No added sugar"

The EU condition is that nothing with sugars has been **added**: no sugars themselves, and no other ingredient used **to make the product sweet**. That second part is what makes this claim tricky, because the same ingredient can be added for sweetness in one product and for a different reason in another.

It also means a product **can contain sugar and still honestly say "no added sugar"**. A fruit purée or a yoghurt has natural sugars from fruit or milk. Those aren't added, so the claim can be true even when the nutrition table shows several grams of sugar. (The EU rule asks such products to also say "contains naturally occurring sugars".)

I sort ingredients into four groups:

**Flagged: these break the claim**
- Sugar in any form: cane sugar, brown sugar, icing sugar, coconut sugar, jaggery
- Syrups: glucose syrup, corn syrup, high-fructose corn syrup, rice syrup, malt syrup, agave and maple syrup
- Honey, molasses, treacle, dextrose, glucose, fructose, sucrose, invert sugar, trehalose
- Lactose when it's listed as its own ingredient (added milk sugar), and sweetened condensed milk

**Flagged unless the product is itself a juice**
- Fruit-juice concentrates (apple, grape, pear…). In a biscuit or a compote, they're there to sweeten. In a juice, they *are* the product, so they don't count.
- In other drinks (squashes, juice drinks), juice concentrate is shown as **worth knowing** rather than flagged, because there it's usually the main fruit ingredient rather than a hidden sweetener. This is a grey area, and I chose the cautious side.

**Worth knowing: shown, but not flagged**
- Maltodextrin, oligofructose, isomalto-oligosaccharide and malt extract. They're made from starch or fibre and have some sweetness, but whether they count as "added sugar" is debatable.
- Caramel. On a label it can mean caramel **colour** (for example in cola) or caramelised **sugar**, and the label usually doesn't say which.

**Never flagged**
- Lemon and lime juice, even from concentrate: they're added for sourness, not sweetness.
- Carrot, black carrot, beetroot, radish and spirulina concentrates: they're used as **colourings**.
- Stock and bouillon concentrates, turmeric concentrate, and whey: not sweeteners.

**Sentences aren't ingredients.** Ingredient lists often contain statements like "contains naturally occurring sugars", "no added sugar" or "may contain traces of…". The app removes these before checking, so the word "sugar" in a statement doesn't count as an ingredient.

---

## 4. Wholegrain and multigrain (my own rule)

**There's no EU threshold for this claim.** It's my own rule, and the app labels it that way.

**The rule:** the claim doesn't match if the **first ingredient** (the one present in the largest amount) is a **refined flour**, such as maida, refined wheat flour or plain wheat flour, and isn't described as whole grain (atta, wholemeal, whole wheat, Vollkorn, complet, integral…).

**Why:** many "multigrain" or "wholegrain" biscuits and breads, especially in India, are mostly maida with a little whole grain added. Since ingredients are listed by weight, checking the first ingredient is a simple, defensible test. It can still miss products where whole grain is second but close in amount; that's a known limitation.

---

## 5. Claims that can't be checked

**"Reduced sugar", "reduced fat" and "30% less…"** compare the product with a similar one, usually the brand's regular version. The label doesn't give that reference, so these are always reported as comparative claims.

**Why this matters for "low sugar" and "low fat":** in Open Food Facts' label system, a product tagged "reduced sugar" also automatically gets the broader "low sugar" tag. When I first checked the data, this made **64% of "low sugar" claims** in EU products look false, because many of them were really "reduced sugar" biscuits with 15–20 g of sugar, which is legal for a "reduced" claim. So when a product carries a reduced or "less" claim, the app treats it as comparative and **doesn't** test it against the low-sugar or low-fat limits. After this fix, the share of EU "low sugar" claims that don't match dropped to 16%.

---

## 6. When the label isn't from the EU

The app applies EU thresholds to every product, because that's the rule set it's built on. For products sold in the **US or Canada**, it adds a note: US rules measure claims **per serving** rather than per 100 g, so a product can be legal in the US and still fail the EU check. Beef jerky with 1 g of fat per 28 g serving is "low fat" in the US, but that's 3.3 g per 100 g, just over the EU limit.

---

## 7. Checking the numbers before judging

Before giving a verdict on any number-based claim, the app checks that the nutrition table makes sense.

**Energy check:** the calories should roughly equal what the nutrients provide:

> 4 × protein + 4 × (carbohydrates − polyols) + 2.4 × polyols + 9 × fat + 2 × fibre

Polyols (sugar alcohols like sorbitol and maltitol, common in sugar-free sweets) give less energy than sugar. My first version of this check forgot that and wrongly called hundreds of sugar-free products inconsistent.

The data is marked **inconsistent** only when the difference is **both** more than 20 kcal **and** more than 35% of the stated calories. Both conditions are needed because for a diet drink with 1 kcal, a 1–2 kcal rounding difference is a big percentage but means nothing.

**Impossible values:** more than 900 kcal per 100 g can't happen (pure fat is about 900), so such a product gets "data looks inconsistent". This usually means kilojoules were typed in as kilocalories.

**From photos:** values read by OCR are shown to you before checking, so you can correct them. If a label only gives values **per serving**, the app converts them to per 100 g using the serving size and tells you it did so.

---

## 8. What's not covered yet

- **Indian rules (FSSAI).** India has its own claim regulations. I haven't checked their limits claim by claim against the EU ones, so the app doesn't apply them yet. Until then, Indian products are judged against EU limits.
- **Claims not listed here,** such as "light", "high fibre", "low salt" and "organic", aren't checked. The app lists them as "other labels" so you can see them.
- **Allergens aren't checked.** Always read the pack.
