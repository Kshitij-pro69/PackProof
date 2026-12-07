import webbrowser
import pandas as pd

CSV_PATH = "eval/handcheck.csv"
CLAIM_NAMES = {
    "no_added_sugar": "No added sugar",
    "sugar_free": "Sugar-free",
    "low_sugar": "Low sugar",
    "low_fat": "Low fat",
    "fat_free": "Fat-free",
    "high_protein": "High protein",
    "source_of_protein": "Source of protein",
    "wholegrain": "Wholegrain",
}


def relevant_value(row) -> str:
    c = row["claim"]
    if c in ("sugar_free", "low_sugar"):
        return f"{row['sugars_100g']} g sugars"
    if c in ("fat_free", "low_fat"):
        return f"{row['fat_100g']} g fat"
    if c in ("high_protein", "source_of_protein"):
        return f"{row['proteins_100g']} g protein, {row['energy_kcal_100g']} kcal"
    return str(row["evidence"])


def ask_choice(prompt: str, allowed=("y", "n", "?", "q")) -> str:
    while True:
        ans = input(prompt).strip().lower()
        if ans in allowed:
            return ans
        print(f"Please enter {', '.join(allowed)}.")


def main() -> None:
    df = pd.read_csv(CSV_PATH, dtype={"code": str, "my_label": str, "notes": str})
    df["my_label"] = df["my_label"].fillna("")
    df["notes"] = df["notes"].fillna("")

    # Pick at most 2 does_not_match rows per claim, then skip already-labelled ones.
    counts: dict[str, int] = {}
    targets = []
    for idx, row in df.iterrows():
        if row["verdict"] != "does_not_match":
            continue
        c = row["claim"]
        if counts.get(c, 0) >= 2:
            continue
        counts[c] = counts.get(c, 0) + 1
        if not row["my_label"].strip():
            targets.append(idx)

    print(f"{len(targets)} unlabelled rows queued (max 2 per claim). Enter q anytime to save & quit.\n")
    for idx in targets:
        row = df.loc[idx]
        webbrowser.open(row["url"])
        val = relevant_value(row)
        print("-" * 60)
        print(f"Product : {row['product_name']}")
        print(f"Claim   : {CLAIM_NAMES.get(row['claim'], row['claim'])}")
        print(f"Verdict : {row['verdict']}")
        print(f"Evidence: {row['evidence']}")
        print(f"Value   : {val}")

        q1 = ask_choice(
            "Looking ONLY at the front-of-pack photo, does it make this claim? "
            "Use ? if there's no readable photo (y/n/?): "
        )
        if q1 == "q":
            break
        if q1 == "n":
            label = "wrong_tag"
        elif q1 == "?":
            label = "unclear"
        else:
            if row["claim"] in ("no_added_sugar", "wholegrain"):
                q2_prompt = f"Is {row['evidence']} in the ingredients photo? (y/n/?): "
            else:
                q2_prompt = f"Is the value on the nutrition photo about {val} per 100 g? (y/n/?): "
            q2 = ask_choice(q2_prompt)
            if q2 == "q":
                break
            if q2 == "?":
                label = "unclear"
            elif q2 == "n":
                label = "wrong_data"
            else:
                q3 = ask_choice("Do you agree with the verdict? (y/n): ", allowed=("y", "n", "q"))
                if q3 == "q":
                    break
                label = "wrong_rule" if q3 == "n" else "correct"

        if label == "wrong_rule":
            while True:
                note = input("Note (required for wrong_rule, or q to save & quit): ").strip()
                if note:
                    break
                print("Please enter a note explaining why the rule is wrong.")
        else:
            note = input("Note (optional, or q to save & quit): ").strip()
        if note.lower() == "q":
            break

        df.at[idx, "my_label"] = label
        df.at[idx, "notes"] = note
        df.to_csv(CSV_PATH, index=False)
        print(f"Saved -> my_label={label}\n")

    df.to_csv(CSV_PATH, index=False)
    print("Done.")


if __name__ == "__main__":
    main()
