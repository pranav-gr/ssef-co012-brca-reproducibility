# This code ranks genes lexicographically from `data/scores_final.csv` in priority order (CAT A → CAT B → CAT C → CAT D), prints the Top 50 panel and flags
# any cutoff ties, and logs genes with missing scores.

# File Requirements:
# (1) scores_final.csv (with Gene name in column 1 and headers: CAT A, CAT B, CAT C, CAT D - refer to README for template)

import os
import pandas as pd

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
INPUT_CSV = os.path.join(DATA_DIR, "scores_final.csv")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "lex_ranked_final.csv")
SKIPPED_CSV = os.path.join(OUTPUT_DIR, "lex_skipped_genes.csv")

PRIORITY_COLS = ["CAT A", "CAT B", "CAT C", "CAT D"]
OPTIONAL_TIEBREAKER_COL = None  # e.g., "Mean Importance", or None to break ties A->Z
TOP_N_PANEL = 50

os.makedirs(OUTPUT_DIR, exist_ok=True)


def fmt_num(x):
    return str(int(x)) if float(x).is_integer() else f"{x:.3f}"


def main():
    df = pd.read_csv(INPUT_CSV, dtype=str).fillna("")
    df.columns = [c.strip() for c in df.columns]
    gene_col = df.columns[0]

    for col in PRIORITY_COLS:
        if col not in df.columns:
            raise ValueError(f"Header '{col}' not found. Found: {list(df.columns)}")
    if OPTIONAL_TIEBREAKER_COL and OPTIONAL_TIEBREAKER_COL not in df.columns:
        raise ValueError(f"Tiebreaker header '{OPTIONAL_TIEBREAKER_COL}' not found.")

    records = []
    skipped = []

    for _, row in df.iterrows():
        gene_name = str(row[gene_col]).strip()
        if gene_name == "SKIPPED GENES (MISSING VALUES)":
            break
        if not gene_name:
            continue

        scores = {}
        missing_cats = []
        for col in PRIORITY_COLS:
            raw_val = str(row[col]).strip()
            if raw_val == "":
                missing_cats.append(col)
                scores[col] = None
            else:
                try:
                    scores[col] = float(raw_val)
                except ValueError:
                    missing_cats.append(col)
                    scores[col] = None

        if missing_cats:
            skipped.append({"Gene": gene_name, "Missing Categories": ", ".join(missing_cats)})
            continue

        entry = {"Gene": gene_name, **scores}
        if OPTIONAL_TIEBREAKER_COL:
            raw_tie = str(row[OPTIONAL_TIEBREAKER_COL]).strip()
            try:
                entry[OPTIONAL_TIEBREAKER_COL] = float(raw_tie) if raw_tie != "" else 0.0
            except ValueError:
                entry[OPTIONAL_TIEBREAKER_COL] = 0.0
        records.append(entry)

    sort_cols = list(PRIORITY_COLS)
    sort_asc = [False] * len(PRIORITY_COLS)
    if OPTIONAL_TIEBREAKER_COL:
        sort_cols.append(OPTIONAL_TIEBREAKER_COL)
        sort_asc.append(False)
    sort_cols.append("Gene")
    sort_asc.append(True)

    ranked_df = pd.DataFrame(records)
    if not ranked_df.empty:
        ranked_df = ranked_df.sort_values(by=sort_cols, ascending=sort_asc).reset_index(drop=True)
        ranked_df.insert(0, "Lex Rank", ranked_df.index + 1)
        ranked_df["Score Profile (A,B,C,D)"] = ranked_df.apply(
            lambda r: f"({', '.join(fmt_num(r[c]) for c in PRIORITY_COLS)})", axis=1
        )
        ranked_df[f"In Top {TOP_N_PANEL}"] = ranked_df["Lex Rank"].apply(
            lambda r: "YES" if r <= TOP_N_PANEL else "NO"
        )

        boundary_ties = pd.DataFrame()
        cutoff_profile = None
        if len(ranked_df) > TOP_N_PANEL:
            cutoff_profile = ranked_df.loc[TOP_N_PANEL - 1, "Score Profile (A,B,C,D)"]
            if cutoff_profile == ranked_df.loc[TOP_N_PANEL, "Score Profile (A,B,C,D)"]:
                boundary_ties = ranked_df[ranked_df["Score Profile (A,B,C,D)"] == cutoff_profile]

    print(f"Lexicographically ranked genes: {len(ranked_df)} / {len(ranked_df) + len(skipped)}")
    print("Sort order:", " -> ".join(PRIORITY_COLS), "(highest first)")
    print(f"Tiebreaker: {OPTIONAL_TIEBREAKER_COL} (desc), then Gene (A->Z)\n" if OPTIONAL_TIEBREAKER_COL else "Tiebreaker: Gene (A->Z)\n")

    if ranked_df.empty:
        print("No genes with complete scores found.")
    else:
        print(f"Top {TOP_N_PANEL} preview:")
        print(ranked_df.head(TOP_N_PANEL).to_string(index=False))

        if not boundary_ties.empty:
            print(f"\nCUTOFF TIE ALERT: Multiple genes share profile {cutoff_profile} at Rank {TOP_N_PANEL}:")
            print(boundary_ties[["Lex Rank", "Gene", "Score Profile (A,B,C,D)", f"In Top {TOP_N_PANEL}"]].to_string(index=False))
            print("Consider breaking this tie with OPTIONAL_TIEBREAKER_COL.")

    print(f"\nSkipped genes (missing values): {len(skipped)}")
    for item in skipped:
        print(f"- {item['Gene']} (missing: {item['Missing Categories']})")

    ranked_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved: {OUTPUT_CSV}")
    if skipped:
        pd.DataFrame(skipped).to_csv(SKIPPED_CSV, index=False)
        print(f"Saved: {SKIPPED_CSV}")


if __name__ == "__main__":
    main()
