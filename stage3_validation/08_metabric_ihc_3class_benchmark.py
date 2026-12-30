# This code benchmarks Final_Panel_50 against Official_PAM50 on METABRIC for
# 3-class clinical IHC subtyping (HR_pos, HR_neg_HER2_pos, TNBC) using Logistic
# Regression (GridSearchCV) and a Spearman Nearest-Centroid classifier over a
# shared 80/20 split, with bootstrap CIs and exact McNemar tests.

# File requirements:
# (1) METABRIC.tsv.gz
# (2) METABRIC_metadata.tsv

# Run this code in the same notebook as 07_metabric_5class_benchmark.py for convenience
# Otherwise, upload these files to Colab under "data". If not downloaded, please refer to Repo's README

import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
EXPR_PATH = os.path.join(DATA_DIR, "METABRIC.tsv.gz")
META_PATH = os.path.join(DATA_DIR, "METABRIC_metadata.tsv")
SUMMARY_OUT = os.path.join(OUTPUT_DIR, "benchmark_metabric_ihc_3class_summary.csv")
MCNEMAR_OUT = os.path.join(OUTPUT_DIR, "benchmark_metabric_ihc_3class_mcnemar.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

IHC_CLASSES = ["HR_pos", "HR_neg_HER2_pos", "TNBC"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_BOOTSTRAP = 1000

FINAL_PANEL_50 = [  # Feel free to edit this list if running with a different gene panel
    "FOXC1", "SPDEF", "CCNE1", "GRB7", "FGFR4", "CDCA8", "NDC80", "EGFR",
    "ARMT1", "FOXA1", "XBP1", "RRM2", "MYBL2", "STARD3", "CENPA", "MIEN1",
    "NEK2", "FOXM1", "PHGDH", "CCDC170", "AURKA", "ESPL1", "KRT14", "KRT6B",
    "MELK", "BLVRA", "CCNB1", "CTSV", "EXO1", "CXXC5", "NUF2", "TPX2",
    "ANLN", "PPP1R1B", "BAG1", "ESR1", "CEP55", "SGO1", "SPRY2", "UBE2T",
    "MCM10", "UBE2C", "BIRC5", "HASPIN", "CENPF", "KIF2C", "PTTG1", "DRAIC",
    "RGMA", "TFF3",
]

OFFICIAL_PAM50 = [
    "UBE2T", "BIRC5", "NUF2", "CDC6", "CCNB1", "TYMS", "MYBL2", "CEP55",
    "MELK", "NDC80", "RRM2", "UBE2C", "CENPF", "PTTG1", "EXO1", "ORC6",
    "ANLN", "CCNE1", "CDC20", "MKI67", "KIF2C", "ACTR3B", "MYC", "EGFR",
    "KRT5", "PHGDH", "CDH3", "MIA", "KRT17", "FOXC1", "SFRP1", "KRT14",
    "ESR1", "SLC39A6", "BAG1", "MAPT", "PGR", "CXXC5", "MLPH", "BCL2",
    "MDM2", "NAT1", "FOXA1", "BLVRA", "MMP11", "GPR160", "FGFR4", "GRB7",
    "TMEM45B", "ERBB2",
]

GENE_ALIASES = {  # remember to update this if the above gene panels change
    "ARMT1": ["ARMT1", "C6ORF211"],
    "MIEN1": ["MIEN1", "C17ORF37"],
    "CCDC170": ["CCDC170", "C6ORF97"],
    "CTSV": ["CTSV", "CTSL2"],
    "SGO1": ["SGO1", "SGOL1"],
    "HASPIN": ["HASPIN", "GSG2"],
    "DRAIC": ["DRAIC", "LOC647946"],
    "ORC6": ["ORC6", "ORC6L"],
}


def resolve_panel_columns(available_cols, target_panel, panel_name):
    col_map = {str(c).strip().upper(): c for c in available_cols}
    matched, missing = [], []
    for gene in target_panel:
        candidates = GENE_ALIASES.get(gene.upper(), [gene.upper()])
        found = next((col_map[cand] for cand in candidates if cand in col_map), None)
        if found is not None:
            matched.append(found)
        else:
            missing.append(gene)
    extra = f" | Missing: {missing}" if missing else ""
    print(f"  [{panel_name}] Matched {len(matched)}/{len(target_panel)} genes{extra}")
    return matched


def normalize_status(val, pos_tokens, neg_tokens):
    if pd.isna(val):
        return None
    s = str(val).strip().upper()
    if s in pos_tokens:
        return "POS"
    if s in neg_tokens:
        return "NEG"
    return None


def harmonize_ihc_3class(meta_df):
    er_col = next((c for c in ["ER_IHC", "ER_STATUS", "ER"] if c in meta_df.columns), None)
    pr_col = next((c for c in ["PR_STATUS", "PR_IHC", "PR"] if c in meta_df.columns), None)
    her2_col = next((c for c in ["HER2_STATUS", "HER2_IHC", "HER2_SNP6", "HER2"] if c in meta_df.columns), None)

    print(f"  IHC columns detected -> ER: {er_col} | PR: {pr_col} | HER2: {her2_col}")
    if er_col is None or her2_col is None:
        raise ValueError(f"Required ER/HER2 columns not found. Available: {list(meta_df.columns)}")

    er_pos = {"POSITIVE", "POSITVE", "POS", "1", "1.0", "ER+", "POSITIVE (IHC)"} # "POSITVE" matches raw typo in METABRIC_metadata.tsv
    er_neg = {"NEGATIVE", "NEG", "0", "0.0", "ER-", "NEGATIVE (IHC)"}
    her2_pos = {"POSITIVE", "POS", "1", "1.0", "HER2+", "GAIN", "AMP", "AMPLIFIED"}
    her2_neg = {"NEGATIVE", "NEG", "0", "0.0", "HER2-", "NEUTRAL", "LOSS", "NORMAL"}

    labels = []
    for _, row in meta_df.iterrows():
        er = normalize_status(row[er_col], er_pos, er_neg)
        pr = normalize_status(row[pr_col], er_pos, er_neg) if pr_col is not None else None
        her2 = normalize_status(row[her2_col], her2_pos, her2_neg)

        if er == "POS" or pr == "POS":
            labels.append("HR_pos")
        elif er == "NEG" and (pr_col is None or pr == "NEG"):
            if her2 == "POS":
                labels.append("HR_neg_HER2_pos")
            elif her2 == "NEG":
                labels.append("TNBC")
            else:
                labels.append(None)
        else:
            labels.append(None)

    return pd.Series(labels, index=meta_df.index, name="IHC_3CLASS").dropna()


# --- Spearman Nearest-Centroid --- #
class CorrelationNearestCentroid(BaseEstimator, ClassifierMixin):
    def __init__(self, method="spearman", centroid_stat="median"):
        self.method = method
        self.centroid_stat = centroid_stat

    def _row_corr(self, A, B):
        if self.method == "spearman":
            A = np.apply_along_axis(rankdata, 1, A)
            B = np.apply_along_axis(rankdata, 1, B)
        A_c = A - A.mean(axis=1, keepdims=True)
        B_c = B - B.mean(axis=1, keepdims=True)
        A_norm = np.where(np.linalg.norm(A_c, axis=1, keepdims=True) == 0, 1e-12, np.linalg.norm(A_c, axis=1, keepdims=True))
        B_norm = np.where(np.linalg.norm(B_c, axis=1, keepdims=True) == 0, 1e-12, np.linalg.norm(B_c, axis=1, keepdims=True))
        return (A_c @ B_c.T) / (A_norm @ B_norm.T)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.train_medians_ = np.nanmedian(X, axis=0)
        X_imp = np.where(np.isnan(X), self.train_medians_, X)
        self.gene_mean_ = X_imp.mean(axis=0)
        self.gene_std_ = np.where(X_imp.std(axis=0) == 0, 1e-12, X_imp.std(axis=0))
        X_z = (X_imp - self.gene_mean_) / self.gene_std_
        centroids = [
            np.median(X_z[y == cls], axis=0) if self.centroid_stat == "median" else np.mean(X_z[y == cls], axis=0)
            for cls in self.classes_
        ]
        self.centroids_ = np.vstack(centroids)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        X_imp = np.where(np.isnan(X), self.train_medians_, X)
        X_z = (X_imp - self.gene_mean_) / self.gene_std_
        return self.classes_[np.argmax(self._row_corr(X_z, self.centroids_), axis=1)]


# --- Logistic Regression --- #
def build_models():
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    lr_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    return {
        "LR": GridSearchCV(
            lr_pipe,
            param_grid={"clf__C": [0.1, 1.0, 10.0]},
            scoring="balanced_accuracy",
            cv=inner_cv,
            n_jobs=-1,
        ),
        "NC_Spearman": CorrelationNearestCentroid(method="spearman", centroid_stat="median"),
    }


def bootstrap_bal_acc_ci(y_true, y_pred, n_boot=N_BOOTSTRAP, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    scores = [
        balanced_accuracy_score(y_true[idx], y_pred[idx])
        for idx in (rng.integers(0, n, size=n) for _ in range(n_boot))
    ]
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def exact_mcnemar_test(y_true, pred_a, pred_b):
    ca = np.asarray(pred_a) == np.asarray(y_true)
    cb = np.asarray(pred_b) == np.asarray(y_true)
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    p_val = 1.0 if (b + c) == 0 else float(binomtest(min(b, c), n=b + c, p=0.5).pvalue)
    return b, c, p_val


def main():
    print("Loading METABRIC_metadata.tsv ...")
    meta = pd.read_csv(META_PATH, sep="\t", low_memory=False)
    meta["Sample_ID"] = meta["Sample_ID"].astype(str).str.strip()
    meta = meta.drop_duplicates(subset=["Sample_ID"]).set_index("Sample_ID")

    y_all = harmonize_ihc_3class(meta)

    print("Loading METABRIC.tsv.gz (may take ~10-20s) ...")
    expr_raw = pd.read_csv(EXPR_PATH, sep="\t", low_memory=False)
    drop_cols = [
        c for c in ["Dataset_ID", "Entrez_Gene_ID", "HGNC_Symbol", "Ensembl_Gene_ID", "Chromosome", "Gene_Biotype"]
        if c in expr_raw.columns
    ]
    expr_genes = expr_raw["HGNC_Symbol"].astype(str).str.strip().str.upper()
    expr_vals = expr_raw.drop(columns=drop_cols).apply(pd.to_numeric, errors="coerce")

    valid_mask = expr_genes.notna() & (~expr_genes.isin(["", "NAN", "NONE"]))
    expr_genes = expr_genes.loc[valid_mask].copy()
    expr_vals = expr_vals.loc[valid_mask].copy()

    iqr = (expr_vals.quantile(0.75, axis=1) - expr_vals.quantile(0.25, axis=1)).dropna()
    expr_vals = expr_vals.loc[iqr.index]
    expr_genes = expr_genes.loc[iqr.index]

    best_idx = (
        pd.DataFrame({"gene": expr_genes.values, "iqr": iqr.values}, index=iqr.index)
        .groupby("gene")["iqr"]
        .idxmax()
        .dropna()
        .values
    )

    X_all = expr_vals.loc[best_idx].copy()
    X_all.index = expr_genes.loc[best_idx].values
    X_all = X_all.T
    X_all.index = X_all.index.astype(str).str.strip()

    common_samples = X_all.index.intersection(y_all.index)
    X_df = X_all.loc[common_samples].copy()
    y_series = y_all.loc[common_samples].copy()

    print(f"\nLoaded METABRIC (3-class harmonized IHC): {X_df.shape[0]} samples x {X_df.shape[1]} unique genes")
    print(y_series.value_counts().to_string())

    idx_train, idx_test = train_test_split(
        X_df.index, test_size=TEST_SIZE, stratify=y_series, random_state=RANDOM_STATE
    )
    y_train, y_test = y_series.loc[idx_train], y_series.loc[idx_test]
    print(f"\n80/20 split -> Train: {len(idx_train)} | Test: {len(idx_test)}")

    panels = {"Final_Panel_50": FINAL_PANEL_50, "Official_PAM50": OFFICIAL_PAM50}
    summary_rows, preds_store = [], {}

    for panel_name, gene_list in panels.items():
        cols = resolve_panel_columns(X_df.columns, gene_list, panel_name)
        X_train = X_df.loc[idx_train, cols].copy()
        X_test = X_df.loc[idx_test, cols].copy()

        for model_name, model in build_models().items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            preds_store[(model_name, panel_name)] = y_pred

            best_params = model.best_params_ if hasattr(model, "best_params_") else "default"
            acc = accuracy_score(y_test, y_pred)
            bal_acc = balanced_accuracy_score(y_test, y_pred)
            ci_lo, ci_hi = bootstrap_bal_acc_ci(y_test, y_pred)
            macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
            weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

            summary_rows.append({
                "Dataset": "METABRIC (IHC_3CLASS)",
                "Panel": panel_name,
                "Model": model_name,
                "Best_Params": str(best_params),
                "Matched_Genes": f"{len(cols)}/{len(gene_list)}",
                "Test_n": len(y_test),
                "Accuracy": round(acc, 4),
                "Balanced_Acc": round(bal_acc, 4),
                "BalAcc_95CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
                "Macro_F1": round(macro_f1, 4),
                "Weighted_F1": round(weighted_f1, 4),
            })

            # --- Printing Output --- #
            print(f"\n--- {panel_name} | {model_name} | Best={best_params} ---")
            print(f"Acc={acc:.4f} | BalAcc={bal_acc:.4f} (95% CI [{ci_lo:.4f}, {ci_hi:.4f}]) | Macro-F1={macro_f1:.4f} | Weighted-F1={weighted_f1:.4f}")
            print(classification_report(y_test, y_pred, labels=IHC_CLASSES, digits=4, zero_division=0))
            cm_df = pd.DataFrame(
                confusion_matrix(y_test, y_pred, labels=IHC_CLASSES),
                index=[f"True_{c}" for c in IHC_CLASSES],
                columns=[f"Pred_{c}" for c in IHC_CLASSES],
            )
            print(cm_df.to_string())

    mcnemar_rows = []
    for model_name in ["LR", "NC_Spearman"]:
        b, c, p_val = exact_mcnemar_test(
            y_test,
            preds_store[(model_name, "Final_Panel_50")],
            preds_store[(model_name, "Official_PAM50")],
        )
        mcnemar_rows.append({
            "Dataset": "METABRIC (IHC_3CLASS)",
            "Model": model_name,
            "Final50_Right_PAM50_Wrong": b,
            "Final50_Wrong_PAM50_Right": c,
            "Discordant_n": b + c,
            "Exact_McNemar_p": round(p_val, 5),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_mcnemar = pd.DataFrame(mcnemar_rows)

    print("\nSummary:")
    print(df_summary.to_string(index=False))
    print("\nExact McNemar test:")
    print(df_mcnemar.to_string(index=False))

    df_summary.to_csv(SUMMARY_OUT, index=False)
    df_mcnemar.to_csv(MCNEMAR_OUT, index=False)
    print(f"\nSaved: {SUMMARY_OUT}, {MCNEMAR_OUT}")


if __name__ == "__main__":
    main()
