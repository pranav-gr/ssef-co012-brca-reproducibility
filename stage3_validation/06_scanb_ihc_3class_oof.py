# This code benchmarks Final_Panel_50 against Official_PAM50 on SCAN-B
# (GSE96058) for 3-class IHC subtyping (HR_pos, HR_neg_HER2_pos, TNBC) using
# 5-fold stratified out-of-fold Logistic Regression (GridSearchCV) and a
# Spearman Nearest-Centroid classifier, with bootstrap CIs and exact McNemar
# tests.

# File requirements:
# (1) GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz
# (2) GSE96058-GPL11154_series_matrix.txt.gz
# (3) GSE96058-GPL18573_series_matrix.txt.gz

# Run this code in the same notebook as 05_scanb_5class_benchmark.py for convenience
# Otherwise, uploadd these files to Colab under "data". If not downloaded, please refer to Repo's README

import gzip
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
EXPR_PATH = os.path.join(DATA_DIR, "GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz")
MATRIX_PATHS = [
    os.path.join(DATA_DIR, "GSE96058-GPL11154_series_matrix.txt.gz"),
    os.path.join(DATA_DIR, "GSE96058-GPL18573_series_matrix.txt.gz"),
]
SUMMARY_OUT = os.path.join(OUTPUT_DIR, "benchmark_scanb_ihc_5fold_oof_summary.csv")
MCNEMAR_OUT = os.path.join(OUTPUT_DIR, "benchmark_scanb_ihc_5fold_oof_mcnemar.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

FINAL_PANEL_50 = [  # Feel free to edit this list if running with a different gene panel
    "FOXC1", "CCNE1", "GRB7", "FGFR4", "CDCA8", "NDC80", "EGFR", "ARMT1",
    "FOXA1", "XBP1", "RRM2", "MYBL2", "CENPA", "NEK2", "FOXM1", "MIEN1",
    "SPDEF", "STARD3", "AURKA", "ESPL1", "CCDC170", "KRT14", "KRT6B", "MELK",
    "BLVRA", "CCNB1", "PHGDH", "CTSV", "EXO1", "CXXC5", "NUF2", "TPX2",
    "ANLN", "PPP1R1B", "BAG1", "CEP55", "SPRY2", "UBE2T", "MCM10", "UBE2C",
    "BIRC5", "CENPF", "HASPIN", "KIF2C", "PTTG1", "RGMA", "MAPT", "DRAIC",
    "ESR1", "SLC39A6",
]

OFFICIAL_PAM50 = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2",
    "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C",
    "KNTC2", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK", "MIA",
    "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2",
    "ORC6", "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B",
    "TYMS", "UBE2C", "UBE2T",
]
# NDC80 is the HGNC alias for KNTC2; deduplicate to 50 genes
OFFICIAL_PAM50 = [g for g in OFFICIAL_PAM50 if g != "KNTC2"]

ALIAS_MAP = {  # remember to update this if the above gene panels change
    "ARMT1": ["C6orf211", "DCPH1"],
    "MIEN1": ["C17orf37"],
    "CCDC170": ["C6orf97"],
    "CTSV": ["CTSL2"],
    "HASPIN": ["GSG2"],
    "DRAIC": ["LOC145837"],
    "NDC80": ["KNTC2"],
}


# --- Spearman Nearest-Centroid --- #
class CorrelationNearestCentroid(BaseEstimator, ClassifierMixin):
    def __init__(self, method="spearman", centroid_stat="median"):
        self.method = method
        self.centroid_stat = centroid_stat

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if self.centroid_stat == "median":
            self.centroids_ = np.vstack(
                [np.nanmedian(X[y == c], axis=0) for c in self.classes_]
            )
        else:
            self.centroids_ = np.vstack(
                [np.nanmean(X[y == c], axis=0) for c in self.classes_]
            )
        return self

    def _rank_rows(self, A):
        return pd.DataFrame(A).rank(axis=1, method="average").to_numpy()

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if self.method == "spearman":
            Xr = self._rank_rows(X)
            Cr = self._rank_rows(self.centroids_)
        else:
            Xr, Cr = X, self.centroids_

        Xr = Xr - Xr.mean(axis=1, keepdims=True)
        Cr = Cr - Cr.mean(axis=1, keepdims=True)
        Xn = np.linalg.norm(Xr, axis=1, keepdims=True)
        Cn = np.linalg.norm(Cr, axis=1, keepdims=True)
        sims = (Xr @ Cr.T) / (Xn @ Cn.T + 1e-12)
        return self.classes_[np.argmax(sims, axis=1)]


def parse_scanb_ihc_labels(matrix_paths):
    records = {}
    for path in matrix_paths:
        titles, chars = [], []
        with gzip.open(path, "rt", errors="replace") as f:
            for line in f:
                if line.startswith("!Sample_title"):
                    titles = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_characteristics_ch1"):
                    row = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                    chars.append(row)
                elif line.startswith("!series_matrix_table_begin"):
                    break
        for i, sample_id in enumerate(titles):
            d = {}
            for row in chars:
                if i < len(row) and ":" in row[i]:
                    k, v = row[i].split(":", 1)
                    d[k.strip().lower()] = v.strip()
            records[sample_id] = d

    meta = pd.DataFrame.from_dict(records, orient="index")

    def to_ihc3(r):
        er = str(r.get("er status", r.get("er_status", ""))).strip()
        pr = str(r.get("pgr status", r.get("pgr_status", ""))).strip()
        her2 = str(r.get("her2 status", r.get("her2_status", ""))).strip()
        if er not in {"0", "1"} or pr not in {"0", "1"} or her2 not in {"0", "1"}:
            return np.nan
        if er == "1" or pr == "1":
            return "HR_pos"
        elif her2 == "1":
            return "HR_neg_HER2_pos"
        else:
            return "TNBC"

    meta["IHC_3class"] = meta.apply(to_ihc3, axis=1)
    return meta.dropna(subset=["IHC_3class"])


def resolve_panel_cols(panel_genes, available_cols):
    col_set = set(available_cols)
    matched, missing = [], []
    for g in panel_genes:
        if g in col_set:
            matched.append(g)
        else:
            alt = next((a for a in ALIAS_MAP.get(g, []) if a in col_set), None)
            if alt:
                matched.append(alt)
            else:
                missing.append(g)
    return matched, missing

def bootstrap_bal_acc_ci(y_true, y_pred, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[b] = balanced_accuracy_score(y_true[idx], y_pred[idx])
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return f"[{lo:.4f}, {hi:.4f}]"


def exact_mcnemar(y_true, pred_final50, pred_pam50):
    c_f = pred_final50 == y_true
    c_p = pred_pam50 == y_true
    b = int(np.sum(c_f & ~c_p))
    c = int(np.sum(~c_f & c_p))
    disc = b + c
    p = 1.0 if disc == 0 else binomtest(b, disc, p=0.5, alternative="two-sided").pvalue
    return b, c, disc, p


def main():
    print("Parsing SCAN-B IHC metadata...")
    ihc_meta = parse_scanb_ihc_labels(MATRIX_PATHS)

    print("Loading SCAN-B expression matrix...")
    expr = pd.read_csv(EXPR_PATH, index_col=0)
    # Keep unique primary samples (drop technical replicates ending in 'repl')
    expr = expr.loc[:, ~expr.columns.str.contains("repl", case=False)]
    common_ids = expr.columns.intersection(ihc_meta.index)
    X_all = expr[common_ids].T
    y_all = ihc_meta.loc[common_ids, "IHC_3class"].to_numpy()

    print(f"Loaded SCAN-B 3-Class IHC: n = {len(y_all)} samples")
    print(pd.Series(y_all).value_counts().to_string())

    outer_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    panels = {
        "Final_Panel_50": FINAL_PANEL_50,
        "Official_PAM50": OFFICIAL_PAM50,
    }

    oof_preds = {}
    summary_rows = []
    labels_order = ["HR_pos", "HR_neg_HER2_pos", "TNBC"]

    for panel_name, gene_list in panels.items():
        cols, missing = resolve_panel_cols(gene_list, X_all.columns)
        X_panel = X_all[cols].to_numpy(dtype=float)
        gene_str = f"{len(cols)}/{len(gene_list)}"
        print(f"\n[{panel_name}] Matched {gene_str} genes | Missing: {missing}")

        pred_lr = np.empty_like(y_all, dtype=object)
        pred_nc = np.empty_like(y_all, dtype=object)
        best_cs = []

        for fold, (tr_idx, va_idx) in enumerate(outer_skf.split(X_panel, y_all), 1):
            X_tr, y_tr = X_panel[tr_idx], y_all[tr_idx]
            X_va = X_panel[va_idx]

            # --- Logistic Regression --- #
            pipe_lr = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(
                    class_weight="balanced", max_iter=5000, random_state=42
                )),
            ])
            gs = GridSearchCV(
                pipe_lr,
                param_grid={"clf__C": [0.1, 1.0, 10.0]},
                cv=5,
                scoring="balanced_accuracy",
                n_jobs=-1,
            )
            gs.fit(X_tr, y_tr)
            best_cs.append(gs.best_params_["clf__C"])
            pred_lr[va_idx] = gs.predict(X_va)

            imp_nc = SimpleImputer(strategy="median")
            X_tr_imp = imp_nc.fit_transform(X_tr)
            X_va_imp = imp_nc.transform(X_va)
            nc = CorrelationNearestCentroid(method="spearman", centroid_stat="median")
            nc.fit(X_tr_imp, y_tr)
            pred_nc[va_idx] = nc.predict(X_va_imp)

        oof_preds[(panel_name, "LR")] = pred_lr
        oof_preds[(panel_name, "NC_Spearman")] = pred_nc

        # --- Printing Output --- #
        for model_name, y_pred in [("LR", pred_lr), ("NC_Spearman", pred_nc)]:
            acc = accuracy_score(y_all, y_pred)
            bal = balanced_accuracy_score(y_all, y_pred)
            ci = bootstrap_bal_acc_ci(y_all, y_pred)
            mf1 = f1_score(y_all, y_pred, average="macro")
            wf1 = f1_score(y_all, y_pred, average="weighted")
            params_note = f"Cs={best_cs}" if model_name == "LR" else "default"

            summary_rows.append({
                "Dataset": "SCAN-B 3-Class IHC (5-Fold OOF)",
                "Panel": panel_name,
                "Model": model_name,
                "Best_Params": params_note,
                "Genes": gene_str,
                "OOF_n": len(y_all),
                "Accuracy": round(acc, 4),
                "Balanced_Acc": round(bal, 4), # heehee
                "BalAcc_95CI": ci,
                "Macro_F1": round(mf1, 4),
                "Weighted_F1": round(wf1, 4),
            })

            print(f"\n--- {panel_name} | {model_name} | {params_note} ---")
            print(
                f"Acc={acc:.4f} | BalAcc={bal:.4f} (95% CI {ci}) | "
                f"Macro-F1={mf1:.4f} | Weighted-F1={wf1:.4f}"
            )
            print(classification_report(y_all, y_pred, labels=labels_order, digits=4))
            cm = confusion_matrix(y_all, y_pred, labels=labels_order)
            print(pd.DataFrame(
                cm,
                index=[f"True_{l}" for l in labels_order],
                columns=[f"Pred_{l}" for l in labels_order],
            ))

    summary_df = pd.DataFrame(summary_rows)
    mcnemar_rows = []
    for model_name in ["LR", "NC_Spearman"]:
        b, c, disc, p = exact_mcnemar(
            y_all,
            oof_preds[("Final_Panel_50", model_name)],
            oof_preds[("Official_PAM50", model_name)],
        )
        mcnemar_rows.append({
            "Dataset": "SCAN-B 3-Class IHC (5-Fold OOF)",
            "Model": model_name,
            "OOF_n": len(y_all),
            "Final50_Right_PAM50_Wrong": b,
            "Final50_Wrong_PAM50_Right": c,
            "Discordant_n": disc,
            "Exact_McNemar_p": round(p, 5),
        })

    mcnemar_df = pd.DataFrame(mcnemar_rows)

    print("\nSummary:")
    print(summary_df.to_string(index=False))
    print("\nExact McNemar test:")
    print(mcnemar_df.to_string(index=False))

    summary_df.to_csv(SUMMARY_OUT, index=False)
    mcnemar_df.to_csv(MCNEMAR_OUT, index=False)
    print(f"\nSaved: {SUMMARY_OUT}, {MCNEMAR_OUT}")


if __name__ == "__main__":
    main()
