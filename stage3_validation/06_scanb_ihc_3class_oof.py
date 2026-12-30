# This code benchmarks Final_Panel_50 against Official_PAM50 on SCAN-B
# (GSE96058) for 3-class IHC subtyping (HR_pos, HR_neg_HER2_pos, TNBC) using
# 5-fold stratified out-of-fold Logistic Regression (GridSearchCV) and a
# z-scored Spearman Nearest-Centroid classifier, with bootstrap CIs and exact
# McNemar tests.

# File Requirements:
# (1) GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz
# (2) GSE96058-GPL11154_series_matrix.txt.gz
# (3) GSE96058-GPL18573_series_matrix.txt.gz

# Please upload these files to Colab under "data". If not downloaded, please
# refer to Repo's README.

import gzip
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
EXPR_PATH = os.path.join(
    DATA_DIR, "GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz"
)
MATRIX_PATHS = [
    os.path.join(DATA_DIR, "GSE96058-GPL11154_series_matrix.txt.gz"),
    os.path.join(DATA_DIR, "GSE96058-GPL18573_series_matrix.txt.gz"),
]
SUMMARY_OUT = os.path.join(OUTPUT_DIR, "benchmark_scanb_ihc_5fold_oof_summary.csv")
MCNEMAR_OUT = os.path.join(OUTPUT_DIR, "benchmark_scanb_ihc_5fold_oof_mcnemar.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

IHC_CLASSES = ["HR_pos", "HR_neg_HER2_pos", "TNBC"]
RANDOM_STATE = 42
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
    "ARMT1": ["ARMT1", "C6ORF211", "DCPH1"],
    "MIEN1": ["MIEN1", "C17ORF37"],
    "CCDC170": ["CCDC170", "C6ORF97"],
    "CTSV": ["CTSV", "CTSL2"],
    "SGO1": ["SGO1", "SGOL1"],
    "HASPIN": ["HASPIN", "GSG2"],
    "DRAIC": ["DRAIC", "LOC145837", "LOC647946"],
    "ORC6": ["ORC6", "ORC6L"],
    "NDC80": ["NDC80", "KNTC2"],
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


def parse_scanb_ihc_labels(matrix_paths):
    records = {}
    for path in matrix_paths:
        titles, chars = [], []
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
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
    print("Parsing SCAN-B IHC metadata...")
    ihc_meta = parse_scanb_ihc_labels(MATRIX_PATHS)

    print("Loading SCAN-B expression matrix...")
    expr = pd.read_csv(EXPR_PATH, index_col=0)
    expr = expr.loc[:, ~expr.columns.str.contains("repl", case=False)]
    common_ids = expr.columns.intersection(ihc_meta.index)
    X_all = expr[common_ids].T.apply(pd.to_numeric, errors="coerce")
    y_all = ihc_meta.loc[common_ids, "IHC_3class"].to_numpy()

    print(f"Loaded SCAN-B 3-Class IHC: n = {len(y_all)} samples")
    print(pd.Series(y_all).value_counts().to_string())

    outer_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    panels = {
        "Final_Panel_50": FINAL_PANEL_50,
        "Official_PAM50": OFFICIAL_PAM50,
    }

    oof_preds = {}
    summary_rows = []

    for panel_name, gene_list in panels.items():
        cols = resolve_panel_columns(X_all.columns, gene_list, panel_name)
        X_panel = X_all[cols].to_numpy(dtype=float)
        gene_str = f"{len(cols)}/{len(gene_list)}"

        pred_lr = np.empty_like(y_all, dtype=object)
        pred_nc = np.empty_like(y_all, dtype=object)
        best_cs = []

        for fold, (tr_idx, va_idx) in enumerate(outer_skf.split(X_panel, y_all), 1):
            X_tr, y_tr = X_panel[tr_idx], y_all[tr_idx]
            X_va = X_panel[va_idx]

            models = build_models()
            models["LR"].fit(X_tr, y_tr)
            best_cs.append(models["LR"].best_params_["clf__C"])
            pred_lr[va_idx] = models["LR"].predict(X_va)

            models["NC_Spearman"].fit(X_tr, y_tr)
            pred_nc[va_idx] = models["NC_Spearman"].predict(X_va)

        oof_preds[(panel_name, "LR")] = pred_lr
        oof_preds[(panel_name, "NC_Spearman")] = pred_nc

        # --- Printing Output --- #
        for model_name, y_pred in [("LR", pred_lr), ("NC_Spearman", pred_nc)]:
            acc = accuracy_score(y_all, y_pred)
            bal_acc = balanced_accuracy_score(y_all, y_pred)
            ci_lo, ci_hi = bootstrap_bal_acc_ci(y_all, y_pred)
            macro_f1 = f1_score(y_all, y_pred, average="macro", zero_division=0)
            weighted_f1 = f1_score(y_all, y_pred, average="weighted", zero_division=0)
            params_note = f"Cs={best_cs}" if model_name == "LR" else "default"

            summary_rows.append({
                "Dataset": "SCAN-B 3-Class IHC (5-Fold OOF)",
                "Panel": panel_name,
                "Model": model_name,
                "Best_Params": params_note,
                "Matched_Genes": gene_str,
                "OOF_n": len(y_all),
                "Accuracy": round(acc, 4),
                "Balanced_Acc": round(bal_acc, 4), # heehee
                "BalAcc_95CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
                "Macro_F1": round(macro_f1, 4),
                "Weighted_F1": round(weighted_f1, 4),
            })

            print(f"\n--- {panel_name} | {model_name} | {params_note} ---")
            print(f"Acc={acc:.4f} | BalAcc={bal_acc:.4f} (95% CI [{ci_lo:.4f}, {ci_hi:.4f}]) | Macro-F1={macro_f1:.4f} | Weighted-F1={weighted_f1:.4f}")
            print(classification_report(y_all, y_pred, labels=IHC_CLASSES, digits=4, zero_division=0))
            cm_df = pd.DataFrame(
                confusion_matrix(y_all, y_pred, labels=IHC_CLASSES),
                index=[f"True_{c}" for c in IHC_CLASSES],
                columns=[f"Pred_{c}" for c in IHC_CLASSES],
            )
            print(cm_df.to_string())

    mcnemar_rows = []
    for model_name in ["LR", "NC_Spearman"]:
        b, c, p_val = exact_mcnemar_test(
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
