# This code runs 5-fold stratified cross-validation on TCGA-BRCA expression data using Random Forest and Logistic Regression to 
# output out-of-fold metrics and top gene rankings.

# Required Files:
# (1) HiseqV2.gz
# (2) pam50_patient_data - pam50_patient_data.csv
# (3) have_fun.jpg (just kidding)

# Please upload these files to Colab under "data". If not downloaded, please refer to Repo's README

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

DATA_DIR = "data"
OUTPUT_DIR = "outputs"
LABELS_PATH = os.path.join(DATA_DIR, "pam50_patient_data - pam50_patient_data.csv")
EXPR_PATH = os.path.join(DATA_DIR, "HiSeqV2.gz")

os.makedirs(OUTPUT_DIR, exist_ok=True)

labels_df = pd.read_csv(LABELS_PATH)[["sample_id", "PAM50_subtype"]].dropna()
labels_df = labels_df[labels_df["PAM50_subtype"].astype(str).str.strip() != ""]
labels_df = labels_df.set_index("sample_id")

raw_genes = pd.read_csv(EXPR_PATH, sep="\t", index_col=0).T
merged = labels_df.join(raw_genes, how="inner")
X = merged.drop(columns=["PAM50_subtype"])
y = merged["PAM50_subtype"]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf_sum, lr_sum, rf_freq, lr_freq = {}, {}, {}, {}
rf_fold_imp, lr_fold_imp = {}, {}
rf_fold_rank, lr_fold_rank = {}, {}
fold_metrics = []
oof_true, oof_rf, oof_lr = [], [], []

for fold, (tr, te) in enumerate(skf.split(X, y), 1):
    imp = SimpleImputer(strategy="median")
    X_tr = imp.fit_transform(X.iloc[tr])
    X_te = imp.transform(X.iloc[te])
    y_tr, y_te = y.iloc[tr], y.iloc[te]

    # Random Forest pipeline
    vf_rf = VarianceThreshold(threshold=0.5)
    X_tr_v05 = vf_rf.fit_transform(X_tr)
    X_te_v05 = vf_rf.transform(X_te)
    cols_v05 = X.columns[vf_rf.get_support()]

    skb = SelectKBest(f_classif, k=500)
    X_tr_rf = skb.fit_transform(X_tr_v05, y_tr)
    X_te_rf = skb.transform(X_te_v05)
    rf_cols = cols_v05[skb.get_support()]

    rf = RandomForestClassifier(
        n_estimators=500,
        max_features=0.2,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42 + fold,
        n_jobs=-1,
    )
    rf.fit(X_tr_rf, y_tr)
    pred_rf = rf.predict(X_te_rf)

    s_rf = pd.Series(rf.feature_importances_, index=rf_cols).sort_values(ascending=False)
    ranks_rf = pd.Series(np.arange(1, len(s_rf) + 1), index=s_rf.index)
    for g in s_rf.head(50).index:
        rf_freq[g] = rf_freq.get(g, 0) + 1
    for g, v in s_rf.items():
        rf_sum[g] = rf_sum.get(g, 0.0) + v / 5.0
        rf_fold_imp.setdefault(g, {})[f"F{fold}_Imp"] = v
        rf_fold_rank.setdefault(g, {})[f"F{fold}_Rank"] = int(ranks_rf[g])

    # Logistic Regression pipeline
    vf_lr = VarianceThreshold(threshold=1.0)
    X_tr_v1 = vf_lr.fit_transform(X_tr)
    X_te_v1 = vf_lr.transform(X_te)
    lr_cols = X.columns[vf_lr.get_support()]

    scaler = StandardScaler()
    X_tr_lr = scaler.fit_transform(X_tr_v1)
    X_te_lr = scaler.transform(X_te_v1)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_tr_lr, y_tr)
    pred_lr = lr.predict(X_te_lr)

    s_lr = pd.Series(np.mean(np.abs(lr.coef_), axis=0), index=lr_cols).sort_values(ascending=False)
    ranks_lr = pd.Series(np.arange(1, len(s_lr) + 1), index=s_lr.index)
    for g in s_lr.head(50).index:
        lr_freq[g] = lr_freq.get(g, 0) + 1
    for g, v in s_lr.items():
        lr_sum[g] = lr_sum.get(g, 0.0) + v / 5.0
        lr_fold_imp.setdefault(g, {})[f"F{fold}_Imp"] = v
        lr_fold_rank.setdefault(g, {})[f"F{fold}_Rank"] = int(ranks_lr[g])

    fold_metrics.append({
        "Fold": fold,
        "n_val": len(y_te),
        "LR_genes": len(lr_cols),
        "RF_Acc": accuracy_score(y_te, pred_rf),
        "RF_BalAcc": balanced_accuracy_score(y_te, pred_rf),
        "RF_MacroF1": f1_score(y_te, pred_rf, average="macro"),
        "LR_Acc": accuracy_score(y_te, pred_lr),
        "LR_BalAcc": balanced_accuracy_score(y_te, pred_lr),
        "LR_MacroF1": f1_score(y_te, pred_lr, average="macro"),
    })
    oof_true.extend(y_te)
    oof_rf.extend(pred_rf)
    oof_lr.extend(pred_lr)


def build_table(freq, mean_imp, f_imp, f_rank):
    df = pd.DataFrame({
        "Top50_Folds": pd.Series(freq),
        "MeanImp": pd.Series(mean_imp),
    }).fillna({"Top50_Folds": 0})
    df["Top50_Folds"] = df["Top50_Folds"].astype(int)
    df = df.join(pd.DataFrame.from_dict(f_rank, orient="index"))
    df = df.join(pd.DataFrame.from_dict(f_imp, orient="index"))
    df = df.sort_values(by=["Top50_Folds", "MeanImp"], ascending=[False, False])
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df

# ai check

rf_df = build_table(rf_freq, rf_sum, rf_fold_imp, rf_fold_rank)
lr_df = build_table(lr_freq, lr_sum, lr_fold_imp, lr_fold_rank)
metrics_df = pd.DataFrame(fold_metrics)

print("Per-fold metrics:")
print(metrics_df.to_string(index=False))
print(
    f"\nOOF RF | Acc: {accuracy_score(oof_true, oof_rf):.4f} "
    f"BalAcc: {balanced_accuracy_score(oof_true, oof_rf):.4f} "
    f"MacroF1: {f1_score(oof_true, oof_rf, average='macro'):.4f}"
)
print(
    f"OOF LR | Acc: {accuracy_score(oof_true, oof_lr):.4f} "
    f"BalAcc: {balanced_accuracy_score(oof_true, oof_lr):.4f} "
    f"MacroF1: {f1_score(oof_true, oof_lr, average='macro'):.4f}"
)

cols_to_show = ["Rank", "Top50_Folds", "MeanImp", "F1_Rank", "F2_Rank", "F3_Rank", "F4_Rank", "F5_Rank"]
print("\nRF Top 50:")
print(rf_df.head(50)[cols_to_show].to_string())
print("\nLR Top 50:")
print(lr_df.head(50)[cols_to_show].to_string())

metrics_df.to_csv(os.path.join(OUTPUT_DIR, "stage1_fold_metrics.csv"), index=False)
rf_df.to_csv(os.path.join(OUTPUT_DIR, "rf_5fold_rankings.csv"))
lr_df.to_csv(os.path.join(OUTPUT_DIR, "lr_5fold_rankings.csv"))
print(f"\nSaved outputs to {OUTPUT_DIR}/")
