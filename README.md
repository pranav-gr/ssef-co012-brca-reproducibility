# ssef-co012-brca-reproducibility
Reproducibility code, data-processing pipelines, and benchmark results for SSEF project CO012: discovering and validating a 50-gene breast cancer subtype biomarker panel (Final_Panel_50) against Official_PAM50 across TCGA-BRCA, SCAN-B (GSE96058), and METABRIC.

---

## Project Overview

This repository provides the Google Colab notebooks used across the pipeline:

1. **Discovery & Feature Selection (Stage 1):** Trains and evaluates 5-fold stratified cross-validation models (Random Forest and Logistic Regression) on **TCGA-BRCA** to derive and rank candidate 50-gene panels without data leakage.
2. **External Cross-Cohort Validation (Stage 2):** Evaluates frozen panels discovered in TCGA-BRCA against `Official_PAM50` on independent external cohorts (**SCAN-B**, **METABRIC**, and **GSE65194**), reporting balanced accuracy, macro-F1, bootstrap confidence intervals, and McNemar's test comparisons.
3. **Functional & Biological Annotation (Stage 3):** Queries public gene/literature endpoints (and optionally writes summaries to Google Sheets) to substantiate candidate genes.

---

## Repository Structure

```text
co012-reproducibility/
├── .gitignore                 # Excludes raw downloaded datasets and caches
├── requirements.txt           # Pinned Python dependencies (Colab runtime snapshot)
├── README.md                  # This file
├── stage1_discovery/          # TCGA-BRCA 5-fold CV & gene ranking notebooks
├── stage2_validation/         # External cohort validation & statistical testing
└── stage3_annotation/         # Biological substantiation & annotation notebooks
```

*(Note: Raw expression matrices and downloaded GEO/METABRIC archives are intentionally excluded from version control via `.gitignore`.)*

---

## Public Datasets & Sources

All analyses rely exclusively on publicly available datasets. Download raw files directly from the official portals below when reproducing locally or in Colab:

| Cohort | Accession / Source | Primary Role | Download Link |
| :--- | :--- | :--- | :--- |
| **TCGA-BRCA** | UCSC Xena (`TCGA.BRCA.sampleMap`) | Discovery & 5-fold CV | [UCSC Xena Hub](https://xenabrowser.net/datapages/) |
| **SCAN-B** | GEO: `GSE96058` | External Validation (PAM50 subtypes) | [NCBI GEO — GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058) |
| **METABRIC** | cBioPortal (`brca_metabric`) | External Validation (IHC / subtypes) | [cBioPortal — METABRIC](https://www.cbioportal.org/study/summary?id=brca_metabric) |
| **GSE65194** | GEO: `GSE65194` | External Validation (3-class IHC) | [NCBI GEO — GSE65194](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65194) |

---

## Environment & Dependencies

The notebooks were developed and executed in **Google Colab**. Core Python dependencies are pinned in `requirements.txt`:

```text
numpy==2.4.6
pandas==2.2.3
requests==2.34.2
scikit-learn==1.6.1
scipy==1.16.3
```

To install locally (outside Colab):

```bash
pip install -r requirements.txt
```

**Optional Colab-only dependencies:** Stage 3 annotation notebooks include optional helpers (`gspread`, `google-auth`, `google.colab.auth`) solely for exporting summary tables to Google Sheets. These are not required to run the machine learning discovery or validation pipelines.

---

## Execution Order

Run the notebooks sequentially to avoid missing intermediate artifacts:

1. **`stage1_discovery/`**
   - Load TCGA-BRCA expression and phenotype data.
   - Run 5-fold stratified cross-validation (Random Forest and Logistic Regression).
   - Export frozen ranked 50-gene panel CSVs (`Final_Panel_50`) and cross-validation metrics.
2. **`stage2_validation/`**
   - Load the frozen gene panels exported in Stage 1 alongside `Official_PAM50`.
   - Download/mount external cohort files (`GSE96058`, `METABRIC`, `GSE65194`) into their respective ignored data folders (`geo_data/`, `metabric_data/`).
   - Run external evaluation, bootstrap confidence intervals, and paired McNemar tests.
3. **`stage3_annotation/`**
   - Run gene-level functional and literature lookups via `requests` against public REST APIs.
   - *(Optional)* Authenticate via `google.colab.auth` to sync annotation tables to a spreadsheet.

---

## Snapshot Dates

| Component / Resource | Snapshot / Access Date | Notes |
| :--- | :--- | :--- |
| **Google Colab Runtime** | December 2026 | Package versions pinned in `requirements.txt` |
| **TCGA-BRCA (UCSC Xena)** | YYYY-MM-DD | Gene expression matrix & clinical metadata |
| **SCAN-B (`GSE96058`)** | YYYY-MM-DD | Series matrix & RNA-seq expression |
| **METABRIC (`brca_metabric`)** | YYYY-MM-DD | `data_mrna_illumina_microarray.txt` & clinical files |
| **GSE65194** | YYYY-MM-DD | Microarray expression & 3-class IHC labels |
| **External Annotation APIs** | YYYY-MM-DD | Public gene/literature REST queries (Stage 3) |

---

## Reproducibility Notes

- **No Data Leakage:** Feature selection, scaling (`StandardScaler`), and imputation (`SimpleImputer`) are fit strictly inside cross-validation folds on TCGA-BRCA before evaluating on held-out folds or external cohorts.
- **Random Seeds:** Fixed random seeds are set within the notebook scripts for deterministic cross-validation splits and model training where supported.
