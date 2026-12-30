# ssef-co012-brca-reproducibility

Reproducibility code, data-processing pipelines, and benchmark results for SSEF project CO012: discovering and validating a 50-gene breast cancer subtype biomarker panel (`Final_Panel_50`) against `Official_PAM50` across **TCGA-BRCA**, **SCAN-B (GSE96058)**, and **METABRIC**.

---

## Repository Structure

```text
ssef-co012-brca-reproducibility/
├── data/                                        # Place required input files here (ignored via .gitignore)
├── outputs/                                     # Generated CSV summaries and logs
├── stage1_discovery/
│   └── 01_tcga_5fold_cv.py
├── stage2_literature/
│   ├── 02_pubmed_literature_fetcher.py
│   ├── 03_category_c_auto_scorer.py
│   └── 04_lex_rank_genes.py
├── stage3_validation/
│   ├── 05_scanb_5class_benchmark.py
│   ├── 06_scanb_ihc_3class_oof.py
│   ├── 07_metabric_5class_benchmark.py
│   └── 08_metabric_ihc_3class_benchmark.py
├── requirements.txt
├── .gitignore
└── README.md
```

*(Raw expression matrices and downloaded GEO/METABRIC archives are excluded from version control via `.gitignore`.)*

---

## Setup & Dependencies

All scripts are standalone `.py` files (no Google Sheets/Colab authentication required) and can be run locally or in Google Colab.

```bash
pip install -r requirements.txt
```

Core dependencies in `requirements.txt`:

```text
numpy==2.4.6
pandas==2.2.3
requests==2.34.2
scikit-learn==1.6.1
scipy==1.16.3
```

Create a `data/` directory in the repository root (in Google Colab, upload files to `/content/data/`). All scripts create `outputs/` automatically when saving results.

---

## Required Data Files

Place these files inside `data/` before running the corresponding stage. Keep `.gz` files compressed.

| Stage | Script(s) | Required File(s) in `data/` | Source Portal |
| :--- | :--- | :--- | :--- |
| **Stage 1 (TCGA-BRCA)** | `01_tcga_5fold_cv.py` | `HiSeqV2.gz`<br>`pam50_patient_data - pam50_patient_data.csv` | [UCSC Xena Hub](https://xenabrowser.net/datapages/) |
| **Stage 2 (Literature & GO)** | `02_pubmed_literature_fetcher.py`<br>`03_category_c_auto_scorer.py` | None (queries PubMed and MyGene.info directly) | Public REST APIs |
| **Stage 2 (Ranking)** | `04_lex_rank_genes.py` | `scores_final.csv` (see template below) | Generated from Stage 2 scoring |
| **Stage 3 (SCAN-B)** | `05_scanb_5class_benchmark.py`<br>`06_scanb_ihc_3class_oof.py` | `GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz`<br>`GSE96058-GPL11154_series_matrix.txt.gz`<br>`GSE96058-GPL18573_series_matrix.txt.gz` | [NCBI GEO — GSE96058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96058) |
| **Stage 3 (METABRIC)** | `07_metabric_5class_benchmark.py`<br>`08_metabric_ihc_3class_benchmark.py` | `METABRIC.tsv.gz`<br>`METABRIC_metadata.tsv` | [Zenodo — METABRIC (18272235)](https://zenodo.org/records/18272235) |

### Direct Download Links

- **TCGA-BRCA (UCSC Xena)**
  - Expression matrix (`HiSeqV2.gz`): `https://tcga.xenahubs.net/download/TCGA.BRCA.sampleMap/HiSeqV2.gz`
  - Portal / clinical matrix (`BRCA_clinicalMatrix`): `https://xenabrowser.net/datapages/`

- **SCAN-B (GSE96058 — NCBI GEO FTP)**
  - Expression matrix: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/suppl/GSE96058_gene_expression_3273_samples_and_136_replicates_transformed.csv.gz`
  - Metadata (GPL11154): `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/matrix/GSE96058-GPL11154_series_matrix.txt.gz`
  - Metadata (GPL18573): `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96058/matrix/GSE96058-GPL18573_series_matrix.txt.gz`

- **METABRIC (Zenodo)**
  - Record (`METABRIC.tsv.gz` & `METABRIC_metadata.tsv`): `https://zenodo.org/records/18272235`

### `scores_final.csv` Template (for `04_lex_rank_genes.py`)
Column 1 holds the gene symbol, followed by the exact headers `CAT A`, `CAT B`, `CAT C`, and `CAT D`:

```csv
GENES,CAT A,CAT B,CAT C,CAT D
FOXC1,3,3,3,5
SPDEF,3,3,2,5
CCNE1,3,1,3,0
```

---

## Execution Order

### Stage 1: Discovery (TCGA-BRCA)
5-fold stratified cross-validation using Random Forest and Logistic Regression to generate out-of-fold metrics and top gene rankings.

```bash
python3 stage1_discovery/01_tcga_5fold_cv.py
```

### Stage 2: Literature & Evidence Scoring
Queries primary research papers (excluding reviews) and Gene Ontology/Reactome annotations for the deduplicated 129-gene panel, then ranks genes lexicographically (`CAT A → CAT B → CAT C → CAT D`).

```bash
python3 stage2_literature/02_pubmed_literature_fetcher.py
python3 stage2_literature/03_category_c_auto_scorer.py
python3 stage2_literature/04_lex_rank_genes.py
```

### Stage 3: External Validation (SCAN-B & METABRIC)
Benchmarks `Final_Panel_50` against `Official_PAM50` using Logistic Regression (`GridSearchCV`) and a Spearman Nearest-Centroid classifier with bootstrap confidence intervals and exact McNemar tests.

```bash
# SCAN-B (GSE96058) — 5-class PAM50 (80/20 split)
python3 stage3_validation/05_scanb_5class_benchmark.py

# SCAN-B (GSE96058) — 3-class IHC (5-fold stratified OOF)
python3 stage3_validation/06_scanb_ihc_3class_oof.py

# METABRIC — 5-class PAM50 (80/20 split)
python3 stage3_validation/07_metabric_5class_benchmark.py

# METABRIC — 3-class IHC (80/20 split)
python3 stage3_validation/08_metabric_ihc_3class_benchmark.py
```

---

## Outputs

All generated CSV files are saved under `outputs/`:

- `category_c_auto_scorer.csv`
- `lex_ranked_final.csv` (plus `lex_skipped_genes.csv` if any rows are missing scores)
- `benchmark_scanb_pam50_5class_summary.csv` & `benchmark_scanb_pam50_5class_mcnemar.csv`
- `benchmark_scanb_ihc_5fold_oof_summary.csv` & `benchmark_scanb_ihc_5fold_oof_mcnemar.csv`
- `benchmark_metabric_pam50_5class_summary.csv` & `benchmark_metabric_pam50_5class_mcnemar.csv`
- `benchmark_metabric_ihc_3class_summary.csv` & `benchmark_metabric_ihc_3class_mcnemar.csv`

---

## Snapshot Dates

| Component / Resource | Snapshot / Access Date | Notes |
| :--- | :--- | :--- |
| **Environment / Runtime** | December 2026 | Dependencies listed in `requirements.txt` |
| **TCGA-BRCA (UCSC Xena)** | 09-11-2026 | `HiSeqV2.gz` & `pam50_patient_data - pam50_patient_data.csv` |
| **SCAN-B (`GSE96058`)** | 28-12-2026 | Series matrix files & transformed RNA-seq matrix |
| **METABRIC ([Zenodo 18272235](https://zenodo.org/records/18272235))** | 27-12-2026 | `METABRIC.tsv.gz` & `METABRIC_metadata.tsv` |
| **External Annotation APIs** | 23-12-2026 | PubMed & MyGene.info REST queries (Stage 2) |

---

## Reproducibility Notes

- **No Data Leakage:** Imputation (`SimpleImputer`), scaling (`StandardScaler`), and Nearest-Centroid statistics are fit strictly on training folds/splits before evaluating on held-out folds or test splits.
- **Random Seeds:** Fixed random seed (`random_state=42`) is used across splits, cross-validation, model training, and bootstrap resampling.
