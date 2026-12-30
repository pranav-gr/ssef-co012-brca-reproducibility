# This code pulls Gene Ontology (BP/MF/CC) evidence codes and Reactome pathways from MyGene.info for the deduplicated 129-gene panel 
# to assign Category C scores (0–3).

# Required Files:
# (1) Hopes and Dreams

import os
import time
import pandas as pd
import requests

OUTPUT_DIR = "outputs"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "category_c_auto_scorer.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Replace these lists if running with a different gene panel
RF_GENES = [
    "ESR1", "FOXC1", "FOXA1", "C6orf97", "MLPH", "ROPN1", "GPR77", "LOC728264",
    "CEP55", "PAMR1", "UBE2T", "GREB1", "NUF2", "TPX2", "LOC145837", "SLC39A6",
    "CNN1", "SGOL1", "SPRY2", "SPDEF", "CENPA", "XBP1", "LMOD1", "MIA", "RERG",
    "MYH11", "AURKA", "RGMA", "SCN4B", "THSD4", "TFF3", "PLK1", "EXO1",
    "FAM171A1", "NEK2", "SFRP1", "TBC1D9", "NCAPG", "GDF5", "MCM10", "BCL2",
    "UBE2C", "CDK1", "ESPL1", "TCEAL7", "BIRC5", "CDCA8", "FOXM1", "NDC80",
    "CAPN11",
]

LR_GENES = [
    "GRB7", "TCAM1P", "KRT20", "ERBB2", "NPTXR", "MMP25", "C6orf97", "C17orf37",
    "ESR1", "FADS1", "STARD3", "C11orf9", "SLC6A11", "MOCOS", "LYPD5", "CCDC150",
    "AGL", "MEPE", "C19orf77", "SLC40A1", "LOC647946", "GSDMA", "CABYR",
    "PPP1R1B", "KCNK6", "MAPT", "CTSL2", "GAS2L3", "C11orf88", "SOX3", "ASAH2",
    "POLE2", "GPR77", "SLC45A3", "PGAP3", "C6orf211", "GSG2", "MAG", "SMC1B",
    "NQO1", "FAM132A", "GATA5", "DNAH8", "FAM176B", "KRT6B", "HSPA4L", "TYRP1",
    "S100G", "PAK6", "SFN",
]

PAM50_GENES = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2",
    "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C",
    "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK", "MIA", "MKI67", "MLPH",
    "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6", "PGR", "PHGDH",
    "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
]

# Deduplicate while preserving order
genes, seen = [], set()
for g in RF_GENES + LR_GENES + PAM50_GENES:
    gc = g.strip()
    if gc and gc.upper() not in seen:
        genes.append(gc)
        seen.add(gc.upper())

# Breast cancer process groups and GO evidence tiers
PROCESS_KEYWORDS = {
    "Estrogen_Luminal": [
        "estrogen", "oestrogen", "estradiol", "luminal", "mammary gland epithelial",
        "lactation", "steroid hormone receptor", "nuclear receptor",
    ],
    "Cell_Cycle_Proliferation": [
        "cell cycle", "mitotic", "mitosis", "cell division", "cell proliferation",
        "chromosome segregation", "spindle", "kinetochore", "dna replication",
        "g1/s", "g2/m", "checkpoint", "centrosome", "cytokinesis", "chromatin",
    ],
    "ERBB_HER2": [
        "erbb", "her2", "epidermal growth factor receptor", "egfr",
        "tyrosine kinase signaling", "mapk cascade", "pi3k",
        "phosphatidylinositol 3-kinase", "akt signaling",
    ],
    "Basal_Epithelial_Diff": [
        "epithelial cell differentiation", "keratin", "basal", "mesenchymal",
        "epithelial to mesenchymal", "cell adhesion", "extracellular matrix",
        "wound healing", "cell migration", "intermediate filament",
    ],
    "Immune_Inflammatory": [
        "immune", "inflammatory", "cytokine", "interferon", "t cell", "b cell",
        "macrophage", "leukocyte", "chemokine", "antigen processing",
        "defense response", "innate immunity",
    ],
}

EXP_CODES = {"IDA", "IMP", "IGI", "IPI", "IEP"}  # Tier 3
IEA_CODES = {"IEA"}                              # Tier 1


def safe_get(url, params, timeout=25, retries=3):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
            else:
                return r
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_mygene(gene):
    r = safe_get(
        "https://mygene.info/v3/query",
        {
            "q": f"symbol:{gene} OR alias:{gene}",
            "species": "human",
            "fields": "symbol,entrezgene,name,go.BP,go.MF,go.CC,pathway.reactome",
            "size": 5,
        },
    )
    if r is None or r.status_code != 200:
        return {}
    hits = r.json().get("hits", [])
    if not hits:
        return {}
    return next((h for h in hits if str(h.get("symbol", "")).upper() == gene.upper()), hits[0])


def score_go(hit):
    go_data = hit.get("go", {}) or {}
    all_terms = []
    for aspect in ("BP", "MF", "CC"):
        entries = go_data.get(aspect, [])
        if isinstance(entries, dict):
            entries = [entries]
        for e in entries:
            if isinstance(e, dict):
                all_terms.append((aspect, e))

    best_tier = 0
    best_codes = set()
    matched_groups = set()
    matched_terms = []
    go_pmids = set()

    for _, entry in all_terms:
        term_name = str(entry.get("term", "")).strip()
        term_low = term_name.lower()
        ev = str(entry.get("evidence", "")).strip().upper()
        go_id = str(entry.get("id", "")).strip()
        pubmed_field = entry.get("pubmed", [])

        hit_groups = [
            grp for grp, kw_list in PROCESS_KEYWORDS.items()
            if any(kw in term_low for kw in kw_list)
        ]
        if not hit_groups:
            continue

        matched_groups.update(hit_groups)
        if ev in EXP_CODES:
            tier = 3
        elif ev and ev not in IEA_CODES:
            tier = 2
        elif ev in IEA_CODES:
            tier = 1
        else:
            tier = 0

        if tier > best_tier:
            best_tier = tier
            best_codes = {ev} if ev else set()
        elif tier == best_tier and ev:
            best_codes.add(ev)

        if isinstance(pubmed_field, (int, str)):
            go_pmids.add(str(pubmed_field))
        elif isinstance(pubmed_field, list):
            for p in pubmed_field:
                go_pmids.add(str(p))

        if len(matched_terms) < 8:
            matched_terms.append(f"{go_id} {term_name} [{ev}]")

    return {
        "C_Score_0to3": best_tier,
        "Highest_GO_Evidence_Code": ", ".join(sorted(best_codes)) if best_codes else "",
        "Matched_Process_Groups": "; ".join(sorted(matched_groups)) if matched_groups else "",
        "Matched_GO_Terms_Sample": " | ".join(matched_terms),
        "GO_PMIDs_for_Overlap_Check": ", ".join(sorted(go_pmids)[:15]),
        "Total_GO_Terms_Found": len(all_terms),
    }


def extract_reactome(hit):
    reactome = (hit.get("pathway", {}) or {}).get("reactome", [])
    if isinstance(reactome, dict):
        reactome = [reactome]
    names = [str(item["name"]).strip() for item in reactome if isinstance(item, dict) and item.get("name")]
    return " | ".join(names[:8])


def main():
    print(f"Scoring Category C (GO + Reactome) across {len(genes)} unique genes.\n")
    rows = []

    for idx, gene in enumerate(genes, 1):
        hit = fetch_mygene(gene)
        entrez = str(hit.get("entrezgene", "")).strip() if hit else ""
        official = str(hit.get("symbol", gene)).strip() if hit else gene
        gene_name = str(hit.get("name", "")).strip() if hit else ""
        c_info = score_go(hit) if hit else {
            "C_Score_0to3": 0,
            "Highest_GO_Evidence_Code": "",
            "Matched_Process_Groups": "",
            "Matched_GO_Terms_Sample": "",
            "GO_PMIDs_for_Overlap_Check": "",
            "Total_GO_Terms_Found": 0,
        }
        reactome = extract_reactome(hit) if hit else ""
        quickgo_url = f"https://www.ebi.ac.uk/QuickGO/annotations?geneProductId={official}" if official else ""

        rows.append({
            "Genes": gene,
            "Official_Symbol": official,
            "Entrez_ID": entrez,
            "C_Score_0to3": c_info["C_Score_0to3"],
            "Highest_GO_Evidence_Code": c_info["Highest_GO_Evidence_Code"],
            "Matched_Process_Groups": c_info["Matched_Process_Groups"],
            "Reactome_Pathways_Separate": reactome,
            "GO_PMIDs_for_Overlap_Check": c_info["GO_PMIDs_for_Overlap_Check"],
            "Matched_GO_Terms_Sample": c_info["Matched_GO_Terms_Sample"],
            "Total_GO_Terms_Found": c_info["Total_GO_Terms_Found"],
            "QuickGO_Check_Link": quickgo_url,
            "Gene_Name": gene_name,
        })

        print(f"[{idx}/{len(genes)}] {gene}: C={c_info['C_Score_0to3']} ({c_info['Highest_GO_Evidence_Code'] or 'none'})")
        time.sleep(0.12)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved: {OUTPUT_CSV}")
    print("\nCategory C score distribution:")
    print(df["C_Score_0to3"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
