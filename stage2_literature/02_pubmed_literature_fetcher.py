# This code queries PubMed and MyGene.info across the deduplicated 129-gene panel (RF Top 50, LR Top 50, and PAM50) to fetch tiered, 
# non-review literature evidence for Categories A and B while excluding Stage 3 validation cohorts, and saves them to a csv file.

# Required Files:
# (1) For example, nothing

import os
import re
import time
import xml.etree.ElementTree as ET
import pandas as pd
import requests

# Optionally set NCBI_EMAIL and NCBI_API_KEY for faster rate limits
OUTPUT_DIR = "outputs"
LINKS_OUT = os.path.join(OUTPUT_DIR, "pubmed_v2_129_links.csv")
LOG_OUT = os.path.join(OUTPUT_DIR, "pubmed_v2_129_evidence_log.csv")

CONTACT_EMAIL = os.environ.get("NCBI_EMAIL", "your.email@example.com")
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")
NCBI_SLEEP = 0.12 if NCBI_API_KEY else 0.38

MAX_LINKS = 6
TARGET_A = 3
TARGET_B = 3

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

# Keywords used in queries
BC_TERMS = (
    '("breast cancer"[Title/Abstract] OR "breast carcinoma"[Title/Abstract] '
    'OR "breast tumor"[Title/Abstract] OR "breast tumour"[Title/Abstract] '
    'OR "triple-negative breast"[Title/Abstract] OR "TNBC"[Title/Abstract])'
)
SUBTYPE_TERMS = (
    '("PAM50"[Title/Abstract] OR "intrinsic subtype"[Title/Abstract] '
    'OR "intrinsic molecular subtype"[Title/Abstract] OR "molecular subtype"[Title/Abstract] '
    'OR "luminal A"[Title/Abstract] OR "luminal B"[Title/Abstract] '
    'OR "basal-like"[Title/Abstract] OR "HER2-enriched"[Title/Abstract] '
    'OR "normal-like"[Title/Abstract] OR "St Gallen"[Title/Abstract])'
)
COHORT_TERMS = (
    '("patient"[Title/Abstract] OR "patients"[Title/Abstract] OR "cohort"[Title/Abstract] '
    'OR "tumor tissue"[Title/Abstract] OR "tumour tissue"[Title/Abstract] '
    'OR "clinical sample"[Title/Abstract] OR "clinical samples"[Title/Abstract] '
    'OR "METABRIC"[Title/Abstract] OR "immunohistochemistry"[Title/Abstract] '
    'OR "IHC"[Title/Abstract] OR "FFPE"[Title/Abstract] OR "microarray"[Title/Abstract] '
    'OR "RNA-seq"[Title/Abstract] OR "primary breast"[Title/Abstract])'
)
STAGE3_EXCL = '("SCAN-B"[Title/Abstract] OR "GSE96058"[Title/Abstract] OR "GSE65194"[Title/Abstract])'
PERTURB_TERMS = (
    '("knockdown"[Title/Abstract] OR "knockout"[Title/Abstract] OR "CRISPR"[Title/Abstract] '
    'OR "siRNA"[Title/Abstract] OR "shRNA"[Title/Abstract] OR "silencing"[Title/Abstract] '
    'OR "ectopic expression"[Title/Abstract] OR "forced expression"[Title/Abstract] '
    'OR "lentiviral"[Title/Abstract] OR "rescue experiment"[Title/Abstract])'
)
OUTCOME_TERMS = (
    '("proliferation"[Title/Abstract] OR "cell cycle"[Title/Abstract] '
    'OR "apoptosis"[Title/Abstract] OR "estrogen"[Title/Abstract] '
    'OR "ERBB2"[Title/Abstract] OR "HER2"[Title/Abstract] '
    'OR "differentiation"[Title/Abstract] OR "migration"[Title/Abstract] '
    'OR "invasion"[Title/Abstract] OR "mammosphere"[Title/Abstract] '
    'OR "viability"[Title/Abstract] OR "colony formation"[Title/Abstract])'
)
NO_REV_NO_META = '("Review"[Publication Type] OR "Meta-Analysis"[Publication Type])'
NO_REV_ONLY = '"Review"[Publication Type]'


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


def fetch_aliases(gene):
    r = safe_get(
        "https://mygene.info/v3/query",
        {"q": f"symbol:{gene} OR alias:{gene}", "species": "human", "fields": "symbol,alias", "size": 5},
    )
    if r is None or r.status_code != 200:
        return gene, []
    hits = r.json().get("hits", [])
    if not hits:
        return gene, []

    chosen = next((h for h in hits if str(h.get("symbol", "")).upper() == gene.upper()), hits[0])
    official = str(chosen.get("symbol", gene)).strip()
    raw = chosen.get("alias", [])
    if isinstance(raw, str):
        raw = [raw]

    seen_a = {gene.upper(), official.upper()}
    aliases = []
    for a in raw:
        a = str(a).strip()
        if len(a) >= 4 and a.upper() not in seen_a and re.match(r"^[A-Za-z0-9\-]+$", a):
            aliases.append(a)
            seen_a.add(a.upper())
    return official, aliases[:3]


def gene_clause(gene, official, aliases, field):
    terms, seen_t = [], set()
    for t in [gene, official] + aliases:
        tc = t.strip()
        if tc and tc.upper() not in seen_t:
            terms.append(f'"{tc}"[{field}]')
            seen_t.add(tc.upper())
    return "(" + " OR ".join(terms) + ")"


def esearch(query, retmax=8):
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": retmax,
        "retmode": "json",
        "sort": "relevance",
        "email": CONTACT_EMAIL,
    }
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    r = safe_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", params)
    time.sleep(NCBI_SLEEP)
    if r is None or r.status_code != 200:
        return []
    return r.json().get("esearchresult", {}).get("idlist", [])

# hello world!

def efetch_details(pmids):
    if not pmids:
        return {}
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "email": CONTACT_EMAIL}
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    r = safe_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params, timeout=30)
    time.sleep(NCBI_SLEEP)
    if r is None or r.status_code != 200:
        return {}
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError:
        return {}

    out = {}
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//MedlineCitation/PMID", default="").strip()
        if not pmid:
            continue
        title_el = article.find(".//Article/ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""
        abs_parts = []
        for ab in article.findall(".//Article/Abstract/AbstractText"):
            label = ab.attrib.get("Label", "")
            text = "".join(ab.itertext()).strip()
            abs_parts.append(f"{label}: {text}" if (label and text) else text)
        abstract = " ".join(abs_parts).strip()
        year = (
            article.findtext(".//Journal/JournalIssue/PubDate/Year")
            or article.findtext(".//Journal/JournalIssue/PubDate/MedlineDate", default="")[:4]
        )
        pub_types = [pt.text.strip() for pt in article.findall(".//PublicationType") if pt.text]
        out[pmid] = {
            "PMID": pmid,
            "Year": year,
            "Title": title,
            "Pub_Types": "; ".join(pub_types[:4]),
            "Mentions_TCGA": "tcga" in (title + " " + abstract).lower(),
            "Is_MetaAnalysis": any("meta-analysis" in pt.lower() for pt in pub_types),
            "Abstract_Snippet": abstract[:900] + ("..." if len(abstract) > 900 else ""),
            "PubMed_URL": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        }
    return out


def fetch_tiered(tiers, max_collect=MAX_LINKS):
    picked, seen_p = [], set()
    for label, query in tiers:
        if len(picked) >= max_collect:
            break
        for p in esearch(query, retmax=8):
            if p not in seen_p and len(picked) < max_collect:
                picked.append((p, label))
                seen_p.add(p)
    return picked


def search_cat_a(gene, official, aliases):
    g_title = gene_clause(gene, official, aliases, "Title")
    g_tiab = gene_clause(gene, official, aliases, "Title/Abstract")
    return fetch_tiered([
        ("A_T1_Title_NonTCGA", f'{g_title} AND {BC_TERMS} AND {SUBTYPE_TERMS} AND {COHORT_TERMS} NOT {STAGE3_EXCL} NOT "TCGA"[Title/Abstract] NOT {NO_REV_NO_META}'),
        ("A_T2_TiAb_NonTCGA", f'{g_tiab} AND {BC_TERMS} AND {SUBTYPE_TERMS} AND {COHORT_TERMS} NOT {STAGE3_EXCL} NOT "TCGA"[Title/Abstract] NOT {NO_REV_NO_META}'),
        ("A_T3_Title_InclTCGA", f"{g_title} AND {BC_TERMS} AND {SUBTYPE_TERMS} AND {COHORT_TERMS} NOT {STAGE3_EXCL} NOT {NO_REV_NO_META}"),
        ("A_T4_Fallback_InclMeta", f"{g_tiab} AND {BC_TERMS} AND {SUBTYPE_TERMS} NOT {STAGE3_EXCL} NOT {NO_REV_ONLY}"),
    ])


def search_cat_b(gene, official, aliases):
    g_title = gene_clause(gene, official, aliases, "Title")
    g_tiab = gene_clause(gene, official, aliases, "Title/Abstract")
    return fetch_tiered([
        ("B_T1_Title_Perturb_Outcome", f"{g_title} AND {BC_TERMS} AND {PERTURB_TERMS} AND {OUTCOME_TERMS} NOT {NO_REV_NO_META}"),
        ("B_T2_TiAb_Perturb_Outcome", f"{g_tiab} AND {BC_TERMS} AND {PERTURB_TERMS} AND {OUTCOME_TERMS} NOT {NO_REV_NO_META}"),
        ("B_T3_TiAb_Perturb_Only", f"{g_tiab} AND {BC_TERMS} AND {PERTURB_TERMS} NOT {NO_REV_NO_META}"),
    ])


def merge_mixed(cands_a, cands_b):
    picked, seen_p = [], set()

    def add(src, cat, limit):
        added = 0
        for pmid, tier in src:
            if len(picked) >= MAX_LINKS or added >= limit:
                break
            if pmid not in seen_p:
                picked.append((pmid, cat, tier))
                seen_p.add(pmid)
                added += 1

    add(cands_a, "A", TARGET_A)
    add(cands_b, "B", TARGET_B)
    if len(picked) < MAX_LINKS:
        add(cands_a, "A", MAX_LINKS)
        add(cands_b, "B", MAX_LINKS)
    return picked


def main():
    print(f"Running PubMed v2 across {len(genes)} unique genes.\n")

    sheet_rows, log_rows = [], []
    total_links = title_a = title_b = fallback_a = 0

    for idx, gene in enumerate(genes, 1):
        official, aliases = fetch_aliases(gene)
        chosen = merge_mixed(search_cat_a(gene, official, aliases), search_cat_b(gene, official, aliases))
        pmids = [p for p, _, _ in chosen]
        meta = efetch_details(pmids)

        total_links += len(pmids)
        title_a += any(t.startswith(("A_T1", "A_T3")) for _, c, t in chosen if c == "A")
        title_b += any(t.startswith("B_T1") for _, c, t in chosen if c == "B")
        fallback_a += any(t.startswith("A_T4") for _, c, t in chosen if c == "A")

        urls = [f"https://pubmed.ncbi.nlm.nih.gov/{p}/" for p in pmids]
        urls += [""] * (MAX_LINKS - len(urls))
        tier_summary = " | ".join(f"{c}:{t}" for _, c, t in chosen)
        sheet_rows.append([gene] + urls + [tier_summary])

        for p, cat, tier in chosen:
            d = meta.get(p, {
                "PMID": p, "Year": "", "Title": "", "Pub_Types": "",
                "Mentions_TCGA": "", "Is_MetaAnalysis": "", "Abstract_Snippet": "",
                "PubMed_URL": f"https://pubmed.ncbi.nlm.nih.gov/{p}/",
            })
            log_rows.append({
                "Gene": gene, "Official_Symbol": official, "Aliases_Used": ", ".join(aliases),
                "Assigned_Category": cat, "Search_Tier": tier, **d,
            })

        print(f"[{idx}/{len(genes)}] {gene}: {len(pmids)} link(s) | {tier_summary or 'none'}")

    print(f"\nSummary ({len(genes)} genes)")
    print(f"Total links      : {total_links} (avg {total_links / max(len(genes), 1):.2f}/gene)")
    print(f"[Title] Cat A    : {title_a}/{len(genes)}")
    print(f"[Title] Cat B    : {title_b}/{len(genes)}")
    print(f"A_T4 fallbacks   : {fallback_a}/{len(genes)}")

    headers = ["Genes"] + [f"Link {i + 1}" for i in range(MAX_LINKS)] + ["Tier_Summary"]
    pd.DataFrame(sheet_rows, columns=headers).to_csv(LINKS_OUT, index=False)
    pd.DataFrame(log_rows).to_csv(LOG_OUT, index=False)
    print(f"\nSaved: {LINKS_OUT}, {LOG_OUT}")


if __name__ == "__main__":
    main()
