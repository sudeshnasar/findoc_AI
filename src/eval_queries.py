"""
Evaluation query set and relevance judgements  (Evaluation: >= 50 queries with verified ground truth).

Used for: retrieval evaluation (B), semantic similarity task (C3), multi-step retrieval (D),
answer verification (F) and the experiments (G).

Files
  evaluation/queries/eval_queries.csv     one row per query: id, query, query type, intent, reference
                                          answer (XBRL value for numeric queries, drafted answer for
                                          others), `reviewed` column for the human check
  evaluation/queries/relevance_pool.csv   candidate chunks per query, pooled from the top results of
                                          BM25, dense, structured and the router (TREC-style pooling),
                                          with a `relevant` column to fill:
                                              2 = answers the query (contains the answer / key evidence)
                                              1 = related, partially useful
                                              0 = not relevant
                                          Unjudged chunks count as not relevant when scoring.

Separation from training data: the queries are written independently of the intent-classifier
templates and test set; build() refuses to run if any query also occurs in either.

Commands
  python src/eval_queries.py build        write both CSV files (keeps judgements already made)
  python src/eval_queries.py judge        interactive judging in the terminal (resumable)
  python src/eval_queries.py status [S]   how many judgements are done
  python src/eval_queries.py judge S      judge only the semantic queries S01-S10
  python src/eval_queries.py qrels        automatic relevance (answer matching) over the whole corpus
                                          + hand judgements -> evaluation/queries/qrels.csv
  python src/eval_queries.py agreement    automatic vs hand grades on the same chunks
  python src/eval_queries.py evidence     attach the supporting source passage to every reference answer
"""

import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
OUT_DIR = ROOT / "evaluation" / "queries"
QUERIES_PATH = OUT_DIR / "eval_queries.csv"
POOL_PATH = OUT_DIR / "relevance_pool.csv"
DB_PATH = ROOT / "data" / "registry" / "findoc_registry.db"
# top-3 per method (structured: top-1) -> ~470 candidates; metrics are reported at cut-offs <= 3
# because deeper ranks are unjudged (standard pooling-depth limitation, see the report)
POOL_DEPTH = {"bm25": 3, "dense": 3, "structured": 1, "auto": 3}

# id, query, query_type, intent, reference spec or drafted answer
# spec "xbrl:TICKER:metric:FY2024Q3" (or a list for trends / comparisons) is resolved from XBRL.
QUERIES = [
    # ---- exact terminology -------------------------------------------------------------
    ("E01", 'What does Intel say about its "IDM 2.0" strategy?', "exact", "exact_term",
     "Intel's integrated device manufacturing strategy announced 2021: internal fabs, external foundries, Intel Foundry Services"),
    ("E02", "Which filings discuss the CHIPS Act?", "exact", "exact_term",
     "CHIPS and Science Act (2022) funding / incentives, e.g. Intel, Micron, TI, AMAT"),
    ("E03", 'Where does Micron mention "HBM3E"?', "exact", "exact_term", "Micron HBM3E high-bandwidth memory for AI"),
    ("E04", 'What has NVIDIA said about "Blackwell"?', "exact", "exact_term", "NVIDIA Blackwell GPU architecture / platform"),
    ("E05", 'Broadcom statements about "VMware Cloud Foundation"', "exact", "exact_term",
     "Broadcom VMware Cloud Foundation (VCF) subscription offering after the VMware acquisition"),
    ("E06", 'What did AMD announce about the "MI300X"?', "exact", "exact_term", "AMD Instinct MI300X data center GPU accelerator"),
    ("E07", 'Passages about the "Entity List"', "exact", "exact_term", "US Commerce Department Entity List export restrictions"),
    ("E08", 'Texas Instruments "300-millimeter" fabs', "exact", "exact_term", "TI 300mm wafer fabs (e.g. Lehi, Sherman, RFAB)"),
    ("E09", '"Snapdragon" in Qualcomm automotive results', "exact", "exact_term", "Snapdragon Digital Chassis / automotive"),
    ("E10", 'What is "Intel 18A"?', "exact", "exact_term", "Intel 18A process node"),
    # ---- semantic -------------------------------------------------------------------------
    ("S01", "How do US export controls on advanced chips to China affect NVIDIA's business?", "semantic",
     "explanation", "License requirements for A100/H100 (2022) and later products; lost China data center sales"),
    ("S02", "What risks does Micron describe about falling memory prices?", "semantic", "explanation",
     "Memory price volatility/declines hurt revenue, margins, inventory write-downs"),
    ("S03", "Why did Intel's gross margin decline in 2022?", "semantic", "explanation",
     "Lower revenue, higher unit costs / product ramp costs, inventory reserves, period charges"),
    ("S04", "How does Broadcom describe the integration of VMware?", "semantic", "explanation",
     "Transition to subscription, focus on VCF, cost reductions / restructuring"),
    ("S05", "What does Applied Materials say about demand from China?", "semantic", "explanation",
     "High share of revenue from China; export rules restrict some shipments"),
    ("S06", "How did the PC market downturn affect AMD's client business?", "semantic", "explanation",
     "Client segment revenue fell in 2022/2023 due to weak PC demand and inventory reduction"),
    ("S07", "What drove NVIDIA's data center growth in fiscal 2024?", "semantic", "explanation",
     "Demand for Hopper GPUs for generative AI / large language models from cloud providers"),
    ("S08", "How does Texas Instruments describe its capital allocation strategy?", "semantic", "explanation",
     "Free cash flow per share growth, capacity investment, dividends and buybacks"),
    ("S09", "What risks does Qualcomm describe for its licensing business?", "semantic", "explanation",
     "Disputes / non-payment by licensees, regulatory challenges, Huawei, contract renewals"),
    ("S10", "What do the companies say about cybersecurity risks?", "semantic", "explanation",
     "Risk factor / Item 1C disclosures on attacks, breaches, ransomware"),
    # ---- numeric fact lookup (reference answer from XBRL) --------------------------------
    ("N01", "What was NVIDIA's revenue in the third quarter of fiscal 2024?", "numeric", "fact_lookup",
     "xbrl:NVDA:revenue:FY2024Q3"),
    ("N02", "What was Intel's net income for fiscal 2023?", "numeric", "fact_lookup", "xbrl:INTC:net_income:FY2023"),
    ("N03", "AMD revenue in Q4 2023", "numeric", "fact_lookup", "xbrl:AMD:revenue:FY2023Q4"),
    ("N04", "What was Micron's net income in fiscal 2023?", "numeric", "fact_lookup", "xbrl:MU:net_income:FY2023"),
    ("N05", "Broadcom total revenue for fiscal year 2024", "numeric", "fact_lookup", "xbrl:AVGO:revenue:FY2024"),
    ("N06", "Qualcomm revenue in the first quarter of fiscal 2024", "numeric", "fact_lookup", "xbrl:QCOM:revenue:FY2024Q1"),
    ("N07", "What was Texas Instruments' operating income in 2022?", "numeric", "fact_lookup",
     "xbrl:TXN:operating_income:FY2022"),
    ("N08", "Applied Materials revenue for the second quarter of fiscal 2023", "numeric", "fact_lookup",
     "xbrl:AMAT:revenue:FY2023Q2"),
    ("N09", "NVIDIA diluted earnings per share for fiscal 2023", "numeric", "fact_lookup", "$1.74 as reported in FY2023 documents (pre-split); after the 10-for-1 split of June 2024 -> xbrl:NVDA:eps_diluted:FY2023"),
    ("N10", "Intel revenue in Q2 2022", "numeric", "fact_lookup", "xbrl:INTC:revenue:FY2022Q2"),
    # ---- temporal / trend -------------------------------------------------------------------
    ("T01", "How did Micron's revenue change from fiscal 2022 to fiscal 2024?", "temporal", "trend",
     "xbrl:MU:revenue:FY2022|FY2023|FY2024"),
    ("T02", "NVIDIA quarterly revenue during fiscal 2024", "temporal", "trend",
     "xbrl:NVDA:revenue:FY2024Q1|FY2024Q2|FY2024Q3|FY2024Q4"),
    ("T03", "Intel operating income trend from 2021 to 2024", "temporal", "trend",
     "xbrl:INTC:operating_income:FY2021|FY2022|FY2023|FY2024"),
    ("T04", "How did AMD's gross margin evolve between 2021 and 2024?", "temporal", "trend",
     "derived: gross_profit / revenue, AMD FY2021-FY2024"),
    ("T05", "Applied Materials annual revenue 2021 to 2024", "temporal", "trend",
     "xbrl:AMAT:revenue:FY2021|FY2022|FY2023|FY2024"),
    ("T06", "Qualcomm net income since fiscal 2022", "temporal", "trend", "xbrl:QCOM:net_income:FY2022|FY2023|FY2024"),
    ("T07", "Did Texas Instruments' revenue fall in 2023 and 2024?", "temporal", "trend",
     "xbrl:TXN:revenue:FY2022|FY2023|FY2024"),
    ("T08", "Broadcom quarterly revenue in fiscal 2024 after the VMware acquisition", "temporal", "trend",
     "xbrl:AVGO:revenue:FY2024Q1|FY2024Q2|FY2024Q3|FY2024Q4"),
    # ---- relationship ---------------------------------------------------------------------
    ("R01", "Which companies did AMD acquire?", "relationship", "relationship",
     "Xilinx (2022), Pensando (2022), Nod.ai (2023), Silo AI (2024), ZT Systems (announced 2024)"),
    ("R02", "Who became Intel's CEO in 2021?", "relationship", "relationship", "Pat Gelsinger (effective February 2021)"),
    ("R03", "What happened to Intel's planned acquisition of Tower Semiconductor?", "relationship", "relationship",
     "Terminated in 2023 (no timely regulatory approval); Intel paid a termination fee"),
    ("R04", "Who is NVIDIA's chief financial officer?", "relationship", "relationship", "Colette Kress"),
    ("R05", "Which foundries does NVIDIA rely on to make its chips?", "relationship", "relationship",
     "TSMC and Samsung"),
    ("R06", "Which company did Broadcom acquire in 2023?", "relationship", "relationship",
     "VMware (completed November 2023)"),
    ("R07", "Did NVIDIA complete its acquisition of Arm?", "relationship", "relationship",
     "No - terminated in February 2022 due to regulatory challenges"),
    ("R08", "Who does Intel name as its competitors?", "relationship", "relationship",
     "e.g. AMD, NVIDIA, Arm-based vendors (Qualcomm, Apple), foundries such as TSMC and Samsung"),
    ("R09", "Who is Micron's CEO?", "relationship", "relationship", "Sanjay Mehrotra"),
    ("R10", "What did Qualcomm acquire to expand its automotive business?", "relationship", "relationship",
     "Veoneer / Arriver (2022)"),
    # ---- comparison (cross-document) ------------------------------------------------------
    ("C01", "How big was NVIDIA's data center business in 2023 relative to AMD's?", "comparison", "comparison",
     "segment figures from each company's releases; fiscal years differ (NVIDIA FY2024 ~ calendar 2023)"),
    ("C02", "Which had higher revenue in fiscal 2023, Intel or NVIDIA?", "comparison", "comparison",
     "xbrl:INTC:revenue:FY2023 ; xbrl:NVDA:revenue:FY2023"),
    ("C03", "Compare Micron's and Texas Instruments' net income in fiscal 2023", "comparison", "comparison",
     "xbrl:MU:net_income:FY2023 ; xbrl:TXN:net_income:FY2023"),
    ("C04", "Broadcom versus Qualcomm revenue in fiscal 2024", "comparison", "comparison",
     "xbrl:AVGO:revenue:FY2024 ; xbrl:QCOM:revenue:FY2024"),
    ("C05", "Compare the R&D spending of Intel and AMD in 2022", "comparison", "comparison",
     "xbrl:INTC:research_and_development:FY2022 ; xbrl:AMD:research_and_development:FY2022"),
    ("C06", "Which of the eight companies had the highest revenue in fiscal 2022?", "comparison", "comparison",
     "xbrl:*:revenue:FY2022"),
    # ---- multi-hop (needs decomposition, requirement D) -----------------------------------
    ("M01", "How did AMD's revenue change after the Xilinx acquisition closed?", "multihop", "trend",
     "Xilinx closed Feb 2022 -> AMD revenue FY2021 vs FY2022: xbrl:AMD:revenue:FY2021|FY2022"),
    ("M02", "What was Broadcom's revenue in the first full quarter after it completed the VMware acquisition?",
     "multihop", "fact_lookup", "VMware closed Nov 22, 2023 (inside Q1 FY2024, which began ~30 Oct 2023) -> first full quarter Q2 FY2024: xbrl:AVGO:revenue:FY2024Q2"),
    ("M03", "Who was Intel's CFO when the Tower Semiconductor deal was terminated?", "multihop", "relationship",
     "Deal terminated Aug 2023 -> CFO David Zinsner (CFO since January 2022)"),
    ("M04", "Did NVIDIA's revenue grow in the fiscal year after the 2022 China export restrictions began?",
     "multihop", "trend", "Restrictions Aug/Sep 2022 (FY2023) -> xbrl:NVDA:revenue:FY2023|FY2024"),
    ("M05", "What did Micron's CEO say about AI demand in fiscal 2024?", "multihop", "explanation",
     "CEO = Sanjay Mehrotra -> his quotes on AI / HBM demand in FY2024 releases"),
    ("M06", "How did Intel's revenue in the year it announced IDM 2.0 compare with its 2023 revenue?",
     "multihop", "comparison", "IDM 2.0 announced 2021 -> xbrl:INTC:revenue:FY2021|FY2023"),
]

QUARTER_FMT = re.compile(r"FY(\d{4})(?:Q(\d))?")


# ---------------------------------------------------------------------------
# Reference answers from XBRL
# ---------------------------------------------------------------------------
def _fact(con, ticker, metric, period):
    m = QUARTER_FMT.fullmatch(period)
    y, q = int(m.group(1)), m.group(2)
    sql = ("SELECT value, unit, source_form, filed_date FROM financial_facts WHERE ticker=? AND metric=? "
           "AND fiscal_year=? AND " + ("fiscal_quarter=? AND period_type='quarter'" if q
                                       else "fiscal_quarter IS NULL AND period_type='annual'"))
    row = con.execute(sql, (ticker, metric, y, int(q)) if q else (ticker, metric, y)).fetchone()
    return row


def _fmt(v, unit):
    if unit and "share" in unit.lower() or abs(v) < 1000:
        return f"${v:.2f}/share"
    return f"${v / 1e9:.3f}B" if abs(v) >= 1e9 else f"${v / 1e6:.0f}M"


def resolve_reference(spec):
    """'xbrl:...' specs become readable values with their XBRL source; other text is kept."""
    if "xbrl:" not in spec:
        return spec, ""
    con = sqlite3.connect(DB_PATH)
    parts, values = [], []
    for m in re.finditer(r"xbrl:([A-Z*]+):(\w+):([\w|]+)", spec):
        ticker, metric, periods = m.groups()
        tickers = ["NVDA", "INTC", "AMD", "AMAT", "AVGO", "MU", "QCOM", "TXN"] if ticker == "*" else [ticker]
        for t in tickers:
            for p in periods.split("|"):
                row = _fact(con, t, metric, p)
                if row:
                    values.append(f"{t} {metric} {p} = {_fmt(row[0], row[1])}")
                else:
                    values.append(f"{t} {metric} {p} = (no XBRL fact)")
    con.close()
    prefix = spec.split("xbrl:")[0].strip(" ->;")
    parts = ([prefix] if prefix else []) + values
    return "; ".join(parts), "XBRL companyfacts (SEC)"


# ---------------------------------------------------------------------------
# Build query file and candidate pool
# ---------------------------------------------------------------------------
def check_separation(queries):
    from query_intent import TEST_QUERIES, TRAIN_PATH, _norm
    seen = {_norm(q) for qs in TEST_QUERIES.values() for q in qs}
    if TRAIN_PATH.exists():
        seen |= set(pd.read_csv(TRAIN_PATH)["query"].map(_norm))
    clash = [q for q in queries if _norm(q) in seen]
    if clash:
        raise ValueError(f"evaluation queries also used in intent training/test data: {clash}")


def hints(text, query, reference):
    """Help the judge: which key strings occur in the chunk (the judge still decides)."""
    out = []
    for term in re.findall(r'"([^"]+)"', query):
        if term.lower() in text.lower():
            out.append(f'contains "{term}"')
    for v in re.findall(r"\$(-?[\d.]+)([BM])", reference):
        num = float(v[0])
        cands = ({f"{num:.2f}", f"{num:.1f}", f"{num * 1000:,.0f}"} if v[1] == "B" else {f"{num:,.0f}"})
        found = [c for c in cands if c in text]
        if found:
            out.append(f"contains value {found[0]}")
    return "; ".join(dict.fromkeys(out))


def build(verbose=True):
    from retrieval import HybridSearcher
    check_separation([q[1] for q in QUERIES])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for qid, q, qtype, intent, spec in QUERIES:
        ref, src = resolve_reference(spec)
        rows.append({"query_id": qid, "query": q, "query_type": qtype, "intent": intent,
                     "reference_answer": ref, "reference_source": src or "drafted - verify", "reviewed": ""})
    qdf = pd.DataFrame(rows)
    if QUERIES_PATH.exists():                              # keep the user's review / corrections
        old = pd.read_csv(QUERIES_PATH).set_index("query_id")
        for col in ("reference_answer", "reviewed"):
            if col in old:
                qdf[col] = [old.at[i, col] if i in old.index and pd.notna(old.at[i, col]) and str(old.at[i, col])
                            else v for i, v in zip(qdf.query_id, qdf[col])]
    qdf.to_csv(QUERIES_PATH, index=False, encoding="utf-8-sig")

    searcher = HybridSearcher()
    pool = []
    for r in qdf.itertuples():
        found = {}
        for method, depth in POOL_DEPTH.items():
            res = searcher.search(r.query, k=depth, method=method)["results"]
            if res.empty:                                  # e.g. structured lookup with nothing to look up
                continue
            for rank, cid in enumerate(res.chunk_id, 1):
                found.setdefault(cid, {})[method] = rank
        for cid, ranks in found.items():
            c = searcher.corpus[searcher.corpus.chunk_id == cid].iloc[0]
            pool.append({"query_id": r.query_id, "query": r.query, "chunk_id": cid, "doc_id": c.doc_id,
                         "ticker": c.ticker, "doc_type": c.doc_type, "period": c.period, "kind": c.chunk_kind,
                         "found_by": ", ".join(f"{m}#{k}" for m, k in ranks.items()),
                         "hint": hints(c.text, r.query, r.reference_answer),
                         "text": re.sub(r"\s+", " ", c.text), "relevant": ""})
        if verbose:
            print(f"{r.query_id}: {len(found)} candidates")
    pdf = pd.DataFrame(pool)
    if POOL_PATH.exists():                                 # keep judgements already made
        old = pd.read_csv(POOL_PATH, dtype={"relevant": "string"})
        done = {(a, b): v for a, b, v in zip(old.query_id, old.chunk_id, old.relevant) if pd.notna(v) and str(v)}
        pdf["relevant"] = [done.get((a, b), "") for a, b in zip(pdf.query_id, pdf.chunk_id)]
    pdf.to_csv(POOL_PATH, index=False, encoding="utf-8-sig")
    print(f"\n{len(qdf)} queries -> {QUERIES_PATH}")
    print(f"{len(pdf)} candidate chunks to judge (avg {len(pdf) / len(qdf):.1f} per query) -> {POOL_PATH}")
    print(qdf.query_type.value_counts().to_string())
    return qdf, pdf


# ---------------------------------------------------------------------------
# Automatic relevance by answer matching (DPR-style: a passage is relevant if it contains the answer)
# ---------------------------------------------------------------------------
# One query can have several criteria (e.g. one per company in a comparison, one per hop in a
# multi-hop query); a chunk's grade is the best grade over the criteria.
#   tickers  chunk must belong to one of these companies (None = any company)
#   any      list of answer groups (regex, case-insensitive); a group matches if its regex occurs
#   need     how many groups must match for grade 2 (fewer, but >= 1, gives grade 1)
#   require  regexes that must all occur for grade 2 (otherwise at most grade 1)
#   years    chunk's fiscal year must be one of these (None = any year)
# XBRL values in a query's spec are added automatically (see value_criteria). Semantic queries
# (S01-S10) have no answer string and are judged by hand.
def C(tickers, any_, need=1, require=(), years=None):
    return {"tickers": tickers, "any": list(any_), "need": need, "require": list(require), "years": years}


ACQ, DONE, TERM = r"acqui", r"complet|clos(ed|ing)", r"terminat"
ANSWER_CRITERIA = {
    "E01": [C(["INTC"], [r"IDM 2\.0"])],
    "E02": [C(None, [r"CHIPS (and Science )?Act"])],
    "E03": [C(["MU"], [r"HBM3E"])],
    "E04": [C(["NVDA"], [r"Blackwell"])],
    "E05": [C(["AVGO"], [r"VMware Cloud Foundation|\bVCF\b"])],
    "E06": [C(["AMD"], [r"MI300X"])],
    "E07": [C(None, [r"Entity List"])],
    "E08": [C(["TXN"], [r"300[- ]?(millimeter|mm)\b"])],
    "E09": [C(["QCOM"], [r"Snapdragon", r"automotive"], need=2)],
    "E10": [C(["INTC"], [r"\b18A\b"])],
    "N09": [C(["NVDA"], [r"(?<![\d.])1\.74(?!\d)|(?<![\d.])0\.17(?!\d)"], require=[r"dilut"])],
    "T04": [C(["AMD"], [r"gross margin"], require=[r"\d{2}(\.\d)?\s?%"])],
    "R01": [C(["AMD"], [r"Xilinx", r"Pensando", r"Nod\.ai", r"Silo AI", r"ZT Systems"], require=[ACQ])],
    "R02": [C(["INTC"], [r"Gelsinger"], require=[r"chief executive|\bCEO\b"])],
    "R03": [C(["INTC"], [r"Tower"], require=[TERM])],
    "R04": [C(["NVDA"], [r"Kress"], require=[r"chief financial|\bCFO\b"])],
    "R05": [C(["NVDA"], [r"TSMC|Taiwan Semiconductor", r"Samsung"], require=[r"manufactur|foundr|wafer"])],
    "R06": [C(["AVGO"], [r"VMware"], require=[ACQ])],
    "R07": [C(["NVDA"], [r"\bArm\b"], require=[TERM])],
    "R08": [C(["INTC"], [r"\bAMD\b|Advanced Micro", r"NVIDIA", r"Qualcomm", r"\bApple\b", r"TSMC", r"Samsung",
                         r"\bArm\b"], need=2, require=[r"compet"])],
    "R09": [C(["MU"], [r"Mehrotra"], require=[r"chief executive|\bCEO\b|President"])],
    "R10": [C(["QCOM"], [r"Veoneer|Arriver"])],
    "C01": [C(["NVDA"], [r"data center"], require=[r"revenue", r"\$\s?[\d.,]+\s*(billion|million)"], years=[2024]),
            C(["AMD"], [r"data center"], require=[r"revenue", r"\$\s?[\d.,]+\s*(billion|million)"], years=[2023])],
    "M01": [C(["AMD"], [r"Xilinx"], require=[ACQ, DONE])],
    "M02": [C(["AVGO"], [r"VMware"], require=[ACQ, DONE])],
    "M03": [C(["INTC"], [r"Tower"], require=[TERM]),
            C(["INTC"], [r"Zinsner"], require=[r"chief financial|\bCFO\b"])],
    "M04": [C(["NVDA"], [r"export"], require=[r"China"])],
    "M05": [C(["MU"], [r"Mehrotra"], require=[r"\bAI\b|artificial intelligence|HBM"])],
    "M06": [C(["INTC"], [r"IDM 2\.0"])],
}


def _num_patterns(v, unit):
    """Ways a reported dollar value is written in filings and releases."""
    if unit and "share" in str(unit).lower():
        return [rf"(?<![\d.]){re.escape(f'{abs(v):.2f}')}(?!\d)"]
    b, m = abs(v) / 1e9, abs(v) / 1e6
    pats = [rf"(?<![\d.]){re.escape(f'{b:.2f}')}\s*billion", rf"(?<![\d.]){re.escape(f'{b:.1f}')}\s*billion"] if b >= 1 else []
    ms = f"{m:,.0f}"
    pats.append(rf"(?<![\d,.]){re.escape(ms)}(?![\d,])" if m >= 1000 else rf"(?<![\d,.]){ms}\s*million")
    return pats


def value_criteria(spec, qtype):
    """Criteria for the XBRL values named in a reference spec."""
    if "xbrl:" not in spec:
        return []
    con = sqlite3.connect(DB_PATH)
    out = []
    for m in re.finditer(r"xbrl:([A-Z*]+):(\w+):([\w|]+)", spec):
        ticker, metric, periods = m.groups()
        tickers = ["NVDA", "INTC", "AMD", "AMAT", "AVGO", "MU", "QCOM", "TXN"] if ticker == "*" else [ticker]
        for t in tickers:
            groups = []
            for p in periods.split("|"):
                row = _fact(con, t, metric, p)
                if row:
                    groups.append("|".join(_num_patterns(row[0], row[1])))
            # an annual trend needs >= 2 of its values in one chunk for grade 2 (10-K tables show
            # several years); a quarterly release states only its own quarter, so one value is enough
            quarterly = all("Q" in p for p in periods.split("|"))
            if groups:
                out.append(C([t], groups, need=1 if quarterly else min(2, len(groups))))
    con.close()
    return out


def criteria_for(qid, spec, qtype):
    return ANSWER_CRITERIA.get(qid, []) + value_criteria(spec, qtype)


def grade(text, ticker, criteria, period=""):
    best = 0
    for c in criteria:
        if c["tickers"] and ticker not in c["tickers"]:
            continue
        if c.get("years"):
            m = re.search(r"FY(\d{4})", str(period))
            if not m or int(m.group(1)) not in c["years"]:
                continue
        hits = sum(bool(re.search(g, text, re.I)) for g in c["any"])
        if hits >= c["need"] and all(re.search(r, text, re.I) for r in c["require"]):
            return 2
        if hits:
            best = 1
    return best


def describe(criteria):
    parts = []
    for c in criteria:
        who = "/".join(c["tickers"]) if c["tickers"] else "any company"
        txt = f"{who}" + (f" FY{c['years']}" if c.get("years") else "") + f": {c['need']} of [{' ; '.join(c['any'])}]"
        if c["require"]:
            txt += f" + requires [{' ; '.join(c['require'])}]"
        parts.append(txt)
    return " || ".join(parts)


QRELS_PATH = OUT_DIR / "qrels.csv"


def auto_qrels():
    """Grade every chunk in the corpus for every query; hand judgements in the pool override."""
    from retrieval import load_corpus
    corpus = load_corpus()
    corpus = corpus[~corpus.low_info]
    texts = corpus.text.map(lambda t: re.sub(r"\s+", " ", t)).tolist()
    tickers = corpus.ticker.tolist()
    periods = corpus.period.tolist()
    rows, rules = [], {}
    for qid, q, qtype, intent, spec in QUERIES:
        crit = criteria_for(qid, spec, qtype)
        rules[qid] = describe(crit) if crit else "judged by hand (no answer string)"
        if not crit:
            continue
        for cid, t, tk, pe in zip(corpus.chunk_id, texts, tickers, periods):
            g = grade(t, tk, crit, pe)
            if g:
                rows.append({"query_id": qid, "chunk_id": cid, "grade": g, "source": "auto"})
    auto = pd.DataFrame(rows)
    pool = pd.read_csv(POOL_PATH, dtype={"relevant": "string"})
    man = pool[pool.relevant.notna() & (pool.relevant.str.strip() != "")]
    man = pd.DataFrame({"query_id": man.query_id, "chunk_id": man.chunk_id,
                        "grade": man.relevant.astype(float).astype(int),
                        "source": man.judged_by if "judged_by" in man else "manual"})
    hand_only = {q[0] for q in QUERIES if not criteria_for(q[0], q[4], q[2])}
    # manual judgements replace automatic grades for the same (query, chunk)
    key = set(zip(man.query_id, man.chunk_id))
    auto = auto[[k not in key for k in zip(auto.query_id, auto.chunk_id)]] if len(auto) else auto
    qrels = pd.concat([auto, man], ignore_index=True)
    qrels = qrels[qrels.grade > 0].sort_values(["query_id", "grade"], ascending=[True, False])
    qrels.to_csv(QRELS_PATH, index=False, encoding="utf-8-sig")

    qdf = pd.read_csv(QUERIES_PATH)
    qdf["match_rule"] = qdf.query_id.map(rules)
    qdf.to_csv(QUERIES_PATH, index=False, encoding="utf-8-sig")

    per_q = qrels.groupby("query_id").grade.agg(n_rel="size", n_grade2=lambda g: (g == 2).sum())
    per_q = per_q.reindex([q[0] for q in QUERIES]).fillna(0).astype(int)
    print(f"{len(qrels)} relevant (query, chunk) pairs -> {QRELS_PATH}")
    print(f"auto-graded queries: {60 - len(hand_only)}; judged by hand: {sorted(hand_only)}")
    print(per_q.T.to_string())
    no2 = per_q[per_q.n_grade2 == 0].index.tolist()
    print(f"queries without any grade-2 chunk: {no2}")
    return qrels


def agreement():
    """Automatic grade vs the hand judgements made for auto-graded queries (quality of answer matching)."""
    from retrieval import load_corpus
    corpus = load_corpus().set_index("chunk_id")
    frames = [pd.read_csv(p, dtype={"relevant": "string"}) for p in (POOL_PATH, OUT_DIR / "relevance_pool_full_backup.csv")
              if p.exists()]
    pool = pd.concat(frames).drop_duplicates(["query_id", "chunk_id"])
    pool = pool[pool.relevant.notna() & (pool.relevant.str.strip() != "")]
    spec = {q[0]: (q[4], q[2]) for q in QUERIES}
    rows = []
    for r in pool.itertuples():
        crit = criteria_for(r.query_id, *spec[r.query_id])
        if not crit:
            continue
        c = corpus.loc[r.chunk_id]
        rows.append({"query_id": r.query_id, "chunk_id": r.chunk_id, "manual": int(float(r.relevant)),
                     "auto": grade(re.sub(r"\s+", " ", c.text), c.ticker, crit, c.period)})
    df = pd.DataFrame(rows)
    if df.empty:
        print("no hand judgements on auto-graded queries yet")
        return df
    df.to_csv(OUT_DIR / "auto_vs_manual.csv", index=False, encoding="utf-8-sig")
    exact = (df.manual == df.auto).mean()
    binary = ((df.manual > 0) == (df.auto > 0)).mean()
    print(f"{len(df)} hand-judged chunks: exact grade agreement {exact:.2f}, relevant/not agreement {binary:.2f}")
    print(pd.crosstab(df.manual, df.auto, rownames=["manual"], colnames=["auto"]).to_string())
    return df


def evidence():
    """Attach to every query the source passage that supports its reference answer (audit trail).
    Auto-graded queries: the best grade-2 chunk with the matched text around it. Hand/AI-judged
    queries: the first chunk judged 2."""
    from retrieval import load_corpus
    corpus = load_corpus().set_index("chunk_id")
    qrels = pd.read_csv(QRELS_PATH)
    qdf = pd.read_csv(QUERIES_PATH)
    pref = {"earnings_release": 0, "cfo_commentary": 1, "10-K": 2}
    ev_id, ev_txt, ver = [], [], []
    for qid, q, qtype, intent, spec in QUERIES:
        cand = qrels[(qrels.query_id == qid) & (qrels.grade == 2)]
        if cand.empty:
            ev_id.append(""); ev_txt.append(""); ver.append("no supporting passage found - check by hand")
            continue
        cand = cand.assign(p=[pref.get(corpus.at[c, "doc_type"], 3) for c in cand.chunk_id]).sort_values("p")
        cid = cand.chunk_id.iloc[0]
        c = corpus.loc[cid]
        text = re.sub(r"\s+", " ", c.text)
        pos = 0
        for crit in criteria_for(qid, spec, qtype):
            for g in crit["any"]:
                m = re.search(g, text, re.I)
                if m:
                    pos = m.start(); break
            if pos:
                break
        ev_id.append(cid)
        ev_txt.append(f"[{c.ticker} {c.doc_type} {c.period}] ..." + text[max(0, pos - 200):pos + 250] + "...")
        ver.append(f"answer found in source document ({cand.source.iloc[0]})")
    qdf["evidence_chunk"], qdf["evidence_text"], qdf["verified_by"] = ev_id, ev_txt, ver
    qdf.to_csv(QUERIES_PATH, index=False, encoding="utf-8-sig")
    print(qdf.verified_by.value_counts().to_string())
    return qdf


# ---------------------------------------------------------------------------
# Interactive judging
# ---------------------------------------------------------------------------
def _highlight(text, query):
    words = {w for w in re.findall(r"[A-Za-z0-9.&-]{3,}", query)
             if w.lower() not in {"what", "which", "does", "did", "how", "the", "and", "for", "with", "about", "from",
                                  "its", "say", "describe", "during", "after", "between"}}
    for w in sorted(words, key=len, reverse=True):
        text = re.sub(rf"(?i)\b({re.escape(w)})\b", r">>\1<<", text)
    return text


def shrink():
    """Cut an existing pool down to POOL_DEPTH without re-running retrieval; judgements are kept."""
    pool = pd.read_csv(POOL_PATH, dtype={"relevant": "string"})
    keep, found = [], []
    for fb in pool.found_by:
        ranks = {m: int(k) for m, k in re.findall(r"(\w+)#(\d+)", fb) if int(k) <= POOL_DEPTH.get(m, 0)}
        keep.append(bool(ranks))
        found.append(", ".join(f"{m}#{k}" for m, k in ranks.items()))
    pool["found_by"] = found
    pool = pool[keep]
    pool.to_csv(POOL_PATH, index=False, encoding="utf-8-sig")
    print(f"pool cut to {len(pool)} candidates ({len(pool) / pool.query_id.nunique():.1f} per query)")
    status()


def suggest(r, parsed):
    """A suggested grade shown to the judge (Enter accepts it); the judge's answer is what is stored."""
    if isinstance(r.hint, str) and r.hint:
        return "2", r.hint
    years = parsed["years"]
    m = re.search(r"FY(\d{4})", str(r.period))
    if years and m:
        lo, hi = min(years), max(years)
        if not (lo - 1 <= int(m.group(1)) <= hi + 1):      # +-1: fiscal vs calendar years, prior-year comparisons
            return "0", f"chunk is {r.period}, query asks about {lo}" + (f"-{hi}" if hi != lo else "")
    return "", ""


def judge(prefix=""):
    """prefix limits judging to some queries, e.g. "S" = the semantic queries S01-S10."""
    from retrieval import parse_query
    pool = pd.read_csv(POOL_PATH, dtype={"relevant": "string"})
    queries = pd.read_csv(QUERIES_PATH).set_index("query_id")
    todo = [i for i in pool.index if (pd.isna(pool.at[i, "relevant"]) or not str(pool.at[i, "relevant"]).strip())
            and str(pool.at[i, "query_id"]).startswith(prefix)]
    print(f"{len(pool) - len(todo)} of {len(pool)} judged. Keys: 2 = answers it, 1 = partly useful, "
          f"0 = not relevant, s = skip, q = save and quit\n")
    for n, i in enumerate(todo, 1):
        r = pool.loc[i]
        print("=" * 100)
        sug, why = suggest(r, parse_query(r.query))
        print(f"[{n}/{len(todo)}] {r.query_id}: {r.query}")
        print(f"reference: {queries.at[r.query_id, 'reference_answer']}")
        print(f"chunk: {r.ticker} {r.doc_type} {r.period} ({r.kind})" + (f"   hint: {r.hint}" if
                                                                          isinstance(r.hint, str) and r.hint else ""))
        print("-" * 100)
        print(_highlight(r.text, r.query)[:2500])
        if sug:
            print(f"\nsuggested: {sug}  ({why}) - press Enter to accept, or type your own grade")
        while True:
            a = input("\nrelevance [2/1/0, s, q]: ").strip().lower() or sug
            if a in ("2", "1", "0", "s", "q"):
                break
        if a == "q":
            break
        if a != "s":
            pool.at[i, "relevant"] = a
            pool.to_csv(POOL_PATH, index=False, encoding="utf-8-sig")       # save after every answer
    status(prefix)


def status(prefix=""):
    pool = pd.read_csv(POOL_PATH, dtype={"relevant": "string"})
    pool = pool[pool.query_id.str.startswith(prefix)]
    done = pool.relevant.notna() & (pool.relevant.str.strip() != "")
    print(f"judged {int(done.sum())} of {len(pool)} candidates "
          f"({pool[done].query_id.nunique()} of {pool.query_id.nunique()} queries started)")
    if done.any():
        print(pool[done].relevant.value_counts().rename({"2": "2 answers", "1": "1 partial", "0": "0 not"}).to_string())


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    args = sys.argv[2:]
    {"build": build, "judge": judge, "status": status, "shrink": shrink, "qrels": auto_qrels,
     "agreement": agreement, "evidence": evidence}[cmd](*args)
