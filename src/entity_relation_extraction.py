"""
Named entity and relationship extraction for FinDoc AI  (requirement A).

Input : text chunks in the registry (canonical, non-boilerplate chunks only - the
        near-duplicate module already marked repeated text, so the same sentence is
        not processed hundreds of times).
Output: registry tables `entities` and `relations`.

1. Entities  -  hybrid statistical + rule-based
   * spaCy en_core_web_sm statistical NER (CNN, trained on OntoNotes 5):
       PERSON, ORG, GPE, DATE, MONEY, PERCENT, PRODUCT, LAW ...
   * A finance EntityRuler placed BEFORE the statistical NER, so its matches win:
       COMPANY     the 8 companies and their counterparties (TSMC, VMware, Xilinx, ...),
                   normalised to a canonical name / ticker ("Intel Corporation" -> INTC)
       FIN_METRIC  revenue, gross margin, EPS, free cash flow ... normalised to the same
                   metric names as the XBRL table (revenue, net_income, eps_diluted ...)
       SEGMENT     business segments (Data Center, Gaming, CCG, QCT, Analog ...)
   * Regular expressions for FISCAL_PERIOD ("fourth quarter of fiscal 2024", "Q3 FY23")
     normalised to FY2024Q4 / FY2023Q3 / FY2024.
   * MONEY and PERCENT values are normalised to numbers ("$22.1 billion" -> 2.21e10).
   Why hybrid: generic NER does not know that "QCT" is a segment or that "TI" is a
   company, and it labels "Q4 FY24" as a DATE without a usable value; the rules add
   domain knowledge, spaCy adds coverage (people, unseen organisations, places).

2. Relations  -  pattern-based extraction over sentences that contain the entities
     reports_metric   (company, metric = value, period, GAAP/non-GAAP, change %, segment)
     guides_metric    forward-looking version of the above (outlook / expects)
     acquires         (acquirer, target, status: announced | completed | terminated, value)
     holds_role       (person, role at company; appointed / departing)
     partners_with, has_customer, has_supplier, competes_with   (company, organisation)
   "We / our / the Company" is resolved to the company that published the document.
   Each relation stores the evidence sentence and its character offsets, so every
   extracted fact is traceable to its source (requirement E).
"""

import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:                                        # pasted into a notebook cell
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
ROOT = SRC_DIR.parent
DB_PATH = ROOT / "data" / "registry" / "findoc_registry.db"
OUT_DIR = ROOT / "evaluation" / "ner"
SPACY_MODEL = "en_core_web_sm"

# ---------------------------------------------------------------------------
# Domain knowledge
# ---------------------------------------------------------------------------
COMPANIES = {   # canonical name -> aliases (matched case-sensitively, see _phrase_pattern)
    "NVDA": ["NVIDIA", "NVIDIA Corporation", "Nvidia"],
    "INTC": ["Intel", "Intel Corporation"],
    "AMD": ["AMD", "Advanced Micro Devices"],
    "AMAT": ["Applied Materials", "Applied Materials, Inc."],
    "AVGO": ["Broadcom", "Broadcom Inc."],
    "MU": ["Micron", "Micron Technology"],
    "QCOM": ["Qualcomm", "QUALCOMM", "Qualcomm Incorporated", "Qualcomm Technologies"],
    "TXN": ["Texas Instruments", "TI"],
    # counterparties that appear in the filings
    "TSMC": ["TSMC", "Taiwan Semiconductor Manufacturing Company", "Taiwan Semiconductor"],
    "Samsung": ["Samsung", "Samsung Electronics"], "SK hynix": ["SK hynix", "SK Hynix"],
    "Xilinx": ["Xilinx"], "VMware": ["VMware"], "Tower Semiconductor": ["Tower Semiconductor", "Tower"],
    "Arm": ["Arm", "Arm Limited", "ARM"], "Mellanox": ["Mellanox"], "Kokusai Electric": ["Kokusai Electric", "Kokusai"],
    "ZT Systems": ["ZT Systems"], "Apollo": ["Apollo"], "Brookfield": ["Brookfield"], "Pensando": ["Pensando"],
    "Solidigm": ["Solidigm"], "Mobileye": ["Mobileye"], "Altera": ["Altera"], "Nuvia": ["NUVIA", "Nuvia"],
    "Veoneer": ["Veoneer"], "Arriver": ["Arriver"], "Silo AI": ["Silo AI"], "Nod.ai": ["Nod.ai"],
    "Apple": ["Apple"], "Microsoft": ["Microsoft"], "Google": ["Google", "Alphabet"], "Amazon": ["Amazon", "AWS"],
    "Meta": ["Meta", "Meta Platforms"], "Huawei": ["Huawei"], "Dell": ["Dell"], "HP": ["HP Inc."],
    "Lenovo": ["Lenovo"], "Oracle": ["Oracle"], "GlobalFoundries": ["GlobalFoundries", "GLOBALFOUNDRIES"],
    "UMC": ["UMC", "United Microelectronics"], "Foxconn": ["Foxconn", "Hon Hai"],
    "Lam Research": ["Lam Research"], "KLA": ["KLA"], "ASML": ["ASML"], "Tokyo Electron": ["Tokyo Electron"],
    "Analog Devices": ["Analog Devices"], "Infineon": ["Infineon"], "NXP": ["NXP"], "STMicroelectronics": ["STMicroelectronics"],
    "Marvell": ["Marvell"], "MediaTek": ["MediaTek"], "Western Digital": ["Western Digital"], "Kioxia": ["Kioxia"],
    "Cisco": ["Cisco"], "Hewlett Packard Enterprise": ["Hewlett Packard Enterprise", "HPE"],
}
OUR_TICKERS = {"NVDA", "INTC", "AMD", "AMAT", "AVGO", "MU", "QCOM", "TXN"}

METRICS = {     # canonical metric (aligned with xbrl_processing.py where possible) -> phrases
    "revenue": ["revenue", "revenues", "net revenue", "net revenues", "net sales", "total revenue"],
    "gross_margin": ["gross margin", "gross margins"],
    "gross_profit": ["gross profit"],
    "operating_income": ["operating income", "income from operations", "operating profit"],
    "operating_margin": ["operating margin"],
    "net_income": ["net income", "net earnings", "net loss"],
    "operating_income_loss": ["operating loss"],
    "eps_diluted": ["earnings per share", "earnings per diluted share", "diluted earnings per share", "EPS",
                    "diluted EPS", "earnings per diluted share"],
    "operating_expenses": ["operating expenses", "opex"],
    "research_and_development": ["research and development", "R&D"],
    "operating_cash_flow": ["cash flow from operations", "cash from operations", "operating cash flow",
                            "cash flows from operating activities", "net cash provided by operating activities"],
    "free_cash_flow": ["free cash flow"],
    "capital_expenditure": ["capital expenditures", "capital expenditure", "capex", "gross capital investments"],
    "dividend": ["dividend", "dividends", "quarterly dividend", "cash dividend"],
    "share_repurchase": ["share repurchases", "stock repurchases", "share repurchase", "buybacks"],
    "inventory": ["inventory", "inventories"],
    "cash": ["cash and cash equivalents", "cash, cash equivalents and marketable securities"],
    "debt": ["total debt", "long-term debt"],
    "backlog": ["backlog"],
}

SEGMENTS = ["Data Center", "Gaming", "Professional Visualization", "Automotive", "OEM and Other",
            "Compute & Networking", "Graphics", "Client", "Embedded", "Semi-Custom", "Computing and Graphics",
            "Enterprise, Embedded and Semi-Custom", "Client Computing Group", "CCG", "Data Center and AI", "DCAI",
            "Network and Edge", "NEX", "Intel Foundry", "Intel Foundry Services", "IFS", "Intel Products",
            "QCT", "QTL", "Handsets", "IoT", "Semiconductor Systems", "Applied Global Services", "AGS",
            "Display and Adjacent Markets", "Analog", "Embedded Processing", "Semiconductor Solutions",
            "Infrastructure Software", "Compute and Networking Business Unit", "CNBU", "Mobile Business Unit",
            "MBU", "Storage Business Unit", "SBU", "Embedded Business Unit", "EBU", "Cloud Memory Business Unit",
            "Compute and Networking"]

ROLE = (r"\b(?:chief executive officer|chief financial officer|chief operating officer|chief technology officer|"
        r"chief accounting officer|chief legal officer|general counsel|executive chairman|chairman of the board|"
        r"chairman|president(?: and chief executive officer)?|CEO|CFO|COO|CTO|"
        r"(?:executive |senior )?vice president(?:,? [A-Z][\w&]*(?: [A-Z&][\w&]*){0,4})?|"
        r"(?:board )?director|member of (?:its|the) board of directors)\b")
ROLE_RE = re.compile(ROLE, re.I)
# words that may stand before a metric and still mean the whole company
COMPANY_LEVEL = {"gaap", "non-gaap", "total", "net", "quarterly", "record", "company", "consolidated", "our", "the",
                 "full-year", "fiscal-year", "first-quarter", "second-quarter", "third-quarter", "fourth-quarter",
                 "annual", "a", "its", "reported", "adjusted", "diluted", "and", "of", "with", "in", "was", "were",
                 "had", "achieved", "delivered", "generated", "posted", "recorded", "quarter", "year", "fiscal"}
SUB_METRIC_WORDS = {"other", "licensing", "equipment", "services", "service", "product", "products", "segment",
                    "notebook", "desktop", "server", "network", "software", "hardware", "memory", "foundry",
                    "subscription", "royalty", "license", "interest", "tax", "pre-tax"}
NEGATIVE_METRICS = {"operating_income_loss": "operating_income"}   # loss phrases -> negative value
QUARTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12, "k": 1e3, "m": 1e6, "mm": 1e6,
         "b": 1e9, "bn": 1e9}


# ---------------------------------------------------------------------------
# spaCy pipeline
# ---------------------------------------------------------------------------
def _phrase_pattern(phrase, case_sensitive):
    toks = re.findall(r"\w+|[^\w\s]", phrase)
    key = "ORTH" if case_sensitive else "LOWER"
    return [{key: t if case_sensitive else t.lower()} for t in toks]


def build_nlp(model=SPACY_MODEL):
    import spacy
    from spacy.language import Language
    from spacy.util import compile_prefix_regex

    nlp = spacy.load(model, exclude=["lemmatizer"])
    # Bullets are glued to the next word in the cleaned text ("•Revenue"); split them off.
    prefixes = list(nlp.Defaults.prefixes) + [r"[•▪·]"]
    nlp.tokenizer.prefix_search = compile_prefix_regex(prefixes).search

    if "line_sentences" not in Language.factories:
        @Language.component("line_sentences")
        def line_sentences(doc):
            """Line breaks and bullets always start a new sentence: press releases are full
            of bullet lists and headings without final punctuation, which the parser would
            otherwise merge into one long 'sentence'."""
            for i, tok in enumerate(doc[1:], 1):
                if "\n" in doc[i - 1].text_with_ws or tok.text in ("•", "▪", "·"):
                    tok.is_sent_start = True
            return doc
    nlp.add_pipe("line_sentences", before="parser")
    ruler = nlp.add_pipe("entity_ruler", before="ner", config={"overwrite_ents": True})
    patterns = []
    for canon, aliases in COMPANIES.items():
        for a in aliases:                                # company names: case-sensitive ("TI" != "ti")
            patterns.append({"label": "COMPANY", "pattern": _phrase_pattern(a, True), "id": canon})
    for canon, phrases in METRICS.items():
        for p in phrases:
            patterns.append({"label": "FIN_METRIC", "pattern": _phrase_pattern(p, p.isupper() or "&" in p),
                             "id": canon})
    for s in SEGMENTS:
        patterns.append({"label": "SEGMENT", "pattern": _phrase_pattern(s, True), "id": s})
    ruler.add_patterns(patterns)
    return nlp


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
PERIOD_PATTERNS = [
    # "fourth quarter of fiscal 2024", "third-quarter 2022", "second quarter of fiscal year 2023"
    (re.compile(r"\b(first|second|third|fourth)[\s-]+quarter\s+(?:of\s+)?(?:fiscal\s+)?(?:year\s+)?(?:fiscal\s+)?"
                r"(20\d\d)\b", re.I), lambda m: f"FY{m.group(2)}Q{QUARTER_WORDS[m.group(1).lower()]}"),
    # "fiscal 2024 fourth quarter"
    (re.compile(r"\bfiscal\s+(?:year\s+)?(20\d\d)\s+(first|second|third|fourth)[\s-]+quarter", re.I),
     lambda m: f"FY{m.group(1)}Q{QUARTER_WORDS[m.group(2).lower()]}"),
    # "Q4 FY24", "Q3 2023", "Q1 fiscal 2025"
    (re.compile(r"\bQ([1-4])\s*(?:FY|fiscal\s*)?\s*'?(20\d\d|\d\d)\b", re.I),
     lambda m: f"FY{_yr(m.group(2))}Q{m.group(1)}"),
    # "2022 vs. 2021" (10-K comparison headings) -> the first year
    (re.compile(r"\b(20\d\d)\s+(?:vs\.?|versus|compared to)\s+20\d\d\b", re.I), lambda m: f"FY{m.group(1)}"),
    # "fiscal 2024", "fiscal year 2023", "FY24", "full year 2022"
    (re.compile(r"\b(?:fiscal\s+(?:year\s+)?|FY\s*'?|full[\s-]+year\s+)(20\d\d|\d\d)\b", re.I),
     lambda m: f"FY{_yr(m.group(1))}"),
    # "in 2022", "during 2023", "for 2021" (calendar-year reporters such as INTC, AMD, TXN)
    (re.compile(r"\b(?:in|during|for|of)\s+(20\d\d)\b(?!\s*[-,]\s*\d)", re.I), lambda m: f"FY{m.group(1)}"),
]


def _yr(y):
    y = int(y)
    return y + 2000 if y < 100 else y


def _next_period(doc_period, quarter=None):
    """Period that guidance in a document refers to: the named quarter (in the next fiscal
    year if it is not after the document's quarter), else the quarter after the document's."""
    m = re.match(r"FY(\d{4})(?:Q(\d))?", doc_period or "")
    if not m:
        return doc_period, "document"
    fy, q = int(m.group(1)), int(m.group(2) or 4)
    if quarter:
        return f"FY{fy + 1 if quarter <= q else fy}Q{quarter}", "guidance_quarter"
    return (f"FY{fy + 1}Q1" if q == 4 else f"FY{fy}Q{q + 1}"), "next_quarter_assumed"


def find_periods(text):
    """Non-overlapping fiscal-period mentions: (start, end, surface, normalised)."""
    found, taken = [], []
    for rx, norm in PERIOD_PATTERNS:
        for m in rx.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            found.append((m.start(), m.end(), m.group(0), norm(m)))
    return sorted(found)


MONEY_RE = re.compile(r"\(?-?\$\s?\(?(\d[\d,]*(?:\.\d+)?)\)?\s*(thousand|million|billion|trillion|bn|mm|[kmb])?\b", re.I)


def parse_money(text):
    m = MONEY_RE.search(text or "")
    if not m:
        return None
    value = float(m.group(1).replace(",", ""))
    scale = SCALE.get((m.group(2) or "").lower(), 1.0)
    negative = text.strip().startswith("(") or "-$" in text or "$(" in text
    return -value * scale if negative else value * scale


def parse_percent(text):
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", text or "", re.I)
    return float(m.group(1)) if m else None


def normalise(ent_label, text, ent_id):
    if ent_label in ("COMPANY", "FIN_METRIC", "SEGMENT") and ent_id:
        return ent_id
    if ent_label == "MONEY":
        v = parse_money(text)
        return None if v is None else f"{v:.6g} USD"
    if ent_label == "PERCENT":
        v = parse_percent(text)
        return None if v is None else f"{v:g}%"
    if ent_label == "ORG":
        for canon, aliases in COMPANIES.items():
            if text.strip() in aliases:
                return canon
    return None


# ---------------------------------------------------------------------------
# Relation patterns (applied per sentence)
# ---------------------------------------------------------------------------
CHANGE_RE = re.compile(r"\b(up|down|increased|decreased|grew|declined|rose|fell|higher|lower)\s+(?:by\s+)?"
                       r"(\d+(?:\.\d+)?)\s*(%|percent|bps|basis points|points)", re.I)
FORWARD_RE = re.compile(r"\b(expects?|expected|expecting|outlook|guidance|anticipates?|forecasts?|projects?|"
                        r"is expected to be|to be approximately)\b", re.I)
WE_RE = re.compile(r"\b(we|our|us|the company|the corporation)\b", re.I)
ACQ_COMPLETED = re.compile(r"\b(completed|completes|closed|closes|finalized)\b.{0,40}\b(acquisition|purchase)\b|\bacquired\b", re.I)
ACQ_TERMINATED = re.compile(r"\bterminat\w*\b", re.I)
ACQ_RE = re.compile(r"\b(acquire[sd]?|acquisition of|to acquire|purchase of|merger with|acquiring)\b", re.I)
APPOINT_RE = re.compile(r"\b(appoint\w*|named|names|elected|promoted|joins?|joined|hired|succeed\w*)\b", re.I)
DEPART_RE = re.compile(r"\b(retire\w*|step(?:s|ped)? down|resign\w*|depart\w*|left the company|leave the company)\b", re.I)
PARTNER_RE = re.compile(r"\b(partnership|collaboration|collaborate|strategic alliance|alliance|joint venture|"
                        r"agreement|partnered|partner(?:s|ing)?) with\b", re.I)
CUSTOMER_RE = re.compile(r"\bcustomers?\b[^.]{0,60}\b(such as|including|include)\b", re.I)
SUPPLIER_RE = re.compile(r"\b(suppliers?|foundr(?:y|ies)|manufactur\w+ partners?|subcontractors?|"
                         r"we rely on|rely on)\b[^.]{0,80}\b(such as|including|include|on)\b", re.I)
COMPETE_RE = re.compile(r"\bcompet\w*\b", re.I)
NOT_ORGS = {"IP", "ERP", "COVID-19", "COVID", "GAAP", "SEC", "US", "U.S.", "EU", "AI", "R&D", "CPU", "GPU", "PC",
            "IT", "ESG", "CEO", "CFO", "Board", "the Board", "Company", "Nasdaq", "NASDAQ", "FASB", "IRS", "OEM",
            "OEMs", "ODM", "ODMs", "IDM", "IDM 2.0", "EUV", "DRAM", "NAND", "HBM", "5G", "IoT", "AV", "CHIPS Act"}


def is_real_org(e):
    """Known companies always; other spaCy ORGs only if they look like a proper name."""
    if e["label"] == "COMPANY":
        return True
    name = e["text"].strip()
    return (e["label"] == "ORG" and name not in NOT_ORGS and len(name) > 2
            and not re.search(r"\d", name) and name[0].isupper())


def extract_relations(sent, ents, periods, doc_company, doc_period, doc_type, context_segment=None):
    """ents: list of dicts (label, text, norm, start, end) inside the sentence, offsets
    relative to the sentence. Returns relation dicts."""
    s = sent
    out = []
    companies = [e for e in ents if e["label"] == "COMPANY" or (e["label"] == "ORG" and e["norm"])]
    orgs = [e for e in ents if e["label"] in ("COMPANY", "ORG") and is_real_org(e)]
    persons = [e for e in ents if e["label"] == "PERSON"]
    metrics = [e for e in ents if e["label"] == "FIN_METRIC"]
    values = [e for e in ents if e["label"] in ("MONEY", "PERCENT")]
    segments = [e for e in ents if e["label"] == "SEGMENT"]

    def subject_before(pos):
        """Nearest of OUR companies mentioned before pos, else the document's company."""
        cands = [c for c in companies if c["end"] <= pos and (c["norm"] in OUR_TICKERS)]
        return cands[-1]["norm"] if cands else doc_company

    forward = bool(FORWARD_RE.search(s))
    gaap = "non-GAAP" if re.search(r"non-gaap", s, re.I) else ("GAAP" if re.search(r"\bgaap\b", s, re.I) else None)

    # --- 1. metric = value --------------------------------------------------
    for i, m in enumerate(metrics):
        limit = metrics[i + 1]["start"] if i + 1 < len(metrics) else len(s)
        window_end = min(limit, m["end"] + 120)
        want = ("PERCENT",) if m["norm"] in ("gross_margin", "operating_margin") else ("MONEY",)
        vals = [v for v in values if v["label"] in want and m["end"] <= v["start"] < window_end]
        if not vals:
            continue
        v = vals[0]
        between = s[m["end"]:v["start"]].lower()
        if re.search(r"\b(compared|versus|vs\.?|from|by)\b", between):    # comparison or change amount
            continue
        if re.search(r"(compared (?:to|with)|versus|vs\.?|reduction (?:to|in)|increase (?:to|in)|decrease (?:to|in)|"
                     r"impact(?:ed)? (?:on|to)?|benefit(?:ed)?|charge to|change in|growth in)\s*(?:the\s+|our\s+)?$",
                     s[max(0, m["start"] - 30):m["start"]], re.I):
            continue
        value = parse_money(v["text"]) if v["label"] == "MONEY" else parse_percent(v["text"])
        if value is None:
            continue
        metric = m["norm"]
        prev = re.findall(r"([\w’'-]+)\W*$", s[max(0, m["start"] - 30):m["start"]])
        prev = prev[0] if prev else ""
        after_metric = s[m["end"]:m["end"] + 30].lower()
        if re.match(r"\s*carry", after_metric) or (prev.lower() == "net" and m["text"].lower() == "operating loss"):
            continue                                                  # net operating loss carryforwards (tax)
        qualifier = None
        if prev and prev.lower() not in COMPANY_LEVEL and (prev[0].isupper() or prev.lower() in SUB_METRIC_WORDS) \
                and prev.lower() not in {w.lower() for w in COMPANIES.get(doc_company, [])} and prev != doc_company:
            qualifier = prev                                          # "Notebook revenue", "Other revenue", "Xilinx ..."
        if re.match(r"\s*attributable to", after_metric):
            qualifier = "attributable"
        if metric in NEGATIVE_METRICS or m["text"].lower() == "net loss":
            metric = NEGATIVE_METRICS.get(metric, metric)
            value = -abs(value)
        # period: the mention closest after the value (e.g. "$1.0 billion in 2022"), else the
        # nearest one before the metric, else the document's own period
        after = [p for p in periods if v["end"] <= p[0] <= v["end"] + 40
                 and not re.search(r"(from|versus|vs\.?|compared (?:to|with)|prior|last)\s*$", s[v["end"]:p[0]], re.I)]
        before = [p for p in periods if p[1] <= m["start"]]
        per = after[:1] or before[-1:] or [p for p in periods if p[0] < window_end][:1]
        period = per[0][3] if per else doc_period
        period_source = "sentence" if per else "document"
        if not per and re.search(r"\b(fiscal[\s-]+year|full[\s-]+year|for the year|annual)\b", s, re.I) \
                and not re.search(r"\bquarter\b", s[:v["end"]], re.I) and doc_period:
            period, period_source = doc_period.split("Q")[0], "document_year"
        if forward and not per:
            # guidance without an explicit year refers to a coming period
            qm = re.search(r"\b(first|second|third|fourth)[\s-]+quarter\b", s, re.I)
            period, period_source = _next_period(doc_period, QUARTER_WORDS[qm.group(1).lower()] if qm else None)
        before_metric = s[max(0, m["start"] - 14):m["start"]].lower()
        basis = ("non-GAAP" if "non-gaap" in before_metric or "adjusted" in before_metric
                 else "GAAP" if "gaap" in before_metric else gaap)
        seg = [g for g in segments if g["end"] <= m["start"] and m["start"] - g["end"] < 25]
        segment = seg[-1]["norm"] if seg else (qualifier or context_segment)
        change = CHANGE_RE.search(s[v["end"]:v["end"] + 120])
        attrs = {"metric": metric, "value": value, "unit": "USD" if v["label"] == "MONEY" else "%",
                 "period": period, "period_source": period_source,
                 "basis": basis, "segment": segment, "value_text": v["text"],
                 "segment_source": "sentence" if seg else "qualifier" if qualifier else ("heading" if segment else None)}
        if change:
            sign = -1 if change.group(1).lower() in ("down", "decreased", "declined", "fell", "lower") else 1
            attrs["change"] = sign * float(change.group(2))
            attrs["change_unit"] = "%" if change.group(3).lower() in ("%", "percent") else "bps"
        obj = f"{metric}{'[' + attrs['segment'] + ']' if attrs['segment'] else ''} = {value:.6g} {attrs['unit']}"
        out.append({"subject": subject_before(m["start"]), "predicate": "guides_metric" if forward else "reports_metric",
                    "object": obj + (f" @ {period}" if period else ""), "attributes": attrs,
                    "confidence": (0.4 if doc_type == "earnings_presentation" else
                                   0.5 if doc_type == "10-K" and not segment else 0.85 if per else 0.7)})

    # --- 2. acquisitions ----------------------------------------------------
    acq = ACQ_RE.search(s)
    if acq:
        targets = [o for o in orgs if acq.end() <= o["start"] <= acq.end() + 60 and o["norm"] != doc_company]
        if targets:
            t = targets[0]
            buyer = subject_before(acq.start())
            status = ("terminated" if ACQ_TERMINATED.search(s) else
                      "completed" if ACQ_COMPLETED.search(s) else "announced")
            money = [parse_money(v["text"]) for v in values if v["label"] == "MONEY"]
            target = t["norm"] or t["text"]
            if target != buyer:
                out.append({"subject": buyer, "predicate": "acquires", "object": target,
                            "attributes": {"status": status, "value_usd": money[0] if money else None},
                            "confidence": 0.8 if t["label"] == "COMPANY" else 0.6})

    # --- 3. people and roles --------------------------------------------------
    for p in persons:
        if len(p["text"].split()) < 2:
            continue                                       # single names are usually not people here
        window = s[max(0, p["start"] - 40):p["end"] + 60]
        role = ROLE_RE.search(window)
        if not role:
            continue
        org = [c for c in companies if c["norm"] in OUR_TICKERS]
        company = org[0]["norm"] if org else doc_company
        event = "appointed" if APPOINT_RE.search(s) else ("departing" if DEPART_RE.search(s) else "current")
        out.append({"subject": p["text"], "predicate": "holds_role", "object": f"{role.group(0)} of {company}",
                    "attributes": {"role": role.group(0), "company": company, "event": event},
                    "confidence": 0.8})

    # --- 4. organisation-to-organisation relations ---------------------------
    def link(regex, predicate, conf, only_10k=False):
        if only_10k and doc_type != "10-K":
            return
        m = regex.search(s)
        if not m:
            return
        subj = subject_before(m.start()) if WE_RE.search(s[:m.start()]) or not companies else subject_before(m.start())
        if predicate in ("has_customer", "has_supplier") and re.search(r"\bcompetitors?\b", s[:m.start()], re.I):
            return                                 # "our competitors rely on TSMC" is not OUR supplier
        for o in orgs:
            name = o["norm"] or o["text"]
            if m.end() <= o["start"] <= m.end() + 150 and name != subj:
                out.append({"subject": subj, "predicate": predicate, "object": name,
                            "attributes": {"cue": m.group(0)}, "confidence": conf})

    link(PARTNER_RE, "partners_with", 0.7)
    link(CUSTOMER_RE, "has_customer", 0.7)
    link(SUPPLIER_RE, "has_supplier", 0.7)
    if COMPETE_RE.search(s) and doc_type == "10-K":
        for o in orgs:
            name = o["norm"] or o["text"]
            if name != doc_company and o["label"] == "COMPANY":
                out.append({"subject": doc_company, "predicate": "competes_with", "object": name,
                            "attributes": {"cue": "compet*"}, "confidence": 0.6})
    return out


# ---------------------------------------------------------------------------
# Registry I/O and driver
# ---------------------------------------------------------------------------
def connect(db_path=DB_PATH):
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    have = {r[1] for r in con.execute("PRAGMA table_info(relations)")}
    for col, typ in (("attributes", "TEXT"), ("start_char", "INTEGER"), ("end_char", "INTEGER"),
                     ("extractor", "TEXT")):
        if col not in have:
            con.execute(f"ALTER TABLE relations ADD COLUMN {col} {typ}")
    have = {r[1] for r in con.execute("PRAGMA table_info(chunks)")}
    if "ner_done" not in have:
        con.execute("ALTER TABLE chunks ADD COLUMN ner_done INTEGER DEFAULT 0")
    con.execute("CREATE INDEX IF NOT EXISTS ix_rel_pred ON relations(predicate, subject)")
    con.execute("CREATE INDEX IF NOT EXISTS ix_ent_label ON entities(label, normalized)")
    con.commit()
    return con


def pending_chunks(con, limit=None, reprocess=False):
    sql = """SELECT c.chunk_id, c.doc_id, c.start_char, c.text, d.ticker, d.doc_type,
                    d.fiscal_year, d.fiscal_quarter
             FROM chunks c JOIN documents d USING(doc_id)
             WHERE d.status = 'active' AND c.chunk_kind = 'text'
               AND COALESCE(c.is_canonical, 1) = 1 AND COALESCE(c.is_boilerplate, 0) = 0"""
    if not reprocess:
        sql += " AND COALESCE(c.ner_done, 0) = 0"
    sql += " ORDER BY c.doc_id, c.chunk_index" + (f" LIMIT {int(limit)}" if limit else "")
    return pd.read_sql_query(sql, con)


def run(db_path=DB_PATH, limit=None, reprocess=False, batch_size=64, verbose=True):
    """Extract entities and relations for all unprocessed chunks (incremental)."""
    con = connect(db_path)
    if reprocess:
        con.execute("DELETE FROM entities")
        con.execute("DELETE FROM relations")
        con.execute("UPDATE chunks SET ner_done = 0")
        con.commit()
    chunks = pending_chunks(con, limit, reprocess)
    if chunks.empty:
        print("No new chunks to process.")
        return {}
    nlp = build_nlp()
    t0 = time.time()
    n_ent = n_rel = 0
    last_doc, current_segment = None, None
    texts = chunks.text.tolist()
    for k, (doc, row) in enumerate(zip(nlp.pipe(texts, batch_size=batch_size), chunks.itertuples()), 1):
        doc_period = (f"FY{int(row.fiscal_year)}Q{int(row.fiscal_quarter)}" if pd.notna(row.fiscal_quarter)
                      else f"FY{int(row.fiscal_year)}" if pd.notna(row.fiscal_year) else None)
        base = int(row.start_char)
        ent_rows, rel_rows = [], []
        periods_all = find_periods(doc.text)
        for p in periods_all:
            ent_rows.append((row.doc_id, row.chunk_id, p[2], "FISCAL_PERIOD", p[3], base + p[0], base + p[1]))
        for e in doc.ents:
            if e.label_ in ("CARDINAL", "ORDINAL", "QUANTITY"):
                continue
            ent_rows.append((row.doc_id, row.chunk_id, e.text, e.label_, normalise(e.label_, e.text, e.ent_id_),
                             base + e.start_char, base + e.end_char))
        if row.doc_id != last_doc:
            current_segment, last_doc = None, row.doc_id      # headings carry over to the next chunk
        for sent in doc.sents:
            seg_ents = [e for e in sent.ents if e.label_ == "SEGMENT"]
            txt = sent.text.strip()
            if seg_ents and len(txt) <= len(seg_ents[0].text) + 25 and len(sent) <= 8:
                current_segment = seg_ents[0].ent_id_          # a heading such as "Data Center"
                continue
            if len(sent) <= 8 and not re.search(r"[.:;\d$%]", txt) and txt[:1].isupper():
                current_segment = None                         # another heading ("Outlook", "CFO Commentary")
            if len(sent) < 4:
                continue
            ents = [{"label": e.label_, "text": e.text, "norm": normalise(e.label_, e.text, e.ent_id_),
                     "start": e.start_char - sent.start_char, "end": e.end_char - sent.start_char}
                    for e in sent.ents]
            if not ents:
                continue
            periods = [(s - sent.start_char, e - sent.start_char, t, n) for s, e, t, n in periods_all
                       if sent.start_char <= s < sent.end_char]
            for r in extract_relations(sent.text, ents, periods, row.ticker, doc_period, row.doc_type,
                                       current_segment):
                rel_rows.append((row.doc_id, row.chunk_id, r["subject"], r["predicate"], r["object"],
                                 sent.text[:1000], r["confidence"], json.dumps(r["attributes"]),
                                 base + sent.start_char, base + sent.end_char, f"rules+{SPACY_MODEL}"))
        con.executemany("INSERT INTO entities(doc_id, chunk_id, text, label, normalized, start_char, end_char) "
                        "VALUES (?,?,?,?,?,?,?)", ent_rows)
        con.executemany("INSERT INTO relations(doc_id, chunk_id, subject, predicate, object, evidence, confidence, "
                        "attributes, start_char, end_char, extractor) VALUES (?,?,?,?,?,?,?,?,?,?,?)", rel_rows)
        con.execute("UPDATE chunks SET ner_done = 1 WHERE chunk_id = ?", (row.chunk_id,))
        n_ent += len(ent_rows)
        n_rel += len(rel_rows)
        if k % 500 == 0:
            con.commit()
            if verbose:
                print(f"  {k}/{len(chunks)} chunks  {n_ent} entities  {n_rel} relations  {time.time() - t0:.0f}s")
    con.commit()
    removed = deduplicate(con)
    summary = {"chunks": len(chunks), "entities": n_ent, "relations": n_rel - removed,
               "duplicate_relations_removed": removed, "seconds": round(time.time() - t0, 1)}
    if verbose:
        print(summary)
    con.close()
    return summary


def deduplicate(con):
    """Overlapping chunks (50-word overlap) contain the same sentences twice:
    keep one entity per (doc, offsets, label) and one relation per (doc, offsets, triple)."""
    before = con.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
    con.execute("""DELETE FROM entities WHERE entity_id NOT IN (
                   SELECT MIN(entity_id) FROM entities GROUP BY doc_id, start_char, end_char, label)""")
    con.execute("""DELETE FROM relations WHERE relation_id NOT IN (
                   SELECT MIN(relation_id) FROM relations
                   GROUP BY doc_id, start_char, subject, predicate, object)""")
    con.commit()
    return before - con.execute("SELECT COUNT(*) FROM relations").fetchone()[0]


# ---------------------------------------------------------------------------
# Inspection and manual verification
# ---------------------------------------------------------------------------
def summary(db_path=DB_PATH):
    con = sqlite3.connect(db_path)
    q = lambda sql: pd.read_sql_query(sql, con)
    print(q("SELECT label, COUNT(*) n, COUNT(normalized) normalised FROM entities GROUP BY label ORDER BY n DESC")
          .to_string(index=False))
    print(q("SELECT predicate, COUNT(*) n, ROUND(AVG(confidence), 2) conf FROM relations GROUP BY predicate "
            "ORDER BY n DESC").to_string(index=False))
    con.close()


def validate_against_xbrl(db_path=DB_PATH, metrics=("revenue", "net_income", "operating_income")):
    """Automatic accuracy check: company-level reported metrics vs the XBRL value for the
    same company and period. Tolerance = rounding of the stated number ("$1.3 billion"
    = 1.25-1.35 bn), at least 0.5 %."""
    con = sqlite3.connect(db_path)
    rel = pd.read_sql_query("""SELECT r.relation_id, r.subject, r.evidence, r.attributes, r.confidence, d.doc_type
                               FROM relations r JOIN documents d USING(doc_id) WHERE predicate = 'reports_metric'""", con)
    facts = pd.read_sql_query("SELECT ticker, metric, value, fiscal_year, fiscal_quarter FROM financial_facts "
                              "WHERE period_type IN ('quarter', 'annual')", con)
    con.close()
    attrs = pd.json_normalize(rel.attributes.map(json.loads))
    rel = pd.concat([rel.drop(columns="attributes"), attrs], axis=1)
    facts["period"] = [f"FY{int(y)}" + (f"Q{int(q)}" if pd.notna(q) else "") for y, q in
                       zip(facts.fiscal_year, facts.fiscal_quarter)]
    lookup = facts.drop_duplicates(["ticker", "metric", "period"]).set_index(["ticker", "metric", "period"]).value
    rows = []
    for r in rel.itertuples():
        if r.metric not in metrics or isinstance(r.segment, str) or r.basis == "non-GAAP" or not isinstance(r.period, str):
            continue
        key = (r.subject, r.metric, r.period)
        if key not in lookup.index:
            continue
        xbrl = lookup.loc[key]
        tol = max(_rounding_tolerance(r.value_text), abs(xbrl) * 0.005)
        rows.append({"relation_id": r.relation_id, "metric": r.metric, "doc_type": r.doc_type,
                     "period_source": r.period_source, "confidence": r.confidence, "extracted": r.value,
                     "xbrl": xbrl, "matches": abs(r.value - xbrl) <= tol, "evidence": r.evidence[:200]})
    return pd.DataFrame(rows)


def _rounding_tolerance(value_text):
    """Half a unit of the last stated digit: "$1.3 billion" -> 0.05e9, "$5,661 million" -> 0.5e6."""
    m = MONEY_RE.search(value_text or "")
    if not m:
        return 0.0
    digits = m.group(1).replace(",", "")
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    return 0.5 * 10 ** (-decimals) * SCALE.get((m.group(2) or "").lower(), 1.0)


def export_review_sample(db_path=DB_PATH, per_predicate=15, out_dir=OUT_DIR):
    """Random relations per type for manual checking (fill `correct` with 1/0)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    df = pd.read_sql_query("""SELECT relation_id, doc_id, predicate, subject, object, confidence, evidence
                              FROM relations""", con)
    con.close()
    sample = (df.groupby("predicate", group_keys=False)
                .apply(lambda g: g.sample(min(per_predicate, len(g)), random_state=42)))
    sample["correct"] = ""
    sample.to_csv(out_dir / "relation_review_sample.csv", index=False, encoding="utf-8-sig")
    return sample


def review_precision(out_dir=OUT_DIR):
    df = pd.read_csv(Path(out_dir) / "relation_review_sample.csv")
    df["correct"] = pd.to_numeric(df.correct, errors="coerce")
    done = df.dropna(subset=["correct"])
    if done.empty:
        raise ValueError("No reviews yet - fill the `correct` column with 1/0.")
    return done.groupby("predicate").correct.agg(precision="mean", reviewed="count")


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run(reprocess="--reprocess" in sys.argv)
        summary()
    elif cmd == "summary":
        summary()
    elif cmd == "validate":
        v = validate_against_xbrl()
        print(f"{len(v)} relations checkable against XBRL; match rate {v.matches.mean():.1%}")
        print(v.groupby(["metric"]).matches.agg(["mean", "count"]).round(3))
        print(v.groupby(["doc_type"]).matches.agg(["mean", "count"]).round(3))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        v.to_csv(OUT_DIR / "xbrl_validation.csv", index=False, encoding="utf-8-sig")
    elif cmd == "sample":
        export_review_sample()
        print(f"Saved -> {OUT_DIR / 'relation_review_sample.csv'}")
    elif cmd == "precision":
        print(review_precision())
