"""
Contradiction and evidence intelligence  (requirement E).

Two statements that look contradictory ("revenue was $18.12 billion" / "revenue was $60.9 billion")
usually are not: they differ in period, entity, scope or terminology. This module turns statements
into structured claims and explains every disagreement before calling it a contradiction.

1. Claims
   A claim is a slot structure  (company, measure, period, segment, basis, kind, value)  plus its
   source (document, type, filing date, preliminary flag, sentence, extraction confidence).
   Sources: the XBRL facts (authoritative, every filed version is kept in the raw SEC files),
   the reports_metric / guides_metric / holds_role / acquires relations extracted in section A,
   and new text (claims_from_text) through the same extractor, plus a per-share (EPS) pattern.

2. Comparison  (compare(a, b) -> category + explanation), checked in this order:
     entity         different company
     terminology    different measure behind similar words (net income vs operating income,
                    revenue vs gross margin, basic vs diluted EPS)
     period         different fiscal period (quarter vs year, other year); for roles and deal
                    status: different dates, i.e. a change over time (succession, announced ->
                    completed), not a conflict
     scope          segment vs company total, GAAP vs non-GAAP basis, forecast (guidance) vs
                    reported result
     consistent     same slots, values equal within the rounding of the stated figure
                    ("$18.1 billion" covers 18.05-18.15)
     revision       same slots, values differ, but the later source supersedes the earlier one:
                    preliminary release -> final, release -> later 10-K/XBRL (restatement), or a
                    per-share value that differs by a stock-split factor (4, 10, 40)
     contradiction  same company, measure, period, scope and basis, values differ beyond
                    rounding and no revision explains it. If either claim comes from a low-
                    confidence extraction it is reported as an UNVERIFIED conflict.
   Why rules on slots instead of NLI alone: section C showed DeBERTa-NLI calls 54% of
   different-period / different-entity pairs "contradiction"; NLI decides entailment of two
   sentences but cannot know fiscal calendars, segments or reporting bases. NLI is kept as the
   baseline and for claims without numbers.

3. Evidence report  (investigate(...)) - separate sections, every factual line with a source [n]:
     SUPPORTED FACTS        the value agreed by XBRL and/or several documents
     CONFLICTING EVIDENCE   genuine and unverified contradictions, both sides with sources
     EXPLAINED DIFFERENCES  look like conflicts but differ in period / entity / scope /
                            terminology / revision (with the reason)
     INFERENCES             derived statements (growth rates, segment share, fiscal calendar),
                            marked as inference, never as reported fact
     MISSING INFORMATION    slots asked for but without evidence
     UNCERTAINTY            number and independence of sources, extraction confidence,
                            preliminary / restated values

Evaluation (python src/evidence_intel.py evaluate)
  a) labelled test pairs (TEST_PAIRS, 42 sentence pairs, 6 per category; AI-written, real
     values) run end-to-end: text -> claims -> category. Baselines: DeBERTa-NLI zero-shot and the
     rules+NLI hybrid from section C, scored on "is this a genuine contradiction?".
  b) real data: every restated XBRL value (original vs final filing), the two preliminary
     releases, and every company-level claim extracted from the documents compared with XBRL;
     flagged contradictions are exported for inspection.

Commands
  python src/evidence_intel.py report "NVIDIA revenue third quarter fiscal 2024"
  python src/evidence_intel.py compare "<sentence A>" TICKER PERIOD DOCTYPE "<sentence B>" TICKER PERIOD DOCTYPE
  python src/evidence_intel.py evaluate
"""

import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
sys.path.insert(0, str(SRC_DIR))
ROOT = SRC_DIR.parent
DB_PATH = ROOT / "data" / "registry" / "findoc_registry.db"
OUT_DIR = ROOT / "evaluation" / "contradiction"

CATEGORIES = ["contradiction", "consistent", "revision", "period", "entity", "scope", "terminology"]
NOT_CONFLICT = {"consistent", "revision", "period", "entity", "scope", "terminology"}
PER_SHARE = {"eps_diluted", "eps_basic"}
SPLIT_FACTORS = (4, 10, 40)           # NVDA 4:1 (2021) and 10:1 (2024), AVGO 10:1 (2024)
LOW_CONFIDENCE = 0.7
TYPE_RANK = {"earnings_release": 1, "cfo_commentary": 1, "earnings_presentation": 1, "other": 1,
             "10-Q": 2, "10-K": 3, "xbrl": 4}


# ---------------------------------------------------------------------------
# Claims
# ---------------------------------------------------------------------------
def make_claim(ticker, metric=None, value=None, period=None, segment=None, basis=None, kind="actual",
               value_text="", unit="USD", predicate="reports_metric", obj=None, attrs=None, source=None):
    return {"ticker": ticker, "metric": metric, "value": value, "period": period, "segment": segment,
            "basis": basis, "kind": kind, "value_text": value_text, "unit": unit, "predicate": predicate,
            "object": obj, "attrs": attrs or {}, "source": source or {}}


def _tolerance(c):
    from entity_relation_extraction import _rounding_tolerance
    if c["source"].get("doc_type") == "xbrl":
        return 0.0
    if c["metric"] in PER_SHARE or c["unit"] == "%":
        m = re.search(r"(\d+)(?:\.(\d+))?", c["value_text"] or "")
        return 0.5 * 10 ** -(len(m.group(2)) if m and m.group(2) else 0) if m else 0.0
    return _rounding_tolerance(c["value_text"])


EPS_RE = re.compile(r"(?P<basic>basic|diluted)?\s*(?:net\s+)?(?:income|earnings|loss)\s+per\s+(?:diluted\s+)?share"
                    r"(?:\s+\((?:EPS)\))?[^$.]{0,60}?\$\s?(?P<val>\(?-?\d+\.\d+\)?)|"
                    r"(?P<basic2>basic|diluted)?\s*EPS\b[^$.]{0,40}?\$\s?(?P<val2>\(?-?\d+\.\d+\)?)", re.I)


def _eps_claims(sent, ticker, doc_period, doc_type, source):
    """Per-share figures, which the section-A extractor does not cover."""
    from entity_relation_extraction import find_periods
    out = []
    for m in EPS_RE.finditer(sent):
        raw = m.group("val") or m.group("val2")
        neg = raw.startswith("(") or raw.startswith("-") or re.search(r"\bloss per share", m.group(0), re.I)
        v = float(raw.strip("()-")) * (-1 if neg else 1)
        kind = (m.group("basic") or m.group("basic2") or "diluted").lower()
        per = find_periods(sent)
        period = per[0][3] if per else doc_period
        basis = "non-GAAP" if re.search(r"non-?GAAP|adjusted", sent, re.I) else ("GAAP" if "GAAP" in sent else None)
        out.append(make_claim(ticker, f"eps_{kind}", v, period, basis=basis, value_text=f"${raw}", unit="USD/share",
                              source=source))
    return out


_NLP = None


def claims_from_text(text, ticker, doc_period, doc_type, filed=None, preliminary=False, doc_id="text"):
    """Run the section-A extractor (spaCy + rules) on new text and return claims."""
    global _NLP
    from entity_relation_extraction import build_nlp, extract_relations, find_periods, normalise
    if _NLP is None:
        _NLP = build_nlp()
    doc = _NLP(text)
    pa = find_periods(text)
    out = []
    for sent in doc.sents:
        ents = [{"label": e.label_, "text": e.text, "norm": normalise(e.label_, e.text, e.ent_id_),
                 "start": e.start_char - sent.start_char, "end": e.end_char - sent.start_char} for e in sent.ents]
        periods = [(s - sent.start_char, e - sent.start_char, t, n) for s, e, t, n in pa
                   if sent.start_char <= s < sent.end_char]
        src = {"doc_id": doc_id, "doc_type": doc_type, "period": doc_period, "filed": filed,
               "preliminary": preliminary, "sentence": sent.text.strip(), "confidence": 0.85}
        eps = _eps_claims(sent.text, ticker, doc_period, doc_type, src)
        out += eps
        for r in extract_relations(sent.text, ents, periods, ticker, doc_period, doc_type):
            a = r["attributes"]
            s2 = {**src, "confidence": r["confidence"]}
            if r["predicate"] in ("reports_metric", "guides_metric"):
                if eps and a["metric"] in ("eps_diluted", "net_income") and abs(a["value"]) < 1000:
                    continue                                    # the EPS pattern already covers it
                out.append(make_claim(ticker, a["metric"], a["value"], a["period"], a.get("segment"), a.get("basis"),
                                      "guidance" if r["predicate"] == "guides_metric" else "actual",
                                      a.get("value_text", ""), a.get("unit", "USD"), source=s2))
            elif r["predicate"] in ("holds_role", "acquires"):
                out.append(make_claim(a.get("company", ticker) if r["predicate"] == "holds_role" else ticker,
                                      predicate=r["predicate"], obj=r["subject"] if r["predicate"] == "holds_role"
                                      else r["object"], period=doc_period, attrs=a, source=s2))
    return out


def _period_label(y, q):
    return f"FY{int(y)}" + (f"Q{int(q)}" if q is not None and not pd.isna(q) else "")


def claims_from_db(con, ticker, metric=None, include_text=True):
    """XBRL facts + extracted relations for one company (and metric)."""
    out = []
    sql = "SELECT * FROM financial_facts WHERE ticker=?" + (" AND metric=?" if metric else "")
    for f in pd.read_sql(sql, con, params=[ticker] + ([metric] if metric else [])).itertuples():
        if f.period_type not in ("annual", "quarter"):
            continue
        out.append(make_claim(ticker, f.metric, f.value, _period_label(f.fiscal_year, f.fiscal_quarter),
                              basis="GAAP", unit=f.unit or "USD",
                              source={"doc_id": f"XBRL {f.accession}", "doc_type": "xbrl", "filed": f.filed_date,
                                      "form": f.source_form, "url": f.source_url, "restated": bool(f.was_restated),
                                      "derived": bool(f.is_derived), "confidence": 1.0,
                                      "sentence": f"XBRL {f.original_tag} ({f.source_form} filed {f.filed_date})"}))
    if not include_text:
        return out
    rel = pd.read_sql("SELECT r.*, d.doc_type, d.filing_date, d.is_preliminary, d.title, d.fiscal_year, "
                      "d.fiscal_quarter, d.source_url FROM relations r JOIN documents d USING(doc_id) "
                      "WHERE d.ticker=? AND r.predicate IN ('reports_metric','guides_metric')", con, params=[ticker])
    for r in rel.itertuples():
        a = json.loads(r.attributes)
        if metric and a["metric"] != metric:
            continue
        out.append(make_claim(ticker, a["metric"], a["value"], a["period"], a.get("segment"), a.get("basis"),
                              "guidance" if r.predicate == "guides_metric" else "actual", a.get("value_text", ""),
                              a.get("unit", "USD"),
                              source={"doc_id": r.doc_id, "chunk_id": r.chunk_id, "doc_type": r.doc_type,
                                      "filed": r.filing_date, "preliminary": bool(r.is_preliminary),
                                      "title": r.title, "url": r.source_url, "sentence": r.evidence,
                                      "confidence": r.confidence,
                                      "doc_period": _period_label(r.fiscal_year, r.fiscal_quarter)
                                      if pd.notna(r.fiscal_year) else None}))
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
def _later(a, b):
    """The claim that supersedes the other (later filing; at equal dates the more formal source)."""
    fa, fb = str(a["source"].get("filed") or ""), str(b["source"].get("filed") or "")
    if a["source"].get("preliminary") != b["source"].get("preliminary"):
        return b if a["source"].get("preliminary") else a
    if fa and fb and fa != fb:
        return a if fa > fb else b
    ra, rb = TYPE_RANK.get(a["source"].get("doc_type"), 1), TYPE_RANK.get(b["source"].get("doc_type"), 1)
    return a if ra > rb else b if rb > ra else None


def compare(a, b):
    """-> {'category', 'genuine', 'explanation'} for two claims."""
    def res(cat, why):
        return {"category": cat, "genuine": cat == "contradiction", "explanation": why}

    # relationship claims (roles, deals)
    if a["predicate"] != "reports_metric" or b["predicate"] != "reports_metric":
        if a["predicate"] != b["predicate"]:
            return res("terminology", f"different kinds of statement ({a['predicate']} vs {b['predicate']})")
        if a["ticker"] != b["ticker"]:
            return res("entity", f"different companies ({a['ticker']} vs {b['ticker']})")
        if a["predicate"] == "holds_role":
            ra, rb = a["attrs"].get("role", ""), b["attrs"].get("role", "")
            if ra.lower() != rb.lower():
                return res("terminology", f"different roles ({ra} vs {rb})")
            if a["object"] == b["object"]:
                return res("consistent", f"both name {a['object']} as {ra}")
            if a["period"] != b["period"]:
                return res("period", f"different people at different times ({a['object']} in {a['period']}, "
                                     f"{b['object']} in {b['period']}): a succession, not a conflict")
            return res("contradiction", f"{a['object']} and {b['object']} both named {ra} in {a['period']}")
        if a["predicate"] == "acquires":
            if a["object"] != b["object"]:
                return res("entity", f"different deals ({a['object']} vs {b['object']})")
            sa, sb = a["attrs"].get("status"), b["attrs"].get("status")
            if sa == sb:
                return res("consistent", f"both: {a['object']} {sa}")
            if a["period"] != b["period"]:
                return res("period", f"deal status changed over time ({sa} in {a['period']}, {sb} in {b['period']})")
            return res("contradiction", f"{a['object']}: {sa} vs {sb} in the same period")
    if a["ticker"] != b["ticker"]:
        return res("entity", f"different companies ({a['ticker']} vs {b['ticker']})")
    if a["metric"] != b["metric"]:
        return res("terminology", f"different measures ({a['metric']} vs {b['metric']})")
    if a["period"] != b["period"]:
        qa, qb = "Q" in str(a["period"]), "Q" in str(b["period"])
        why = "quarter vs full year" if qa != qb else "different fiscal periods"
        return res("period", f"{why} ({a['period']} vs {b['period']})")
    if a["kind"] != b["kind"]:
        g = a if a["kind"] == "guidance" else b
        return res("scope", f"forecast vs reported result (guidance {g['value_text'] or g['value']} for {g['period']})")
    if (a["segment"] or None) != (b["segment"] or None):
        return res("scope", f"segment vs total or different segments ({a['segment'] or 'company total'} vs "
                            f"{b['segment'] or 'company total'})")
    ba, bb = a["basis"] or "GAAP", b["basis"] or "GAAP"       # unlabelled figures are GAAP by convention
    if ba != bb:
        return res("scope", f"different accounting basis ({ba} vs {bb})")
    va, vb = a["value"], b["value"]
    if va is None or vb is None:
        return res("consistent", "no comparable values")
    tol = max(_tolerance(a), _tolerance(b), 1e-9 * max(abs(va), abs(vb)))
    if abs(va - vb) <= tol:
        return res("consistent", f"equal within the rounding of the stated figures ({a['value_text'] or va} vs "
                                 f"{b['value_text'] or vb})")
    if a["metric"] in PER_SHARE and va and vb and np.sign(va) == np.sign(vb):
        ratio = max(abs(va), abs(vb)) / min(abs(va), abs(vb))
        for f in SPLIT_FACTORS:
            if abs(ratio - f) / f < 0.03:
                return res("revision", f"per-share values differ by the stock-split factor {f} "
                                       f"({max(abs(va), abs(vb))} vs {min(abs(va), abs(vb))}): split-adjusted, not a conflict")
    later = _later(a, b)
    rel = abs(va - vb) / max(abs(va), abs(vb))
    if later is not None and np.sign(va) == np.sign(vb) and rel < 0.10:
        earlier = b if later is a else a
        why = ("preliminary figure replaced by final results" if earlier["source"].get("preliminary") else
               f"later filing ({later['source'].get('doc_type')}, {later['source'].get('filed')}) revises the earlier "
               f"figure ({earlier['source'].get('doc_type')}, {earlier['source'].get('filed')})")
        return res("revision", f"{why}: {earlier['value_text'] or earlier['value']} -> {later['value_text'] or later['value']}")
    conf = min(a["source"].get("confidence", 1), b["source"].get("confidence", 1))
    out = res("contradiction", f"same company, measure, period, scope and basis but {a['value_text'] or va} vs "
                               f"{b['value_text'] or vb}")
    ratio = max(abs(va), abs(vb)) / max(1e-9, min(abs(va), abs(vb)))
    out["unverified"] = conf < LOW_CONFIDENCE or ratio > 5
    if conf < LOW_CONFIDENCE:
        out["explanation"] += f" (low extraction confidence {conf:.2f}: possibly an extraction error)"
    elif ratio > 5:          # filings do not disagree by 5x on one figure; a wrong number was linked
        out["explanation"] += f" (values {ratio:.0f}x apart: implausible for one figure, likely an extraction error)"
    return out


def compare_texts(ta, meta_a, tb, meta_b):
    """End to end: two sentences with document metadata -> category of their main claims."""
    ca = claims_from_text(ta, **meta_a)
    cb = claims_from_text(tb, **meta_b)
    if not ca or not cb:
        return {"category": "consistent", "genuine": False, "explanation": "no claim extracted", "claims": (ca, cb)}
    # pair the claims that share the most slots, compare those
    def overlap(x, y):
        return sum([x["predicate"] == y["predicate"], x["metric"] == y["metric"], x["period"] == y["period"],
                    x["ticker"] == y["ticker"]])
    x, y = max(((x, y) for x in ca for y in cb), key=lambda p: overlap(*p))
    out = compare(x, y)
    out["claims"] = (x, y)
    return out


# ---------------------------------------------------------------------------
# Evidence report
# ---------------------------------------------------------------------------
def _fmt(c):
    v = c["value"]
    if v is None:
        return str(c["object"])
    if c["unit"] == "%":
        return f"{v:.1f}%"
    if c["metric"] in PER_SHARE:
        return f"${v:.2f}/share"
    return f"${v / 1e9:.3f}B" if abs(v) >= 1e9 else f"${v / 1e6:,.0f}M"


def _src(c):
    s = c["source"]
    if s.get("doc_type") == "xbrl":
        return f"SEC XBRL, {s.get('form')} filed {s.get('filed')}" + (" (restated value)" if s.get("restated") else "")
    return (f"{s.get('title') or s.get('doc_id')} [{s.get('doc_type')}, filed {s.get('filed')}]"
            + (" PRELIMINARY" if s.get("preliminary") else ""))


def investigate(query, con=None):
    """Evidence report for a company / measure / period question."""
    from retrieval import parse_query
    con = con or sqlite3.connect(DB_PATH)
    p = parse_query(query)
    if not p["companies"]:
        return {"query": query, "error": "no company recognised"}
    ticker = p["companies"][0]
    metric = next((m for m in p["metrics"] if m != "gross_margin"), "revenue")
    periods = p["periods"] or []
    claims = claims_from_db(con, ticker, metric)
    target = [c for c in claims if (not periods or c["period"] in periods)]
    refs, lines = [], {k: [] for k in ("supported", "conflicts", "explained", "inferences", "missing", "uncertainty")}

    def ref(c):
        key = (_src(c), c["source"].get("sentence", "")[:200])
        if key not in refs:
            refs.append(key)
        return f"[{refs.index(key) + 1}]"

    core = [c for c in target if c["kind"] == "actual" and not c["segment"] and (c["basis"] or "GAAP") == "GAAP"]
    xbrl = [c for c in core if c["source"].get("doc_type") == "xbrl"]
    for per in sorted({c["period"] for c in core}):
        group = [c for c in core if c["period"] == per]
        anchor = next((c for c in group if c["source"].get("doc_type") == "xbrl"), group[0])
        agree = [c for c in group if compare(anchor, c)["category"] in ("consistent", "revision")]
        conf = [c for c in group if compare(anchor, c)["category"] == "contradiction"]
        lines["supported"].append(f"{ticker} {metric} {per} = {_fmt(anchor)}  "
                                  + " ".join(ref(c) for c in agree[:6])
                                  + f"  ({len(agree)} source(s) agree)")
        for c in conf:
            r = compare(anchor, c)
            tag = "UNVERIFIED conflict" if r.get("unverified") else "CONTRADICTION"
            lines["conflicts"].append(f"{tag}: {per} {_fmt(anchor)} {ref(anchor)} vs {_fmt(c)} {ref(c)} - "
                                      f"{r['explanation']}")
        for c in agree:
            r = compare(anchor, c)
            if r["category"] == "revision":
                lines["explained"].append(f"revision: {r['explanation']} {ref(c)}")
        n_docs = len({c['source'].get('doc_id') for c in agree})
        flags = []
        if any(c["source"].get("restated") for c in group):
            flags.append("the XBRL value was restated in a later filing")
        if any(c["source"].get("preliminary") for c in group):
            flags.append("a preliminary release exists")
        if anchor["source"].get("derived"):
            flags.append("Q4 value derived as full year minus nine months (not reported directly)")
        level = "high" if anchor["source"].get("doc_type") == "xbrl" and n_docs >= 2 else \
            "medium" if anchor["source"].get("doc_type") == "xbrl" or n_docs >= 2 else "low"
        lines["uncertainty"].append(f"{per}: confidence {level} - {n_docs} independent source(s)"
                                    + (f"; {'; '.join(flags)}" if flags else ""))
    # things that look like conflicts but are explained differences
    seen = set()
    for c in target:
        if c in core:
            continue
        anchor = next((x for x in xbrl if x["period"] == c["period"]), None)
        if anchor is None:
            continue
        r = compare(anchor, c)
        key = (r["category"], c["segment"], c["basis"], c["kind"], c["period"])
        if r["category"] in ("scope", "period", "terminology") and key not in seen:
            seen.add(key)
            lines["explained"].append(f"{r['category']}: {_fmt(c)} {ref(c)} is not a conflict with "
                                      f"{_fmt(anchor)} - {r['explanation']}")
    # inferences (computed, not reported)
    allx = {c["period"]: c for c in claims if c["source"].get("doc_type") == "xbrl" and c["metric"] == metric}
    for per in sorted({c["period"] for c in core}):
        if per in allx:
            y = int(per[2:6]); q = per[6:]
            prev = f"FY{y - 1}{q}"
            if prev in allx and allx[prev]["value"]:
                ch = (allx[per]["value"] - allx[prev]["value"]) / abs(allx[prev]["value"]) * 100
                lines["inferences"].append(f"INFERENCE: {per} vs {prev}: {'+' if ch >= 0 else ''}{ch:.1f}% "
                                           f"(computed from {ref(allx[per])} and {ref(allx[prev])})")
    segs = [c for c in target if c["segment"] and c["kind"] == "actual" and c["value"] and (c["basis"] or "GAAP") == "GAAP"]
    for s in {c["segment"]: c for c in segs}.values():
        tot = next((x for x in xbrl if x["period"] == s["period"]), None)
        if tot and tot["value"]:
            lines["inferences"].append(f"INFERENCE: {s['segment']} = {s['value'] / tot['value'] * 100:.0f}% of total "
                                       f"{metric} in {s['period']} ({ref(s)} / {ref(tot)})")
    # missing information
    for per in periods:
        if not any(c["period"] == per for c in core):
            lines["missing"].append(f"no reported {metric} for {per} in the collection")
        elif not any(c["period"] == per for c in xbrl):
            lines["missing"].append(f"{per}: no XBRL value to verify against")
        elif not any(c["period"] == per and c["source"].get("doc_type") != "xbrl" for c in core):
            lines["missing"].append(f"{per}: no document in the collection states the figure (only XBRL)")
        if not any(c["period"] == per and c["segment"] for c in target):
            lines["missing"].append(f"{per}: no segment breakdown of {metric} found")
    if not periods:
        lines["missing"].append("no period in the question - all periods are listed")
    return {"query": query, "ticker": ticker, "metric": metric, "periods": periods, "sections": lines,
            "references": [f"[{i}] {s}: \"{t}\"" for i, (s, t) in enumerate(refs, 1)]}


def render(rep):
    if "error" in rep:
        return rep["error"]
    titles = [("supported", "SUPPORTED FACTS"), ("conflicts", "CONFLICTING EVIDENCE"),
              ("explained", "EXPLAINED DIFFERENCES (not contradictions)"), ("inferences", "INFERENCES"),
              ("missing", "MISSING INFORMATION"), ("uncertainty", "UNCERTAINTY")]
    out = [f"Evidence report: {rep['query']}  ->  {rep['ticker']} / {rep['metric']} / {rep['periods'] or 'all periods'}"]
    for k, t in titles:
        out.append(f"\n{t}")
        items = rep["sections"][k] or ["(none)"]
        out += [f"  - {x}" for x in items[:12]] + ([f"  ... {len(items) - 12} more"] if len(items) > 12 else [])
    out.append("\nSOURCES")
    out += [f"  {r[:260]}" for r in rep["references"]]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Evaluation data: labelled sentence pairs (AI-written, real values; 6 per category)
# ---------------------------------------------------------------------------
def M(ticker, period, doc_type="earnings_release", filed=None, preliminary=False):
    return {"ticker": ticker, "doc_period": period, "doc_type": doc_type, "filed": filed, "preliminary": preliminary}


TEST_PAIRS = [
    # consistent: same fact, different rounding / wording
    ("c1", "Revenue for the third quarter was $18.12 billion, up 206% from a year ago.", M("NVDA", "FY2024Q3"),
     "Revenue was $18,120 million in the third quarter of fiscal 2024.", M("NVDA", "FY2024Q3", "cfo_commentary"), "consistent"),
    ("c2", "AMD reported revenue of $23.6 billion for 2022.", M("AMD", "FY2022", "earnings_release"),
     "Net revenue for 2022 was $23,601 million.", M("AMD", "FY2022", "10-K"), "consistent"),
    ("c3", "Net income for 2023 was $1.7 billion.", M("INTC", "FY2023"),
     "Net income for 2023 was $1,689 million.", M("INTC", "FY2023", "10-K"), "consistent"),
    ("c4", "Revenue for fiscal 2024 was $25.11 billion.", M("MU", "FY2024"),
     "Revenue for fiscal 2024 was $25.1 billion.", M("MU", "FY2024", "10-K"), "consistent"),
    ("c5", "Revenue for fiscal year 2024 was $51.57 billion.", M("AVGO", "FY2024"),
     "Net revenue for fiscal year 2024 was $51,574 million.", M("AVGO", "FY2024", "10-K"), "consistent"),
    ("c6", "Revenue for the first quarter of fiscal 2024 was $9.9 billion.", M("QCOM", "FY2024Q1"),
     "Revenue for the first quarter of fiscal 2024 was $9,935 million.", M("QCOM", "FY2024Q1", "cfo_commentary"), "consistent"),
    # genuine contradiction: same slots, different values (synthetic alterations)
    ("k1", "Revenue for the third quarter was $18.12 billion.", M("NVDA", "FY2024Q3"),
     "Revenue for the third quarter was $16.12 billion.", M("NVDA", "FY2024Q3", "cfo_commentary"), "contradiction"),
    ("k2", "AMD reported revenue of $23.6 billion for 2022.", M("AMD", "FY2022"),
     "AMD reported revenue of $21.6 billion for 2022.", M("AMD", "FY2022", "earnings_presentation"), "contradiction"),
    ("k3", "Net income for 2023 was $1.7 billion.", M("INTC", "FY2023"),
     "Net loss for 2023 was $1.7 billion.", M("INTC", "FY2023", "earnings_presentation"), "contradiction"),
    ("k4", "Net loss for fiscal 2023 was $5.83 billion.", M("MU", "FY2023"),
     "Net income for fiscal 2023 was $5.83 billion.", M("MU", "FY2023", "cfo_commentary"), "contradiction"),
    ("k5", "Revenue for 2022 was $20.03 billion.", M("TXN", "FY2022"),
     "Revenue for 2022 was $18.34 billion.", M("TXN", "FY2022", "earnings_presentation"), "contradiction"),
    ("k6", "Revenue for fiscal 2024 was $38.96 billion.", M("QCOM", "FY2024"),
     "Revenue for fiscal 2024 was $35.82 billion.", M("QCOM", "FY2024", "earnings_presentation"), "contradiction"),
    # revision: later or final figure supersedes an earlier one, or a stock split
    ("r1", "GAAP diluted earnings per share was $1.74 for fiscal 2023.", M("NVDA", "FY2023", "10-K", "2023-02-24"),
     "Diluted earnings per share was $0.174 for fiscal 2023.", M("NVDA", "FY2023", "10-K", "2025-02-26"), "revision"),
    ("r2", "Diluted earnings per share was $6.90 for fiscal 2021.", M("NVDA", "FY2021", "10-K", "2021-02-26"),
     "Diluted earnings per share was $1.73 for fiscal 2021.", M("NVDA", "FY2021", "10-K", "2022-03-18"), "revision"),
    ("r3", "Net income for the quarter was $1.25 billion.", M("AMAT", "FY2023Q2", "earnings_release", "2023-05-18"),
     "Net income for the quarter was $1.21 billion.", M("AMAT", "FY2023Q2", "10-K", "2023-12-15"), "revision"),
    ("r4", "Preliminary revenue for the second quarter was approximately $6.70 billion.",
     M("NVDA", "FY2023Q2", "earnings_release", "2022-08-08", True),
     "Revenue for the second quarter was $6.62 billion.", M("NVDA", "FY2023Q2", "earnings_release", "2022-08-24"), "revision"),
    ("r5", "Diluted earnings per share was $33.30 for fiscal 2023.", M("AVGO", "FY2023", "10-K", "2023-12-14"),
     "Diluted earnings per share was $3.33 for fiscal 2023.", M("AVGO", "FY2023", "10-K", "2024-12-20"), "revision"),
    ("r6", "Operating income for the quarter was $499 million.", M("TXN", "FY2022Q3", "earnings_release", "2022-10-25"),
     "Operating income for the quarter was $495 million.", M("TXN", "FY2022Q3", "10-K", "2023-02-07"), "revision"),
    # period: different reporting periods
    ("p1", "Revenue for the third quarter was $18.12 billion.", M("NVDA", "FY2024Q3"),
     "Revenue for fiscal 2024 was $60.9 billion.", M("NVDA", "FY2024", "10-K"), "period"),
    ("p2", "Fourth quarter revenue was $6.2 billion.", M("AMD", "FY2023Q4"),
     "Fourth quarter revenue was $5.6 billion.", M("AMD", "FY2022Q4"), "period"),
    ("p3", "Revenue for 2022 was $63.1 billion.", M("INTC", "FY2022", "10-K"),
     "Revenue for 2023 was $54.2 billion.", M("INTC", "FY2023", "10-K"), "period"),
    ("p4", "Revenue for the fourth quarter was $7.75 billion.", M("MU", "FY2024Q4"),
     "Revenue for the third quarter was $6.81 billion.", M("MU", "FY2024Q3"), "period"),
    ("p5", "Patrick Gelsinger, Chief Executive Officer of Intel, said the company is executing on IDM 2.0.", M("INTC", "FY2023Q2"),
     "Robert Swan, Chief Executive Officer of Intel, said the company had a strong year.", M("INTC", "FY2020Q4"), "period"),
    ("p6", "Intel announced a definitive agreement to acquire Tower Semiconductor.", M("INTC", "FY2022Q1"),
     "Intel terminated its agreement to acquire Tower Semiconductor.", M("INTC", "FY2023Q3"), "period"),
    # entity: different companies or deals
    ("e1", "Revenue for 2023 was $22.7 billion.", M("AMD", "FY2023", "10-K"),
     "Revenue for 2023 was $54.2 billion.", M("INTC", "FY2023", "10-K"), "entity"),
    ("e2", "Net loss for fiscal 2023 was $5.83 billion.", M("MU", "FY2023"),
     "Net income for 2023 was $6.51 billion.", M("TXN", "FY2023"), "entity"),
    ("e3", "Revenue for fiscal 2024 was $38.96 billion.", M("QCOM", "FY2024"),
     "Revenue for fiscal 2024 was $27.18 billion.", M("AMAT", "FY2024"), "entity"),
    ("e4", "Gaming revenue was $2.86 billion.", M("NVDA", "FY2024Q3"),
     "Gaming revenue was $1.5 billion.", M("AMD", "FY2023Q3"), "entity"),
    ("e5", "Lisa Su, Chief Executive Officer of AMD, said demand was strong.", M("AMD", "FY2023Q4"),
     "Patrick Gelsinger, Chief Executive Officer of Intel, said demand was strong.", M("INTC", "FY2023Q4"), "entity"),
    ("e6", "Net income for fiscal 2024 was $5.9 billion.", M("AVGO", "FY2024"),
     "Net income for fiscal 2024 was $10.1 billion.", M("QCOM", "FY2024"), "entity"),
    # scope: segment vs total, GAAP vs non-GAAP, forecast vs result
    ("s1", "Revenue for the third quarter was $18.12 billion.", M("NVDA", "FY2024Q3"),
     "Data Center revenue was $14.51 billion.", M("NVDA", "FY2024Q3"), "scope"),
    ("s2", "GAAP gross margin was 47%.", M("AMD", "FY2023Q4"),
     "Non-GAAP gross margin was 51%.", M("AMD", "FY2023Q4"), "scope"),
    ("s3", "GAAP net income was $778 million for fiscal 2024.", M("MU", "FY2024"),
     "Non-GAAP net income was $1.47 billion for fiscal 2024.", M("MU", "FY2024"), "scope"),
    ("s4", "Gaming revenue was $2.86 billion.", M("NVDA", "FY2024Q3"),
     "Revenue for the third quarter was $18.12 billion.", M("NVDA", "FY2024Q3", "cfo_commentary"), "scope"),
    ("s5", "Revenue is expected to be $16.00 billion, plus or minus 2%.", M("NVDA", "FY2024Q2"),
     "Revenue for the third quarter was $18.12 billion.", M("NVDA", "FY2024Q3"), "scope"),
    ("s6", "Client segment revenue was $1.5 billion.", M("AMD", "FY2023Q4"),
     "Fourth quarter revenue was $6.2 billion.", M("AMD", "FY2023Q4"), "scope"),
    # terminology: different measures behind similar words
    ("t1", "Net income for 2023 was $1.7 billion.", M("INTC", "FY2023", "10-K"),
     "Operating loss for 2023 was $93 million.", M("INTC", "FY2023", "10-K"), "terminology"),
    ("t2", "Revenue for fiscal 2024 was $60.9 billion.", M("NVDA", "FY2024", "10-K"),
     "Gross margin for fiscal 2024 was 72.7%.", M("NVDA", "FY2024", "10-K"), "terminology"),
    ("t3", "Net income for 2023 was $854 million.", M("AMD", "FY2023", "10-K"),
     "Operating income for 2023 was $401 million.", M("AMD", "FY2023", "10-K"), "terminology"),
    ("t4", "Revenue for fiscal 2024 was $25.1 billion.", M("MU", "FY2024"),
     "Net income for fiscal 2024 was $778 million.", M("MU", "FY2024"), "terminology"),
    ("t5", "Basic earnings per share was $12.05 for fiscal 2024.", M("NVDA", "FY2024", "10-K"),
     "Diluted earnings per share was $11.93 for fiscal 2024.", M("NVDA", "FY2024", "10-K"), "terminology"),
    ("t6", "Revenue for 2023 was $17.52 billion.", M("TXN", "FY2023"),
     "Operating profit for 2023 was $7.33 billion.", M("TXN", "FY2023"), "terminology"),
]


def nli_baselines(pairs):
    """DeBERTa-NLI zero-shot and the rules+NLI hybrid (section C) on the same pairs."""
    from nli_contradiction import NLIModel, LABELS, hybrid_predict
    nli = NLIModel()
    prem = [p[1] for p in pairs]
    hyp = [p[3] for p in pairs]
    probs = nli.probs(prem, hyp)
    pred = [LABELS[int(i)] for i in np.argmax(probs, axis=1)]
    hyb = hybrid_predict(prem, hyp, pred)
    return pred, hyb


def _binary(y_true, y_pred):
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and not p for t, p in zip(y_true, y_pred))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    false_alarm = fp / max(1, sum(not t for t in y_true))
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
            "false_alarm_rate": round(false_alarm, 4), "accuracy": round(np.mean([t == p for t, p in zip(y_true, y_pred)]), 4)}


def evaluate_pairs(with_nli=True):
    rows = []
    for pid, ta, ma, tb, mb, gold in TEST_PAIRS:
        r = compare_texts(ta, ma, tb, mb)
        x, y = r["claims"] if isinstance(r["claims"][0], dict) else (None, None)
        rows.append({"id": pid, "gold": gold, "pred": r["category"], "explanation": r["explanation"],
                     "claim_a": None if x is None else f"{x['ticker']} {x['metric'] or x['predicate']} {x['period']} "
                                                       f"{x['segment'] or ''} {x['basis'] or ''} {x['kind']} {x['value']}",
                     "claim_b": None if y is None else f"{y['ticker']} {y['metric'] or y['predicate']} {y['period']} "
                                                       f"{y['segment'] or ''} {y['basis'] or ''} {y['kind']} {y['value']}",
                     "text_a": ta, "text_b": tb})
    df = pd.DataFrame(rows)
    gold_c = [g == "contradiction" for g in df.gold]
    res = {"n_pairs": len(df), "ours_category_accuracy": round(float((df.gold == df.pred).mean()), 4),
           "ours_per_category_accuracy": df.assign(ok=df.gold == df.pred).groupby("gold").ok.mean().round(3).to_dict(),
           "contradiction_detection": {"ours": _binary(gold_c, [p == "contradiction" for p in df.pred])}}
    if with_nli:
        nli, hyb = nli_baselines(TEST_PAIRS)
        df["nli_zero_shot"], df["nli_hybrid"] = nli, hyb
        res["contradiction_detection"]["deberta_nli_zero_shot"] = _binary(gold_c, [p == "contradiction" for p in nli])
        res["contradiction_detection"]["rules_nli_hybrid_sectionC"] = _binary(gold_c, [p == "contradiction" for p in hyb])
        res["nli_contradiction_rate_by_gold_category"] = (
            df.assign(c=[p == "contradiction" for p in nli]).groupby("gold").c.mean().round(3).to_dict())
    conf = pd.crosstab(df.gold, df.pred).reindex(index=CATEGORIES, columns=CATEGORIES, fill_value=0)
    return df, res, conf


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
def real_restatements():
    """Original vs final value of every restated XBRL fact (raw SEC companyfacts files)."""
    from xbrl_processing import load_raw_facts
    con = sqlite3.connect(DB_PATH)
    facts = pd.read_sql("SELECT * FROM financial_facts WHERE was_restated=1", con)
    paths = dict(con.execute("SELECT ticker, local_path FROM documents WHERE doc_type='companyfacts'").fetchall())
    rows = []
    for t, g in facts.groupby("ticker"):
        raw, _, _ = load_raw_facts(paths[t])
        raw["start"] = raw.start.astype(str)
        raw["end"] = raw.end.astype(str)
        for f in g.itertuples():
            v = raw[(raw.metric == f.metric) & (raw.end == str(f.period_end)) & (raw.start == str(f.period_start))]
            v = v.sort_values("filed")
            if v.value.nunique() < 2:
                continue
            first, last = v.iloc[0], v.iloc[-1]
            per = _period_label(f.fiscal_year, f.fiscal_quarter)
            a = make_claim(t, f.metric, float(first.value), per, basis="GAAP",
                           unit="USD/share" if f.metric in PER_SHARE else "USD",
                           source={"doc_type": "xbrl", "filed": str(first.filed), "form": first.form, "confidence": 1})
            b = make_claim(t, f.metric, float(last.value), per, basis="GAAP",
                           unit="USD/share" if f.metric in PER_SHARE else "USD",
                           source={"doc_type": "xbrl", "filed": str(last.filed), "form": last.form, "confidence": 1})
            r = compare(a, b)
            rows.append({"ticker": t, "metric": f.metric, "period": per, "original": first.value,
                         "original_filed": str(first.filed), "final": last.value, "final_filed": str(last.filed),
                         "change_pct": round((last.value - first.value) / abs(first.value) * 100, 2) if first.value else None,
                         "category": r["category"], "explanation": r["explanation"]})
    return pd.DataFrame(rows)


def real_preliminary():
    """Preliminary releases compared with the final figures (XBRL)."""
    con = sqlite3.connect(DB_PATH)
    rows = []
    for d in con.execute("SELECT doc_id, ticker, title FROM documents WHERE is_preliminary=1").fetchall():
        rel = [c for c in claims_from_db(con, d[1]) if c["source"].get("doc_id") == d[0]]
        for c in rel:
            # the section-A extractor reads "Preliminary revenue of approximately $5.6 billion" / "is expected
            # to be" as guidance for the next quarter; in a preliminary release it is the current quarter's result
            if re.search(r"preliminary|expected to be", c["source"].get("sentence", ""), re.I) \
                    and not re.search(r"previous|prior outlook|previously", c["source"].get("sentence", ""), re.I):
                c = {**c, "kind": "actual", "period": c["source"].get("doc_period") or c["period"]}
            if c["kind"] != "actual" or c["segment"]:
                continue
            x = next((x for x in claims_from_db(con, d[1], c["metric"], include_text=False)
                      if x["period"] == c["period"]), None)
            if x is None:
                continue
            r = compare(c, x)
            rows.append({"document": d[2], "metric": c["metric"], "period": c["period"],
                         "preliminary": c["value_text"], "final_xbrl": x["value"],
                         "category": r["category"], "explanation": r["explanation"]})
    return pd.DataFrame(rows)


def real_scan():
    """Every company-level actual claim extracted from the documents vs the XBRL value of the same slot."""
    con = sqlite3.connect(DB_PATH)
    rows = []
    for t in ["AMAT", "AMD", "AVGO", "INTC", "MU", "NVDA", "QCOM", "TXN"]:
        cl = claims_from_db(con, t)
        x = {(c["metric"], c["period"]): c for c in cl if c["source"].get("doc_type") == "xbrl"}
        for c in cl:
            if c["source"].get("doc_type") == "xbrl" or (c["metric"], c["period"]) not in x:
                continue
            r = compare(x[(c["metric"], c["period"])], c)
            rows.append({"ticker": t, "metric": c["metric"], "period": c["period"], "segment": c["segment"],
                         "basis": c["basis"], "kind": c["kind"], "value_text": c["value_text"],
                         "xbrl": x[(c["metric"], c["period"])]["value"], "doc_type": c["source"].get("doc_type"),
                         "confidence": c["source"].get("confidence"), "category": r["category"],
                         "unverified": r.get("unverified", False), "explanation": r["explanation"],
                         "sentence": c["source"].get("sentence", "")[:300]})
    return pd.DataFrame(rows)


def evaluate():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, res, conf = evaluate_pairs()
    df.to_csv(OUT_DIR / "pair_predictions.csv", index=False, encoding="utf-8-sig")
    conf.to_csv(OUT_DIR / "pair_confusion.csv", encoding="utf-8-sig")
    rs = real_restatements()
    rs.to_csv(OUT_DIR / "real_restatements.csv", index=False, encoding="utf-8-sig")
    pre = real_preliminary()
    pre.to_csv(OUT_DIR / "real_preliminary.csv", index=False, encoding="utf-8-sig")
    scan = real_scan()
    scan.to_csv(OUT_DIR / "real_scan.csv", index=False, encoding="utf-8-sig")
    flagged = scan[scan.category == "contradiction"]
    flagged.to_csv(OUT_DIR / "real_flagged_contradictions.csv", index=False, encoding="utf-8-sig")
    res["real_restatements"] = {"n": len(rs), "categories": rs.category.value_counts().to_dict() if len(rs) else {}}
    res["real_preliminary"] = pre.category.value_counts().to_dict() if len(pre) else {}
    res["real_scan"] = {"n_claims": len(scan), "categories": scan.category.value_counts().to_dict(),
                        "contradictions_verified_confidence": int((~flagged.unverified).sum()),
                        "contradictions_unverified": int(flagged.unverified.sum())}
    (OUT_DIR / "contradiction_results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(json.dumps(res, indent=2, default=str))
    print("\nconfusion (rows = gold, columns = predicted)\n" + conf.to_string())
    wrong = df[df.gold != df.pred]
    if len(wrong):
        print("\nerrors:\n" + wrong[["id", "gold", "pred", "explanation", "claim_a", "claim_b"]].to_string())
    return res


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if cmd == "report":
        print(render(investigate(" ".join(sys.argv[2:]))))
    elif cmd == "compare":
        a = sys.argv[2:6]
        b = sys.argv[6:10]
        r = compare_texts(a[0], M(a[1], a[2], a[3]), b[0], M(b[1], b[2], b[3]))
        print(f"{r['category'].upper()}: {r['explanation']}")
    else:
        evaluate()
