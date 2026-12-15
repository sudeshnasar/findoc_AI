"""
Multi-step information retrieval  (requirement D).

Questions such as "Who was Intel's CFO when the Tower Semiconductor deal was terminated?" cannot be
answered from one passage: one document dates the event, other documents say who held the role at
that date. The pipeline is

  1. decompose  rule-based query decomposition into a plan of typed steps; later steps take
                the outputs of earlier steps as input (the plan is printed, so it is inspectable)
  2. retrieve   every step runs its own retrieval operation:
                  event_date   BM25 over the company's documents -> sentences with the event's key
                               terms and a cue verb (completed / terminated / announced ...) ->
                               dates extracted and voted -> mapped to the company's fiscal calendar
                  role_at      holds_role relations from documents filed near that date (temporal
                               weighting), fallback: role phrases in passages near that date
                  role_in      the role holder in a given fiscal year
                  fact         XBRL value for (company, metric, fiscal period) + a passage that
                               states the same value (evidence)
                  passages     hybrid retrieval for a sub-query built from earlier outputs
                               (e.g. "<CEO name> AI demand"), restricted to the fiscal year
  3. combine    the answer is composed from the step outputs (change %, comparison, person at
                date) and lists every piece of evidence with its source document

Why rule-based decomposition: the question patterns are few and structured (event anchor, role
anchor, comparison); rules are transparent and run on a CPU in milliseconds. The cached generative
models (flan-t5-small, Qwen2.5-0.5B) were not reliable enough to emit executable plans; this is a
limitation discussed in the report (unseen phrasings fall back to single-pass retrieval).

Evaluation (python src/multistep.py evaluate)
  development questions  M01-M06 (from the evaluation set; the rules were written on these)
  test questions         H01-H09 (written separately; the rules were not changed after running them)
  compared with
    single-pass  no decomposition: one retrieval for the whole question; the answer is read from
                 structured lookup of the parsed question (no event anchor -> latest period /
                 most frequent role holder)
    no-hop-1     ablation: the plan without its first (bridging) step
  metrics: final-answer accuracy, intermediate-hop accuracy, evidence coverage (share of the
  required evidence pieces present in the evidence used) for multi-step vs single-pass top-10,
  and single-passage sufficiency: how many chunks in the whole corpus contain all required
  evidence pieces (0 = no single passage can answer the question).

Commands
  python src/multistep.py ask "question"
  python src/multistep.py ask --no-hop1 "question"     same question without the first step (ablation)
  python src/multistep.py evaluate
"""

import json
import re
import sqlite3
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
sys.path.insert(0, str(SRC_DIR))
ROOT = SRC_DIR.parent
DB_PATH = ROOT / "data" / "registry" / "findoc_registry.db"
OUT_DIR = ROOT / "evaluation" / "multistep"

# fiscal year end month, from the 10-K period_end dates in the registry
# (NVDA ends late January, AVGO / AMAT around 1 November, MU around 1 September, QCOM late September)
FY_END_MONTH = {"INTC": 12, "AMD": 12, "TXN": 12, "NVDA": 1, "AVGO": 10, "AMAT": 10, "MU": 8, "QCOM": 9}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
MON_RE = r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|" \
         r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
FULL_DATE = re.compile(rf"\b{MON_RE}\s+(\d{{1,2}}),?\s+(20[12]\d)\b")
MONTH_YEAR = re.compile(rf"\b{MON_RE}\s+(?:of\s+)?(20[12]\d)\b")
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
YEAR_ONLY = re.compile(r"\b[Ii]n (20[12]\d),")        # "Also in 2023, we mutually agreed ..." (weak)
FISCAL_Q = re.compile(r"\b(first|second|third|fourth) quarter of (?:our )?fiscal (?:year )?(20[12]\d)\b", re.I)
ROLE_WORDS = {"CEO": r"chief executive officer|\bCEO\b", "CFO": r"chief financial officer|\bCFO\b"}
CUES = {"complet": r"complet|clos(?:ed|ing)\b", "clos": r"complet|clos(?:ed|ing)\b", "terminat": r"terminat",
        "announc": r"announc|introduc|unveil", "began": r"announc|impos|inform|effective|began|new\b|decision",
        "restriction": r"announc|impos|inform|effective|began|new\b|decision", "decision": r"decision|announc"}
STOP = set("the a an of in on to for it its and was were did when what who how after year fiscal quarter first "
           "full company deal acquisition plan planned agreement began begin announced completed closed "
           "terminated".split())
GENERIC = {"semiconductor", "inc", "inc.", "corporation", "corp", "technologies", "holdings", "ltd"}


# ---------------------------------------------------------------------------
# Fiscal calendar
# ---------------------------------------------------------------------------
def fiscal_period(ticker, d):
    """Calendar date -> (fiscal year, fiscal quarter) for the company's fiscal calendar."""
    end = FY_END_MONTH[ticker]
    fy = d.year if d.month <= end else d.year + 1
    q = ((d.month - end - 1) % 12) // 3 + 1
    return fy, q


def quarter_mid_date(ticker, fy, q):
    """Middle of a fiscal quarter as a calendar date (inverse of fiscal_period)."""
    end = FY_END_MONTH[ticker]
    start_year = fy if end == 12 else fy - 1
    m = end % 12 + 1 + 3 * (q - 1) + 1                 # middle month of the quarter
    y = start_year + (m - 1) // 12
    return date(y, (m - 1) % 12 + 1, 15)


def shift_quarter(fy, q, n):
    i = fy * 4 + (q - 1) + n
    return i // 4, i % 4 + 1


def _month(s):
    return next(i for i, m in enumerate(MONTHS, 1) if m.startswith(s.lower()[:3]))


# ---------------------------------------------------------------------------
# Step executors
# ---------------------------------------------------------------------------
class Steps:
    def __init__(self, searcher=None):
        from retrieval import HybridSearcher
        self.s = searcher or HybridSearcher()
        self.con = sqlite3.connect(DB_PATH)
        self.corpus = self.s.corpus

    def _chunk(self, cid):
        c = self.corpus[self.corpus.chunk_id == cid].iloc[0]
        return c

    def _ev(self, c, text, note=""):
        return {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "source": f"{c.ticker} {c.doc_type} {c.period}",
                "text": text.strip()[:400], "note": note}

    # --- hop: when did the event happen? --------------------------------------------
    def event_date(self, ticker, event):
        ev = event.lower()
        cue = next((v for k, v in CUES.items() if k in ev), r"complet|clos|terminat|announc")
        year_hint = re.findall(r"\b(20[12]\d)\b", event)
        terms = [w for w in re.findall(r"[A-Za-z0-9.]+", event)
                 if w.lower() not in STOP and w.lower() not in GENERIC and not re.fullmatch(r"20\d\d", w)
                 and len(w) > 1]
        # a sentence must contain one of the names (capitalised terms) and one of the other terms, if any
        proper = [t for t in terms if t[0].isupper()]
        other = [t for t in terms if not t[0].isupper()]

        def mentions(sent):
            low = sent.lower()
            return ((not proper or any(t.lower() in low for t in proper))
                    and (not other or any(t.lower() in low for t in other)))

        res = self.s.search(f"{ticker} {event}", k=80, method="bm25")["results"]
        votes, support = Counter(), {}
        for c in res.itertuples():
            text = re.sub(r"\s+", " ", c.text)
            for sent in re.split(r"(?<=[.;])\s+|•", text):
                if not mentions(sent) or not re.search(cue, sent, re.I):
                    continue
                if re.search(r"\b(expect|anticipat|will|may|could|pending)\b", sent, re.I):
                    continue                                   # forward-looking, not the event itself
                for m in FULL_DATE.finditer(sent):
                    d = date(int(m.group(3)), _month(m.group(1)), int(m.group(2)))
                    votes[d] += 2; support.setdefault(d, (c, sent))
                for m in MONTH_YEAR.finditer(sent):
                    d = date(int(m.group(2)), _month(m.group(1)), 15)
                    votes[d] += 1; support.setdefault(d, (c, sent))
                for m in YEAR_ONLY.finditer(sent):             # year only: lowest weight, mid-year date
                    d = date(int(m.group(1)), 7, 1)
                    votes[d] += 0.5; support.setdefault(d, (c, sent))
                for m in FISCAL_Q.finditer(sent):              # "third quarter of fiscal year 2023"
                    d = quarter_mid_date(ticker, int(m.group(2)), ORD[m.group(1).lower()])
                    votes[d] += 1; support.setdefault(d, (c, sent))
        if year_hint:
            votes = Counter({d: v for d, v in votes.items() if str(d.year) in year_hint})
        if not votes:
            return None
        # merge a month-only date into a full date of the same month
        by_month = Counter()
        for d, v in votes.items():
            by_month[(d.year, d.month)] += v
        (y, mth), _ = by_month.most_common(1)[0]
        cands = [d for d in votes if (d.year, d.month) == (y, mth)]
        d = max(cands, key=lambda x: (votes[x], x.day != 15))
        c, sent = support[d]
        fy, fq = fiscal_period(ticker, d)
        return {"date": d.isoformat(), "fiscal_year": fy, "fiscal_quarter": fq,
                "votes": {f"{a}-{b:02d}": v for (a, b), v in by_month.most_common(3)},
                "evidence": [self._ev(c, sent, f"event date {d.isoformat()} -> FY{fy} Q{fq}")]}

    # --- hop: who held the role at that date? ----------------------------------------
    def _role_relations(self, ticker, role):
        df = pd.read_sql("SELECT r.subject, r.attributes, r.chunk_id, r.evidence, d.filing_date, d.fiscal_year "
                         "FROM relations r JOIN documents d USING(doc_id) WHERE r.predicate='holds_role'", self.con)
        a = df.attributes.map(json.loads)
        role_txt = a.map(lambda x: str(x.get("role", "")))
        df = df[(a.map(lambda x: x.get("company")) == ticker) & role_txt.str.contains(ROLE_WORDS[role], case=False)
                & (a.map(lambda x: x.get("event")) != "departing")].copy()
        df["person"] = df.subject.str.replace(r"^(Treasurer|President|Executive Vice President|EVP)\s+", "",
                                              regex=True)
        return df

    def role_at(self, ticker, role, when):
        d = date.fromisoformat(when)
        df = self._role_relations(ticker, role)
        score = Counter()
        best = {}
        for r in df.itertuples():
            gap = abs((date.fromisoformat(r.filing_date) - d).days)
            if gap <= 240:
                score[r.person] += 1 / (1 + gap / 60)
                if r.person not in best or gap < best[r.person][0]:
                    best[r.person] = (gap, r)
        if score:
            person = score.most_common(1)[0][0]
            r = best[person][1]
            c = self._chunk(r.chunk_id) if r.chunk_id in set(self.corpus.chunk_id) else None
            ev = [self._ev(c, r.evidence, f"{role} named in a document filed {r.filing_date}")] if c is not None else []
            return {"person": person, "method": "relations near date", "evidence": ev}
        return self._role_from_passages(ticker, role, d)

    def _role_from_passages(self, ticker, role, d):
        """Fallback: role phrases in passages from documents of the same fiscal year."""
        fy, _ = fiscal_period(ticker, d)
        name = r"([A-Z][a-z]+(?: [A-Z]\.)? [A-Z][a-z]+)"
        pats = [re.compile(name + r",? (?:\w+ ){0,5}(?:" + ROLE_WORDS[role] + ")"),
                re.compile("(?:" + ROLE_WORDS[role] + r"),? " + name)]
        res = self.s.search(f"{ticker} {role} {'chief financial officer' if role == 'CFO' else 'chief executive officer'}",
                            k=50, method="bm25")["results"]
        res = res[res.period.str.contains(str(fy)) | res.period.str.contains(str(fy - 1))]
        votes, sup = Counter(), {}
        for c in res.itertuples():
            text = re.sub(r"\s+", " ", c.text)
            for p in pats:
                for m in p.finditer(text):
                    if m.group(1).split()[0] in {"Our", "The", "Executive", "Senior", "Vice", "Chief"}:
                        continue
                    votes[m.group(1)] += 1; sup.setdefault(m.group(1), (c, text[max(0, m.start() - 80):m.end() + 80]))
        if not votes:
            return None
        person = votes.most_common(1)[0][0]
        c, t = sup[person]
        return {"person": person, "method": "role phrase in passages of FY%d" % fy, "evidence": [self._ev(c, t)]}

    def role_in(self, ticker, role, fiscal_year):
        df = self._role_relations(ticker, role)
        df = df[df.fiscal_year == fiscal_year]
        if df.empty:
            return None
        person = df.person.value_counts().index[0]
        r = df[df.person == person].iloc[0]
        c = self._chunk(r.chunk_id)
        return {"person": person, "method": f"holds_role relations in FY{fiscal_year}",
                "evidence": [self._ev(c, r.evidence)]}

    # --- hop: a reported figure -------------------------------------------------------
    def fact(self, ticker, metric, fy, fq=None):
        from eval_queries import _fact, _fmt, _num_patterns
        period = f"FY{fy}" + (f"Q{fq}" if fq else "")
        row = _fact(self.con, ticker, metric, period)
        if not row:
            return None
        value, unit = row[0], row[1]
        pats = _num_patterns(value, unit)
        sub = self.corpus[(self.corpus.ticker == ticker) & ~self.corpus.low_info]
        want = f"FY{fy}" + (f" Q{fq}" if fq else "")
        order = sorted(sub.index, key=lambda i: (sub.at[i, "period"] != want,
                                                  not str(sub.at[i, "period"]).startswith(f"FY{fy}"),
                                                  sub.at[i, "doc_type"] not in ("earnings_release", "10-K")))
        ev = []
        for i in order:
            text = re.sub(r"\s+", " ", sub.at[i, "text"])
            m = next((m for p in pats for m in [re.search(p, text, re.I)] if m), None)
            if m:
                ev = [self._ev(sub.loc[i], text[max(0, m.start() - 150):m.end() + 100],
                               f"states {metric} {period}")]
                break
        return {"ticker": ticker, "metric": metric, "period": period, "value": value, "display": _fmt(value, unit),
                "source": f"XBRL {row[2]} filed {row[3]}", "evidence": ev}

    # --- hop: passages for a sub-query built from earlier outputs ---------------------
    def passages(self, query, ticker, fiscal_year=None, must=None, k=3):
        # filter first (company, fiscal year, name from the earlier hop), then rank the survivors by BM25:
        # the sub-query is too specific for a global top-k list to contain the person's statements
        from retrieval import tokenize
        cor = self.corpus
        keep = (cor.ticker == ticker) & ~cor.low_info
        if fiscal_year:
            keep &= cor.period.str.startswith(f"FY{fiscal_year}")
        if must:
            keep &= cor.text.str.contains(must, case=False, regex=False)
        scores = self.s.bm25.scores(tokenize(query))
        idx = sorted(cor.index[keep], key=lambda i: -scores[i])
        res = cor.loc[idx]
        ev = []
        for c in res.head(k).itertuples():
            text = re.sub(r"\s+", " ", c.text)
            pos = text.lower().find(must.lower()) if must else 0
            ev.append(self._ev(c, text[max(0, pos - 100):pos + 300], "sub-query: " + query))
        return {"query": query, "n": len(ev), "evidence": ev}


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------
def _companies(text):
    from retrieval import parse_query
    found = [c for c in parse_query(text)["companies"] if c in FY_END_MONTH]
    return sorted(found, key=lambda t: _first_pos(text, t))


def _first_pos(text, ticker):
    from retrieval import TICKER_ALIASES
    pos = [m.start() for a, t in TICKER_ALIASES.items() if t == ticker
           for m in [re.search(rf"\b{re.escape(a)}\b", text.lower())] if m]
    return min(pos) if pos else 999


def _metric(text):
    from retrieval import parse_query
    ms = [m for m in parse_query(text)["metrics"] if m != "gross_margin"]
    return ms[0] if ms else "revenue"


def _role(text):
    t = text.lower()
    if re.search(r"\bcfo\b|chief financial", t):
        return "CFO"
    if re.search(r"\bceo\b|chief executive", t):
        return "CEO"
    return None


EVENT_ANCHORS = [   # (regex, unit, offset, mode)
    (r"first full quarter after (?:it |the company )?(?P<event>.+)", "quarter", 1, "single"),
    (r"in the quarter (?:it |when |that )?(?P<event>.+)", "quarter", 0, "single"),
    (r"in the fiscal year after (?:the )?(?P<event>.+)", "year", 1, "vs_event_year"),
    (r"in the (?:fiscal )?year (?:it |when |that |in which )?(?P<event>.+?)(?: compare with (?:its )?(?P<year>20\d\d).*)?$",
     "year", 0, "single"),
    (r"(?:change|grow|develop) after (?:the )?(?P<event>.+)", "year", 0, "vs_previous_year"),
]


def decompose(question):
    """Question -> plan (list of steps). Each step: id, op, args; '$sN.field' refers to an earlier output."""
    q = question.strip().rstrip("?").strip()
    role = _role(q)
    # A) role holder at the time of an event: "Who was <co>'s <role> when <event>"
    m = re.search(r"who was (?P<co>.+?)'s? (?:CEO|CFO|chief executive officer|chief financial officer) when (?P<event>.+)",
                  q, re.I)
    if m:
        co = _companies(m.group("co"))[0]
        ev_co = (_companies(m.group("event")) or [co])[0]
        return [{"id": "s1", "op": "event_date", "args": {"ticker": ev_co, "event": m.group("event")}},
                {"id": "s2", "op": "role_at", "args": {"ticker": co, "role": role, "when": "$s1.date"}},
                {"id": "answer", "op": "answer_person", "args": {"from": "s2", "role": role, "event": "s1"}}]
    # B) what did <co>'s <role> say about <topic> (in fiscal YYYY)
    m = re.search(r"what did (?P<co>.+?)'s? (?:CEO|CFO|chief executive officer|chief financial officer) say about "
                  r"(?P<topic>.+?)(?: in (?:fiscal )?(?P<fy>20\d\d))?$", q, re.I)
    if m:
        co = _companies(m.group("co"))[0]
        fy = int(m.group("fy")) if m.group("fy") else None
        return [{"id": "s1", "op": "role_in", "args": {"ticker": co, "role": role, "fiscal_year": fy}},
                {"id": "s2", "op": "passages", "args": {"query": "$s1.person " + m.group("topic"), "ticker": co,
                                                        "fiscal_year": fy, "must": "$s1.surname"}},
                {"id": "answer", "op": "answer_quotes", "args": {"from": "s2", "person": "s1"}}]
    # C) a figure anchored to an event
    for pat, unit, offset, mode in EVENT_ANCHORS:
        m = re.search(pat, q, re.I)
        if not m:
            continue
        event = re.sub(r"^(?:did|has|had)\s+", "", m.group("event")).strip()
        main = q[:m.start()]
        cos = _companies(main) or _companies(q)
        ev_co = (_companies(event) or cos)[0]
        metric = _metric(main) if _metric(main) != "revenue" or "revenue" in main.lower() else _metric(q)
        steps = [{"id": "s1", "op": "event_date", "args": {"ticker": ev_co, "event": event}}]
        explicit = m.groupdict().get("year")
        n = 2
        for co in cos:
            if unit == "quarter":
                steps.append({"id": f"s{n}", "op": "fact", "args": {"ticker": co, "metric": metric,
                                                                    "anchor": "$s1", "unit": "quarter",
                                                                    "offset": offset}}); n += 1
            else:
                steps.append({"id": f"s{n}", "op": "fact", "args": {"ticker": co, "metric": metric, "anchor": "$s1",
                                                                    "unit": "year", "offset": offset}}); n += 1
                if mode in ("vs_event_year", "vs_previous_year") or explicit:
                    other = ({"year": int(explicit)} if explicit else
                             {"anchor": "$s1", "unit": "year", "offset": offset - 1})
                    steps.append({"id": f"s{n}", "op": "fact", "args": {"ticker": co, "metric": metric,
                                                                        **other}}); n += 1
        steps.append({"id": "answer", "op": "answer_figures", "args": {"event": "s1", "mode": mode}})
        return steps
    # D) no multi-hop pattern: comparison / trend decomposition or a single retrieval
    cos = _companies(q)
    from retrieval import parse_query
    p = parse_query(q)
    if len(cos) >= 2 and p["metrics"]:
        steps = [{"id": f"s{i}", "op": "fact", "args": {"ticker": c, "metric": _metric(q), "year": y}}
                 for i, (c, y) in enumerate([(c, y) for c in cos for y in (p["years"] or [None])], 1)]
        return steps + [{"id": "answer", "op": "answer_figures", "args": {"event": None, "mode": "compare"}}]
    return [{"id": "s1", "op": "single", "args": {"query": question}},
            {"id": "answer", "op": "answer_single", "args": {"from": "s1"}}]


# ---------------------------------------------------------------------------
# Execution and answer combination
# ---------------------------------------------------------------------------
def _resolve(v, out):
    if isinstance(v, str) and re.fullmatch(r"\$s\d+(\.\w+)?", v):
        sid, _, field = v[1:].partition(".")
        o = out.get(sid)
        if o is None:
            return None
        if not field:
            return o
        if field == "surname":
            return o["person"].split()[-1]
        return o.get(field)
    if isinstance(v, str) and "$s" in v:
        return re.sub(r"\$(s\d+)\.(\w+)", lambda m: str(_resolve(f"${m.group(1)}.{m.group(2)}", out)), v)
    return v


def execute(plan, steps, skip=()):
    out, trace = {}, []
    for st in plan:
        if st["op"].startswith("answer"):
            continue
        if st["id"] in skip:
            out[st["id"]] = None
            trace.append({"step": st["id"], "op": st["op"], "skipped": True})
            continue
        a = {k: _resolve(v, out) for k, v in st["args"].items()}
        r = None
        if st["op"] == "event_date":
            r = steps.event_date(a["ticker"], a["event"])
        elif st["op"] == "role_at":
            r = steps.role_at(a["ticker"], a["role"], a["when"]) if a["when"] else None
        elif st["op"] == "role_in":
            fy = a["fiscal_year"] or 2024
            r = steps.role_in(a["ticker"], a["role"], fy)
        elif st["op"] == "fact":
            if "year" in a:
                fy, fq = a["year"], None
                if fy is None:
                    fy = 2024
            else:
                anc = a["anchor"]
                if anc is None:                      # bridging hop missing -> latest fiscal year (as single-pass)
                    fy, fq = 2024, None
                elif a["unit"] == "quarter":
                    fy, fq = shift_quarter(anc["fiscal_year"], anc["fiscal_quarter"], a["offset"])
                else:
                    fy, fq = anc["fiscal_year"] + a["offset"], None
            r = steps.fact(a["ticker"], a["metric"], fy, fq)
        elif st["op"] == "passages":
            if a["query"] and "None" not in a["query"]:
                r = steps.passages(a["query"], a["ticker"], a["fiscal_year"], a["must"])
        elif st["op"] == "single":
            r = steps.s.search(a["query"], k=5, method="auto")
        out[st["id"]] = r
        trace.append({"step": st["id"], "op": st["op"], "args": a,
                      "result": {k: v for k, v in (r or {}).items() if k not in ("evidence", "results", "parsed",
                                                                                   "facts", "relations")}})
    return out, trace


def combine(plan, out):
    ans = plan[-1]
    evidence = [e for o in out.values() if isinstance(o, dict) for e in o.get("evidence", [])]
    if ans["op"] == "answer_person":
        p, ev = out.get(ans["args"]["from"]), out.get(ans["args"]["event"])
        if not p:
            return "Could not determine the role holder.", evidence
        when = f" when the event happened ({ev['date']})" if ev else ""
        return f"{p['person']} was the {ans['args']['role']}{when}.", evidence
    if ans["op"] == "answer_quotes":
        p, ps = out.get(ans["args"]["person"]), out.get(ans["args"]["from"])
        if not p or not ps or not ps["n"]:
            return "No statement found.", evidence
        return f"{p['person']} ({p['method']}); {ps['n']} statements found, e.g.: \"{ps['evidence'][0]['text'][:250]}\"", evidence
    if ans["op"] == "answer_figures":
        ev = out.get(ans["args"]["event"]) if ans["args"]["event"] else None
        facts = [o for k, o in out.items() if k != ans["args"]["event"] and o and "value" in o]
        if not facts:
            return "No reported figure found.", evidence
        lead = (f"Event dated {ev['date']} (FY{ev['fiscal_year']} Q{ev['fiscal_quarter']} of the company's fiscal "
                f"calendar). ") if ev else ""
        parts = [f"{f['ticker']} {f['metric']} {f['period']} = {f['display']}" for f in facts]
        txt = lead + "; ".join(parts)
        by_co = {}
        for f in facts:
            by_co.setdefault(f["ticker"], []).append(f)
        for co, fs in by_co.items():
            if len(fs) == 2:
                a, b = sorted(fs, key=lambda f: f["period"])
                ch = (b["value"] - a["value"]) / abs(a["value"]) * 100
                txt += f". {co}: {a['period']} -> {b['period']} {'+' if ch >= 0 else ''}{ch:.1f}%"
        if len(by_co) >= 2:
            top = max(facts, key=lambda f: f["value"])
            txt += f". Highest: {top['ticker']}"
        return txt, evidence
    r = out.get(ans["args"]["from"])
    if r is None or r["results"].empty:
        return "No answer.", evidence
    t = r["results"].iloc[0]
    return f"(single retrieval) top passage: {t.ticker} {t.doc_type} {t.period}", evidence


class MultiStep:
    def __init__(self, searcher=None):
        self.steps = Steps(searcher)

    def ask(self, question, skip=()):
        plan = decompose(question)
        out, trace = execute(plan, self.steps, skip)
        answer, evidence = combine(plan, out)
        return {"question": question, "plan": plan, "trace": trace, "outputs": out, "answer": answer,
                "evidence": evidence, "n_documents": len({e["doc_id"] for e in evidence})}


def show(r):
    print(f"\nQ: {r['question']}\nplan:")
    for st in r["plan"]:
        print(f"  {st['id']:6s} {st['op']:15s} {st['args']}")
    print("steps:")
    for t in r["trace"]:
        print(f"  {t['step']:6s} {t['op']:15s} -> {t.get('result', 'SKIPPED')}")
    print(f"ANSWER: {r['answer']}")
    print(f"evidence from {r['n_documents']} documents:")
    for e in r["evidence"]:
        print(f"  [{e['source']}] {e['note']}: ...{e['text'][:220]}...")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
# gold: answer = person name or (ticker, metric, period) facts; hop1 = event year-month or person;
# pieces = evidence pieces that a complete answer needs (ticker, regex) besides the XBRL values
TEST = [
    # development (rules written on these)
    ("M01", "dev", "How did AMD's revenue change after the Xilinx acquisition closed?",
     {"facts": [("AMD", "revenue", "FY2021"), ("AMD", "revenue", "FY2022")], "hop1": "2022-02",
      "pieces": [("AMD", r"Xilinx.{0,200}(complet|clos)|(complet|clos).{0,200}Xilinx")]}),
    ("M02", "dev", "What was Broadcom's revenue in the first full quarter after it completed the VMware acquisition?",
     {"facts": [("AVGO", "revenue", "FY2024Q2")], "hop1": "2023-11",
      "pieces": [("AVGO", r"VMware.{0,200}(complet|clos)|(complet|clos).{0,200}VMware")]}),
    ("M03", "dev", "Who was Intel's CFO when the Tower Semiconductor deal was terminated?",
     {"person": "Zinsner", "hop1": "2023",          # filings state only the year ("Also in 2023, ...")
      "pieces": [("INTC", r"Tower.{0,200}terminat|terminat.{0,200}Tower"), ("INTC", r"Zinsner")]}),
    ("M04", "dev", "Did NVIDIA's revenue grow in the fiscal year after the 2022 China export restrictions began?",
     {"facts": [("NVDA", "revenue", "FY2023"), ("NVDA", "revenue", "FY2024")], "hop1": "2022-0[89]",
      "pieces": [("NVDA", r"export.{0,300}China|China.{0,300}export")]}),
    ("M05", "dev", "What did Micron's CEO say about AI demand in fiscal 2024?",
     {"person": "Mehrotra", "hop1_person": "Mehrotra", "pieces": [("MU", r"Mehrotra"), ("MU", r"\bAI\b")]}),
    ("M06", "dev", "How did Intel's revenue in the year it announced IDM 2.0 compare with its 2023 revenue?",
     {"facts": [("INTC", "revenue", "FY2021"), ("INTC", "revenue", "FY2023")], "hop1": "2021-03",
      "pieces": [("INTC", r"IDM 2\.0")]}),
    # held-out test questions (rules not changed after running these)
    ("H01", "test", "Who was AMD's CFO when the Xilinx acquisition closed?",
     {"person": "Kumar", "hop1": "2022-02",
      "pieces": [("AMD", r"Xilinx.{0,200}(complet|clos)|(complet|clos).{0,200}Xilinx"), ("AMD", r"Kumar")]}),
    ("H02", "test", "Who was Intel's CEO when Intel announced IDM 2.0?",
     {"person": "Gelsinger", "hop1": "2021-03", "pieces": [("INTC", r"IDM 2\.0"), ("INTC", r"Gelsinger")]}),
    ("H03", "test", "What was NVIDIA's revenue in the quarter it terminated the Arm acquisition?",
     {"facts": [("NVDA", "revenue", "FY2023Q1")], "hop1": "2022-02",
      "pieces": [("NVDA", r"\bArm\b.{0,200}terminat|terminat.{0,200}\bArm\b")]}),
    ("H04", "test", "What was Broadcom's revenue in the fiscal year it completed the VMware acquisition?",
     {"facts": [("AVGO", "revenue", "FY2024")], "hop1": "2023-11",
      "pieces": [("AVGO", r"VMware.{0,200}(complet|clos)|(complet|clos).{0,200}VMware")]}),
    ("H05", "test", "What was Qualcomm's net income in the fiscal year it completed the Veoneer acquisition?",
     {"facts": [("QCOM", "net_income", "FY2022")], "hop1": "2022-04",
      "pieces": [("QCOM", r"Veoneer.{0,200}(complet|clos|acqui)|(complet|clos|acqui).{0,200}Veoneer")]}),
    ("H06", "test", "What was Intel's operating income in the year the Tower Semiconductor deal was terminated?",
     {"facts": [("INTC", "operating_income", "FY2023")], "hop1": "2023",
      "pieces": [("INTC", r"Tower.{0,200}terminat|terminat.{0,200}Tower")]}),
    ("H07", "test", "Compare Intel's and AMD's revenue in the year AMD completed the Xilinx acquisition",
     {"facts": [("INTC", "revenue", "FY2022"), ("AMD", "revenue", "FY2022")], "hop1": "2022-02",
      "pieces": [("AMD", r"Xilinx.{0,200}(complet|clos)|(complet|clos).{0,200}Xilinx")]}),
    ("H08", "test", "What did NVIDIA's CFO say about data center demand in fiscal 2024?",
     {"person": "Kress", "hop1_person": "Kress", "pieces": [("NVDA", r"Kress"), ("NVDA", r"data center")]}),
    ("H09", "test", "How did Micron's net income change in the fiscal year after the China CAC decision?",
     {"facts": [("MU", "net_income", "FY2023"), ("MU", "net_income", "FY2024")], "hop1": "2023-05",
      "pieces": [("MU", r"Cyberspace Administration|\bCAC\b")]}),
]


def _gold_values(gold, con):
    from eval_queries import _fact, _num_patterns
    out = []
    for t, m, p in gold.get("facts", []):
        row = _fact(con, t, m, p)
        out.append((t, m, p, row[0] if row else None, "|".join(_num_patterns(row[0], row[1])) if row else None))
    return out


def single_pass(steps, question):
    """Baseline without decomposition: one retrieval + structured lookup of the parsed question."""
    from retrieval import parse_query
    res = steps.s.search(question, k=10, method="auto")
    p = res["parsed"]
    cos = _companies(question) or p["companies"]
    role = _role(question)
    answer = {}
    if role and cos:
        df = steps._role_relations(cos[0], role)
        answer["person"] = df.person.value_counts().index[0] if len(df) else None
    elif cos:
        metric = _metric(question)
        years = p["years"] or [2024]                    # no event anchor -> named year or latest year
        answer["facts"] = []
        for c in cos:
            for y in years:
                f = steps.fact(c, metric, y)
                if f:
                    answer["facts"].append(f)
    return res, answer


def _covered(pieces, chunks):
    """pieces: list of (ticker, regex); chunks: list of (ticker, text)."""
    return [any(tk == t and re.search(rx, txt, re.I | re.S) for tk, txt in chunks) for t, rx in pieces]


def evaluate():
    from retrieval import HybridSearcher
    searcher = HybridSearcher()
    ms = MultiStep(searcher)
    con = sqlite3.connect(DB_PATH)
    corpus = searcher.corpus[~searcher.corpus.low_info]
    ctexts = [(t, re.sub(r"\s+", " ", x)) for t, x in zip(corpus.ticker, corpus.text)]
    rows, details = [], []
    for qid, split, q, gold in TEST:
        gv = _gold_values(gold, con)
        pieces = list(gold["pieces"]) + [(t, rx) for t, m, p, v, rx in gv if rx]

        def correct(person=None, facts=None):
            if "person" in gold:
                return bool(person) and gold["person"].lower() in person.lower()
            got = {(f["ticker"], f["metric"], f["period"]) for f in (facts or [])}
            return all((t, m, p) in got for t, m, p, v, rx in gv)

        def run(skip=()):
            r = ms.ask(q, skip)
            facts = [o for o in r["outputs"].values() if isinstance(o, dict) and "value" in o]
            # the person is the output of the role step (s2 for role_at, s1 for role_in)
            person = next((o["person"] for k, o in r["outputs"].items() if isinstance(o, dict) and "person" in o),
                          None)
            return r, correct(person, facts)

        r, ok = run()
        r_ab, ok_ab = run(skip=("s1",))
        s1 = r["outputs"].get("s1") or {}
        if "hop1" in gold:
            hop_ok = bool(re.match(gold["hop1"], s1.get("date", "")))
        else:
            hop_ok = gold["hop1_person"].lower() in str(s1.get("person", "")).lower()
        res, base = single_pass(ms.steps, q)
        base_ok = correct(base.get("person"), base.get("facts"))
        # evidence coverage: multi-step evidence vs single-pass top-10 passages
        ms_chunks = [(e["source"].split()[0], e["text"]) for e in r["evidence"]]
        ms_chunks += [(e["source"].split()[0], re.sub(r"\s+", " ", corpus[corpus.chunk_id == e["chunk_id"]].text.iloc[0]))
                      for e in r["evidence"] if (corpus.chunk_id == e["chunk_id"]).any()]
        sp_chunks = [(t.ticker, re.sub(r"\s+", " ", t.text)) for t in res["results"].itertuples()]
        cov_ms = _covered(pieces, ms_chunks)
        cov_sp = _covered(pieces, sp_chunks)
        top1 = sp_chunks[:1]
        n_all = sum(all(tk == t and re.search(rx, txt, re.I | re.S) for t, rx in pieces) for tk, txt in ctexts
                    if any(tk == t for t, _ in pieces))
        rows.append({"id": qid, "split": split, "multistep_correct": ok, "hop1_correct": hop_ok,
                     "no_hop1_correct": ok_ab, "single_pass_correct": base_ok,
                     "evidence_coverage_multistep": sum(cov_ms) / len(pieces),
                     "evidence_coverage_single_top10": sum(cov_sp) / len(pieces),
                     "single_top1_has_all": all(_covered(pieces, top1)),
                     "corpus_chunks_with_all_pieces": n_all, "n_pieces": len(pieces),
                     "documents_used": r["n_documents"], "answer": r["answer"]})
        details.append({"id": qid, "question": q, "plan": r["plan"], "trace": r["trace"], "answer": r["answer"],
                        "evidence": r["evidence"], "no_hop1_answer": r_ab["answer"],
                        "single_pass_answer": {k: ([f["ticker"] + " " + f["period"] + " " + f["display"] for f in v]
                                                   if k == "facts" else v) for k, v in base.items()}})
        show(r)
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "multistep_results.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "multistep_traces.json").write_text(json.dumps(details, indent=2, default=str), encoding="utf-8")
    num = ["multistep_correct", "hop1_correct", "no_hop1_correct", "single_pass_correct",
           "evidence_coverage_multistep", "evidence_coverage_single_top10", "single_top1_has_all"]
    summary = df.groupby("split")[num].mean()
    summary.loc["all"] = df[num].mean()
    summary["corpus_chunks_with_all_pieces_eq0"] = list(df.groupby("split").apply(
        lambda g: (g.corpus_chunks_with_all_pieces == 0).mean())) + [(df.corpus_chunks_with_all_pieces == 0).mean()]
    summary["mean_documents_used"] = list(df.groupby("split").documents_used.mean()) + [df.documents_used.mean()]
    (OUT_DIR / "multistep_summary.json").write_text(summary.round(4).to_json(orient="index", indent=2),
                                                    encoding="utf-8")
    pd.set_option("display.width", 250)
    print("\n" + df.drop(columns=["answer"]).to_string())
    print("\n" + summary.round(3).T.to_string())
    return df, summary


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if cmd == "ask":
        args = sys.argv[2:]
        if "--no-hop1" in args:                  # ablation demo: delete the first step's evidence
            args.remove("--no-hop1")
            print("ABLATION: step s1 is skipped, its evidence deleted; everything else unchanged")
            show(MultiStep().ask(" ".join(args), skip=("s1",)))
        else:
            show(MultiStep().ask(" ".join(args)))
    else:
        evaluate()
