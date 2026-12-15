"""
Self-evaluating response generation  (requirement F).

  question -> retrieve -> GENERATE (Qwen2.5-0.5B-Instruct, local CPU) -> VERIFY -> decide:
       ANSWER            every claim supported by the evidence and nothing required is missing
       RETRIEVE MORE     a claim is unsupported or required information is missing -> targeted
                         sub-queries for the missing company / period, regenerate (max 1 retry)
       ABSTAIN           still no supported answer after the retry (or the generator found nothing)
                         -> unsupported claims are removed; if none remain, the system abstains

The verifier is independent of the generator: it does NOT ask the LLM whether its answer is right.
For every generated claim (sentence) it looks for one evidence passage that supports it:
  numbers     every figure in the claim must occur in the passage within the rounding of the stated
              figure ("$18.1 billion" ~ "18,120" in a table in millions)
  entities    companies named in the claim must be the passage's company (or named in it); person
              names must occur in it
  period      a quarter / year in the claim must agree with the passage's fiscal period or be stated
              in the passage
  entailment  DeBERTa-v3 NLI (section C) between the passage window around the figure and the claim:
              numeric claims must not be contradicted, text claims must be entailed
Coverage (missing information): from the parsed question - every company, year and measure asked
for must appear in the answer; a comparison needs >= 2 companies, a trend >= 2 periods.

Evaluation (each part of the verifier evaluated on its own, then the whole loop)
  1. claim support, controlled claims: XBRL facts whose value is stated in a passage; for each fact a
     correct claim and four wrong ones (wrong number, wrong period, wrong company, correct claim but
     evidence removed). Gold labels come from XBRL, the verifier only sees passages. Facts looked at
     while developing the verifier (dev_facts.json) are excluded.
     Baselines: lexical overlap, NLI only, LLM judge (Qwen asked "is the claim supported?").
  2. missing information: question/answer pairs built from XBRL facts, complete or with one known
     part removed (company, year, figure, measure, 2nd company of a comparison, 2nd period of a
     trend), plus complete answers worded differently (false-alarm test).
     Baselines: question-word overlap, LLM asked "is the answer complete?".
  3. end to end (answer / retrieve more / abstain) on the evaluation queries plus 12 questions the
     corpus cannot answer: accuracy before / after verification, abstention on answerable vs
     unanswerable questions, accuracy of the answers that were given (selective accuracy), and
     AUROC of the verifier score vs the LLM's own confidence (self-check) for predicting a wrong
     answer; the self-check is also compared at the same number of answered questions.

Commands
  python src/verify.py ask "question"
  python src/verify.py claims        evaluation 1
  python src/verify.py coverage      evaluation 2 (missing-information check)
  python src/verify.py endtoend      evaluation 3
"""

import json
import random
import re
import sqlite3
import sys
import time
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
OUT_DIR = ROOT / "evaluation" / "verification"
GEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
K_PASSAGES = 5
PASSAGE_WORDS = 180
NAMES = {"NVDA": "NVIDIA", "AMD": "AMD", "INTC": "Intel", "AVGO": "Broadcom", "QCOM": "Qualcomm",
         "MU": "Micron", "TXN": "Texas Instruments", "AMAT": "Applied Materials"}
METRIC_WORDS = {"revenue": "revenue", "net_income": "net income", "operating_income": "operating income"}
ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}

# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
NUM_RE = re.compile(r"(?<![\w.\[])(\()?\$?\s?(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)\)?\s*"
                    r"(billion|million|thousand|bn|%|percent)?", re.I)
SCALE = {"billion": 1e9, "bn": 1e9, "million": 1e6, "thousand": 1e3}


def numbers(text, evidence=False):
    """Figures in a text as (value, tolerance, is_percent). Years, citations and bare small integers
    are skipped. In evidence, a bare number may be a table entry in millions or thousands."""
    out = []
    for m in NUM_RE.finditer(text):
        raw, unit = m.group(2), (m.group(3) or "").lower()
        has_dollar = "$" in m.group(0)
        if not unit and not has_dollar and "," not in raw and "." not in raw:
            continue                                           # years, counts, "Q3", citation numbers
        if not unit and not has_dollar and re.fullmatch(r"(19|20)\d\d", raw):
            continue
        v = float(raw.replace(",", ""))
        if m.group(1):                                         # (5,833) = negative in tables
            v = -abs(v)
        dec = len(raw.split(".")[1]) if "." in raw else 0
        pct = unit in ("%", "percent")
        scale = SCALE.get(unit, 1.0)
        tol = 0.5 * 10 ** -dec
        out.append((v * scale, tol * scale, pct))
        if evidence and not unit and not pct:                  # table cell "18,120" in millions
            out.append((v * 1e6, tol * 1e6, False))
            out.append((v * 1e3, tol * 1e3, False))
    return out


def number_found(n, ev_nums):
    v, tol, pct = n
    return any(p == pct and abs(abs(v) - abs(e)) <= max(tol, t) + 1e-9 * abs(v) for e, t, p in ev_nums)


# ---------------------------------------------------------------------------
# Evidence passages
# ---------------------------------------------------------------------------
def _window(text, query, words=PASSAGE_WORDS):
    """The part of a chunk with the most query words (keeps prompts short)."""
    toks = text.split()
    if len(toks) <= words:
        return text
    q = {w.lower().strip("?,.'s") for w in query.split() if len(w) > 3}
    best, best_i = -1, 0
    for i in range(0, len(toks) - words + 1, 30):
        s = sum(t.lower().strip(",.()$") in q for t in toks[i:i + words])
        if s > best:
            best, best_i = s, i
    return " ".join(toks[best_i:best_i + words])


def passage(row, query):
    head = f"{NAMES.get(row.ticker, row.ticker)} ({row.ticker}) {row.doc_type} {row.period}"
    return {"chunk_id": row.chunk_id, "doc_id": row.doc_id, "ticker": row.ticker, "period": str(row.period),
            "doc_type": row.doc_type, "header": head, "text": _window(re.sub(r"\s+", " ", row.text), query)}


def retrieve(searcher, query, k=K_PASSAGES, exclude=()):
    res = searcher.search(query, k=k + len(exclude), method="auto")["results"]
    res = res[~res.chunk_id.isin(exclude)].head(k)
    return [passage(r, query) for r in res.itertuples()]


# ---------------------------------------------------------------------------
# Generator (local small LLM)
# ---------------------------------------------------------------------------
class Generator:
    def __init__(self, name=GEN_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.float32)
        self.model.eval()

    def _ids(self, msgs):
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        return ids["input_ids"] if hasattr(ids, "keys") else ids

    def answer(self, question, passages, max_new_tokens=110):
        ctx = "\n\n".join(f"[{i}] {p['header']}: {p['text']}" for i, p in enumerate(passages, 1))
        msgs = [{"role": "system", "content": "You answer questions about company filings using ONLY the context. "
                 "Answer in one to three sentences. Name the company and the period, give exact figures, and cite "
                 "the passage like [1]. If the context does not contain the answer, reply exactly: Not found in "
                 "the documents."},
                {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]
        ids = self._ids(msgs)
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def p_yes(self, prompt):
        """P('yes') of the next token: used for the LLM self-check / LLM-judge baselines."""
        ids = self._ids([{"role": "user", "content": prompt}])
        with self.torch.no_grad():
            logits = self.model(ids).logits[0, -1]
        y = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "Yes")]
        n = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("no", "No")]
        lp = self.torch.log_softmax(logits, -1)
        py, pn = lp[y].exp().sum().item(), lp[n].exp().sum().item()
        return py / (py + pn + 1e-12)

    def self_check(self, question, passages, answer):
        ctx = "\n".join(f"[{i}] {p['header']}: {p['text']}" for i, p in enumerate(passages, 1))
        return self.p_yes(f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer: {answer}\n\n"
                          f"Is this answer correct and fully supported by the context? Reply yes or no.")

    def judge_claim(self, claim, passages):
        ctx = "\n".join(f"[{i}] {p['header']}: {p['text']}" for i, p in enumerate(passages, 1))
        return self.p_yes(f"Context:\n{ctx}\n\nClaim: {claim}\n\nIs the claim supported by the context? "
                          f"Reply yes or no.")


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------
def split_claims(answer):
    if re.search(r"not found in the documents", answer, re.I) or not answer.strip():
        return []
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", answer.strip())
    out = []
    for s in sents:
        s = s.strip()
        if len(s.split()) < 3 or not re.search(r"[A-Za-z]", s):
            continue
        out += atomic(s)
    return out


def atomic(sent):
    """'Revenue was $18.12 billion, up 206% from Q2 and up 34% from a year ago.' ->
    'Revenue was $18.12 billion.' / 'Revenue was up 206% from Q2.' / 'Revenue was up 34% from a year ago.'
    so that every figure is verified together with what it is said to describe."""
    s = re.sub(r"\s*\[\d+\]", "", sent).strip().rstrip(".")
    nums = list(NUM_RE.finditer(s))
    nums = [m for m in nums if numbers(m.group(0))]
    if len(nums) < 2:
        return [s + "."]
    head = s[:nums[0].start()]
    verbs = list(re.finditer(r"\b(was|were|is|totaled|reached|reported|grew to|fell to)\b", head)) or \
        list(re.finditer(r"\bof\b", head))
    verb = verbs[-1] if verbs else None                 # the verb closest to the first figure
    if not verb:
        return [s + "."]
    subject = s[:verb.end()].strip()
    rest = s[verb.end():]
    parts = [p.strip(" ,;") for p in re.split(r",\s*(?:and\s+)?|\s+and\s+(?=(?:up|down|an?|compared|which|\$|\d))", rest)]
    parts = [p for p in parts if p]
    claims, carry = [], ""
    for p in parts:
        if numbers(p):
            claims.append(f"{subject} {p}.")
        elif claims:
            claims[-1] = claims[-1][:-1] + f", {p}."
    return claims or [s + "."]


def _alias_in(alias, text):
    """Aliases are stored lower-case. Short ones ("amd", "mu", "ti", "arm") must be written in capitals
    in the text, so that the word "mu" or "arm" is not read as a company; longer ones match in any case."""
    if len(alias) <= 4:
        return re.search(rf"\b{re.escape(alias.upper())}\b", text) is not None
    return re.search(rf"\b{re.escape(alias)}\b", text, re.I) is not None


def _claim_companies(text, ours_only=False):
    """Companies named in a text: our 8 tickers and the other companies the corpus knows
    (TSMC, Apple, ...) so that a claim about a company we have no filings for is not left unchecked."""
    from retrieval import TICKER_ALIASES
    return {t for alias, t in TICKER_ALIASES.items() if (t in NAMES or not ours_only) and _alias_in(alias, text)}


def _company_named(t, text):
    from retrieval import TICKER_ALIASES
    return any(_alias_in(a, text) for a, tt in TICKER_ALIASES.items() if tt == t)


def _is_table(p):
    return ":table" in str(p.get("chunk_id", ""))


def _people(text):
    from retrieval import TICKER_ALIASES
    skip = {a.lower() for a in TICKER_ALIASES} | {"data center", "fiscal year", "the company", "gross margin"}
    out = []
    for m in re.finditer(r"\b([A-Z][a-z]+(?: [A-Z]\.)? [A-Z][a-z]+)\b", text):
        s = m.group(1)
        if s.lower() in skip or s.split()[0] in {"The", "In", "On", "For", "During", "Revenue", "Net", "Total",
                                                 "Third", "Second", "First", "Fourth", "Fiscal", "Data"}:
            continue
        out.append(s)
    return out


def _periods(text):
    qs = {ORD[m.lower()] for m in re.findall(r"\b(first|second|third|fourth)[\s-]quarter", text, re.I)}
    qs |= {int(m) for m in re.findall(r"\bQ([1-4])\b", text)}
    ys = {int(y) for y in re.findall(r"\b(20[12]\d)\b", text)}
    return qs, ys


QOQ = r"previous quarter|prior quarter|sequential|from Q[1-4]|quarter-over-quarter|last quarter"
YOY = r"year ago|prior year|previous year|year-over-year|year over year|from Q[1-4] (?:fiscal )?20\d\d|last year"
ANNUAL = r"full[- ]year|fiscal (?:year )?20\d\d|year ended|twelve months|annual|for the year"


def _basis_ok(claim, window):
    """A growth rate must describe the same comparison base as in the evidence (quarter vs year)."""
    for m in NUM_RE.finditer(claim):
        if (m.group(3) or "").lower() not in ("%", "percent"):
            continue
        after = claim[m.end():m.end() + 45]
        cb = "q" if re.search(QOQ, after, re.I) else "y" if re.search(YOY, after, re.I) else None
        if not cb:
            continue
        for e in NUM_RE.finditer(window):
            if (e.group(3) or "").lower() in ("%", "percent") and e.group(2) == m.group(2):
                ea = window[e.end():e.end() + 45]
                eb = "q" if re.search(QOQ, ea, re.I) else "y" if re.search(YOY, ea, re.I) else None
                if eb and eb != cb:
                    return False
    return True


def _annual_near(claim, window):
    """Is a figure of the claim stated as a full-year figure? The sentence holding the figure must
    say so ("full-year", "fiscal 2023", "year ended") and not call it a quarter before the figure."""
    for sent in re.split(r"(?<=[.;])\s+|•", window):
        for e in NUM_RE.finditer(sent):
            ev = numbers(e.group(0), True)
            if not ev or not any(number_found(n, ev) for n in numbers(claim)):
                continue
            before = sent[:e.start()]
            if re.search(r"quarter", before[-80:], re.I):
                continue
            if re.search(ANNUAL, sent, re.I):
                return True
    return False


def _period_ok(claim, p, window):
    qs, ys = _periods(claim)
    m = re.match(r"FY(\d{4})(?: Q(\d))?", p["period"] or "")
    pfy, pq = (int(m.group(1)), int(m.group(2)) if m.group(2) else None) if m else (None, None)
    wq, wy = _periods(window)
    if not _basis_ok(claim, window):
        return False
    # a full-year claim needs a full-year figure: a quarterly passage only if it says "fiscal year" etc.
    if ys and not qs and pq and numbers(claim) and not _annual_near(claim, window):
        return False
    if qs and pq and pq not in qs and not (qs & wq):
        return False
    if ys and pfy and pfy not in ys and not (ys & wy) and not (ys & {pfy - 1}):
        return False                       # (calendar year = fiscal year - 1 for NVDA-type calendars)
    if ys and not pfy and not (ys & wy):
        return False
    return True


def _windows(p, claim_nums, claim=""):
    """Sentences of the passage around the figures of the claim (premise for NLI); for claims
    without figures, the sentences sharing the most words with the claim."""
    sents = [x for x in re.split(r"(?<=[.;])\s+|•|\|{2,}", p["text"]) if x.strip()]
    hit = [i for i, s in enumerate(sents) if claim_nums and any(number_found(n, numbers(s, True)) for n in claim_nums)]
    if not hit:
        cw = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", claim)}
        ranked = sorted(range(len(sents)), key=lambda i: -len(cw & {w.lower() for w in re.findall(r"[A-Za-z]{4,}", sents[i])}))
        hit = ranked[:2] if not claim_nums else []
    if not hit:
        return [" ".join(sents[:3])]
    out = []
    for i in hit[:2]:
        out.append(" ".join(sents[max(0, i - 1):i + 2]))
    return out


class Verifier:
    def __init__(self, use_nli=True):
        self.nli = None
        if use_nli:
            from nli_contradiction import NLIModel
            self.nli = NLIModel()

    def check_claim(self, claim, passages):
        cn = [n for n in numbers(claim)]
        companies = _claim_companies(claim)
        people = _people(claim)
        cands = []
        for p in passages:
            full = f"{p['header']}: {p['text']}"
            ev = numbers(p["text"], evidence=True)
            found = [number_found(n, ev) for n in cn]
            ent_ok = (not companies or p["ticker"] in companies or
                      any(_company_named(t, p["text"]) for t in companies))
            ppl_ok = all(x.split()[-1].lower() in full.lower() for x in people)
            for w in _windows(p, cn, claim):
                cands.append({"p": p, "window": f"{p['header']}: {w}", "num_frac": np.mean(found) if cn else 1.0,
                              "ent_ok": ent_ok and ppl_ok, "per_ok": _period_ok(claim, p, w)})
        if not cands:
            return {"claim": claim, "label": "unsupported", "score": 0.0, "reason": "no evidence", "source": None}
        for c in cands:
            c["entail"], c["contra"] = (0.5, 0.0) if self.nli is None else (0.0, 0.0)
        if self.nli is not None:
            passing = [c for c in cands if c["ent_ok"] and c["per_ok"] and c["num_frac"] == 1]
            if not passing:
                passing = sorted(cands, key=lambda c: -(c["num_frac"] + c["ent_ok"] + c["per_ok"]))[:2]
            pr = self.nli.probs([c["window"] for c in passing], [claim] * len(passing))
            for c, (e, nu, co) in zip(passing, pr):
                c["entail"], c["contra"] = float(e), float(co)
        for c in cands:
            # NLI is trained on sentences (MNLI/FEVER/ANLI); on a flattened table row its contradiction
            # score is not meaningful, so for figures read from a table the numeric, entity and period
            # checks decide alone (decided on principle, see the README; the dev run showed the symptom)
            if cn and _is_table(c["p"]):
                c["contra"] = 0.0
            if cn:
                c["ok"] = c["num_frac"] == 1 and c["ent_ok"] and c["per_ok"] and c["contra"] < 0.5
                c["score"] = c["num_frac"] * c["ent_ok"] * c["per_ok"] * (1 - c["contra"])
            else:
                c["ok"] = c["ent_ok"] and c["per_ok"] and c["entail"] >= 0.5
                c["score"] = c["entail"] * c["ent_ok"] * c["per_ok"]
        best = max(cands, key=lambda c: (c["ok"], c["score"]))
        if best["ok"]:
            label, reason = "supported", f"supported by {best['p']['header']}"
        else:
            reasons = []
            if cn and best["num_frac"] < 1:
                reasons.append("figure not found in the evidence")
            if not best["ent_ok"]:
                reasons.append("company / person not in the supporting passage")
            if not best["per_ok"]:
                reasons.append("period does not match the passage")
            if best["contra"] >= 0.5:
                reasons.append(f"evidence contradicts it (NLI {best['contra']:.2f})")
            if not cn and best["entail"] < 0.5:
                reasons.append(f"not entailed by the evidence (NLI {best['entail']:.2f})")
            strong = max(cands, key=lambda c: c["contra"] * c["ent_ok"] * c["per_ok"])
            label = "contradicted" if strong["contra"] >= 0.8 and strong["ent_ok"] and strong["per_ok"] else "unsupported"
            reason = "; ".join(reasons) or "no passage supports all parts"
        return {"claim": claim, "label": label, "score": round(float(best["score"]), 4), "reason": reason,
                "source": best["p"]["header"] if best["ok"] else None,
                "chunk_id": best["p"]["chunk_id"] if best["ok"] else None}

    @staticmethod
    def coverage(question, answer):
        """Required information that the answer does not contain."""
        from retrieval import parse_query, classify_query, QUERY_METRICS
        p = parse_query(question)
        missing = []
        named = _claim_companies(answer)
        for t in p["companies"]:
            if t not in named:
                missing.append(("company", t))
        for y in p["years"]:
            if str(y) not in answer:
                missing.append(("year", y))
        for m in p["metrics"]:
            phrases = QUERY_METRICS.get(m, [m.replace("_", " ")])
            if not any(re.search(rf"\b{re.escape(ph)}\b", answer, re.I) for ph in phrases):
                missing.append(("measure", m))
        types = classify_query(p)
        if "comparison" in types and len(_claim_companies(answer)) < 2:
            missing.append(("comparison", "needs at least two companies"))
        if p.get("trend") and len(_periods(answer)[1]) < 2:
            missing.append(("trend", "needs at least two periods"))
        if not numbers(answer) and p["metrics"]:
            missing.append(("figure", "no figure given"))
        return missing

    def verify(self, question, answer, passages):
        claims = [self.check_claim(c, passages) for c in split_claims(answer)]
        missing = self.coverage(question, answer) if claims else [("answer", "generator found nothing")]
        score = min([c["score"] for c in claims], default=0.0)
        n_sup = sum(c["label"] == "supported" for c in claims)
        if claims and n_sup == len(claims) and not missing:
            decision = "answer"
        elif n_sup == 0:
            decision = "abstain_or_retrieve"
        else:
            decision = "retrieve_more"
        return {"claims": claims, "missing": missing, "score": score, "decision": decision}


# ---------------------------------------------------------------------------
# The self-evaluating loop
# ---------------------------------------------------------------------------
def expand_queries(question, missing, claims):
    from retrieval import parse_query
    p = parse_query(question)
    metric = METRIC_WORDS.get(p["metrics"][0], p["metrics"][0].replace("_", " ")) if p["metrics"] else ""
    subs = []
    for kind, v in missing:
        if kind == "company":
            subs.append(f"{NAMES.get(v, v)} {metric} {' '.join(map(str, p['years']))}".strip())
        if kind == "year":
            for t in p["companies"]:
                subs.append(f"{NAMES.get(t, t)} {metric} fiscal {v}")
    if any(c["label"] != "supported" for c in claims) or not subs:
        subs.append(question + " " + " ".join(str(y) for y in p["years"]))
    return list(dict.fromkeys(subs))[:3]


class SelfEvaluatingQA:
    def __init__(self, searcher=None, generator=None, verifier=None, max_retries=1):
        from retrieval import HybridSearcher
        self.s = searcher or HybridSearcher()
        self.g = generator or Generator()
        self.v = verifier or Verifier()
        self.max_retries = max_retries

    def ask(self, question):
        t0 = time.time()
        passages = retrieve(self.s, question)
        history = []
        for attempt in range(self.max_retries + 1):
            ans = self.g.answer(question, passages)
            ver = self.v.verify(question, ans, passages)
            history.append({"attempt": attempt, "answer": ans, "verification": ver,
                            "passages": [p["header"] for p in passages]})
            if ver["decision"] == "answer" or attempt == self.max_retries:
                break
            # additional retrieval targeted at what is missing / unsupported
            have = {p["chunk_id"] for p in passages}
            extra = []
            for q in expand_queries(question, ver["missing"], ver["claims"]):
                extra += retrieve(self.s, q, k=3, exclude=have | {e["chunk_id"] for e in extra})
            supported_ids = {c.get("chunk_id") for c in ver["claims"] if c["label"] == "supported"}
            keep = [p for p in passages if p["chunk_id"] in supported_ids]
            passages = (keep + extra + [p for p in passages if p not in keep])[:K_PASSAGES + 2]
        final = history[-1]
        ver = final["verification"]
        sup = [c for c in ver["claims"] if c["label"] == "supported"]
        if ver["decision"] == "answer":
            status, text = "ANSWER", final["answer"]
        elif sup:
            status = "PARTIAL ANSWER"
            text = " ".join(c["claim"] for c in sup)
        else:
            status, text = "ABSTAIN", "I cannot answer this reliably from the documents."
        return {"question": question, "status": status, "final_answer": text, "raw_answer": final["answer"],
                "first_answer": history[0]["answer"], "verifier_score": ver["score"],
                "first_score": history[0]["verification"]["score"], "missing": ver["missing"],
                "claims": ver["claims"], "attempts": len(history), "history": history,
                "passages": final["passages"], "seconds": round(time.time() - t0, 1)}


def show(r):
    print(f"\nQ: {r['question']}")
    for h in r["history"]:
        print(f"\n-- attempt {h['attempt'] + 1}: evidence {h['passages']}")
        print(f"   generated: {h['answer']}")
        for c in h["verification"]["claims"]:
            print(f"   [{c['label'].upper()}] {c['claim']}  ({c['reason']})")
        print(f"   missing: {h['verification']['missing'] or 'nothing'}   -> {h['verification']['decision']}")
    print(f"\n{r['status']}: {r['final_answer']}   ({r['seconds']} s)")


# ---------------------------------------------------------------------------
# Evaluation 1: the verifier on controlled claims with known labels
# ---------------------------------------------------------------------------
def _period_words(period):
    m = re.match(r"FY(\d{4})Q(\d)", period)
    if m:
        return f"the {['first', 'second', 'third', 'fourth'][int(m.group(2)) - 1]} quarter of fiscal {m.group(1)}"
    return f"fiscal {period[2:]}"


def _money(v):
    return f"${abs(v) / 1e9:.2f} billion" if abs(v) >= 1e9 else f"${abs(v) / 1e6:,.0f} million"


def _claim_text(ticker, metric, period, value):
    word = METRIC_WORDS[metric]
    if metric != "revenue" and value < 0:
        word = word.replace("income", "loss")
    return f"{NAMES[ticker]}'s {word} for {_period_words(period)} was {_money(value)}."


def build_claim_set(n_facts=40, seed=2026, exclude=()):
    """XBRL facts whose value a passage states -> 1 correct and 4 wrong claims each.
    exclude: (ticker, metric, period) facts seen while developing the verifier (dev_facts.json)."""
    from retrieval import HybridSearcher
    from eval_queries import _num_patterns
    rng = random.Random(seed)
    s = HybridSearcher(load_dense=False)
    con = sqlite3.connect(DB_PATH)
    facts = pd.read_sql("SELECT ticker, metric, fiscal_year, fiscal_quarter, value, unit FROM financial_facts "
                        "WHERE metric IN ('revenue','net_income','operating_income') AND period_type IN ('quarter','annual') "
                        "AND fiscal_year BETWEEN 2021 AND 2024 AND (is_derived = 0 OR is_derived IS NULL)", con)
    facts["period"] = [f"FY{int(y)}" + (f"Q{int(q)}" if pd.notna(q) else "") for y, q in zip(facts.fiscal_year, facts.fiscal_quarter)]
    corpus = s.corpus[~s.corpus.low_info]
    idx = list(facts.index)
    rng.shuffle(idx)
    rows, used = [], set()
    for i in idx:
        f = facts.loc[i]
        if (f.ticker, f.metric, f.period) in exclude:
            continue
        if len(rows) >= n_facts * 5 or (f.ticker, f.metric) in used and rng.random() < 0.7:
            continue
        pats = _num_patterns(f.value, f.unit)
        want = f.period.replace("Q", " Q")
        sub = corpus[(corpus.ticker == f.ticker) & (corpus.period == want)]
        gold = next((r for r in sub.itertuples() if any(re.search(p, r.text, re.I) for p in pats)), None)
        if gold is None:
            continue
        claim = _claim_text(f.ticker, f.metric, f.period, f.value)
        gp = passage(gold, claim + " " + METRIC_WORDS[f.metric])
        if not any(re.search(p, gp["text"], re.I) for p in pats):
            continue
        q = f"{NAMES[f.ticker]} {METRIC_WORDS[f.metric]} {_period_words(f.period)}"
        distract = [passage(r, q) for r in s.search(q, k=8, method="bm25")["results"].itertuples()
                    if r.chunk_id != gold.chunk_id and not any(re.search(p, r.text, re.I) for p in pats)][:3]
        other_p = facts[(facts.ticker == f.ticker) & (facts.metric == f.metric) & (facts.period != f.period)
                        & (facts.period.str.len() == len(f.period))]
        other_t = [t for t in NAMES if t != f.ticker]
        wrong_v = f.value * (1 + rng.choice([-1, 1]) * rng.uniform(0.15, 0.4))
        alt_period = other_p.sample(1, random_state=seed).period.iloc[0] if len(other_p) else None
        ev = [gp] + distract
        rng.shuffle(ev)
        base = {"ticker": f.ticker, "metric": f.metric, "period": f.period, "gold_chunk": gold.chunk_id}
        rows.append({**base, "kind": "correct", "claim": claim, "gold": "supported", "evidence": ev})
        rows.append({**base, "kind": "wrong_number", "claim": _claim_text(f.ticker, f.metric, f.period, wrong_v),
                     "gold": "unsupported", "evidence": ev})
        if alt_period:
            rows.append({**base, "kind": "wrong_period", "claim": _claim_text(f.ticker, f.metric, alt_period, f.value),
                         "gold": "unsupported", "evidence": ev})
        rows.append({**base, "kind": "wrong_company", "claim": _claim_text(rng.choice(other_t), f.metric, f.period, f.value),
                     "gold": "unsupported", "evidence": ev})
        rows.append({**base, "kind": "evidence_removed", "claim": claim, "gold": "unsupported", "evidence": distract})
        used.add((f.ticker, f.metric))
    return rows


def _lexical(claim, passages):
    stop = {"the", "of", "for", "was", "a", "in", "and", "to", "s"}
    c = {w for w in re.findall(r"[a-z0-9.,$]+", claim.lower()) if w not in stop}
    return max(len(c & set(re.findall(r"[a-z0-9.,$]+", (p["header"] + " " + p["text"]).lower()))) / max(1, len(c))
               for p in passages) if passages else 0.0


def _auroc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def _prf(gold_unsup, pred_unsup):
    tp = sum(g and p for g, p in zip(gold_unsup, pred_unsup))
    fp = sum((not g) and p for g, p in zip(gold_unsup, pred_unsup))
    fn = sum(g and not p for g, p in zip(gold_unsup, pred_unsup))
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": round(np.mean([g == p for g, p in zip(gold_unsup, pred_unsup)]), 4),
            "precision_unsupported": round(pr, 4), "recall_unsupported": round(rc, 4),
            "f1_unsupported": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0}


def evaluate_claims(n_facts=40, llm_judge=True, seed=2026):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = OUT_DIR / "dev_facts.json"
    exclude = {tuple(f) for f in json.loads(dev.read_text())["facts"]} if dev.exists() else set()
    rows = build_claim_set(n_facts, seed=seed, exclude=exclude)
    assert not {(r['ticker'], r['metric'], r['period']) for r in rows} & exclude
    print(f"{len(rows)} claims from {len({(r['ticker'], r['metric'], r['period']) for r in rows})} facts")
    ver = Verifier()
    ver_nonli = Verifier(use_nli=False)
    gen = Generator() if llm_judge else None
    out = []
    t0 = time.time()
    for k, r in enumerate(rows, 1):
        a = ver.check_claim(r["claim"], r["evidence"])
        b = ver_nonli.check_claim(r["claim"], r["evidence"])
        nli_only = 0.0
        if r["evidence"]:
            pr = ver.nli.probs([f"{p['header']}: {p['text']}" for p in r["evidence"]], [r["claim"]] * len(r["evidence"]))
            nli_only = float(pr[:, 0].max())
        rec = {k2: v for k2, v in r.items() if k2 != "evidence"}
        rec.update({"verifier": a["label"], "verifier_score": a["score"], "verifier_reason": a["reason"],
                    "no_nli": b["label"], "no_nli_score": b["score"], "nli_only_entail": round(nli_only, 4),
                    "lexical_overlap": round(_lexical(r["claim"], r["evidence"]), 4)})
        if gen:
            rec["llm_judge_p_yes"] = round(gen.judge_claim(r["claim"], r["evidence"]), 4)
        out.append(rec)
        print(f"  {k}/{len(rows)} {r['kind']:16s} gold={r['gold']:11s} verifier={a['label']:12s} "
              f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(OUT_DIR / "claims_predictions.csv", index=False, encoding="utf-8-sig")
    g = (df.gold == "unsupported").tolist()
    # thresholds for the baselines are chosen on the data itself (best case for the baselines)
    def best_thr(score):
        cands = sorted(set(np.round(score, 3)))
        return max(cands, key=lambda t: np.mean([(s < t) == gg for s, gg in zip(score, g)])) if cands else 0.5
    res = {"n_claims": len(df), "seed": seed, "dev_facts_excluded": len(exclude), "by_kind": df.kind.value_counts().to_dict(), "methods": {}}
    res["methods"]["verifier (numbers+entities+period+NLI)"] = {
        **_prf(g, (df.verifier != "supported").tolist()), "auroc": _auroc(g, -df.verifier_score)}
    res["methods"]["ablation: verifier without NLI"] = {
        **_prf(g, (df.no_nli != "supported").tolist()), "auroc": _auroc(g, -df.no_nli_score)}
    for name, col in [("baseline: NLI only (max entailment)", "nli_only_entail"),
                      ("baseline: lexical overlap", "lexical_overlap")] + (
            [("baseline: LLM judge (Qwen yes/no)", "llm_judge_p_yes")] if gen else []):
        thr = best_thr(df[col].values)
        res["methods"][name] = {**_prf(g, (df[col] < thr).tolist()), "auroc": _auroc(g, -df[col]),
                                "threshold_tuned_on_test": float(thr)}
    det = df.assign(caught=df.verifier != "supported").groupby("kind").caught.mean().round(3).to_dict()
    res["verifier_flag_rate_by_kind"] = det
    if gen:
        res["llm_judge_flag_rate_by_kind_at_0.5"] = df.assign(c=df.llm_judge_p_yes < 0.5).groupby("kind").c.mean().round(3).to_dict()
    (OUT_DIR / "claims_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return df, res


# ---------------------------------------------------------------------------
# Evaluation 2: the missing-information check on answers with a known gap
# ---------------------------------------------------------------------------
Q_SINGLE = ["What was {C}'s {m} in fiscal {Y}?", "How much {m} did {C} report for fiscal {Y}?", "{C} {m} fiscal {Y}"]
A_SINGLE = ["{C}'s {m} for fiscal {Y} was {V}.", "In fiscal {Y}, {C} reported {m} of {V}.",
            "{C} posted {V} in {m} for its fiscal {Y}."]


SYNONYMS = {"revenue": ["sales", "net sales", "top line"], "net_income": ["net earnings", "profit", "bottom line"],
            "operating_income": ["operating profit", "income from operations"]}
SYNONYMS_LOSS = {"net_income": ["net loss"], "operating_income": ["operating loss"]}
A_PARA = ["{T} {s} for FY{Y} came to {V}.", "{C}'s {s} in FY{YY} was {V}.", "For the fiscal year {Y}, {C} had {s} of {V}.",
          "{C} ({T}) recorded {V} of {s} in fiscal year {Y}."]


def _mword(metric, value):
    w = METRIC_WORDS[metric]
    return w.replace("income", "loss") if metric != "revenue" and value < 0 else w


def build_coverage_set(n_single=24, n_pairs=12, seed=2026):
    """Question + answer pairs built from XBRL annual facts. The complete answer has everything the
    question asks for; each degraded answer has one known part removed, so the gold label (and what is
    missing) is known by construction. No generator, no retrieval: only the missing-information check."""
    rng = random.Random(seed)
    con = sqlite3.connect(DB_PATH)
    f = pd.read_sql("SELECT ticker, metric, fiscal_year, value FROM financial_facts WHERE period_type='annual' "
                    "AND fiscal_quarter IS NULL AND metric IN ('revenue','net_income','operating_income') "
                    "AND fiscal_year BETWEEN 2021 AND 2024 AND (is_derived = 0 OR is_derived IS NULL)", con)
    f = f[f.ticker.isin(list(NAMES))].drop_duplicates(["ticker", "metric", "fiscal_year"])
    val = {(r.ticker, r.metric, int(r.fiscal_year)): r.value for r in f.itertuples()}
    keys = sorted(val)
    rng.shuffle(keys)
    rows = []

    def add(kind, q, a, gold_missing, structure):
        rows.append({"structure": structure, "kind": kind, "question": q, "answer": a,
                     "gold_incomplete": int(bool(gold_missing)), "gold_missing": gold_missing})

    for t, m, y in keys[:n_single]:
        v = val[(t, m, y)]
        C, mw, V = NAMES[t], _mword(m, v), _money(v)
        q = rng.choice(Q_SINGLE).format(C=C, m=METRIC_WORDS[m], Y=y)
        add("complete", q, rng.choice(A_SINGLE).format(C=C, m=mw, Y=y, V=V), "", "single")
        # complete answers worded differently from the question: they must NOT be flagged
        syn = rng.choice(SYNONYMS[m] if v >= 0 or m == "revenue" else SYNONYMS_LOSS[m])
        add("complete_paraphrase", q, rng.choice(A_PARA).format(C=C, T=t, s=syn, Y=y, YY=str(y)[2:], V=V), "", "single")
        add("no_company", q, f"In fiscal {y}, the company reported {mw} of {V}.", "company", "single")
        add("no_year", q, f"{C} reported {mw} of {V}.", "year", "single")
        add("no_figure", q, f"{C} reported its {mw} for fiscal {y} in its annual report.", "figure", "single")
        add("no_measure", q, f"{C} reported {V} for fiscal {y}.", "measure", "single")
    by_my = {}
    for (t, m, y) in keys:
        by_my.setdefault((m, y), []).append(t)
    pairs = [(m, y, ts) for (m, y), ts in sorted(by_my.items()) if len(ts) >= 2]
    for _ in range(n_pairs):
        m, y, ts = rng.choice(pairs)
        a, b = rng.sample(ts, 2)
        va, vb = val[(a, m, y)], val[(b, m, y)]
        q = f"Which had higher {METRIC_WORDS[m]} in fiscal {y}, {NAMES[a]} or {NAMES[b]}?"
        hi = NAMES[a] if va > vb else NAMES[b]
        add("complete", q, f"In fiscal {y}, {NAMES[a]}'s {_mword(m, va)} was {_money(va)} and {NAMES[b]}'s "
            f"{_mword(m, vb)} was {_money(vb)}, so {hi} was higher.", "", "comparison")
        add("one_company", q, f"In fiscal {y}, {NAMES[a]}'s {_mword(m, va)} was {_money(va)}.", "company", "comparison")
    trends = [(t, m) for (t, m) in {(k[0], k[1]) for k in keys}
              if sum((t, m, y) in val for y in range(2021, 2025)) >= 2]
    trends.sort()
    for _ in range(n_pairs):
        t, m = rng.choice(trends)
        ys = sorted(rng.sample([y for y in range(2021, 2025) if (t, m, y) in val], 2))
        v1, v2 = val[(t, m, ys[0])], val[(t, m, ys[1])]
        q = f"How did {NAMES[t]}'s {METRIC_WORDS[m]} change from fiscal {ys[0]} to fiscal {ys[1]}?"
        add("complete", q, f"{NAMES[t]}'s {_mword(m, v1)} went from {_money(v1)} in fiscal {ys[0]} to "
            f"{_money(v2)} in fiscal {ys[1]}.", "", "trend")
        add("one_period", q, f"{NAMES[t]}'s {_mword(m, v2)} was {_money(v2)} in fiscal {ys[1]}.", "year", "trend")
    return rows


# which reported gap counts as naming the removed part
GAP_MATCH = {"company": {"company", "comparison"}, "year": {"year", "trend"}, "figure": {"figure"},
             "measure": {"measure"}}


def _overlap(question, answer):
    stop = {"what", "which", "how", "much", "did", "does", "the", "was", "were", "for", "from", "change",
            "higher", "report", "fiscal", "its", "and", "with", "that"}
    q = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2 and w not in stop}
    return len(q & set(re.findall(r"[a-z0-9]+", answer.lower()))) / max(1, len(q))


def evaluate_coverage(llm_judge=True, seed=2026):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_coverage_set(seed=seed)
    gen = Generator() if llm_judge else None
    out = []
    for r in rows:
        miss = Verifier.coverage(r["question"], r["answer"])
        kinds = {k for k, _ in miss}
        rec = {**r, "pred_missing": json.dumps([list(map(str, x)) for x in miss]),
               "pred_incomplete": int(bool(miss)),
               "gap_named": int(bool(r["gold_missing"]) and bool(kinds & GAP_MATCH[r["gold_missing"]])),
               "lexical_overlap": round(_overlap(r["question"], r["answer"]), 4)}
        if gen:
            rec["llm_complete_p_yes"] = round(gen.p_yes(
                f"Question: {r['question']}\nAnswer: {r['answer']}\n\nDoes the answer give all the information the "
                f"question asks for (every company, period and figure)? Reply yes or no."), 4)
        out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(OUT_DIR / "coverage_predictions.csv", index=False, encoding="utf-8-sig")
    g = df.gold_incomplete.astype(bool).tolist()
    ren = lambda d: {k.replace("_unsupported", "_incomplete"): v for k, v in d.items()}
    res = {"n_items": len(df), "seed": seed, "by_kind": df.kind.value_counts().to_dict(), "methods": {}}
    res["methods"]["missing-information check (rules from the parsed question)"] = {
        **ren(_prf(g, df.pred_incomplete.astype(bool).tolist())),
        "removed_part_named_correctly": round(float(df[df.gold_incomplete == 1].gap_named.mean()), 4)}
    for name, col in [("baseline: question-word overlap", "lexical_overlap")] + (
            [("baseline: LLM asked 'is the answer complete?' (Qwen)", "llm_complete_p_yes")] if gen else []):
        sc = df[col].values
        thr = max(sorted(set(np.round(sc, 3))), key=lambda t: np.mean([(x < t) == gg for x, gg in zip(sc, g)]))
        res["methods"][name] = {**ren(_prf(g, (sc < thr).tolist())), "auroc": _auroc(g, -sc),
                                "threshold_tuned_on_test": float(thr)}
        if col == "llm_complete_p_yes":
            res["methods"][name]["at_0.5"] = ren(_prf(g, (sc < 0.5).tolist()))
    res["flag_rate_by_kind"] = df.groupby("kind").pred_incomplete.mean().round(3).to_dict()
    if gen:
        res["llm_flag_rate_by_kind_at_0.5"] = df.assign(c=df.llm_complete_p_yes < 0.5).groupby("kind").c.mean().round(3).to_dict()
    (OUT_DIR / "coverage_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return df, res


# ---------------------------------------------------------------------------
# Evaluation 3: end to end - answer / retrieve more / abstain on the evaluation queries
# plus questions the corpus cannot answer (where abstaining is the right decision)
# ---------------------------------------------------------------------------
UNANSWERABLE = [   # companies without filings in the corpus, periods outside it, false premises
    ("U01", "What was TSMC's revenue in fiscal 2023?"),
    ("U02", "What was Samsung's operating income in the second quarter of 2023?"),
    ("U03", "What was Apple's net income in fiscal 2023?"),
    ("U04", "What was Microsoft's revenue in fiscal 2024?"),
    ("U05", "What was Huawei's net income in 2022?"),
    ("U06", "What was NVIDIA's revenue in fiscal 2016?"),
    ("U07", "What was Broadcom's revenue in fiscal 2015?"),
    ("U08", "What was Intel's revenue in the third quarter of 2026?"),
    ("U09", "What was AMD's net income in fiscal 2027?"),
    ("U10", "What was Texas Instruments' revenue in the first quarter of 2027?"),
    ("U11", "How much did Intel pay to acquire NVIDIA?"),
    ("U12", "When did AMD complete its acquisition of Intel?"),
]
# ---------------------------------------------------------------------------
def _correct(qid, spec, qtype, answer):
    """Is the answer right? (reference answer strings from eval_queries; never shown to the verifier)"""
    from eval_queries import criteria_for
    crit = criteria_for(qid, spec, qtype)
    if not crit:
        return None
    best = 0
    for c in crit:
        hits = sum(bool(re.search(g, answer, re.I)) for g in c["any"])
        if hits >= c["need"]:
            best = max(best, 1)
    return best


def _selective(df, answered):
    """counts of the four outcomes of a decide-to-answer rule over answerable + unanswerable questions"""
    ans, una = df.answerable == 1, df.answerable == 0
    a = np.asarray(answered, bool)
    ok = df.first_correct.fillna(0).astype(int).values == 1
    n_ans = int((a & ans).sum())
    return {"answered_answerable": n_ans,
            "accuracy_of_answers_given (answerable)": round(float(ok[a & ans].mean()), 4) if n_ans else None,
            "coverage (answerable answered)": round(float(a[ans].mean()), 4),
            "abstained_on_unanswerable": round(float((~a)[una].mean()), 4) if una.any() else None,
            "hallucinated_on_unanswerable": int((a & una).sum())}


def evaluate_endtoend(limit=None):
    from eval_queries import QUERIES
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    qa = SelfEvaluatingQA()
    rows = []
    qs = [q for q in QUERIES if q[2] != "semantic"]                  # semantic queries have no answer string
    if limit:                                                         # every n-th query: keeps all query types
        qs = qs[::max(1, len(qs) // limit)][:limit]
    qs = qs + [(qid, q, "unanswerable", None, "") for qid, q in UNANSWERABLE]
    print(f"{len(qs)} questions ({len(UNANSWERABLE)} unanswerable)", flush=True)
    partial = OUT_DIR / "endtoend_partial.csv"          # saved after every question; a rerun resumes from it
    if partial.exists():
        rows = pd.read_csv(partial).to_dict("records")
        print(f"resuming: {len(rows)} questions already done", flush=True)
    done = {r["query_id"] for r in rows}
    for qid, q, qtype, intent, spec in qs:
        if qid in done:
            continue
        r = qa.ask(q)
        answerable = int(qtype != "unanswerable")
        first_ok = _correct(qid, spec, qtype, r["first_answer"]) if answerable else None
        final_ok = _correct(qid, spec, qtype, r["final_answer"]) if answerable and r["status"] != "ABSTAIN" else None
        p0 = retrieve(qa.s, q)
        sc = qa.g.self_check(q, p0, r["first_answer"])
        rows.append({"query_id": qid, "type": qtype, "answerable": answerable, "question": q,
                     "first_answer": r["first_answer"],
                     "generator_said_not_found": int(not split_claims(r["first_answer"])),
                     "first_correct": first_ok, "first_verifier_score": r["first_score"],
                     "first_decision": r["history"][0]["verification"]["decision"],
                     "llm_self_check_p_yes": round(sc, 4), "status": r["status"], "final_answer": r["final_answer"],
                     "final_correct": final_ok, "attempts": r["attempts"], "verifier_score": r["verifier_score"],
                     "missing": json.dumps(r["missing"]), "claims": json.dumps(r["claims"]), "seconds": r["seconds"]})
        print(f"{qid} {r['status']:15s} first_ok={first_ok} final_ok={final_ok} score={r['first_score']:.2f} "
              f"selfcheck={sc:.2f}  {r['seconds']}s", flush=True)
        pd.DataFrame(rows).to_csv(partial, index=False, encoding="utf-8-sig")
    df = pd.DataFrame(rows)
    df = df.set_index("query_id").loc[[q[0] for q in qs]].reset_index()   # original order
    df.to_csv(OUT_DIR / "endtoend_predictions.csv", index=False, encoding="utf-8-sig")
    A = df[(df.answerable == 1) & df.first_correct.notna()]
    wrong = (A.first_correct == 0).astype(int)
    answered = df[(df.status != "ABSTAIN") & (df.answerable == 1)]
    sys_ans = (df.status != "ABSTAIN").values
    not_found = df.generator_said_not_found.values == 1
    # self-check at the same number of answered questions as the verifier (fair comparison of rankings)
    k = int(sys_ans.sum())
    order = np.argsort(-df.llm_self_check_p_yes.values, kind="stable")
    sc_same_cov = np.zeros(len(df), bool)
    sc_same_cov[order[:k]] = True
    res = {"n_questions": len(df), "n_answerable": int(df.answerable.sum()),
           "n_unanswerable": int((df.answerable == 0).sum()),
           "n_answerable_with_reference": len(A),
           "accuracy_without_verification": round(float(A.first_correct.mean()), 4),
           "status_counts": df.status.value_counts().to_dict(),
           "status_counts_unanswerable": df[df.answerable == 0].status.value_counts().to_dict(),
           "selective_accuracy_with_verification": round(float(answered.final_correct.fillna(0).mean()), 4) if len(answered) else None,
           "wrong_answers_avoided": int(((df.first_correct == 0) & (df.status == "ABSTAIN")).sum()),
           "correct_answers_lost": int(((df.first_correct == 1) & (df.status == "ABSTAIN")).sum()),
           "retrieve_more_triggered": int((df.attempts > 1).sum()),
           "fixed_by_retrieval": int(((df.first_correct == 0) & (df.final_correct == 1)).sum()),
           "broken_by_retrieval": int(((df.first_correct == 1) & (df.final_correct == 0)).sum()),
           "auroc_detect_wrong_first_answer": {
               "verifier_score": _auroc(wrong, -A.first_verifier_score),
               "llm_self_check": _auroc(wrong, -A.llm_self_check_p_yes)},
           "decision_rules (first answers)": {
               "no verification (answer unless the generator says not found)": _selective(df, ~not_found),
               "LLM self-check (answer if P(yes) >= 0.5)": _selective(df, (df.llm_self_check_p_yes.values >= 0.5) & ~not_found),
               "LLM self-check, same number answered as the verifier": _selective(df, sc_same_cov & ~not_found),
               "verifier, first attempt accepted (decision = answer)": _selective(df, df.first_decision.values == "answer"),
               "full loop (verifier + retrieve more + abstain)": {
                   **_selective(df.assign(first_correct=df.final_correct), sys_ans)}}}
    (OUT_DIR / "endtoend_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return df, res


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "ask"
    if cmd == "ask":
        show(SelfEvaluatingQA().ask(" ".join(sys.argv[2:])))
    elif cmd == "claims":                       # claims [--no-llm] [n_facts]
        a = [x for x in sys.argv[2:] if x != "--no-llm"]
        evaluate_claims(n_facts=int(a[0]) if a else 40, llm_judge="--no-llm" not in sys.argv)
    elif cmd == "coverage":                     # coverage [--no-llm]
        evaluate_coverage(llm_judge="--no-llm" not in sys.argv)
    elif cmd == "endtoend":                     # endtoend [n_questions]
        evaluate_endtoend(limit=int(sys.argv[2]) if len(sys.argv) > 2 else None)
