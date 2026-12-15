"""
Adaptive retrieval for FinDoc AI  (requirement B).

Three retrievers over the registry's chunks, plus a router that chooses / fuses them:

1. BM25Index        lexical, written FROM SCRATCH (inverted index + numpy scoring).
                    Good for exact terminology: "CHIPS Act", "Gaudi 3", "IDM 2.0", figures.
2. DenseIndex       semantic, sentence-transformers bi-encoder (all-MiniLM-L6-v2, 384-d),
                    exact cosine search. Good for paraphrases ("why did profit fall?").
3. StructuredRetriever
                    entity / time / relation lookup: parses company, metric, fiscal period
                    and relation type from the query and looks them up in
                      - financial_facts (XBRL)      -> exact numbers with source
                      - relations                   -> acquisitions, roles, partners ...
                      - entities                    -> chunks that mention the same company,
                                                       metric and period
4. QueryRouter      rule-based query analysis -> query types (exact, semantic, temporal,
                    numeric, relationship) -> per-retriever weights -> weighted reciprocal
                    rank fusion (RRF). A retriever with weight 0 is not run (selection);
                    otherwise lists are combined (fusion).

------------------------------------------------------------------------------------------
BM25 (Robertson & Zaragoza 2009)
    score(D, Q) = sum_{q in Q} IDF(q) * f(q,D) * (k1 + 1) / ( f(q,D) + k1 * (1 - b + b * |D| / avgdl) )
    IDF(q)      = ln( 1 + (N - n(q) + 0.5) / (n(q) + 0.5) )            ("lucene" variant, always > 0)
  f(q,D)  term frequency of q in chunk D        |D|    chunk length in tokens
  N       number of chunks                       n(q)   chunks containing q
  avgdl   mean chunk length                      k1=1.5 term-frequency saturation, b=0.75 length normalisation
  - IDF: a term that occurs in few chunks is more informative (probabilistic relevance model).
  - tf saturation: the 10th "revenue" in a chunk adds far less than the 1st (asymptote k1+1).
  - length normalisation: long chunks contain more terms by chance; b interpolates between
    no normalisation (b=0) and full normalisation (b=1).
  The "okapi" IDF variant ln((N-n+0.5)/(n+0.5)) is also implemented so the implementation can
  be checked against the rank_bm25 library (see verify_bm25()).

Weighted reciprocal rank fusion (Cormack et al. 2009)
    RRF(d) = sum_r  w_r / (k + rank_r(d)),   k = 60
  Uses only ranks, so BM25 scores (unbounded) and cosine similarities (-1..1) need no
  calibration. k dampens the advantage of the very first ranks.
------------------------------------------------------------------------------------------
Text representation decisions
  * Unit of retrieval = registry chunk (300 words, 50 overlap, text and table chunks).
    Near-duplicate copies (is_canonical = 0) are not indexed: they would fill the top-k with
    the same text; the canonical chunk's cluster_docs lists the other documents.
  * Every chunk is indexed with a short header "NVIDIA (NVDA) earnings release FY2024 Q3 -
    <title / 10-K section>", because chunk text often says "we" / "the quarter" without naming
    the company or period, which both BM25 and the embedding need to match such queries.
  * MiniLM reads at most 256 word pieces (~180 words), so a 300-word chunk is embedded as
    overlapping windows and the chunk scores the max over its windows (no truncated tail).
"""

import hashlib
import json
import math
import pickle
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
DB_PATH = ROOT / "data" / "registry" / "findoc_registry.db"
INDEX_DIR = ROOT / "data" / "index"
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60

from entity_relation_extraction import COMPANIES, OUR_TICKERS, find_periods  # noqa: E402

DOC_TYPE_NAMES = {"10-K": "annual report 10-K", "earnings_release": "earnings release",
                  "cfo_commentary": "CFO commentary", "earnings_presentation": "earnings presentation",
                  "guidance_update": "guidance update", "other": "press release"}


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------
def load_corpus(db_path=DB_PATH):
    """All indexable chunks with metadata and the header used for indexing."""
    con = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        SELECT c.chunk_id, c.doc_id, c.chunk_kind, c.chunk_index, c.text, c.cluster_docs,
               d.ticker, d.company_name, d.doc_type, d.title, d.fiscal_year, d.fiscal_quarter,
               d.filing_date, d.source_url, d.is_preliminary, s.heading AS section
        FROM chunks c JOIN documents d USING(doc_id) LEFT JOIN sections s USING(section_id)
        WHERE d.status = 'active' AND COALESCE(c.is_canonical, 1) = 1
        ORDER BY c.doc_id, c.chunk_kind, c.chunk_index""", con)
    con.close()
    df["period"] = [_period_label(y, q) for y, q in zip(df.fiscal_year, df.fiscal_quarter)]
    # low-information chunks (contact blocks, signature lines, page furniture): kept in the
    # registry but never returned - their company e-mail addresses ("micron.com") otherwise
    # match company-name queries
    n_words = df.text.str.split().str.len()
    alpha = df.text.str.count(r"[A-Za-z]{3,}")
    contact = df.text.str.contains(r"@\w+\.com|Investor Relations|Media Relations|Media Contact", regex=True)
    df["low_info"] = (n_words < 25) | (contact & (n_words < 120)) | (alpha < 0.3 * n_words)
    names = {t: a[0] for t, a in COMPANIES.items()}
    df["header"] = [f"{names.get(t, c)} ({t}) {DOC_TYPE_NAMES.get(dt, dt)} {p} - {sec or title or ''}"
                    for t, c, dt, p, sec, title in zip(df.ticker, df.company_name, df.doc_type, df.period,
                                                       df.section, df.title)]
    return df.reset_index(drop=True)


def _period_label(y, q):
    if pd.isna(y):
        return ""
    return f"FY{int(y)}" + (f" Q{int(q)}" if pd.notna(q) else "")


def corpus_signature(ids):
    return hashlib.sha1("\n".join(ids).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 1. BM25 from scratch
# ---------------------------------------------------------------------------
STOPWORDS = set("""a an and are as at be been but by for from has have he her his i if in into is it its
of on or our she so such than that the their them then there these they this to was we were which while
who will with would you your us not no do does did can could should may might shall about over under
also any all more most other some each per what how why when where""".split())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-&/][a-z0-9]+)*")


def stem(tok):
    """Very light suffix stripping (plural forms only): 'revenues' -> 'revenue'.
    A full Porter stemmer would also merge 'operating' / 'operations', which hurts exact
    financial terminology, so only plurals are conflated."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text):
    out = []
    for tok in TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        out.append(stem(tok))
        if any(c in tok for c in ".-&/") and not re.fullmatch(r"[\d.,]+", tok):
            out.extend(stem(p) for p in re.split(r"[.\-&/]", tok) if p and p not in STOPWORDS)   # non-gaap -> non, gaap
    return out


class BM25Index:
    def __init__(self, k1=1.5, b=0.75, idf_variant="lucene"):
        self.k1, self.b, self.idf_variant = k1, b, idf_variant

    def fit(self, docs_tokens):
        self.N = len(docs_tokens)
        self.doc_len = np.array([len(t) for t in docs_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean())
        postings = defaultdict(lambda: ([], []))
        for i, toks in enumerate(docs_tokens):
            for term, tf in Counter(toks).items():
                postings[term][0].append(i)
                postings[term][1].append(tf)
        # inverted index: term -> (chunk positions, term frequencies) as numpy arrays
        self.postings = {t: (np.array(ix, dtype=np.int32), np.array(tf, dtype=np.float32))
                         for t, (ix, tf) in postings.items()}
        self.df = {t: len(p[0]) for t, p in self.postings.items()}
        self.idf = {t: self._idf(n) for t, n in self.df.items()}
        if self.idf_variant == "okapi":                     # rank_bm25 behaviour for negative IDF
            avg = sum(self.idf.values()) / len(self.idf)
            self.idf = {t: (v if v >= 0 else 0.25 * avg) for t, v in self.idf.items()}
        self.norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)   # per-chunk constant
        return self

    def _idf(self, n):
        if self.idf_variant == "okapi":
            return math.log((self.N - n + 0.5) / (n + 0.5))
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def scores(self, query_tokens):
        s = np.zeros(self.N, dtype=np.float32)
        for term in query_tokens:                           # repeated query terms count repeatedly
            if term not in self.postings:
                continue
            ix, tf = self.postings[term]
            s[ix] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[ix])
        return s

    def search(self, query, k=10, mask=None):
        s = self.scores(tokenize(query))
        if mask is not None:
            s = np.where(mask, s, 0)
        return _top_k(s, k)


def _top_k(scores, k):
    k = min(k, int((scores > 0).sum()))
    if k <= 0:
        return [], []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist(), scores[idx].tolist()


# ---------------------------------------------------------------------------
# 2. Dense retrieval
# ---------------------------------------------------------------------------
class DenseIndex:
    """Bi-encoder embeddings, exact (brute-force) cosine search.
    Chunks longer than the model window are split into windows; chunk score = max window score."""

    def __init__(self, model_name=DENSE_MODEL, window_words=170, stride_words=130):
        self.model_name, self.window, self.stride = model_name, window_words, stride_words
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def windows(self, header, text):
        words = text.split()
        starts = list(range(0, max(len(words) - self.window, 0) + 1, self.stride)) or [0]
        if starts[-1] + self.window < len(words):
            starts.append(len(words) - self.window)
        return [header + "\n" + " ".join(words[s:s + self.window]) for s in starts]

    def path(self):
        slug = self.model_name.split("/")[-1]
        return INDEX_DIR / f"dense_{slug}_w{self.window}.npz"

    def fit(self, corpus, batch_size=64, verbose=True):
        """Incremental: re-uses stored vectors of chunks that are already embedded."""
        old = {}
        if self.path().exists():
            z = np.load(self.path(), allow_pickle=True)
            for cid, row in zip(z["win_chunk"], z["vectors"]):
                old.setdefault(cid, []).append(row)
        texts, owners, vecs = [], [], []
        for cid, header, text in zip(corpus.chunk_id, corpus.header, corpus.text):
            if cid in old:
                for v in old[cid]:
                    owners.append(cid)
                    vecs.append(v)
            else:
                for w in self.windows(header, text):
                    texts.append(w)
                    owners.append(cid)
                    vecs.append(None)
        if texts:
            t0 = time.time()
            if verbose:
                print(f"Embedding {len(texts)} windows with {self.model_name} ...")
            new = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                    show_progress_bar=verbose, convert_to_numpy=True)
            it = iter(new)
            vecs = [v if v is not None else next(it) for v in vecs]
            if verbose:
                print(f"  {time.time() - t0:.0f}s")
        self.vectors = np.vstack(vecs).astype(np.float32)
        self.win_chunk = np.array(owners, dtype=object)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(self.path(), vectors=self.vectors, win_chunk=self.win_chunk)
        self._bind(corpus)
        return self

    def load(self, corpus):
        z = np.load(self.path(), allow_pickle=True)
        self.vectors, self.win_chunk = z["vectors"], z["win_chunk"]
        missing = set(corpus.chunk_id) - set(self.win_chunk)
        if missing:                                        # new documents since the last build
            return self.fit(corpus, verbose=False)
        self._bind(corpus)
        return self

    def _bind(self, corpus):
        pos = {cid: i for i, cid in enumerate(corpus.chunk_id)}
        keep = np.array([c in pos for c in self.win_chunk])
        self.vectors, self.win_chunk = self.vectors[keep], self.win_chunk[keep]
        self.win_pos = np.array([pos[c] for c in self.win_chunk], dtype=np.int64)
        self.N = len(corpus)

    def scores(self, query):
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        win = self.vectors @ q
        s = np.full(self.N, -1.0, dtype=np.float32)
        np.maximum.at(s, self.win_pos, win)                # chunk score = best window
        return s

    def search(self, query, k=10, mask=None):
        s = self.scores(query)
        if mask is not None:
            s = np.where(mask, s, -1.0)
        s = s + 1.0                                        # shift to > 0 for _top_k
        idx, sc = _top_k(s, k)
        return idx, [v - 1.0 for v in sc]


# ---------------------------------------------------------------------------
# 3. Structured (entity / time / relation) retrieval
# ---------------------------------------------------------------------------
QUERY_METRICS = {   # XBRL metric -> query phrases
    "revenue": ["revenue", "revenues", "sales", "net sales", "top line", "turnover"],
    "net_income": ["net income", "net earnings", "profit", "net loss", "bottom line", "earnings"],
    "operating_income": ["operating income", "operating profit", "operating loss", "income from operations"],
    "gross_profit": ["gross profit"],
    "gross_margin": ["gross margin"],
    "eps_diluted": ["eps", "earnings per share", "diluted eps"],
    "research_and_development": ["r&d", "research and development"],
    "sga_expense": ["sg&a", "selling, general and administrative"],
    "cost_of_revenue": ["cost of revenue", "cost of sales", "cost of goods sold"],
    "operating_cash_flow": ["operating cash flow", "cash from operations", "cash flow from operations"],
    "capital_expenditure": ["capex", "capital expenditure", "capital expenditures", "capital spending"],
    "total_assets": ["total assets", "assets"],
    "total_liabilities": ["total liabilities", "liabilities"],
    "stockholders_equity": ["stockholders equity", "shareholders equity", "equity"],
    "cash_and_equivalents": ["cash and cash equivalents", "cash position", "cash"],
    "long_term_debt": ["long-term debt", "debt"],
}
# relation types and the words that ask for them
QUERY_RELATIONS = {
    "acquires": r"acqui\w*|bought|buy(?:s|ing)?|merg\w*|takeover|purchase of",
    "holds_role": r"\bceo\b|\bcfo\b|chief \w+ officer|president|chairman|executive|leader\w*|appoint\w*|"
                  r"who (?:leads|runs|heads)|management team",
    "partners_with": r"partner\w*|collaborat\w*|alliance|joint venture",
    "has_customer": r"customers?|clients?",
    "has_supplier": r"suppliers?|foundr\w*|manufactur\w* partner|rel(?:y|ies) on",
    "competes_with": r"compet\w*|rivals?",
    "guides_metric": r"guidance|outlook|forecast|expect\w*|projected",
}
TICKER_ALIASES = {}
for _t, _aliases in COMPANIES.items():
    for _a in _aliases + ([_t] if _t in OUR_TICKERS else []):
        TICKER_ALIASES[_a.lower()] = _t


def parse_query(query):
    """Extract companies, metrics, periods, relation types and lexical cues from a query."""
    q = query.lower()
    companies = []
    for alias in sorted(TICKER_ALIASES, key=len, reverse=True):
        if len(alias) <= 3 and alias != "ti":              # short tickers must match as whole words
            hit = re.search(rf"\b{re.escape(alias)}\b", q)
        else:
            hit = re.search(rf"\b{re.escape(alias)}\b", q) if alias != "ti" else re.search(r"\bTI\b", query)
        if hit and TICKER_ALIASES[alias] not in companies:
            companies.append(TICKER_ALIASES[alias])
    metrics = []
    for metric, phrases in QUERY_METRICS.items():
        if any(re.search(rf"\b{re.escape(p)}\b", q) for p in phrases) and metric not in metrics:
            metrics.append(metric)
    if "operating_income" in metrics or "net_income" in metrics:       # "operating profit" also hits "profit"
        if re.search(r"operating (income|profit|loss)", q) and not re.search(r"net (income|earnings|loss)", q):
            metrics = [m for m in metrics if m != "net_income"]
    if "gross_profit" in metrics and "gross_margin" not in metrics:
        pass
    periods = [p[3] for p in find_periods(query)]
    years = sorted({int(y) for y in re.findall(r"\b(20[12]\d)\b", query)})
    rng = re.search(r"\b(20[12]\d)\s*(?:-|–|to|through|and)\s*(20[12]\d)\b", query)
    if rng:
        years = list(range(int(rng.group(1)), int(rng.group(2)) + 1))
    since = re.search(r"\bsince\s+(20[12]\d)\b", query, re.I)
    if since:
        years = list(range(int(since.group(1)), 2025))
    for y in years:
        if not any(p.startswith(f"FY{y}") for p in periods):
            periods.append(f"FY{y}")
    relations = [r for r, rx in QUERY_RELATIONS.items() if re.search(rx, q)]
    if "guides_metric" in relations and not metrics:
        relations.remove("guides_metric")
    quoted = re.findall(r'"([^"]+)"|“([^”]+)”', query)
    quoted = [a or b for a, b in quoted]
    codes = re.findall(r"\b(?:[A-Z]{2,}[\w.-]*\d[\w.-]*|\d+(?:nm|-K|-Q)|[A-Z][a-z]+ ?\d{1,3}[A-Z]?|"
                       r"[A-Z]{3,}(?: \d\.\d)?)\b", query)
    common = {"CEO", "CFO", "COO", "CTO", "EPS", "GAAP", "USA", "SEC", "R&D", "SGA", "FY"}
    codes = [c for c in codes if c.lower() not in TICKER_ALIASES and c not in common
             and not re.fullmatch(r"(?:FY|Q)\d+|20\d\d", c)]
    return {"companies": companies, "metrics": metrics, "periods": periods, "years": years,
            "relations": relations, "quoted": quoted, "codes": codes,
            "trend": bool(re.search(r"\b(trend|over time|evolv\w*|chang\w* (?:over|from|between)|grow\w* "
                                    r"(?:from|between|over)|quarter by quarter|year over year|history)\b", q)),
            "why": bool(re.search(r"^\s*(why|how|explain|what (?:drove|caused|explains|are the|is the impact))\b|"
                                  r"\b(reasons?|drivers?|impact of|risks?|strategy|outlook)\b", q))}


class StructuredRetriever:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path

    def _q(self, sql, params=()):
        con = sqlite3.connect(self.db_path)
        try:
            return pd.read_sql_query(sql, con, params=params)
        finally:
            con.close()

    def facts(self, parsed, limit=60):
        """XBRL facts for the parsed companies / metrics / periods."""
        metrics = list(parsed["metrics"])
        derive_margin = "gross_margin" in metrics
        if derive_margin:
            metrics = [m for m in metrics if m != "gross_margin"] + ["gross_profit", "revenue"]
        if not metrics or not parsed["companies"]:
            return pd.DataFrame()
        sql = (f"SELECT ticker, metric, fiscal_year, fiscal_quarter, period_type, period_end, value, unit, "
               f"is_derived, was_restated, source_form, filed_date, source_url FROM financial_facts "
               f"WHERE ticker IN ({','.join('?' * len(parsed['companies']))}) "
               f"AND metric IN ({','.join('?' * len(metrics))})")
        df = self._q(sql, parsed["companies"] + metrics)
        if df.empty:
            return df
        want = _period_filter(parsed["periods"])
        if want:
            keep = []
            for y, q, pt in zip(df.fiscal_year, df.fiscal_quarter, df.period_type):
                if (int(y), int(q) if pd.notna(q) else None) in want["exact"]:
                    keep.append(True)
                elif int(y) in want["years"]:
                    # whole-year question: annual figure (and quarters too when a trend is asked)
                    keep.append(pt in ("annual", "instant") and pd.isna(q) or parsed["trend"] or pt == "instant"
                                and q == 4)
                else:
                    keep.append(False)
            df = df[keep]
        elif not parsed["trend"]:                          # no period: latest 4 values per series
            df = df.sort_values(["fiscal_year", "fiscal_quarter"], na_position="last").groupby(
                ["ticker", "metric"]).tail(4)
        if derive_margin and not df.empty:
            key = ["ticker", "fiscal_year", "fiscal_quarter", "period_type"]
            gp = df[df.metric == "gross_profit"].set_index(key).value
            rv = df[df.metric == "revenue"].set_index(key).value
            gm = (gp / rv * 100).dropna().reset_index()
            gm["metric"], gm["unit"], gm["is_derived"] = "gross_margin", "%", 1
            df = pd.concat([df, gm], ignore_index=True)
        return df.sort_values(["ticker", "metric", "fiscal_year", "fiscal_quarter"]).head(limit)

    def relations(self, parsed, limit=40):
        if not parsed["relations"]:
            return pd.DataFrame()
        preds = parsed["relations"]
        sql = (f"SELECT r.relation_id, r.chunk_id, r.doc_id, r.subject, r.predicate, r.object, r.confidence, "
               f"r.evidence, r.attributes, d.fiscal_year, d.fiscal_quarter, d.doc_type, d.ticker "
               f"FROM relations r JOIN documents d USING(doc_id) WHERE r.predicate IN ({','.join('?' * len(preds))})")
        params = list(preds)
        if parsed["companies"]:
            c = parsed["companies"]
            sql += (f" AND (r.subject IN ({','.join('?' * len(c))}) OR "
                    + " OR ".join("r.object LIKE ?" for _ in c) + ")")
            params += c + [f"%{x}%" for x in c]
        df = self._q(sql, params)
        if df.empty:
            return df
        if parsed["metrics"] and "guides_metric" in preds:
            df = df[df.attributes.map(lambda a: json.loads(a).get("metric") in parsed["metrics"]
                                      if a else False) | (df.predicate != "guides_metric")]
        years = set(parsed["years"]) | {int(p[2:6]) for p in parsed["periods"]}
        df["period_match"] = df.fiscal_year.isin(years) if years else False
        df["score"] = df.confidence + 0.5 * df.period_match
        # one row per (subject, predicate, object), keep the best-scoring evidence
        df = df.sort_values("score", ascending=False)
        df["mentions"] = df.groupby(["subject", "predicate", "object"]).relation_id.transform("count")
        df = df.drop_duplicates(["subject", "predicate", "object"])
        # facts stated in many documents rank above one-off (possibly mis-extracted) ones
        df["score"] = df.score + 0.3 * np.log1p(df.mentions)
        return df.sort_values("score", ascending=False).head(limit)

    def chunk_scores(self, parsed, corpus):
        """Score chunks by how many query constraints they satisfy (company, period, metric, relation)."""
        s = np.zeros(len(corpus), dtype=np.float32)
        pos = {cid: i for i, cid in enumerate(corpus.chunk_id)}
        if not (parsed["companies"] or parsed["periods"] or parsed["metrics"] or parsed["relations"]):
            return s
        if parsed["companies"]:
            s += 1.0 * corpus.ticker.isin(parsed["companies"]).to_numpy()
        want = _period_filter(parsed["periods"])
        if want:
            yq = list(zip(corpus.fiscal_year, corpus.fiscal_quarter))
            s += np.array([1.0 if (pd.notna(y) and ((int(y), int(q) if pd.notna(q) else None) in want["exact"]
                                                    or (int(y) in want["years"])))
                           else 0.0 for y, q in yq], dtype=np.float32)
        ents = []
        if parsed["metrics"]:
            ents.append(("FIN_METRIC", parsed["metrics"] + (["gross_margin"] if "gross_margin" in parsed["metrics"]
                                                             else [])))
        if parsed["periods"]:
            ents.append(("FISCAL_PERIOD", [p.replace(" ", "") for p in parsed["periods"]]))
        if parsed["companies"]:
            ents.append(("COMPANY", parsed["companies"]))
        for label, values in ents:
            hits = self._q(f"SELECT DISTINCT chunk_id FROM entities WHERE label = ? AND normalized IN "
                           f"({','.join('?' * len(values))})", [label] + values)
            for cid in hits.chunk_id:
                if cid in pos:
                    s[pos[cid]] += 0.5
        rel = self.relations(parsed, limit=200)
        if not rel.empty:
            for cid, sc in zip(rel.chunk_id, rel.score):
                if cid in pos:
                    s[pos[cid]] += 1.0 + float(sc)
        return s


def _period_filter(periods):
    if not periods:
        return None
    exact, years = set(), set()
    for p in periods:
        m = re.match(r"FY(\d{4})(?:Q(\d))?", p.replace(" ", ""))
        if m:
            y, q = int(m.group(1)), (int(m.group(2)) if m.group(2) else None)
            exact.add((y, q))
            if q is None:
                years.add(y)
    return {"exact": exact, "years": years}


# ---------------------------------------------------------------------------
# 4. Router + fusion
# ---------------------------------------------------------------------------
ROUTE_WEIGHTS = {   # query type -> weights for (bm25, dense, structured)
    "exact":        {"bm25": 1.0, "dense": 0.3, "structured": 0.3},
    "semantic":     {"bm25": 0.5, "dense": 1.0, "structured": 0.2},
    "numeric":      {"bm25": 0.7, "dense": 0.4, "structured": 1.0},
    "temporal":     {"bm25": 0.6, "dense": 0.6, "structured": 1.0},
    "relationship": {"bm25": 0.5, "dense": 0.7, "structured": 1.0},
    "general":      {"bm25": 1.0, "dense": 1.0, "structured": 0.5},
}


def classify_query(parsed):
    """Query characteristics -> query types (a query can have several)."""
    types = []
    if parsed["quoted"] or parsed["codes"]:
        types.append("exact")
    if parsed["metrics"] and parsed["companies"]:
        types.append("numeric")
    if parsed["periods"] or parsed["trend"]:
        types.append("temporal")
    if parsed["relations"] and not (parsed["relations"] == ["guides_metric"]):
        types.append("relationship")
    if parsed["why"] or not types:
        types.append("semantic" if parsed["why"] or not parsed["companies"] else "general")
    return types


def route(parsed):
    types = classify_query(parsed)
    w = {"bm25": 0.0, "dense": 0.0, "structured": 0.0}
    for t in types:
        for r, v in ROUTE_WEIGHTS[t].items():
            w[r] = max(w[r], v)
    has_structure = parsed["companies"] or parsed["metrics"] or parsed["periods"] or parsed["relations"]
    if not has_structure:
        w["structured"] = 0.0                              # nothing to look up -> do not run it
    return types, w


def rrf(rankings, weights, k=RRF_K):
    """rankings: {name: [positions in rank order]} -> {position: fused score}."""
    fused = defaultdict(float)
    for name, ranked in rankings.items():
        for rank, pos in enumerate(ranked, 1):
            fused[pos] += weights.get(name, 1.0) / (k + rank)
    return fused


class HybridSearcher:
    """Entry point used by the app and the evaluation."""

    def __init__(self, db_path=DB_PATH, dense_model=DENSE_MODEL, load_dense=True):
        self.db_path = db_path
        self.corpus = load_corpus(db_path)
        self.bm25 = self._load_bm25()
        self.dense = DenseIndex(dense_model)
        if load_dense:
            self.dense = self.dense.load(self.corpus) if self.dense.path().exists() else self.dense.fit(self.corpus)
        self.structured = StructuredRetriever(db_path)

    def _load_bm25(self):
        sig = corpus_signature(self.corpus.chunk_id.tolist())
        path = INDEX_DIR / "bm25.pkl"
        if path.exists():
            with open(path, "rb") as f:
                saved = pickle.load(f)
            if saved.get("signature") == sig:
                index = BM25Index()
                index.__dict__.update(saved["state"])      # plain data, independent of how it was run
                return index
        index = BM25Index().fit([tokenize(h + "\n" + t) for h, t in zip(self.corpus.header, self.corpus.text)])
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"signature": sig, "state": index.__dict__}, f)
        return index

    def _filter_mask(self, parsed, use_filters):
        if not use_filters:
            return ~self.corpus.low_info.to_numpy()
        mask = ~self.corpus.low_info.to_numpy()
        if parsed["companies"] and all(c in OUR_TICKERS for c in parsed["companies"]):
            mask &= self.corpus.ticker.isin(parsed["companies"]).to_numpy()
        return mask

    def search(self, query, k=10, method="auto", depth=50, use_filters=True):
        """method: auto (router) | bm25 | dense | structured | rrf (equal-weight fusion of all three)."""
        t0 = time.time()
        parsed = parse_query(query)
        types, weights = route(parsed)
        if method in ("bm25", "dense", "structured"):
            weights = {m: (1.0 if m == method else 0.0) for m in ("bm25", "dense", "structured")}
        elif method == "rrf":
            weights = {"bm25": 1.0, "dense": 1.0, "structured": 1.0}
        mask = self._filter_mask(parsed, use_filters)
        rankings, raw, timings = {}, {}, {}
        if weights["bm25"] > 0:
            t = time.time()
            idx, sc = self.bm25.search(query + " " + " ".join(parsed["quoted"]), depth, mask)
            if parsed["quoted"]:                           # exact phrase: phrase matches first
                has = [all(p.lower() in self.corpus.text.iat[i].lower() for p in parsed["quoted"]) for i in idx]
                order = sorted(range(len(idx)), key=lambda j: (not has[j], j))
                idx, sc = [idx[j] for j in order], [sc[j] for j in order]
            rankings["bm25"], raw["bm25"] = idx, dict(zip(idx, sc))
            timings["bm25"] = time.time() - t
        if weights["dense"] > 0:
            t = time.time()
            idx, sc = self.dense.search(query, depth, mask)
            rankings["dense"], raw["dense"] = idx, dict(zip(idx, sc))
            timings["dense"] = time.time() - t
        facts = rels = pd.DataFrame()
        if weights["structured"] > 0:
            t = time.time()
            s = self.structured.chunk_scores(parsed, self.corpus)
            if mask is not None:
                s = np.where(mask, s, 0)
            idx, sc = _top_k(s, depth)
            rankings["structured"], raw["structured"] = idx, dict(zip(idx, sc))
            facts = self.structured.facts(parsed)
            rels = self.structured.relations(parsed)
            timings["structured"] = time.time() - t
        if len(rankings) == 1:
            name = next(iter(rankings))
            fused = {p: 1.0 / (RRF_K + r) for r, p in enumerate(rankings[name], 1)}
        else:
            fused = rrf(rankings, weights)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        rank_of = {n: {p: r for r, p in enumerate(lst, 1)} for n, lst in rankings.items()}
        rows = []
        for r, p in enumerate(top, 1):
            c = self.corpus.iloc[p]
            rows.append({"rank": r, "score": round(fused[p], 5), "chunk_id": c.chunk_id, "doc_id": c.doc_id,
                         "ticker": c.ticker, "doc_type": c.doc_type, "period": c.period, "kind": c.chunk_kind,
                         "title": c.title, "section": c.section, "source_url": c.source_url,
                         "also_in": c.cluster_docs, "text": c.text,
                         **{f"rank_{n}": rank_of[n].get(p) for n in rankings},
                         **{f"score_{n}": round(float(raw[n][p]), 4) if p in raw[n] else None for n in raw}})
        return {"query": query, "parsed": parsed, "types": types, "weights": weights,
                "results": pd.DataFrame(rows), "facts": facts, "relations": rels,
                "timings": {**timings, "total": time.time() - t0}}


# ---------------------------------------------------------------------------
# Checks and CLI
# ---------------------------------------------------------------------------
def verify_bm25(n_docs=2000, queries=("data center revenue growth", "export restrictions china",
                                      "share repurchase program", "gross margin guidance")):
    """Our BM25 (okapi IDF) must give the same scores as the rank_bm25 library."""
    from rank_bm25 import BM25Okapi
    corpus = load_corpus().head(n_docs)
    toks = [tokenize(t) for t in corpus.text]
    ours = BM25Index(idf_variant="okapi").fit(toks)
    ref = BM25Okapi(toks, k1=1.5, b=0.75, epsilon=0.25)
    worst = 0.0
    for q in queries:
        a, b = ours.scores(tokenize(q)), ref.get_scores(tokenize(q))
        worst = max(worst, float(np.max(np.abs(a - b))))
    print(f"max |ours - rank_bm25| over {len(queries)} queries x {n_docs} chunks: {worst:.2e}")
    return worst


def show(res, n=5, width=220):
    print(f"\nQUERY: {res['query']}")
    p = res["parsed"]
    print(f"  parsed: companies={p['companies']} metrics={p['metrics']} periods={p['periods']} "
          f"relations={p['relations']} quoted={p['quoted']} codes={p['codes']}")
    print(f"  types={res['types']}  weights={res['weights']}  "
          f"time={res['timings']['total'] * 1000:.0f} ms")
    for r in res["results"].head(n).itertuples():
        row = r._asdict()
        parts = [f"{n} #{int(row['rank_' + n])} ({row['score_' + n]:.3f})" for n in ("bm25", "dense", "structured")
                 if pd.notna(row.get("rank_" + n))]
        snippet = re.sub(r"\s+", " ", r.text)[:width]
        print(f"  {r.rank}. fused={r.score:.4f} | {r.ticker} {r.doc_type} {r.period} | {', '.join(parts)}")
        print(f"     {snippet}")
    if len(res["facts"]):
        print("  XBRL facts:")
        print(res["facts"][["ticker", "metric", "fiscal_year", "fiscal_quarter", "value", "unit"]]
              .head(8).to_string(index=False))
    if len(res["relations"]):
        print("  relations:")
        print(res["relations"][["subject", "predicate", "object", "mentions"]].head(6).to_string(index=False))


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        t = time.time()
        s = HybridSearcher()
        print(f"Indexed {len(s.corpus)} chunks; BM25 vocabulary {len(s.bm25.idf)} terms; "
              f"{len(s.dense.vectors)} dense vectors; {time.time() - t:.0f}s")
    elif cmd == "verify":
        verify_bm25()
    elif cmd == "search":
        method = next((a.split("=")[1] for a in sys.argv if a.startswith("--method=")), "auto")
        query = " ".join(a for a in sys.argv[2:] if not a.startswith("--"))
        show(HybridSearcher().search(query, method=method))
