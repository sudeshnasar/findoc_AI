"""
Document registry (metadata store) for FinDoc AI.

One SQLite database that holds every document, section, chunk and financial fact
from all sources, with stable IDs and content hashes. It is the single place the
rest of the system (retrieval, NER, contradiction detection, the app) reads from.

Incremental ingestion  - requirement A: "add documents without rebuilding"
-------------------------------------------------------------------------
For every file the SHA-256 hash of its bytes is computed:
  * same path, same hash          -> skipped (already ingested)
  * same path, different hash     -> old version removed, new version ingested ("updated")
  * new path, hash already known  -> registered as an exact duplicate, not processed again
  * new path, new hash            -> processed and added
Only new or changed files are processed; nothing else is rebuilt.

Supported inputs (requirement A: at least three formats / source types)
  .htm/.html  10-K annual reports and 8-K press releases (SEC EDGAR)
  .json       XBRL company facts (SEC companyfacts API)
  .pdf        uploaded documents (PyMuPDF)
  .txt        uploaded documents

Usage
  python src/registry.py build                  # ingest everything under data/
  python src/registry.py add <file> [TICKER]    # add one new document
  python src/registry.py stats
In a notebook:
  from registry import Registry
  reg = Registry();  reg.build_all();  reg.stats()
"""

import hashlib
import json
import re
import sqlite3
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:                                        # pasted into a notebook cell
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
sys.path.insert(0, str(SRC_DIR))

from press_release_cleaning import (html_to_text, clean_text, strip_edgar_header, extract_title,
                                    classify_document, detect_period)
from section_extraction import extract_sections
from xbrl_processing import process_company, fiscal_year_of

ROOT = SRC_DIR.parent
DATA = ROOT / "data"
DB_PATH = DATA / "registry" / "findoc_registry.db"

PIPELINE_VERSION = "1.0"
CHUNK_WORDS, CHUNK_OVERLAP = 300, 50          # default; varied later in the chunk-size experiments
CHUNK_CONFIG = f"w{CHUNK_WORDS}_o{CHUNK_OVERLAP}"
MIN_SECTION_CHARS = 500

ITEM_NAMES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments", "1C": "Cybersecurity",
    "2": "Properties", "3": "Legal Proceedings", "4": "Mine Safety Disclosures",
    "5": "Market Information", "6": "Reserved", "7": "Management Discussion and Analysis",
    "7A": "Market Risk", "8": "Financial Statements", "9": "Changes in Accountants",
    "9A": "Controls and Procedures", "9B": "Other Information", "9C": "Foreign Jurisdiction Disclosure",
    "10": "Corporate Governance", "11": "Executive Compensation", "12": "Security Ownership",
    "13": "Related Transactions", "14": "Accountant Fees", "15": "Exhibits", "16": "Form 10-K Summary",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id            TEXT PRIMARY KEY,      -- <source>-<ticker>-<first 12 hex of file hash>
    source_type       TEXT NOT NULL,         -- annual_report | press_release | xbrl
    file_format       TEXT,                  -- html | pdf | txt | json
    ticker            TEXT,
    company_name      TEXT,
    cik               TEXT,
    doc_type          TEXT,                  -- 10-K | earnings_release | cfo_commentary | ... | companyfacts
    title             TEXT,
    filing_date       TEXT,
    fiscal_year       INTEGER,
    fiscal_quarter    INTEGER,
    period_end        TEXT,
    is_preliminary    INTEGER DEFAULT 0,
    accession_number  TEXT,
    source_url        TEXT,
    local_path        TEXT UNIQUE,
    file_hash         TEXT,                  -- SHA-256 of the raw file bytes
    text_hash         TEXT,                  -- SHA-256 of the cleaned text
    text_length       INTEGER,
    table_length      INTEGER,
    duplicate_of      TEXT,                  -- doc_id of the original if an exact duplicate
    near_duplicate_of TEXT,                  -- filled by the duplicate-detection module
    status            TEXT,                  -- active | duplicate
    pipeline_version  TEXT,
    ingested_at       TEXT
);
CREATE TABLE IF NOT EXISTS document_text (
    doc_id      TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
    clean_text  TEXT,
    table_text  TEXT
);
CREATE TABLE IF NOT EXISTS sections (
    section_id    TEXT PRIMARY KEY,          -- <doc_id>:<item>
    doc_id        TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
    item_number   TEXT,
    section_name  TEXT,
    heading       TEXT,
    start_char    INTEGER,                   -- offsets into document_text.clean_text
    end_char      INTEGER,
    text_length   INTEGER
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,          -- <doc_id>:<config>:<kind>:<index>
    doc_id        TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
    section_id    TEXT,
    chunk_config  TEXT,                      -- e.g. w300_o50 (several configs can coexist)
    chunk_kind    TEXT,                      -- text | table
    chunk_index   INTEGER,
    start_char    INTEGER,                   -- offsets into clean_text (text) or table_text (table)
    end_char      INTEGER,
    n_words       INTEGER,
    text_hash     TEXT,
    text          TEXT
);
CREATE TABLE IF NOT EXISTS financial_facts (
    fact_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id         TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
    ticker TEXT, metric TEXT, value REAL, unit TEXT, period_type TEXT,
    period_start TEXT, period_end TEXT, fiscal_year INTEGER, fiscal_quarter INTEGER,
    source_form TEXT, accession TEXT, filed_date TEXT, source_url TEXT, original_tag TEXT,
    is_derived INTEGER, derivation TEXT, n_reports INTEGER, was_restated INTEGER
);
CREATE TABLE IF NOT EXISTS entities (            -- filled by the NER module
    entity_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_id    TEXT,
    text TEXT, label TEXT, normalized TEXT, start_char INTEGER, end_char INTEGER
);
CREATE TABLE IF NOT EXISTS relations (           -- filled by the relation-extraction module
    relation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_id    TEXT,
    subject TEXT, predicate TEXT, object TEXT, evidence TEXT, confidence REAL
);
CREATE TABLE IF NOT EXISTS ingestion_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT, logged_at TEXT, local_path TEXT, action TEXT, doc_id TEXT, message TEXT
);
CREATE INDEX IF NOT EXISTS ix_doc_ticker   ON documents(ticker, fiscal_year, fiscal_quarter);
CREATE INDEX IF NOT EXISTS ix_doc_filehash ON documents(file_hash);
CREATE INDEX IF NOT EXISTS ix_doc_texthash ON documents(text_hash);
CREATE INDEX IF NOT EXISTS ix_sec_doc      ON sections(doc_id);
CREATE INDEX IF NOT EXISTS ix_chunk_doc    ON chunks(doc_id, chunk_config);
CREATE INDEX IF NOT EXISTS ix_chunk_hash   ON chunks(text_hash);
CREATE INDEX IF NOT EXISTS ix_fact         ON financial_facts(ticker, metric, fiscal_year, fiscal_quarter);
CREATE INDEX IF NOT EXISTS ix_ent_doc      ON entities(doc_id);
CREATE INDEX IF NOT EXISTS ix_rel_doc      ON relations(doc_id);
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_text(t):
    return hashlib.sha256((t or "").encode("utf-8")).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def chunk_spans(text, target_words=CHUNK_WORDS, overlap_words=CHUNK_OVERLAP):
    """Split text into ~target_words windows with overlap, ending at a sentence or
    line boundary where possible. Returns (start_char, end_char, n_words) tuples."""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    spans, i, n = [], 0, len(words)
    while i < n:
        j = min(i + target_words, n)
        if j < n:                                   # look back for a natural boundary
            for k in range(j, i + int(target_words * 0.6), -1):
                end = words[k - 1][1]
                if text[end - 1] in ".!?:;" or text[end:end + 1] == "\n":
                    j = k
                    break
        spans.append((words[i][0], words[j - 1][1], j - i))
        if j >= n:
            break
        i = max(j - overlap_words, i + 1)
    return spans


def read_document(path):
    """Return (file_format, clean_text, table_text) for html / pdf / txt."""
    suffix = path.suffix.lower()
    if suffix in (".htm", ".html"):
        narrative, tables = html_to_text(path.read_text(encoding="utf-8", errors="ignore"))
        return "html", clean_text(narrative), clean_text(tables)
    if suffix == ".pdf":
        try:
            import pymupdf as fitz                  # PyMuPDF (new import name)
        except ImportError:
            import fitz                             # PyMuPDF (older versions)
        with fitz.open(path) as pdf:
            text = "\n".join(page.get_text("text") for page in pdf)
        return "pdf", clean_text(text), ""
    if suffix == ".txt":
        return "txt", clean_text(path.read_text(encoding="utf-8", errors="ignore")), ""
    raise ValueError(f"Unsupported file type: {suffix}")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class Registry:
    def __init__(self, db_path=DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.db_path)
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)
        have = {r[1] for r in self.con.execute("PRAGMA table_info(documents)")}
        for col, typ in (("doc_type_model", "TEXT"), ("doc_type_confidence", "REAL"), ("doc_type_source", "TEXT")):
            if col not in have:                     # classifier output (document_classifier.py)
                self.con.execute(f"ALTER TABLE documents ADD COLUMN {col} {typ}")
        self.run_id = now()
        self._load_reference_metadata()

    # ---- reference metadata collected during data acquisition -------------
    def _load_reference_metadata(self):
        meta = DATA / "metadata"
        companies = pd.read_csv(meta / "company_cik_mapping.csv", dtype=str)
        self.companies = {r.ticker: (r.title, r.cik_str) for r in companies.itertuples()}
        self.tickers = set(self.companies)

        tenk = pd.read_csv(meta / "SEC_10K_filing_metadata.csv", dtype=str)
        self.tenk_meta = {a.replace("-", ""): r for a, r in zip(tenk.accessionNumber, tenk.to_dict("records"))}

        pr = pd.read_csv(meta / "earnings_releases_metadata.csv", dtype=str)
        pr["local_name"] = pr["local_path"].map(lambda p: Path(str(p).replace("\\", "/")).name)
        self.pr_meta = {r["local_name"]: r for r in pr.to_dict("records")}

    # ---- detection for files that arrive without context (uploads) --------
    def detect_ticker(self, path, text=""):
        if path.parent.name.upper() in self.tickers:
            return path.parent.name.upper()
        head = text[:5000].lower()
        aliases = {"AMAT": ["applied materials"], "AMD": ["advanced micro devices", "amd"],
                   "AVGO": ["broadcom"], "INTC": ["intel"], "MU": ["micron"], "NVDA": ["nvidia"],
                   "QCOM": ["qualcomm"], "TXN": ["texas instruments"]}
        counts = {t: sum(head.count(a) for a in names) for t, names in aliases.items()}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else None

    @staticmethod
    def detect_source_type(path, text=""):
        if path.suffix.lower() == ".json":
            return "xbrl"
        from document_classifier import is_annual_report
        return "annual_report" if is_annual_report(text) else "press_release"

    # ---- logging ----------------------------------------------------------
    def _log(self, path, action, doc_id=None, message=""):
        self.con.execute("INSERT INTO ingestion_log(run_id, logged_at, local_path, action, doc_id, message) "
                         "VALUES (?,?,?,?,?,?)", (self.run_id, now(), str(path), action, doc_id, message))

    # ---- main entry point ---------------------------------------------------
    def ingest(self, path, source_type=None, ticker=None):
        """Add one file. Returns (action, doc_id)."""
        path = Path(path).resolve()
        raw = path.read_bytes()
        file_hash = sha256_bytes(raw)

        existing = self.con.execute("SELECT doc_id, file_hash FROM documents WHERE local_path = ?",
                                    (str(path),)).fetchone()
        if existing and existing[1] == file_hash:
            self._log(path, "skipped_unchanged", existing[0])
            return "skipped_unchanged", existing[0]

        action = "added"
        if existing:                                         # file changed -> replace old version
            self.con.execute("DELETE FROM documents WHERE doc_id = ?", (existing[0],))
            action = "updated"

        # Parse
        if path.suffix.lower() == ".json":
            fmt, text, tables = "json", "", ""
        else:
            fmt, text, tables = read_document(path)
        source_type = source_type or self.detect_source_type(path, text)
        ticker = (ticker or self.detect_ticker(path, text) or "UNKNOWN").upper()
        prefix = {"annual_report": "10K", "press_release": "PR", "xbrl": "XBRL"}[source_type]
        doc_id = f"{prefix}-{ticker}-{file_hash[:12]}"
        company, cik = self.companies.get(ticker, ("", ""))

        doc = {"doc_id": doc_id, "source_type": source_type, "file_format": fmt, "ticker": ticker,
               "company_name": company, "cik": cik, "local_path": str(path), "file_hash": file_hash,
               "status": "active", "pipeline_version": PIPELINE_VERSION, "ingested_at": now()}

        # Exact duplicate of a file we already have (same bytes, different path)?
        original = self.con.execute("SELECT doc_id FROM documents WHERE file_hash = ? AND status = 'active'",
                                    (file_hash,)).fetchone()
        if original:
            doc.update(status="duplicate", duplicate_of=original[0], doc_id=doc_id + "-dup")
            self._insert("documents", doc)
            self._log(path, "duplicate", doc["doc_id"], f"same bytes as {original[0]}")
            self.con.commit()
            return "duplicate", doc["doc_id"]

        if source_type == "xbrl":
            self._ingest_xbrl(path, doc)
        else:
            if source_type == "annual_report":
                self._describe_annual_report(path, text, doc)
            else:
                text = strip_edgar_header(text)
                self._describe_press_release(path, text, doc)
            doc.update(text_hash=sha256_text(text), text_length=len(text), table_length=len(tables))

            # Same cleaned text as an existing document (e.g. re-saved file)?
            same_text = self.con.execute("SELECT doc_id FROM documents WHERE text_hash = ? AND status='active'",
                                         (doc["text_hash"],)).fetchone()
            if same_text and text:
                doc.update(status="duplicate", duplicate_of=same_text[0])
                self._insert("documents", doc)
                self._log(path, "duplicate", doc_id, f"same text as {same_text[0]}")
                self.con.commit()
                return "duplicate", doc_id

            self._insert("documents", doc)
            self._insert("document_text", {"doc_id": doc_id, "clean_text": text, "table_text": tables})
            self._store_sections_and_chunks(doc, text, tables)

        self._log(path, action, doc_id)
        self.con.commit()
        return action, doc_id

    # ---- source-specific metadata ------------------------------------------
    def _describe_annual_report(self, path, text, doc):
        acc_digits = re.search(r"(\d{18})", path.stem)
        meta = self.tenk_meta.get(acc_digits.group(1)) if acc_digits else None
        if meta:
            period_end = meta["reportDate"]
            doc.update(filing_date=meta["filingDate"], accession_number=meta["accessionNumber"],
                       period_end=period_end, cik=meta["cik"],
                       source_url=(f"https://www.sec.gov/Archives/edgar/data/{int(meta['cik'])}/"
                                   f"{meta['accessionNumber'].replace('-', '')}/{meta['primaryDocument']}"))
        else:                                                # uploaded 10-K: read it from the cover page
            m = re.search(r"fiscal year ended\s*:?\s*([A-Z][a-z]+\s+\d{1,2}\s*,\s*\d{4})", text[:6000])
            period_end = (datetime.strptime(re.sub(r"\s+", " ", m.group(1)).replace(" ,", ","), "%B %d, %Y")
                          .date().isoformat() if m else None)
            doc.update(period_end=period_end)
        fy = fiscal_year_of(date.fromisoformat(period_end)) if doc.get("period_end") else None
        doc.update(doc_type="10-K", doc_type_source="rule (cover page)", fiscal_year=fy,
                   title=f"{doc['company_name'] or doc['ticker']} Form 10-K for fiscal year {fy}")

    def _describe_press_release(self, path, text, doc):
        meta = self.pr_meta.get(path.name)
        title = extract_title(text)
        head = text[:2000]
        quarter, year, _ = detect_period(path.name, title + "\n" + head)
        rule_label = classify_document(path.name, (meta or {}).get("description", ""), title, head)
        doc.update(title=title, fiscal_year=year, fiscal_quarter=quarter, doc_type=rule_label,
                   doc_type_source="rule", is_preliminary=int("preliminary" in title.lower()))
        if not meta:                                  # uploaded document: rules + trained model
            model_label, conf = self._model_predict(title, text)
            if model_label:
                from document_classifier import combine
                final, source = combine(rule_label, model_label, conf)
                doc.update(doc_type=final, doc_type_source=source,
                           doc_type_model=model_label, doc_type_confidence=round(conf, 4))
        if meta:
            doc.update(filing_date=meta["filing_date"], accession_number=meta["accession_number"],
                       source_url=meta["source_url"])
        else:
            m = re.match(r"(\d{4}-\d{2}-\d{2})_(\d{18})_", path.name)
            if m:
                doc.update(filing_date=m.group(1))

    def _ingest_xbrl(self, path, doc):
        facts = process_company(path, doc["ticker"])
        data = json.loads(path.read_text(encoding="utf-8"))
        cik = str(data.get("cik", doc["cik"]))
        doc.update(doc_type="companyfacts", title=f"{data.get('entityName', doc['ticker'])} XBRL company facts",
                   cik=cik, text_length=0, table_length=0,
                   source_url=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json")
        self._insert("documents", doc)
        if facts.empty:
            return
        facts = facts.rename(columns={"start": "period_start", "end": "period_end", "form": "source_form",
                                      "filed": "filed_date", "tag": "original_tag"})
        from xbrl_processing import _filing_url
        facts["source_url"] = facts.apply(_filing_url, axis=1)
        facts["doc_id"] = doc["doc_id"]
        cols = ["doc_id", "ticker", "metric", "value", "unit", "period_type", "period_start", "period_end",
                "fiscal_year", "fiscal_quarter", "source_form", "accession", "filed_date", "source_url",
                "original_tag", "is_derived", "derivation", "n_reports", "was_restated"]
        rows = facts[cols].astype(object).where(facts[cols].notna(), None)
        for c in ("period_start", "period_end", "filed_date"):
            rows[c] = rows[c].map(lambda v: v.isoformat() if hasattr(v, "isoformat") else v)
        for c in ("is_derived", "was_restated"):
            rows[c] = rows[c].map(lambda v: int(bool(v)) if v is not None else None)
        self.con.executemany(f"INSERT INTO financial_facts({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                             rows.values.tolist())

    # ---- sections and chunks ----------------------------------------------
    def _store_sections_and_chunks(self, doc, text, tables):
        doc_id = doc["doc_id"]
        if doc["source_type"] == "annual_report":
            sections = [(item, s, e, h) for item, (s, e, h) in extract_sections(text, doc["ticker"]).items()
                        if e - s >= MIN_SECTION_CHARS]
        else:
            sections = [("body", 0, len(text), doc.get("title", ""))]
        if not sections and text:                          # e.g. an uploaded PDF without Item headings
            sections = [("body", 0, len(text), doc.get("title", ""))]

        chunk_rows = []
        for item, s, e, heading in sorted(sections, key=lambda x: x[1]):
            section_id = f"{doc_id}:{item}"
            self._insert("sections", {"section_id": section_id, "doc_id": doc_id, "item_number": item,
                                      "section_name": ITEM_NAMES.get(item, "Body"), "heading": heading,
                                      "start_char": s, "end_char": e, "text_length": e - s})
            for k, (cs, ce, nw) in enumerate(chunk_spans(text[s:e])):
                chunk_rows.append((f"{section_id}:{CHUNK_CONFIG}:text:{k}", doc_id, section_id, CHUNK_CONFIG,
                                   "text", k, s + cs, s + ce, nw, sha256_text(text[s + cs:s + ce]),
                                   text[s + cs:s + ce]))
        for k, (cs, ce, nw) in enumerate(chunk_spans(tables)):
            chunk_rows.append((f"{doc_id}:tables:{CHUNK_CONFIG}:table:{k}", doc_id, None, CHUNK_CONFIG,
                               "table", k, cs, ce, nw, sha256_text(tables[cs:ce]), tables[cs:ce]))
        self.con.executemany("INSERT INTO chunks(chunk_id, doc_id, section_id, chunk_config, chunk_kind, "
                             "chunk_index, start_char, end_char, n_words, text_hash, text) "
                             "VALUES (?,?,?,?,?,?,?,?,?,?,?)", chunk_rows)

    def _insert(self, table, row):
        cols = list(row)
        self.con.execute(f"INSERT INTO {table}({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                         [row[c] for c in cols])

    # ---- document classification ---------------------------------------------
    def _model_predict(self, title, text):
        """(label, confidence) from the trained classifier, or (None, 0) if unavailable."""
        try:
            from document_classifier import predict
            label, conf = predict(title, text)
            return ("10-K" if label == "annual_report" else label), conf
        except Exception as exc:                      # e.g. no model yet and too few documents
            print(f"  classifier unavailable: {exc}")
            return None, 0.0

    def classify_all(self):
        """Store the model's prediction and confidence for every text document."""
        rows = self.con.execute("""SELECT d.doc_id, d.title, t.clean_text FROM documents d
                                   JOIN document_text t USING(doc_id) WHERE d.status = 'active'""").fetchall()
        updates = []
        for doc_id, title, text in rows:
            label, conf = self._model_predict(title, text)
            if label is None:
                return 0
            updates.append((label, round(conf, 4), doc_id))
        self.con.executemany("UPDATE documents SET doc_type_model = ?, doc_type_confidence = ? "
                             "WHERE doc_id = ?", updates)
        self.con.execute("UPDATE documents SET doc_type_source = COALESCE(doc_type_source, 'rule') "
                         "WHERE status = 'active' AND source_type != 'xbrl'")
        self.con.commit()
        return len(updates)

    # ---- bulk build and reporting -------------------------------------------
    def build_all(self, verbose=True):
        """Ingest every file under data/. Safe to re-run: unchanged files are skipped."""
        jobs = ([(p, "annual_report") for p in sorted((DATA / "annual_reports").glob("*/*.htm*"))]
                + [(p, "press_release") for p in sorted((DATA / "press_releases").glob("*/*.htm*"))]
                + [(p, "xbrl") for p in sorted((DATA / "xbrl_data").glob("*/*_companyfacts.json"))])
        summary = {}
        for i, (path, source) in enumerate(jobs, 1):
            action, _ = self.ingest(path, source_type=source)
            summary[action] = summary.get(action, 0) + 1
            if verbose and (i % 25 == 0 or i == len(jobs)):
                print(f"  {i}/{len(jobs)} files  {summary}")
        if summary.get("added") or summary.get("updated"):
            n = self.classify_all()
            if verbose:
                print(f"  document classifier: {n} documents labelled")
        return summary

    def stats(self):
        q = lambda sql: pd.read_sql_query(sql, self.con)
        print(q("SELECT source_type, status, COUNT(*) AS documents FROM documents "
                "GROUP BY source_type, status").to_string(index=False))
        print(q("SELECT d.source_type, c.chunk_kind, COUNT(*) AS chunks, ROUND(AVG(c.n_words)) AS avg_words "
                "FROM chunks c JOIN documents d USING(doc_id) GROUP BY 1, 2").to_string(index=False))
        print(q("SELECT (SELECT COUNT(*) FROM sections) AS sections, "
                "(SELECT COUNT(*) FROM financial_facts) AS financial_facts").to_string(index=False))

    def query(self, sql, params=()):
        return pd.read_sql_query(sql, self.con, params=params)

    def close(self):
        self.con.close()


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    reg = Registry()
    if cmd == "build":
        print(reg.build_all())
    elif cmd == "add":
        print(reg.ingest(sys.argv[2], ticker=sys.argv[3] if len(sys.argv) > 3 else None))
    reg.stats()
    reg.close()


##checking if it works or not

