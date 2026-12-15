"""
Press release (8-K EX-99 exhibit) cleaning for FinDoc AI.

Same idea as the annual report pipeline:  HTML  ->  plain text  ->  cleaned text,
plus metadata that matters for earnings releases.

For every .htm file in data/press_releases/<TICKER>/ it produces one row with
  * clean_text      narrative text (paragraphs, bullet points, quotes, outlook)
  * table_text      financial tables flattened to "cell | cell | cell" rows, so
                    numbers stay usable but don't pollute the narrative text
  * doc_type        earnings_release | cfo_commentary | other
  * fiscal_quarter / fiscal_year   reporting period detected from the document
  * is_duplicate / near_duplicate_of   exact and near-duplicate detection

Output: data/processed/press_releases/press_releases_cleaned.csv
"""

import hashlib
import re
import unicodedata
import warnings
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BLOCK_TAGS = ["p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table"]


# ---------------------------------------------------------------------------
# 1. HTML -> narrative text + table text
# ---------------------------------------------------------------------------
def _cell_text(cell):
    return re.sub(r"\s+", " ", cell.get_text(" ")).strip()


def _merge_cells(cells):
    """Join split cells: '$' + '1,234' -> '$1,234',  '(12' + ')' -> '(12)',  '5' + '%' -> '5%'."""
    merged = []
    for c in cells:
        if not c:
            continue
        if merged and merged[-1] in ("$", "(", "$(") :
            merged[-1] += c
        elif merged and c in (")", "%", ")%", "%)", "pts", "bps"):
            merged[-1] += c
        else:
            merged.append(c)
    return merged


def _is_numeric_table(rows):
    """A financial table has many cells containing digits; layout tables don't."""
    cells = [c for r in rows for c in r]
    if not cells:
        return False
    numeric = sum(bool(re.search(r"\d", c)) for c in cells)
    return numeric / len(cells) >= 0.3 and len(rows) >= 2


def html_to_text(html):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head", "title"]):
        tag.decompose()
    # Hidden XBRL header block in inline-XBRL filings
    for tag in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        tag.decompose()

    # Financial tables -> table_text; layout tables stay in the narrative.
    table_lines = []
    for table in soup.find_all("table"):
        if table.find_parent("table"):
            continue                       # nested; handled with its parent
        rows = []
        for tr in table.find_all("tr"):
            cells = _merge_cells([_cell_text(td) for td in tr.find_all(["td", "th"])])
            if cells:
                rows.append(cells)
        if _is_numeric_table(rows):
            table_lines.extend(" | ".join(r) for r in rows)
            table_lines.append("")         # blank line between tables
            table.decompose()

    # Put line breaks after block elements so inline <span>s are NOT split
    # into separate lines (get_text("\n") would break mid-sentence).
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_after("\n")
    for tag in soup.find_all(["td", "th"]):      # keep words in adjacent layout cells apart
        tag.insert_after(" ")
    narrative = soup.get_text("")
    return narrative, "\n".join(table_lines)


# ---------------------------------------------------------------------------
# 2. Text cleaning
# ---------------------------------------------------------------------------
def clean_text(text):
    text = unicodedata.normalize("NFKC", text)          # non-breaking spaces, ligatures, full-width chars
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = re.sub(r"[ \t]+", " ", text)                  # collapse spaces
    lines = [ln.strip() for ln in text.split("\n")]

    cleaned = []
    for ln in lines:
        if not ln:
            continue
        if re.fullmatch(r"(page\s*)?\d{1,3}(\s*of\s*\d{1,3})?", ln, re.I):   # page numbers
            continue
        if re.fullmatch(r"table of contents", ln, re.I):
            continue
        if re.fullmatch(r"[\W_]+", ln) and ln not in ("•", "▪"):          # lines of symbols only
            continue
        cleaned.append(ln)

    # Re-attach bullet markers that ended up on their own line.
    out = []
    for ln in cleaned:
        if out and out[-1] in ("•", "▪", "·", "-", "–"):
            out[-1] = "• " + ln
        else:
            out.append(ln)
    return "\n".join(out).strip()


# EDGAR wrapper lines at the top of every exhibit ("EX-99.1", "d82915dex991.htm",
# "Exhibit 99.1", "FOR IMMEDIATE RELEASE:") carry no content.
HEADER_JUNK = re.compile(
    r"^(ex-?99(\.\d)?\b.*|exhibit[\s-]*99(\.\d)?\b.{0,40}|[\w\-.]+\.html?|for immediate release:?|"
    r"news release|press release|news)$", re.I)


def strip_edgar_header(text, max_lines=12):
    lines = text.split("\n")
    i = 0
    while i < min(max_lines, len(lines)) and HEADER_JUNK.match(lines[i].strip()):
        i += 1
    return "\n".join(lines[i:])


TITLE_JUNK = re.compile(
    r"(\d{3}[\s)-]+\d{3}[\s-]+\d{4}|@|blvd\.?|\bstreet\b|\bavenue\b|^contacts?:?|investor relations|"
    r"communications|contact:?$|,\s*[A-Z]{2}\s+\d{5}(-\d{4})?\b|^\d{5}|corporation$|"
    r"exhibit\s*99|^news highlights|^trademarks? of)", re.I)

HEADLINE = re.compile(
    r"\b(reports?|announces?|delivers?|posts?|updates?|revises?|raises?|to acquire|completes?|"
    r"appoints?|names?|financial results)\b", re.I)


RESULTS_HEADLINE = re.compile(
    r"((?:[A-Z][\w.&,'-]*\s){1,5}(?:Reports?|Announces?|Delivers?|Posts?)\b[^\n•]{5,160}?"
    r"\b(?:Financial Results|Results|Guidance|Outlook))\b")


def extract_title(text):
    """Headline of the press release.

    1. A results headline anywhere in the head ("AMD Announces Preliminary Third
       Quarter 2022 Financial Results") - works even when the whole header was
       flattened into one line together with contact details.
    2. Otherwise the first short, non-boilerplate line (skipping addresses,
       phone numbers, e-mail contacts), preferring one with a headline verb.
    """
    head = text[:2500]
    m = RESULTS_HEADLINE.search(head)
    if m:
        # Prefer the whole line (keeps e.g. "... Results of Debt Tender Offers"),
        # unless that line is a flattened header block.
        line_start = head.rfind("\n", 0, m.start(1)) + 1
        line_end = head.find("\n", m.end(1))
        line = head[line_start:line_end if line_end != -1 else None].strip()
        return (line if len(line) < 250 else m.group(1).strip())[:250]
    lines = [ln for ln in text.split("\n")[:30]
             if 20 < len(ln) < 200 and not TITLE_JUNK.search(ln)]
    for ln in lines[:3]:
        if HEADLINE.search(ln):
            return ln[:250]
    return lines[0][:250] if lines else ""


# ---------------------------------------------------------------------------
# 3. Metadata: document type and reporting period
# ---------------------------------------------------------------------------
QUARTER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4}


def _year(y):
    y = int(y)
    return y + 2000 if y < 100 else y


def detect_period(filename, head):
    """Return (fiscal_quarter, fiscal_year, is_full_year) from filename or document head."""
    # "Fourth Quarter and Fiscal 2024", "second quarter of fiscal year 2023", "third-quarter 2022"
    m = re.search(r"\b(first|second|third|fourth)[\s-]+quarter\b(?:\s+(?:and\s+(?:full[\s-]+)?)?"
                  r"(?:of\s+)?(?:fiscal\s+)?(?:year\s+)?(?:fiscal\s+)?)?(?:FY\s*)?'?(20\d\d|\d\d)\b",
                  head, re.I)
    if m:
        return QUARTER_WORDS[m.group(1).lower()], _year(m.group(2)), False
    # "fiscal 2024 first quarter"
    m = re.search(r"\bfiscal\s+(?:year\s+)?(20\d\d)\s+(first|second|third|fourth)[\s-]+quarter", head, re.I)
    if m:
        return QUARTER_WORDS[m.group(2).lower()], int(m.group(1)), False
    # "Q4 FY24", "Q2 2023", "Q3 fiscal 2022" in the document head
    m = re.search(r"\bQ([1-4])\s*(?:FY|fiscal\s*)?\s*'?(20\d\d|\d\d)\b", head, re.I)
    if m:
        return int(m.group(1)), _year(m.group(2)), False
    # filename: q4fy21, q42020, q121, q2-2022, 2022q3
    f = filename.lower()
    m = (re.search(r"q([1-4])[-_]?fy[-_]?(\d{2,4})", f) or re.search(r"q([1-4])[-_]?(20\d\d)", f)
         or re.search(r"q([1-4])(\d{2})(?!\d)", f))
    if m:
        return int(m.group(1)), _year(m.group(2)), False
    m = re.search(r"(20\d\d)[-_]?q([1-4])", f)
    if m:
        return int(m.group(2)), int(m.group(1)), False
    # full-year only: "fiscal year 2023 results"
    m = re.search(r"\b(?:fiscal\s+(?:year\s+)?|full[\s-]+year\s+)(20\d\d)\b", head, re.I)
    if m:
        return None, int(m.group(1)), True
    return None, None, False


def classify_document(filename, description, title, head):
    """Rule-based document type. Order matters: most specific first.

    earnings_release       quarterly / annual results press release
    cfo_commentary         NVIDIA's CFO commentary accompanying the release
    earnings_presentation  slide deck text (AMD "FINANCIAL RESULTS" decks)
    guidance_update        mid-quarter outlook / guidance revision
    other                  M&A, debt offerings, management changes, dividends, ...
    """
    meta = f"{filename} {description}".lower()
    t = title.lower()
    h = head[:800].lower()
    if "cfo commentary" in meta or "cfocommentary" in meta or "cfo commentary" in h[:300]:
        return "cfo_commentary"
    if "slides" in meta or "this presentation contains" in h or re.match(
            r"^(amd )?financial results\b|^(first|second|third|fourth) quarter( and full year)? \d{4} financial results", t):
        return "earnings_presentation"
    if re.search(r"\b(tender offers?|senior notes|notes offering|debt)\b", t):
        return "other"
    if re.search(r"\b(updates?|revises?|raises?|lowers?)\b.{0,80}\b(guidance|outlook)\b|tracking above outlook", t):
        return "guidance_update"
    if re.search(r"\b(reports?|announces?|delivers?|posts?)\b.{0,120}\b(financial results|results|earnings)\b", t) \
            or re.search(r"\bquarter\b.{0,80}\bresults\b", t):
        return "earnings_release"
    return "other"


# ---------------------------------------------------------------------------
# 4. Duplicate and near-duplicate detection
# ---------------------------------------------------------------------------
def _shingles(text, k=5):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(max(len(words) - k + 1, 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def mark_duplicates(df, threshold=0.85):
    """Exact duplicates via SHA-256 of the cleaned text; near-duplicates via
    Jaccard similarity of 5-word shingles (only compared within the same company)."""
    df["text_hash"] = df["clean_text"].map(lambda t: hashlib.sha256(t.encode()).hexdigest())
    df["is_duplicate"] = df.duplicated("text_hash", keep="first")

    df["near_duplicate_of"] = ""
    df["near_duplicate_score"] = 0.0
    shingles = {i: _shingles(t) for i, t in df["clean_text"].items()}
    originals = df[~df["is_duplicate"]]            # exact copies are already handled
    for _, group in originals.sort_values("filing_date").groupby("ticker"):
        idx = list(group.index)
        for j, b in enumerate(idx):
            best, best_score = None, 0.0
            for a in idx[:j]:                  # only compare with earlier documents
                s = jaccard(shingles[a], shingles[b])
                if s > best_score:
                    best, best_score = a, s
            if best is not None and best_score >= threshold and not df.at[b, "is_duplicate"]:
                df.at[b, "near_duplicate_of"] = df.at[best, "filename"]
                df.at[b, "near_duplicate_score"] = round(best_score, 3)
    return df


# ---------------------------------------------------------------------------
# 5. Driver
# ---------------------------------------------------------------------------
def build_press_release_table(press_dir, metadata_csv):
    meta = pd.read_csv(metadata_csv)
    meta["local_name"] = meta["local_path"].map(lambda p: Path(str(p).replace("\\", "/")).name)
    meta = meta.drop_duplicates("local_name").set_index("local_name")

    rows = []
    for path in sorted(Path(press_dir).glob("*/*.htm*")):
        ticker = path.parent.name
        html = path.read_text(encoding="utf-8", errors="ignore")
        narrative, tables = html_to_text(html)
        text = strip_edgar_header(clean_text(narrative))
        table_text = clean_text(tables)
        head = text[:2000]
        title = extract_title(text)

        m = meta.loc[path.name] if path.name in meta.index else None
        # filename pattern: <filing_date>_<accession>_<original name>.htm
        parts = path.stem.split("_", 2)
        has_prefix = len(parts) > 2 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", parts[0])
        filing_date = m["filing_date"] if m is not None else (parts[0] if has_prefix else "")
        accession = m["accession_number"] if m is not None else (parts[1] if has_prefix else "")
        description = str(m["description"]) if m is not None else ""
        quarter, year, full_year = detect_period(path.name, title + "\n" + head)
        doc_type = classify_document(path.name, description, title, head)

        rows.append({
            "ticker": ticker,
            "filing_date": filing_date,
            "accession_number": accession,
            "exhibit_type": m["exhibit_type"] if m is not None else "",
            "filename": path.name,
            "source_url": m["source_url"] if m is not None else "",
            "in_metadata": m is not None,
            "doc_type": doc_type,
            # preliminary results are later replaced by final figures -> useful
            # test material for contradiction detection (requirement E)
            "is_preliminary": "preliminary" in title.lower(),
            "fiscal_quarter": quarter,
            "fiscal_year": year,
            "is_full_year": full_year,
            "title": title,
            "clean_text": text,
            "table_text": table_text,
            "text_length": len(text),
            "table_length": len(table_text),
        })

    df = pd.DataFrame(rows)
    df["fiscal_quarter"] = df["fiscal_quarter"].astype("Int64")
    df["fiscal_year"] = df["fiscal_year"].astype("Int64")
    return mark_duplicates(df)


if __name__ == "__main__":
    try:
        root = Path(__file__).resolve().parents[1]          # run as a script
    except NameError:
        root = Path(r"C:\Users\sudes\Desktop\FinDoc_AI")     # pasted into a notebook cell

    press_dir = root / "data" / "press_releases"
    metadata_csv = root / "data" / "metadata" / "earnings_releases_metadata.csv"
    out = root / "data" / "processed" / "press_releases" / "press_releases_cleaned.csv"

    df = build_press_release_table(press_dir, metadata_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print(f"Documents: {len(df)}   (not in metadata: {(~df.in_metadata).sum()})")
    print(pd.crosstab(df.ticker, df.doc_type, margins=True).to_string())
    er = df[(df.doc_type == "earnings_release") & ~df.is_duplicate]
    print(f"Earnings releases with detected period: {er.fiscal_quarter.notna().sum() + er.is_full_year.sum()} / {len(er)}"
          f"   (preliminary: {er.is_preliminary.sum()})")
    print(f"Exact duplicates: {df.is_duplicate.sum()}   Near-duplicates: {(df.near_duplicate_of != '').sum()}")
    print(f"Saved -> {out}")
