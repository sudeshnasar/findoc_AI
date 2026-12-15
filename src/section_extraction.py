"""
10-K section extraction for FinDoc AI.

Splits each cleaned 10-K into its SEC "Items" (Business, Risk Factors, MD&A, ...).

Why the previous version missed companies
------------------------------------------
1. It kept an Item only if its heading appeared at least twice (table of contents
   + body) and always took the 2nd occurrence.
   - TXN 10-Ks have no Item-based table of contents -> every heading appears once
     -> all TXN sections were dropped.
   - QCOM 2023 / MU 2024 have an extra broken heading ("Item 1\\nC\\n." = Item 1C
     split across lines) -> the 2nd "Item 1" was a table-of-contents line.
2. Intel does not use the standard Item layout at all. Its body uses its own
   headings ("Fundamentals of Our Business", "Management's Discussion and
   Analysis", "Risk Factors", ...) and the Items only appear in a
   "Form 10-K Cross-Reference Index" at the very end -> no INTC sections.

Fix
---
* Standard filings: collect every Item heading candidate, and for each Item pick
  the candidate followed by the LONGEST stretch of text before the next heading.
  Table-of-contents lines are followed by another heading within a few
  characters, so the real body heading always wins - whether it appears once
  (TXN), twice (most companies) or three times (QCOM 2023, MU 2024).
* Intel: map Intel's own top-level headings to the equivalent SEC Items.
"""

import re
import pandas as pd

# Items kept for the investigation platform (edit here to add e.g. 1C, 3, 8).
SELECTED_ITEMS = {
    "1": "Business",
    "1A": "Risk Factors",
    "2": "Properties",
    "5": "Market Information",
    "7": "Management Discussion and Analysis",
    "7A": "Market Risk",
    "9A": "Controls and Procedures",
    "10": "Corporate Governance",
}

MIN_SECTION_CHARS = 500

# Canonical order of 10-K Items, used to sanity-check the result.
ITEM_ORDER = ["1", "1A", "1B", "1C", "2", "3", "4", "5", "6", "7", "7A", "8",
              "9", "9A", "9B", "9C", "10", "11", "12", "13", "14", "15", "16"]

# "ITEM 1. Business" | "Item 1A.\nRisk Factors" | "Item 1\nC\n." | "ITEM 7A Quantitative..."
ITEM_HEADING = re.compile(
    r"(?im)^[ \t]*item[ \t]+(\d{1,2})"                       # Item number
    r"(?:[ \t]*\n?[ \t]*([A-C])(?=[ \t]*[.:\n]|[ \t]+[A-Z]))?"  # optional letter, may be on next line
    r"[ \t]*[.:\-–—]?[ \t]*(.*)$"                  # rest of the line (title, may be empty)
)


# ---------------------------------------------------------------------------
# Standard Item-based 10-Ks
# ---------------------------------------------------------------------------
def find_item_headings(text):
    """All plausible Item headings as (item, start, heading_line)."""
    found = []
    for m in ITEM_HEADING.finditer(text):
        item = (m.group(1) + (m.group(2) or "")).upper()
        rest = m.group(3).strip()
        # Skip in-text references that happen to start a line,
        # e.g. "Item 7 of this report discusses ..."
        if len(rest) > 150 or re.match(r"(?i)(of|in|and|to|for)\b", rest):
            continue
        if item not in ITEM_ORDER:
            continue
        found.append((item, m.start(), text[m.start():m.end()].strip()))
    return found


def extract_item_sections(text):
    """Return {item: (start, end, heading)} using the longest-gap rule."""
    headings = find_item_headings(text)
    if not headings:
        return {}

    starts = [h[1] for h in headings]
    best = {}
    for idx, (item, start, line) in enumerate(headings):
        nxt = starts[idx + 1] if idx + 1 < len(starts) else len(text)
        gap = nxt - start
        if item not in best or gap > best[item][1]:
            best[item] = (start, gap, line)

    # Body headings only, in document order; each section ends at the next one.
    chosen = sorted((s, item, line) for item, (s, _, line) in best.items())
    sections = {}
    for i, (start, item, line) in enumerate(chosen):
        end = chosen[i + 1][0] if i + 1 < len(chosen) else len(text)
        sections[item] = (start, end, line)
    return sections


# ---------------------------------------------------------------------------
# Intel: custom layout
# ---------------------------------------------------------------------------
# Intel's own top-level headings (from its table of contents) -> SEC Item.
# None = a boundary heading that is not one of the Items we keep.
# Item 1 (Business) is handled separately: Intel's business part opens with a
# different sub-heading each year and "Fundamentals of Our Business" is repeated
# as a running page header, so Item 1 = first opener below ... up to MD&A.
INTEL_BUSINESS_OPENERS = [
    "Introduction to Our Business",
    "Availability of Company Information",
    "A Year in Review",
    "Fundamental of Our Business",
]

INTEL_HEADINGS = {
    "Management's Discussion and Analysis": "7",
    "Other Key Information": None,
    "Risk Factors and Other Key Information": None,
    "Risk Factors": "1A",
    "Sales and Marketing": None,
    "Quantitative and Qualitative Disclosures About Market Risk": "7A",
    "Cybersecurity": "1C",
    "Properties": "2",
    "Market for Our Common Stock": "5",
    "Stock Performance Graph": None,
    "Issuer Purchases of Equity Securities": None,
    "Rule 10b5-1 Trading Arrangements": None,
    "Information About Our Executive Officers": "10",
    "Availability of Company Information": None,
    "Disclosure Pursuant to Section 13(r) of the Securities Exchange Act of 1934": None,
    "Financial Statements and Supplemental Details": "8",
    "Controls and Procedures": "9A",
    "Exhibits": None,
    "Form 10-K Cross-Reference Index": None,
}


def _apostrophes(s):
    return re.escape(s).replace("'", "['’]")


def extract_intel_sections(text):
    """Return {item: (start, end, heading)} for Intel's custom 10-K layout."""
    # The body starts after Intel's own table of contents, which ends right
    # before the "Forward-Looking Statements" heading.
    fls = re.search(r"(?m)^\s*Forward-Looking Statements\s*$", text)
    body_start = fls.end() if fls else 0

    # Intel repeats section titles in page footers ("MD&A\n47\nTable of Contents")
    # and in index pages ("Controls and Procedures\n114", "...\nPage\n114").
    # A real heading is NOT followed by a page number or "Page(s)".
    not_footer = r"(?!\n\s*(?:\d{1,3}|Pages?)\s*\n)"

    def first_heading(heading):
        pattern = re.compile(r"(?m)^[ \t]*" + _apostrophes(heading) + r"[ \t]*$" + not_footer)
        m = pattern.search(text, body_start)
        return m.start() if m else None

    positions = []
    for heading, item in INTEL_HEADINGS.items():
        pos = first_heading(heading)
        if pos is not None:
            positions.append((pos, heading, item))

    # Item 1: earliest business opener up to the MD&A heading; any other
    # boundary in between (e.g. "Availability of Company Information" in 2024)
    # belongs to the business part.
    mdna = next((p for p, h, _ in positions if h.startswith("Management")), None)
    openers = []
    for h in INTEL_BUSINESS_OPENERS:
        p = first_heading(h)
        if p is not None and (mdna is None or p < mdna):
            openers.append((p, h))
    if openers:
        biz_start, biz_heading = min(openers)
        positions = [x for x in positions if not (biz_start <= x[0] < (mdna or 0))]
        positions.append((biz_start, biz_heading, "1"))
    positions.sort()

    # The cross-reference index at the end is not part of the body.
    xref = [p for p, h, _ in positions if h == "Form 10-K Cross-Reference Index"]
    body_end = xref[0] if xref else len(text)

    sections = {}
    for i, (start, heading, item) in enumerate(positions):
        if start >= body_end:
            break
        end = positions[i + 1][0] if i + 1 < len(positions) else body_end
        if item and item not in sections:
            sections[item] = (start, end, heading)
    return sections


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def extract_sections(text, ticker):
    if ticker == "INTC":
        return extract_intel_sections(text)
    return extract_item_sections(text)


def build_sections_table(cleaned_df, selected_items=SELECTED_ITEMS, min_chars=MIN_SECTION_CHARS):
    rows = []
    for _, row in cleaned_df.iterrows():
        text = row["clean_text"]
        for item, (start, end, heading) in extract_sections(text, row["ticker"]).items():
            if item not in selected_items:
                continue
            section_text = text[start:end].strip()
            if len(section_text) < min_chars:
                continue
            rows.append({
                "ticker": row["ticker"],
                "report_year": row["report_year"],
                "filename": row["filename"],
                "item_number": item,
                "section_name": selected_items[item],
                "heading": heading,
                "section_text": section_text,
                "text_length": len(section_text),
                "start_char": start,   # traceability back to the full document
                "end_char": end,
            })
    return pd.DataFrame(rows)


def coverage_report(sections_df, selected_items=SELECTED_ITEMS):
    """Filings x Items table of section lengths (thousands of characters)."""
    pivot = sections_df.pivot_table(index="filename", columns="item_number",
                                    values="text_length", aggfunc="sum")
    cols = [i for i in ITEM_ORDER if i in pivot.columns]
    return (pivot[cols] / 1000).round(0)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    try:
        root = Path(__file__).resolve().parents[1]          # run as a script
    except NameError:
        root = Path(r"C:\Users\sudes\Desktop\FinDoc_AI")     # pasted into a notebook cell
    src = root / "data" / "extracted_text" / "annual_reports_cleaned.csv"
    out = root / "data" / "processed" / "annual_reports" / "annual_report_sections.csv"

    cleaned = pd.read_csv(src)
    sections = build_sections_table(cleaned)
    out.parent.mkdir(parents=True, exist_ok=True)
    sections.to_csv(out, index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print(f"Filings: {sections.filename.nunique()} / {cleaned.filename.nunique()}  "
          f"Sections: {len(sections)}")
    print(sections.groupby("ticker").filename.nunique().to_string())
    print(coverage_report(sections).fillna("-").to_string())
    print(f"Saved -> {out}", file=sys.stderr)
