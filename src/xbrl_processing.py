"""
XBRL financial facts processing for FinDoc AI.

Input : data/xbrl_data/<TICKER>/<TICKER>_companyfacts.json   (SEC "companyfacts" API)
Output: data/processed/xbrl_data/xbrl_facts.csv              (long format, one fact per row)
        data/processed/xbrl_data/xbrl_financials_wide.csv    (one row per company and period)

XBRL is already structured, so "cleaning" here means:
 1. Concept mapping  - the same metric uses different us-gaap tags across companies
                       and years (e.g. revenue = Revenues | RevenueFromContractWith... |
                       SalesRevenueNet). Each metric has a priority list of tags.
 2. De-duplication   - every later 10-Q/10-K repeats earlier periods as comparatives,
                       so one value appears 2-6 times. Keep one per (metric, period):
                       the most recently filed (= includes restatements). Whether the
                       value ever changed is recorded in `was_restated`.
 3. Period handling  - quarterly (3 months), year-to-date (6/9 months) and annual facts
                       are mixed. Fourth quarters are never reported directly:
                       Q4 = full year - 9-month YTD; cash-flow Q2/Q3 likewise from
                       the 6/9-month YTD values (flagged is_derived).
 4. Fiscal calendars - NVDA's year ends in January, MU's in August/September, AMAT's in
                       October ... Fiscal year/quarter are derived from each company's
                       own fiscal-year-end dates; real start/end dates are kept too.
 5. Filtering/units  - ~15 metrics out of 430-790 concepts, fiscal years in scope,
                       units USD / USD-per-share.

NOTE: the `fy`/`fp` fields in companyfacts describe the FILING a fact came from,
not the fact's own period (a 2024 10-K also reports 2022 and 2023 numbers), so
they are deliberately NOT used to label periods.
"""

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

FISCAL_YEARS = range(2020, 2026)          # fiscal years kept (documents cover 2021-2024)
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}

# metric -> (priority list of us-gaap tags, unit, kind)
#   kind "duration": income statement / cash flow (covers a span of time)
#   kind "instant" : balance sheet (value on a single date)
METRICS = {
    "revenue": (["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                 "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"], "USD", "duration"),
    "cost_of_revenue": (["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"], "USD", "duration"),
    "gross_profit": (["GrossProfit"], "USD", "duration"),
    "research_and_development": (["ResearchAndDevelopmentExpense",
                                  "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"], "USD", "duration"),
    "sga_expense": (["SellingGeneralAndAdministrativeExpense"], "USD", "duration"),
    "operating_income": (["OperatingIncomeLoss"], "USD", "duration"),
    "net_income": (["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"], "USD", "duration"),
    "eps_basic": (["EarningsPerShareBasic"], "USD/shares", "duration"),
    "eps_diluted": (["EarningsPerShareDiluted"], "USD/shares", "duration"),
    "operating_cash_flow": (["NetCashProvidedByUsedInOperatingActivities"], "USD", "duration"),
    "capital_expenditure": (["PaymentsToAcquirePropertyPlantAndEquipment",
                             "PaymentsToAcquireProductiveAssets"], "USD", "duration"),
    "total_assets": (["Assets"], "USD", "instant"),
    "total_liabilities": (["Liabilities"], "USD", "instant"),
    "stockholders_equity": (["StockholdersEquity",
                             "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "USD", "instant"),
    "liabilities_and_equity": (["LiabilitiesAndStockholdersEquity"], "USD", "instant"),
    "cash_and_equivalents": (["CashAndCashEquivalentsAtCarryingValue"], "USD", "instant"),
    "long_term_debt": (["LongTermDebtNoncurrent", "LongTermDebt"], "USD", "instant"),
}

# Per-share values cannot be summed, so Q4 is not derived for them.
NOT_ADDITIVE = {"eps_basic", "eps_diluted"}


# ---------------------------------------------------------------------------
# 1. Read raw facts
# ---------------------------------------------------------------------------
def _d(s):
    return date.fromisoformat(s)


def load_raw_facts(json_path):
    """All facts for the mapped tags, one row per reported value."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    gaap = data["facts"].get("us-gaap", {})
    rows = []
    for metric, (tags, unit, kind) in METRICS.items():
        for priority, tag in enumerate(tags):
            for f in gaap.get(tag, {}).get("units", {}).get(unit, []):
                if f.get("form") not in FORMS:
                    continue
                if kind == "duration" and "start" not in f:
                    continue
                rows.append({
                    "metric": metric, "tag": tag, "tag_priority": priority, "unit": unit, "kind": kind,
                    "start": _d(f["start"]) if "start" in f else None, "end": _d(f["end"]),
                    "value": f["val"], "accession": f["accn"], "form": f["form"], "filed": _d(f["filed"]),
                })
    return pd.DataFrame(rows), data.get("entityName", ""), data.get("cik", "")


# ---------------------------------------------------------------------------
# 2. Fiscal calendar
# ---------------------------------------------------------------------------
def fiscal_year_ends(raw):
    """Fiscal-year-end dates = end dates of ~1-year revenue/net income periods."""
    dur = raw[(raw.kind == "duration") & raw.metric.isin(["revenue", "net_income"])]
    days = (pd.to_datetime(dur.end) - pd.to_datetime(dur.start)).dt.days
    ends = sorted(set(dur[(days > 350) & (days < 380)].end))
    # extend one year beyond the last annual report (current, unfinished fiscal year)
    if ends:
        ends.append(ends[-1] + timedelta(days=364))
    return ends


def fiscal_year_of(fy_end):
    """Companies name a fiscal year after the calendar year in which it ends
    (NVIDIA FY2024 ended 28 Jan 2024). A 52/53-week year ending in the first
    days of January still belongs to the previous year."""
    return fy_end.year - 1 if (fy_end.month == 1 and fy_end.day <= 10) else fy_end.year


def label_period(end, fy_ends):
    """(fiscal_year, fiscal_quarter) of a period ending on `end`."""
    for i, fy_end in enumerate(fy_ends):
        if end <= fy_end + timedelta(days=5):
            prev_end = fy_ends[i - 1] if i > 0 else fy_end - timedelta(days=364)
            quarter = max(1, min(4, round((end - prev_end).days / 91)))
            return fiscal_year_of(fy_end), quarter
    return None, None


def period_type(start, end):
    if start is None:
        return "instant"
    days = (end - start).days
    if 80 <= days <= 100:
        return "quarter"
    if 170 <= days <= 190:
        return "ytd_6m"
    if 260 <= days <= 285:
        return "ytd_9m"
    if 350 <= days <= 380:
        return "annual"
    return "other"


# ---------------------------------------------------------------------------
# 3. De-duplicate and choose the best tag per period
# ---------------------------------------------------------------------------
def deduplicate(raw):
    """One value per (metric, start, end).

    * between tags: the highest-priority tag that reports the period wins
    * within a tag: the most recently filed value wins (captures restatements)
    """
    raw = raw.copy()
    key = ["metric", "start", "end"]
    best_prio = raw.groupby(key, dropna=False)["tag_priority"].transform("min")
    raw = raw[raw.tag_priority == best_prio]

    stats = raw.groupby(key, dropna=False).agg(n_reports=("value", "size"),
                                               n_distinct=("value", "nunique")).reset_index()
    latest = raw.sort_values("filed").groupby(key, dropna=False).tail(1)
    out = latest.merge(stats, on=key, how="left")
    out["was_restated"] = out.n_distinct > 1
    return out.drop(columns=["n_distinct", "tag_priority"])


# ---------------------------------------------------------------------------
# 4. Derive missing values
# ---------------------------------------------------------------------------
def derive_quarters(df):
    """Fill discrete quarters that are only reported cumulatively.

    Income statements report Q1-Q3 directly, but Q4 only inside the annual total.
    Cash-flow statements report only year-to-date figures (3, 6, 9, 12 months).
    For additive duration metrics, missing quarters are derived from the
    cumulative values of the same fiscal year:
        Q2 = ytd_6m - Q1      Q3 = ytd_9m - ytd_6m      Q4 = annual - ytd_9m
    Derived rows are flagged with is_derived / derivation.
    """
    steps = [  # (quarter, cumulative-to period, cumulative-from period or Q1)
        (2, "ytd_6m", "q1"),
        (3, "ytd_9m", "ytd_6m"),
        (4, "annual", "ytd_9m"),
    ]
    new = []
    for (metric, fy), g in df[df.kind == "duration"].groupby(["metric", "fiscal_year"]):
        if metric in NOT_ADDITIVE:
            continue
        quarters = g[g.period_type == "quarter"]
        have_q = set(quarters.fiscal_quarter)
        q1 = quarters[quarters.fiscal_quarter == 1]
        cum = {pt: g[g.period_type == pt] for pt in ("ytd_6m", "ytd_9m", "annual")}
        cum["q1"] = q1
        fy_start = q1.start.iloc[0] if not q1.empty else None
        for quarter, to_pt, from_pt in steps:
            if quarter in have_q or cum[to_pt].empty or cum[from_pt].empty:
                continue
            hi, lo = cum[to_pt].iloc[0], cum[from_pt].iloc[0]
            if hi.start != lo.start or (fy_start is not None and hi.start != fy_start):
                continue                    # both must be cumulative from the fiscal year start
            row = hi.copy()
            row["start"] = lo.end + timedelta(days=1)
            row["value"] = hi.value - lo.value
            row["period_type"] = "quarter"
            row["fiscal_quarter"] = quarter
            row["is_derived"] = True
            row["derivation"] = f"{to_pt} - {'Q1' if from_pt == 'q1' else from_pt}"
            new.append(row)
    return pd.concat([df, pd.DataFrame(new)], ignore_index=True) if new else df


def derive_from_formula(df, target, formula, needed, kind):
    """Add `target` where a company never/does not report it, e.g.
    total_liabilities = liabilities_and_equity - stockholders_equity."""
    key = ["start", "end"] if kind == "duration" else ["end"]
    have = set(map(tuple, df[df.metric == target][key].astype(str).values))
    parts = {m: df[df.metric == m].set_index(key) for m in needed}
    common = set.intersection(*(set(p.index) for p in parts.values())) if parts else set()
    new = []
    for k in common:
        k_t = k if isinstance(k, tuple) else (k,)
        if tuple(map(str, k_t)) in have:
            continue
        vals = {m: parts[m].loc[k] for m in needed}
        if any(isinstance(v, pd.DataFrame) for v in vals.values()):
            continue
        base = vals[needed[0]].copy()
        base["metric"] = target
        base["value"] = formula(*(vals[m].value for m in needed))
        base["tag"] = f"derived: {target}"
        base["is_derived"] = True
        base["derivation"] = formula.__doc__
        for name, v in zip(key, k_t):
            base[name] = v
        new.append(base)
    return pd.concat([df, pd.DataFrame(new)], ignore_index=True) if new else df


def _liabilities(le, eq):
    """liabilities_and_equity - stockholders_equity"""
    return le - eq


def _gross_profit(rev, cost):
    """revenue - cost_of_revenue"""
    return rev - cost


# ---------------------------------------------------------------------------
# 5. Driver
# ---------------------------------------------------------------------------
def process_company(json_path, ticker):
    raw, entity, cik = load_raw_facts(json_path)
    if raw.empty:
        return pd.DataFrame()
    fy_ends = fiscal_year_ends(raw)
    df = deduplicate(raw)

    df["period_type"] = [period_type(s, e) for s, e in zip(df.start, df.end)]
    labels = [label_period(e, fy_ends) for e in df.end]
    df["fiscal_year"] = [l[0] for l in labels]
    df["fiscal_quarter"] = [l[1] for l in labels]
    df["is_derived"] = False
    df["derivation"] = ""

    # Keep quarters, annual figures, year-to-date values (needed to derive
    # missing quarters) and balance-sheet dates.
    df = df[df.period_type.isin(["quarter", "annual", "ytd_6m", "ytd_9m", "instant"])]
    df = df[df.fiscal_year.isin(FISCAL_YEARS)]

    df = derive_quarters(df)
    df = df[~df.period_type.isin(["ytd_6m", "ytd_9m"])]
    df = derive_from_formula(df, "total_liabilities", _liabilities,
                             ["liabilities_and_equity", "stockholders_equity"], "instant")
    df = derive_from_formula(df, "gross_profit", _gross_profit,
                             ["revenue", "cost_of_revenue"], "duration")

    df.loc[df.period_type == "annual", "fiscal_quarter"] = pd.NA
    df.insert(0, "ticker", ticker)
    df.insert(1, "entity_name", entity)
    df.insert(2, "cik", cik)
    return df


def build_xbrl_tables(xbrl_dir):
    frames = [process_company(p, p.parent.name) for p in sorted(Path(xbrl_dir).glob("*/*_companyfacts.json"))]
    facts = pd.concat(frames, ignore_index=True)
    facts = facts.rename(columns={"start": "period_start", "end": "period_end", "form": "source_form",
                                  "filed": "filed_date", "tag": "original_tag"})
    facts["fiscal_quarter"] = facts["fiscal_quarter"].astype("Int64")
    facts["fiscal_year"] = facts["fiscal_year"].astype("Int64")
    facts["n_reports"] = facts["n_reports"].fillna(0).astype(int)
    facts["was_restated"] = facts["was_restated"].fillna(False).astype(bool)
    facts["source_url"] = facts.apply(_filing_url, axis=1)
    cols = ["ticker", "entity_name", "metric", "value", "unit", "period_type", "period_start", "period_end",
            "fiscal_year", "fiscal_quarter", "source_form", "accession", "filed_date", "source_url",
            "original_tag", "is_derived", "derivation", "n_reports", "was_restated"]
    facts = facts[cols].sort_values(["ticker", "metric", "period_end", "period_type"]).reset_index(drop=True)

    # Wide table: one row per company / fiscal period / period type
    wide = facts[facts.period_type.isin(["quarter", "annual"])].pivot_table(
        index=["ticker", "fiscal_year", "fiscal_quarter", "period_type", "period_end"],
        columns="metric", values="value", aggfunc="first", dropna=False).reset_index()
    wide = wide.dropna(subset=[c for c in wide.columns if c in METRICS or c == "gross_profit"], how="all")
    bs = facts[facts.period_type == "instant"].pivot_table(
        index=["ticker", "period_end"], columns="metric", values="value", aggfunc="first").reset_index()
    wide = wide.drop(columns=[c for c in bs.columns if c in wide.columns and c not in ("ticker", "period_end")])
    wide = wide.merge(bs, on=["ticker", "period_end"], how="left")
    return facts, wide


def _filing_url(row):
    """EDGAR filing index for the accession number (traceable source reference)."""
    acc = str(row["accession"])
    if not acc or acc == "nan":
        return ""
    cik = int(row["cik"])               # company CIK (the accession prefix may be a filing agent)
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{acc}-index.htm"


if __name__ == "__main__":
    try:
        root = Path(__file__).resolve().parents[1]          # run as a script
    except NameError:
        root = Path(r"C:\Users\sudes\Desktop\FinDoc_AI")     # pasted into a notebook cell

    xbrl_dir = root / "data" / "xbrl_data"
    out_dir = root / "data" / "processed" / "xbrl_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    facts, wide = build_xbrl_tables(xbrl_dir)
    facts.to_csv(out_dir / "xbrl_facts.csv", index=False, encoding="utf-8-sig")
    wide.to_csv(out_dir / "xbrl_financials_wide.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    print(f"Facts: {len(facts)}   derived: {facts.is_derived.sum()}   restated: {facts.was_restated.sum()}")
    q = facts[(facts.period_type == "quarter")]
    print("\nQuarters per company and metric:")
    print(q.pivot_table(index="ticker", columns="metric", values="value", aggfunc="count").fillna(0).astype(int).to_string())
    print(f"\nSaved -> {out_dir}")
