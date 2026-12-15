"""
Natural language inference / contradiction detection  (requirement C, task 2; used by E and F).

Given a PREMISE (evidence from a document) and a HYPOTHESIS (a claim), decide:
    entailment     the evidence supports the claim
    contradiction  the evidence says the claim is false
    neutral        the evidence does not decide the claim

Why this matters for the project: requirement E asks to separate GENUINE contradictions from
differences in period, entity, scope or terminology. In NLI terms, a claim about a different
period / company / metric than the evidence is NEUTRAL, not a contradiction. Generic NLI models
are known to confuse the two, especially with numbers. The test sets below measure exactly that.

Test sets
  A. financial_pairs  (automatic, labels correct by construction)
     Premise  = an extracted 'reports_metric' evidence sentence whose value was VERIFIED against
                XBRL, prefixed with its document context ("NVIDIA earnings release for the third
                quarter of fiscal 2024: ...").
     Hypotheses generated from the verified fact:
       entailment     same fact, same format            | same fact, reformatted ($18.12 billion
                                                          -> $18,120 million) or rounded ("about $18.1 billion")
       contradiction  value changed by 15-60 % (up or down)
       neutral        other period  | other company  | other metric   (the period/entity/scope cases of E)
     Split by company for fine-tuning: train NVDA, INTC, AVGO, AMAT  |  test AMD, MU, QCOM, TXN.
  B. handwritten_pairs  (36 pairs, 12 per label) - qualitative, non-numeric statements
     (acquisition completed vs terminated, margin up vs down, segment vs total, GAAP vs non-GAAP).
     Checks that the models also handle language, not only numbers.

Models
  majority          most frequent label
  lexical           word overlap + number matching heuristic (no linguistic structure)
  rules             slot-based checker: parse company / period / metric / amounts from both texts
                    (retrieval.parse_query + NER money parser); mismatch -> neutral, value mismatch ->
                    contradiction. Strong on templated numeric pairs, blind to language.
  deberta_zero      DeBERTa-v3-base trained on MNLI + FEVER + ANLI (184M), used as is
  deberta_ft        the same model FINE-TUNED on the training companies' financial pairs
  hybrid            transformer + numeric guard: rules decide when amounts and slots can be parsed,
                    the transformer decides otherwise (the design used by modules E and F)

Architecture choice: NLI needs the premise and hypothesis to attend to EACH OTHER (word-level
alignment of "terminated" vs "completed", "$18.12 billion" vs "$18,120 million"), so a
cross-encoder (both texts in one input, [CLS] p [SEP] h [SEP]) is used rather than comparing two
separately-computed embeddings. DeBERTa-v3 adds disentangled attention (content and relative
position separately), which is strong on NLI benchmarks; 'base' size is the largest that is
practical on a CPU.
"""

import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
OUT_DIR = ROOT / "evaluation" / "nli"
DATA_PATH = ROOT / "data" / "nli" / "financial_pairs.csv"
MODEL_DIR = ROOT / "models" / "nli_deberta_ft"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
LABELS = ["entailment", "neutral", "contradiction"]          # order of the model's output head
TRAIN_COMPANIES = {"NVDA", "INTC", "AVGO", "AMAT"}
TEST_COMPANIES = {"AMD", "MU", "QCOM", "TXN"}

NAMES = {"NVDA": "NVIDIA", "INTC": "Intel", "AMD": "AMD", "AMAT": "Applied Materials", "AVGO": "Broadcom",
         "MU": "Micron", "QCOM": "Qualcomm", "TXN": "Texas Instruments"}
METRIC_TEXT = {"revenue": "revenue", "net_income": "net income", "operating_income": "operating income"}
LOSS_TEXT = {"net_income": "net loss", "operating_income": "operating loss"}
DOC_TEXT = {"10-K": "annual report (10-K)", "earnings_release": "earnings release",
            "cfo_commentary": "CFO commentary", "earnings_presentation": "earnings presentation",
            "guidance_update": "guidance update", "other": "press release"}
QWORD = {1: "first", 2: "second", 3: "third", 4: "fourth"}


# ---------------------------------------------------------------------------
# A. Financial pairs from verified extractions
# ---------------------------------------------------------------------------
def period_text(p):
    m = re.match(r"FY(\d{4})(?:Q(\d))?", p)
    if not m:
        return p
    return f"the {QWORD[int(m.group(2))]} quarter of fiscal {m.group(1)}" if m.group(2) else f"fiscal {m.group(1)}"


def money_text(v, style="billions"):
    v = abs(v)
    if style == "millions" or v < 1e9:
        return f"${v / 1e6:,.0f} million"
    if style == "about":
        return f"about ${v / 1e9:.1f} billion"
    return f"${v / 1e9:.2f} billion"


def claim(ticker, metric, period, value, style="billions"):
    if value < 0:
        return f"{NAMES[ticker]} reported an {LOSS_TEXT[metric]} of {money_text(value, style)} for {period_text(period)}." \
            if LOSS_TEXT[metric].startswith("o") else \
            f"{NAMES[ticker]} reported a {LOSS_TEXT[metric]} of {money_text(value, style)} for {period_text(period)}."
    owner = NAMES[ticker] + ("'" if NAMES[ticker].endswith("s") else "'s")
    return f"{owner} {METRIC_TEXT[metric]} for {period_text(period)} was {money_text(value, style)}."


def _other_period(p, rng):
    m = re.match(r"FY(\d{4})(?:Q(\d))?", p)
    y, q = int(m.group(1)), m.group(2)
    if q:
        return f"FY{y}Q{rng.choice([x for x in range(1, 5) if x != int(q)])}"
    return f"FY{rng.choice([x for x in range(2021, 2025) if x != y])}"


def build_financial_pairs(seed=42):
    """Premise/hypothesis pairs from extracted metric relations that match XBRL."""
    import sqlite3
    from entity_relation_extraction import DB_PATH, find_periods, validate_against_xbrl
    from retrieval import parse_query
    rng = random.Random(seed)
    v = validate_against_xbrl()
    v = v[v.matches]
    con = sqlite3.connect(DB_PATH)
    rel = pd.read_sql_query("SELECT r.relation_id, r.subject, r.evidence, r.attributes, d.doc_type, d.fiscal_year, "
                            "d.fiscal_quarter FROM relations r JOIN documents d USING(doc_id)", con)
    con.close()
    rel = rel[rel.relation_id.isin(v.relation_id)].drop_duplicates("evidence")
    rows = []
    for r in rel.itertuples():
        a = json.loads(r.attributes)
        t, metric, period, value = r.subject, a["metric"], a["period"], a["value"]
        doc_period = f"FY{int(r.fiscal_year)}" + (f"Q{int(r.fiscal_quarter)}" if pd.notna(r.fiscal_quarter) else "")
        sentence = re.sub(r"\s+", " ", r.evidence).strip(" •▪")
        premise = f"{NAMES[t]} {DOC_TEXT.get(r.doc_type, 'document')} for {period_text(doc_period)}: {sentence}"
        p_periods = {p[3] for p in find_periods(premise)}
        p_info = parse_query(premise)
        base = {"premise": premise, "ticker": t, "relation_id": r.relation_id,
                "split": "train" if t in TRAIN_COMPANIES else "test"}
        # entailment
        rows.append({**base, "hypothesis": claim(t, metric, period, value), "label": "entailment", "kind": "same_fact"})
        style = "millions" if abs(value) >= 1e9 and rng.random() < 0.5 else "about"
        if abs(value) >= 1e9:
            rows.append({**base, "hypothesis": claim(t, metric, period, value, style), "label": "entailment",
                         "kind": f"reformatted_{style}"})
        # contradiction: value off by 15-60 %
        for direction in (1, -1):
            factor = 1 + direction * rng.uniform(0.15, 0.6)
            rows.append({**base, "hypothesis": claim(t, metric, period, value * factor), "label": "contradiction",
                         "kind": "value_up" if direction > 0 else "value_down"})
        # neutral: other period / company / metric (not mentioned in the premise)
        for _ in range(10):
            op = _other_period(period, rng)
            if op not in p_periods and op.split("Q")[0] not in p_periods:
                rows.append({**base, "hypothesis": claim(t, metric, op, value), "label": "neutral",
                             "kind": "other_period"})
                break
        others = [c for c in NAMES if c != t and c not in p_info["companies"]]
        rows.append({**base, "hypothesis": claim(rng.choice(others), metric, period, value), "label": "neutral",
                     "kind": "other_company"})
        other_metrics = [m for m in METRIC_TEXT if m != metric and m not in p_info["metrics"]
                         and not (m == "net_income" and "earnings" in premise.lower())]
        if other_metrics and value > 0:
            rows.append({**base, "hypothesis": claim(t, rng.choice(other_metrics), period, value), "label": "neutral",
                         "kind": "other_metric"})
    df = pd.DataFrame(rows)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------------------
# B. Hand-written qualitative pairs
# ---------------------------------------------------------------------------
TOWER = ("In 2023, we mutually agreed with Tower Semiconductor to terminate the agreement to acquire Tower due to "
         "our inability to obtain regulatory approvals in a timely manner.")
HANDWRITTEN = [
    # entailment
    (TOWER, "Intel's planned acquisition of Tower Semiconductor did not go through.", "entailment"),
    ("AMD completed the acquisition of Xilinx in February 2022.", "AMD now owns Xilinx.", "entailment"),
    ("Revenue was a record, driven by strong demand for our data center products.",
     "Data center demand contributed to the record revenue.", "entailment"),
    ("Gross margin decreased primarily due to lower revenue and higher inventory reserves.",
     "Inventory reserves weighed on gross margin.", "entailment"),
    ("We rely on third-party foundries such as TSMC to manufacture our products.",
     "The company does not make all of its products in its own factories.", "entailment"),
    ("Micron's results were affected by significant declines in memory pricing during fiscal 2023.",
     "Memory prices fell in fiscal 2023.", "entailment"),
    ("Broadcom completed its acquisition of VMware on November 22, 2023.",
     "Broadcom closed the VMware deal in late 2023.", "entailment"),
    ("The U.S. government imposed new license requirements on exports of our A100 and H100 products to China.",
     "Some NVIDIA products now need an export license to be shipped to China.", "entailment"),
    ("Patrick Gelsinger was appointed Chief Executive Officer effective February 15, 2021.",
     "Gelsinger became CEO in 2021.", "entailment"),
    ("Revenue decreased 12.5% compared with the prior year due to weaker industrial demand.",
     "Revenue fell year over year.", "entailment"),
    ("Handset revenue declined as consumer demand for smartphones weakened.",
     "Weaker smartphone demand hurt handset revenue.", "entailment"),
    ("Applied Materials returned $5.3 billion to shareholders through share repurchases and dividends.",
     "Applied Materials paid money back to its shareholders.", "entailment"),
    # contradiction
    (TOWER, "Intel successfully completed its acquisition of Tower Semiconductor in 2023.", "contradiction"),
    ("Gross margin decreased primarily due to lower revenue and higher inventory reserves.",
     "Gross margin improved thanks to higher revenue.", "contradiction"),
    ("Revenue decreased 15% year over year due to lower PC demand.", "Revenue grew year over year.", "contradiction"),
    ("NVIDIA terminated the Arm share purchase agreement due to significant regulatory challenges.",
     "NVIDIA completed the purchase of Arm.", "contradiction"),
    ("We manufacture the majority of our products in our own fabrication facilities.",
     "The company outsources almost all of its chip production.", "contradiction"),
    ("Demand for our AI accelerators exceeded supply throughout the year.",
     "Supply of AI accelerators exceeded demand for the whole year.", "contradiction"),
    ("Micron reported a net loss for fiscal 2023.", "Micron was profitable in fiscal 2023.", "contradiction"),
    ("The company did not repurchase any shares during the quarter.",
     "The company bought back shares during the quarter.", "contradiction"),
    ("Bob Swan stepped down as CEO and was succeeded by Pat Gelsinger.",
     "Bob Swan remained CEO after Gelsinger's appointment.", "contradiction"),
    ("Operating expenses increased due to higher compensation and headcount.",
     "Operating expenses fell because of lower headcount.", "contradiction"),
    ("Our inventory levels declined during the year as we reduced production.",
     "Inventory levels rose during the year.", "contradiction"),
    ("Broadcom expects fiscal 2024 revenue of approximately $50 billion.",
     "Broadcom expects fiscal 2024 revenue of about $40 billion.", "contradiction"),
    # neutral: period, entity, scope, terminology differences and unrelated facts
    ("Intel's revenue was $54.2 billion in 2023.", "Intel's revenue was $63.1 billion in 2022.", "neutral"),
    ("AMD's data center segment revenue grew 7% in 2023.", "AMD's total revenue grew 7% in 2023.", "neutral"),
    ("Revenue was a record $18.12 billion, up 206% from a year ago.", "Gaming revenue was $2.86 billion.", "neutral"),
    ("Micron's revenue for fiscal Q1 2025 was $8.71 billion.", "Micron's revenue for fiscal Q4 2024 was $7.75 billion.",
     "neutral"),
    ("Qualcomm's non-GAAP EPS was $2.75 for the quarter.", "Qualcomm's GAAP EPS was $2.02 for the quarter.", "neutral"),
    ("NVIDIA's revenue rose sharply in fiscal 2024.", "AMD's revenue rose sharply in fiscal 2024.", "neutral"),
    ("We rely on TSMC to manufacture our GPUs.", "TSMC is the world's largest contract chip manufacturer.", "neutral"),
    ("Texas Instruments is building new 300-millimeter fabs in Sherman, Texas.",
     "Texas Instruments' revenue increased in 2022.", "neutral"),
    ("Broadcom completed its acquisition of VMware in November 2023.", "VMware's revenue grew in 2022.", "neutral"),
    ("Semiconductor Systems revenue declined in fiscal 2023.", "Total company revenue declined in fiscal 2023.",
     "neutral"),
    ("Intel recorded restructuring charges in 2022.", "Intel's headcount increased in 2022.", "neutral"),
    ("Operating margin was 30% on a non-GAAP basis.", "Operating margin was 22% on a GAAP basis.", "neutral"),
]


def handwritten_pairs():
    return pd.DataFrame(HANDWRITTEN, columns=["premise", "hypothesis", "label"]).assign(kind="handwritten")


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def _amounts(text):
    from entity_relation_extraction import MONEY_RE, SCALE
    out = []
    for m in MONEY_RE.finditer(text):
        digits = m.group(1).replace(",", "")
        scale = SCALE.get((m.group(2) or "").lower(), 1.0)
        dec = len(digits.split(".")[1]) if "." in digits else 0
        out.append((float(digits) * scale, 0.5 * 10 ** (-dec) * scale))     # value, rounding tolerance
    return out


def _same_amount(a, b):
    return abs(a[0] - b[0]) <= a[1] + b[1] + 0.005 * max(abs(a[0]), abs(b[0]))


def lexical_predict(premise, hypothesis):
    """Word overlap + number matching, no structure."""
    tok = lambda s: set(re.findall(r"[a-z]+", s.lower())) - {"the", "of", "a", "an", "for", "was", "in", "s"}
    overlap = len(tok(premise) & tok(hypothesis)) / max(1, len(tok(hypothesis)))
    hp, pp = _amounts(hypothesis), _amounts(premise)
    if hp and pp:
        if all(any(_same_amount(h, p) for p in pp) for h in hp):
            return "entailment" if overlap >= 0.5 else "neutral"
        return "contradiction" if overlap >= 0.5 else "neutral"
    if overlap >= 0.7:
        return "entailment"
    return "neutral"


NEGATION = re.compile(r"\b(not|no|never|did not|didn't|terminat\w*|declin\w*|decreas\w*|fell|lower|loss)\b", re.I)


def rules_predict(premise, hypothesis):
    """Slot checker: company / period / metric must match, then compare amounts. Returns None when
    the hypothesis has no amount (nothing to check)."""
    from entity_relation_extraction import find_periods
    from retrieval import parse_query
    hq, pq = parse_query(hypothesis), parse_query(premise)
    h_amt, p_amt = _amounts(hypothesis), _amounts(premise)
    if not h_amt:
        return None
    if hq["companies"] and pq["companies"] and not set(hq["companies"]) & set(pq["companies"]):
        return "neutral"
    hp = {p[3] for p in find_periods(hypothesis)}
    pp = {p[3] for p in find_periods(premise)}
    if hp and pp and not (hp & pp or {p.split("Q")[0] for p in hp} & pp and not any("Q" in p for p in hp)):
        return "neutral"
    if hq["metrics"] and pq["metrics"] and not set(hq["metrics"]) & set(pq["metrics"]):
        return "neutral"
    if re.search(r"non-gaap", hypothesis, re.I) != re.search(r"non-gaap", premise, re.I) and \
            re.search(r"\bgaap\b", premise + hypothesis, re.I):
        return "neutral"
    if not p_amt:
        return "neutral"
    return "entailment" if any(_same_amount(h, p) for h in h_amt for p in p_amt) else "contradiction"


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------
class NLIModel:
    def __init__(self, path=NLI_MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        labels = [self.model.config.id2label[i].lower() for i in range(len(LABELS))]
        assert labels == LABELS, labels

    def probs(self, premises, hypotheses, batch_size=16, max_len=256):
        out = []
        with self.torch.no_grad():
            for s in range(0, len(premises), batch_size):
                enc = self.tok(list(premises[s:s + batch_size]), list(hypotheses[s:s + batch_size]),
                               return_tensors="pt", padding=True, truncation=True, max_length=max_len)
                out.append(self.model(**enc).logits.softmax(-1).numpy())
        return np.vstack(out)

    def predict(self, premises, hypotheses, **kw):
        p = self.probs(premises, hypotheses, **kw)
        return [LABELS[i] for i in p.argmax(1)], p


def fine_tune(train, epochs=2, lr=2e-5, batch_size=8, max_len=192, seed=42, save_to=MODEL_DIR, verbose=True):
    import torch
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    random.seed(seed)
    nli = NLIModel(NLI_MODEL)
    model, tok = nli.model, nli.tok
    model.train()
    y = torch.tensor([LABELS.index(l) for l in train.label])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(train) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    t0 = time.time()
    for ep in range(epochs):
        order = torch.randperm(len(train)).tolist()
        total = 0.0
        for k, s in enumerate(range(0, len(train), batch_size)):
            ix = order[s:s + batch_size]
            enc = tok([train.premise.iat[i] for i in ix], [train.hypothesis.iat[i] for i in ix],
                      return_tensors="pt", padding=True, truncation=True, max_length=max_len)
            loss = model(**enc, labels=y[ix]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item() * len(ix)
            if verbose and k % 25 == 0:
                print(f"  epoch {ep + 1} step {k}/{(len(train) + batch_size - 1) // batch_size}  "
                      f"loss {loss.item():.3f}  {time.time() - t0:.0f}s")
        if verbose:
            print(f"  epoch {ep + 1}: mean loss {total / len(train):.4f}")
    model.eval()
    if save_to:
        Path(save_to).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_to)
        tok.save_pretrained(save_to)
    return nli, time.time() - t0


def hybrid_predict(premises, hypotheses, transformer_preds):
    """Numeric guard: where the rules can check amounts and slots they decide, else the transformer."""
    out = []
    for p, h, t in zip(premises, hypotheses, transformer_preds):
        r = rules_predict(p, h)
        out.append(r if r is not None else t)
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def metrics(y, p):
    from sklearn.metrics import accuracy_score, f1_score
    return {"accuracy": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, labels=LABELS, average="macro", zero_division=0), 4),
            "contradiction_f1": round(f1_score(y, p, labels=["contradiction"], average="macro", zero_division=0), 4)}


def evaluate(finetune=True, max_test=None):
    fin = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else build_financial_pairs()
    train = fin[fin.split == "train"].reset_index(drop=True)
    test = fin[fin.split == "test"].reset_index(drop=True)
    if max_test:
        test = test.sample(min(max_test, len(test)), random_state=0).reset_index(drop=True)
    hand = handwritten_pairs()
    print(f"financial pairs: train {len(train)} ({sorted(TRAIN_COMPANIES)}), test {len(test)} "
          f"({sorted(TEST_COMPANIES)}); handwritten {len(hand)}")
    print("test labels:", test.label.value_counts().to_dict())
    sets = {"financial_test": test, "handwritten": hand}
    preds = {name: {} for name in sets}
    timing = {}
    for name, d in sets.items():
        preds[name]["majority"] = [train.label.mode()[0]] * len(d)
        preds[name]["lexical"] = [lexical_predict(p, h) for p, h in zip(d.premise, d.hypothesis)]
        preds[name]["rules"] = [rules_predict(p, h) or "neutral" for p, h in zip(d.premise, d.hypothesis)]
    zero = NLIModel(NLI_MODEL)
    for name, d in sets.items():
        t = time.time()
        preds[name]["deberta_zero"], _ = zero.predict(d.premise.tolist(), d.hypothesis.tolist())
        timing[f"deberta_zero_{name}"] = (time.time() - t) / len(d)
        preds[name]["hybrid_zero"] = hybrid_predict(d.premise, d.hypothesis, preds[name]["deberta_zero"])
    del zero
    train_seconds = None
    if finetune:
        ft, train_seconds = fine_tune(train)
        for name, d in sets.items():
            preds[name]["deberta_ft"], _ = ft.predict(d.premise.tolist(), d.hypothesis.tolist())
            preds[name]["hybrid_ft"] = hybrid_predict(d.premise, d.hypothesis, preds[name]["deberta_ft"])
    results = {name: {m: metrics(sets[name].label, p) for m, p in preds[name].items()} for name in sets}
    # per-kind accuracy on the financial test set: does the model call a period/entity change a contradiction?
    kinds = {}
    for m, p in preds["financial_test"].items():
        d = test.assign(pred=p)
        kinds[m] = d.groupby("kind").apply(lambda g: round(float((g.pred == g.label).mean()), 3)).to_dict()
    neutral_as_contra = {m: round(float(((test.label == "neutral") & (np.array(p) == "contradiction")).sum()
                                        / max(1, (test.label == "neutral").sum())), 3)
                         for m, p in preds["financial_test"].items()}
    out = {"results": results, "accuracy_by_kind": kinds, "neutral_called_contradiction": neutral_as_contra,
           "seconds_per_pair": {k: round(v, 3) for k, v in timing.items()}, "finetune_seconds": train_seconds,
           "n": {"train": len(train), "financial_test": len(test), "handwritten": len(hand)}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "nli_results.json", "w") as f:
        json.dump(out, f, indent=2)
    for name, d in sets.items():
        dd = d.copy()
        for m, p in preds[name].items():
            dd[m] = p
        dd.to_csv(OUT_DIR / f"nli_predictions_{name}.csv", index=False, encoding="utf-8-sig")
    for name in sets:
        print(f"\n== {name}")
        print(pd.DataFrame(results[name]).T.to_string())
    print("\n== financial_test accuracy by kind")
    print(pd.DataFrame(kinds).to_string())
    print("\nshare of NEUTRAL pairs (other period/company/metric) wrongly called CONTRADICTION:")
    print(neutral_as_contra)
    return out


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if cmd == "data":
        d = build_financial_pairs()
        print(len(d), d.groupby(["split", "label"]).size().to_dict())
        print(d.groupby("kind").size().to_dict())
        for r in d.sample(6, random_state=3).itertuples():
            print(f"\n[{r.label}/{r.kind}]\n  P: {r.premise[:220]}\n  H: {r.hypothesis}")
    elif cmd == "evaluate":
        evaluate(finetune="--no-finetune" not in sys.argv)
    elif cmd == "predict":
        premise, hypothesis = sys.argv[2], sys.argv[3]
        labels, p = NLIModel(MODEL_DIR if MODEL_DIR.exists() else NLI_MODEL).predict([premise], [hypothesis])
        print(labels[0], {l: round(float(v), 3) for l, v in zip(LABELS, p[0])})
