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
TRAIN_PATH ["Broadcom", "AVGO"], "MU": ["Micron", "Micron Technology", "MU"],
    "QCOM": ["Qualcomm", "QCOM"], "TXN": ["Texas Instruments", "TI", "TXN"],
}
METRIC_WORDS = ["re= ROOT / "data" / "intent" / "train_synthetic.csv"
TEST_PATH = ROOT / "evaluation" / "intent" / "test_handwritten.csv"
OUT_DIR = ROOT / "evaluation" / "intent"
MODEL_DIR = ROOT / "models" / "query_intent_minilm"
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
INTENTS = ["fact_lookup", "trend", "comparison", "relationship", "exact_term", "explanation"]

# ---------------------------------------------------------------------------
# Synthetic training data
# ---------------------------------------------------------------------------
COMPANY_NAMES = {
    "NVDA": ["Nvidia", "NVIDIA", "NVDA"], "INTC": ["Intel", "INTC", "Intel Corporation"],
    "AMD": ["AMD", "Advanced Micro Devices"], "AMAT": ["Applied Materials", "AMAT"],
    "AVGO": venue", "net income", "operating income", "gross margin", "EPS", "earnings per share",
                "R&D expenses", "research and development spending", "capital expenditures", "capex",
                "free cash flow", "operating cash flow", "total assets", "long-term debt", "cash and equivalents",
                "net sales", "operating margin", "dividends", "share repurchases", "SG&A", "cost of revenue",
                "data center revenue", "gaming revenue", "automotive revenue", "inventory", "total liabilities"]
PERIODS = ["Q1 FY2023", "Q3 FY24", "Q2 2022", "Q4 2021", "fiscal 2023", "fiscal year 2022", "FY2024", "2021",
           "2022", "2023", "2024", "the first quarter of fiscal 2024", "the third quarter of 2023",
           "the fourth quarter of fiscal 2022", "the second quarter of 2021", "the latest quarter",
           "the most recent fiscal year", "fiscal Q2 2023"]
RANGES = ["from 2021 to 2024", "between 2022 and 2024", "since 2021", "over the last three years",
          "across fiscal 2021-2024", "from FY21 to FY24", "quarter by quarter in 2023", "over fiscal 2022 and 2023",
          "in every quarter of fiscal 2024", "year over year", "over time", "during the past four fiscal years"]
TERMS = ["IDM 2.0", "CHIPS Act", "H100", "Blackwell", "Hopper", "Gaudi 3", "HBM3E", "HBM", "Snapdragon",
         "VMware Cloud Foundation", "Intel 18A", "Intel 4", "MI300X", "MI300", "Instinct", "EPYC", "Ryzen",
         "CoWoS", "EUV", "Tower Semiconductor", "Xilinx", "Ponte Vecchio", "Meteor Lake", "Arc", "Omniverse",
         "CUDA", "DGX Cloud", "1-gamma", "Crucial", "Sitara", "Jacinto", "Tomahawk 5", "Jericho3-AI",
         "Spectrum-X", "Grace CPU", "AI PC", "foundry services", "Entity List", "Section 301", "Hyperscale"]
TOPICS = ["export controls on China", "the inventory correction", "AI demand", "weak PC demand",
          "supply constraints", "the foundry strategy", "the VMware integration", "memory pricing",
          "rising interest rates", "customer concentration", "geopolitical tensions with Taiwan",
          "the smartphone slowdown", "data center spending", "cybersecurity incidents", "climate regulation",
          "the semiconductor downturn", "competition from Arm-based chips", "manufacturing delays",
          "the chip shortage", "currency fluctuations", "the end of the crypto mining boom",
          "government subsidies", "the shift to generative AI", "automotive demand", "industrial demand"]
RELATION_PARTS = {
    "acquire": ["Which companies did {c} acquire", "What acquisitions has {c} made", "Who did {c} buy",
                "List {c}'s acquisitions", "Did {c} complete the acquisition of {o}",
                "How much did {c} pay for {o}", "What happened to {c}'s deal with {o}",
                "Which businesses has {c} taken over since 2021", "Has {c} announced any mergers",
                "Was the {o} deal by {c} terminated"],
    "role": ["Who is the CEO of {c}", "Who is {c}'s chief financial officer", "Who leads {c}",
             "Who runs {c}", "Who was appointed CFO at {c}", "Who sits on {c}'s board",
             "Name the executive officers of {c}", "Who is the president of {c}",
             "Which executives left {c}", "Who heads {c}'s data center business"],
    "partner": ["Who does {c} partner with", "Which companies collaborate with {c}",
                "What partnerships has {c} announced", "Does {c} have a joint venture with {o}",
                "Is {c} working with {o}"],
    "customer": ["Who are {c}'s largest customers", "Which customers account for most of {c}'s revenue",
                 "Is {o} a customer of {c}", "List the major customers of {c}"],
    "supplier": ["Which suppliers does {c} depend on", "Who manufactures chips for {c}",
                 "Does {c} rely on {o} for manufacturing", "Which foundries does {c} use"],
    "competitor": ["Who are {c}'s competitors", "Which companies compete with {c}", "Who does {c} compete with in GPUs",
                   "Is {o} a rival of {c}", "Name {c}'s main rivals"],
}
OTHER_ORGS = ["Xilinx", "Tower Semiconductor", "VMware", "Arm", "TSMC", "Samsung", "Apple", "Microsoft",
              "Pensando", "ZT Systems", "Brookfield", "Mobileye", "Nuvia", "Veoneer", "Kokusai Electric", "Altera"]

TEMPLATES = {
    "fact_lookup": ["What was {c}'s {m} in {p}?", "{c} {m} {p}", "How much {m} did {c} report for {p}?",
                    "Tell me {c}'s {m} for {p}.", "What {m} did {c} have in {p}?", "{m} of {c} in {p}?",
                    "Give me the {m} figure for {c}, {p}.", "How large was {c}'s {m} in {p}?",
                    "What did {c} report as {m} for {p}?", "I need {c}'s {m} in {p}",
                    "What was the {m} reported by {c} for {p}?", "{c}: {m}, {p}",
                    "How high was {c}'s {m} during {p}?", "What is {c}'s {m} for {p}?",
                    "Find {c}'s {m} for {p}."],
    "trend": ["How did {c}'s {m} change {r}?", "{c} {m} trend {r}", "Show {c}'s {m} {r}.",
              "How has {c}'s {m} developed {r}?", "Track {c}'s {m} {r}.", "{c} {m} {r}",
              "Is {c}'s {m} growing or declining {r}?", "What is the trend in {c}'s {m} {r}?",
              "Plot {c}'s {m} {r}.", "How did {m} at {c} evolve {r}?", "Did {c}'s {m} increase {r}?",
              "History of {c}'s {m} {r}", "{c}'s {m} for each period {r}"],
    "comparison": ["Compare {c} and {c2} {m} in {p}.", "{c} vs {c2} {m} {p}",
                   "Which had higher {m} in {p}, {c} or {c2}?", "How does {c}'s {m} compare with {c2}'s in {p}?",
                   "Was {c}'s {m} larger than {c2}'s in {p}?", "{c} or {c2}: who reported more {m} in {p}?",
                   "Which company had the highest {m} in {p}?", "Rank the companies by {m} in {p}.",
                   "Compare the {m} of {c}, {c2} and {c3} {r}.", "Difference between {c} and {c2} {m} in {p}",
                   "Which of {c} and {c2} grew {m} faster {r}?", "Contrast {c}'s and {c2}'s {m} in {p}.",
                   "Who had lower {m} in {p}, {c} or {c2}?", "{c} compared to {c2} on {m}"],
    "exact_term": ['Find every mention of "{t}".', "Which documents mention {t}?", 'Passages containing "{t}"',
                   "Where is {t} discussed?", "Search for {t}", '"{t}"', 'Show text with "{t}" from {c}',
                   "Find references to {t}", "Does any filing mention {t}?", "{t} mentions",
                   "Look up {t} in {c}'s documents", 'Where does {c} use the phrase "{t}"?',
                   "Which press releases contain {t}?", "Locate the term {t}", "Find {t}"],
    "explanation": ["Why did {c}'s {m} decline in {p}?", "What drove {c}'s {m} in {p}?",
                    "Explain the impact of {x} on {c}.", "What risks does {c} see from {x}?",
                    "How is {x} affecting {c}'s business?", "What does {c} say about {x}?",
                    "Why is {c} exposed to {x}?", "Describe {c}'s strategy regarding {x}.",
                    "What are the reasons for {c}'s weak {m}?", "How does {x} affect the semiconductor industry?",
                    "What explains the change in {c}'s {m}?", "Summarise what management says about {x}.",
                    "What factors influence {c}'s {m}?", "How does {c} plan to respond to {x}?",
                    "What are the main risk factors related to {x}?", "Why did {m} improve at {c}?",
                    "What is behind {c}'s growth?", "How did {x} hurt {c}?"],
}
PREFIXES = ["", "", "", "", "Can you tell me ", "Please ", "I want to know ", "Quick question: ", "Hey, "]


def _company(rng, exclude=()):
    t = rng.choice([k for k in COMPANY_NAMES if k not in exclude])
    return t, rng.choice(COMPANY_NAMES[t])


def _lower_first(s):
    return s[0].lower() + s[1:] if s and not s[:2].isupper() else s


def _norm(q):
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


def generate_training(n_per_class=350, seed=42):
    rng = random.Random(seed)
    rows = []
    banned = {_norm(q) for qs in TEST_QUERIES.values() for q in qs}   # never train on a test query
    for intent in INTENTS:
        seen = set()
        tries = 0
        while len(seen) < n_per_class and tries < n_per_class * 50:
            tries += 1
            t1, c = _company(rng)
            t2, c2 = _company(rng, {t1})
            _, c3 = _company(rng, {t1, t2})
            slots = {"c": c, "c2": c2, "c3": c3, "m": rng.choice(METRIC_WORDS), "p": rng.choice(PERIODS),
                     "r": rng.choice(RANGES), "t": rng.choice(TERMS), "x": rng.choice(TOPICS),
                     "o": rng.choice(OTHER_ORGS)}
            if intent == "relationship":
                kind = rng.choice(list(RELATION_PARTS))
                q = rng.choice(RELATION_PARTS[kind]).format(**slots) + rng.choice(["?", "?", "", " according to its 10-K?"])
            else:
                q = rng.choice(TEMPLATES[intent]).format(**slots)
            pre = rng.choice(PREFIXES)
            if pre:
                q = pre + _lower_first(q)
            if rng.random() < 0.15:
                q = q.lower()
            if rng.random() < 0.2:
                q = q.rstrip("?.")
            if q not in seen and _norm(q) not in banned:
                seen.add(q)
                rows.append({"query": q, "intent": intent})
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TRAIN_PATH, index=False, encoding="utf-8-sig")
    return df


# ---------------------------------------------------------------------------
# Hand-written test set 
# ---------------------------------------------------------------------------
TEST_QUERIES = {
    "fact_lookup": [
        "What was Nvidia's total revenue in the third quarter of fiscal 2024?",
        "How much net income did Qualcomm report for fiscal year 2023?",
        "Intel EPS Q2 2022",
        "Tell me Broadcom's operating income for its fiscal 2022.",
        "What did Micron spend on R&D in fiscal 2021?",
        "Applied Materials gross margin in the most recent quarter",
        "How much cash did AMD have at the end of 2023?",
        "TI's capital expenditures for 2022?",
        "What were Texas Instruments' revenues in Q4 2021?",
        "Give me NVDA's diluted earnings per share for Q1 FY2023.",
        "What was Qualcomm's long-term debt at the end of fiscal 2024?",
        "How large were Broadcom's total assets in fiscal 2023?",
        "Micron operating cash flow fiscal Q3 2024",
        "what was amd's gross margin in q3 2022",
        "How much revenue did Intel's Data Center and AI group generate in 2023?",
        "Net loss reported by Intel for the second quarter of 2022?",
        "AMAT revenue for the quarter ended January 2023",
        "What free cash flow did Broadcom generate in fiscal 2024?",
        "How much did Nvidia pay out in dividends in fiscal 2022?",
        "Operating expenses of Micron in the first quarter of fiscal 2023",
    ],
    "trend": [
        "How has Nvidia's revenue developed from fiscal 2021 to fiscal 2024?",
        "Show Intel's gross margin over the past four years.",
        "Micron quarterly net income across fiscal 2023",
        "Track AMD's R&D spending between 2021 and 2024.",
        "Has Qualcomm's revenue been growing or shrinking since 2022?",
        "Texas Instruments capex trend 2021-2024",
        "How did Broadcom's operating income evolve year over year?",
        "Applied Materials revenue by quarter in fiscal 2022",
        "Plot Intel's operating cash flow for each year from 2021 to 2024",
        "What is the trajectory of AMD's gross margin since 2021?",
        "Nvidia data center revenue quarter by quarter during fiscal 2024",
        "How did Micron's inventory levels change over fiscal 2022 and 2023?",
        "Qualcomm EPS history 2021 through 2024",
        "Year-over-year change in TI's revenue for every year in the dataset",
        "Show me how Broadcom's long-term debt moved after 2022.",
        "Intel net income over time",
        "Did Applied Materials' R&D expense rise each year from 2021 to 2024?",
        "AMD revenue in each quarter of 2023",
        "How has Nvidia's operating income changed over the last three fiscal years?",
        "Evolution of Micron's capital expenditures from FY21 to FY24",
    ],
    "comparison": [
        "Compare Nvidia and AMD data center revenue in 2023.",
        "Which had higher gross margin in fiscal 2024, Broadcom or Qualcomm?",
        "Intel vs AMD R&D spending 2022",
        "How does Micron's net income compare with Texas Instruments' in 2023?",
        "Rank the eight companies by revenue in fiscal 2024.",
        "Was Applied Materials more profitable than Intel in 2022?",
        "NVDA versus INTC operating income Q4 2023",
        "Which company spent the most on capex in 2022?",
        "Compare the revenue growth of Qualcomm and Broadcom between 2021 and 2023.",
        "Who had a larger cash balance at the end of 2023, AMD or Nvidia?",
        "TI or Micron: which reported higher operating margins in fiscal 2022?",
        "Compare EPS of Broadcom and Qualcomm for their latest fiscal year.",
        "Which of Intel, AMD and Nvidia grew revenue fastest in 2023?",
        "Difference between Micron and Applied Materials total assets in fiscal 2024",
        "How do Nvidia's and Broadcom's AI revenues compare?",
        "Compare Intel's and AMD's capital spending in 2023.",
        "Which semiconductor company in the dataset had the lowest net income in 2022?",
        "Qualcomm vs Texas Instruments R&D intensity in 2024",
        "Contrast the gross margins of Micron and Nvidia in fiscal 2023.",
        "Between Broadcom and AMD, who had more long-term debt in 2024?",
    ],
    "relationship": [
        "Which companies has Nvidia acquired?",
        "Who is the chief financial officer of Micron?",
        "Who replaced Bob Swan as Intel CEO?",
        "What did AMD pay for Xilinx?",
        "List Qualcomm's main customers.",
        "Which foundries does Nvidia depend on to manufacture its chips?",
        "Who are Texas Instruments' competitors according to its 10-K?",
        "What happened to Intel's deal to buy Tower Semiconductor?",
        "Which firms did Broadcom take over between 2021 and 2024?",
        "Who runs Applied Materials?",
        "Does Apple appear as a customer of Qualcomm or Broadcom?",
        "Which companies does Intel collaborate with on its foundry business?",
        "Who leads Nvidia?",
        "Name the board members of Texas Instruments.",
        "Which suppliers does Micron rely on?",
        "Did Nvidia complete the Arm acquisition?",
        "Who are AMD's main rivals in data center CPUs?",
        "Partnerships announced by Applied Materials",
        "Who did Micron appoint as CFO?",
        "What companies did Qualcomm acquire in the automotive sector?",
    ],
    "exact_term": [
        'Find every mention of "IDM 2.0".',
        "Which documents talk about the CHIPS Act?",
        "Passages mentioning Blackwell",
        'Where is "HBM3E" discussed?',
        'Show text containing "Snapdragon X Elite"',
        "Search for Gaudi 3",
        'Which filings mention "VMware Cloud Foundation"?',
        '"Intel 18A" mentions',
        "Find references to CoWoS packaging",
        'Look up "MI300X"',
        'Does any document mention "Grace Hopper"?',
        'Mentions of the term "Section 232"',
        'Find "advanced packaging" in Applied Materials releases',
        'Where does Texas Instruments use the phrase "300-millimeter"?',
        '"non-GAAP gross margin" definition text',
        "Search H100 export license",
        'Find occurrences of "Sapphire Rapids"',
        'Text with "Zen 4"',
        'Which press releases contain "record revenue"?',
        'Find the phrase "Entity List"',
    ],
    "explanation": [
        "Why did Intel's profitability collapse in 2022?",
        "What is driving Nvidia's data center growth?",
        "Explain the impact of US export controls on chip sales to China.",
        "What risks does Micron highlight about memory pricing?",
        "How is AI changing Broadcom's business?",
        "What were the reasons behind AMD's weak client segment in 2023?",
        "Describe Applied Materials' strategy for advanced semiconductor manufacturing.",
        "What does Qualcomm say about its dependence on smartphones?",
        "How do supply chain disruptions affect these companies?",
        "Why does Texas Instruments invest so heavily in new fabs?",
        "What caused the inventory correction in the PC market?",
        "How does Intel plan to regain process leadership?",
        "What are the main cybersecurity risks disclosed?",
        "Summarise Nvidia's outlook commentary for the coming quarter.",
        "In what ways does the VMware acquisition change Broadcom's revenue mix?",
        "What factors affect demand for semiconductor equipment?",
        "How exposed is Micron to customers in China?",
        "Explain why gross margins fell for memory makers in 2023.",
        "What does management say about pricing pressure in analog chips?",
        "How are rising interest rates discussed in the filings?",
    ],
}


def write_test_set():
    rows = [{"query": q, "intent": i, "reviewed": ""} for i, qs in TEST_QUERIES.items() for q in qs]
    df = pd.DataFrame(rows)
    TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    if TEST_PATH.exists():                                # keep the user's review / corrections
        old = pd.read_csv(TEST_PATH)
        if set(old["query"]) == set(df["query"]):
            return old
    df.to_csv(TEST_PATH, index=False, encoding="utf-8-sig")
    return df


def load_data():
    train = pd.read_csv(TRAIN_PATH) if TRAIN_PATH.exists() else generate_training()
    test = write_test_set()
    overlap = set(train["query"].map(_norm)) & set(test["query"].map(_norm))
    if overlap:
        raise ValueError(f"{len(overlap)} test queries also occur in the training data: {sorted(overlap)[:3]}")
    return train, test


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def rule_intent(query):
    """The original hand-written router logic, mapped to the six intents."""
    from retrieval import parse_query
    p = parse_query(query)
    q = query.lower()
    if len(p["companies"]) >= 2 or re.search(r"\b(compare|versus|vs\.?|which (company|of)|rank|highest|lowest|"
                                             r"most|least)\b", q):
        return "comparison"
    if p["relations"] and p["relations"] != ["guides_metric"]:
        return "relationship"
    if p["quoted"] or re.search(r"\b(mention\w*|find|search|look up|occurrences?|phrase|passages?|"
                                r"references? to)\b", q):
        return "exact_term"
    if p["why"]:
        return "explanation"
    if p["metrics"] and (p["trend"] or len(p["years"]) > 1):
        return "trend"
    if p["metrics"]:
        return "fact_lookup"
    return "explanation"


def run_baselines(train, test):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    preds, timing = {}, {}
    preds["majority"] = [train.intent.mode()[0]] * len(test)
    t = time.time()
    preds["rules"] = [rule_intent(q) for q in test["query"]]
    timing["rules"] = (time.time() - t) / len(test)
    tfidf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                          LogisticRegression(C=10, max_iter=2000))
    tfidf.fit(train["query"], train.intent)
    t = time.time()
    preds["tfidf_lr"] = list(tfidf.predict(test["query"]))
    timing["tfidf_lr"] = (time.time() - t) / len(test)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(BASE_MODEL, device="cpu")
    clf = LogisticRegression(C=10, max_iter=3000).fit(
        enc.encode(train["query"].tolist(), normalize_embeddings=True, batch_size=64), train.intent)
    t = time.time()
    preds["frozen_lr"] = list(clf.predict(enc.encode(test["query"].tolist(), normalize_embeddings=True)))
    timing["frozen_lr"] = (time.time() - t) / len(test)
    return preds, timing


NLI_HYPOTHESES = {
    "fact_lookup": "This question asks for one financial number of one company for one period.",
    "trend": "This question asks how a financial number of one company changed over several periods.",
    "comparison": "This question compares two or more companies.",
    "relationship": "This question asks about acquisitions, executives, partners, customers, suppliers or competitors.",
    "exact_term": "This question asks to find documents that mention a specific term or phrase.",
    "explanation": "This question asks for reasons, risks, strategy or an explanation.",
}


def zero_shot_nli(test, batch_size=16):
    """No training: score every (query, intent hypothesis) pair with an NLI model, pick max entailment."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
    ent = {v.lower(): k for k, v in model.config.id2label.items()}["entailment"]
    pairs = [(q, NLI_HYPOTHESES[i]) for q in test["query"] for i in INTENTS]
    scores = []
    t = time.time()
    with torch.no_grad():
        for s in range(0, len(pairs), batch_size):
            b = pairs[s:s + batch_size]
            enc = tok([p[0] for p in b], [p[1] for p in b], return_tensors="pt", padding=True, truncation=True)
            scores.extend(model(**enc).logits.softmax(-1)[:, ent].tolist())
    per_query = (time.time() - t) / len(test)
    scores = np.array(scores).reshape(len(test), len(INTENTS))
    return [INTENTS[i] for i in scores.argmax(1)], per_query


# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------
def fine_tune(train, seed=42, epochs=4, lr=8e-5, batch_size=32, max_len=64, val_frac=0.1, verbose=True,
              save_to=None):
    """Full fine-tuning of MiniLM-L6 + linear head with cross-entropy, AdamW, linear warm-up/decay."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(INTENTS), id2label=dict(enumerate(INTENTS)),
        label2id={l: i for i, l in enumerate(INTENTS)})
    data = train.sample(frac=1, random_state=seed).reset_index(drop=True)
    n_val = int(len(data) * val_frac)
    val, tr = data.iloc[:n_val], data.iloc[n_val:]
    y = torch.tensor([INTENTS.index(i) for i in tr.intent])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(tr) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    history = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(tr))
        total = 0.0
        for s in range(0, len(tr), batch_size):
            ix = order[s:s + batch_size]
            enc = tok([tr["query"].iat[int(i)] for i in ix], return_tensors="pt", padding=True, truncation=True,
                      max_length=max_len)
            loss = model(**enc, labels=y[ix]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item() * len(ix)
        val_acc = float(np.mean(np.array(predict_with(model, tok, val["query"].tolist())) == val.intent.to_numpy()))
        history.append({"epoch": ep + 1, "train_loss": total / len(tr), "val_acc": val_acc})
        if verbose:
            print(f"  seed {seed} epoch {ep + 1}: loss {total / len(tr):.4f}  val acc {val_acc:.3f}  "
                  f"{time.time() - t0:.0f}s")
    if save_to:
        Path(save_to).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_to)
        tok.save_pretrained(save_to)
    return model, tok, history, time.time() - t0


def predict_with(model, tok, queries, batch_size=64):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(queries), batch_size):
            enc = tok(queries[s:s + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=64)
            out.extend(model(**enc).logits.argmax(-1).tolist())
    return [INTENTS[i] for i in out]


class IntentClassifier:
    """Load the saved fine-tuned model; used by the router."""

    def __init__(self, path=MODEL_DIR):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict(self, query):
        with self.torch.no_grad():
            enc = self.tok([query], return_tensors="pt", truncation=True, max_length=64)
            p = self.model(**enc).logits.softmax(-1)[0].tolist()
        return INTENTS[int(np.argmax(p))], dict(zip(INTENTS, p))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def scores(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, labels=INTENTS, average="macro", zero_division=0), 4)}


def evaluate(seeds=(13, 42, 7), with_nli=True):
    from sklearn.metrics import classification_report, confusion_matrix
    train, test = load_data()
    print(f"train {len(train)} synthetic queries ({train.intent.value_counts().min()}-"
          f"{train.intent.value_counts().max()} per class); test {len(test)} hand-written queries")
    results, all_preds = {}, {}
    preds, timing = run_baselines(train, test)
    for name, p in preds.items():
        results[name] = {**scores(test.intent, p), "ms_per_query": round(1000 * timing.get(name, 0), 2)}
        all_preds[name] = p
    if with_nli:
        p, t = zero_shot_nli(test)
        results["zero_shot_nli"] = {**scores(test.intent, p), "ms_per_query": round(1000 * t, 1)}
        all_preds["zero_shot_nli"] = p
    runs = []
    for seed in seeds:
        model, tok, hist, secs = fine_tune(train, seed=seed, save_to=MODEL_DIR if seed == 42 else None)
        t = time.time()
        p = predict_with(model, tok, test["query"].tolist(), batch_size=1)
        per_q = (time.time() - t) / len(test)
        runs.append({**scores(test.intent, p), "seed": seed, "train_seconds": round(secs), "history": hist,
                     "ms_per_query": round(1000 * per_q, 1)})
        all_preds[f"minilm_ft_seed{seed}"] = p
    acc = [r["accuracy"] for r in runs]
    f1 = [r["macro_f1"] for r in runs]
    results["minilm_ft"] = {"accuracy": round(float(np.mean(acc)), 4), "accuracy_std": round(float(np.std(acc)), 4),
                            "macro_f1": round(float(np.mean(f1)), 4), "macro_f1_std": round(float(np.std(f1)), 4),
                            "ms_per_query": round(float(np.mean([r["ms_per_query"] for r in runs])), 1),
                            "parameters": "22.7M", "runs": runs}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "intent_results.json", "w") as f:
        json.dump(results, f, indent=2)
    detail = test.copy()
    for k, v in all_preds.items():
        detail[k] = v
    detail.to_csv(OUT_DIR / "intent_predictions.csv", index=False, encoding="utf-8-sig")
    best = all_preds["minilm_ft_seed42"]
    cm = pd.DataFrame(confusion_matrix(test.intent, best, labels=INTENTS), index=INTENTS, columns=INTENTS)
    cm.to_csv(OUT_DIR / "intent_confusion_minilm.csv", encoding="utf-8-sig")
    print("\n" + pd.DataFrame({k: {m: v[m] for m in ("accuracy", "macro_f1", "ms_per_query")}
                               for k, v in results.items()}).T.to_string())
    print(f"\nMiniLM fine-tuned, accuracy {np.mean(acc):.3f} +/- {np.std(acc):.3f} over seeds {list(seeds)}")
    print("\nPer-class report (MiniLM, seed 42):")
    print(classification_report(test.intent, best, labels=INTENTS, zero_division=0))
    print("Confusion matrix (rows = true):\n" + cm.to_string())
    return results


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if cmd == "data":
        tr = generate_training()
        te = write_test_set()
        print(f"train {len(tr)}  test {len(te)}")
        print(tr.sample(12, random_state=1).to_string(index=False))
    elif cmd == "evaluate":
        evaluate()
    elif cmd == "predict":
        clf = IntentClassifier()
        q = " ".join(sys.argv[2:])
        label, probs = clf.predict(q)
        print(label, {k: round(v, 3) for k, v in probs.items()})
