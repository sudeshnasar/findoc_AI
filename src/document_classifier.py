

import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:                                        # pasted into a notebook cell
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
sys.path.insert(0, str(SRC_DIR))

from press_release_cleaning import classify_document, extract_title

ROOT = SRC_DIR.parent
DB_PATH = ROOT / "data" / "registry" / "findoc_registry.db"
OUT_DIR = ROOT / "evaluation" / "classifier"
MODEL_PATH = ROOT / "models" / "doc_type_classifier.joblib"

HEAD_CHARS = 3000
CLASSES = ["annual_report", "earnings_release", "cfo_commentary", "earnings_presentation",
           "guidance_update", "other"]
SEED = 42


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_dataset(db_path=DB_PATH):
    con = sqlite3.connect(db_path)
    df = pd.read_sql_query("""
        SELECT d.doc_id, d.ticker, d.source_type, d.doc_type AS rule_label, d.title, d.local_path,
               d.fiscal_year, t.clean_text
        FROM documents d JOIN document_text t USING(doc_id)
        WHERE d.status = 'active' AND d.source_type != 'xbrl'""", con)
    con.close()
    df["rule_label"] = np.where(df.source_type == "annual_report", "annual_report", df.rule_label)
    gold = _gold_labels(df)
    df = df.merge(gold[["doc_id", "gold_label"]], on="doc_id", how="left")
    df["gold_label"] = df.gold_label.fillna(df.rule_label)
    df["text"] = [model_text(t, c) for t, c in zip(df.title, df.clean_text)]
    return df


def _gold_labels(df):
    """Review sheet with one row per document. Created once from the rule labels;
    edit `gold_label` to correct a label - edits are kept on later runs."""
    path = OUT_DIR / "gold_labels.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return pd.read_csv(path)
    sheet = df[["doc_id", "ticker", "title", "rule_label"]].copy()
    sheet["gold_label"] = sheet.rule_label
    sheet["reviewed"] = ""
    sheet.sort_values(["rule_label", "ticker"]).to_csv(path, index=False, encoding="utf-8-sig")
    return sheet


def model_text(title, clean_text, head_chars=HEAD_CHARS):
    return f"{title or ''}\n{(clean_text or '')[:head_chars]}"


# ---------------------------------------------------------------------------
# Approaches
# ---------------------------------------------------------------------------
_COVER = re.compile(r"ANNUAL REPORT PURSUANT TO SECTION 13 OR 15\s*\(\s*d\s*\)", re.I)
_FORM_LINE = re.compile(r"(?m)^\s*FORM\s*\n?\s*10-K\s*$", re.I)


def is_annual_report(text):
    """10-K cover page: the statutory cover wording near the top, or "FORM 10-K" on its
    own line in the first lines. A bare mention of "Form 10-K" is NOT enough - most
    press releases refer to "our Annual Report on Form 10-K" in their disclaimers
    (that looser rule misclassified 28 of 205 press releases as 10-Ks)."""
    head = (text or "")[:4000]
    return bool(_COVER.search(head) or _FORM_LINE.search(head[:1500]))


def rule_predict(row, with_metadata=True):
    """The hand-written rules. 10-Ks are recognised by the cover page text."""
    if is_annual_report(row.clean_text):
        return "annual_report"
    text = row.clean_text or ""
    title = extract_title(text)
    filename = Path(row.local_path).name if with_metadata else ""
    description = ""
    if with_metadata:
        description = _pr_descriptions().get(Path(row.local_path).name, "")
    return classify_document(filename, description, title, text[:2000])


_DESC = None


def _pr_descriptions():
    global _DESC
    if _DESC is None:
        meta = pd.read_csv(ROOT / "data" / "metadata" / "earnings_releases_metadata.csv", dtype=str)
        _DESC = {Path(str(p).replace("\\", "/")).name: d for p, d in zip(meta.local_path, meta.description)}
    return _DESC


def make_model(C=10.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                                  token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b", max_features=50000)),
        ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED)),
    ])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _scores(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0), 4)}


def cross_val_predictions(df, text_col="text", splitter="stratified", C=10.0):
    from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
    y = df.gold_label.values
    pred = np.empty(len(df), dtype=object)
    proba = np.zeros(len(df))
    if splitter == "stratified":
        splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y)
    else:
        splits = LeaveOneGroupOut().split(df, y, groups=df.ticker)
    for train, test in splits:
        model = make_model(C).fit(df[text_col].iloc[train], y[train])
        pred[test] = model.predict(df[text_col].iloc[test])
        proba[test] = model.predict_proba(df[text_col].iloc[test]).max(axis=1)
    return pred, proba


def _drop_headline(clean_text, title):
    """Document text without its headline line(s) and without the text before it."""
    text = clean_text or ""
    if title:
        pos = text.find(title)
        if 0 <= pos < 3000:
            return text[pos + len(title):].lstrip()
    return text.split("\n", 1)[1] if "\n" in text else text


def _cv_shifted_test(df, train_col, test_col):
    """Stratified 5-fold CV: train on normal documents, test on the modified version."""
    from sklearn.model_selection import StratifiedKFold
    y = df.gold_label.values
    pred = np.empty(len(df), dtype=object)
    proba = np.zeros(len(df))
    for train, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, y):
        model = make_model().fit(df[train_col].iloc[train], y[train])
        pred[test] = model.predict(df[test_col].iloc[test])
        proba[test] = model.predict_proba(df[test_col].iloc[test]).max(axis=1)
    return pred, proba


def combine(rule_label, model_label, model_conf, min_conf=0.5):
    """Hybrid decision.
    * The rules are precise when they fire on a recognisable pattern (10-K cover page,
      "CFO commentary", "updates ... guidance", "reports ... results"), so a specific
      rule label is kept.
    * When the rules find nothing specific ("other"), the model decides if it is
      confident enough; otherwise the document stays "other".
    Returns (label, source)."""
    if rule_label != "other":
        return rule_label, "rule"
    if model_label != "other" and model_conf >= min_conf:
        return model_label, "model"
    return "other", "rule+model"


def evaluate(db_path=DB_PATH, out_dir=OUT_DIR, verbose=True):
    from sklearn.metrics import classification_report, confusion_matrix
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(db_path)
    df["text_full"] = [f"{t}\n{c}" for t, c in zip(df.title, df.clean_text)]
    y = df.gold_label.values
    results, preds = {}, {}

    majority = pd.Series(y).mode()[0]
    preds["majority"] = np.array([majority] * len(df))
    preds["rules_with_metadata"] = np.array([rule_predict(r, True) for r in df.itertuples()])
    preds["rules_upload_scenario"] = np.array([rule_predict(r, False) for r in df.itertuples()])

    timings = {}
    for name, col, split in [("tfidf_lr_head_stratified5", "text", "stratified"),
                             ("tfidf_lr_full_stratified5", "text_full", "stratified"),
                             ("tfidf_lr_head_leave_company_out", "text", "company"),
                             ("tfidf_lr_full_leave_company_out", "text_full", "company")]:
        t0 = time.time()
        preds[name], proba = cross_val_predictions(df, col, split)
        timings[name] = round(time.time() - t0, 2)
        df[f"conf_{name}"] = proba

    # Robustness: uploads often lose the headline (PDF extraction, scanned first page,
    # cover page cut off). Remove the headline from the TEST documents only and compare.
    df["text_nohead"] = [model_text("", _drop_headline(c, t)) for t, c in zip(df.title, df.clean_text)]
    nohead_rows = df.assign(clean_text=[_drop_headline(c, t) for t, c in zip(df.title, df.clean_text)])
    preds["rules_headline_removed"] = np.array([rule_predict(r, False) for r in nohead_rows.itertuples()])
    preds["tfidf_lr_headline_removed_stratified5"], conf_nohead = _cv_shifted_test(df, "text", "text_nohead")
    ml_normal, conf_normal = _cv_shifted_test(df, "text", "text")
    preds["hybrid"] = np.array([combine(r, m, c)[0] for r, m, c in
                                zip(preds["rules_upload_scenario"], ml_normal, conf_normal)])
    preds["hybrid_headline_removed"] = np.array([combine(r, m, c)[0] for r, m, c in
                                                 zip(preds["rules_headline_removed"],
                                                     preds["tfidf_lr_headline_removed_stratified5"], conf_nohead)])
    results["_rules_headline_removed_predictions"] = pd.Series(preds["rules_headline_removed"]).value_counts().to_dict()

    for name, p in preds.items():
        results[name] = _scores(y, p)
    results["_timings_s"] = timings
    results["_n_documents"] = int(len(df))
    results["_class_counts"] = pd.Series(y).value_counts().to_dict()

    best = "tfidf_lr_head_leave_company_out"
    report = classification_report(y, preds[best], labels=CLASSES, zero_division=0, output_dict=True)
    results["_per_class_" + best] = {k: {m: round(v, 3) for m, v in d.items()} if isinstance(d, dict) else d
                                     for k, d in report.items()}
    cm = pd.DataFrame(confusion_matrix(y, preds[best], labels=CLASSES), index=CLASSES, columns=CLASSES)
    cm.to_csv(out_dir / f"confusion_matrix_{best}.csv")

    errors = df[["doc_id", "ticker", "title", "gold_label"]].copy()
    for name in ("rules_upload_scenario", best):
        errors[name] = preds[name]
    errors[f"confidence_{best}"] = df[f"conf_{best}"].round(3)
    errors = errors[(errors[best] != errors.gold_label) | (errors.rules_upload_scenario != errors.gold_label)]
    errors.to_csv(out_dir / "misclassified.csv", index=False, encoding="utf-8-sig")

    (out_dir / "classifier_results.json").write_text(json.dumps(results, indent=2))
    if verbose:
        print(pd.DataFrame({k: v for k, v in results.items() if not k.startswith("_")}).T.to_string())
        print("\nConfusion matrix (" + best + "):\n" + cm.to_string())
    return results, errors


# ---------------------------------------------------------------------------
# Final model: train, save, load, predict
# ---------------------------------------------------------------------------
def train_final(db_path=DB_PATH, model_path=MODEL_PATH):
    import joblib
    import sklearn
    df = load_dataset(db_path)
    model = make_model().fit(df.text, df.gold_label)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "sklearn_version": sklearn.__version__, "head_chars": HEAD_CHARS,
                 "n_train": len(df), "trained_at": pd.Timestamp.now().isoformat(timespec="seconds")}, model_path)
    return model


_MODEL = None


def load_model(model_path=MODEL_PATH, db_path=DB_PATH):
    """Load the saved model; retrain if it is missing or was saved with another
    scikit-learn version (pickled models are not portable between versions)."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import sklearn
    try:
        import joblib
        bundle = joblib.load(model_path)
        if bundle["sklearn_version"] != sklearn.__version__:
            raise ValueError("scikit-learn version changed")
        _MODEL = bundle["model"]
    except Exception:
        _MODEL = train_final(db_path, model_path)
    return _MODEL


def predict(title, clean_text):
    """(label, confidence) for one document."""
    model = load_model()
    proba = model.predict_proba([model_text(title, clean_text)])[0]
    k = int(np.argmax(proba))
    return model.classes_[k], float(proba[k])


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "evaluate"
    if cmd == "evaluate":
        evaluate()
    elif cmd == "train":
        train_final()
        print(f"Saved -> {MODEL_PATH}")
