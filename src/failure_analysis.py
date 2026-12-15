"""
Evaluation summary across sections: results on the clean test split and a combined failure analysis.
Reads only saved result files (no models), so it runs in seconds.

  1. clean split   retrieval metrics and end-to-end answer metrics on all 60 queries and on the
                   53 queries never seen during development (split = test in eval_queries.csv)
  2. retrieval     queries that every retrieval method misses (no answer chunk in the top 10)
  3. end to end    every question of the end-to-end run is assigned one outcome / failure cause:
                     correct_answer              answered and right
                     correct_abstention          abstained, first answer was wrong / unanswerable
                     retrieval_miss              answered wrong, no answer chunk in the top 5 passages
                     generation_error            answered wrong although an answer chunk was retrieved
                     hallucination_unanswerable  answered a question that has no answer in the corpus
                     over_strict_verifier        abstained although the first answer was right
                     grading_error               automatic grading was wrong (manual check, see MANUAL)
  4. verifier      why claims were rejected (figure / period / entity / NLI)

Usage:  python src/failure_analysis.py
Outputs: evaluation/failure_analysis/
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
ROOT = SRC_DIR.parent
EV = ROOT / "evaluation"
OUT = EV / "failure_analysis"

# answers checked by hand (by Claude, from the generated answer and the sources) where the automatic
# keyword grading was wrong; reported as an AI-assisted check
MANUAL = {
    "M03": ("grading_error", "answer says Gelsinger was Intel's CFO; he was CEO (verifier: contradiction 0.98)"),
    "R07": ("grading_error", "answer says NVIDIA completed the Arm acquisition; the deal was terminated in 2022"),
    "C01": ("grading_error", "comparison answer names only NVIDIA; AMD is missing (verifier: missing company AMD)"),
}


def load():
    q = pd.read_csv(EV / "queries" / "eval_queries.csv")
    qrels = pd.read_csv(EV / "queries" / "qrels.csv")
    rpq = pd.read_csv(EV / "retrieval" / "retrieval_per_query.csv")
    e2e = pd.read_csv(EV / "verification" / "endtoend_predictions.csv")
    return q, qrels, rpq, e2e


def clean_split(q, rpq, e2e):
    test_ids = set(q[q.split == "test"].query_id)
    rows = []
    for name, ids in [("all 60", set(q.query_id)), ("clean test 53", test_ids)]:
        sub = rpq[rpq.query_id.isin(ids)]
        for m, g in sub.groupby("method"):
            rows.append({"queries": name, "method": m, "n": len(g), "hit@1": round(g["hit@1"].mean(), 4),
                         "hit@5": round(g["hit@5"].mean(), 4), "mrr@10": round(g["mrr@10"].mean(), 4),
                         "ndcg@10": round(g["ndcg@10"].mean(), 4)})
    ret = pd.DataFrame(rows)

    rows = []
    for name, keep in [("all", e2e.query_id.notna()), ("clean test", ~e2e.query_id.isin(set(q[q.split != "test"].query_id)))]:
        d = e2e[keep]
        a = d[d.answerable == 1]
        given = a[a.status != "ABSTAIN"]
        una = d[d.answerable == 0]
        rows.append({"questions": name, "answerable": len(a), "unanswerable": len(una),
                     "accuracy_no_verification": round(a.first_correct.mean(), 4),
                     "answered_with_verification_%": round(100 * len(given) / len(a), 1),
                     "accuracy_of_answers_given": round(given.final_correct.fillna(0).mean(), 4),
                     "unanswerable_abstained_%": round(100 * (una.status == "ABSTAIN").mean(), 1)})
    return ret, pd.DataFrame(rows)


def retrieval_misses(q, rpq):
    main = ["bm25", "dense", "structured", "bm25+dense", "rrf_all", "auto"]
    sub = rpq[rpq.method.isin(main)]
    best = sub.groupby("query_id")["mrr@10"].max()
    miss = best[best == 0].index.tolist()
    out = q[q.query_id.isin(miss)][["query_id", "query", "query_type", "reference_answer", "verified_by"]]
    return out


def endtoend_causes(q, qrels, rpq, e2e):
    rel2 = qrels[qrels.grade == 2].groupby("query_id").chunk_id.apply(set).to_dict()
    auto = rpq[rpq.method == "auto"].set_index("query_id").top10.str.split().to_dict()
    rows = []
    for r in e2e.itertuples():
        top5 = (auto.get(r.query_id) or [])[:5]
        ev_in_top5 = bool(rel2.get(r.query_id, set()) & set(top5)) if r.answerable else None
        answered = r.status != "ABSTAIN"
        if r.query_id in MANUAL:
            cause, note = MANUAL[r.query_id]
        elif not r.answerable:
            cause = "hallucination_unanswerable" if answered else "correct_abstention"
            note = ""
        elif answered:
            ok = r.final_correct == 1
            cause = "correct_answer" if ok else ("generation_error" if ev_in_top5 else "retrieval_miss")
            note = ""
        else:
            cause = "over_strict_verifier" if r.first_correct == 1 else "correct_abstention"
            note = ""
        reasons = [c.get("reason", "") for c in json.loads(r.claims) if c.get("label") != "supported"]
        rows.append({"query_id": r.query_id, "type": r.type, "status": r.status, "first_correct": r.first_correct,
                     "evidence_in_top5": ev_in_top5, "cause": cause, "note": note,
                     "rejected_claim_reasons": " | ".join(reasons[:3]),
                     "first_answer": str(r.first_answer)[:200]})
    return pd.DataFrame(rows)


def verifier_reasons(e2e):
    c = Counter()
    for claims in e2e.claims:
        for cl in json.loads(claims):
            if cl.get("label") == "supported":
                continue
            reason = cl.get("reason", "")
            for key, pat in [("figure not found", r"figure not found"), ("period mismatch", r"period does not match"),
                             ("company/person mismatch", r"company / person"), ("NLI contradiction", r"contradicts"),
                             ("NLI not entailed", r"not entailed"), ("no evidence", r"no evidence")]:
                if re.search(pat, reason):
                    c[key] += 1
    return dict(c.most_common())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q, qrels, rpq, e2e = load()
    ret, ans = clean_split(q, rpq, e2e)
    miss = retrieval_misses(q, rpq)
    causes = endtoend_causes(q, qrels, rpq, e2e)
    reasons = verifier_reasons(e2e)
    ret.to_csv(OUT / "retrieval_all_vs_clean.csv", index=False, encoding="utf-8-sig")
    ans.to_csv(OUT / "endtoend_all_vs_clean.csv", index=False, encoding="utf-8-sig")
    miss.to_csv(OUT / "retrieval_missed_by_all_methods.csv", index=False, encoding="utf-8-sig")
    causes.to_csv(OUT / "endtoend_failure_causes.csv", index=False, encoding="utf-8-sig")
    summary = {"cause_counts": causes.cause.value_counts().to_dict(),
               "cause_by_type": pd.crosstab(causes.type, causes.cause).to_dict(orient="index"),
               "verifier_rejection_reasons": reasons,
               "retrieval_missed_by_all_methods": miss.query_id.tolist(),
               "manual_checks (AI-assisted)": {k: v[1] for k, v in MANUAL.items()}}
    (OUT / "failure_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(ret.pivot(index="method", columns="queries", values="mrr@10"), "\n")
    print(ans.to_string(index=False), "\n")
    print("missed by every retrieval method:", miss[["query_id", "query_type", "query"]].to_string(index=False), "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
