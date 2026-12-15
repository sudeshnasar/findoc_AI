"""
Retrieval evaluation  (requirement B, task 3 of C: semantic similarity vs lexical baseline, Evaluation).

Compares, on the 60 evaluation queries of eval_queries.py with the relevance labels in
evaluation/queries/qrels.csv:

  bm25          lexical baseline (BM25 implemented from scratch)
  dense         semantic similarity: MiniLM-L6 bi-encoder, cosine similarity (transformer, task C3)
  structured    XBRL facts / extracted relations / entities
  bm25+dense    classic hybrid: equal-weight reciprocal rank fusion of BM25 and dense
  rrf_all       equal-weight RRF of all three
  auto          adaptive router: query type -> method weights -> weighted RRF
Ablations
  bm25_nofilter / dense_nofilter   without the company (ticker) metadata filter

Metrics (k = 10 results per query)
  Hit@1, Hit@5   share of queries with at least one grade-2 chunk in the top 1 / top 5
                 (the "top-k accuracy" used with answer-matching labels, e.g. DPR)
  MRR@10         mean of 1 / rank of the first grade-2 chunk
  nDCG@10        graded gain (2 = answers, 1 = partial), log2 discount, ideal from all labels
  P@5            share of the top 5 that are relevant (grade >= 1)
  Recall@k is not reported: several queries have hundreds of relevant chunks (e.g. every
  passage mentioning AMD's acquisitions), which makes recall at k = 10 meaningless.

Significance: paired randomisation test (10,000 sign flips of the per-query differences).

Outputs: evaluation/retrieval/retrieval_results.json, retrieval_per_query.csv

Run:  python src/eval_retrieval.py
"""

import json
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
OUT_DIR = ROOT / "evaluation" / "retrieval"
K = 10
METHODS = ["bm25", "dense", "structured", "bm25+dense", "rrf_all", "auto", "bm25_nofilter", "dense_nofilter"]


def run_method(searcher, query, method):
    from retrieval import rrf
    t = time.time()
    if method == "bm25+dense":
        r1 = searcher.search(query, k=50, method="bm25")["results"]
        r2 = searcher.search(query, k=50, method="dense")["results"]
        fused = rrf({"bm25": list(r1.chunk_id), "dense": list(r2.chunk_id)}, {"bm25": 1.0, "dense": 1.0})
        ids = sorted(fused, key=fused.get, reverse=True)[:K]
    else:
        base, filt = (method.replace("_nofilter", ""), False) if method.endswith("_nofilter") else (method, True)
        base = "rrf" if base == "rrf_all" else base
        res = searcher.search(query, k=K, method=base, use_filters=filt)["results"]
        ids = list(res.chunk_id) if not res.empty else []
    return ids, (time.time() - t) * 1000


def metrics(ids, rel):
    """rel: dict chunk_id -> grade (only grades > 0)."""
    g = [rel.get(c, 0) for c in ids[:K]]
    first = next((i for i, x in enumerate(g, 1) if x == 2), None)
    dcg = sum((2 ** x - 1) / np.log2(i + 1) for i, x in enumerate(g, 1))
    ideal = sorted(rel.values(), reverse=True)[:K]
    idcg = sum((2 ** x - 1) / np.log2(i + 1) for i, x in enumerate(ideal, 1))
    return {"hit@1": float(first == 1), "hit@5": float(first is not None and first <= 5),
            "mrr@10": 1.0 / first if first else 0.0, "ndcg@10": dcg / idcg if idcg else 0.0,
            "p@5": sum(x > 0 for x in g[:5]) / 5}


def paired_test(a, b, n=10000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1, 1], size=(n, len(d)))
    null = (flips * d).mean(axis=1)
    return float((np.abs(null) >= abs(d.mean()) - 1e-12).mean())


def evaluate():
    from eval_queries import QUERIES
    from retrieval import HybridSearcher
    qrels = pd.read_csv(ROOT / "evaluation" / "queries" / "qrels.csv")
    rel = {q: dict(zip(g.chunk_id, g.grade)) for q, g in qrels.groupby("query_id")}
    searcher = HybridSearcher()
    searcher.search("warm up", k=1, method="rrf")                   # load models before timing
    rows = []
    for qid, q, qtype, intent, spec in QUERIES:
        for m in METHODS:
            ids, ms = run_method(searcher, q, m)
            rows.append({"query_id": qid, "query_type": qtype, "method": m, "latency_ms": ms,
                         "top10": " ".join(ids), **metrics(ids, rel.get(qid, {}))})
        print(qid, " ".join(f"{r['method']}={r['mrr@10']:.2f}" for r in rows[-len(METHODS):]))
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "retrieval_per_query.csv", index=False, encoding="utf-8-sig")

    cols = ["hit@1", "hit@5", "mrr@10", "ndcg@10", "p@5"]
    overall = df.groupby("method")[cols].mean().reindex(METHODS)
    overall["latency_ms_median"] = df.groupby("method").latency_ms.median().reindex(METHODS)
    by_type = df.pivot_table(index="query_type", columns="method", values="mrr@10").reindex(columns=METHODS)
    piv = df.pivot(index="query_id", columns="method", values="mrr@10")
    tests = {f"{a} vs {b}": {"mrr_diff": float((piv[a] - piv[b]).mean()), "p_value": paired_test(piv[a], piv[b])}
             for a, b in [("dense", "bm25"), ("bm25+dense", "bm25"), ("auto", "bm25"), ("auto", "bm25+dense"),
                          ("auto", "rrf_all"), ("bm25", "bm25_nofilter"), ("dense", "dense_nofilter")]}
    sem = piv.loc[[q for q in piv.index if q.startswith("S")]]
    tests["dense vs bm25 (semantic queries only)"] = {"mrr_diff": float((sem.dense - sem.bm25).mean()),
                                                      "p_value": paired_test(sem.dense, sem.bm25)}
    out = {"n_queries": int(df.query_id.nunique()), "k": K,
           "label_sources": qrels.source.value_counts().to_dict(),
           "overall": overall.round(4).to_dict(orient="index"),
           "mrr_by_query_type": by_type.round(4).to_dict(orient="index"),
           "significance_mrr": tests}
    (OUT_DIR / "retrieval_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n== overall ==\n" + overall.round(3).to_string())
    print("\n== MRR@10 by query type ==\n" + by_type.round(3).to_string())
    print("\n== paired randomisation tests on MRR@10 ==")
    for k_, v in tests.items():
        print(f"  {k_:42s} diff={v['mrr_diff']:+.3f}  p={v['p_value']:.4f}")
    return df, out


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    evaluate()
