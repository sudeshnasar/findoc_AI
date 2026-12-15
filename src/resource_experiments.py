"""
Section G - resource-constrained optimisation.

Measured trade-offs on the hardware actually used (laptop CPU, no GPU):

  chunks     chunk size (128 / 256 / 512 words vs the system's chunks): BM25 + dense retrieval quality,
             index build time, index size
  embed      embedding model (MiniLM-L6 22M, bge-small 33M, mpnet-base 110M): quality, encoding time,
             query latency, memory
  ann        exact vs approximate nearest-neighbour search: IVF index written from scratch
             (k-means clustering, search only the nprobe closest clusters): recall vs speed
  depth      retrieval depth k (1 / 3 / 5 / 10 passages): answer accuracy vs prompt length and latency
  context    context length budget (256 / 512 / 1024 / 2048 tokens)
  models     generator size (flan-t5-small 77M, Qwen2.5 0.5B, Qwen2.5 1.5B): accuracy, latency,
             tokens/s, memory

Retrieval quality is measured with answer matching on the 50 evaluation queries that have reference
answers (the same criteria as eval_queries.py). Re-chunked text has no chunk ids, so the qrels cannot be
used; answer matching grades any text.

All retrieval experiments use the full corpus (all active, non-boilerplate chunks). A reduced corpus was
tried first, but 205 of the 209 documents hold evidence for some query, so it was not smaller.

Generation experiments use every second answerable query (25 queries), for time reasons.

Usage:  python src/resource_experiments.py [chunks|embed|ann|depth|context|models|all]
"""
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
ROOT = SRC_DIR.parent
OUT_DIR = ROOT / "evaluation" / "resources"
SEED = 2026

EMBED_MODELS = {"MiniLM-L6 (22M)": "sentence-transformers/all-MiniLM-L6-v2",
                "bge-small (33M)": "BAAI/bge-small-en-v1.5",
                "mpnet-base (110M)": "sentence-transformers/all-mpnet-base-v2"}
GEN_MODELS = {"flan-t5-small (77M)": "google/flan-t5-small",
              "Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B-Instruct",
              "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct"}


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / 2 ** 20


def save(name, obj):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(obj.to_string(index=False), flush=True)
    else:
        (OUT_DIR / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")
        print(json.dumps(obj, indent=2), flush=True)


# ---------------------------------------------------------------------------
# evaluation queries and answer matching
# ---------------------------------------------------------------------------
def answerable_queries():
    from eval_queries import QUERIES, criteria_for
    out = []
    for qid, q, qtype, intent, spec in QUERIES:
        if qtype == "semantic":
            continue
        crit = criteria_for(qid, spec, qtype)
        if crit:
            out.append({"qid": qid, "query": q, "type": qtype, "spec": spec, "criteria": crit})
    return out


def first_relevant(texts, tickers, periods, criteria):
    """rank (1-based) of the first retrieved text that holds the reference answer, else None"""
    from eval_queries import grade
    for i, (t, tk, p) in enumerate(zip(texts, tickers, periods), 1):
        if grade(re.sub(r"\s+", " ", t), tk, criteria, p) == 2:
            return i
    return None


def ranking_metrics(ranks, k=10):
    r = [x if x is not None and x <= k else None for x in ranks]
    return {"hit@1": round(float(np.mean([x == 1 for x in r])), 4),
            "hit@5": round(float(np.mean([x is not None and x <= 5 for x in r])), 4),
            "hit@10": round(float(np.mean([x is not None for x in r])), 4),
            "mrr@10": round(float(np.mean([1 / x if x else 0 for x in r])), 4)}


# ---------------------------------------------------------------------------
# reduced corpus and re-chunking
# ---------------------------------------------------------------------------
def reduced_corpus(extra_frac=None):
    from retrieval import load_corpus
    corpus = load_corpus()
    corpus = corpus[~corpus.low_info].reset_index(drop=True)
    info = {"documents": int(corpus.doc_id.nunique()), "chunks": len(corpus)}
    return corpus, info


def sampled_corpus(n_other=500):
    """For the embedding comparison: every chunk that holds a reference answer (grade 2 in the qrels)
    plus n_other random other chunks (fixed seed). Encoding the full corpus with mpnet would take
    about 2 hours on this CPU; all three models are compared on the same sample."""
    from retrieval import load_corpus
    corpus = load_corpus()
    corpus = corpus[~corpus.low_info].reset_index(drop=True)
    qrels = pd.read_csv(ROOT / "evaluation" / "queries" / "qrels.csv")
    rel = set(qrels[qrels.grade == 2].chunk_id) & set(corpus.chunk_id)
    others = corpus[~corpus.chunk_id.isin(rel)]
    extra = others.sample(n=min(n_other, len(others)), random_state=SEED)
    sub = pd.concat([corpus[corpus.chunk_id.isin(rel)], extra]).reset_index(drop=True)
    return sub, {"chunks": len(sub), "answer_chunks": len(rel), "random_other_chunks": len(extra),
                 "full_corpus_chunks": len(corpus)}


def rechunk(corpus, size):
    """Join each document's text in order and cut it into windows of `size` words (no overlap)."""
    rows = []
    for doc_id, g in corpus.groupby("doc_id", sort=False):
        g = g.sort_values(["chunk_kind", "chunk_index"])
        words = " ".join(g.text).split()
        first = g.iloc[0]
        header = re.sub(r" - .*$", "", first.header)
        for i in range(0, len(words), size):
            rows.append({"chunk_id": f"{doc_id}:{size}:{i // size}", "doc_id": doc_id, "ticker": first.ticker,
                         "period": first.period, "header": header, "text": " ".join(words[i:i + size])})
    return pd.DataFrame(rows)


class Retrievers:
    """BM25 (from scratch, retrieval.py) and exact dense search over an arbitrary chunk table."""

    def __init__(self, chunks, embed_model=None, window=170):
        from retrieval import BM25Index, tokenize
        self.c = chunks.reset_index(drop=True)
        t = time.perf_counter()
        self.bm25 = BM25Index().fit([tokenize(h + "\n" + x) for h, x in zip(self.c.header, self.c.text)])
        self.bm25_build_s = time.perf_counter() - t
        self.dense = None
        if embed_model:
            from retrieval import DenseIndex
            d = DenseIndex(embed_model, window_words=window)
            texts, owner = [], []
            for i, (h, x) in enumerate(zip(self.c.header, self.c.text)):
                for w in d.windows(h, x):
                    texts.append(w)
                    owner.append(i)
            t = time.perf_counter()
            m0 = rss_mb()
            self.vectors = d.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                          convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
            self.dense_build_s = time.perf_counter() - t
            self.model_mem_mb = rss_mb() - m0
            self.owner = np.array(owner)
            self.n_windows = len(texts)
            self.dense = d

    def bm25_ranks(self, queries, k=10):
        out, lat = [], []
        for q in queries:
            t = time.perf_counter()
            idx, _ = self.bm25.search(q["query"], k=k)
            lat.append((time.perf_counter() - t) * 1000)
            sel = self.c.iloc[idx]
            out.append(first_relevant(sel.text, sel.ticker, sel.period, q["criteria"]))
        return out, lat

    def dense_ranks(self, queries, k=10):
        out, lat = [], []
        for q in queries:
            t = time.perf_counter()
            qv = self.dense.model.encode([q["query"]], normalize_embeddings=True, convert_to_numpy=True)[0]
            s = np.full(len(self.c), -1.0, dtype=np.float32)
            np.maximum.at(s, self.owner, self.vectors @ qv)
            idx = np.argsort(-s)[:k]
            lat.append((time.perf_counter() - t) * 1000)
            sel = self.c.iloc[idx]
            out.append(first_relevant(sel.text, sel.ticker, sel.period, q["criteria"]))
        return out, lat


# ---------------------------------------------------------------------------
# 1. chunk size
# ---------------------------------------------------------------------------
def exp_chunks():
    sub, info = reduced_corpus()
    qs = answerable_queries()
    print(f"reduced corpus: {info}; {len(qs)} queries", flush=True)
    configs = [("system chunks", sub[["chunk_id", "doc_id", "ticker", "period", "header", "text"]])]
    configs += [(f"{s} words", rechunk(sub, s)) for s in (128, 256, 512)]
    rows = []
    for name, ch in configs:
        r = Retrievers(ch, EMBED_MODELS["MiniLM-L6 (22M)"])
        lens = ch.text.str.split().str.len()
        for method in ("bm25", "dense"):
            ranks, lat = r.bm25_ranks(qs) if method == "bm25" else r.dense_ranks(qs)
            rows.append({"chunks": name, "method": method, "n_chunks": len(ch), "mean_words": round(lens.mean()),
                         **ranking_metrics(ranks),
                         "build_s": round(r.bm25_build_s if method == "bm25" else r.dense_build_s, 1),
                         "index_mb": round((r.vectors.nbytes / 2 ** 20) if method == "dense" else
                                           sum(a.nbytes + b.nbytes for a, b in r.bm25.postings.values()) / 2 ** 20, 1),
                         "query_ms_median": round(float(np.median(lat)), 2)})
            print(rows[-1], flush=True)
        del r
        gc.collect()
    df = pd.DataFrame(rows)
    save("chunk_size", df)
    save("chunk_size_corpus", info)
    return df


# ---------------------------------------------------------------------------
# 2. embedding model
# ---------------------------------------------------------------------------
def exp_embed():
    sub, info = sampled_corpus()
    print(f"sampled corpus: {info}", flush=True)
    save("embedding_models_corpus", info)
    qs = answerable_queries()
    ch = sub[["chunk_id", "doc_id", "ticker", "period", "header", "text"]]
    rows = []
    for name, path in EMBED_MODELS.items():
        gc.collect()
        r = Retrievers(ch, path)
        ranks, lat = r.dense_ranks(qs)
        rows.append({"model": name, "dims": r.vectors.shape[1], "windows": r.n_windows, **ranking_metrics(ranks),
                     "encode_s_total": round(r.dense_build_s, 1),
                     "encode_ms_per_window": round(1000 * r.dense_build_s / r.n_windows, 1),
                     "query_ms_median": round(float(np.median(lat)), 2),
                     "index_mb": round(r.vectors.nbytes / 2 ** 20, 1),
                     "model_ram_mb_approx": round(r.model_mem_mb)})
        print(rows[-1], flush=True)
        del r
    df = pd.DataFrame(rows)
    save("embedding_models", df)
    return df


# ---------------------------------------------------------------------------
# 3. exact vs approximate search: IVF from scratch
# ---------------------------------------------------------------------------
class IVFIndex:
    """Inverted-file index (as in FAISS IndexIVFFlat), written from scratch.
    fit: k-means on the vectors -> nlist centroids; every vector is stored in the list of its nearest
    centroid. search: compare the query with the centroids, scan only the nprobe closest lists."""

    def __init__(self, nlist, iters=15, seed=SEED):
        self.nlist, self.iters, self.seed = nlist, iters, seed

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        C = X[rng.choice(len(X), self.nlist, replace=False)].copy()
        for _ in range(self.iters):                          # spherical k-means (vectors are unit length)
            assign = np.argmax(X @ C.T, axis=1)
            for j in range(self.nlist):
                m = X[assign == j]
                if len(m):
                    c = m.mean(0)
                    C[j] = c / (np.linalg.norm(c) + 1e-12)
        self.C = C
        assign = np.argmax(X @ C.T, axis=1)
        self.lists = [np.where(assign == j)[0] for j in range(self.nlist)]
        self.X = X
        return self

    def search(self, q, k, nprobe):
        probe = np.argsort(-(self.C @ q))[:nprobe]
        cand = np.concatenate([self.lists[j] for j in probe])
        s = self.X[cand] @ q
        top = np.argsort(-s)[:k]
        return cand[top], s[top], len(cand)


def exp_ann(k=10):
    from retrieval import load_corpus, DenseIndex
    corpus = load_corpus()
    d = DenseIndex().load(corpus)
    X = d.vectors.astype(np.float32)
    owner = d.win_pos
    qs = answerable_queries()
    from eval_queries import QUERIES
    all_q = [q for _, q, *_ in QUERIES]
    Q = d.model.encode(all_q, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    kw = 50                                                    # windows retrieved -> chunk ranking

    def chunks_of(win_idx, scores):
        seen, out = set(), []
        for w, _ in sorted(zip(win_idx, scores), key=lambda t: -t[1]):
            c = owner[w]
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out[:k]

    def run(search):
        lat, res = [], []
        for _ in range(2):                                     # second pass is timed (warm caches)
            lat, res = [], []
            for q in Q:
                t = time.perf_counter()
                res.append(search(q))
                lat.append((time.perf_counter() - t) * 1000)
        return res, lat

    exact, lat_exact = run(lambda q: (lambda s: (np.argpartition(-s, kw)[:kw], None))(X @ q))
    exact = [chunks_of(w, X[w] @ q) for (w, _), q in zip(exact, Q)]

    def quality(chunk_lists):
        ranks = []
        for q in qs:
            sel = corpus.iloc[chunk_lists[all_q.index(q["query"])]]
            ranks.append(first_relevant(sel.text, sel.ticker, sel.period, q["criteria"]))
        return ranking_metrics(ranks)

    rows = [{"index": "exact (brute force)", "nlist": None, "nprobe": None, "vectors_scanned_%": 100.0,
             f"recall@{k}_vs_exact": 1.0, **quality(exact), "query_ms_median": round(float(np.median(lat_exact)), 2),
             "build_s": 0.0}]
    for nlist in (64, 128, 256):
        t = time.perf_counter()
        ivf = IVFIndex(nlist).fit(X)
        build = time.perf_counter() - t
        for nprobe in (1, 2, 4, 8, 16, 32):
            if nprobe > nlist // 2:
                continue
            res, lat = run(lambda q: ivf.search(q, kw, nprobe))
            approx = [chunks_of(w, s) for w, s, _ in res]
            recall = np.mean([len(set(a) & set(e)) / max(len(e), 1) for a, e in zip(approx, exact)])
            scanned = np.mean([n for _, _, n in res]) / len(X) * 100
            rows.append({"index": "IVF (from scratch)", "nlist": nlist, "nprobe": nprobe,
                         "vectors_scanned_%": round(scanned, 1), f"recall@{k}_vs_exact": round(float(recall), 4),
                         **quality(approx), "query_ms_median": round(float(np.median(lat)), 2),
                         "build_s": round(build, 1)})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    save("exact_vs_approximate", df)
    return df


# ---------------------------------------------------------------------------
# 4-6. generation experiments
# ---------------------------------------------------------------------------
class Gen:
    """Wraps a causal LM (Qwen) or a seq2seq LM (flan-t5) with the same prompt as verify.Generator."""

    SYSTEM = ("You answer questions about company filings using ONLY the context. Answer in one to three "
              "sentences. Name the company and the period, give exact figures, and cite the passage like [1]. "
              "If the context does not contain the answer, reply exactly: Not found in the documents.")

    def __init__(self, name):
        import torch
        from transformers import AutoTokenizer
        self.torch, self.name = torch, name
        m0 = rss_mb()
        t = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.seq2seq = "t5" in name.lower()
        if self.seq2seq:
            from transformers import AutoModelForSeq2SeqLM
            self.model = AutoModelForSeq2SeqLM.from_pretrained(name, local_files_only=True)
        else:
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.float32)
        self.model.eval()
        self.load_s = time.perf_counter() - t
        self.ram_mb = rss_mb() - m0
        self.params_m = sum(p.numel() for p in self.model.parameters()) / 1e6

    def context(self, passages, budget=None):
        """Numbered passages; with a token budget, passages are added whole and the last one is cut."""
        parts, used = [], 0
        for i, p in enumerate(passages, 1):
            s = f"[{i}] {p['header']}: {p['text']}"
            if budget is not None:
                ids = self.tok(s, add_special_tokens=False)["input_ids"]
                if used + len(ids) > budget:
                    rest = budget - used
                    if rest > 30:
                        parts.append(self.tok.decode(ids[:rest]))
                    break
                used += len(ids)
            parts.append(s)
        return "\n\n".join(parts)

    def answer(self, question, passages, budget=None, max_new_tokens=110):
        ctx = self.context(passages, budget)
        if self.seq2seq:
            ids = self.tok(f"{self.SYSTEM}\n\nContext:\n{ctx}\n\nQuestion: {question}\nAnswer:",
                           return_tensors="pt", truncation=True, max_length=2048)["input_ids"]
        else:
            msgs = [{"role": "system", "content": self.SYSTEM},
                    {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
            ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        t = time.perf_counter()
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
        sec = time.perf_counter() - t
        gen = out[0] if self.seq2seq else out[0, ids.shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True).strip()
        return {"answer": text, "prompt_tokens": int(ids.shape[1]), "new_tokens": int(len(gen)), "seconds": sec}


def gen_queries():
    qs = answerable_queries()
    return qs[::2]


def passages_for(qs, k=10):
    from retrieval import HybridSearcher
    from verify import retrieve
    s = HybridSearcher()
    return {q["qid"]: retrieve(s, q["query"], k=k) for q in qs}


def correct(q, answer):
    from verify import _correct
    return _correct(q["qid"], q["spec"], q["type"], answer) or 0


def run_gen(gen, qs, P, k=None, budget=None, label=""):
    rows = []
    for q in qs:
        r = gen.answer(q["query"], P[q["qid"]][:k] if k else P[q["qid"]], budget=budget)
        rows.append({"qid": q["qid"], "correct": correct(q, r["answer"]),
                     "said_not_found": int("not found" in r["answer"].lower()), **r})
        print(f"  {label} {q['qid']} ok={rows[-1]['correct']} {r['prompt_tokens']}tok {r['seconds']:.1f}s", flush=True)
    return pd.DataFrame(rows)


def summary(df, **extra):
    return {**extra, "n": len(df), "accuracy": round(df.correct.mean(), 4),
            "said_not_found": int(df.said_not_found.sum()),
            "prompt_tokens_mean": round(df.prompt_tokens.mean()),
            "latency_s_median": round(df.seconds.median(), 2), "latency_s_p90": round(df.seconds.quantile(0.9), 2),
            "tokens_per_s": round(df.new_tokens.sum() / df.seconds.sum(), 2)}


def exp_depth():
    qs = gen_queries()
    P = passages_for(qs)
    gen = Gen(GEN_MODELS["Qwen2.5-0.5B"])
    rows, detail = [], []
    for k in (1, 3, 5, 10):
        df = run_gen(gen, qs, P, k=k, label=f"k={k}")
        hit = np.mean([first_relevant([p["text"] for p in P[q["qid"]][:k]], [p["ticker"] for p in P[q["qid"]][:k]],
                                      [p["period"] for p in P[q["qid"]][:k]], q["criteria"]) is not None for q in qs])
        rows.append(summary(df, k=k, evidence_in_context=round(float(hit), 4)))
        detail.append(df.assign(k=k))
    save("retrieval_depth", pd.DataFrame(rows))
    pd.concat(detail).to_csv(OUT_DIR / "retrieval_depth_detail.csv", index=False, encoding="utf-8-sig")


def exp_context():
    qs = gen_queries()
    P = passages_for(qs)
    gen = Gen(GEN_MODELS["Qwen2.5-0.5B"])
    rows, detail = [], []
    for budget in (512, 2048):                 # k=10 in the depth experiment = no budget (~2,400 tokens)
        df = run_gen(gen, qs, P, k=10, budget=budget, label=f"ctx={budget}")
        rows.append(summary(df, context_budget_tokens=budget))
        detail.append(df.assign(budget=budget))
    save("context_length", pd.DataFrame(rows))
    pd.concat(detail).to_csv(OUT_DIR / "context_length_detail.csv", index=False, encoding="utf-8-sig")


def exp_models(k=5):
    qs = gen_queries()
    P = passages_for(qs)
    rows, detail = [], []
    for name, path in GEN_MODELS.items():
        gc.collect()
        gen = Gen(path)
        df = run_gen(gen, qs, P, k=k, label=name)
        rows.append(summary(df, model=name, params_m=round(gen.params_m), load_s=round(gen.load_s, 1),
                            ram_mb_approx=round(gen.ram_mb)))
        detail.append(df.assign(model=name))
        del gen
    save("generator_size", pd.DataFrame(rows))
    pd.concat(detail).to_csv(OUT_DIR / "generator_size_detail.csv", index=False, encoding="utf-8-sig")


EXPERIMENTS = {"chunks": exp_chunks, "embed": exp_embed, "ann": exp_ann, "depth": exp_depth,
               "context": exp_context, "models": exp_models}
ORDER = ["ann", "depth", "context", "models", "embed"]
QUICK = ["models", "context", "embed", "ann"]               # after depth: time-saving run       # "rest": everything after chunk size

if __name__ == "__main__" and "ipykernel" not in sys.modules:
    import warnings
    warnings.filterwarnings("ignore")
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = list(EXPERIMENTS) if which == "all" else ORDER if which == "rest" else QUICK if which == "quick" else [which]
    for name in names:
        print(f"\n===== {name} =====", flush=True)
        t = time.perf_counter()
        EXPERIMENTS[name]()
        print(f"===== {name} done in {time.perf_counter() - t:.0f}s", flush=True)
