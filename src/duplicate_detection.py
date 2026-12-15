"""
Near-duplicate detection with MinHash + LSH (implemented from scratch) for FinDoc AI.

Works on the registry at two levels, across all text sources (10-Ks, press releases,
uploads):
  * document level - whole cleaned documents
  * chunk level    - the retrieval chunks (text and table chunks)

Mathematical basis
------------------
1. Shingling. A text is represented as the SET of its k-word shingles (k = 5),
   e.g. "revenue was a record 5.66" is one shingle. Near-duplicate texts share most
   shingles.

2. Jaccard similarity of two shingle sets A and B:
        J(A, B) = |A ∩ B| / |A ∪ B|               (0 = disjoint, 1 = identical)
   Computing it for every pair is O(n²): ~54 million pairs for ~10,400 chunks.

3. MinHash. Take a random hash function h and define  m_h(A) = min_{x∈A} h(x).
   For a random permutation, the element of A ∪ B with the smallest hash is equally
   likely to be any element of A ∪ B, and m_h(A) = m_h(B) exactly when that element
   is in A ∩ B. Therefore
        P[ m_h(A) = m_h(B) ] = |A ∩ B| / |A ∪ B| = J(A, B).
   With n independent hash functions h_i(x) = (a_i·x + b_i) mod p  (universal
   hashing, p = 2^31 − 1 prime), the signature is the vector (m_1 … m_n) and
        Ĵ(A, B) = (1/n) · #{ i : m_i(A) = m_i(B) }
   is an unbiased estimate of J with standard error sqrt(J(1−J)/n)  (≈ 0.044 for
   n = 128, J = 0.5).

4. Locality-Sensitive Hashing (banding). The n signature values are split into b
   bands of r rows (n = b·r). Two items become a CANDIDATE pair if they agree on
   all r rows of at least one band:
        P[candidate] = 1 − (1 − J^r)^b
   This S-shaped curve is ~0 for dissimilar pairs and ~1 for similar ones, with the
   steepest point near (1/b)^(1/r). Only items sharing a bucket are compared, so the
   O(n²) comparison is avoided. With b = 32, r = 4 the curve centre is ≈ 0.42: pairs
   with J ≥ 0.6 are found with probability ≥ 98.8 %.

5. Verification. Every candidate pair is re-scored with the EXACT Jaccard of the
   shingle sets, so LSH only decides which pairs to look at; it never decides the
   final label (no false positives from the approximation).

Outputs written to the registry
-------------------------------
  near_duplicates      one row per near-duplicate pair (level, ids, Jaccard, pair type,
                       whether the numbers in the two texts differ)
  minhash_signatures   cached signatures, so new documents are hashed incrementally
  documents            near_duplicate_of / near_duplicate_score
  chunks               dup_cluster, cluster_size, cluster_docs, is_canonical, is_boilerplate
"""

import json
import re
import sqlite3
import sys
import time
import zlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:                                        # pasted into a notebook cell
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
ROOT = SRC_DIR.parent
DB_PATH = ROOT / "data" / "registry" / "findoc_registry.db"
REPORT_DIR = ROOT / "evaluation" / "near_duplicates"

# ---- parameters -------------------------------------------------------------
SHINGLE_K = 5
NUM_PERM = 128
BANDS, ROWS = 32, 4                     # NUM_PERM = BANDS * ROWS
PRIME = (1 << 31) - 1                   # Mersenne prime 2^31 - 1
SEED = 42

# Decision thresholds on the EXACT Jaccard similarity, chosen from measurements
# (analyse(); figures and samples in evaluation/near_duplicates/):
#  * Documents: every pair of DIFFERENT documents scored <= 0.84 - these are
#    quarterly releases built from the same template (e.g. TI Q1 vs Q3 2023 = 0.83)
#    with different figures. A document near-duplicate must be above that -> 0.90.
#  * Chunks: inspecting sampled pairs per band showed >= 0.9 one- or two-word edits,
#    0.8-0.9 small edits of the same paragraph, 0.7-0.8 the same boilerplate cut at
#    shifted chunk boundaries, while 0.6-0.7 already contains paragraphs with
#    substantive year-specific changes -> 0.70.
DOC_THRESHOLD = 0.90
CHUNK_THRESHOLD = 0.70
BOILERPLATE_MIN_DOCS = 5                # a chunk cluster spread over >= 5 documents

_rng = np.random.default_rng(SEED)
_A = _rng.integers(1, PRIME, size=NUM_PERM, dtype=np.uint64)
_B = _rng.integers(0, PRIME, size=NUM_PERM, dtype=np.uint64)


# ---------------------------------------------------------------------------
# 1. Shingles and MinHash signatures
# ---------------------------------------------------------------------------
TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
NUMBER = re.compile(r"(?<![\w.])\$?\(?\d[\d,]*(?:\.\d+)?%?")


def shingles(text, k=SHINGLE_K):
    """Set of hashed k-word shingles. Numbers are kept as tokens, so texts that
    differ only in their figures stay similar but not identical."""
    words = TOKEN.findall((text or "").lower())
    if len(words) < k:
        return {zlib.crc32(" ".join(words).encode())} if words else set()
    return {zlib.crc32(" ".join(words[i:i + k]).encode()) for i in range(len(words) - k + 1)}


def minhash(shingle_set):
    """MinHash signature: for each of NUM_PERM hash functions h_i(x) = (a_i x + b_i) mod p,
    the minimum over the set. a_i, x < 2^31, so a_i·x < 2^62 fits in uint64."""
    sig = np.full(NUM_PERM, np.iinfo(np.uint64).max, dtype=np.uint64)
    if not shingle_set:
        return sig
    x = np.fromiter(shingle_set, dtype=np.uint64, count=len(shingle_set)) % PRIME
    for i in range(0, len(x), 20000):                    # blocks keep memory small for long 10-Ks
        block = x[i:i + 20000]
        sig = np.minimum(sig, ((_A[:, None] * block[None, :] + _B[:, None]) % PRIME).min(axis=1))
    return sig


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def estimated_jaccard(sig_a, sig_b):
    return float(np.mean(sig_a == sig_b))


# ---------------------------------------------------------------------------
# 2. LSH banding
# ---------------------------------------------------------------------------
def lsh_candidates(ids, signatures, bands=BANDS, rows=ROWS):
    """Pairs of ids that agree on all `rows` values of at least one band."""
    candidates = set()
    for b in range(bands):
        buckets = defaultdict(list)
        lo, hi = b * rows, (b + 1) * rows
        for item_id, sig in zip(ids, signatures):
            buckets[sig[lo:hi].tobytes()].append(item_id)
        for members in buckets.values():
            if len(members) > 1:
                candidates.update(combinations(sorted(members), 2))
    return candidates


def lsh_probability(j, bands=BANDS, rows=ROWS):
    return 1 - (1 - j ** rows) ** bands


# ---------------------------------------------------------------------------
# 3. Registry access
# ---------------------------------------------------------------------------
def connect(db_path=DB_PATH):
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS minhash_signatures (
            item_id TEXT, level TEXT, text_hash TEXT, signature BLOB,
            PRIMARY KEY (item_id, level));
        CREATE TABLE IF NOT EXISTS near_duplicates (
            level TEXT, item_a TEXT, item_b TEXT, doc_a TEXT, doc_b TEXT,
            jaccard REAL, est_jaccard REAL, pair_type TEXT, numbers_differ INTEGER,
            threshold REAL, detected_at TEXT,
            PRIMARY KEY (level, item_a, item_b));
        CREATE INDEX IF NOT EXISTS ix_nd_a ON near_duplicates(item_a);
        CREATE INDEX IF NOT EXISTS ix_nd_b ON near_duplicates(item_b);
    """)
    _add_columns(con, "documents", {"near_duplicate_score": "REAL"})
    _add_columns(con, "chunks", {"dup_cluster": "TEXT", "cluster_size": "INTEGER", "cluster_docs": "INTEGER",
                                 "is_canonical": "INTEGER DEFAULT 1", "is_boilerplate": "INTEGER DEFAULT 0"})
    return con


def _add_columns(con, table, cols):
    have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
    for name, typ in cols.items():
        if name not in have:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}")


def load_items(con, level):
    if level == "document":
        return pd.read_sql_query("""
            SELECT d.doc_id AS item_id, d.doc_id, d.ticker, d.source_type, d.doc_type, d.fiscal_year,
                   d.fiscal_quarter, d.filing_date, d.text_hash, t.clean_text AS text
            FROM documents d JOIN document_text t USING(doc_id)
            WHERE d.status = 'active' AND d.source_type != 'xbrl'""", con)
    return pd.read_sql_query("""
        SELECT c.chunk_id AS item_id, c.doc_id, d.ticker, d.source_type, d.doc_type, d.fiscal_year,
               d.fiscal_quarter, d.filing_date, c.chunk_kind, c.text_hash, c.text
        FROM chunks c JOIN documents d USING(doc_id) WHERE d.status = 'active'""", con)


def get_signatures(con, items, level):
    """Signatures from the cache; only new or changed items are hashed (incremental)."""
    cached = {r[0]: (r[1], r[2]) for r in con.execute(
        "SELECT item_id, text_hash, signature FROM minhash_signatures WHERE level = ?", (level,))}
    sigs, shingle_sets, new_rows = [], [], []
    for row in items.itertuples():
        sh = shingles(row.text)
        shingle_sets.append(sh)
        hit = cached.get(row.item_id)
        if hit and hit[0] == row.text_hash:
            sigs.append(np.frombuffer(hit[1], dtype=np.uint64))
        else:
            sig = minhash(sh)
            sigs.append(sig)
            new_rows.append((row.item_id, level, row.text_hash, sig.tobytes()))
    con.executemany("INSERT OR REPLACE INTO minhash_signatures VALUES (?,?,?,?)", new_rows)
    con.commit()
    return sigs, shingle_sets, len(new_rows)


# ---------------------------------------------------------------------------
# 4. Scoring and interpreting pairs
# ---------------------------------------------------------------------------
def numbers_in(text):
    return set(NUMBER.findall(text or ""))


def pair_type(a, b):
    """Why two items are similar - matters for retrieval and contradiction detection."""
    if a.doc_id == b.doc_id:
        return "within_document"
    if a.ticker != b.ticker:
        return "cross_company"
    if (a.fiscal_year == b.fiscal_year and a.fiscal_quarter == b.fiscal_quarter
            and pd.notna(a.fiscal_quarter)):
        return "same_period"          # e.g. press release vs CFO commentary, preliminary vs final
    return "recurring_text"           # language reused across periods (risk factors, boilerplate)


def score_candidates(items, sigs, shingle_sets, candidates):
    """Exact Jaccard (and MinHash estimate) for every LSH candidate pair."""
    index = {item_id: i for i, item_id in enumerate(items.item_id)}
    rows = []
    for a_id, b_id in candidates:
        i, j = index[a_id], index[b_id]
        rows.append((a_id, b_id, jaccard(shingle_sets[i], shingle_sets[j]),
                     estimated_jaccard(sigs[i], sigs[j])))
    return pd.DataFrame(rows, columns=["item_a", "item_b", "jaccard", "est_jaccard"])


def run_level(con, level):
    t0 = time.time()
    items = load_items(con, level).reset_index(drop=True)
    sigs, shingle_sets, n_new = get_signatures(con, items, level)
    t_sig = time.time() - t0
    candidates = lsh_candidates(list(items.item_id), sigs)
    t_lsh = time.time() - t0 - t_sig
    scored = score_candidates(items, sigs, shingle_sets, candidates)
    t_total = time.time() - t0
    timing = {"items": len(items), "newly_hashed": n_new, "candidates": len(candidates),
              "all_pairs": len(items) * (len(items) - 1) // 2, "signature_s": round(t_sig, 2),
              "lsh_s": round(t_lsh, 2), "total_s": round(t_total, 2)}
    return items, sigs, shingle_sets, scored, timing


# ---------------------------------------------------------------------------
# 5. Writing results
# ---------------------------------------------------------------------------
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def write_results(con, level, items, scored, threshold):
    now = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    info = items.set_index("item_id")
    pairs = scored[scored.jaccard >= threshold].copy()
    pairs["doc_a"] = pairs.item_a.map(info.doc_id)
    pairs["doc_b"] = pairs.item_b.map(info.doc_id)
    pairs["pair_type"] = [pair_type(info.loc[a], info.loc[b]) for a, b in zip(pairs.item_a, pairs.item_b)]
    pairs["numbers_differ"] = [int(numbers_in(info.at[a, "text"]) != numbers_in(info.at[b, "text"]))
                               for a, b in zip(pairs.item_a, pairs.item_b)]

    con.execute("DELETE FROM near_duplicates WHERE level = ?", (level,))
    con.executemany("INSERT INTO near_duplicates VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [(level, r.item_a, r.item_b, r.doc_a, r.doc_b, round(r.jaccard, 4), round(r.est_jaccard, 4),
                      r.pair_type, r.numbers_differ, threshold, now) for r in pairs.itertuples()])

    order = items.sort_values(["filing_date", "doc_id", "item_id"], na_position="last").item_id.tolist()
    rank = {item_id: i for i, item_id in enumerate(order)}

    if level == "document":
        con.execute("UPDATE documents SET near_duplicate_of = NULL, near_duplicate_score = NULL "
                    "WHERE status = 'active'")
        best = {}
        for r in pairs.itertuples():                     # the later document points to the earlier one
            older, newer = sorted((r.item_a, r.item_b), key=rank.get)
            if newer not in best or r.jaccard > best[newer][1]:
                best[newer] = (older, r.jaccard)
        con.executemany("UPDATE documents SET near_duplicate_of = ?, near_duplicate_score = ? WHERE doc_id = ?",
                        [(o, round(s, 4), n) for n, (o, s) in best.items()])
    else:
        uf = UnionFind()
        for r in pairs.itertuples():
            uf.union(r.item_a, r.item_b)
        clusters = defaultdict(list)
        for item_id in uf.parent:
            clusters[uf.find(item_id)].append(item_id)
        updates = []
        for members in clusters.values():
            members.sort(key=rank.get)                   # canonical = earliest-filed occurrence
            n_docs = info.loc[members, "doc_id"].nunique()
            cluster_id = f"C{rank[members[0]]:06d}"
            for k, m in enumerate(members):
                updates.append((cluster_id, len(members), n_docs, int(k == 0),
                                int(n_docs >= BOILERPLATE_MIN_DOCS), m))
        con.execute("UPDATE chunks SET dup_cluster = NULL, cluster_size = 1, cluster_docs = 1, "
                    "is_canonical = 1, is_boilerplate = 0")
        con.executemany("UPDATE chunks SET dup_cluster = ?, cluster_size = ?, cluster_docs = ?, "
                        "is_canonical = ?, is_boilerplate = ? WHERE chunk_id = ?", updates)
    con.commit()
    return pairs


# ---------------------------------------------------------------------------
# 6. Measurements: LSH validation and threshold analysis
# ---------------------------------------------------------------------------
def validate_lsh(items, sigs, shingle_sets, scored, sample_size=None, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)):
    """Compare LSH with brute force: recall of LSH at each threshold and the error
    of the MinHash estimate. Brute force is run on all items (documents) or on a
    random sample (chunks)."""
    idx = np.arange(len(items))
    if sample_size and sample_size < len(items):
        idx = np.random.default_rng(SEED).choice(idx, size=sample_size, replace=False)
    ids = items.item_id.values
    t0 = time.time()
    exact = {}
    for i, j in combinations(idx, 2):
        s = jaccard(shingle_sets[i], shingle_sets[j])
        if s >= min(thresholds):
            exact[tuple(sorted((ids[i], ids[j])))] = s
    brute_s = time.time() - t0
    found = set(zip(scored.item_a, scored.item_b))
    recall = {}
    for t in thresholds:
        true_pairs = {p for p, s in exact.items() if s >= t}
        recall[t] = (round(len(true_pairs & found) / len(true_pairs), 4) if true_pairs else None, len(true_pairs))
    err = (scored.est_jaccard - scored.jaccard).abs()
    return {"brute_force_items": len(idx), "brute_force_pairs": len(idx) * (len(idx) - 1) // 2,
            "brute_force_s": round(brute_s, 2), "lsh_recall_by_threshold": recall,
            "minhash_mae": round(float(err.mean()), 4), "minhash_max_err": round(float(err.max()), 4),
            "theoretical_se_at_0.5": round((0.25 / NUM_PERM) ** 0.5, 4)}


def analyse(db_path=DB_PATH, out_dir=REPORT_DIR):
    """Measure everything needed to choose and justify the thresholds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = connect(db_path)
    report = {}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, level, sample in ((axes[0], "document", None), (axes[1], "chunk", 1500)):
        items, sigs, sh, scored, timing = run_level(con, level)
        report[level] = {"timing": timing, "validation": validate_lsh(items, sigs, sh, scored, sample)}
        bins = np.linspace(0, 1, 41)
        counts = [int(((scored.jaccard >= lo) & (scored.jaccard < hi)).sum()) for lo, hi in zip(bins[:-1], bins[1:])]
        report[level]["candidate_histogram"] = dict(zip([f"{b:.3f}" for b in bins[:-1]], counts))
        ax.hist(scored.jaccard, bins=bins, color="#4C72B0")
        ax.set_yscale("log")
        ax.axvline(DOC_THRESHOLD if level == "document" else CHUNK_THRESHOLD, color="#C44E52", ls="--",
                   label="chosen threshold")
        ax.set_title(f"{level.title()} level: exact Jaccard of LSH candidates (n={len(scored):,})")
        ax.set_xlabel("Jaccard similarity (5-word shingles)")
        ax.set_ylabel("pairs (log scale)")
        ax.legend()
        _threshold_sample(items, scored, level, out_dir)
    j = np.linspace(0, 1, 101)
    axes[2].plot(j, lsh_probability(j), color="#4C72B0")
    axes[2].axvline((1 / BANDS) ** (1 / ROWS), color="grey", ls=":", label=f"(1/b)^(1/r) = {(1 / BANDS) ** (1 / ROWS):.2f}")
    axes[2].set_title(f"LSH candidate probability, b={BANDS}, r={ROWS}")
    axes[2].set_xlabel("Jaccard similarity")
    axes[2].set_ylabel("P(candidate)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "near_duplicate_analysis.png", dpi=130)
    (out_dir / "near_duplicate_measurements.json").write_text(json.dumps(report, indent=2, default=str))
    con.close()
    return report


def _threshold_sample(items, scored, level, out_dir, per_bin=8):
    """Pairs sampled from each similarity band, for manual inspection / labelling.
    Fill the `is_near_duplicate` column (1/0) to compute precision per band."""
    info = items.set_index("item_id")
    rows = []
    for lo in np.arange(0.3, 1.0, 0.1):
        band = scored[(scored.jaccard >= lo) & (scored.jaccard < lo + 0.1)]
        for r in band.sample(min(per_bin, len(band)), random_state=SEED).itertuples():
            a, b = info.loc[r.item_a], info.loc[r.item_b]
            rows.append({"band": f"{lo:.1f}-{lo + 0.1:.1f}", "jaccard": round(r.jaccard, 3),
                         "item_a": r.item_a, "item_b": r.item_b, "pair_type": pair_type(a, b),
                         "text_a": a.text[:600], "text_b": b.text[:600], "is_near_duplicate": ""})
    pd.DataFrame(rows).to_csv(out_dir / f"threshold_sample_{level}.csv", index=False, encoding="utf-8-sig")


def evaluate_labels(level="chunk", out_dir=REPORT_DIR):
    """After filling `is_near_duplicate` (1/0) in threshold_sample_<level>.csv:
    share of true near-duplicates per band, and precision/recall per threshold."""
    path = Path(out_dir) / f"threshold_sample_{level}.csv"
    df = pd.read_csv(path)
    df["is_near_duplicate"] = pd.to_numeric(df.is_near_duplicate, errors="coerce")
    df = df[df.is_near_duplicate.isin([0, 1])].astype({"is_near_duplicate": int})
    if df.empty:
        raise ValueError(f"No labels found in {path}. Fill the is_near_duplicate column with 1/0 "
                         f"(or run: python src/duplicate_detection.py label {level}) and save as CSV.")
    total = len(pd.read_csv(path))
    print(f"{len(df)} of {total} pairs labelled in {path.name}")
    if len(df) < total or df.is_near_duplicate.nunique() < 2:
        print(f"WARNING: results are not meaningful yet - {total - len(df)} pairs unlabelled"
              + (", and all labels have the same value" if df.is_near_duplicate.nunique() < 2 else "")
              + f". Continue with: python src/duplicate_detection.py label {level}")
    per_band = df.groupby("band").is_near_duplicate.agg(["mean", "count"]).rename(columns={"mean": "share_true"})
    rows = []
    for t in np.arange(0.3, 1.0, 0.05):
        pred = df.jaccard >= t
        tp = int((pred & (df.is_near_duplicate == 1)).sum())
        fp = int((pred & (df.is_near_duplicate == 0)).sum())
        fn = int((~pred & (df.is_near_duplicate == 1)).sum())
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * r / (p + r) if p and r else None
        rows.append({"threshold": round(t, 2), "precision": p, "recall": r, "f1": f1})
    return per_band, pd.DataFrame(rows)


def label_pairs(level="chunk", out_dir=REPORT_DIR):
    """Interactive labelling in the terminal: shows each unlabelled pair (without its
    similarity score, to avoid bias) and saves the answer after every pair, so you
    can stop with 'q' and continue later."""
    import difflib
    import textwrap
    path = Path(out_dir) / f"threshold_sample_{level}.csv"
    df = pd.read_csv(path)

    # The CSV keeps only a 600-character preview; show the FULL texts from the registry.
    con = sqlite3.connect(DB_PATH)
    if level == "chunk":
        sql = "SELECT chunk_id AS id, text FROM chunks WHERE chunk_id IN ({})"
    else:
        sql = "SELECT doc_id AS id, clean_text AS text FROM document_text WHERE doc_id IN ({})"
    ids = list(set(df.item_a) | set(df.item_b))
    full = dict(con.execute(sql.format(",".join("?" * len(ids))), ids).fetchall())
    con.close()

    def differences(a, b, max_items=8):
        """Word-level differences between the two texts: what was removed from A / added in B."""
        wa, wb = a.split(), b.split()
        out = []
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            removed, added = " ".join(wa[i1:i2]), " ".join(wb[j1:j2])
            out.append(f"  - A only: {removed[:200] or '(nothing)'}\n    + B only: {added[:200] or '(nothing)'}")
        same = sum(i2 - i1 for op, i1, i2, _, _ in
                   difflib.SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes() if op == "equal")
        header = f"  {same} of {max(len(wa), len(wb))} words identical, {len(out)} differing passage(s)"
        return "\n".join([header] + out[:max_items] + (["  ..."] if len(out) > max_items else []))
    df["is_near_duplicate"] = pd.to_numeric(df.is_near_duplicate, errors="coerce")
    todo = df.index[df.is_near_duplicate.isna()].tolist()
    order = np.random.default_rng(SEED).permutation(todo)      # shuffled: bands are not shown in order
    print(f"{len(todo)} of {len(df)} pairs still to label.  1 = near-duplicate, 0 = different, "
          f"s = skip, q = save and quit\n")
    for n, i in enumerate(order, 1):
        row = df.loc[i]
        text_a = full.get(row.item_a, str(row.text_a))
        text_b = full.get(row.item_b, str(row.text_b))
        print("=" * 100)
        print(f"Pair {n}/{len(order)}\n--- TEXT A (full) ---")
        print(textwrap.fill(text_a[:4000], 100))
        print("--- TEXT B (full) ---")
        print(textwrap.fill(text_b[:4000], 100))
        print("--- DIFFERENCES ---")
        print(differences(text_a, text_b))
        answer = ""
        while answer not in ("0", "1", "s", "q"):
            answer = input("Near-duplicate? [1/0/s/q]: ").strip().lower()
        if answer == "q":
            break
        if answer in ("0", "1"):
            df.at[i, "is_near_duplicate"] = int(answer)
            df.to_csv(path, index=False, encoding="utf-8-sig")
    done = int(df.is_near_duplicate.notna().sum())
    print(f"\nSaved {done}/{len(df)} labels to {path}")


# ---------------------------------------------------------------------------
# 7. Driver
# ---------------------------------------------------------------------------
def detect(db_path=DB_PATH, verbose=True):
    """Run detection at both levels and write the results into the registry."""
    con = connect(db_path)
    summary = {}
    for level, threshold in (("document", DOC_THRESHOLD), ("chunk", CHUNK_THRESHOLD)):
        items, sigs, sh, scored, timing = run_level(con, level)
        pairs = write_results(con, level, items, scored, threshold)
        summary[level] = {**timing, "near_duplicate_pairs": len(pairs),
                          "by_type": pairs.pair_type.value_counts().to_dict(),
                          "numbers_differ": int(pairs.numbers_differ.sum())}
        if verbose:
            print(f"{level}: {summary[level]}")
    con.close()
    return summary


if __name__ == "__main__" and "ipykernel" not in sys.modules:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "detect"
    if cmd == "analyse":
        print(json.dumps(analyse(), indent=2, default=str))
    elif cmd == "label":                         # interactive labelling of the threshold sample
        label_pairs(sys.argv[2] if len(sys.argv) > 2 else "chunk")
    elif cmd == "evaluate":                      # after labelling threshold_sample_<level>.csv
        level = sys.argv[2] if len(sys.argv) > 2 else "chunk"
        per_band, curve = evaluate_labels(level)
        print("Share of true near-duplicates per similarity band:\n", per_band.to_string())
        print("\nPrecision / recall / F1 per threshold:\n", curve.round(3).to_string(index=False))
    else:
        detect()

####valid checkkking for near duplication
#C:\Users\sudes\Desktop\FinDoc_AI
#PS C:\Users\sudes\Desktop\FinDoc_AI>
#python src/duplicate_detection.py label


    
    
import importlib, duplicate_detection
importlib.reload(duplicate_detection)          # picks up the new warning
per_band, curve = duplicate_detection.evaluate_labels("chunk")
per_band

