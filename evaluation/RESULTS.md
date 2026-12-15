# FinDoc AI - evaluation results

All numbers come from saved result files in `evaluation/` (file named under each table) and can be recomputed from them. Dataset: see `evaluation/queries/DATASET.md` (60 queries, 7 types; 53 never seen during development = clean test split).

Hardware for every timing: laptop CPU Intel i7-8550U (4 cores), 16 GB RAM, no GPU, other applications open.

---

## 1. Retrieval (sections B and C)

60 queries, k = 10. Labels: 3,007 automatic answer matching, 34 AI-judged (semantic queries), 16 by the student.
`retrieval/retrieval_results.json`, per query: `retrieval/retrieval_per_query.csv`

| Method | Hit@1 | Hit@5 | MRR@10 | nDCG@10 | Median latency |
|---|---|---|---|---|---|
| **BM25** (from scratch) | **0.617** | 0.833 | **0.710** | **0.584** | 13.5 ms |
| Dense (MiniLM-L6) | 0.317 | 0.600 | 0.441 | 0.378 | 31.2 ms |
| Structured (entities, periods, relations) | 0.300 | 0.467 | 0.371 | 0.219 | 83.2 ms |
| BM25 + dense (RRF) | 0.550 | 0.767 | 0.639 | 0.526 | 62.9 ms |
| All three (RRF) | 0.533 | **0.850** | 0.659 | 0.509 | 109.5 ms |
| Auto (query router - system default) | 0.550 | 0.817 | 0.661 | 0.514 | 105.4 ms |

MRR by query type:

| Type | BM25 | Dense | Structured | Auto |
|---|---|---|---|---|
| exact | 0.93 | 0.73 | 0.20 | **1.00** |
| numeric | **0.76** | 0.16 | 0.73 | 0.56 |
| relationship | **0.80** | 0.51 | 0.78 | **0.80** |
| semantic | **0.65** | 0.49 | 0.00 | 0.53 |
| temporal | **0.56** | 0.13 | 0.14 | 0.44 |
| comparison | 0.23 | 0.35 | **0.46** | 0.45 |
| multihop | **0.88** | 0.73 | 0.20 | 0.75 |

Significance (paired randomisation test, MRR): dense vs BM25 -0.27, p = 0.0004; auto vs BM25 -0.05, p = 0.34; dense vs BM25 on semantic queries only -0.16, p = 0.31.

Clean test split (53 queries, `failure_analysis/retrieval_all_vs_clean.csv`): same ranking; BM25 MRR 0.686, auto 0.654, dense 0.417.

---

## 2. Transformer tasks (section C)

| Task | Best model | Result | Baseline(s) |
|---|---|---|---|
| Query intent (6 classes, 120 hand-written test queries) | **MiniLM fine-tuned** (22.7M) | accuracy 0.997 (± 0.004 over seeds), 15.8 ms/query | TF-IDF + LR 0.942; frozen MiniLM + LR 0.950; zero-shot NLI 0.667 (7.4 s/query); rules 0.758; majority 0.167 |
| Financial NLI (fact pairs) | rules + DeBERTa hybrid | financial test acc 0.992; hand-written 0.917 | DeBERTa zero-shot: financial 0.611, hand-written 0.944; lexical 0.571 |
| Document type (237 docs) | rules with metadata / hybrid | acc 1.0 | TF-IDF + LR 0.979 (stratified), 0.840 leave-company-out; majority 0.553 |
| Semantic similarity retrieval | MiniLM dense | MRR 0.441 | BM25 0.710 (see section 1) |

Files: `intent/intent_results.json`, `nli/nli_results.json`, `classifier/classifier_results.json`.

---

## 3. Multi-step retrieval (section D)

15 questions that need two hops: 6 development (M01-M06), 9 held out (H01-H09, rules frozen before running them).
`multistep/multistep_summary.json`

| | Development (6) | Held-out test (9) |
|---|---|---|
| Multi-step answer correct | 100% | **89%** (8/9) |
| First hop correct | 100% | 78% |
| **Ablation: without the first hop** | 0% | **11%** |
| Single-pass retrieval baseline | 33% | 33% |
| Top-1 passage holds all evidence | 17% | 11% |
| No chunk in the corpus holds all evidence | 67% | 44% |

---

## 4. Contradiction and evidence intelligence (section E)

42 labelled pairs (6 per category), `contradiction/contradiction_results.json`

| Method | Category accuracy | Contradiction F1 | False alarms |
|---|---|---|---|
| **Rules (period / entity / scope / revision checks)** | 0.976 | **1.00** | **0%** |
| DeBERTa NLI zero-shot | - | 0.36 | 58% |
| Rules + NLI hybrid (from section C) | - | 0.25 | 61% |

Real documents: 40 restatements -> 39 classified as revision; 3 preliminary vs final figures -> consistent. Scan of 2,079 claims: 548 flagged contradictions (98 high confidence); a manual check (by Claude) of 15 high-confidence flags found **0 genuine contradictions, 15 extraction errors**.

---

## 5. Self-evaluating generation (section F)

### 5a. Verifier tested on its own (200 claims from 40 XBRL facts)
`verification/claims_results.json`

| Method | Accuracy | F1 (unsupported) | AUROC |
|---|---|---|---|
| **Verifier** (figures + entities + period + NLI) | **0.960** | **0.975** | **0.982** |
| Ablation: verifier without NLI | 0.965 | 0.978 | 0.978 |
| NLI only (DeBERTa) * | 0.885 | 0.931 | 0.878 |
| LLM judge (Qwen 0.5B) * | 0.850 | 0.905 | 0.877 |
| Lexical overlap * | 0.810 | 0.892 | 0.692 |

\* threshold tuned on the test claims (best case for the baseline).
False alarms on correct claims: verifier 2.5%, LLM judge 57.5%.

### 5b. Missing-information check (192 answers with parts removed)
`verification/coverage_results.json`: rules 0.979 accuracy (recall 1.0); LLM "is it complete?" 0.755 with a tuned threshold, 0.380 at 0.5 (it says "complete" to almost everything); word overlap 0.714.

### 5c. End to end (62 questions: 50 answerable, 12 unanswerable)
`verification/endtoend_results.json`, clean split: `failure_analysis/endtoend_all_vs_clean.csv`

| | All | Clean test |
|---|---|---|
| Accuracy without verification | 72.0% | 67.4% |
| Answerable questions answered with verification | 64.0% | 65.1% |
| Accuracy of the answers given | 78.1% | 75.0% |
| Unanswerable questions correctly refused | 91.7% (11/12) | 91.7% |
| Unanswerable answered without verification | 10/12 hallucinated | |

LLM self-check as a decision (P(yes) >= 0.5): blocks nothing (same as no verification). As a ranking score it detects wrong answers better than the verifier score: AUROC 0.78 vs 0.67.

---

## 6. Resource-constrained experiments (section G)

`resources/` - completed so far:

**Chunk size** (full corpus, 50 answerable queries, answer matching), `resources/chunk_size.csv`

| Chunks | BM25 MRR | Dense MRR | Dense build time |
|---|---|---|---|
| **System chunks (~280 words, document-aware)** | **0.720** | 0.441 | 23 min |
| 512 words | 0.652 | 0.502 | 22 min |
| 256 words | 0.551 | 0.484 | 24 min |
| 128 words | 0.492 | 0.451 | 17 min |

**Retrieval depth** (Qwen 0.5B, 25 questions), `resources/retrieval_depth.csv`

| k | Evidence in context | Accuracy | Prompt tokens | Median s | p90 s |
|---|---|---|---|---|---|
| 1 | 40% | 48% | 372 | 10.0 | 15.7 |
| 3 | 64% | 60% | 951 | 15.3 | 22.1 |
| **5** | 76% | **72%** | 1,534 | 21.6 | 28.7 |
| 10 | 80% | 72% | 2,958 | 29.8 | 43.3 |

**Exact vs approximate (IVF, from scratch)**, 17,281 vectors, `resources/exact_vs_approximate.csv`: searching 8 of 64 clusters (14% of vectors) gives recall@10 0.997 and the same MRR as exact search, but takes 2.0 ms vs 1.0 ms for exact search (one numpy matrix product). IVF is only faster when it scans < ~5% of the vectors (0.1-0.4 ms), with recall 0.54-0.93. -> keep exact search at this scale.

**Context length** (10 passages cut to a budget, Qwen 0.5B, 25 questions), `resources/context_length.csv`: 512 tokens 56% (median 9.6 s); 2,048 tokens 68% (17.9 s). Five whole passages (~1,500 tokens) reach 72% (depth table).

**Generator size** (k = 5, 25 questions), `resources/generator_size.csv`

| Model | Accuracy | Median s | p90 s | Tokens/s | RAM | "Not found" answers |
|---|---|---|---|---|---|---|
| flan-t5-small (77M) | 20% | 1.4 | 2.0 | 8.5 | 0.3 GB | 0 |
| **Qwen2.5-0.5B** | **72%** | 14.3 | 19.1 | 2.4 | 1.9 GB | 1 |
| Qwen2.5-1.5B | 56% | 46.9 | 66.5 | 0.7 | 4.3 GB | 6 |

**Embedding models** (sampled corpus: 1,332 answer chunks + 500 random, 1,832 chunks), `resources/embedding_models.csv`

| Model | MRR@10 | Hit@1 | Encode ms / window | Query ms |
|---|---|---|---|---|
| MiniLM-L6 (22M, 384-d) | 0.627 | 0.50 | 57 | 17 |
| **bge-small (33M, 384-d)** | **0.682** | **0.58** | 161 | 42 |
| mpnet-base (110M, 768-d) | 0.661 | 0.52 | 593 (upper bound: overlapped with an app test) | 58 |

Memory per embedding model was logged but is unreliable (memory freed from the previous model distorted the difference) and is not reported. Timings in different tables come from separate runs; compare within a table only.

---

## 7. Ablation studies

| Component removed | Effect | Section |
|---|---|---|
| First hop of multi-step retrieval | test accuracy 89% -> 11% | D |
| NLI in the verifier | no change on numeric claims (0.960 -> 0.965) | F |
| Metadata filters (BM25) | MRR 0.710 -> 0.681 (p = 0.07) | B |
| Metadata filters (dense) | no change (59/60 identical top-10 lists) | B |
| Verification loop | unanswerable refused 2/12 -> 11/12; answered 96% -> 64% | F |

---

## 8. Failure analysis

`failure_analysis/endtoend_failure_causes.csv`, `failure_summary.json` (script: `src/failure_analysis.py`)

Every one of the 62 end-to-end questions assigned one outcome:

| Outcome | n | Meaning |
|---|---|---|
| correct answer | 25 | answered and right |
| correct abstention | 18 | refused a wrong first answer or an unanswerable question |
| **over-strict verifier** | 8 | refused a right first answer |
| retrieval miss | 4 | answered wrong; no answer passage in the top 5 |
| generation error | 3 | answered wrong although the answer passage was retrieved |
| grading error | 3 | automatic grading wrong (manual check by Claude: M03, R07, C01) |
| hallucination (unanswerable) | 1 | U09 "AMD net income fiscal 2027": the model speculated |

By type: temporal questions fail most (3 of 4 retrieval misses, 2 over-strict refusals); relationship questions cause most over-strict refusals (3 of 8).

Why the verifier rejected claims (all end-to-end claims): figure not found 23, period mismatch 15, NLI not entailed 12, company/person mismatch 8, NLI contradiction 6.

Retrieval: 3 queries are missed by every method (no answer chunk in any top 10):
- S05 "What does Applied Materials say about demand from China?" - no single passage states the reference answer;
- T03, T05 (multi-year trends 2021-2024) - the answer is spread over four annual reports; no chunk holds enough of the values.

Representative failures:
- Over-strict: "Broadcom acquired VMware in 2023" is correct, but NLI gave entailment 0.00 because the source says "completed the acquisition ... November 22, 2023" (paraphrase).
- Generation error: "Broadcom's quarterly revenue in fiscal 2024 ... was approximately $51.0 billion" (T08) - the answer passage was retrieved, but the model reported a full-year-sized figure as quarterly revenue.
- Verifier false accept: "Texas Instruments' operating income in 2022 was $61 million" (N07) - the right passage was not retrieved; "$61 million" occurs in a TXN 10-K FY2022 table for a different line item, so the figure, company and period checks all passed. The verifier checks that a figure is present, not which row of a table it belongs to.

("Answer passage in the top 5" is taken from the retrieval evaluation's auto-router ranking, a close proxy for the passages the generator saw.)
- Contradiction scan: all 15 checked high-confidence contradictions were extraction errors (wrong value attached to a metric), not conflicts between documents.

---

## 9. Unexpected results and their explanation

1. **Dense retrieval is much worse than BM25** (MRR 0.44 vs 0.71), even on semantic queries (0.49 vs 0.65, not significant). Financial queries hinge on exact names, tickers, periods and figures; MiniLM was trained on general web text, its 256-token window cuts long chunks, and the labels (answer matching) favour passages with the exact terms.
2. **The query router (system default) does not beat plain BM25** (MRR 0.66 vs 0.71, p = 0.34). It helps exact and comparison queries but hurts numeric and temporal ones, where it adds weaker structured / dense results.
3. **The verifier without NLI is as good as with NLI** on the claim test: those claims are all numeric, so the figure / entity / period checks decide. NLI only matters for claims without figures - and there it is the main cause of over-strict refusals (paraphrases).
4. **The LLM self-check ranks answers better than the verifier** (AUROC 0.78 vs 0.67), although as a yes/no decision it blocks nothing. Reason: the verifier score is near 0 or 1 (coarse), the LLM probability is continuous. Combining both is the obvious next step; it was not tuned on this test set.
5. **Document-aware chunks beat every fixed chunk size for BM25,** and larger fixed chunks beat smaller ones: small windows separate a figure from its company, period and metric name.
6. **10 passages are no better than 5** for the 0.5B generator (72% both) but cost 38% more time.
7. **Contradiction detection on real documents finds extraction errors, not conflicts:** in a consistent corpus of official filings, genuine contradictions are rare; precision depends on the claim extractor.
8. **The larger generator (Qwen 1.5B) is worse than the 0.5B model** (56% vs 72%) and 3x slower: it answers "Not found in the documents" more often (6 vs 1 of 25), which answer matching counts as wrong - a more cautious model is penalised by this metric.
9. **The approximate index (IVF, from scratch) is slower than exact search** at equal quality (2.0 vs 1.0 ms): with 17k vectors one optimised matrix product beats the overhead of selecting and gathering clusters.

---

## 10. Limitations

- Relevance labels are mostly automatic answer matching (3,007 of 3,057) or AI-judged (34); only 16 are human. Answer matching is lenient (accepted wrong answers in M03, R07) and favours lexical retrieval.
- Small test sets: 60 queries, 15 multi-step questions, 42 contradiction pairs, 25 questions for generation experiments; per-type results (6-10 queries) are uncertain.
- The claim test (F) and contradiction pairs (E) are built from templates / written with AI assistance; they are easier than free text, which is why the end-to-end results are lower than the isolated ones.
- Baseline thresholds in F were tuned on the test data (favours the baselines).
- 7 queries were seen during development; results are also reported on the 53 clean ones.
- One CPU laptop; timings vary with other running applications; models larger than 1.5B parameters could not be tested.
- The generator (Qwen2.5-0.5B) is small: many errors come from generation, not retrieval.
- AI assistance (code, query and reference drafting, AI judgements and manual checks) is declared in the AI usage declaration.
