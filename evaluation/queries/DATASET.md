# FinDoc AI evaluation dataset

Files in `evaluation/queries/`:

| File | Content |
|---|---|
| `eval_queries.csv` | the 60 test queries: reference answer, source, evidence passage, verification, split |
| `qrels.csv` | relevance labels (query, chunk, grade 1 = partly relevant, 2 = contains the answer) |
| `relevance_pool.csv` | the pooled chunks that were judged by hand (user or AI) |

The queries are defined in `src/eval_queries.py` (`QUERIES`); answer-matching rules are in `ANSWER_CRITERIA` and `value_criteria`.

## 1. Queries

60 distinct queries (no duplicates), about the 8 companies (AMAT, AMD, AVGO, INTC, MU, NVDA, QCOM, TXN), fiscal years 2021-2024.

| Type | n | Tests |
|---|---|---|
| exact | 10 | exact terminology ("IDM 2.0", "CHIPS Act") |
| semantic | 10 | paraphrase / explanation, no shared keywords required |
| numeric | 10 | a single reported figure |
| relationship | 10 | acquisitions, executives, partners |
| temporal | 8 | trends across periods |
| comparison | 6 | two or more companies |
| multihop | 6 | answer needs evidence from several steps |

Intents: explanation 11, fact lookup 11, relationship 11, exact term 10, trend 10, comparison 7.

## 2. Reference answers and their verification

- Source of the reference answer: 26 from SEC XBRL financial data (the reported value), 34 drafted with AI assistance from the documents.
- **All 60 reference answers were reviewed by the student** (`reviewed` = 1).
- Each reference answer is also linked to a supporting passage in the corpus (`evidence_chunk`, `evidence_text`); how that link was found (`verified_by`):

| Evidence check | n |
|---|---|
| answer string found automatically in the source passage | 48 |
| passage checked by AI (Claude) from the chunk text | 9 |
| passage checked by the student | 2 |
| no supporting passage found (S05) | 1 |

S05 ("What does Applied Materials say about demand from China?") has a reviewed reference answer but no single passage that states it; it is kept and reported as such.

## 3. Relevance labels (qrels)

3,057 (query, chunk) pairs: 1,926 grade 2, 1,131 grade 1; between 2 and 272 relevant chunks per query (median 24.5).

| Label source | Pairs |
|---|---|
| automatic answer matching (a chunk is relevant if it states the reference answer, with company / year filters) | 3,007 |
| judged by AI (Claude) from the chunk text - semantic queries S01-S10, which have no answer string | 34 |
| judged by the student | 16 |

Relevance labels are therefore mostly automatic or AI-made, not human judgements.

## 4. Separation from training and tuning data

| Data | Overlap with the 60 test queries |
|---|---|
| intent classifier training set (`data/intent/train_synthetic.csv`, 2,100 queries) | none (checked by normalised exact text; the training code refuses any overlap) |
| multi-step rules (section D) | M01-M06 were used to develop the rules; held-out test H01-H09 is separate and not part of this set |
| verifier (section F) | N01 was a smoke-test question during development; the verifier's own test (200 claims) is built from XBRL facts, with development facts excluded |
| contradiction pairs (section E) | separate set of 42 pairs |

The 7 exposed queries are marked `split = dev_exposed` in `eval_queries.csv` (53 remain `test`). Results should be reported on all 60 and on the 53 clean test queries.

Answer-matching rules were corrected three times while building the set (T02 and T08: quarterly trends need one value; C01: year filter added). These changes fixed the grading, not the system: they were triggered by checking the labels themselves (no passage could match, or too many matched), not by system results.

## 5. Known limitations

- Answer matching checks for the reference figures / key terms, so it is lenient: in section F it accepted two wrong generated answers (M03 "Gelsinger was CFO", R07 "NVIDIA completed the Arm acquisition"). Retrieval labels share this weakness and favour lexical (BM25) retrieval.
- Most relevance labels are automatic or AI-made (section 3).
- 60 queries is a small set; per-type results (6-10 queries) have wide uncertainty.
- AI assistance (drafting queries and reference answers, judging S01-S10, evidence checks) is declared in the AI usage declaration.
