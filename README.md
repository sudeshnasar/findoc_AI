# FinDoc AI - Intelligent Multi-Document Investigation System

Financial document intelligence for 8 semiconductor companies (AMAT, AMD, AVGO, INTC, MU, NVDA, QCOM, TXN), fiscal years 2021-2024: annual reports (10-K), earnings press releases (8-K exhibits) and XBRL financial data from SEC EDGAR.

The system retrieves evidence with three strategies (BM25 written from scratch, dense MiniLM embeddings, structured entity/period retrieval) and a query router, answers multi-step questions, separates genuine contradictions from period / entity / scope differences, and verifies generated answers claim by claim before answering, retrieving more or abstaining.

Everything runs locally on a laptop CPU (tested: Intel i7-8550U, 16 GB RAM, no GPU).

---

## 1. Setup

```powershell
# Python 3.11 recommended
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Models (public, from the Hugging Face Hub)

Downloaded automatically on first use (or beforehand with `huggingface-cli download <name>`); afterwards everything runs offline.

| Model | Size | Used for |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 22M | dense retrieval; base of the fine-tuned intent classifier |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | 184M | NLI (contradiction checks, claim verification) |
| `Qwen/Qwen2.5-0.5B-Instruct` | 494M | answer generation (default) |
| `Qwen/Qwen2.5-1.5B-Instruct`, `google/flan-t5-small` | 1.5B, 77M | generator-size experiment only |
| `BAAI/bge-small-en-v1.5`, `sentence-transformers/all-mpnet-base-v2` | 33M, 110M | embedding-model experiment only |

Trained in this project (in `models/`): `query_intent_minilm/` (fine-tuned MiniLM intent classifier), `doc_type_classifier.joblib` (TF-IDF + logistic regression).

Some code loads models with `local_files_only=True`. If a model is not in the cache yet, download it once first:

```powershell
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct
```

---

## 2. Data

All documents are public filings from **SEC EDGAR** (lawful public access; no login needed).

| Source | What | Where it is stored |
|---|---|---|
| 10-K annual reports (HTML) | `https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=<CIK>&type=10-K` | `data/annual_reports/<TICKER>/` |
| Earnings press releases (8-K, exhibit 99.1, HTML) | `https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=<CIK>&type=8-K` | `data/press_releases/<TICKER>/` |
| XBRL financial data | `https://data.sec.gov/api/xbrl/companyfacts/CIK<10-digit CIK>.json` | `data/xbrl_data/<TICKER>/<TICKER>_companyfacts.json` |

The SEC asks automated clients to identify themselves in the `User-Agent` header (name and contact e-mail) and to stay below 10 requests per second; see <https://www.sec.gov/os/accessing-edgar-data>. Set your own contact in `src/Data_extraction.py` before downloading.

The submitted project folder already contains the downloaded documents and the built registry (`data/registry/findoc_registry.db`), so the steps in section 3 are only needed to rebuild from scratch.

---

## 3. Build the pipeline (from raw files to indexes)

Run every command from the project folder (`FinDoc_AI`).

```powershell
python src/Data_extraction.py                     # download filings and XBRL data (SEC EDGAR)
python src/registry.py build                      # parse, clean, section, chunk, deduplicate -> SQLite registry
python src/duplicate_detection.py                 # near-duplicate chunks / documents
python src/entity_relation_extraction.py run      # entities, financial facts, relations (spaCy + rules)
python src/document_classifier.py train           # document-type classifier
python src/query_intent.py data                   # intent training data (synthetic) ...
python src/query_intent.py evaluate               # ... fine-tune MiniLM and compare with baselines
python src/retrieval.py build                     # BM25 + dense indexes (data/index/)
```

Add a single new document: `python src/registry.py add <file> [TICKER]` (or use the app's Upload page).

---

## 4. Run the application

```powershell
streamlit run src/app.py --server.headless true --browser.gatherUsageStats false
```

Then open http://localhost:8501 in a browser (`--server.headless true` skips Streamlit's first-run e-mail prompt). Pages:

| Page | What the examiner can do |
|---|---|
| Search & compare | submit any query; see the results of BM25, dense, structured, fusion and the router side by side, with ranks, scores, timings and overlap |
| Verified answer | generated answer with a verdict and reason for every claim; extra retrieval or abstention |
| Multi-step | decomposition plan, intermediate results and evidence; ablation switch (skip the first hop) |
| Evidence report | supported facts, conflicts, explained differences, inferences, missing information, sources |
| Upload document | add a new .htm/.html/.pdf/.txt file; it is parsed, chunked and indexed immediately |
| Corpus | documents, chunks, facts and relations in the registry |

First start takes ~30 s (index loading); the first verified answer ~30 s more (model loading), then 20-140 s per question on a CPU.

---

## 5. Reproduce the evaluation

Evaluation dataset: `evaluation/queries/` (60 queries, reference answers, evidence, relevance labels; see `evaluation/queries/DATASET.md`).
All results: `evaluation/RESULTS.md`.

| Section | Command | Output | Time (this laptop, where measured) |
|---|---|---|---|
| Relevance labels | `python src/eval_queries.py qrels` | `evaluation/queries/qrels.csv` | - |
| B/C retrieval | `python src/eval_retrieval.py` | `evaluation/retrieval/` | - |
| C intent classifier | `python src/query_intent.py evaluate` | `evaluation/intent/` | ~4 min per training run |
| C NLI | `python src/nli_contradiction.py evaluate` | `evaluation/nli/` | - |
| C document type | `python src/document_classifier.py evaluate` | `evaluation/classifier/` | ~1 min |
| D multi-step | `python src/multistep.py evaluate` | `evaluation/multistep/` | - |
| E contradictions | `python src/evidence_intel.py evaluate` | `evaluation/contradiction/` | - |
| F verifier (claims) | `python src/verify.py claims` | `evaluation/verification/claims_*` | ~1 h |
| F missing information | `python src/verify.py coverage` | `evaluation/verification/coverage_*` | - |
| F end to end | `python src/verify.py endtoend` | `evaluation/verification/endtoend_*` | ~2 h (resumable) |
| G resources | `python src/resource_experiments.py all` (or `chunks`, `embed`, `ann`, `depth`, `context`, `models`) | `evaluation/resources/` | ~4-6 h |
| Failure analysis | `python src/failure_analysis.py` | `evaluation/failure_analysis/` | seconds |

Random seeds are fixed (2026 / 13 where used). Generation uses greedy decoding, so answers are deterministic for the same model and passages. Timings depend on the machine and on other running programs.

---

## 6. Project structure

```
src/
  Data_extraction.py, Data_preprocessing.py     download and first cleaning
  registry.py                                   document registry: parse, section, chunk, dedupe (SQLite)
  press_release_cleaning.py, section_extraction.py, xbrl_processing.py
  duplicate_detection.py                        exact and near-duplicate detection
  entity_relation_extraction.py                 entities, facts, relations
  document_classifier.py, query_intent.py, nli_contradiction.py   transformer tasks (section C)
  retrieval.py                                  BM25 (from scratch), dense, structured, router, fusion
  multistep.py                                  multi-step retrieval (section D)
  evidence_intel.py                             contradiction and evidence intelligence (section E)
  verify.py                                     generation + claim verification + abstention (section F)
  resource_experiments.py                       resource-constrained experiments (section G)
  eval_queries.py, eval_retrieval.py, failure_analysis.py   evaluation
  app.py                                        Streamlit application
data/        raw and processed documents, registry, indexes
models/      trained classifiers
evaluation/  datasets, results, RESULTS.md
```

---

## 7. Configuration (final, justified by the experiments in `evaluation/RESULTS.md`)

| Setting | Value | Where |
|---|---|---|
| Chunks | ~300 words, 50-word overlap, within sections; tables separate | `registry.py` `CHUNK_WORDS`, `CHUNK_OVERLAP` |
| BM25 | k1 = 1.5, b = 0.75 | `retrieval.py` `BM25Index` |
| Dense | all-MiniLM-L6-v2, 170-word windows, exact cosine search | `retrieval.py` `DENSE_MODEL`, `DenseIndex` |
| Fusion | reciprocal rank fusion, k = 60 | `retrieval.py` `RRF_K` |
| Passages to the generator | 5, max 180 words each | `verify.py` `K_PASSAGES`, `PASSAGE_WORDS` |
| Generator | Qwen2.5-0.5B-Instruct, greedy, max 110 new tokens | `verify.py` `GEN_MODEL` |
| Verification | numbers + entities + period + NLI (DeBERTa), 1 retry | `verify.py` `Verifier`, `SelfEvaluatingQA` |
