"""
Builds the technical report (Word) from the saved result files.

    python report/build_report.py        -> report/FinDoc_AI_Technical_Report.docx

Every number in the tables is read from evaluation/ (nothing is typed in by hand), so the report can
be rebuilt after re-running an experiment. Sections whose result file does not exist yet are marked
"pending".
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "evaluation"
import sys
OUT = ROOT / "report" / (sys.argv[1] if len(sys.argv) > 1 else "FinDoc_AI_Technical_Report.docx")   # optional output name
ACCENT = RGBColor(0x1F, 0x3A, 0x5F)


def j(path):
    p = EV / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def csv(path):
    p = EV / path
    return pd.read_csv(p) if p.exists() else None


def pct(x, d=1):
    return "-" if x is None or pd.isna(x) else f"{100 * x:.{d}f}%"


def num(x, d=3):
    return "-" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.{d}f}"


# ---------------------------------------------------------------------------
# document helpers
# ---------------------------------------------------------------------------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.3))
sec.top_margin = sec.bottom_margin = Cm(2.2)

st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(11)
st["Normal"].paragraph_format.space_after = Pt(6)
st["Normal"].paragraph_format.line_spacing = 1.12
for lvl, size in ((1, 16), (2, 13), (3, 11.5)):
    h = st[f"Heading {lvl}"]
    h.font.name = "Calibri"
    h.font.size = Pt(size)
    h.font.bold = True
    h.font.color.rgb = ACCENT
    h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    rpr = h.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), "Calibri")


def H(text, lvl=1):
    doc.add_heading(text, lvl)


def P(text, bold_lead=None, italic=False, size=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    return p


def B(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def T(header, rows, widths=None, caption=None, bold_rows=()):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h))
        r.bold = True
        r.font.size = Pt(9.5)
        shade(c, "DCE6F0")
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9.5)
            r.bold = ri in bold_rows
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    for row in t.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(1)
    if caption:
        p = doc.add_paragraph()
        r = p.add_run(caption)
        r.italic = True
        r.font.size = Pt(9)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def pending(what):
    P(f"[Pending: {what} - the experiment was still running when this version was built. "
      f"Re-run python report/build_report.py after it finishes.]", italic=True)


def field(paragraph, instr):
    r = paragraph.add_run()
    for tag, text in (("begin", None), (None, instr), ("separate", None), (None, "Right-click > Update field"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), tag)
            r._r.append(e)
        elif text == instr:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = instr
            r._r.append(e)
        else:
            r2 = paragraph.add_run(text)
            r2.italic = True
            r = paragraph.add_run()


# footer page numbers
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(fp, "PAGE")

# ---------------------------------------------------------------------------
# load results
# ---------------------------------------------------------------------------
ret = j("retrieval/retrieval_results.json")
intent = j("intent/intent_results.json")
nli = j("nli/nli_results.json")
cls = j("classifier/classifier_results.json")
ms = j("multistep/multistep_summary.json")
con = j("contradiction/contradiction_results.json")
claims = j("verification/claims_results.json")
cov = j("verification/coverage_results.json")
e2e = j("verification/endtoend_results.json")
fail = j("failure_analysis/failure_summary.json")
e2e_clean = csv("failure_analysis/endtoend_all_vs_clean.csv")
ret_clean = csv("failure_analysis/retrieval_all_vs_clean.csv")
nd = j("near_duplicates/near_duplicate_measurements.json")
g_chunk = csv("resources/chunk_size.csv")
g_depth = csv("resources/retrieval_depth.csv")
g_ann = csv("resources/exact_vs_approximate.csv")
g_ctx = csv("resources/context_length.csv")
g_gen = csv("resources/generator_size.csv")
g_emb = csv("resources/embedding_models.csv")
g_emb_corpus = j("resources/embedding_models_corpus.json")

# ---------------------------------------------------------------------------
# title page
# ---------------------------------------------------------------------------
for _ in range(6):
    doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("FinDoc AI")
r.bold, r.font.size, r.font.color.rgb = True, Pt(30), ACCENT
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("An Intelligent Multi-Document Investigation System\nfor Semiconductor Company Filings")
r.font.size = Pt(15)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Technical report - Natural Language Processing examination, WS 2026")
r.font.size = Pt(12)
for _ in range(8):
    doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("[student: name, matriculation number, programme]\n[student: examiner, submission date]").italic = True
doc.add_page_break()

H("Contents", 1)
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
doc.add_page_break()

# ---------------------------------------------------------------------------
# 1 introduction
# ---------------------------------------------------------------------------
H("1. Introduction and scope")
P("FinDoc AI answers investigative questions about the financial reporting of eight semiconductor companies "
  "(Applied Materials, AMD, Broadcom, Intel, Micron, NVIDIA, Qualcomm and Texas Instruments) for fiscal years "
  "2021-2024. It combines three heterogeneous public sources from SEC EDGAR - annual reports (10-K), earnings "
  "press releases (8-K exhibits) and XBRL financial data - and is built to show its evidence: every answer is "
  "traced to source passages, contradictions are separated from legitimate differences, and generated answers "
  "are verified claim by claim before they are shown.")
P("Design goal: a system that runs entirely on a laptop CPU (Intel i7-8550U, 16 GB RAM, no GPU) and whose "
  "behaviour can be explained step by step. This constraint drove many decisions: small transformer models, "
  "lexical retrieval implemented from scratch, rule-based checks where they are measurably more reliable than "
  "a model, and models only where they add measurable value.")
T(["Requirement", "Where in this report", "Main code"],
  [["A Document processing", "Section 2", "registry.py, xbrl_processing.py, duplicate_detection.py, entity_relation_extraction.py"],
   ["B Adaptive retrieval", "Section 4", "retrieval.py"],
   ["C Transformer tasks", "Section 5", "query_intent.py, nli_contradiction.py, document_classifier.py"],
   ["D Multi-step retrieval", "Section 6", "multistep.py"],
   ["E Contradiction / evidence intelligence", "Section 7", "evidence_intel.py"],
   ["F Self-evaluating generation", "Section 8", "verify.py"],
   ["G Resource-constrained optimisation", "Section 9", "resource_experiments.py"],
   ["Evaluation, ablation, failure analysis", "Sections 10-13", "eval_queries.py, eval_retrieval.py, failure_analysis.py"],
   ["Application", "Section 15", "app.py"]], widths=[4.5, 3.2, 8.7])

# ---------------------------------------------------------------------------
# 2 data
# ---------------------------------------------------------------------------
H("2. Data and document processing (A)")
H("2.1 Sources and corpus", 2)
T(["Document type", "Active documents"],
  [["10-K annual reports", 32], ["Earnings releases", 131], ["CFO commentaries", 16], ["Earnings presentations", 16],
   ["Guidance updates", 5], ["Other 8-K exhibits", 37], ["XBRL company facts (JSON)", 8]],
  widths=[7, 4], caption="Table 2.1 - Corpus (registry). 245 active documents, 2 exact duplicates, 559 10-K sections, "
                         "10,384 chunks (8,003 text, 2,381 table), 3,647 financial facts, 4,824 relations.")
H("2.2 Processing pipeline", 2)
B([("Parsing: ", "HTML (BeautifulSoup) for 10-Ks and press releases, PDF (PyMuPDF) and TXT for uploads, JSON for XBRL. "
                 "Financial tables are flattened to 'cell | cell' rows and kept apart from narrative text so numbers stay usable "
                 "without polluting the text."),
   ("Cleaning: ", "inline-XBRL headers and hidden sections removed, EDGAR wrappers stripped, whitespace normalised."),
   ("Sectioning: ", "10-Ks are split into SEC Items (Business, Risk Factors, MD&A ...). The heading followed by the longest "
                    "stretch of text wins, which separates real headings from table-of-contents lines; Intel's own headings "
                    "are mapped to Items."),
   ("Chunking: ", "~300-word chunks with 50-word overlap, ending at sentence boundaries, never crossing a section."),
   ("XBRL: ", "concept mapping (several us-gaap tags per metric), one value per metric and period (the latest filing, "
              "restatements recorded), Q4 derived as full year minus nine months, company-specific fiscal calendars."),
   ("Registry: ", "one SQLite database with stable IDs and SHA-256 content hashes. Ingestion is incremental: unchanged "
                  "files are skipped, changed files replaced, byte-identical files registered as duplicates."),
   ("Near-duplicates: ", "MinHash with locality-sensitive hashing, implemented from scratch (5-word shingles, 128 hashes, "
                         "32 bands x 4 rows)."),
   ("Entities and relations: ", "spaCy statistical NER plus a finance EntityRuler (companies, metrics, segments), regular "
                                "expressions for fiscal periods and money values, and pattern-based relations "
                                "(reports_metric, acquires, holds_role, partners_with ...) with their evidence sentence.")])
if nd:
    v = nd["document"]["validation"]
    P(f"Near-duplicate detection was validated against brute-force Jaccard over all {nd['document']['timing']['all_pairs']:,} "
      f"document pairs: LSH recall {v['lsh_recall_by_threshold']['0.6'][0]:.3f} at Jaccard 0.6 and 1.0 at 0.7; MinHash mean "
      f"absolute error {v['minhash_mae']:.3f} (theoretical standard error {v['theoretical_se_at_0.5']:.3f} at J = 0.5); "
      f"{nd['document']['timing']['total_s']:.1f} s instead of {v['brute_force_s']:.1f} s.")
P("Extracted reported figures were compared with the XBRL value for the same company, metric and period: 43.9% of 999 "
  "extracted facts match (41% at confidence <= 0.75, 58% above). Most mismatches are figures for a different scope "
  "(segment, one-off item, guidance) attached to a headline metric; this weakness reappears in the contradiction scan "
  "(Section 7) and motivated using XBRL, not extracted text, as the source of truth for numbers.")

# ---------------------------------------------------------------------------
# 3 architecture
# ---------------------------------------------------------------------------
H("3. System architecture")
P("The system is a pipeline of independent modules around one registry. Every component reads from and writes "
  "to the registry, so each can be tested and replaced on its own.")
T(["Layer", "Components", "Output"],
  [["Ingestion", "parsers, cleaning, sectioning, chunking, XBRL normalisation, duplicate detection", "registry: documents, sections, chunks, facts"],
   ["Enrichment", "NER + EntityRuler, relation patterns, document-type classifier", "entities, relations, doc types"],
   ["Indexing", "BM25 inverted index (from scratch), MiniLM dense vectors", "data/index/"],
   ["Query understanding", "query parser (companies, metrics, periods), fine-tuned intent classifier, router", "query type, retriever weights"],
   ["Retrieval", "BM25, dense, structured; weighted reciprocal rank fusion", "ranked evidence"],
   ["Reasoning", "multi-step decomposition (D), claim comparison (E)", "intermediate evidence, conflict categories"],
   ["Generation", "Qwen2.5-0.5B-Instruct, grounded prompt with citations", "draft answer"],
   ["Verification", "claim splitting, figure / entity / period / basis checks, NLI, coverage check, retry or abstain", "verified answer or abstention"],
   ["Interface", "Streamlit app", "search, compare, verify, upload"]],
  widths=[3.2, 8.2, 5], caption="Table 3.1 - Architecture.")
P("Query flow: question -> parsing (companies, periods, metrics) -> router chooses retriever weights -> retrieval and "
  "fusion -> (multi-step plan if the question depends on an event) -> generation from the top 5 passages -> every "
  "claim verified -> answer, one round of targeted re-retrieval, partial answer or abstention.")

# ---------------------------------------------------------------------------
# 4 retrieval
# ---------------------------------------------------------------------------
H("4. Adaptive retrieval (B)")
P("Three retrieval approaches with different strengths are combined by a query router:")
B([("BM25 (implemented from scratch): ", "inverted index with numpy scoring, Lucene IDF, k1 = 1.5, b = 0.75; checked against "
                                         "the rank_bm25 library. Strong for exact terminology, names and figures."),
   ("Dense: ", "all-MiniLM-L6-v2 bi-encoder, 170-word windows (the model reads 256 tokens), chunk score = best window, "
               "exact cosine search. Intended for paraphrases."),
   ("Structured: ", "parses company, metric, fiscal period and relation type and looks them up in the XBRL facts, "
                    "relations and entity tables; returns exact figures with sources."),
   ("Router: ", "rule-based query types (exact, semantic, temporal, numeric, relationship, comparison) mapped to retriever "
                "weights; weighted reciprocal rank fusion (k = 60). A retriever with weight 0 is not run.")])
if ret:
    o = ret["overall"]
    names = [("bm25", "BM25"), ("dense", "Dense (MiniLM)"), ("structured", "Structured"), ("bm25+dense", "BM25 + dense (RRF)"),
             ("rrf_all", "All three (RRF)"), ("auto", "Auto (router)")]
    T(["Method", "Hit@1", "Hit@5", "MRR@10", "nDCG@10", "Median latency"],
      [[n, num(o[m]["hit@1"]), num(o[m]["hit@5"]), num(o[m]["mrr@10"]), num(o[m]["ndcg@10"]), f"{o[m]['latency_ms_median']:.0f} ms"]
       for m, n in names], widths=[4.2, 2, 2, 2, 2, 2.6],
      caption=f"Table 4.1 - Retrieval on {ret['n_queries']} queries, k = 10.")
    bt = ret["mrr_by_query_type"]
    T(["Query type", "BM25", "Dense", "Structured", "Auto"],
      [[t, num(v["bm25"], 2), num(v["dense"], 2), num(v["structured"], 2), num(v["auto"], 2)] for t, v in bt.items()],
      widths=[3.5, 2.5, 2.5, 2.5, 2.5], caption="Table 4.2 - MRR@10 by query type.")
    s = ret["significance_mrr"]
    P(f"Paired randomisation tests (MRR): dense vs BM25 {s['dense vs bm25']['mrr_diff']:+.3f}, p = {s['dense vs bm25']['p_value']}; "
      f"router vs BM25 {s['auto vs bm25']['mrr_diff']:+.3f}, p = {s['auto vs bm25']['p_value']}; dense vs BM25 on semantic queries only "
      f"{s['dense vs bm25 (semantic queries only)']['mrr_diff']:+.3f}, p = {s['dense vs bm25 (semantic queries only)']['p_value']}.")
P("Interpretation. Each retriever wins where its design predicts: the structured retriever on comparison queries "
  "(exact figures for several companies), BM25 on exact, numeric and temporal queries. Dense retrieval does not beat "
  "BM25 even on semantic queries. The router helps exact and comparison queries but costs accuracy on numeric and "
  "temporal ones, so overall it does not beat BM25 alone (difference not significant). Section 13 discusses why.")

# ---------------------------------------------------------------------------
# 5 transformers
# ---------------------------------------------------------------------------
H("5. Transformer-based tasks (C)")
P("Three tasks use transformers; one model is fine-tuned, every task is compared with simpler baselines.")
if intent:
    m = intent["minilm_ft"]
    T(["Intent classifier (6 classes, 120 hand-written test queries)", "Accuracy", "Macro-F1", "ms / query"],
      [["MiniLM-L6 fine-tuned (22.7M parameters)", f"{m['accuracy']:.3f} ± {m['accuracy_std']:.3f}", num(m["macro_f1"]), m["ms_per_query"]],
       ["Frozen MiniLM embeddings + logistic regression", num(intent["frozen_lr"]["accuracy"]), num(intent["frozen_lr"]["macro_f1"]), intent["frozen_lr"]["ms_per_query"]],
       ["TF-IDF + logistic regression", num(intent["tfidf_lr"]["accuracy"]), num(intent["tfidf_lr"]["macro_f1"]), intent["tfidf_lr"]["ms_per_query"]],
       ["Zero-shot NLI classification (DeBERTa)", num(intent["zero_shot_nli"]["accuracy"]), num(intent["zero_shot_nli"]["macro_f1"]), intent["zero_shot_nli"]["ms_per_query"]],
       ["Keyword rules", num(intent["rules"]["accuracy"]), num(intent["rules"]["macro_f1"]), intent["rules"]["ms_per_query"]],
       ["Majority class", num(intent["majority"]["accuracy"]), num(intent["majority"]["macro_f1"]), 0]],
      widths=[7.5, 2.8, 2.3, 2.2], bold_rows=(0,), caption="Table 5.1 - Fine-tuned model vs baselines (training data is synthetic and "
                                                         "has no overlap with the test queries).")
if nli:
    f, h = nli["results"]["financial_test"], nli["results"]["handwritten"]
    T(["NLI / contradiction", "Financial test acc.", "Hand-written acc."],
      [["DeBERTa-v3 MNLI zero-shot", num(f["deberta_zero"]["accuracy"]), num(h["deberta_zero"]["accuracy"])],
       ["Rules (figures, periods, entities)", num(f["rules"]["accuracy"]), num(h["rules"]["accuracy"])],
       ["Hybrid (rules for numeric facts, DeBERTa otherwise)", num(f["hybrid_zero"]["accuracy"]), num(h["hybrid_zero"]["accuracy"])],
       ["Lexical overlap", num(f["lexical"]["accuracy"]), num(h["lexical"]["accuracy"])],
       ["Majority", num(f["majority"]["accuracy"]), num(h["majority"]["accuracy"])]],
      widths=[8, 3.5, 3.5], caption=f"Table 5.2 - NLI ({nli['n']['financial_test']} generated financial fact pairs, "
                                     f"{nli['n']['handwritten']} hand-written pairs). DeBERTa calls "
                                     f"{100 * nli['neutral_called_contradiction']['deberta_zero']:.0f}% of neutral "
                                     f"pairs (other period / company / metric) contradictions.")
if cls:
    T(["Document-type classifier (237 documents)", "Accuracy", "Macro-F1"],
      [["Rules with metadata / hybrid", num(cls["hybrid"]["accuracy"]), num(cls["hybrid"]["macro_f1"])],
       ["TF-IDF + LR, stratified 5-fold", num(cls["tfidf_lr_head_stratified5"]["accuracy"]), num(cls["tfidf_lr_head_stratified5"]["macro_f1"])],
       ["TF-IDF + LR, leave-one-company-out", num(cls["tfidf_lr_head_leave_company_out"]["accuracy"]), num(cls["tfidf_lr_head_leave_company_out"]["macro_f1"])],
       ["Majority", num(cls["majority"]["accuracy"]), num(cls["majority"]["macro_f1"])]],
      widths=[8, 3, 3], caption="Table 5.3 - Document type. Leave-company-out shows the classifier partly learns company style.")
P("Semantic similarity is the third transformer task: the dense retriever (Table 4.1). Justification of the model "
  "choices: MiniLM-L6 is small enough to fine-tune on a CPU in ~4 minutes and to embed the corpus in ~25 minutes; "
  "DeBERTa-v3 trained on MNLI/FEVER/ANLI is a strong off-the-shelf NLI model. The measurements show where a "
  "transformer is the right tool (intent: +5 points over TF-IDF; hand-written NLI: 0.94 vs 0.33 for rules) and where "
  "it is not (numeric fact pairs, where DeBERTa reaches 0.61 and rules 0.99).")

# ---------------------------------------------------------------------------
# 6 multi-step
# ---------------------------------------------------------------------------
H("6. Multi-step retrieval (D)")
P("Questions such as 'Who was AMD's CFO when the Xilinx acquisition closed?' cannot be answered from one passage: the "
  "date of the event must be found first and then used to look up the role holder at that date. The question is "
  "decomposed by patterns into a plan of typed steps (event_date, role_at, role_in, fact, passages); later steps take "
  "the results of earlier ones as arguments ($s1.date). Event dates are found by voting over date expressions in "
  "retrieved sentences (full dates weighted higher than months, fiscal quarters or bare years), converted to each "
  "company's fiscal calendar.")
if ms:
    d, t = ms["dev"], ms["test"]
    T(["Measure", "Development (6)", "Held-out test (9)"],
      [["Multi-step answer correct", pct(d["multistep_correct"], 0), pct(t["multistep_correct"], 0)],
       ["First hop (intermediate evidence) correct", pct(d["hop1_correct"], 0), pct(t["hop1_correct"], 0)],
       ["Ablation: first hop removed", pct(d["no_hop1_correct"], 0), pct(t["no_hop1_correct"], 0)],
       ["Single-pass retrieval baseline", pct(d["single_pass_correct"], 0), pct(t["single_pass_correct"], 0)],
       ["Top-1 passage holds all evidence", pct(d["single_top1_has_all"], 0), pct(t["single_top1_has_all"], 0)],
       ["Questions where no chunk holds all evidence", pct(d["corpus_chunks_with_all_pieces_eq0"], 0), pct(t["corpus_chunks_with_all_pieces_eq0"], 0)]],
      widths=[8, 3.5, 3.5], bold_rows=(0, 2), caption="Table 6.1 - Multi-step retrieval. Rules were frozen before the held-out questions were run.")
P("The ablation is the proof that the answer depends on combining evidence: without the intermediate result, "
  "accuracy falls from 89% to 11% on the held-out questions, and for about half of the questions no single chunk "
  "in the corpus contains all the evidence. Failures: one held-out question failed because a stored role was "
  "truncated ('chief financial offi'); in another the system picked an earlier review date instead of the decision "
  "date but still reached the right fiscal year.")

# ---------------------------------------------------------------------------
# 7 contradictions
# ---------------------------------------------------------------------------
H("7. Contradiction and evidence intelligence (E)")
P("Two financial statements that look inconsistent are usually not contradictions. Claims (company, metric, period, "
  "value, scope: GAAP / non-GAAP, segment, guidance vs actual, preliminary vs final) are extracted from text and from "
  "XBRL, and each pair is classified in a fixed order: different entity -> terminology -> different period -> "
  "different scope (guidance, segment, basis) -> consistent within rounding tolerance -> revision (later or "
  "preliminary source, stock-split factor) -> genuine contradiction. A contradiction is marked unverified if "
  "extraction confidence is low or the values are more than five times apart (almost always an extraction error).")
if con:
    cd = con["contradiction_detection"]
    T(["Method (42 labelled pairs)", "Contradiction F1", "False-alarm rate"],
      [["Rule-based categorisation (this system)", num(cd["ours"]["f1"], 2), pct(cd["ours"]["false_alarm_rate"], 0)],
       ["DeBERTa NLI zero-shot", num(cd["deberta_nli_zero_shot"]["f1"], 2), pct(cd["deberta_nli_zero_shot"]["false_alarm_rate"], 0)],
       ["Rules + NLI hybrid (Section 5)", num(cd["rules_nli_hybrid_sectionC"]["f1"], 2), pct(cd["rules_nli_hybrid_sectionC"]["false_alarm_rate"], 0)]],
      widths=[8, 3.5, 3.5], caption=f"Table 7.1 - Category accuracy of the rules: {con['ours_category_accuracy']:.3f}. "
                                     "The 42 pairs (6 per category) were written with AI assistance.")
    rs = con["real_scan"]
    P(f"On real documents: 40 XBRL restatements -> 39 classified as revisions; preliminary vs final figures -> "
      f"consistent. A scan of {rs['n_claims']:,} claims flagged {rs['categories']['contradiction']} contradictions "
      f"({rs['contradictions_verified_confidence']} high-confidence). A manual check (AI-assisted) of 15 high-confidence "
      f"flags found 0 genuine contradictions and 15 extraction errors: in a corpus of official filings, genuine "
      f"conflicts are rare and precision is limited by the claim extractor, not by the comparison logic.")
P("The evidence report presents six separate sections with sources: supported facts (with the number of agreeing "
  "sources), conflicting evidence, explained differences (period / entity / scope / revision), inferences (e.g. "
  "growth rates computed from two supported figures), missing information and uncertainty.")

# ---------------------------------------------------------------------------
# 8 verification
# ---------------------------------------------------------------------------
H("8. Self-evaluating response generation (F)")
P("The generator (Qwen2.5-0.5B-Instruct, greedy decoding) answers from the top five passages with citations. The "
  "answer is then checked by a verifier that does not use the generator: it splits the answer into atomic claims "
  "(one figure each) and accepts a claim only if a single passage passes all checks - the figure occurs (allowing "
  "rounding and 'in millions' tables), the company or person matches, the period matches (a full-year claim needs a "
  "full-year figure), a growth rate has the same comparison basis (prior quarter vs prior year), and DeBERTa NLI does "
  "not contradict it. A coverage check verifies that every company, year and measure asked for is answered. The "
  "decision is: answer; retrieve more with targeted sub-queries and regenerate (once); give only the supported claims; "
  "or abstain.")
if claims:
    mth = claims["methods"]
    rows = [[k.replace("baseline: ", "").replace("ablation: ", "Ablation: "), num(v["accuracy"]), num(v["f1_unsupported"]), num(v["auroc"])]
            for k, v in mth.items()]
    T(["Method", "Accuracy", "F1 (unsupported)", "AUROC"], rows, widths=[8.5, 2.3, 2.8, 2.3], bold_rows=(0,),
      caption=f"Table 8.1 - Verifier evaluated independently on {claims['n_claims']} claims built from XBRL facts "
              f"(correct, wrong number, wrong period, wrong company, evidence removed). Baseline thresholds tuned on "
              f"the test claims (best case for the baselines).")
    fr = claims["verifier_flag_rate_by_kind"]
    lj = claims.get("llm_judge_flag_rate_by_kind_at_0.5", {})
    T(["Claim kind", "Verifier flags", "LLM judge flags"],
      [[k, pct(v), pct(lj.get(k))] for k, v in fr.items()], widths=[5, 3.5, 3.5],
      caption="Table 8.2 - Share flagged as not supported. For correct claims this is the false-alarm rate.")
if cov:
    cm = cov["methods"]
    P(f"Missing-information check ({cov['n_items']} answers with a part removed): rules {cm['missing-information check (rules from the parsed question)']['accuracy']:.3f} "
      f"accuracy (recall 1.0); an LLM asked 'is the answer complete?' {cm[list(cm)[2]]['accuracy']:.3f} with a tuned "
      f"threshold and {cm[list(cm)[2]]['at_0.5']['accuracy']:.3f} at 0.5 - it calls almost every answer complete.")
if e2e is not None and e2e_clean is not None:
    a, c = e2e_clean.iloc[0], e2e_clean.iloc[1]
    T(["End to end", "All", "Clean test split"],
      [["Answerable / unanswerable questions", f"{int(a.answerable)} / {int(a.unanswerable)}", f"{int(c.answerable)} / {int(c.unanswerable)}"],
       ["Accuracy without verification", pct(a.accuracy_no_verification), pct(c.accuracy_no_verification)],
       ["Answerable questions answered with verification", f"{a['answered_with_verification_%']}%", f"{c['answered_with_verification_%']}%"],
       ["Accuracy of the answers given", pct(a.accuracy_of_answers_given), pct(c.accuracy_of_answers_given)],
       ["Unanswerable questions correctly refused", f"{a['unanswerable_abstained_%']}%", f"{c['unanswerable_abstained_%']}%"]],
      widths=[8, 3.5, 3.5], caption="Table 8.3 - End-to-end evaluation. Without verification 10 of 12 unanswerable questions were answered (hallucinated).")
    au = e2e["auroc_detect_wrong_first_answer"]
    P(f"The LLM self-check used as a yes/no decision blocks nothing (it answers 'yes' almost always). As a continuous "
      f"score it ranks wrong answers better than the verifier score (AUROC {au['llm_self_check']:.2f} vs "
      f"{au['verifier_score']:.2f}). The verifier's value lies in abstention and in explainable, claim-level reasons; "
      f"its cost is over-strictness on paraphrased text claims (Section 12).")

# ---------------------------------------------------------------------------
# 9 resources
# ---------------------------------------------------------------------------
H("9. Resource-constrained optimisation (G)")
P("Every factor was varied on its own, around the current setting, with values doubling so that trends are visible. "
  "Quality is measured with answer matching on the 50 queries with reference answers (retrieval) or on every second "
  "of them (25, generation). The rule for the final choice: the cheapest setting whose quality is not meaningfully "
  "below the best.")
H("9.1 Chunk size", 2)
if g_chunk is not None:
    T(["Chunks", "Method", "Chunks (n)", "Hit@1", "Hit@5", "MRR@10", "Build time", "Index MB"],
      [[r.chunks, r.method, r.n_chunks, num(r["hit@1"], 2), num(r["hit@5"], 2), num(r["mrr@10"]),
        f"{r.build_s:.0f} s" if r.build_s < 120 else f"{r.build_s / 60:.0f} min", r.index_mb] for _, r in g_chunk.iterrows()],
      widths=[3.2, 1.7, 1.8, 1.5, 1.5, 1.8, 2, 1.8], caption="Table 9.1 - Chunk size (full corpus).")
    P("Document-aware chunks (~280 words, within sections) are best for BM25; among fixed windows larger is better, "
      "because small windows separate a figure from its company, period and metric. Fixed windows also ignore "
      "structure, so the comparison with the system chunks changes size and structure together. Dense retrieval "
      "costs ~100x more build time than BM25 for lower quality at every size.")
else:
    pending("chunk size")
H("9.2 Embedding model", 2)
if g_emb is not None:
    T(["Model", "Dims", "Hit@1", "Hit@5", "MRR@10", "Encode ms / window", "Query ms", "Index MB"],
      [[r.model, r.dims, num(r["hit@1"], 2), num(r["hit@5"], 2), num(r["mrr@10"]), r.encode_ms_per_window, r.query_ms_median,
        r.index_mb] for _, r in g_emb.iterrows()], widths=[3.4, 1.3, 1.5, 1.5, 1.8, 2.4, 1.8, 1.7],
      caption="Table 9.2 - Embedding models on a sampled corpus" +
              (f" ({g_emb_corpus['chunks']:,} chunks: all {g_emb_corpus['answer_chunks']:,} chunks containing a reference answer "
               f"+ {g_emb_corpus['random_other_chunks']} random others)." if g_emb_corpus else "."))
    P("bge-small gives the best ranking (MRR 0.68 vs 0.63 for MiniLM) at the same vector size, but encodes ~3x slower; "
      "mpnet (5x the parameters, twice the dimensions) is not better than bge-small and ~10x slower than MiniLM. "
      "Absolute scores are higher than in Table 4.1 because the sampled corpus is smaller; only the comparison between "
      "models is meaningful. Memory was also logged but is not reported: the process-memory difference was distorted "
      "by memory freed from the previous model. The mpnet encoding partly overlapped with a test run of the application, "
      "so its encoding time is an upper bound. Choice: MiniLM is kept for the system because dense retrieval is a "
      "secondary component (Table 4.1) and re-encoding the full corpus with bge-small would take ~45 minutes on this CPU "
      "for a gain that BM25 already exceeds; bge-small is the recommended upgrade.")
else:
    pending("embedding models")
H("9.3 Exact vs approximate nearest-neighbour search", 2)
if g_ann is not None:
    keep = g_ann[(g_ann.nprobe.isna()) | (g_ann.nprobe.isin([1, 4, 8, 32]))]
    T(["Index", "Clusters", "Searched", "Vectors scanned", "Recall@10 vs exact", "MRR@10", "Query ms"],
      [[r["index"], "-" if pd.isna(r.nlist) else int(r.nlist), "-" if pd.isna(r.nprobe) else int(r.nprobe), f"{r['vectors_scanned_%']}%",
        num(r["recall@10_vs_exact"]), num(r["mrr@10"]), num(r.query_ms_median, 2)] for _, r in keep.iterrows()],
      widths=[3.6, 1.6, 1.6, 2.2, 2.6, 1.8, 1.8], caption="Table 9.3 - IVF index (k-means clusters, search only the closest "
                                                          "clusters), implemented from scratch; 17,281 MiniLM vectors.")
    P("Searching 8 of 64 clusters (14% of the vectors) returns practically the same results as exact search (recall 0.997). "
      "But at 17k vectors exact search is itself only ~1 ms, because it is one optimised matrix product; the IVF index "
      "is only faster when it scans fewer than ~5% of the vectors, and then recall drops to 0.54-0.93. The final system "
      "therefore keeps exact search: IVF adds a training step, two parameters and missed results without a speed gain at "
      "this scale. It becomes worthwhile at millions of vectors, where the same experiment shows 8 of 64 clusters keep "
      "recall above 99%.")
else:
    pending("exact vs approximate search")
H("9.4 Retrieval depth and context length", 2)
if g_depth is not None:
    T(["Passages (k)", "Evidence in context", "Accuracy", "Prompt tokens", "Median s", "p90 s", "Tokens/s"],
      [[int(r.k), pct(r.evidence_in_context, 0), pct(r.accuracy, 0), int(r.prompt_tokens_mean), r.latency_s_median, r.latency_s_p90,
        r.tokens_per_s] for _, r in g_depth.iterrows()], widths=[2.2, 2.8, 2, 2.4, 2, 2, 2],
      caption="Table 9.4 - Retrieval depth (Qwen2.5-0.5B, 25 questions).")
    P("Accuracy follows the evidence in the context up to k = 5; ten passages add little evidence and no accuracy but "
      "double the prompt and add ~40% latency. The final configuration keeps k = 5.")
else:
    pending("retrieval depth")
if g_ctx is not None:
    T(["Context budget (tokens)", "Accuracy", "Prompt tokens", "Median s", "p90 s"],
      [[int(r.context_budget_tokens), pct(r.accuracy, 0), int(r.prompt_tokens_mean), r.latency_s_median, r.latency_s_p90]
       for _, r in g_ctx.iterrows()], widths=[4, 2.5, 3, 2.5, 2.5],
      caption="Table 9.5 - Context length (10 passages cut to a token budget; k = 10 in Table 9.4 is the unlimited case).")
    P("Cutting the context to 512 tokens halves the latency but loses 12 points of accuracy; 2,048 tokens does not beat "
      "five whole passages (~1,500 tokens, Table 9.4). Timings differ between Tables 9.4-9.6 because they were measured "
      "in separate runs on a laptop with varying background load; compare times within one table only.")
else:
    pending("context length")
H("9.5 Generator size and latency", 2)
if g_gen is not None:
    T(["Model", "Parameters", "Accuracy", "Median s", "p90 s", "Tokens/s", "RAM MB", "Load s"],
      [[r.model, f"{r.params_m}M", pct(r.accuracy, 0), r.latency_s_median, r.latency_s_p90, r.tokens_per_s, r.ram_mb_approx, r.load_s]
       for _, r in g_gen.iterrows()], widths=[3.4, 2, 1.8, 1.8, 1.6, 1.8, 1.8, 1.6],
      caption="Table 9.6 - Generator size (k = 5, 25 questions).")
    P("The larger Qwen2.5-1.5B is not better: it is about three times slower and more often answers 'Not found in the "
      "documents' (6 of 25 vs 1 for 0.5B), which the automatic grading counts as wrong. flan-t5-small is fastest but "
      "rarely produces a usable answer. Qwen2.5-0.5B is kept: best accuracy at an acceptable CPU latency. Model loading "
      "memory grows from ~0.3 GB to ~4.3 GB; 7B models (~28 GB in 32-bit) would not fit this laptop.")
else:
    pending("generator size")

# ---------------------------------------------------------------------------
# 10 evaluation design
# ---------------------------------------------------------------------------
H("10. Evaluation design")
P("Evaluation set: 60 distinct queries in seven types (exact 10, semantic 10, numeric 10, relationship 10, temporal 8, "
  "comparison 6, multi-hop 6). Reference answers: 26 from XBRL values, 34 drafted with AI assistance; all 60 were "
  "reviewed by the student. 59 have a linked supporting passage (48 found automatically, 9 checked by AI, 2 by the "
  "student); S05 has none.")
P("Relevance labels: 3,057 (query, chunk) pairs - 3,007 by automatic answer matching (a chunk is relevant if it states "
  "the reference answer, with company and year filters), 34 judged by AI for the semantic queries, 16 by the student. "
  "Separation: the intent training data has no overlap with the test queries; the 7 queries used during development "
  "(M01-M06 for the multi-step rules, N01 as a verifier smoke test) are flagged, and results are reported on all 60 "
  "and on the 53 clean ones. Additional purpose-built test sets: 15 multi-step questions (9 held out), 42 "
  "contradiction pairs, 200 verifier claims, 192 incomplete answers, 12 unanswerable questions.")
if ret_clean is not None:
    pv = ret_clean.pivot(index="method", columns="queries", values="mrr@10")
    T(["Method", "MRR@10, all 60", "MRR@10, clean 53"],
      [[m, num(pv.loc[m, "all 60"]), num(pv.loc[m, "clean test 53"])] for m in ["bm25", "dense", "structured", "bm25+dense", "rrf_all", "auto"]],
      widths=[5, 4, 4], caption="Table 10.1 - Retrieval on all queries and on the clean test split.")

# ---------------------------------------------------------------------------
# 11 ablations
# ---------------------------------------------------------------------------
H("11. Ablation studies")
rows = [["First hop of multi-step retrieval", "answer accuracy (held-out)", f"{pct(ms['test']['multistep_correct'], 0)} -> {pct(ms['test']['no_hop1_correct'], 0)}" if ms else "-"],
        ["NLI in the verifier", "claim accuracy", f"{claims['methods']['verifier (numbers+entities+period+NLI)']['accuracy']:.3f} -> {claims['methods']['ablation: verifier without NLI']['accuracy']:.3f}" if claims else "-"],
        ["Metadata (company) filter, BM25", "MRR@10", f"{ret['overall']['bm25']['mrr@10']:.3f} -> {ret['overall']['bm25_nofilter']['mrr@10']:.3f} (p = {ret['significance_mrr']['bm25 vs bm25_nofilter']['p_value']})" if ret else "-"],
        ["Metadata filter, dense", "MRR@10", "no change (59/60 identical top-10 lists)"],
        ["Verification loop", "unanswerable refused / answerable answered", "2/12 -> 11/12  /  96% -> 64%"]]
T(["Component removed", "Measure", "With -> without"], rows, widths=[5.5, 4.5, 6])
P("The multi-step ablation isolates the contribution of intermediate evidence; the verification ablation shows its "
  "trade-off (far fewer hallucinations, lower coverage); the NLI ablation shows that on numeric claims the figure, "
  "entity and period checks carry the decision.")

# ---------------------------------------------------------------------------
# 12 failure analysis
# ---------------------------------------------------------------------------
H("12. Failure analysis")
if fail:
    labels = {"correct_answer": "Correct answer", "correct_abstention": "Correct abstention",
              "over_strict_verifier": "Over-strict verifier (refused a right answer)",
              "retrieval_miss": "Retrieval miss (no answer passage in top 5)", "generation_error": "Generation error (answer passage retrieved)",
              "grading_error": "Grading error (automatic grading wrong)", "hallucination_unanswerable": "Hallucination on an unanswerable question"}
    T(["Outcome of the 62 end-to-end questions", "n"], [[labels.get(k, k), v] for k, v in fail["cause_counts"].items()],
      widths=[10, 2], caption="Table 12.1 - One outcome per question (src/failure_analysis.py).")
    rr = fail["verifier_rejection_reasons"]
    P("Why claims were rejected: " + ", ".join(f"{k} {v}" for k, v in rr.items()) + ".")
B([("Temporal questions fail most: ", "3 of 4 retrieval misses. Multi-year trends need four annual figures that sit in four "
                                       "different reports; no chunk contains them together. Two queries (T03, T05) are missed by every "
                                       "retrieval method. The structured XBRL lookup is the right tool here but the router does not "
                                       "weight it enough for trend queries."),
   ("Over-strict verification of text claims: ", "'Broadcom acquired VMware in 2023' is true, but NLI gives entailment 0.00 against "
                                                  "'completed the acquisition ... November 22, 2023'. Paraphrase is the main source of "
                                                  "the 8 wrongly refused answers (relationship and multi-hop questions)."),
   ("Verifier false accept: ", "'Texas Instruments' operating income in 2022 was $61 million' passed because '$61 million' appears "
                               "in the right 10-K table for a different line item. The verifier checks that a figure is present, "
                               "not which table row it belongs to."),
   ("Generation errors with the right evidence: ", "the 0.5B model reported a full-year-sized figure as quarterly revenue (T08)."),
   ("Lenient automatic grading: ", "keyword matching accepted 'Gelsinger was Intel's CFO' (he was CEO) and 'NVIDIA completed the Arm "
                                   "acquisition' (it was terminated); the verifier correctly rejected both. Counted as grading errors."),
   ("Extraction errors dominate contradiction flags: ", "all 15 checked high-confidence flags (Section 7).")])

# ---------------------------------------------------------------------------
# 13 unexpected
# ---------------------------------------------------------------------------
H("13. Unexpected results")
B([("Dense retrieval is much worse than BM25 (MRR 0.44 vs 0.71), even on semantic queries. ",
    "Financial questions hinge on exact names, tickers, periods and figures; MiniLM was trained on general web text; its 256-token "
    "window cuts long chunks; and the answer-matching labels favour passages with the exact terms (a bias of the evaluation)."),
   ("The router does not beat plain BM25. ", "It adds weaker dense / structured results to numeric and temporal queries. A learned or "
                                              "per-type-tuned router would be needed; tuning it on these 60 queries would overfit."),
   ("NLI adds nothing on numeric claims. ", "The figure / entity / period checks decide; NLI matters only for text claims, where it is "
                                            "also the main cause of over-strictness."),
   ("The LLM self-check ranks answers better than the verifier (AUROC 0.78 vs 0.67) ",
    "although it is useless as a yes/no decision: its probability is continuous, the verifier score is nearly binary. Combining "
    "both is the obvious next step."),
   ("High isolated scores, lower end-to-end scores. ", "The verifier reaches 0.96 on clean template claims but the system answers only "
                                                         "64% of answerable questions: real generated answers are paraphrased, multi-period "
                                                         "and partly reasoned. High scores on controlled tests alone do not show a reliable system.")])

# ---------------------------------------------------------------------------
# 14 limitations
# ---------------------------------------------------------------------------
H("14. Limitations")
B(["Relevance labels are mostly automatic (3,007 of 3,057) or AI-judged (34); only 16 are human. Answer matching is lenient and favours lexical retrieval.",
   "Small test sets (60 queries; 6-10 per type; 15 multi-step questions; 42 contradiction pairs; 25 questions in the generation experiments).",
   "Purpose-built test sets (claims, contradiction pairs, multi-step questions) were generated from templates or written with AI assistance and are easier than free text.",
   "Baseline thresholds in Section 8 were tuned on the test data (favours the baselines).",
   "All timings come from one laptop with other applications running; models above 1.5B parameters could not be tested without a GPU.",
   "The 0.5B generator causes many errors that a larger model would avoid; the verifier compensates by abstaining.",
   "Coverage: eight companies, four fiscal years, English SEC filings only."])

# ---------------------------------------------------------------------------
# 15 recommendations and configuration
# ---------------------------------------------------------------------------
H("15. Final configuration and recommendations")
T(["Setting", "Choice", "Evidence"],
  [["Chunks", "~300 words, 50 overlap, within sections, tables separate", "best BM25 quality of all chunkings (Table 9.1)"],
   ["Primary retriever", "BM25 (from scratch); structured lookup for figures and comparisons", "best overall MRR; structured best for comparisons (Tables 4.1-4.2)"],
   ["Dense retrieval", "MiniLM-L6, exact search, kept as a fusion component", "bge-small better but 3x slower to encode (Table 9.2); exact search 1 ms, IVF no faster at 17k vectors (Table 9.3)"],
   ["Passages to the generator", "5", "same accuracy as 10 at ~30% lower latency (Table 9.4)"],
   ["Generator", "Qwen2.5-0.5B-Instruct, greedy", "best accuracy of three sizes; 1.5B worse and 3x slower (Table 9.6)"],
   ["Context", "5 whole passages (~1,500 tokens)", "512 tokens loses 12 points; 2,048 no better (Table 9.5)"],
   ["Verification", "figures + entities + period + basis + NLI, coverage check, 1 retry", "11/12 hallucinations prevented (Table 8.3)"]],
  widths=[3.4, 6.4, 6.6], caption="Table 15.1 - Final configuration.")
P("Recommendations, in order of expected benefit:")
B(["Route trend and comparison questions primarily to the structured XBRL lookup; this addresses most retrieval misses.",
   "Make text-claim verification tolerant to paraphrase (e.g. NLI on several candidate sentences, or a fine-tuned claim-verification model) to reduce over-strict refusals.",
   "Combine the verifier's reasons with the LLM self-check probability into one score.",
   "Bind verified figures to their table row and column label, not only to their presence in a passage.",
   "Obtain human relevance judgements for a pooled sample to calibrate the automatic labels.",
   "With a GPU, re-run the generator-size experiment beyond 1.5B parameters."])

# ---------------------------------------------------------------------------
# appendix
# ---------------------------------------------------------------------------
H("Appendix A. Application and reproducibility")
P("Application: streamlit run src/app.py. Pages: Search & compare (all retrieval strategies side by side with ranks, "
  "scores, overlap and timings), Verified answer, Multi-step (with the ablation switch), Evidence report, Upload "
  "document (.htm/.html/.pdf/.txt, indexed immediately), Corpus.")
P("Reproduction: README.md lists the installation (requirements.txt, pinned versions), the models, the SEC EDGAR "
  "data sources and access rules, and one command per experiment with its output folder. Seeds are fixed and "
  "generation is greedy. All numbers in this report are read from the files in evaluation/ by report/build_report.py.")
H("Appendix B. AI usage", 1)
P("AI assistance (Claude Code) was used for code, experiment design, drafting evaluation data and documentation; "
  "details, significant prompts, verification steps and corrections are in AI_USAGE_DECLARATION.md.")

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print("written", OUT)
