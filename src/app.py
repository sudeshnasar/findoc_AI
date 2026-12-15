
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st


SRC_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "src"
sys.path.insert(0, str(SRC_DIR))
ROOT = SRC_DIR.parent
UPLOAD_DIR = ROOT / "data" / "uploads"
TICKERS = ["AMAT", "AMD", "AVGO", "INTC", "MU", "NVDA", "QCOM", "TXN"]
STRATEGIES = {"BM25 (from scratch)": "bm25", "Dense (MiniLM)": "dense", "Structured (entities/periods)": "structured",
              "Fusion of all three (RRF)": "rrf", "Auto (query router)": "auto"}

st.set_page_config(page_title="FinDoc AI", layout="wide")


# ---------------------------------------------------------------------------
# cached resources (loaded once; cleared after an upload)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the search indexes (first time ~30 s)...")
def searcher():
    from retrieval import HybridSearcher
    return HybridSearcher()


@st.cache_resource(show_spinner="Loading the generator, NLI model and verifier (~30 s)...")
def qa_system():
    from verify import SelfEvaluatingQA
    return SelfEvaluatingQA(searcher=searcher())


@st.cache_resource(show_spinner="Preparing multi-step retrieval...")
def multistep_system():
    from multistep import MultiStep
    return MultiStep(searcher())


def reset_indexes():
    chat_agent.clear()
    searcher.clear()
    qa_system.clear()
    multistep_system.clear()


def passage_card(row, show_ranks=()):
    head = f"**{row.ticker}** · {row.doc_type} · {row.period or '-'}"
    if isinstance(row.section, str) and row.section:
        head += f" · {row.section[:60]}"
    ranks = " · ".join(f"{m} rank {int(getattr(row, f'rank_{m}'))}" for m in show_ranks
                       if pd.notna(getattr(row, f"rank_{m}", None)))
    with st.expander(f"#{row.rank}  {row.ticker} {row.doc_type} {row.period}  (score {row.score})"):
        st.markdown(head + (f"  \n{ranks}" if ranks else ""))
        st.caption(f"chunk {row.chunk_id}")
        if isinstance(row.source_url, str) and row.source_url.startswith("http"):
            st.markdown(f"[source document]({row.source_url})")
        st.write(row.text)


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
def page_search():
    st.header("Search & compare retrieval strategies")
    q = st.text_input("Query", "What was NVIDIA's revenue in the third quarter of fiscal 2024?")
    c1, c2, c3 = st.columns([3, 1, 1])
    chosen = c1.multiselect("Strategies", list(STRATEGIES), default=list(STRATEGIES)[:2] + ["Auto (query router)"])
    k = c2.slider("Results per strategy", 3, 10, 5)
    filters = c3.checkbox("Company filter", True, help="Restrict to the companies named in the query")
    if not st.button("Search", type="primary") or not q.strip():
        return
    s = searcher()
    results = {}
    for name in chosen:
        results[name] = s.search(q, k=k, method=STRATEGIES[name], use_filters=filters)
    first = next(iter(results.values()))
    p = first["parsed"]
    st.markdown(f"**Query understanding:** companies {p['companies'] or '-'} · periods {p.get('periods') or '-'} · "
                f"query type **{', '.join(first['types'])}**")
    if "Auto (query router)" in results:
        w = results["Auto (query router)"]["weights"]
        st.caption("Router weights: " + ", ".join(f"{m} {v}" for m, v in w.items()))

    # side by side
    cols = st.columns(len(results))
    for col, (name, r) in zip(cols, results.items()):
        with col:
            st.subheader(name)
            st.caption(f"{1000 * r['timings']['total']:.0f} ms")
            if r["results"].empty:
                st.info("no results")
            for row in r["results"].itertuples():
                passage_card(row, show_ranks=[m for m in ("bm25", "dense", "structured") if f"rank_{m}" in r["results"]])

    # overlap between strategies
    if len(results) > 1:
        st.subheader("Overlap of the top results")
        sets = {n: set(r["results"].chunk_id) if not r["results"].empty else set() for n, r in results.items()}
        names = list(sets)
        mat = pd.DataFrame([[len(sets[a] & sets[b]) for b in names] for a in names], index=names, columns=names)
        st.dataframe(mat)

    # structured evidence
    for name, r in results.items():
        if not r["facts"].empty or not r["relations"].empty:
            st.subheader("Structured evidence (XBRL facts and extracted relations)")
            if not r["facts"].empty:
                st.dataframe(r["facts"].head(20))
            if not r["relations"].empty:
                st.dataframe(r["relations"].head(20))
            break


def page_answer():
    st.header("Verified answer (generate → verify → retrieve more / abstain)")
    st.caption("Generator: Qwen2.5-0.5B-Instruct on CPU. Every claim is checked against the evidence for its "
               "figures, company / person, period and with NLI; one round of extra retrieval if something is "
               "missing or unsupported. Takes 20-140 s on this laptop.")
    q = st.text_input("Question", "Which had higher revenue in fiscal 2023, Intel or NVIDIA?")
    if not st.button("Answer", type="primary") or not q.strip():
        return
    with st.spinner("Generating and verifying..."):
        r = qa_system().ask(q)
    color = {"ANSWER": "green", "PARTIAL ANSWER": "orange", "ABSTAIN": "red"}.get(r["status"], "gray")
    st.markdown(f"### :{color}[{r['status']}]")
    st.write(r["final_answer"])
    st.caption(f"{r['seconds']} s · {r['attempts']} attempt(s)")
    for h in r["history"]:
        with st.expander(f"Attempt {h['attempt'] + 1}: decision = {h['verification']['decision']}", expanded=True):
            st.markdown("**Evidence used:** " + "; ".join(h["passages"]))
            st.markdown(f"**Generated:** {h['answer']}")
            claims = pd.DataFrame([{"claim": c["claim"], "verdict": c["label"], "reason": c["reason"]}
                                   for c in h["verification"]["claims"]])
            if not claims.empty:
                st.dataframe(claims, use_container_width=True)
            st.markdown(f"**Missing information:** {h['verification']['missing'] or 'nothing'}")


def page_multistep():
    st.header("Multi-step retrieval")
    examples = ["Who was AMD's CFO when the Xilinx acquisition closed?",
                "What was Broadcom's revenue in the fiscal year it completed the VMware acquisition?",
                "Compare Intel's and AMD's revenue in the year AMD completed the Xilinx acquisition"]
    q = st.selectbox("Example", examples)
    q = st.text_input("Question", q)
    skip = st.checkbox("Ablation: skip the first hop", help="Shows that the answer depends on the intermediate evidence")
    if not st.button("Run", type="primary") or not q.strip():
        return
    with st.spinner("Decomposing and retrieving..."):
        r = multistep_system().ask(q, skip=("s1",) if skip else ())
    st.markdown("**Plan**")
    st.dataframe(pd.DataFrame([{"step": s["id"], "operation": s["op"], "arguments": str(s["args"])} for s in r["plan"]]),
                 use_container_width=True)
    st.markdown("**Intermediate results**")
    st.dataframe(pd.DataFrame([{"step": t["step"], "operation": t["op"], "result": str(t.get("result", "SKIPPED"))}
                               for t in r["trace"]]), use_container_width=True)
    st.success(r["answer"])
    st.markdown(f"**Evidence** from {r['n_documents']} documents")
    for e in r["evidence"]:
        with st.expander(f"{e['source']} - {e['note']}"):
            st.write(e["text"])


def page_report():
    st.header("Evidence report: facts, conflicts, explained differences, missing information")
    q = st.text_input("Company / measure / period", "NVIDIA revenue third quarter fiscal 2024")
    if not st.button("Investigate", type="primary") or not q.strip():
        return
    from evidence_intel import investigate, render
    with st.spinner("Collecting and comparing claims..."):
        rep = investigate(q)
    st.code(render(rep), language=None)


def page_upload():
    st.header("Upload a new document")
    st.caption("Supported: .htm / .html (SEC EDGAR filings), .pdf, .txt. The file is parsed, cleaned, split into "
               "sections and chunks, checked for duplicates and added to the BM25 and dense indexes.")
    f = st.file_uploader("Document", type=["htm", "html", "pdf", "txt"])
    ticker = st.selectbox("Company", ["detect automatically"] + TICKERS + ["other"])
    if f is None or not st.button("Add to the corpus", type="primary"):
        return
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / Path(f.name).name
    path.write_bytes(f.getvalue())
    from registry import Registry
    t = time.time()
    reg = Registry()
    try:
        action, doc_id = reg.ingest(path, ticker=None if ticker == "detect automatically" else
                                    ("UNKNOWN" if ticker == "other" else ticker))
        n = int(reg.query("SELECT COUNT(*) AS n FROM chunks WHERE doc_id = ?", (doc_id,)).n.iloc[0])
    finally:
        reg.close()
    st.write(f"**{action}** as `{doc_id}` ({n} chunks) in {time.time() - t:.1f} s")
    if action in ("added", "updated"):
        reset_indexes()
        with st.spinner("Updating the indexes (new chunks are embedded)..."):
            searcher()
        st.success("Indexed. Search for it on the 'Search & compare' page.")
    elif action == "duplicate":
        st.warning("This document is a duplicate of one already in the corpus; it is stored but not indexed.")


def page_corpus():
    st.header("Corpus")
    from registry import Registry
    reg = Registry()
    try:
        docs = reg.query("SELECT ticker, doc_type, status, COUNT(*) AS documents FROM documents GROUP BY 1, 2, 3")
        count = lambda t: int(reg.query(f"SELECT COUNT(*) AS n FROM {t}").n.iloc[0])
        chunks, facts, rels = count("chunks"), count("financial_facts"), count("relations")
    finally:
        reg.close()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", int(docs[docs.status == "active"].documents.sum()))
    c2.metric("Chunks", chunks)
    c3.metric("XBRL facts", facts)
    c4.metric("Relations", rels)
    st.dataframe(docs[docs.status == "active"].pivot_table(index="ticker", columns="doc_type", values="documents",
                                                           aggfunc="sum", fill_value=0), use_container_width=True)


@st.cache_resource(show_spinner="Preparing the conversational agent...")
def chat_agent():
    from conversation import Engines, FinDocChat
    return FinDocChat(Engines(searcher=searcher, qa=qa_system, multistep=multistep_system))


def page_chat():
    st.header("Chat (LangGraph agent with session and state memory)")
    st.caption("Ask follow-ups such as \"what about AMD?\", \"and Q4?\", \"what was its net income?\" or "
               "\"compare that with Intel\". The agent resolves them against the conversation state and routes each "
               "question to structured lookup, verified answer or multi-step retrieval. Conversations are saved "
               "and can be resumed.")
    chat = chat_agent()
    searcher()                      # load the indexes before the first question, so a run is not cut off by a rerun
    sessions = chat.sessions()
    if "chat_sid" not in st.session_state:
        st.session_state.chat_sid = sessions[0] if sessions else chat.new_session()
    c1, c2, c3, c4 = st.columns([3, 1, 1, 2])
    options = list(dict.fromkeys([st.session_state.chat_sid] + sessions))
    sid = c1.selectbox("Session", options, index=options.index(st.session_state.chat_sid))
    st.session_state.chat_sid = sid
    if c2.button("New session"):
        st.session_state.chat_sid = chat.new_session()
        st.rerun()
    if c3.button("Delete session"):
        chat.delete(sid)
        st.session_state.pop("chat_sid")
        st.rerun()
    mode = "verified" if c4.toggle("Verified LLM answers (slow)", False,
                                   help="Off: XBRL facts / relations / passages (instant). On: Qwen generator + "
                                        "claim verification (20-140 s).") else "fast"

    state = chat.state(sid)
    with st.sidebar.expander("State memory", expanded=True):
        focus = state.get("focus") or {}
        st.markdown(f"**Companies:** {', '.join(focus.get('companies', [])) or '-'}  \n"
                    f"**Metrics:** {', '.join(focus.get('metrics', [])) or '-'}  \n"
                    f"**Periods:** {', '.join(focus.get('periods', [])) or '-'}  \n"
                    f"**Turns:** {len(state.get('turns') or [])} · **messages kept:** {len(state.get('messages') or [])}")
        if state.get("summary"):
            st.caption("Summarised older turns: " + state["summary"][-400:])

    for m in state.get("messages") or []:
        role = "user" if m.type == "human" else "assistant"
        with st.chat_message(role):
            st.markdown(m.content)
            meta = m.additional_kwargs
            if role == "assistant" and meta.get("route"):
                st.caption(f"route: {meta['route']} · status: {meta.get('status')}"
                           + (f" · evidence: {'; '.join(meta['evidence'][:3])}" if meta.get("evidence") else ""))

    q = st.chat_input("Ask about the 8 companies (FY2021-2024)...")
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        with st.spinner("Thinking..." if mode == "fast" else "Generating and verifying (20-140 s)..."):
            chat.ask(q, sid, mode=mode)
        st.rerun()


PAGES = {"Chat (memory)": page_chat, "Search & compare": page_search, "Verified answer": page_answer, "Multi-step": page_multistep,
         "Evidence report": page_report, "Upload document": page_upload, "Corpus": page_corpus}

st.sidebar.title("FinDoc AI")
st.sidebar.caption("Financial documents of 8 semiconductor companies, FY2021-2024")
page = st.sidebar.radio("Page", list(PAGES))
PAGES[page]()
