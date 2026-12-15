"""Conversational layer for FinDoc AI: LangGraph agent with session memory and state memory.

A plain chatbot or a single-shot RAG pipeline forgets everything between questions, so a follow-up such as
"what about AMD?" or "and its net income?" cannot be answered. This module wraps the existing components
(hybrid retrieval, verified QA, multi-step retrieval) in a LangGraph state machine that keeps two kinds of memory:

* Session memory (per conversation, ``thread_id``): the chat history as LangChain messages, persisted after every
  step by a SQLite checkpointer, so a conversation survives an app restart and several sessions run side by side.
  Old turns are trimmed from the message list and folded into a running summary, so the history stays bounded.
* State memory (structured dialogue state): the companies, metrics and fiscal periods currently in focus, the
  resolved question of every turn, the route taken, the answer status and the evidence used. Follow-up questions
  are resolved against this state before retrieval (ellipsis and pronoun resolution).

Graph:  START -> understand -> (route) -> recall | lookup | verified | multistep -> remember -> END

The answer engines are exposed as LangChain tools; the graph decides which one to call. No external LLM API is
used: the verified path uses the local Qwen2.5-0.5B generator from verify.py, the other paths need no LLM.

Usage:
    from conversation import FinDocChat
    chat = FinDocChat()
    chat.ask("What was NVIDIA's revenue in the third quarter of fiscal 2024?", thread_id="demo")
    chat.ask("What about AMD?", thread_id="demo")          # -> AMD revenue, same period
"""
import re
import sqlite3
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, TypedDict

import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

try:
    SRC_DIR = Path(__file__).resolve().parent
except NameError:
    SRC_DIR = Path(r"C:\Users\sudes\Desktop\FinDoc_AI\src")
sys.path.insert(0, str(SRC_DIR))
ROOT = SRC_DIR.parent
MEMORY_DB = ROOT / "data" / "memory" / "conversations.db"

from retrieval import QUERY_METRICS, TICKER_ALIASES, parse_query  # noqa: E402
from verify import NAMES  # noqa: E402

MAX_MESSAGES = 12          # messages kept verbatim in session memory; older ones go into the summary
MAX_TURNS_LOGGED = 50      # turns kept in the structured turn log
ORDINAL = {1: "first", 2: "second", 3: "third", 4: "fourth"}
ORD_NUM = {v: k for k, v in ORDINAL.items()}
METRIC_TEXT = {m: ("gross margin" if m == "gross_margin" else "diluted EPS" if m == "eps_diluted"
                   else "R&D spending" if m == "research_and_development" else phrases[0])
               for m, phrases in QUERY_METRICS.items()}

# follow-up cues
ELLIPSIS = re.compile(r"^\s*(?:and|also|now|then|ok(?:ay)?,?)?\s*(?:what|how) about\b|^\s*(?:and|also|same for|"
                      r"same (?:question )?for|now for|now|then)\b|^\s*(?:for|in)\b", re.I)
COMPARE = re.compile(r"^\s*(?:and\s+)?(?:compare (?:that|it|this|them|those)(?: (?:with|to|against))?|"
                     r"(?:vs\.?|versus)|how does (?:that|it|this) compare (?:with|to))\b", re.I)
PRONOUN = re.compile(r"\b(its|their|it|they|them|that company|this company|the company|the same company)\b", re.I)
RECALL = re.compile(r"\b(what did i (?:just )?ask|my (?:last|previous|first) question|what (?:have|did) we "
                    r"(?:talk|discuss)\w*|summari[sz]e (?:our|this|the) (?:conversation|chat|session)|"
                    r"(?:your|the) (?:last|previous) answer|which companies (?:have|did) we|conversation so far|"
                    r"what do you remember)\b", re.I)
QUARTER_ONLY = re.compile(r"\b(?:Q([1-4])|(first|second|third|fourth) quarter)\b", re.I)
YEAR_ONLY = re.compile(r"\b(20[12]\d)\b")


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class ChatState(TypedDict, total=False):
    # session memory
    messages: Annotated[list, add_messages]    # LangChain chat history (trimmed)
    summary: str                               # turns trimmed out of `messages`
    # state memory
    focus: dict                                # {"companies": [...], "metrics": [...], "periods": [...]}
    turns: list                                # structured log, one dict per turn
    # per-turn working values
    question: str
    resolved: str
    resolution: str                            # how the question was rewritten (for transparency)
    route: str
    mode: str                                  # "fast" | "verified"
    result: dict


def _period_text(p):
    m = re.fullmatch(r"FY(\d{4})(?:Q([1-4]))?", p or "")
    if not m:
        return p
    return f"the {ORDINAL[int(m.group(2))]} quarter of fiscal {m.group(1)}" if m.group(2) else f"fiscal {m.group(1)}"


def _ours(tickers):
    """Companies kept in focus: the 8 covered companies if any are named, else whatever was named."""
    return [t for t in tickers if t in NAMES] or list(tickers)


def _by_mention(text, tickers):
    def pos(t):
        rx = _alias_regex([t])
        m = rx.search(text) if rx else None
        return m.start() if m else 10 ** 6
    return sorted(tickers, key=pos)


def _names(tickers):
    names = [NAMES.get(t, t) for t in tickers]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _alias_regex(tickers):
    aliases = [a for a, t in TICKER_ALIASES.items() if t in tickers]
    if not aliases:
        return None
    return re.compile(r"\b(" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + r")\b('s)?",
                      re.I)


def _replace_companies(text, old, new):
    rx = _alias_regex(old)
    if rx is None:
        return text
    first = [True]

    def sub(m):
        if first[0]:
            first[0] = False
            return _names(new) + (m.group(2) or "")
        return ""                                   # drop further mentions of old companies
    out = rx.sub(sub, text)
    out = re.sub(r"\s+(?:,|and|or|vs\.?|versus)\s*(?=[?,.]|$)", "", out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _replace_period(text, new_period):
    """Replace the fiscal period(s) in `text` by `new_period` (FYyyyy or FYyyyyQq)."""
    new = _period_text(new_period)
    qrx = re.compile(r"\b(?:the )?(?:first|second|third|fourth) quarter of (?:fiscal (?:year )?)?20[12]\d\b|"
                     r"\bQ[1-4] (?:of )?(?:fiscal )?20[12]\d\b|\bfiscal (?:year )?20[12]\d\b|\b20[12]\d\b", re.I)
    spans = [m.span() for m in qrx.finditer(text)]
    if spans:
        out = text
        for i, (a, b) in reversed(list(enumerate(spans))):     # first mention -> new period, others removed
            out = out[:a] + ("\x00" if i == 0 else "") + out[b:]
        out = re.sub(r"\s+(?:,|and|to|vs\.?)\s*(?=[?,.]|$)", "", out)
        return re.sub(r"\s{2,}", " ", out.replace("\x00", new)).strip()
    return text.rstrip("?. ") + f" in {new}?"


def _replace_metric(text, old, new):
    for m in old:
        for phrase in sorted(QUERY_METRICS[m], key=len, reverse=True):
            rx = re.compile(rf"\b{re.escape(phrase)}\b", re.I)
            if rx.search(text):
                return rx.sub(METRIC_TEXT[new[0]], text, count=1)
    return text


def resolve_followup(question, focus, previous):
    """Rewrite a follow-up into a self-contained question using the state memory.

    focus: companies / metrics / periods in focus; previous: last resolved question (or "").
    Returns (resolved question, explanation)."""
    q = question.strip()
    p = parse_query(q)
    fc, fm, fp = focus.get("companies", []), focus.get("metrics", []), focus.get("periods", [])
    if not previous or not (fc or fm or fp):
        return q, "new question"

    # "and Q4?" / "and the second quarter?": quarter without a year -> year from focus
    qo = QUARTER_ONLY.search(q)
    if qo and not p["periods"] and fp:
        year = re.match(r"FY(\d{4})", fp[0]).group(1)
        n = int(qo.group(1)) if qo.group(1) else ORD_NUM[qo.group(2).lower()]
        p["periods"] = [f"FY{year}Q{n}"]

    # comparison with the company in focus: "compare that with AMD"
    if COMPARE.search(q) and p["companies"]:
        cos = fc + [c for c in p["companies"] if c not in fc]
        metric = METRIC_TEXT[(p["metrics"] or fm or ["revenue"])[0]]
        periods = p["periods"] or fp
        when = f" in {_period_text(periods[0])}" if periods else ""
        return f"Compare the {metric} of {_names(cos)}{when}", f"comparison: added {_names(p['companies'])} to {_names(fc)}"

    # ellipsis: "what about AMD?", "and in 2023?", "and net income?" -> previous question with the changed slot(s)
    content = re.sub(r"[^\w\s]", " ", q.lower()).split()
    short = len(content) <= 6
    if ELLIPSIS.search(q) or (short and not re.match(r"^\s*(?:what|who|which|how|why|when|where|did|does|is|are|"
                                                       r"compare|list|show)\b", q, re.I)):
        out, changed = previous, []
        if p["companies"] and set(p["companies"]) != set(fc):
            out = _replace_companies(out, fc, p["companies"]) if fc else out.rstrip("?") + f" for {_names(p['companies'])}?"
            changed.append(f"company -> {_names(p['companies'])}")
        if p["periods"] and set(p["periods"]) != set(fp):
            out = _replace_period(out, p["periods"][0])
            changed.append(f"period -> {_period_text(p['periods'][0])}")
        if p["metrics"] and set(p["metrics"]) != set(fm):
            out = _replace_metric(out, fm, p["metrics"]) if fm else out
            changed.append(f"metric -> {METRIC_TEXT[p['metrics'][0]]}")
        if changed:
            return out, "follow-up: " + ", ".join(changed)

    # pronoun / missing company: "what was its net income?" -> company (and period) from focus
    if not p["companies"] and fc:
        out, notes = q, []
        if PRONOUN.search(q):
            def sub(m):
                w = m.group(1).lower()
                if w in ("its", "their"):
                    return " and ".join(f"{NAMES.get(t, t)}'s" for t in fc) if len(fc) > 1 else _names(fc) + "'s"
                return _names(fc)
            out = PRONOUN.sub(sub, q, count=1)
            notes.append(f"'{PRONOUN.search(q).group(1)}' -> {_names(fc)}")
        elif p["metrics"] or p["periods"] or p["relations"]:
            out = q.rstrip("?. ") + f" for {_names(fc)}?"
            notes.append(f"company from context: {_names(fc)}")
        if notes:
            if p["metrics"] and not p["periods"] and fp:
                out = out.rstrip("?. ") + f" in {_period_text(fp[0])}?"
                notes.append(f"period from context: {_period_text(fp[0])}")
            return out, "follow-up: " + ", ".join(notes)
    return q, "new question"


# ---------------------------------------------------------------------------
# Answer engines as LangChain tools
# ---------------------------------------------------------------------------
class Engines:
    """Lazy holders, so the app can pass its cached objects and the slow generator loads only when needed."""

    def __init__(self, searcher=None, qa=None, multistep=None):
        self._searcher, self._qa, self._ms = searcher, qa, multistep

    def _get(self, x):
        return x() if callable(x) and not hasattr(x, "search") and not hasattr(x, "ask") else x

    @property
    def searcher(self):
        if self._searcher is None:
            from retrieval import HybridSearcher
            self._searcher = HybridSearcher()
        return self._get(self._searcher)

    @property
    def qa(self):
        if self._qa is None:
            from verify import SelfEvaluatingQA
            self._qa = SelfEvaluatingQA(searcher=self.searcher)
        return self._get(self._qa)

    @property
    def multistep(self):
        if self._ms is None:
            from multistep import MultiStep
            self._ms = MultiStep(self.searcher)
        return self._get(self._ms)


def _money(v, unit, metric):
    if metric == "gross_margin" or unit == "%":
        return f"{v:.1f}%"
    if metric == "eps_diluted" or "share" in str(unit).lower():
        return f"${v:.2f} per share"
    a = abs(v)
    s = f"{a / 1e9:.3f}B" if a >= 1e9 else f"{a / 1e6:.0f}M" if a >= 1e6 else f"{a:,.0f}"
    return ("-$" if v < 0 else "$") + s


def make_tools(engines):
    @tool
    def structured_lookup(question: str) -> dict:
        """Answer from XBRL financial facts and extracted relations; falls back to the best passages."""
        r = engines.searcher.search(question, k=5, method="auto")
        facts, rels, res = r["facts"], r["relations"], r["results"]
        evidence = [f"{x.ticker} {x.doc_type} {x.period}" for x in res.head(3).itertuples()]
        if facts is not None and not facts.empty:
            lines = []
            for f in facts.head(12).itertuples():
                per = f"FY{int(f.fiscal_year)}" + (f"Q{int(f.fiscal_quarter)}" if pd.notna(f.fiscal_quarter) else "")
                lines.append(f"- {NAMES.get(f.ticker, f.ticker)} {METRIC_TEXT.get(f.metric, f.metric)} {per}: "
                             f"{_money(f.value, f.unit, f.metric)}"
                             + (f" ({f.source_form})" if isinstance(getattr(f, 'source_form', None), str) else ""))
            return {"status": "ANSWER", "answer": "From the reported financial data (SEC XBRL):\n" + "\n".join(lines),
                    "evidence": ["SEC XBRL financial facts"] + evidence, "tickers": sorted(set(facts.ticker))}
        if rels is not None and not rels.empty:
            lines = [f"- {x.subject} {x.predicate.replace('_', ' ')} {x.object} "
                     f"({x.ticker} {x.doc_type} FY{int(x.fiscal_year) if pd.notna(x.fiscal_year) else '?'})" for x in rels.head(6).itertuples()]
            return {"status": "ANSWER", "answer": "From relations extracted from the filings:\n" + "\n".join(lines),
                    "evidence": evidence, "tickers": sorted(set(rels.ticker))}
        if res.empty:
            return {"status": "ABSTAIN", "answer": "I found nothing relevant in the documents.", "evidence": [],
                    "tickers": []}
        from verify import passage
        top = [passage(x, question) for x in res.head(3).itertuples()]
        text = "\n\n".join(f"**{p['header']}**: {p['text'][:450]}..." for p in top)
        return {"status": "PASSAGES", "answer": "Most relevant passages:\n\n" + text,
                "evidence": [p["header"] for p in top], "tickers": sorted(set(res.head(3).ticker))}

    @tool
    def verified_answer(question: str) -> dict:
        """Generate an answer with the local LLM, verify every claim against the evidence, retry or abstain."""
        r = engines.qa.ask(question)
        return {"status": r["status"], "answer": r["final_answer"], "evidence": r["passages"],
                "seconds": r["seconds"], "attempts": r["attempts"],
                "tickers": sorted({h.split("(")[1].split(")")[0] for h in r["passages"] if "(" in h})}

    @tool
    def multi_step(question: str) -> dict:
        """Decompose a multi-hop question, run the sub-steps in order and combine the results."""
        r = engines.multistep.ask(question)
        return {"status": "ANSWER", "answer": r["answer"],
                "evidence": [f"{e['source']} - {e['note']}" for e in r["evidence"]],
                "plan": [f"{s['id']}: {s['op']} {s['args']}" for s in r["plan"]],
                "tickers": sorted({e.get("ticker") for e in r["evidence"] if e.get("ticker")})}

    return {"lookup": structured_lookup, "verified": verified_answer, "multistep": multi_step}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph(engines=None, checkpointer=None):
    engines = engines or Engines()
    tools = make_tools(engines)

    def understand(state: ChatState):
        msgs = state["messages"]
        question = msgs[-1].content
        focus = state.get("focus") or {}
        turns = state.get("turns") or []
        # a run interrupted before it answered (e.g. the app reran) leaves an unanswered question: drop it
        dangling = []
        for m in reversed(msgs[:-1]):
            if not isinstance(m, HumanMessage):
                break
            dangling.append(RemoveMessage(id=m.id))
        if RECALL.search(question):
            return {"question": question, "resolved": question, "resolution": "question about the conversation",
                    "route": "recall", "messages": dangling}
        previous = turns[-1]["resolved"] if turns else ""
        resolved, how = resolve_followup(question, focus, previous)
        from multistep import decompose
        plan = decompose(resolved)
        quarterly = any("Q" in x for x in parse_query(resolved)["periods"])
        compare_only = all(st["op"] in ("fact", "answer_figures") for st in plan) and \
            not any("anchor" in st["args"] for st in plan)
        if plan[0]["op"] != "single" and not (compare_only and quarterly):   # multistep compares annual figures
            route = "multistep"
        else:
            route = "verified" if state.get("mode") == "verified" else "lookup"
        return {"question": question, "resolved": resolved, "resolution": how, "route": route, "messages": dangling}

    def recall(state: ChatState):
        turns = state.get("turns") or []
        q = state["question"].lower()
        if not turns:
            text = "We have not discussed anything yet in this session."
        elif re.search(r"last|previous|just", q):
            t = turns[-1]
            text = (f"Your last question was: \"{t['question']}\" (resolved as \"{t['resolved']}\").\n\n"
                    f"My answer ({t['status']}): {t['answer'][:600]}")
        elif "first" in q:
            text = f"Your first question in this session was: \"{turns[0]['question']}\"."
        else:
            cos = sorted({c for t in turns for c in t["companies"]})
            lines = [f"{i}. {t['resolved']} -> {t['status']}" for i, t in enumerate(turns, 1)]
            text = (f"In this session we covered {len(turns)} question(s)"
                    + (f" about {_names(cos)}" if cos else "") + ":\n" + "\n".join(lines))
            if state.get("summary"):
                text += f"\n\nOlder context (summarised): {state['summary']}"
        return {"result": {"status": "MEMORY", "answer": text, "evidence": ["session memory"], "tickers": []}}

    def run_tool(name):
        def node(state: ChatState):
            return {"result": tools[name].invoke({"question": state["resolved"]})}
        node.__name__ = name
        return node

    def remember(state: ChatState):
        r = state["result"]
        focus = dict(state.get("focus") or {})
        if state["route"] != "recall":
            p = parse_query(state["resolved"])
            p["companies"] = _ours(_by_mention(state["resolved"], p["companies"]))
            for key in ("companies", "metrics", "periods"):
                if p[key]:
                    focus[key] = p[key]
            if not p["companies"] and r.get("tickers"):
                focus["companies"] = r["tickers"][:2]
        turn = {"n": len(state.get("turns") or []) + 1, "time": datetime.now().isoformat(timespec="seconds"),
                "question": state["question"], "resolved": state["resolved"], "resolution": state["resolution"],
                "route": state["route"], "status": r["status"], "answer": r["answer"],
                "evidence": r.get("evidence", [])[:5], "companies": focus.get("companies", [])
                if state["route"] != "recall" else []}
        turns = ((state.get("turns") or []) + [turn])[-MAX_TURNS_LOGGED:]
        reply = r["answer"]
        if state["resolution"].startswith(("follow-up", "comparison")):
            reply = f"*Understood as: {state['resolved']}*\n\n" + reply
        update = {"focus": focus, "turns": turns, "messages": [AIMessage(reply, additional_kwargs={
            "status": r["status"], "route": state["route"], "resolved": state["resolved"],
            "evidence": r.get("evidence", [])[:5]})]}
        # bounded session memory: trim old messages, keep their gist in the running summary
        msgs = state["messages"]
        if len(msgs) + 1 > MAX_MESSAGES:
            drop = msgs[:len(msgs) + 1 - MAX_MESSAGES]
            gist = "; ".join(f"Q: {m.content[:80]}" for m in drop if isinstance(m, HumanMessage))
            update["summary"] = ((state.get("summary") or "") + ("; " if state.get("summary") and gist else "")
                                 + gist)[-2000:]
            update["messages"] = [RemoveMessage(id=m.id) for m in drop] + update["messages"]
        return update

    g = StateGraph(ChatState)
    g.add_node("understand", understand)
    g.add_node("recall", recall)
    for name in tools:
        g.add_node(name, run_tool(name))
    g.add_node("remember", remember)
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", lambda s: s["route"], ["recall", *tools])
    for name in ["recall", *tools]:
        g.add_edge(name, "remember")
    g.add_edge("remember", END)
    return g.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------
class FinDocChat:
    def __init__(self, engines=None, db_path=MEMORY_DB):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.saver = SqliteSaver(self.conn)
        self.graph = build_graph(engines, self.saver)

    @staticmethod
    def new_session():
        return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]

    def ask(self, question, thread_id, mode="fast"):
        cfg = {"configurable": {"thread_id": thread_id}}
        out = self.graph.invoke({"messages": [HumanMessage(question)], "mode": mode}, cfg)
        t = out["turns"][-1]
        return {**t, "focus": out.get("focus", {}), "reply": out["messages"][-1].content}

    def state(self, thread_id):
        return self.graph.get_state({"configurable": {"thread_id": thread_id}}).values

    def sessions(self):
        try:
            rows = self.conn.execute("SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id DESC").fetchall()
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows]

    def delete(self, thread_id):
        self.saver.delete_thread(thread_id)


if __name__ == "__main__":
    chat = FinDocChat()
    sid = "demo-" + uuid.uuid4().hex[:4]
    for q in ["What was NVIDIA's revenue in the third quarter of fiscal 2024?", "What about AMD?", "and Q4?",
              "What was its net income in fiscal 2023?", "compare that with Intel", "Who is its CEO?",
              "Who was Intel's CFO when the Tower Semiconductor deal was terminated?",
              "summarize our conversation"]:
        r = chat.ask(q, sid)
        print(f"\nUSER: {q}\n  resolved: {r['resolved']}  [{r['resolution']}]  route={r['route']}\n"
              f"  focus: {r['focus']}\n  {r['status']}: {r['answer'][:300]}")
