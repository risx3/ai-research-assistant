import json
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from research_assistant.agents.critic import CriticAgent
from research_assistant.agents.query_planner import QueryPlannerAgent
from research_assistant.agents.retriever import RetrieverAgent
from research_assistant.agents.summarizer import SummarizerAgent
from research_assistant.config import Config
from research_assistant.models.research_output import ResearchReport
from research_assistant.utils.ollama_client import OllamaClient
from research_assistant.utils.vector_store import VectorStore

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { padding: 6px 18px; border-radius: 6px 6px 0 0; }
.metric-card { background: #1e1e2e; border-radius: 10px; padding: 16px; margin: 4px 0; }
</style>
""", unsafe_allow_html=True)


# ── Cached singletons ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_ollama(model: str, base_url: str) -> OllamaClient:
    return OllamaClient(model=model, base_url=base_url)


@st.cache_resource(show_spinner=False)
def get_vector_store(model: str, base_url: str) -> VectorStore:
    ollama = get_ollama(model, base_url)
    return VectorStore(ollama)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 Research Assistant")
    st.caption("Multi-Agent RAG · Powered by Ollama")
    st.divider()

    st.subheader("Model Settings")
    ollama_model = st.text_input("LLM model", value="llama3.2", help="Any model pulled in Ollama")
    embedding_model = st.text_input("Embedding model", value="nomic-embed-text")
    base_url = st.text_input("Ollama URL", value="http://localhost:11434")

    st.subheader("Retrieval")
    web_search_on = st.toggle("Web search (DuckDuckGo)", value=True)
    max_docs = st.slider("Max sources", min_value=2, max_value=15, value=5)

    st.divider()

    # ── Document upload ───────────────────────────────────────────────────────
    st.subheader("Index Documents")
    uploaded = st.file_uploader(
        "Upload PDF / TXT / MD",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Index uploaded files", use_container_width=True):
        store = get_vector_store(ollama_model, base_url)
        docs_dir = Path("data/documents")
        docs_dir.mkdir(parents=True, exist_ok=True)
        total_chunks = 0
        with st.spinner("Indexing…"):
            for f in uploaded:
                dest = docs_dir / f.name
                dest.write_bytes(f.read())
                total_chunks += store.add_file(dest)
        st.success(f"Indexed {len(uploaded)} file(s) → {total_chunks} chunks")

    st.divider()

    # ── History ───────────────────────────────────────────────────────────────
    st.subheader("History")
    output_dir = Path("output")
    history_files = sorted(output_dir.glob("*.json"), reverse=True)[:10] if output_dir.exists() else []
    if history_files:
        labels = {f.stem: f for f in history_files}
        choice = st.selectbox("Past reports", ["— select —"] + list(labels.keys()), label_visibility="collapsed")
        if choice != "— select —":
            raw = json.loads(labels[choice].read_text())
            st.session_state["report"] = ResearchReport.model_validate(raw)
            st.session_state["loaded_from_history"] = True
    else:
        st.caption("No past reports yet.")


# ── Main ──────────────────────────────────────────────────────────────────────
st.title("AI Research Assistant")
st.caption("Ask a question → 4 agents collaborate to build a structured research report.")

query = st.text_area(
    "Research question",
    placeholder="e.g. What are the key differences between RAG and fine-tuning for LLMs?",
    height=90,
)

col_run, col_clear = st.columns([1, 5])
with col_run:
    run_clicked = st.button("Run Research", type="primary", use_container_width=True)
with col_clear:
    if st.button("Clear", use_container_width=False):
        st.session_state.pop("report", None)
        st.session_state.pop("loaded_from_history", None)
        st.rerun()


def run_pipeline(query: str) -> ResearchReport:
    cfg = Config(
        ollama_model=ollama_model,
        embedding_model=embedding_model,
        ollama_base_url=base_url,
        web_search_enabled=web_search_on,
        max_retrieval_docs=max_docs,
    )

    ollama = get_ollama(cfg.ollama_model, cfg.ollama_base_url)
    store = get_vector_store(cfg.ollama_model, cfg.ollama_base_url)

    if not ollama.is_available():
        st.error("Ollama is not running. Start it with: `ollama serve`")
        st.stop()

    planner = QueryPlannerAgent(ollama)
    retriever = RetrieverAgent(store, web_search_enabled=web_search_on, max_retrieval_docs=max_docs)
    summarizer = SummarizerAgent(ollama)
    critic = CriticAgent(ollama)

    status = st.status("Running research pipeline…", expanded=True)

    with status:
        st.write("**Query Planner** — decomposing question…")
        plan = planner.plan(query)
        st.write(f"  → {len(plan.sub_queries)} sub-queries identified")

        st.write("**Retriever** — fetching sources…")
        citations = retriever.retrieve(plan)
        st.write(f"  → {len(citations)} sources collected")

        st.write("**Summarizer** — synthesizing notes…")
        notes = summarizer.summarize(plan, citations)
        st.write(f"  → {len(notes)} research notes produced")

        st.write("**Critic** — evaluating research quality…")
        critique = critic.critique(plan, notes)
        st.write(f"  → confidence {critique.confidence_score:.0%}")

        st.write("**Synthesizing executive summary…**")
        summary_prompt = (
            f"Synthesize these research notes into a cohesive executive summary (3-5 paragraphs):\n\n"
            f"Query: {query}\n\nNotes:\n"
            + "\n\n".join(f"{n.topic}: {n.content}" for n in notes)
        )
        summary = ollama.generate(
            summary_prompt,
            system="You are a research synthesizer. Write a clear, concise executive summary.",
        )
        status.update(label="Research complete!", state="complete")

    report = ResearchReport(
        query=query,
        query_plan=plan,
        notes=notes,
        summary=summary,
        critique=critique,
    )

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    slug = query[:40].replace(" ", "_").lower()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    (output_dir / f"{slug}_{ts}.json").write_text(report.model_dump_json(indent=2))

    return report


if run_clicked:
    if not query.strip():
        st.warning("Please enter a research question.")
    else:
        st.session_state["report"] = run_pipeline(query.strip())
        st.session_state.pop("loaded_from_history", None)


# ── Results ───────────────────────────────────────────────────────────────────
report: ResearchReport | None = st.session_state.get("report")

if report:
    st.divider()

    if st.session_state.get("loaded_from_history"):
        st.info(f"Loaded from history: **{report.query}**")

    # Top metrics row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sub-queries", len(report.query_plan.sub_queries))
    c2.metric("Sources", len(report.all_citations()))
    c3.metric("Research notes", len(report.notes))
    c4.metric("Confidence", f"{report.critique.confidence_score:.0%}")

    tab_summary, tab_notes, tab_citations, tab_critique, tab_raw = st.tabs(
        ["Summary", "Research Notes", "Citations", "Critique", "Raw JSON"]
    )

    # ── Summary tab ───────────────────────────────────────────────────────────
    with tab_summary:
        st.subheader(report.query)
        st.markdown(report.summary)

        with st.expander("Query plan"):
            st.markdown(f"**Reasoning:** {report.query_plan.reasoning}")
            st.markdown("**Sub-queries:**")
            for i, sq in enumerate(report.query_plan.sub_queries, 1):
                st.markdown(f"{i}. {sq}")
            st.markdown("**Search keywords:** " + " · ".join(f"`{k}`" for k in report.query_plan.search_keywords))

    # ── Notes tab ─────────────────────────────────────────────────────────────
    with tab_notes:
        if not report.notes:
            st.info("No notes were generated (vector store may be empty — try uploading documents or enabling web search).")
        for note in report.notes:
            with st.expander(f"**{note.topic}** — confidence {note.confidence:.0%}", expanded=True):
                if note.key_points:
                    st.markdown("**Key Points**")
                    for kp in note.key_points:
                        st.markdown(f"- {kp}")
                st.markdown("---")
                st.markdown(note.content)
                if note.citations:
                    st.caption("Sources: " + " · ".join(
                        f"[{c.source}]({c.url})" if c.url else c.source
                        for c in note.citations
                    ))

    # ── Citations tab ─────────────────────────────────────────────────────────
    with tab_citations:
        all_cites = report.all_citations()
        if not all_cites:
            st.info("No citations collected.")
        else:
            for c in all_cites:
                with st.container(border=True):
                    col_a, col_b = st.columns([4, 1])
                    with col_a:
                        if c.url:
                            st.markdown(f"**[{c.source}]({c.url})**")
                        else:
                            st.markdown(f"**{c.source}**")
                        st.caption(c.excerpt[:300] + ("…" if len(c.excerpt) > 300 else ""))
                    with col_b:
                        st.metric("Relevance", f"{c.relevance_score:.0%}")

    # ── Critique tab ──────────────────────────────────────────────────────────
    with tab_critique:
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("**Strengths**")
            for s in report.critique.strengths:
                st.success(s, icon="✅")

            st.markdown("**Weaknesses**")
            for w in report.critique.weaknesses:
                st.warning(w, icon="⚠️")

        with col_right:
            st.markdown("**Missing aspects**")
            for m in report.critique.missing_aspects:
                st.error(m, icon="❌")

        st.divider()
        st.markdown("**Recommendation**")
        st.info(report.critique.recommendation)

        st.progress(report.critique.confidence_score, text=f"Overall confidence: {report.critique.confidence_score:.0%}")

    # ── Raw JSON tab ──────────────────────────────────────────────────────────
    with tab_raw:
        st.json(json.loads(report.model_dump_json()))
        st.download_button(
            "Download JSON",
            data=report.model_dump_json(indent=2),
            file_name=f"research_{report.generated_at.strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )
