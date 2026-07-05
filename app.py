"""Streamlit application for the research knowledge-graph pipeline.

Run with: streamlit run app.py
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

import cognee
import streamlit as st
from dotenv import load_dotenv

from chat import (
    BRIEF_SYSTEM_PROMPT,
    MAX_HISTORY_TURNS,
    _build_query_with_context,
    _compact_text,
    _paper_inventory_answer,
)
from graph_store import (
    NODE_NAME_CANDIDATES,
    NODE_TYPE_CANDIDATES,
    load_graph,
    node_property,
    pick_col,
    resolve_node_name,
)
from ingest import ingest
from novelty import find_novel_pairs
from search_utils import extract_search_text

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = APP_DIR / "uploaded_papers"
DATASET_NAME = "research"
SUPPORTED_FILES = ["pdf", "docx", "pptx", "txt", "md", "csv"]

st.set_page_config(
    page_title="Research Copilot",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem;}
      [data-testid="stMetric"] {background: rgba(120,120,120,.06); border: 1px solid rgba(120,120,120,.18); padding: 1rem; border-radius: .8rem;}
      .eyebrow {font-size:.78rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase; opacity:.62;}
      .hero {font-size:2.45rem; font-weight:750; line-height:1.1; margin:.25rem 0 .5rem;}
      .subtle {opacity:.7; font-size:1.02rem; margin-bottom:1.4rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def run_async(coro):
    """Run one async backend operation from Streamlit's synchronous runner."""
    return asyncio.run(coro)


def safe_filename(name: str) -> str:
    """Keep uploads inside UPLOAD_DIR and make collisions predictable."""
    clean = Path(name).name
    return re.sub(r"[^A-Za-z0-9._ -]", "_", clean) or "upload"


def graph_snapshot() -> tuple[list, list]:
    try:
        return load_graph()
    except Exception:
        return [], []


def graph_entities() -> dict[str, list[str]]:
    nodes, _ = graph_snapshot()
    if not nodes:
        return {}
    type_col = pick_col(nodes[0], NODE_TYPE_CANDIDATES, "nodes", required=False)
    name_col = pick_col(nodes[0], NODE_NAME_CANDIDATES, "nodes", required=False)
    if not type_col or not name_col:
        return {}

    entities: dict[str, set[str]] = {}
    for node in nodes:
        kind = str(node.get(type_col) or "Unknown")
        name = node_property(node, "title") or resolve_node_name(node, name_col)
        if name:
            entities.setdefault(kind, set()).add(str(name))
    return {kind: sorted(names) for kind, names in sorted(entities.items())}


def paper_titles() -> list[str]:
    return graph_entities().get("Paper", [])


def initialise_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("last_candidates", [])


async def reset_workspace() -> None:
    await cognee.prune.prune_data()
    await cognee.prune.prune_system(metadata=True)


def render_sidebar() -> str:
    with st.sidebar:
        st.title("Research Copilot")
        page = st.radio(
            "Navigation",
            ["Overview", "Add papers", "Chat", "Discover", "Graph"],
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("OPENAI CONNECTION")
        api_key = st.text_input(
            "API key",
            type="password",
            placeholder="Uses .env when left blank",
            label_visibility="collapsed",
        )
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
            os.environ["LLM_API_KEY"] = api_key
        configured = bool(os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY"))
        st.success("API key configured") if configured else st.warning("API key required")

        nodes, edges = graph_snapshot()
        st.divider()
        st.caption("WORKSPACE")
        left, right = st.columns(2)
        left.metric("Nodes", len(nodes))
        right.metric("Edges", len(edges))

        with st.expander("Advanced settings"):
            triplets = st.toggle("Evidence embeddings", value=True)
            figures = st.toggle("Caption PDF figures", value=False)
            os.environ["TRIPLET_EMBEDDING"] = str(triplets).lower()
            os.environ["CAPTION_FIGURES"] = str(figures).lower()
            st.caption("Figure captioning adds vision-model calls during ingestion.")

            if st.button("Reset workspace", use_container_width=True):
                try:
                    with st.spinner("Resetting…"):
                        run_async(reset_workspace())
                    st.session_state.messages = []
                    st.session_state.chat_history = []
                    st.session_state.last_candidates = []
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not reset: {exc}")
    return page


def page_header(label: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="eyebrow">{label}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="subtle">{subtitle}</div>', unsafe_allow_html=True)


def render_overview() -> None:
    page_header("Knowledge workspace", "Turn papers into connected research insight", "Upload a corpus, ask grounded questions, and surface method–dataset combinations worth investigating.")
    nodes, edges = graph_snapshot()
    papers = paper_titles()
    c1, c2, c3 = st.columns(3)
    c1.metric("Papers", len(papers))
    c2.metric("Knowledge nodes", len(nodes))
    c3.metric("Relationships", len(edges))

    st.subheader("Get started")
    a, b, c = st.columns(3)
    with a:
        st.info("**1 · Add papers**\n\nUpload PDFs or documents and build the knowledge graph.")
    with b:
        st.info("**2 · Ask questions**\n\nExplore findings across papers with short conversational memory.")
    with c:
        st.info("**3 · Discover gaps**\n\nRank structurally novel method and dataset pairings.")

    if papers:
        st.subheader("Current library")
        for title in papers[:8]:
            st.markdown(f"- {title}")
        if len(papers) > 8:
            st.caption(f"And {len(papers) - 8} more.")
    else:
        st.warning("Your workspace is empty. Open **Add papers** from the sidebar to begin.")


def render_upload() -> None:
    page_header("Ingestion", "Add research papers", "Files are added incrementally; unchanged content is not processed twice.")
    files = st.file_uploader(
        "Drop files here",
        type=SUPPORTED_FILES,
        accept_multiple_files=True,
        help="PDF, Word, PowerPoint, Markdown, text, and CSV are supported.",
    )
    if files:
        total_mb = sum(file.size for file in files) / 1_048_576
        st.caption(f"{len(files)} file(s) selected · {total_mb:.1f} MB")

    if st.button("Build knowledge graph", type="primary", disabled=not files):
        if not (os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")):
            st.error("Add an OpenAI API key in the sidebar or your .env file first.")
            return
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        paths = []
        for file in files:
            destination = UPLOAD_DIR / safe_filename(file.name)
            destination.write_bytes(file.getvalue())
            paths.append(str(destination))
        try:
            with st.status("Building your knowledge graph…", expanded=True) as status:
                st.write("Preparing documents")
                st.write("Extracting entities and relationships")
                run_async(ingest(paths, dataset_name=DATASET_NAME, reset=False))
                status.update(label="Knowledge graph ready", state="complete")
            st.success(f"Added {len(paths)} document(s).")
        except Exception as exc:
            st.error(f"Ingestion failed: {type(exc).__name__}: {exc}")

    titles = paper_titles()
    if titles:
        st.divider()
        st.subheader(f"Library · {len(titles)} papers")
        for title in titles:
            st.markdown(f"- {title}")


def answer_question(question: str) -> str:
    local = _paper_inventory_answer(question)
    if local is not None:
        return local
    context = st.session_state.chat_history[-MAX_HISTORY_TURNS:]
    query = _build_query_with_context(context, question)
    results = run_async(
        cognee.search(
            query_type=cognee.SearchType.GRAPH_COMPLETION,
            query_text=query,
            system_prompt=BRIEF_SYSTEM_PROMPT,
        )
    )
    return extract_search_text(results) or "I couldn't find a grounded answer in the graph."


def render_chat() -> None:
    page_header("Grounded Q&A", "Chat with your papers", "Answers use the local knowledge graph and the last few turns for follow-up context.")
    if not graph_snapshot()[0]:
        st.warning("Add and ingest at least one paper before starting a chat.")
        return

    if st.session_state.messages and st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if question := st.chat_input("Ask about methods, results, datasets, or comparisons…"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the graph…"):
                    answer = answer_question(question)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.session_state.chat_history.append((question, _compact_text(answer)))
            except Exception as exc:
                st.error(f"Search failed: {type(exc).__name__}: {exc}")


def render_discover() -> None:
    page_header("Research discovery", "Find promising combinations", "Rank method–dataset pairs connected through shared tasks but not already linked by a paper.")
    limit = st.slider("Candidates to show", 3, 20, 8)
    if st.button("Find research gaps", type="primary"):
        try:
            with st.spinner("Analysing graph structure…"):
                st.session_state.last_candidates = run_async(find_novel_pairs())[:limit]
        except Exception as exc:
            st.error(f"Discovery failed: {type(exc).__name__}: {exc}")

    candidates = st.session_state.last_candidates
    if not candidates:
        st.info("Run discovery after ingesting papers. A small corpus may not contain enough shared task connections yet.")
        return
    for rank, item in enumerate(candidates, 1):
        with st.container(border=True):
            st.markdown(f"**{rank}. {item['method']} × {item['dataset']}**")
            c1, c2 = st.columns(2)
            c1.metric("Shared tasks", item.get("shared_neighbors", 0))
            similarity = item.get("similarity")
            c2.metric("Lexical similarity", f"{similarity:.2f}" if isinstance(similarity, (int, float)) else "—")


def render_graph() -> None:
    page_header("Knowledge graph", "Visualise and explore entities", "Browse extracted entities and view the interactive graph visualization.")

    # Render interactive graph visualization
    graph_html_path = APP_DIR / "graph_debug.html"
    if graph_html_path.exists():
        with st.expander("Interactive visualization", expanded=True):
            with open(graph_html_path, "r", encoding="utf-8") as f:
                html_content = f.read()
            st.components.v1.html(html_content, height=600, scrolling=True)
    elif graph_snapshot()[0]:
        st.info("Run the pipeline once with `python main.py` to generate the graph visualization.")

    st.divider()

    entities = graph_entities()
    if not entities:
        st.warning("No graph data yet. Add papers to build the knowledge graph.")
        return
    types = list(entities)
    selected = st.multiselect("Entity types", types, default=types[:3])
    query = st.text_input("Filter entities", placeholder="Search by name…").strip().lower()
    for kind in selected:
        names = [name for name in entities[kind] if not query or query in name.lower()]
        with st.expander(f"{kind} · {len(names)}", expanded=len(selected) == 1):
            if names:
                for name in names:
                    st.markdown(f"- {name}")
            else:
                st.caption("No matches")


def main() -> None:
    initialise_state()
    page = render_sidebar()
    {
        "Overview": render_overview,
        "Add papers": render_upload,
        "Chat": render_chat,
        "Discover": render_discover,
        "Graph": render_graph,
    }[page]()


if __name__ == "__main__":
    main()
