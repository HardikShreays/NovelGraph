"""
Interactive chat with your ingested research papers.

This is separate from the Stages 1-8 pipeline (hypothesis.py, evidence.py,
etc. use specific search types for the hypothesis-generation workflow).
This script is for open-ended Q&A over whatever you've already ingested
with ingest.py / main.py.

Run with:
    python chat.py

Requires that you've already run ingest.py (or main.py) at least once, so
there's a graph to query.

FIXED: previously did `answer = results[0]`, which is the raw
{'dataset_id': UUID(...), 'search_result': [...], ...} dict cognee.search()
returns per dataset - so the REPL was printing that whole dict instead of
the answer text. Now uses search_utils.extract_search_text() to pull the
actual text out. See search_utils.py for details.

ADDED: lightweight in-session conversational memory. Previously every
question was answered in total isolation - "what about applying it to
Task Z?" had no idea what "it" referred to, since nothing carried
context between turns. Now the last few exchanges are prepended as
context to each new query before it's sent to Cognee's GRAPH_COMPLETION
search.

This is intentionally NOT persisted to disk across process restarts -
that's a different, heavier feature (a real session store) that isn't
needed for an open-ended exploratory REPL like this one. The knowledge
graph itself is what's meant to persist across restarts here; this just
fixes the "no memory even within one sitting" gap. See the project
README's "Persistent memory" section for the full reasoning.
"""

import asyncio
from collections import deque
import re
import cognee
from cognee import SearchType
from graph_store import (
    load_graph,
    node_property,
    pick_col,
    resolve_node_name,
    NODE_NAME_CANDIDATES,
    NODE_TYPE_CANDIDATES,
)
from search_utils import extract_search_text

MAX_HISTORY_TURNS = 3
MAX_MEMORY_ANSWER_CHARS = 300

BRIEF_SYSTEM_PROMPT = (
    "Answer using the provided graph context. Default to brief answers: "
    "use at most 4 sentences or 3 bullets. Do not add introductions, paper "
    "inventories, or extra sections unless the user asks for them. If the "
    "user explicitly asks for detail, depth, a full plan, or step-by-step "
    "reasoning, then provide a longer answer."
)


def _wants_detailed_answer(query: str) -> bool:
    normalized = query.lower()
    return bool(
        re.search(
            r"\b(explain in detail|detail(?:ed)?|deep dive|in depth|full plan|"
            r"step[- ]?by[- ]?step|comprehensive|elaborate|long answer)\b",
            normalized,
        )
    )


def _compact_text(text: str, limit: int = MAX_MEMORY_ANSWER_CHARS) -> str:
    """Keep chat memory useful without resending whole generated answers."""
    one_line = " ".join(str(text).split())
    if len(one_line) <= limit:
        return one_line
    return one_line[: limit - 3].rstrip() + "..."


def _build_query_with_context(history: deque, query: str) -> str:
    detail_instruction = (
        "The user asked for detail, so a longer answer is allowed."
        if _wants_detailed_answer(query)
        else "The user did not ask for detail. Keep the answer brief."
    )

    if not history:
        return f"{detail_instruction}\n\nQuestion: {query}"

    context = "\n\n".join(
        f"Previous question: {q}\nPrevious answer summary: {a}" for q, a in history
    )
    return (
        f"Conversation so far:\n{context}\n\n"
        f"New question (use the conversation above only to resolve "
        f"pronouns/follow-ups. {detail_instruction}): {query}"
    )


def _paper_inventory_answer(query: str) -> str | None:
    """Answer simple paper inventory questions locally, with zero LLM calls."""
    normalized = query.lower()
    asks_about_papers = re.search(r"\b(papers?|documents?|pdfs?)\b", normalized)
    asks_inventory = re.search(
        r"\b(how many|count|list|what papers|which papers|currently.*graph|access)\b",
        normalized,
    )
    if not (asks_about_papers and asks_inventory):
        return None

    try:
        nodes, _ = load_graph()
    except Exception:
        return None

    if not nodes:
        return "I do not see any papers in the local graph yet."

    type_col = pick_col(nodes[0], NODE_TYPE_CANDIDATES, "nodes", required=False)
    name_col = pick_col(nodes[0], NODE_NAME_CANDIDATES, "nodes", required=False)
    if not type_col or not name_col:
        return None

    papers = []
    seen = set()
    for node in nodes:
        if node.get(type_col) != "Paper":
            continue
        title = node_property(node, "title") or resolve_node_name(node, name_col)
        if not title or title in seen:
            continue
        seen.add(title)
        papers.append(str(title))

    if not papers:
        return "I do not see any Paper nodes in the local graph yet."

    papers.sort()
    if re.search(r"\b(how many|count)\b", normalized) and not re.search(r"\b(list|what|which)\b", normalized):
        return f"There are {len(papers)} papers currently in the graph."

    paper_lines = "\n".join(f"{index}. {title}" for index, title in enumerate(papers, start=1))
    return f"There are {len(papers)} papers currently in the graph:\n{paper_lines}"


async def chat():
    print("Chat with your knowledge graph. Type 'exit' or 'quit' to stop.\n")
    history = deque(maxlen=MAX_HISTORY_TURNS)

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            break

        local_answer = _paper_inventory_answer(query)
        if local_answer is not None:
            print(f"\nCognee: {local_answer}\n")
            history.append((query, _compact_text(local_answer)))
            continue

        query_with_context = _build_query_with_context(history, query)

        # GRAPH_COMPLETION is Cognee's default conversational mode: it pulls
        # relevant graph context (entities + relationships) and asks an LLM
        # to answer grounded in that context.
        results = await cognee.search(
            query_type=SearchType.GRAPH_COMPLETION,
            query_text=query_with_context,
            system_prompt=BRIEF_SYSTEM_PROMPT,
        )
        answer = extract_search_text(results) or "(no answer found in the graph)"
        print(f"\nCognee: {answer}\n")

        history.append((query, _compact_text(answer)))


if __name__ == "__main__":
    asyncio.run(chat())
