"""
Stage 8: Orchestration

Runs all previous stages in order for each novel pair and prints a final
hypothesis report. This is the entry point of the program.

Run with:
    python main.py                  # incremental ingest (only new/changed papers) + full report
    SKIP_INGEST=true python main.py # skip ingestion entirely, reuse existing graph
    RESET_GRAPH=true python main.py # wipe and fully rebuild the graph from scratch

BUG FIX: this file previously hardcoded reset=True on every run, directly
contradicting its own comment ("IMPORTANT: reset=False here... reset=True
wipes the whole graph and forces a full LLM re-extraction + re-embedding
of everything on every run, which burns API cost fast"). That meant every
run was paying full re-ingestion cost for every paper, including ones
already processed in a prior run - the exact "save the two already-spent
embedding calls" scenario this project cares about.

Cognee's add()/cognify() already default to incremental_loading=True,
with two dedup layers (content-hash in add(), pipeline-status in
cognify()) - so with reset=False, adding a data/papers/ folder that's
mostly-already-ingested plus one new paper automatically only spends
LLM/embedding calls on the new one. reset=False is now the real default;
set RESET_GRAPH=true only when you deliberately want a clean slate (e.g.
you changed schema.py).

FIXED: item["hypothesis"] and item["evidence"] used to contain raw Cognee
response dicts (see search_utils.py for why) and were printed with a bare
print(item["evidence"]) - i.e. "Evidence: [{'dataset_id': UUID(...), ...}]".
hypothesis.py and evidence.py now return clean text/lists, and this file
renders evidence as readable "- bullet" lines.

ADDED: run_history.py tracking - pairs the Critic already approved in a
past run are reused directly (Stage 6/7 skipped entirely) instead of
re-verified every time, and a cumulative summary is printed alongside the
per-run eval summary.
"""

import asyncio
import os
from pathlib import Path
import cognee

from ingest import ingest_papers_folder, DEFAULT_PAPERS_DIR
from novelty import find_novel_pairs
from temporal import check_temporal_novelty
from agents import run_refinement
from evidence import get_evidence
from eval import evaluate_run, format_eval_summary
from run_history import find_prior_result, record_result, summary as history_summary

DATASET_NAME = "research"


async def close_cognee_telemetry_session():
    """Best-effort cleanup for Cognee's fire-and-forget telemetry client."""
    try:
        from cognee.shared import utils as cognee_utils

        session = getattr(cognee_utils, "_telemetry_session", None)
        if session is not None and not session.closed:
            await session.close()
        cognee_utils._telemetry_session = None
        cognee_utils._telemetry_session_loop = None
    except Exception:
        pass


def print_report(report: list) -> None:
    for item in report:
        print("=" * 60)
        status = "APPROVED" if item["approved"] else "NOT APPROVED"
        if item.get("from_cache"):
            status += " [cached from prior run]"
        novelty_bits = []
        if item.get("shared_neighbors") is not None:
            novelty_bits.append(f"shared_neighbors={item['shared_neighbors']}")
        if item.get("similarity") is not None:
            novelty_bits.append(f"similarity={item['similarity']}")
        novelty_str = f" [{', '.join(novelty_bits)}]" if novelty_bits else ""

        print(f"{item['method']} x {item['dataset']} ({status}){novelty_str}")
        print()
        print(item["hypothesis"] or "(no hypothesis text returned)")
        print()
        print(f"Temporal note: {item['temporal_note']}")
        print()

        evidence = item.get("evidence") or []
        if evidence:
            print("Evidence:")
            for bullet in evidence:
                print(f"  - {bullet}")
        else:
            print("Evidence: (none retrieved)")
        print()


async def process_pair(pair: dict, index: int) -> dict:
    method_name = pair["method"]
    dataset_name = pair["dataset"]

    temporal_note = await check_temporal_novelty(method_name, dataset_name)

    prior = find_prior_result(method_name, dataset_name)
    if prior is not None and prior.get("approved"):
        print(f"  [cache] {method_name} x {dataset_name} was already approved "
              f"in a prior run - reusing it, skipping Stage 6/7 calls.")
        return {
            "method": method_name,
            "dataset": dataset_name,
            "hypothesis": prior["hypothesis"],
            "approved": True,
            "temporal_note": temporal_note,
            "evidence": prior.get("evidence", []),
            "shared_neighbors": pair.get("shared_neighbors"),
            "similarity": pair.get("similarity"),
            "from_cache": True,
        }

    refinement = await run_refinement(method_name, dataset_name, session_id=f"run-{index}")
    evidence = await get_evidence(method_name, dataset_name) if refinement["approved"] else []
    record_result(method_name, dataset_name, refinement["approved"], refinement["hypothesis"], evidence)

    return {
        "method": method_name,
        "dataset": dataset_name,
        "hypothesis": refinement["hypothesis"],
        "approved": refinement["approved"],
        "temporal_note": temporal_note,
        "evidence": evidence,
        "shared_neighbors": pair.get("shared_neighbors"),
        "similarity": pair.get("similarity"),
        "from_cache": False,
    }


async def main():
    try:
        skip_ingest = os.environ.get("SKIP_INGEST", "false").lower() == "true"
        reset_graph = os.environ.get("RESET_GRAPH", "false").lower() == "true"

        if skip_ingest:
            print("SKIP_INGEST=true -> reusing existing graph, no add()/cognify() calls made.")
        else:
            if reset_graph:
                print("RESET_GRAPH=true -> wiping the graph and rebuilding from scratch "
                      "(full LLM extraction + embeddings for every paper).")
            else:
                print("Ingesting data/papers/ (incremental: Cognee will skip any paper "
                      "whose content was already processed - only new/changed papers "
                      "cost LLM/embedding calls).")
            await ingest_papers_folder(DEFAULT_PAPERS_DIR, dataset_name=DATASET_NAME, reset=reset_graph)

        pairs = await find_novel_pairs()
        top_pairs = pairs[:3]

        report = [await process_pair(pair, i) for i, pair in enumerate(top_pairs)]

        print_report(report)

        run_metrics = evaluate_run(report, novel_pairs=top_pairs)
        print(format_eval_summary(run_metrics))
        print()

        cumulative = history_summary()
        print("Cumulative across all logged runs "
              f"(run_history.jsonl): {cumulative['total_runs_logged']} pairs verified, "
              f"{cumulative['unique_pairs_seen']} unique, "
              f"{cumulative['cumulative_approval_rate']:.0%} approval rate.")
        print()

        # Optional debug visualization of the full graph
        graph_debug_path = str(Path("graph_debug.html").resolve())
        await cognee.visualize_graph(graph_debug_path, dataset=DATASET_NAME)
        print(f"Graph visualization written to: {graph_debug_path}")
    finally:
        await close_cognee_telemetry_session()


if __name__ == "__main__":
    asyncio.run(main())
