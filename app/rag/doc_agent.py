"""Document retrieval agent node for LangGraph."""

from __future__ import annotations

import time
from typing import Any

from langchain_core.tools import tool

from app.rag.retriever import hybrid_search
from app.state import GraphState


@tool
def search_documents(query: str, doc_type: str | None = None) -> list[dict[str, Any]]:
    """Search Meridian Wealth PDFs (fund factsheets, market outlook, policies, guides)."""
    filters = {"doc_type": doc_type} if doc_type else None
    chunks = hybrid_search(query, filters=filters)
    return [
        {
            **ch.model_dump(),
            "citation": ch.to_citation().model_dump(),
        }
        for ch in chunks
    ]


def doc_agent_node(state: GraphState) -> dict[str, Any]:
    t0 = time.perf_counter()
    question = state["question"]
    chunks = hybrid_search(question)
    doc_results = [ch.model_dump() for ch in chunks]
    citations = [ch.to_citation().model_dump() for ch in chunks]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    sources = ", ".join(sorted({f"{c['source_file']} p.{c['page']}" for c in citations})) or "none"
    return {
        "doc_results": doc_results,
        "citations": citations,
        "trace": [
            {
                "node": "doc_agent",
                "latency_ms": elapsed_ms,
                "detail": f"Retrieved {len(doc_results)} chunks ({sources})",
            }
        ],
    }
