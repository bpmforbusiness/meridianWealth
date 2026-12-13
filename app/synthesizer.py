"""Evidence-grounded answer synthesizer for documents, SQL results, or hybrid responses."""

from __future__ import annotations

import json
import time
from typing import Any

from app.access import mask_account_ids_in_text
from app.config import get_chat_model, has_any_llm_key
from app.state import GraphState

_SYNTH_SYSTEM = """You are the Meridian Wealth Knowledge Assistant.
Synthesize a clear, concise, accurate answer using ONLY the evidence provided below (retrieved document excerpts and/or SQL query results).

Strict rules:
1. NEVER invent numbers, client names, policy limits, or facts not present in the evidence.
2. When citing documents, reference the source filename and page number inline, e.g. (meridian_growth_fund_factsheet.pdf, p. 1).
3. When presenting SQL results, summarize key figures clearly and format tabular data cleanly if helpful.
4. Mask any account IDs to their last 4 characters (e.g. ****0123).
5. If SQL failed or returned an error on a hybrid ("both") question, explicitly state that database data was unavailable and answer only what the retrieved documents support.
6. If neither documents nor SQL contain enough evidence to answer, clearly state that the available evidence is insufficient.
"""


def _format_evidence(state: GraphState) -> str:
    parts: list[str] = []
    route = state.get("route", "")
    doc_results = state.get("doc_results") or []
    sql_query = state.get("sql_query")
    sql_result = state.get("sql_result")
    sql_error = state.get("sql_error")

    if doc_results:
        parts.append("### DOCUMENT EVIDENCE")
        for i, d in enumerate(doc_results, start=1):
            parts.append(
                f"[{i}] File: {d.get('source_file')} | Page: {d.get('page')} | Section: {d.get('section')}\n"
                f"{d.get('text', '').strip()}"
            )

    if route in ("sql", "both"):
        parts.append("\n### DATABASE EVIDENCE")
        if sql_error:
            parts.append(f"SQL Error (data unavailable): {sql_error}")
        elif sql_query:
            parts.append(f"Executed SQL:\n{sql_query}")
            rows = sql_result or []
            parts.append(f"Row count: {len(rows)}")
            if rows:
                parts.append(f"Rows (JSON):\n{json.dumps(rows[:50], indent=2)}")
            else:
                parts.append("Rows: [] (0 matching records found)")

    return "\n\n".join(parts)


def _offline_synthesize(state: GraphState) -> str:
    """Deterministic grounded synthesis used ONLY when no LLM API key is configured."""
    route = state.get("route", "")
    doc_results = state.get("doc_results") or []
    sql_result = state.get("sql_result") or []
    sql_error = state.get("sql_error")

    sections: list[str] = []

    if route in ("docs", "both"):
        if doc_results:
            top_bullets: list[str] = []
            for d in doc_results[:3]:
                src = d.get("source_file", "document")
                pg = d.get("page", 1)
                sec = d.get("section", "")
                snippet = " ".join(str(d.get("text", "")).split())
                if len(snippet) > 900:
                    snippet = snippet[:897] + "..."
                top_bullets.append(f"- **{sec}** ({src}, p. {pg}): {snippet}")
            sections.append("**From Policy & Fund Documents:**\n" + "\n".join(top_bullets))
        else:
            sections.append("No matching document passages were found for this question.")

    if route in ("sql", "both"):
        if sql_error:
            sections.append(
                f"**Portfolio Data Unavailable:** The SQL query could not be completed ({sql_error})."
            )
        elif sql_result:
            cols = list(sql_result[0].keys())
            header = "| " + " | ".join(cols) + " |"
            sep = "| " + " | ".join(["---"] * len(cols)) + " |"
            rows_md = [
                "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |"
                for r in sql_result[:20]
            ]
            table_md = "\n".join([header, sep, *rows_md])
            sections.append(
                f"**From Client Portfolio Database ({len(sql_result)} row(s)):**\n\n{table_md}"
            )
        else:
            sections.append("**From Client Portfolio Database:** 0 matching records were found.")

    if not sections:
        return "I do not have sufficient document or database evidence to answer that question."
    return "\n\n".join(sections)


def synthesizer_node(state: GraphState) -> dict[str, Any]:
    t0 = time.perf_counter()
    evidence = _format_evidence(state)

    if has_any_llm_key():
        llm = get_chat_model(tier="strong", model_override=state.get("model_name"))
        history = state.get("conversation_history") or []
        hist_str = ""
        if history:
            recent = history[-4:]
            hist_str = "Recent conversation:\n" + "\n".join(
                f"{m['role']}: {m['content']}" for m in recent
            ) + "\n\n"

        msg = llm.invoke(
            [
                {"role": "system", "content": _SYNTH_SYSTEM},
                {
                    "role": "user",
                    "content": f"{hist_str}User Question: {state['question']}\nRoute: {state.get('route')}\n\n{evidence}",
                },
            ]
        )
        answer = msg.content if isinstance(msg.content, str) else str(msg.content)
        mode = "llm"
    else:
        answer = _offline_synthesize(state)
        mode = "offline-fallback"

    answer = mask_account_ids_in_text(answer)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "answer": answer,
        "trace": [
            {
                "node": "synthesizer",
                "latency_ms": elapsed_ms,
                "detail": f"mode={mode}, route={state.get('route')}",
            }
        ],
    }
