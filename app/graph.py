"""LangGraph supervisor/router workflow with parallel branches, SQLite checkpointer, and HITL."""

from __future__ import annotations

import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_chat_model, get_config, has_any_llm_key, invoke_structured  # noqa: E402
from app.models import AssistantResponse, Citation, RouteDecision, TraceStep  # noqa: E402
from app.rag.doc_agent import doc_agent_node  # noqa: E402
from app.sql.sql_agent import sql_agent_node  # noqa: E402
from app.state import GraphState  # noqa: E402
from app.synthesizer import synthesizer_node  # noqa: E402

_ROUTER_SYSTEM = """You are the query router for Meridian Wealth's knowledge assistant.
Classify the user's question into one of four routes:
- "docs": Policy rules, fund factsheets (expense ratio, holdings, yield, performance), market outlook, fee schedule, KYC/suitability policy, or product guides.
- "sql": Quantitative queries about Meridian's client database (clients, advisors, accounts, AUM, holdings, asset-class weights, transactions, fees paid).
- "both": Hybrid questions requiring BOTH policy/fund documents AND client portfolio SQL data (e.g., checking if clients breach a policy rule, or combining fund details with client holdings).
- "clarify": The question is too vague or underspecified to route safely.
"""

_DOC_KEYWORDS = (
    "expense ratio",
    "factsheet",
    "fact sheet",
    "market outlook",
    "fixed income outlook",
    "policy",
    "concentration policy",
    "fee schedule",
    "kyc",
    "suitability",
    "product guide",
    "roth ira",
    "traditional ira",
    "contribution limit",
    "rmd",
    "minimum distribution",
    "performance",
    "objective",
    "30-day sec yield",
    "duration",
)

_SQL_KEYWORDS = (
    "aum",
    "total aum",
    "clients",
    "my clients",
    "client",
    "accounts",
    "holdings",
    "transactions",
    "fees paid",
    "last quarter",
    "by region",
    "by advisor",
    "top 5",
    "top ",
    "how many",
    "which clients",
    "which of my",
    "over 60%",
    "equities",
    "equity",
    "aggressive",
    "moderate",
    "conservative",
)

_ACTION_RE = re.compile(
    r"^(?:please\s+)?(rebalance|send|update|execute|place\s+an?\s+order|transfer|sell\s+all|buy\s+\$|liquidate)\b",
    re.IGNORECASE,
)


def _rule_based_route(question: str) -> RouteDecision | None:
    q = (question or "").strip().lower()
    if len(q) < 4:
        return RouteDecision(route="clarify", reason="Question is too short to determine intent.")

    # Clear docs-only (check BEFORE hybrid so "household AUM advisory fee tiers" or "concentration policy limit" stay docs-only)
    if any(
        k in q
        for k in (
            "expense ratio",
            "30-day sec yield",
            "market outlook",
            "summarize our market",
            "product guide",
            "contribution limit",
            "suitability review",
            "kyc",
            "fee schedule",
            "advisory fee tiers",
            "concentration policy",
        )
    ) and not any(
        k in q
        for k in (
            "my clients",
            "which clients",
            "any conservative",
            "any moderate",
            "any aggressive",
            "are any ",
            "breach",
            "clients hold",
            "fees paid",
            "how many ",
            "top 5",
        )
    ):
        return RouteDecision(
            route="docs",
            reason="Fast-path: question asks about fund factsheets, outlook, or policy/guide documents.",
        )

    # Explicit hybrid checks
    has_policy_or_doc_ref = any(
        k in q
        for k in (
            "concentration policy",
            "policy",
            "breach",
            "in breach",
            "violat",
            "expense ratio",
            "factsheet",
            "suitability policy",
            "fee schedule",
            "market outlook",
            "product guide",
        )
    )
    has_client_data_ref = any(
        k in q
        for k in (
            "which clients",
            "any conservative clients",
            "any moderate clients",
            "any aggressive clients",
            "are any ",
            "my clients",
            "clients hold",
            "how many ",
            "fees paid",
            "portfolio",
        )
    )

    if "breach" in q or (has_policy_or_doc_ref and has_client_data_ref):
        return RouteDecision(
            route="both",
            reason="Fast-path: question combines policy/document rules with client portfolio data.",
        )

    # Clear SQL-only
    if any(
        k in q
        for k in (
            "total aum",
            "by region",
            "by advisor",
            "by risk profile",
            "which of my clients",
            "which clients",
            "fees paid",
            "top 5 clients",
            "how many accounts",
        )
    ) and not has_policy_or_doc_ref:
        return RouteDecision(
            route="sql",
            reason="Fast-path: question asks for quantitative client/account/transaction metrics.",
        )

    return None


def router_node(state: GraphState) -> dict[str, Any]:
    t0 = time.perf_counter()
    question = state["question"]

    decision = _rule_based_route(question)
    mode = "fast-path"

    if decision is None:
        if has_any_llm_key():
            mode = "llm"
            llm = get_chat_model(tier="router", model_override=state.get("model_name"))
            history = state.get("conversation_history") or []
            ctx = ""
            if history:
                ctx = "Prior turns:\n" + "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:]) + "\n\n"
            decision = invoke_structured(
                llm,
                RouteDecision,
                [
                    {"role": "system", "content": _ROUTER_SYSTEM},
                    {"role": "user", "content": f"{ctx}Question: {question}"},
                ],
            )
        else:
            # Offline heuristic fallback when no LLM key is set
            q = question.lower()
            doc_hit = any(k in q for k in _DOC_KEYWORDS)
            sql_hit = any(k in q for k in _SQL_KEYWORDS)
            if doc_hit and sql_hit:
                decision = RouteDecision(route="both", reason="Offline heuristic: matched both doc and SQL terms.")
            elif doc_hit:
                decision = RouteDecision(route="docs", reason="Offline heuristic: matched document terms.")
            elif sql_hit:
                decision = RouteDecision(route="sql", reason="Offline heuristic: matched SQL portfolio terms.")
            else:
                decision = RouteDecision(
                    route="clarify",
                    reason="Offline heuristic: question is ambiguous without specific document or client data terms.",
                )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "route": decision.route,
        "route_reason": decision.reason,
        "doc_results": [],
        "citations": [],
        "sql_query": None,
        "sql_result": [],
        "sql_error": None,
        "retries": 0,
        "trace": [
            {
                "node": "router",
                "latency_ms": elapsed_ms,
                "detail": f"route={decision.route} ({mode}): {decision.reason}",
            }
        ],
    }


def hitl_gate_node(state: GraphState) -> dict[str, Any]:
    """Stretch HITL guardrail: interrupt when user requests a mutating or external action."""
    t0 = time.perf_counter()
    question = state["question"].strip()
    m = _ACTION_RE.search(question)
    if not m:
        return {}

    verb = m.group(1).lower()
    proposal = {
        "action_type": verb,
        "summary": f"Proposed action detected: '{verb}' — \"{question}\"",
        "details": {
            "user_role": state.get("user_role"),
            "user_advisor_id": state.get("user_advisor_id"),
            "note": "Meridian Knowledge Assistant is read-only; approval logs a simulated action recommendation.",
        },
    }
    approved = interrupt(proposal)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    if not approved:
        return {
            "action_approved": False,
            "pending_action": proposal,
            "answer": "Action cancelled: the proposed action was rejected by the user.",
            "trace": [
                {
                    "node": "hitl_gate",
                    "latency_ms": elapsed_ms,
                    "detail": f"Action '{verb}' rejected by user.",
                }
            ],
        }

    return {
        "action_approved": True,
        "pending_action": proposal,
        "trace": [
            {
                "node": "hitl_gate",
                "latency_ms": elapsed_ms,
                "detail": f"Action '{verb}' approved by user.",
            }
        ],
    }


def clarify_node(state: GraphState) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = state["question"]
    answer = (
        f"Could you clarify what you'd like to look up regarding \"{q}\"? "
        "For example, are you asking about a Meridian fund/policy document (such as fund fees, market outlook, or concentration limits) "
        "or about client portfolio data (such as AUM, asset allocation, or fee transactions)?"
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "answer": answer,
        "trace": [
            {
                "node": "clarify",
                "latency_ms": elapsed_ms,
                "detail": "Requested clarification from user.",
            }
        ],
    }


def _route_after_hitl(state: GraphState) -> str:
    if state.get("action_approved") is False:
        return END
    return "router"


def _route_from_router(state: GraphState) -> list[str] | str:
    route = state.get("route", "clarify")
    if route == "docs":
        return ["doc_agent"]
    if route == "sql":
        return ["sql_agent"]
    if route == "both":
        return ["doc_agent", "sql_agent"]
    return ["clarify"]


def build_graph(checkpointer=None):
    builder = StateGraph(GraphState)

    builder.add_node("hitl_gate", hitl_gate_node)
    builder.add_node("router", router_node)
    builder.add_node("doc_agent", doc_agent_node)
    builder.add_node("sql_agent", sql_agent_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("clarify", clarify_node)

    builder.add_edge(START, "hitl_gate")
    builder.add_conditional_edges("hitl_gate", _route_after_hitl, {"router": "router", END: END})
    builder.add_conditional_edges(
        "router",
        _route_from_router,
        {
            "doc_agent": "doc_agent",
            "sql_agent": "sql_agent",
            "clarify": "clarify",
        },
    )
    builder.add_edge("doc_agent", "synthesizer")
    builder.add_edge("sql_agent", "synthesizer")
    builder.add_edge("synthesizer", END)
    builder.add_edge("clarify", END)

    return builder.compile(checkpointer=checkpointer)


def _get_sqlite_checkpointer() -> SqliteSaver:
    cfg = get_config()
    ckpt_path = cfg.paths.resolve(cfg.paths.checkpoint_db)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(ckpt_path), check_same_thread=False)
    return SqliteSaver(conn)


_GRAPH_INSTANCE = None
_CHECKPOINTER = None


def get_app_graph():
    global _GRAPH_INSTANCE, _CHECKPOINTER
    if _GRAPH_INSTANCE is None:
        _CHECKPOINTER = _get_sqlite_checkpointer()
        _GRAPH_INSTANCE = build_graph(checkpointer=_CHECKPOINTER)
    return _GRAPH_INSTANCE


def run_assistant(
    question: str,
    user_role: str = "compliance",
    user_advisor_id: str | None = None,
    thread_id: str = "default",
    model_name: str | None = None,
    conversation_history: list[dict[str, str]] | None = None,
    resume_decision: bool | None = None,
) -> AssistantResponse:
    graph = get_app_graph()
    config = {"configurable": {"thread_id": thread_id}}

    if resume_decision is not None:
        result = graph.invoke(Command(resume=resume_decision), config=config)
    else:
        payload: GraphState = {
            "question": question,
            "user_role": user_role,
            "user_advisor_id": user_advisor_id,
            "model_name": model_name,
            "conversation_history": conversation_history or [],
            "action_approved": None,
            "pending_action": None,
            "trace": [{"__reset__": True}],
        }
        result = graph.invoke(payload, config=config)

    # Check if graph paused at an interrupt()
    snapshot = graph.get_state(config)
    if snapshot and snapshot.next:
        interrupt_val = None
        for task in snapshot.tasks:
            if getattr(task, "interrupts", None):
                interrupt_val = task.interrupts[0].value
                break
        if interrupt_val:
            from app.models import ActionProposal

            return AssistantResponse(
                answer=interrupt_val.get("summary", "Action requires approval."),
                route="hitl_interrupt",
                route_reason="Human-in-the-loop approval required for action request.",
                interrupted=True,
                pending_action=ActionProposal(**interrupt_val),
                trace=[TraceStep(**t) for t in result.get("trace", [])],
            )

    citations = [Citation(**c) for c in result.get("citations", [])]
    trace = [TraceStep(**t) for t in result.get("trace", [])]

    return AssistantResponse(
        answer=result.get("answer", ""),
        route=result.get("route", "clarify"),
        route_reason=result.get("route_reason", ""),
        citations=citations,
        sql_query=result.get("sql_query"),
        sql_result=result.get("sql_result") or [],
        sql_error=result.get("sql_error"),
        trace=trace,
    )


def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or "Are any Conservative clients in breach of the concentration policy?"
    resp = run_assistant(question=question, user_role="compliance", thread_id="cli-test")
    print(f"Route: {resp.route} ({resp.route_reason})")
    print(f"\nAnswer:\n{resp.answer}\n")
    if resp.sql_query:
        print(f"SQL:\n{resp.sql_query}\n")
    if resp.citations:
        print("Citations:")
        for c in resp.citations:
            print(f"  - {c.source_file} p.{c.page} ({c.section}) [score={c.score}]")
    print("\nTrace:")
    for t in resp.trace:
        print(f"  - {t.node}: {t.latency_ms} ms | {t.detail}")


if __name__ == "__main__":
    main()
