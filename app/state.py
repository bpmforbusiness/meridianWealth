"""LangGraph state definition for Meridian Wealth Knowledge Assistant."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _merge_lists(left: list[Any] | None, right: list[Any] | None) -> list[Any]:
    if right and isinstance(right[0], dict) and right[0].get("__reset__"):
        return list(right[1:])
    return (left or []) + (right or [])


class GraphState(TypedDict, total=False):
    question: str
    user_role: str
    user_advisor_id: str | None
    model_name: str | None
    conversation_history: list[dict[str, str]]

    route: str
    route_reason: str

    doc_results: list[dict[str, Any]]
    sql_query: str | None
    sql_result: list[dict[str, Any]]
    sql_error: str | None
    retries: int

    answer: str
    citations: list[dict[str, Any]]
    trace: Annotated[list[dict[str, Any]], _merge_lists]

    action_approved: bool | None
    pending_action: dict[str, Any] | None
