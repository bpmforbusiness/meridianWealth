"""Synchronous MCP stdio client wrappers for Meridian Wealth SQL tools."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT_DIR = Path(__file__).resolve().parent.parent


def _extract_text_from_result(result: Any) -> str:
    if hasattr(result, "structuredContent") and result.structuredContent:
        if "result" in result.structuredContent:
            val = result.structuredContent["result"]
            return val if isinstance(val, str) else json.dumps(val)
        return json.dumps(result.structuredContent)
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text is not None:
            return text
    return ""


async def _call_mcp_tool_async(tool_name: str, arguments: dict[str, Any]) -> str:
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.sql_server"],
        cwd=str(ROOT_DIR),
    )
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        async with stdio_client(server_params, errlog=devnull) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                return _extract_text_from_result(result)


def _run_coro_sync(coro):
    """Run an async coroutine safely even if an event loop is already running (e.g. Streamlit)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def get_schema_mcp(relevant_to: str = "") -> str:
    return _run_coro_sync(_call_mcp_tool_async("get_schema", {"relevant_to": relevant_to}))


def sample_values_mcp(table: str, column: str) -> dict[str, Any]:
    raw = _run_coro_sync(_call_mcp_tool_async("sample_values", {"table": table, "column": column}))
    return json.loads(raw) if raw else {"ok": False, "error": "Empty MCP response"}


def run_query_mcp(
    sql: str,
    user_role: str = "compliance",
    user_advisor_id: str | None = None,
) -> dict[str, Any]:
    raw = _run_coro_sync(
        _call_mcp_tool_async(
            "run_query",
            {
                "sql": sql,
                "user_role": user_role,
                "user_advisor_id": user_advisor_id,
            },
        )
    )
    return json.loads(raw) if raw else {"ok": False, "error": "Empty MCP response", "rows": [], "row_count": 0}
