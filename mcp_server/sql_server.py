"""MCP server exposing Meridian Wealth SQL tools over stdio transport."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.sql.tools import get_schema as _get_schema  # noqa: E402
from app.sql.tools import run_query as _run_query  # noqa: E402
from app.sql.tools import sample_values as _sample_values  # noqa: E402

try:
    from mcp.server.mcpserver import MCPServer as _ServerClass
except ImportError:
    from mcp.server.fastmcp import FastMCP as _ServerClass  # type: ignore[no-redef]

mcp = _ServerClass("meridian-sql")


@mcp.tool()
def get_schema(relevant_to: str = "") -> str:
    """Retrieve relevant tables, columns, joins, metrics, and examples from semantic_layer.yaml."""
    return _get_schema(relevant_to=relevant_to)


@mcp.tool()
def sample_values(table: str, column: str) -> str:
    """Return distinct sample values for an approved table column as JSON."""
    res: dict[str, Any] = _sample_values(table=table, column=column)
    return json.dumps(res)


@mcp.tool()
def run_query(
    sql: str,
    user_role: str = "compliance",
    user_advisor_id: str | None = None,
) -> str:
    """Validate, apply advisor row-level access control, execute read-only SQLite query, and mask account IDs."""
    res: dict[str, Any] = _run_query(
        sql=sql,
        user_role=user_role,
        user_advisor_id=user_advisor_id,
    )
    return json.dumps(res)


if __name__ == "__main__":
    mcp.run(transport="stdio")
