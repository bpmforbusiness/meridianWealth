"""SQL tools: get_schema, sample_values, and run_query (with validation + RBAC)."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from app.access import AccessDeniedError, apply_role_filter, mask_sql_rows
from app.config import get_config
from app.sql.validator import SQLValidationError, load_semantic_layer, validate_sql


def _open_readonly_conn() -> sqlite3.Connection:
    cfg = get_config()
    db_path = cfg.paths.resolve(cfg.paths.db_path)
    if not db_path.exists():
        raise FileNotFoundError(
            f"SQLite database not found at {db_path}. Run `python scripts/generate_data.py` first."
        )
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_schema(relevant_to: str = "") -> str:
    """Retrieve relevant tables, columns, joins, metrics, and SQL examples from semantic_layer.yaml."""
    sl = load_semantic_layer()
    tables = sl.get("tables", {})
    joins = sl.get("joins", [])
    metrics = sl.get("metrics", {})
    examples = sl.get("examples", [])

    tokens = set(re.findall(r"[a-z0-9_]+", (relevant_to or "").lower()))

    # Score tables; always include all 5 tables if relevant_to is empty or broad,
    # or include top matching tables + bridge tables needed for joins.
    scored_tables: list[tuple[int, str]] = []
    for tname, tdef in tables.items():
        haystack = (
            f"{tname} {tdef.get('description', '')} "
            + " ".join(
                f"{col} {cdef.get('description', '')} {' '.join(cdef.get('allowed_values', []))}"
                for col, cdef in tdef.get("columns", {}).items()
            )
        ).lower()
        score = sum(1 for tok in tokens if tok in haystack)
        scored_tables.append((score, tname))

    scored_tables.sort(reverse=True)
    if not tokens or scored_tables[0][0] == 0:
        selected = list(tables.keys())
    else:
        # Include all tables with score > 0 plus bridge tables (clients, accounts) for safe joining
        selected = [t for sc, t in scored_tables if sc > 0]
        for bridge in ("clients", "accounts"):
            if bridge not in selected:
                selected.append(bridge)
        # Preserve canonical order
        selected = [t for t in tables.keys() if t in selected]

    lines: list[str] = ["### TABLES & COLUMNS (SQLite)"]
    for tname in selected:
        tdef = tables[tname]
        lines.append(f"\nTable `{tname}`: {tdef.get('description', '').strip()}")
        for cname, cdef in tdef.get("columns", {}).items():
            extras = [cdef.get("type", "TEXT")]
            if cdef.get("primary_key"):
                extras.append("PK")
            if cdef.get("foreign_key"):
                extras.append(f"FK->{cdef['foreign_key']}")
            if cdef.get("allowed_values"):
                extras.append(f"values={cdef['allowed_values']}")
            lines.append(f"  - {cname} ({', '.join(extras)}): {cdef.get('description', '').strip()}")

    lines.append("\n### ALLOWED JOIN PATHS")
    for j in joins:
        lines.append(f"  - {j['left_table']}.{j['left_key']} = {j['right_table']}.{j['right_key']}")

    lines.append("\n### METRICS")
    for mname, mdef in metrics.items():
        lines.append(f"  - {mname}: {mdef.get('description', '').strip()} -> {mdef.get('sql', '').strip()}")

    # Select top 4 most relevant examples
    scored_ex: list[tuple[int, dict[str, Any]]] = []
    for ex in examples:
        ex_tokens = set(re.findall(r"[a-z0-9_]+", ex.get("question", "").lower()))
        overlap = len(tokens & ex_tokens) if tokens else 1
        scored_ex.append((overlap, ex))
    scored_ex.sort(key=lambda x: x[0], reverse=True)

    lines.append("\n### EXAMPLE QUERIES")
    for _, ex in scored_ex[:4]:
        lines.append(f"Q: {ex['question']}\nSQL:\n{ex['sql'].strip()}")

    return "\n".join(lines)


def sample_values(table: str, column: str) -> dict[str, Any]:
    """Return distinct sample values for a table column (validated against semantic_layer.yaml)."""
    sl = load_semantic_layer()
    tables = sl.get("tables", {})
    tbl_key = next((t for t in tables if t.lower() == table.strip().lower()), None)
    if not tbl_key:
        return {"ok": False, "error": f"Unknown table '{table}'."}

    cols = tables[tbl_key].get("columns", {})
    col_key = next((c for c in cols if c.lower() == column.strip().lower()), None)
    if not col_key:
        return {"ok": False, "error": f"Unknown column '{column}' on table '{tbl_key}'."}

    conn = _open_readonly_conn()
    try:
        rows = conn.execute(
            f'SELECT DISTINCT "{col_key}" FROM "{tbl_key}" WHERE "{col_key}" IS NOT NULL ORDER BY 1 LIMIT 25'
        ).fetchall()
        vals = [r[0] for r in rows]
        if col_key.lower() == "account_id":
            vals = [f"****{str(v)[-4:]}" for v in vals]
        return {"ok": True, "table": tbl_key, "column": col_key, "values": vals}
    finally:
        conn.close()


def run_query(
    sql: str,
    user_role: str = "compliance",
    user_advisor_id: str | None = None,
) -> dict[str, Any]:
    """Validate SQL, enforce advisor row-level security, execute read-only, and mask account IDs."""
    try:
        validated = validate_sql(sql)
        scoped_sql = apply_role_filter(
            validated.sql,
            user_role=user_role,
            user_advisor_id=user_advisor_id,
        )
    except (SQLValidationError, AccessDeniedError) as exc:
        return {
            "ok": False,
            "sql": sql,
            "error": str(exc),
            "rows": [],
            "row_count": 0,
        }

    conn = _open_readonly_conn()
    try:
        cur = conn.execute(scoped_sql)
        raw_rows = [dict(r) for r in cur.fetchall()]
        masked_rows = mask_sql_rows(raw_rows)
        return {
            "ok": True,
            "sql": validated.sql,
            "scoped_sql": scoped_sql,
            "rows": masked_rows,
            "row_count": len(masked_rows),
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "sql": validated.sql,
            "error": f"SQLite execution error: {exc}",
            "rows": [],
            "row_count": 0,
        }
    finally:
        conn.close()
