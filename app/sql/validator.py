"""SQLite query validator using sqlglot and semantic_layer.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import sqlglot
import yaml
from sqlglot import exp

from app.config import get_config


class SQLValidationError(ValueError):
    """Raised when generated SQL violates safety, schema, or join rules."""


@dataclass
class ValidatedSQL:
    sql: str
    tables_used: list[str]
    limit_applied: int


_FORBIDDEN_EXPRESSIONS = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.TruncateTable,
    exp.Command,
    exp.Attach,
    exp.Detach,
    exp.Pragma,
)

# Check optional expressions that may vary across sqlglot versions
for _attr in ("Replace", "Merge", "Grant", "Revoke"):
    _cls = getattr(exp, _attr, None)
    if _cls is not None:
        _FORBIDDEN_EXPRESSIONS = _FORBIDDEN_EXPRESSIONS + (_cls,)


@lru_cache(maxsize=1)
def load_semantic_layer(path: Path | None = None) -> dict[str, Any]:
    cfg = get_config()
    sl_path = path or cfg.paths.resolve(cfg.paths.semantic_layer)
    with open(sl_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _allowed_tables_and_joins(semantic_layer: dict[str, Any]) -> tuple[set[str], set[tuple[str, str, str, str]]]:
    tables = {t.lower() for t in semantic_layer.get("tables", {}).keys()}
    joins: set[tuple[str, str, str, str]] = set()
    for j in semantic_layer.get("joins", []):
        lt = j["left_table"].lower()
        rt = j["right_table"].lower()
        lk = j["left_key"].lower()
        rk = j["right_key"].lower()
        joins.add((lt, lk, rt, rk))
        joins.add((rt, rk, lt, lk))
    return tables, joins


def _extract_scope_aliases(select_expr: exp.Select) -> dict[str, str]:
    """Map table alias (or table name) -> canonical table name inside a SELECT."""
    alias_map: dict[str, str] = {}
    from_clause = select_expr.args.get("from_") or select_expr.args.get("from")
    if from_clause and isinstance(from_clause.this, exp.Table):
        tname = from_clause.this.name.lower()
        alias = (from_clause.this.alias or tname).lower()
        alias_map[alias] = tname
        alias_map[tname] = tname

    for join in select_expr.args.get("joins") or []:
        if isinstance(join.this, exp.Table):
            tname = join.this.name.lower()
            alias = (join.this.alias or tname).lower()
            alias_map[alias] = tname
            alias_map[tname] = tname
    return alias_map


def _validate_joins_in_select(
    select_expr: exp.Select,
    allowed_tables: set[str],
    allowed_joins: set[tuple[str, str, str, str]],
    cte_names: set[str],
) -> None:
    joins = select_expr.args.get("joins") or []
    if not joins:
        return

    alias_map = _extract_scope_aliases(select_expr)

    for join in joins:
        # Cross joins or joins without ON/USING are disallowed between base tables
        if isinstance(join.this, exp.Table):
            right_tbl = join.this.name.lower()
            if right_tbl in cte_names:
                continue
            if right_tbl not in allowed_tables:
                raise SQLValidationError(f"Disallowed table in JOIN: {right_tbl}")
        else:
            # Subquery join: subqueries themselves are validated separately
            continue

        on_clause = join.args.get("on")
        using_clause = join.args.get("using")
        if on_clause is None and not using_clause:
            raise SQLValidationError(
                f"JOIN to '{right_tbl}' must specify an explicit ON condition matching semantic_layer.yaml."
            )

        if on_clause is not None:
            eq_pairs = list(on_clause.find_all(exp.EQ))
            matched = False
            for eq in eq_pairs:
                left_col, right_col = eq.left, eq.right
                if not (isinstance(left_col, exp.Column) and isinstance(right_col, exp.Column)):
                    continue
                lt_alias = (left_col.table or "").lower()
                rt_alias = (right_col.table or "").lower()
                lk = left_col.name.lower()
                rk = right_col.name.lower()

                lt_name = alias_map.get(lt_alias)
                rt_name = alias_map.get(rt_alias)

                # If joining a CTE to a base table or CTE, allow valid key join
                if (lt_name in cte_names or rt_name in cte_names) and lk == rk:
                    matched = True
                    break

                if lt_name and rt_name and (lt_name, lk, rt_name, rk) in allowed_joins:
                    matched = True
                    break

            if not matched:
                raise SQLValidationError(
                    f"JOIN on '{right_tbl}' does not match any allowed join path in semantic_layer.yaml. "
                    f"Allowed paths: advisors<->clients (advisor_id), clients<->accounts (client_id), "
                    f"accounts<->holdings (account_id), accounts<->transactions (account_id)."
                )


def validate_sql(sql: str, max_rows: int | None = None) -> ValidatedSQL:
    """Validate read-only SQLite SELECT query against semantic layer rules and enforce LIMIT."""
    cfg = get_config()
    limit_cap = max_rows or cfg.sql.max_rows

    cleaned = (sql or "").strip()
    if not cleaned:
        raise SQLValidationError("SQL query is empty.")

    try:
        statements = sqlglot.parse(cleaned, read="sqlite")
    except Exception as exc:
        raise SQLValidationError(f"SQL syntax error: {exc}") from exc

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise SQLValidationError("Exactly one SQL statement is allowed.")

    parsed = statements[0]
    if not isinstance(parsed, exp.Select):
        raise SQLValidationError(
            f"Only SELECT queries are permitted; got {type(parsed).__name__}."
        )

    for forbidden in _FORBIDDEN_EXPRESSIONS:
        if parsed.find(forbidden) is not None:
            raise SQLValidationError(
                f"Disallowed SQL operation detected: {forbidden.__name__}."
            )

    semantic_layer = load_semantic_layer()
    allowed_tables, allowed_joins = _allowed_tables_and_joins(semantic_layer)

    cte_names: set[str] = set()
    for cte in parsed.find_all(exp.CTE):
        if cte.alias_or_name:
            cte_names.add(cte.alias_or_name.lower())

    tables_used: list[str] = []
    for tbl in parsed.find_all(exp.Table):
        tname = tbl.name.lower()
        if tname in cte_names:
            continue
        if tname.startswith("sqlite_") or tname not in allowed_tables:
            raise SQLValidationError(
                f"Table '{tbl.name}' is not in the approved semantic layer ({sorted(allowed_tables)})."
            )
        if tname not in tables_used:
            tables_used.append(tname)

    if not tables_used:
        raise SQLValidationError("Query must reference at least one semantic-layer table.")

    for select_expr in parsed.find_all(exp.Select):
        _validate_joins_in_select(select_expr, allowed_tables, allowed_joins, cte_names)

    # Enforce LIMIT <= max_rows on outer SELECT
    limit_node = parsed.args.get("limit")
    applied_limit = limit_cap
    if limit_node is not None and isinstance(limit_node.expression, exp.Literal):
        try:
            requested = int(limit_node.expression.this)
            applied_limit = min(max(1, requested), limit_cap)
        except ValueError:
            applied_limit = limit_cap
    parsed.set("limit", exp.Limit(expression=exp.Literal.number(applied_limit)))

    normalized_sql = parsed.sql(dialect="sqlite")
    return ValidatedSQL(
        sql=normalized_sql,
        tables_used=sorted(tables_used),
        limit_applied=applied_limit,
    )
