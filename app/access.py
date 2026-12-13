"""Role-based access control and PII/account ID masking."""

from __future__ import annotations

import re
from typing import Any

import sqlglot
from sqlglot import exp

PROTECTED_TABLES = {"advisors", "clients", "accounts", "holdings", "transactions"}


class AccessDeniedError(ValueError):
    """Raised when access policy cannot be satisfied."""


def _scoped_subquery_sql(table_name: str, advisor_id: str) -> str:
    safe_id = advisor_id.replace("'", "''")
    if table_name == "advisors":
        return f"(SELECT * FROM advisors WHERE advisor_id = '{safe_id}')"
    if table_name == "clients":
        return f"(SELECT * FROM clients WHERE advisor_id = '{safe_id}')"
    if table_name == "accounts":
        return (
            f"(SELECT a.* FROM accounts a "
            f"JOIN clients c ON a.client_id = c.client_id "
            f"WHERE c.advisor_id = '{safe_id}')"
        )
    if table_name == "holdings":
        return (
            f"(SELECT h.* FROM holdings h "
            f"JOIN accounts a ON h.account_id = a.account_id "
            f"JOIN clients c ON a.client_id = c.client_id "
            f"WHERE c.advisor_id = '{safe_id}')"
        )
    if table_name == "transactions":
        return (
            f"(SELECT t.* FROM transactions t "
            f"JOIN accounts a ON t.account_id = a.account_id "
            f"JOIN clients c ON a.client_id = c.client_id "
            f"WHERE c.advisor_id = '{safe_id}')"
        )
    raise AccessDeniedError(f"Unknown protected table: {table_name}")


def apply_role_filter(
    sql: str,
    user_role: str,
    user_advisor_id: str | None = None,
) -> str:
    """
    Enforce row-level access control in code via SQL AST rewriting.

    - compliance: sees all clients (returns SQL unchanged).
    - advisor: every reference to clients/accounts/holdings/transactions/advisors
      is scoped to `advisor_id = user_advisor_id`.
    """
    role = (user_role or "").strip().lower()
    if role == "compliance":
        return sql

    if role != "advisor":
        raise AccessDeniedError(f"Unsupported user role: {user_role!r}")

    if not user_advisor_id or not user_advisor_id.strip():
        raise AccessDeniedError("Advisor role requires a valid user_advisor_id.")

    advisor_id = user_advisor_id.strip()
    parsed = sqlglot.parse_one(sql, read="sqlite")

    # Collect CTE names so we don't rewrite references to CTEs
    cte_names: set[str] = set()
    for cte in parsed.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            cte_names.add(alias.lower())

    def _rewrite_table(node: exp.Expression) -> exp.Expression:
        if not isinstance(node, exp.Table):
            return node
        tbl_name = node.name.lower()
        if tbl_name in cte_names or tbl_name not in PROTECTED_TABLES:
            return node

        alias_name = node.alias or node.name
        sub_sql = _scoped_subquery_sql(tbl_name, advisor_id)
        sub_expr = sqlglot.parse_one(sub_sql, read="sqlite")
        # parse_one returns a Paren or Subquery depending on sqlglot version
        if isinstance(sub_expr, exp.Paren):
            subquery = exp.Subquery(this=sub_expr.this, alias=exp.to_identifier(alias_name))
        elif isinstance(sub_expr, exp.Subquery):
            subquery = sub_expr
            subquery.set("alias", exp.TableAlias(this=exp.to_identifier(alias_name)))
        else:
            subquery = exp.Subquery(this=sub_expr, alias=exp.TableAlias(this=exp.to_identifier(alias_name)))
        return subquery

    rewritten = parsed.transform(_rewrite_table)
    return rewritten.sql(dialect="sqlite")


_ACCT_ID_RE = re.compile(r"\b(ACC[-_]?)(\d{2,})(\d{4})\b", re.IGNORECASE)


def mask_account_id(value: str) -> str:
    """Mask an account ID to its last 4 characters."""
    s = str(value).strip()
    if len(s) <= 4:
        return s
    return "****" + s[-4:]


def mask_account_ids_in_text(text: str) -> str:
    """Mask occurrences of account IDs (e.g. ACC-000123 -> ****0123) in text."""
    return _ACCT_ID_RE.sub(lambda m: "****" + m.group(3), text)


def mask_sql_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mask any `account_id` column or account-ID-like values in SQL output rows."""
    masked: list[dict[str, Any]] = []
    for row in rows:
        new_row: dict[str, Any] = {}
        for k, v in row.items():
            if k.lower() == "account_id" and v is not None:
                new_row[k] = mask_account_id(str(v))
            elif isinstance(v, str):
                new_row[k] = mask_account_ids_in_text(v)
            else:
                new_row[k] = v
        masked.append(new_row)
    return masked
