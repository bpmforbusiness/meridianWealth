"""SQL Agent: schema retrieval, value linking, LLM SQL generation, validation, and bounded retry."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_chat_model, get_config, has_any_llm_key, invoke_structured  # noqa: E402
from app.models import SQLGeneration  # noqa: E402
from app.sql import tools as local_sql_tools  # noqa: E402
from app.state import GraphState  # noqa: E402

_SYSTEM_PROMPT = """You are a senior analytics engineer writing read-only SQLite SELECT queries for Meridian Wealth.

Rules you MUST follow:
1. Output ONLY a single valid SQLite SELECT statement (no INSERT/UPDATE/DELETE/DDL/PRAGMA).
2. Use ONLY tables, columns, and join paths provided in the semantic layer below.
3. Never invent join shortcuts (e.g., holdings MUST join via accounts to reach clients).
4. Whenever querying `holdings` for current portfolio values, AUM, or asset class percentages, ALWAYS filter to the latest valuation snapshot:
   `h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)`
5. Do NOT add manual `advisor_id` filters unless the user explicitly names a specific advisor; row-level advisor access control is enforced automatically in code.
6. Match exact categorical spellings from the semantic layer / sampled values (e.g. 'Conservative', 'Moderate', 'Aggressive', 'Equity', 'Fixed Income', 'Alternatives', 'Cash', 'Fee').
7. Include a `LIMIT` clause (<= 200).
"""


def _collect_value_hints(question: str, call_sample_values) -> str:
    """Inspect likely categorical columns via sample_values for value linking."""
    q_low = question.lower()
    probes: list[tuple[str, str]] = []
    if any(w in q_low for w in ("conservative", "moderate", "aggressive", "risk", "breach")):
        probes.append(("clients", "risk_profile"))
    if any(w in q_low for w in ("equity", "equities", "fixed income", "bond", "alternatives", "cash", "asset", "concentration", "breach")):
        probes.append(("holdings", "asset_class"))
    if any(w in q_low for w in ("region", "northeast", "west", "midwest", "south", "atlantic")):
        probes.append(("clients", "region"))
    if any(w in q_low for w in ("fee", "fees", "dividend", "buy", "sell", "deposit", "withdrawal", "transaction")):
        probes.append(("transactions", "txn_type"))
    if any(w in q_low for w in ("ira", "roth", "trust", "brokerage", "account")):
        probes.append(("accounts", "account_type"))

    if not probes:
        return ""

    hints: list[str] = ["### SAMPLED COLUMN VALUES"]
    for tbl, col in probes:
        res = call_sample_values(tbl, col)
        if res.get("ok"):
            hints.append(f"  - {tbl}.{col}: {res['values']}")
    return "\n".join(hints)


def _offline_fallback_sql(question: str) -> SQLGeneration:
    """Deterministic fallback ONLY used when no OPENAI_API_KEY or ANTHROPIC_API_KEY is configured."""
    q = question.lower()

    if "breach" in q or ("conservative" in q and ("concentration" in q or "policy" in q or "40%" in q or "60%" in q)):
        return SQLGeneration(
            sql="""
WITH client_totals AS (
  SELECT c.client_id, c.name, c.risk_profile, SUM(h.market_value) AS total_aum
  FROM clients c
  JOIN accounts a ON a.client_id = c.client_id
  JOIN holdings h ON h.account_id = a.account_id
  WHERE c.risk_profile = 'Conservative'
    AND h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)
  GROUP BY c.client_id, c.name, c.risk_profile
),
client_classes AS (
  SELECT c.client_id, h.asset_class, SUM(h.market_value) AS class_value
  FROM clients c
  JOIN accounts a ON a.client_id = c.client_id
  JOIN holdings h ON h.account_id = a.account_id
  WHERE c.risk_profile = 'Conservative'
    AND h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)
  GROUP BY c.client_id, h.asset_class
)
SELECT ct.client_id,
       ct.name,
       ct.risk_profile,
       cc.asset_class,
       ROUND(100.0 * cc.class_value / ct.total_aum, 2) AS asset_class_pct,
       ROUND(ct.total_aum, 2) AS total_aum
FROM client_totals ct
JOIN client_classes cc ON cc.client_id = ct.client_id
WHERE (cc.asset_class = 'Equity' AND (100.0 * cc.class_value / ct.total_aum) > 40.0)
   OR (100.0 * cc.class_value / ct.total_aum) > 60.0
ORDER BY asset_class_pct DESC
LIMIT 200
""".strip(),
            explanation="Offline fallback SQL for Conservative concentration policy breach check.",
        )

    if ("60%" in q or "over 60" in q) and ("equit" in q):
        return SQLGeneration(
            sql="""
SELECT c.client_id,
       c.name,
       c.risk_profile,
       ROUND(SUM(h.market_value), 2) AS total_aum,
       ROUND(100.0 * SUM(CASE WHEN h.asset_class = 'Equity' THEN h.market_value ELSE 0 END) / SUM(h.market_value), 2) AS equity_pct
FROM clients c
JOIN accounts a ON a.client_id = c.client_id
JOIN holdings h ON h.account_id = a.account_id
WHERE h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)
GROUP BY c.client_id, c.name, c.risk_profile
HAVING equity_pct > 60.0
ORDER BY equity_pct DESC
LIMIT 200
""".strip(),
            explanation="Offline fallback SQL for clients with >60% Equity.",
        )

    if "aggressive" in q and "region" in q and "aum" in q:
        return SQLGeneration(
            sql="""
SELECT c.region,
       COUNT(DISTINCT c.client_id) AS client_count,
       ROUND(SUM(h.market_value), 2) AS total_aum
FROM clients c
JOIN accounts a ON a.client_id = c.client_id
JOIN holdings h ON h.account_id = a.account_id
WHERE c.risk_profile = 'Aggressive'
  AND h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)
GROUP BY c.region
ORDER BY total_aum DESC
LIMIT 200
""".strip(),
            explanation="Offline fallback SQL for Aggressive client AUM by region.",
        )

    if "fee" in q and ("top" in q or "5" in q) and ("quarter" in q or "last" in q):
        return SQLGeneration(
            sql="""
SELECT c.client_id,
       c.name,
       c.region,
       ROUND(SUM(t.amount), 2) AS total_fees_paid
FROM clients c
JOIN accounts a ON a.client_id = c.client_id
JOIN transactions t ON t.account_id = a.account_id
WHERE t.txn_type = 'Fee'
  AND t.txn_date >= date('now', 'start of month', '-' || (((CAST(strftime('%m', 'now') AS INTEGER) - 1) % 3) + 3) || ' months')
  AND t.txn_date < date('now', 'start of month', '-' || ((CAST(strftime('%m', 'now') AS INTEGER) - 1) % 3) || ' months')
GROUP BY c.client_id, c.name, c.region
ORDER BY total_fees_paid DESC
LIMIT 5
""".strip(),
            explanation="Offline fallback SQL for top 5 clients by fees paid last quarter.",
        )

    if "advisor" in q and "aum" in q:
        return SQLGeneration(
            sql="""
SELECT adv.advisor_id,
       adv.name AS advisor_name,
       adv.region,
       COUNT(DISTINCT c.client_id) AS client_count,
       ROUND(SUM(h.market_value), 2) AS total_aum
FROM advisors adv
JOIN clients c ON c.advisor_id = adv.advisor_id
JOIN accounts a ON a.client_id = c.client_id
JOIN holdings h ON h.account_id = a.account_id
WHERE h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)
GROUP BY adv.advisor_id, adv.name, adv.region
ORDER BY total_aum DESC
LIMIT 200
""".strip(),
            explanation="Offline fallback SQL for AUM by advisor.",
        )

    if "account" in q and ("type" in q or "how many" in q or "count" in q):
        return SQLGeneration(
            sql="""
SELECT a.account_type, COUNT(*) AS account_count
FROM accounts a
GROUP BY a.account_type
ORDER BY account_count DESC
LIMIT 200
""".strip(),
            explanation="Offline fallback SQL for account counts by type.",
        )

    if "mgfdx" in q or "growth fund" in q:
        return SQLGeneration(
            sql="""
SELECT c.client_id,
       c.name,
       a.account_id,
       ROUND(SUM(h.market_value), 2) AS mgfdx_value
FROM clients c
JOIN accounts a ON a.client_id = c.client_id
JOIN holdings h ON h.account_id = a.account_id
WHERE h.ticker = 'MGFDX'
  AND h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)
GROUP BY c.client_id, c.name, a.account_id
ORDER BY mgfdx_value DESC
LIMIT 200
""".strip(),
            explanation="Offline fallback SQL for MGFDX holdings.",
        )

    if "risk" in q and ("count" in q or "distribution" in q or "how many" in q or "breakdown" in q):
        return SQLGeneration(
            sql="""
SELECT c.risk_profile,
       COUNT(DISTINCT c.client_id) AS client_count,
       ROUND(SUM(h.market_value), 2) AS total_aum
FROM clients c
JOIN accounts a ON a.client_id = c.client_id
JOIN holdings h ON h.account_id = a.account_id
WHERE h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)
GROUP BY c.risk_profile
ORDER BY total_aum DESC
LIMIT 200
""".strip(),
            explanation="Offline fallback SQL for client breakdown by risk profile.",
        )

    return SQLGeneration(
        sql="""
SELECT c.client_id,
       c.name,
       c.risk_profile,
       c.region,
       ROUND(SUM(h.market_value), 2) AS total_aum
FROM clients c
JOIN accounts a ON a.client_id = c.client_id
JOIN holdings h ON h.account_id = a.account_id
WHERE h.as_of_date = (SELECT MAX(as_of_date) FROM holdings)
GROUP BY c.client_id, c.name, c.risk_profile, c.region
ORDER BY total_aum DESC
LIMIT 20
""".strip(),
        explanation="Offline fallback SQL for client portfolio summary.",
    )


def _generate_sql_with_llm(
    question: str,
    schema_text: str,
    value_hints: str,
    previous_error: str | None = None,
    previous_sql: str | None = None,
    model_name: str | None = None,
    doc_context: str | None = None,
) -> SQLGeneration:
    if not has_any_llm_key():
        return _offline_fallback_sql(question)

    llm = get_chat_model(tier="strong", model_override=model_name)

    user_parts = [f"Question: {question}", "", schema_text]
    if value_hints:
        user_parts.extend(["", value_hints])
    if doc_context:
        user_parts.extend(["", "### RELEVANT POLICY/DOC CONTEXT", doc_context])
    if previous_error:
        user_parts.extend(
            [
                "",
                "### PREVIOUS ATTEMPT FAILED — FIX THIS",
                f"Previous SQL:\n{previous_sql}",
                f"Error / Issue: {previous_error}",
                "Rewrite a corrected SQLite SELECT query that fixes this issue.",
            ]
        )

    return invoke_structured(
        llm,
        SQLGeneration,
        [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_parts)},
        ],
    )


def _get_tool_backend():
    """Select local SQL tools (Phase 4) or MCP client tools (Phase 7) based on config."""
    cfg = get_config()
    if cfg.sql.use_mcp:
        try:
            from mcp_server.client import get_schema_mcp, run_query_mcp, sample_values_mcp

            return get_schema_mcp, sample_values_mcp, run_query_mcp, "mcp"
        except ImportError:
            pass
    return (
        local_sql_tools.get_schema,
        local_sql_tools.sample_values,
        local_sql_tools.run_query,
        "local",
    )


def run_sql_pipeline(
    question: str,
    user_role: str = "compliance",
    user_advisor_id: str | None = None,
    model_name: str | None = None,
    doc_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cfg = get_config()
    max_retries = cfg.sql.max_retries
    call_get_schema, call_sample_values, call_run_query, backend_name = _get_tool_backend()

    schema_text = call_get_schema(question)
    value_hints = _collect_value_hints(question, call_sample_values)

    doc_context = ""
    if doc_results:
        snippets = [f"- [{d.get('source_file')} p.{d.get('page')}] {d.get('text', '')[:350]}" for d in doc_results[:3]]
        doc_context = "\n".join(snippets)

    last_sql: str | None = None
    last_error: str | None = None
    rows: list[dict[str, Any]] = []
    retries_used = 0

    for attempt in range(max_retries + 1):
        gen = _generate_sql_with_llm(
            question=question,
            schema_text=schema_text,
            value_hints=value_hints,
            previous_error=last_error,
            previous_sql=last_sql,
            model_name=model_name,
            doc_context=doc_context,
        )
        last_sql = gen.sql
        res = call_run_query(
            sql=last_sql,
            user_role=user_role,
            user_advisor_id=user_advisor_id,
        )

        if res.get("ok") and res.get("row_count", 0) > 0:
            rows = res["rows"]
            last_sql = res.get("sql", last_sql)
            last_error = None
            break

        if res.get("ok") and res.get("row_count", 0) == 0:
            last_sql = res.get("sql", last_sql)
            last_error = "Query executed successfully but returned 0 rows. Double-check filters, date bounds, or literal values."
            rows = []
        else:
            last_error = res.get("error", "Unknown SQL error.")
            rows = []

        if attempt < max_retries:
            retries_used += 1

    # If all retries finished with 0 rows and no syntax/security error, clear sql_error (valid empty result)
    if last_error and last_error.startswith("Query executed successfully but returned 0 rows"):
        last_error = None

    return {
        "sql_query": last_sql,
        "sql_result": rows,
        "sql_error": last_error,
        "retries": retries_used,
        "backend": backend_name,
    }


def sql_agent_node(state: GraphState) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = run_sql_pipeline(
        question=state["question"],
        user_role=state.get("user_role", "compliance"),
        user_advisor_id=state.get("user_advisor_id"),
        model_name=state.get("model_name"),
        doc_results=state.get("doc_results"),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    detail = (
        f"backend={res['backend']}, rows={len(res['sql_result'])}, retries={res['retries']}"
        if not res["sql_error"]
        else f"backend={res['backend']}, error={res['sql_error']}, retries={res['retries']}"
    )
    return {
        "sql_query": res["sql_query"],
        "sql_result": res["sql_result"],
        "sql_error": res["sql_error"],
        "retries": res["retries"],
        "trace": [
            {
                "node": "sql_agent",
                "latency_ms": elapsed_ms,
                "detail": detail,
            }
        ],
    }


def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or "What's total AUM for Aggressive clients by region?"
    print(f"Question: {question}")
    out = run_sql_pipeline(question=question, user_role="compliance")
    print(f"Backend: {out['backend']} | Retries: {out['retries']} | Error: {out['sql_error']}")
    print(f"SQL:\n{out['sql_query']}\n")
    print(f"Rows ({len(out['sql_result'])}):")
    for row in out["sql_result"][:10]:
        print(" ", row)


if __name__ == "__main__":
    main()
