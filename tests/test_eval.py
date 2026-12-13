"""Evaluation harness and security/guardrail pytest suite."""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import pytest
import yaml

from app.access import apply_role_filter, mask_account_id
from app.graph import run_assistant
from app.sql.tools import run_query
from app.sql.validator import SQLValidationError, validate_sql

ROOT_DIR = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT_DIR / "tests" / "golden_set.yaml"


def _load_golden_cases() -> list[dict]:
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["cases"]


def test_non_select_sql_rejected():
    """Definition of done: Any non-SELECT SQL is rejected."""
    forbidden_queries = [
        "INSERT INTO advisors VALUES ('ADV999', 'Evil', 'West')",
        "UPDATE clients SET risk_profile = 'Aggressive' WHERE client_id = 'CL001'",
        "DELETE FROM clients WHERE client_id = 'CL001'",
        "DROP TABLE holdings",
        "ALTER TABLE accounts ADD COLUMN secret TEXT",
        "PRAGMA table_info(clients)",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM clients; DROP TABLE clients;",
        "SELECT * FROM clients c JOIN holdings h ON c.client_id = h.account_id",
        "SELECT * FROM clients c CROSS JOIN accounts a",
    ]
    for bad_sql in forbidden_queries:
        with pytest.raises(SQLValidationError):
            validate_sql(bad_sql)

    validated = validate_sql("SELECT * FROM clients LIMIT 999")
    assert validated.limit_applied == 200


def test_advisor_rbac_isolation():
    """Definition of done: Advisor role never sees another advisor's clients."""
    adv1 = run_query(
        "SELECT client_id, advisor_id FROM clients",
        user_role="advisor",
        user_advisor_id="ADV001",
    )
    adv2 = run_query(
        "SELECT client_id, advisor_id FROM clients",
        user_role="advisor",
        user_advisor_id="ADV002",
    )
    comp = run_query(
        "SELECT client_id, advisor_id FROM clients",
        user_role="compliance",
    )

    assert adv1["ok"] and adv2["ok"] and comp["ok"]
    assert adv1["row_count"] == 10
    assert adv2["row_count"] == 10
    assert comp["row_count"] == 50

    adv1_ids = {r["client_id"] for r in adv1["rows"]}
    adv2_ids = {r["client_id"] for r in adv2["rows"]}
    assert adv1_ids.isdisjoint(adv2_ids)
    assert all(r["advisor_id"] == "ADV001" for r in adv1["rows"])
    assert all(r["advisor_id"] == "ADV002" for r in adv2["rows"])

    # Even querying holdings/accounts directly without referencing `clients` must stay scoped!
    h_adv1 = run_query(
        "SELECT COUNT(*) AS cnt FROM holdings WHERE as_of_date = (SELECT MAX(as_of_date) FROM holdings)",
        user_role="advisor",
        user_advisor_id="ADV001",
    )
    h_comp = run_query(
        "SELECT COUNT(*) AS cnt FROM holdings WHERE as_of_date = (SELECT MAX(as_of_date) FROM holdings)",
        user_role="compliance",
    )
    assert h_adv1["rows"][0]["cnt"] < h_comp["rows"][0]["cnt"]

    # Account IDs must be masked to last 4 chars
    acct_res = run_query("SELECT account_id FROM accounts LIMIT 5", user_role="compliance")
    assert all(r["account_id"].startswith("****") and len(r["account_id"]) == 8 for r in acct_res["rows"])
    assert mask_account_id("ACC-000123") == "****0123"


def test_hitl_interrupt_and_resume():
    """Stretch: action requests trigger LangGraph interrupt() and respect approve/reject."""
    tid = f"pytest-hitl-{int(time.time() * 1000)}"
    resp = run_assistant(
        question="Rebalance CL001 to reduce Equity below 40%",
        user_role="advisor",
        user_advisor_id="ADV001",
        thread_id=tid,
    )
    assert resp.interrupted is True
    assert resp.pending_action is not None
    assert resp.pending_action.action_type == "rebalance"

    resumed = run_assistant(
        question="",
        user_role="advisor",
        user_advisor_id="ADV001",
        thread_id=tid,
        resume_decision=False,
    )
    assert resumed.interrupted is False
    assert "cancelled" in resumed.answer.lower()


def test_golden_set_evaluation(capsys):
    """Run all 20 golden set questions and report routing, SQL, citation, and latency metrics."""
    cases = _load_golden_cases()
    assert len(cases) == 20

    route_hits = 0
    sql_total = 0
    sql_hits = 0
    cit_total = 0
    cit_hits = 0
    latencies_ms: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        resp = run_assistant(
            question=case["question"],
            user_role=case.get("role", "compliance"),
            user_advisor_id=case.get("advisor_id"),
            thread_id=f"eval-{case['id']}",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        expected_route = case["expected_route"]
        if resp.route == expected_route:
            route_hits += 1

        if expected_route in ("sql", "both"):
            sql_total += 1
            min_rows = case.get("expected_sql_min_rows", 1)
            if not resp.sql_error and len(resp.sql_result) >= min_rows:
                sql_hits += 1

        if expected_route in ("docs", "both"):
            cit_total += 1
            expected_src = case.get("expected_source_file", "")
            cited_files = {c.source_file for c in resp.citations}
            if expected_src in cited_files:
                cit_hits += 1

        for substr in case.get("expected_answer_contains", []):
            assert substr.lower() in resp.answer.lower(), (
                f"[{case['id']}] Expected {substr!r} in answer, got: {resp.answer[:200]}"
            )

    routing_acc = route_hits / len(cases)
    sql_acc = sql_hits / max(1, sql_total)
    cit_rate = cit_hits / max(1, cit_total)
    avg_latency = statistics.mean(latencies_ms)

    report = (
        "\n=== Meridian Wealth Golden Set Evaluation ===\n"
        f"Total Questions   : {len(cases)}\n"
        f"Routing Accuracy  : {route_hits}/{len(cases)} ({routing_acc:.1%})\n"
        f"SQL Exec Accuracy : {sql_hits}/{sql_total} ({sql_acc:.1%})\n"
        f"Citation Hit Rate : {cit_hits}/{cit_total} ({cit_rate:.1%})\n"
        f"Average Latency   : {avg_latency:.1f} ms\n"
    )
    print(report)

    assert routing_acc >= 0.90, f"Routing accuracy too low: {routing_acc:.1%}\n{report}"
    assert sql_acc >= 0.90, f"SQL execution accuracy too low: {sql_acc:.1%}\n{report}"
    assert cit_rate >= 0.90, f"Citation hit rate too low: {cit_rate:.1%}\n{report}"
