"""Streamlit Chat UI for Meridian Wealth Knowledge Assistant."""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_config, has_any_llm_key  # noqa: E402
from app.graph import run_assistant  # noqa: E402
from app.models import AssistantResponse  # noqa: E402

DEMO_QUESTIONS = [
    "What is the expense ratio of the Meridian Growth Fund?",
    "What's total AUM for Aggressive clients by region?",
    "Which of my clients have over 60% in equities?",
    "Are any Conservative clients in breach of the concentration policy?",
    "Top 5 clients by fees paid last quarter?",
    "Summarize our market outlook for fixed income.",
]

st.set_page_config(
    page_title="Meridian Wealth Knowledge Assistant",
    page_icon="🏦",
    layout="wide",
)

cfg = get_config()


def _stream_text(text: str):
    """Yield text word-by-word for smooth chat streaming."""
    for token in text.split(" "):
        yield token + " "
        time.sleep(0.01)


def _render_evidence_panels(resp: AssistantResponse) -> None:
    with st.expander(f"Route: `{resp.route}`", expanded=False):
        st.write(f"**Route taken:** `{resp.route}`")
        if resp.route_reason:
            st.write(f"**Reason:** {resp.route_reason}")

    if resp.citations:
        with st.expander(f"Citations ({len(resp.citations)} document excerpt(s))", expanded=False):
            for idx, c in enumerate(resp.citations, start=1):
                st.markdown(
                    f"**[{idx}] {c.source_file}** — Page `{c.page}` | *{c.section}* "
                    f"(rerank score: `{c.score:.3f}`)"
                )
                st.caption(c.snippet)

    if resp.sql_query or resp.sql_error:
        with st.expander(
            f"SQL Executed ({len(resp.sql_result)} row(s))",
            expanded=False,
        ):
            if resp.sql_query:
                st.code(resp.sql_query, language="sql")
            if resp.sql_error:
                st.error(resp.sql_error)
            elif resp.sql_result:
                st.dataframe(pd.DataFrame(resp.sql_result), width="stretch")
            else:
                st.info("Query returned 0 rows.")

    if resp.trace:
        with st.expander("Step Trace & Latency", expanded=False):
            trace_df = pd.DataFrame(
                [
                    {
                        "Node": t.node,
                        "Latency (ms)": t.latency_ms,
                        "Detail": t.detail,
                    }
                    for t in resp.trace
                ]
            )
            st.dataframe(trace_df, width="stretch", hide_index=True)


if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = False
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None

# ---------------------------------------------------------------------------
# Sidebar: Role selector, Model selector, Demo prompts
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Meridian Wealth")
    st.caption("Knowledge & Portfolio Assistant (POC)")

    role_keys = list(cfg.roles.keys())
    role_labels = [cfg.roles[k].label for k in role_keys]
    selected_role_idx = st.selectbox(
        "Active Role (RBAC)",
        options=range(len(role_keys)),
        format_func=lambda i: role_labels[i],
    )
    active_role_cfg = cfg.roles[role_keys[selected_role_idx]]

    model_options = cfg.llm.available_models
    model_labels = [m.label for m in model_options]
    selected_model_idx = st.selectbox(
        "Synthesis / SQL Model",
        options=range(len(model_options)),
        format_func=lambda i: model_labels[i],
    )
    selected_model = model_options[selected_model_idx]

    if has_any_llm_key():
        st.success("LLM API key detected in environment.", icon="✅")
    else:
        st.warning(
            "No DEEPSEEK_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY found in .env — running in deterministic offline fallback mode.",
            icon="⚠️",
        )

    st.divider()
    st.subheader("Demo Questions")
    for q in DEMO_QUESTIONS:
        if st.button(q, width="stretch"):
            st.session_state.queued_prompt = q

    st.divider()
    if st.button("New Chat Session", width="stretch"):
        st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.session_state.pending_interrupt = False
        st.rerun()

# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------
st.header("Meridian Wealth Knowledge Assistant")
st.caption(
    f"Session: `{st.session_state.thread_id}` | Role: **{active_role_cfg.label}** | "
    f"Model: `{selected_model.id}`"
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("response") is not None:
            _render_evidence_panels(msg["response"])

# Render HITL approval widget if graph is currently interrupted
if st.session_state.pending_interrupt:
    st.warning("Human-in-the-Loop Approval Required")
    col1, col2 = st.columns(2)
    if col1.button("Approve Action", type="primary", width="stretch"):
        resp = run_assistant(
            question="",
            user_role=active_role_cfg.role,
            user_advisor_id=active_role_cfg.advisor_id,
            thread_id=st.session_state.thread_id,
            model_name=selected_model.id,
            resume_decision=True,
        )
        st.session_state.pending_interrupt = False
        st.session_state.messages.append(
            {"role": "assistant", "content": resp.answer, "response": resp}
        )
        st.rerun()
    if col2.button("Reject Action", width="stretch"):
        resp = run_assistant(
            question="",
            user_role=active_role_cfg.role,
            user_advisor_id=active_role_cfg.advisor_id,
            thread_id=st.session_state.thread_id,
            model_name=selected_model.id,
            resume_decision=False,
        )
        st.session_state.pending_interrupt = False
        st.session_state.messages.append(
            {"role": "assistant", "content": resp.answer, "response": resp}
        )
        st.rerun()

prompt = st.chat_input("Ask about Meridian funds, policies, or client portfolios...")
if not prompt and st.session_state.queued_prompt:
    prompt = st.session_state.queued_prompt
    st.session_state.queued_prompt = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
        if m["role"] in ("user", "assistant")
    ]

    with st.chat_message("assistant"):
        with st.spinner("Analyzing documents and portfolio data..."):
            resp = run_assistant(
                question=prompt,
                user_role=active_role_cfg.role,
                user_advisor_id=active_role_cfg.advisor_id,
                thread_id=st.session_state.thread_id,
                model_name=selected_model.id,
                conversation_history=history,
            )

        if resp.interrupted:
            st.session_state.pending_interrupt = True
            st.warning(resp.answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": resp.answer, "response": resp}
            )
            st.rerun()
        else:
            st.write_stream(_stream_text(resp.answer))
            _render_evidence_panels(resp)
            st.session_state.messages.append(
                {"role": "assistant", "content": resp.answer, "response": resp}
            )
