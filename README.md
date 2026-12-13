# Meridian Wealth — Knowledge & Portfolio Assistant (POC)

A local RAG + text-to-SQL assistant built with **LangGraph**, **Chroma + BM25 + Cross-Encoder**, **SQLite + sqlglot**, **MCP**, and **Streamlit**. Every answer cites PDF pages and/or shows the exact validated SQL query executed under role-based access control.

## Quick Setup (4 Steps)

1. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Add your `DEEPSEEK_API_KEY` (default), `OPENAI_API_KEY`, and/or `ANTHROPIC_API_KEY` to `.env` (optional: `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` for LangSmith).

3. **Generate synthetic data & ingest PDFs:**
   ```bash
   python scripts/generate_data.py
   python scripts/ingest_pdfs.py
   ```

4. **Launch the Streamlit UI (or run evaluations):**
   ```bash
   streamlit run ui/streamlit_app.py
   ```
   To run the guardrail and 20-question golden-set evaluation suite:
   ```bash
   pytest -s tests/test_eval.py
   ```

## Architecture Highlights
- **Hybrid RAG (`app/rag/retriever.py`)**: Chroma vector search + `rank_bm25` → Reciprocal Rank Fusion → `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranking.
- **Guarded Text-to-SQL (`app/sql/`, `mcp_server/sql_server.py`)**: `sqlglot` AST validator enforces read-only `SELECT`, approved `semantic_layer.yaml` tables/joins, and `LIMIT 200`; exposed via MCP (`stdio`).
- **Role-Based Access Control (`app/access.py`)**: Advisor roles are automatically row-filtered in SQL AST code (`advisor_id = <id>`), and account IDs are masked to the last 4 characters.
- **Orchestration (`app/graph.py`)**: LangGraph supervisor with fast-path + LLM router, parallel `doc_agent` + `sql_agent` execution for hybrid queries, SQLite checkpointing, and HITL `interrupt()` for action requests.
