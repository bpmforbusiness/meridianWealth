# SPEC.md — Wealth Management Knowledge Assistant (POC)

## 1. Goal
A chat assistant for a fictional wealth management firm, "Meridian Wealth".
Employees ask plain-English questions and get grounded answers from:
- **Documents** (PDFs: fund factsheets, market outlook, compliance policies) via RAG
- **Data** (SQL: clients, accounts, holdings, transactions) via text-to-SQL
- **Both**, for hybrid questions

Every answer shows its evidence: PDF citations (file + page) and/or the SQL that ran.

## 2. Non-goals
No production auth, no real client data, no deployment. Runs locally.

## 3. Tech stack
- Python 3.11+, `uv` or `pip` with `requirements.txt`
- Orchestration: LangGraph (with SQLite checkpointer)
- LLMs (configurable in `config.yaml`):
  - Router: small/fast model (e.g. claude-haiku or gpt-4o-mini)
  - SQL generation + synthesis: strong model (e.g. claude-sonnet or gpt-4o)
- Embeddings: OpenAI `text-embedding-3-small`
- Vector store: Chroma (persistent, local)
- Keyword search: `rank_bm25`
- Re-ranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers)
- Database: SQLite
- SQL validation: `sqlglot`
- PDF parsing: `pymupdf`
- Structured output: Pydantic v2
- UI: Streamlit
- Tracing: LangSmith (optional, via env vars)
- MCP: `mcp` Python SDK (Phase 7 only)

All API keys come from `.env`. Never hard-code keys.

## 4. Project structure
```
wealth-assistant/
├── SPEC.md
├── config.yaml
├── .env.example
├── requirements.txt
├── data/
│   ├── pdfs/               # generated sample PDFs
│   └── meridian.db         # SQLite database
├── scripts/
│   ├── generate_data.py    # fake SQL data + sample PDFs
│   └── ingest_pdfs.py      # parse, chunk, embed, index
├── app/
│   ├── config.py
│   ├── models.py           # Pydantic schemas
│   ├── state.py            # LangGraph state
│   ├── access.py           # role-based access rules
│   ├── rag/
│   │   ├── retriever.py    # hybrid search + RRF + re-rank
│   │   └── doc_agent.py
│   ├── sql/
│   │   ├── semantic_layer.yaml
│   │   ├── tools.py        # get_schema, sample_values, run_query
│   │   ├── validator.py
│   │   └── sql_agent.py
│   ├── graph.py            # supervisor / router graph
│   └── synthesizer.py
├── mcp_server/
│   └── sql_server.py       # Phase 7
├── ui/
│   └── streamlit_app.py
└── tests/
    ├── golden_set.yaml
    └── test_eval.py
```

## 5. Data

### 5.1 SQL schema (SQLite)
- `advisors(advisor_id, name, region)`
- `clients(client_id, name, advisor_id, risk_profile, region, onboarded_date)`
  - `risk_profile` ∈ {Conservative, Moderate, Aggressive}
- `accounts(account_id, client_id, account_type, opened_date)`
  - `account_type` ∈ {Brokerage, IRA, Roth IRA, Trust}
- `holdings(holding_id, account_id, ticker, asset_class, quantity, market_value, as_of_date)`
  - `asset_class` ∈ {Equity, Fixed Income, Alternatives, Cash}
- `transactions(txn_id, account_id, txn_date, txn_type, ticker, amount)`
  - `txn_type` ∈ {Buy, Sell, Dividend, Deposit, Withdrawal, Fee}

Volumes: 5 advisors, 50 clients, ~100 accounts, ~600 holdings, ~3,000 transactions over 2 years.
Use a fixed random seed so results are reproducible.

### 5.2 Semantic layer (`semantic_layer.yaml`)
For each table: business description. For each column: plain-English meaning,
type, and allowed values for categoricals. Plus:
- `joins`: explicit valid join paths with keys
- `metrics`: definitions, e.g. `aum = SUM(holdings.market_value)` on latest `as_of_date`
- `examples`: 8–10 verified question → SQL pairs

### 5.3 Sample PDFs (generated, ~10 files)
- 4 fund factsheets (objective, top holdings, fees, performance table)
- 1 quarterly market outlook
- 1 **concentration policy**: no single asset class > 60% of a client's portfolio;
  Conservative clients max 40% Equity
- 1 fee schedule
- 1 KYC / suitability policy
- 2 product guides
Include at least one table per factsheet.

## 6. Ingestion (RAG)
1. Parse each PDF page with pymupdf; keep page numbers.
2. Chunk by section headings; target ~512 tokens, ~64 token overlap.
   Keep tables whole (convert to Markdown).
3. Metadata per chunk: `source_file, page, doc_type, section, effective_date`.
4. Embed and upsert into Chroma; build a BM25 index over the same chunks.
5. Idempotent: re-running does not duplicate chunks (hash-based IDs).

## 7. Retrieval
`hybrid_search(query, k=20, filters)`:
- Vector top-20 + BM25 top-20 → Reciprocal Rank Fusion
- Cross-encoder re-rank → keep top 5
- Drop chunks below a minimum re-rank score
- Return chunks with full metadata for citations

## 8. Agents (LangGraph)

### 8.1 State (Pydantic / TypedDict)
`question, user_role, user_advisor_id, route, doc_results, sql_query,
sql_result, sql_error, retries, answer, citations, trace`

### 8.2 Nodes
1. **router** (small model, structured output):
   returns `RouteDecision{route: "docs"|"sql"|"both"|"clarify", reason}`.
   Rule-based fast path for obvious cases before calling the LLM.
2. **doc_agent**: tool `search_documents(query, filters)`; returns chunks + citations.
3. **sql_agent**: tools
   - `get_schema(relevant_to: str)` → retrieves relevant tables/columns from semantic layer
   - `sample_values(table, column)` → for value linking (e.g. "aggressive" → `Aggressive`)
   - `run_query(sql)` → validated, read-only execution
   Flow: retrieve schema → generate SQL using the provided join paths → validate → run.
   On error or empty result, retry with the error message, **max 2 retries**.
4. **synthesizer** (strong model): merges doc and SQL results into one answer.
   Must answer only from provided evidence; says so if evidence is insufficient.
5. **clarify**: asks one clarifying question when the router is unsure.

### 8.3 Edges
- router → doc_agent | sql_agent | both in parallel | clarify
- doc_agent, sql_agent → synthesizer → END
- sql_agent → sql_agent (retry loop, bounded)
- If sql_agent fails after retries and route was "both", synthesizer still answers
  from documents and states that data was unavailable.

### 8.4 Checkpointing
SQLite checkpointer with a `thread_id` per chat session, so follow-up questions work.

## 9. Guardrails and access control
- SQL validator (sqlglot): SELECT only; no INSERT/UPDATE/DELETE/DDL; only tables
  in the semantic layer; joins must match allowed join paths; enforce `LIMIT 200`.
- Role-based access (`access.py`):
  - `advisor`: SQL automatically filtered to `clients.advisor_id = <their id>`
  - `compliance`: sees all clients
  Filter is applied in code, not by the prompt.
- No PII beyond fake names. Mask account IDs in answers to last 4 characters.
- Human-in-the-loop (stretch): any request phrased as an action
  (e.g. "rebalance", "send", "update") triggers a LangGraph `interrupt()`
  that shows the proposed action and waits for approve/reject in the UI.

## 10. UI (Streamlit)
- Sidebar: role selector (Advisor A / Advisor B / Compliance), model selector
- Chat with streaming responses
- Under each answer, expandable panels:
  - Route taken and reason
  - Citations (file, page, snippet)
  - SQL executed + result table
  - Step trace with latency per node

## 11. Evaluation
`tests/golden_set.yaml` with ~20 questions:
- 7 docs-only, 7 SQL-only, 6 hybrid
Each with expected route, and either expected source file or expected SQL result.
`test_eval.py` reports: routing accuracy, SQL execution accuracy, citation hit rate,
average latency. Run with `pytest`.

## 12. Demo questions (must work)
1. "What is the expense ratio of the Meridian Growth Fund?" → docs
2. "What's total AUM for Aggressive clients by region?" → sql
3. "Which of my clients have over 60% in equities?" → sql, advisor-filtered
4. "Are any Conservative clients in breach of the concentration policy?" → both
5. "Top 5 clients by fees paid last quarter?" → sql
6. "Summarize our market outlook for fixed income." → docs

## 13. Build phases (do one at a time, test before moving on)
1. Project skeleton, config, `.env.example`, requirements
2. `generate_data.py`: SQLite data + sample PDFs
3. RAG: ingestion + hybrid retrieval + re-rank; CLI test
4. SQL: semantic layer + tools + validator + sql_agent; CLI test
5. LangGraph: router, parallel branches, synthesizer, checkpointer
6. Streamlit UI + role-based access + trace panels
7. MCP: move SQL tools into `mcp_server/sql_server.py`; sql_agent calls them via MCP
8. Golden set + evaluation; stretch: HITL interrupt

## 14. Definition of done
- All 6 demo questions answer correctly with citations or SQL shown
- Advisor role never sees another advisor's clients
- Any non-SELECT SQL is rejected
- Evaluation script runs and prints metrics
- README explains setup in under 5 steps
