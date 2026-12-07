# ⚡ OpsPilot — AI Procurement Intelligence Agent

**A production AI agent that lets power-utility procurement teams ask questions in plain English and get answers from their own suppliers, purchase history and safety manuals — and take real actions like drafting supplier emails.**

Built with **FastAPI, Model Context Protocol (MCP), hybrid RAG (BM25 + pgvector), PostgreSQL, Redis and Llama 3.3 70B on Groq**, evaluated with **RAGAS + MLflow**, and deployed as two services on **Google Cloud Run**.

> 🟡 **Live demo is temporarily offline** while the hosting is being moved. The architecture, code and evaluation setup are all below. Want a walkthrough? [Contact me on Upwork](https://www.upwork.com/freelancers/~0140b849cfedba460b).

---

## 💡 The problem

Procurement officers at a power utility jump between spreadsheets of suppliers, past purchase orders, pending requirements and long PDF safety manuals. Simple questions — *who supplies this item, what PPE does this job need, what did we spend on this category* — take far too long to answer.

## ✅ What OpsPilot does

| Ask it… | What happens behind the scenes |
|---|---|
| "Who are our top suppliers?" | Agent routes to a SQL tool on PostgreSQL |
| "What are the PPE requirements for high voltage work?" | Hybrid RAG search over safety & maintenance manuals |
| "Check urgent alerts" / "Show pending requirements" | Pulls high-priority items from the requirements table |
| "Search web for transformer oil price India" | Live market prices via Tavily web search |
| "Send email to Bharat Electricals about price quote" | Drafts the email with the LLM and sends via Gmail |
| "What is our total procurement spend?" | Aggregates spend by category |

## 🏗️ Architecture

```mermaid
flowchart LR
    U[Procurement officer] --> UI[Web UI]
    UI --> API[FastAPI backend<br/>JWT auth · Redis cache]
    API --> AG[Agent<br/>semantic routing<br/>Llama 3.3 70B on Groq]
    AG --> MCP[MCP server<br/>separate Cloud Run service]
    MCP --> DB[(PostgreSQL<br/>suppliers · orders · requirements)]
    AG --> RAG[Hybrid RAG<br/>BM25 + pgvector + LLM rerank]
    RAG --> DOCS[(Safety & maintenance<br/>manuals - PDF)]
    AG --> WEB[Tavily web search]
    AG --> MAIL[Gmail send / scan]
    SCH[APScheduler<br/>background jobs] --> DB
```

## 🔑 Key engineering decisions

- **Semantic routing instead of one giant prompt** — each query is embedded and routed to the right tool, which keeps answers fast and grounded.
- **Hybrid retrieval (BM25 + pgvector) with LLM reranking** — keyword search catches exact part numbers and codes, vector search catches meaning, and a small reranker model picks the best chunks.
- **Tools exposed over MCP** — the procurement tools also run as a standalone HTTP MCP server, so any MCP-compatible agent or client can reuse them.
- **Redis caching** — repeated questions return without another LLM call.
- **Measured, not guessed** — RAG quality is evaluated with RAGAS (faithfulness, answer relevancy, context precision, context recall), tracked in MLflow, and traced with LangSmith. Llama 3.3 70B was benchmarked against Mixtral 8x7B on faithfulness, accuracy and latency before being chosen for production.

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| LLM | Llama 3.3 70B (Groq), Llama 3 8B reranker |
| Backend | Python, FastAPI, Uvicorn, JWT (python-jose, passlib) |
| Retrieval | PostgreSQL + pgvector, BM25 (scikit-learn), sentence-transformers |
| Agent tooling | FastMCP (Model Context Protocol), Tavily, Gmail |
| Data & jobs | SQLAlchemy, Redis, APScheduler, pandas, pdfplumber |
| Evaluation & observability | RAGAS, MLflow, LangSmith |
| Deployment | Docker, CI/CD, Google Cloud Run (app + MCP server), AWS EC2 |

## 📁 Project structure

```
opspilot/
├── main.py             # FastAPI routes + MCP mount
├── agent.py            # Agent with semantic routing
├── rag.py              # Hybrid RAG pipeline (BM25 + pgvector + rerank)
├── retrieval.py        # Retrieval helpers
├── tools.py            # PostgreSQL tool functions
├── tool_registry.py    # Semantic routing registry
├── mcp_server.py       # Standalone HTTP MCP server
├── cache.py            # Redis caching layer
├── memory.py           # Chat memory + invoices (PostgreSQL)
├── scheduler.py        # Background jobs and notifications
├── gmail.py            # Email send / scan
├── web_tools.py        # Tavily web search
├── auth.py             # JWT authentication
├── migrate_data.py     # Loads sample procurement data into PostgreSQL
├── ragas_evaluation.py # RAGAS evaluation + MLflow logging
├── Dockerfile          # Main app container
├── Dockerfile.mcp      # MCP server container
├── Dockerfile.eval     # Evaluation container
└── static/             # Frontend UI
```

## 🚀 Run locally

```bash
git clone https://github.com/gowshik299/opspilot.git
cd opspilot
pip install -r requirements.txt
```

Create a `.env` file:

```
DATABASE_URL=postgresql://user:password@host:5432/opspilot
REDIS_URL=redis://localhost:6379
GROQ_API_KEY=...
TAVILY_API_KEY=...
JWT_SECRET=...
LANGSMITH_API_KEY=...        # optional, for tracing
```

Load the sample data and start the app:

```bash
python migrate_data.py
uvicorn main:app --reload
```

Open http://localhost:8000/app

## ☁️ Deployment

Two separate Cloud Run services, each built from its own Dockerfile:

- **opspilot** — web UI + FastAPI agent (`Dockerfile`)
- **opspilot-mcp** — MCP tool server (`Dockerfile.mcp`)

Builds and deploys run through an automated CI/CD pipeline, and the app has also been deployed on AWS EC2.

---

## 👋 About me

I'm **Gowshik**, an AI engineer (MSc Data Science) who builds RAG systems, AI agents and the Python backends that run them in production.

**Need something like this for your business** — a chatbot over your documents, an agent that works with your data and tools, or automation of a manual workflow? **[Hire me on Upwork](https://www.upwork.com/freelancers/~0140b849cfedba460b)**.
