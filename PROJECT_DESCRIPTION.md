# Nexus AI: Simplified Multi-Agent Research System

> An enterprise-grade, multi-agent research platform that answers user queries by orchestrating multiple specialized AI agents — Planner, Evidence Extractor, Critic, Ranker, Supervisor, and Report Generator — that search the web (via Tavily) and the user's uploaded documents, then produce a professional cited report with confidence scoring. Uses a **vectorless RAG** (Retrieval-Augmented Generation) approach with keyword-based document search.

---

## Table of Contents

- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Architecture Overview](#architecture-overview)
- [Agent Pipeline](#agent-pipeline)
- [Detailed Module Breakdown](#detailed-module-breakdown)
  - [Core (`nexusai/core/`)](#core-nexusaicore)
  - [Agents (`nexusai/agents/`)](#agents-nexusaiagents)
  - [Retrieval (`nexusai/retrieval/`)](#retrieval-nexusairetrieval)
  - [API (`nexusai/api/`)](#api-nexusaiapi)
  - [Frontend (`frontend/`)](#frontend-frontend)
- [Data Models](#data-models)
- [Scoring System](#scoring-system)
- [Key Features](#key-features)
- [Configuration](#configuration)
- [Dependencies](#dependencies)

---

## Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.10+ |
| **Backend Framework** | FastAPI (v0.111+) with Uvicorn |
| **Frontend** | Streamlit (v1.36+) |
| **AI / LLM Provider** | Mistral AI (`mistral-large-latest`), optional OpenAI support |
| **Web Search API** | Tavily Search API |
| **Agent Orchestration** | LangGraph (v0.2+) |
| **Data Validation** | Pydantic v2, Pydantic-Settings v2 |
| **HTTP Client** | httpx |
| **Document Parsing** | pypdf (PDF), python-docx (DOCX) |
| **CLI / Dev Tools** | Rich (console output), Ruff (linter), pytest |
| **Optional** | FAISS + sentence-transformers (vector search), OpenAI client |
| **Build System** | setuptools with pyproject.toml |
| **Config** | `.env` file with `pydantic-settings` |

---

## Project Structure

```
nexusai/
├── .env                                    # Environment variables (API keys, settings)
├── .gitignore                              # Git ignore rules
├── .streamlit/
│   └── config.toml                         # Streamlit server config (CORS, upload size, port)
├── README.md                               # Project documentation
├── pyproject.toml                          # Python project config & dependencies
├── data/
│   └── documents/
│       ├── .gitkeep                        # Placeholder to keep directory in git
│       ├── nexus_ai_brief.md               # Sample uploaded document
│       └── TECHNICAL_WRITING_GUIDELINES_AND_PAPER_PATTERN.pdf  # Sample uploaded PDF
├── frontend/
│   └── streamlit_app.py                    # Streamlit UI (chat, file upload, report display)
└── nexusai/
    ├── __init__.py                         # Package marker, version "0.1.0"
    ├── agents/                             # Specialized AI agents
    │   ├── __init__.py
    │   ├── planner.py                      # QueryPlannerAgent
    │   ├── retrievers.py                   # ParallelRetrievalAgents
    │   ├── evidence.py                     # EvidenceExtractionAgent
    │   ├── critic.py                       # CriticAgent
    │   ├── ranker.py                       # RankingAgent
    │   ├── supervisor.py                   # SupervisorAgent
    │   └── report.py                       # ReportGeneratorAgent
    ├── api/
    │   ├── __init__.py
    │   └── main.py                         # FastAPI app (5 endpoints)
    ├── core/                               # Core infrastructure
    │   ├── __init__.py
    │   ├── config.py                       # Settings (pydantic-settings)
    │   ├── llm.py                          # LLM client abstraction
    │   ├── models.py                       # Pydantic data models
    │   ├── graph.py                        # ResearchGraph orchestrator
    │   ├── langgraph_blueprint.py          # Serializable graph topology
    │   ├── langgraph_runtime.py            # LangGraph StateGraph compilation
    │   ├── scoring.py                      # Evidence scoring & confidence
    │   └── utils.py                        # Utility functions
    └── retrieval/                          # Data retrieval adapters
        ├── __init__.py
        ├── web.py                          # TavilySearchClient
        ├── documents.py                    # LocalDocumentSearchClient
        └── uploads.py                      # File upload handling
```

---

## Architecture Overview

```
User
  |
  v
[Streamlit Frontend]  -- port 8502
  |  (file upload + query)
  v
[FastAPI Backend]  -- port 8001
  |
  v
[ResearchGraph Orchestrator]
  |
  ├── 1. QueryPlannerAgent
  |     Decomposes query into sub-queries (via Mistral AI)
  |
  ├── 2. ParallelRetrievalAgents
  |     ├── TavilySearchClient (web search)
  |     └── LocalDocumentSearchClient (document search)
  |
  ├── 3. EvidenceExtractionAgent
  |     Extracts claims from documents (via Mistral AI)
  |
  ├── 4. CriticAgent
  |     Evaluates sufficiency (via Mistral AI + heuristics)
  |     ↻ Loops back to step 2 if insufficient (up to max_iterations)
  |
  ├── 5. RankingAgent
  |     Scores claims (weighted formula)
  |
  ├── 6. SupervisorAgent
  |     Deduplicates, filters, selects top claims
  |
  └── 7. ReportGeneratorAgent
        Synthesizes final report (via Mistral AI)
```

---

## Agent Pipeline

### 1. QueryPlannerAgent (`nexusai/agents/planner.py`)
- **Input**: User's natural language question
- **Process**: Classifies the query type (`GENERAL_INFO`, `SPECIFIC`, `COMPARATIVE`) and generates 3–5 targeted sub-queries using Mistral AI
- **Fallback**: If the LLM call fails, falls back to splitting the original query into simple sub-queries by conjunction/keywords
- **Output**: List of sub-query strings

### 2. ParallelRetrievalAgents (`nexusai/agents/retrievers.py`)
- **Input**: List of sub-queries
- **Process**: Runs web search and document search in parallel across all sub-queries using `asyncio.gather`
- **Web Search**: Uses Tavily Search API — filters results with relevance score < 0.12 and content length < 80 chars
- **Document Search**: Keyword-based local search on uploaded documents — chunks text by 500 characters with 40-char overlap, ranks by keyword overlap ratio
- **Output**: List of `RetrievedDocument` objects sorted by relevance

### 3. EvidenceExtractionAgent (`nexusai/agents/evidence.py`)
- **Input**: Retrieved documents
- **Process**: For each document, extracts factual "claims" using Mistral AI. Filters out noisy phrases containing subscription/ad keywords
- **Fallback**: Splits document text by sentences if LLM call fails
- **Output**: List of `Claim` objects (each with text, confidence, source reference)

### 4. CriticAgent (`nexusai/agents/critic.py`)
- **Input**: Extracted claims and original query
- **Process**: Evaluates whether evidence is sufficient using two criteria:
  1. Average claim confidence ≥ threshold
  2. Source diversity (unique providers ≥ threshold)
  - If insufficient, generates refinement queries and loops back to the Retrieval stage
- **Max iterations**: 3 (configurable)
- **Output**: `Critique` object (sufficient flag, refinement queries, explanation)

### 5. RankingAgent (`nexusai/agents/ranker.py`)
- **Input**: Claims and critique metadata
- **Process**: Scores each claim using a weighted formula:
  - `final_score = (confidence * 0.45) + (credibility * 0.20) + (agreement * 0.20) + (recency * 0.10) + (document_bonus * 0.05) - (contradiction_penalty * 0.15)`
- **Output**: List of `RankedEvidence` objects sorted by score descending

### 6. SupervisorAgent (`nexusai/agents/supervisor.py`)
- **Input**: Ranked claims
- **Process**:
  - Deduplicates claims using keyword overlap threshold (0.82)
  - Filters claims with confidence < 0.45
  - Keeps top 8 unique claims
- **Output**: Filtered list of `RankedEvidence` objects

### 7. ReportGeneratorAgent (`nexusai/agents/report.py`)
- **Input**: Supervised claims and original query
- **Process**: Synthesizes verified claims into a professional Markdown report using Mistral AI with strict anti-hallucination rules:
  - Must only use provided evidence
  - Must cite sources inline
  - Structured with: Executive Summary, Key Findings, Detailed Analysis
- **Fallback**: If LLM call fails, renders a basic report template with listed evidence
- **Output**: `ResearchReport` object (markdown content, confidence, token usage)

---

## Detailed Module Breakdown

### Core (`nexusai/core/`)

#### `config.py` — Settings
- `Settings` class using `pydantic-settings` to load from `.env`
- Configurable: API keys (Mistral, Tavily), model names, paths, app name, port, confidence threshold, max iterations

#### `llm.py` — LLM Client Abstraction
- `LLMClient` protocol defining `complete()` and `complete_json()` methods
- `MistralClient` implementation with:
  - Exponential backoff retry for 429, 500, 503, and timeout errors
  - JSON mode for structured outputs
  - Token limit control
- `build_llm_client()` factory function for instantiation

#### `models.py` — Pydantic Data Models
- `AgentRole` — Enum of agent types
- `ResearchRequest` — Input request with query and document IDs
- `Source` — Web source reference (title, URL, provider)
- `RetrievedDocument` — Document with content, source, relevance score
- `Claim` — Extracted fact with text, confidence, source link
- `Critique` — Sufficiency evaluation with refinement queries
- `RankedEvidence` — Claim with ranking score
- `ResearchReport` — Final report with content, confidence, stats
- `ResearchState` — Full pipeline state (LangGraph compatible)
- `HealthResponse` — Health check response

#### `graph.py` — ResearchGraph Orchestrator
- Main orchestrator class that instantiates all agents
- Two execution modes:
  1. **Explicit mode** (`_run_explicit()`): Sequential agent loop (for environments without LangGraph)
  2. **LangGraph mode** (`run()`): Uses compiled `StateGraph` from `langgraph_runtime.py`
- Exports `run_research()` convenience function

#### `langgraph_blueprint.py` — Graph Topology
- Serializable dictionary describing the graph structure (nodes, edges, conditional edges)
- Built by introspecting the `ResearchGraph` instance

#### `langgraph_runtime.py` — LangGraph Runtime
- Compiles a `StateGraph` from `ResearchGraph`
- Defines async node functions for each agent
- Conditional routing: Critic can loop back to Retrieval if evidence is insufficient

#### `scoring.py` — Scoring System
- `evidence_score()`: Weighted multi-factor scoring algorithm
- `overall_confidence()`: Average of top 8 claim scores
- `source_diversity()`: Ratio of unique providers
- `_agreement_score()`: Keyword overlap agreement between claims

#### `utils.py` — Utilities
- `stable_id()`: SHA-256 hashing for consistent document IDs
- `clamp()`: Value clamping utility
- `normalize_space()`: Whitespace normalization
- `split_sentences()`: Sentence splitting
- `keyword_overlap()`: Jaccard-like keyword similarity
- `freshness_score()`: Decay score based on content age
- `unique_by_text()`: Deduplication by text similarity
- Stopword filtering

---

### Agents (`nexusai/agents/`)

Each agent follows a consistent pattern:
1. Accepts a client (LLM or search) and configuration
2. Has a primary `run()` or `process()` async method
3. Includes fallback logic if the LLM call fails
4. Returns typed Pydantic model objects

| Agent | File | Primary Class | Key Method | Fallback |
|---|---|---|---|---|
| Planner | `planner.py` | `QueryPlannerAgent` | `plan(query)` | Split by conjunctions |
| Retrievers | `retrievers.py` | `ParallelRetrievalAgents` | `retrieve(sub_queries)` | N/A (no LLM dependency) |
| Evidence | `evidence.py` | `EvidenceExtractionAgent` | `extract(documents)` | Sentence splitting |
| Critic | `critic.py` | `CriticAgent` | `critique(claims, query)` | Heuristic threshold check |
| Ranker | `ranker.py` | `RankingAgent` | `rank(claims)` | Score-only sort |
| Supervisor | `supervisor.py` | `SupervisorAgent` | `supervise(ranked_evidence)` | Keyword dedup |
| Report | `report.py` | `ReportGeneratorAgent` | `generate(evidence, query)` | Basic template |

---

### Retrieval (`nexusai/retrieval/`)

#### `web.py` — TavilySearchClient
- Calls Tavily Search API with configurable max results
- Filters results: drops entries with relevance < 0.12 or content < 80 characters
- Returns `RetrievedDocument` objects with sources

#### `documents.py` — LocalDocumentSearchClient
- Keyword-based (vectorless) document search
- Supports `.txt`, `.md`, `.csv`, `.json` files
- Chunks documents into 500-character segments with 40-character overlap
- Ranks chunks by keyword overlap ratio between query and chunk
- Returns `RetrievedDocument` objects

#### `uploads.py` — File Upload Handler
- Sanitizes filenames, deduplicates by content hash, saves to disk
- Extracts text from PDF (via pypdf)
- Extracts text from DOCX (via python-docx)
- Supports: `.txt`, `.md`, `.csv`, `.json`, `.pdf`, `.docx`

---

### API (`nexusai/api/`)

#### `main.py` — FastAPI Application
- **`GET /health`** — Health check (returns status, version, timestamp)
- **`GET /graph`** — Returns serializable graph topology blueprint
- **`POST /research`** — Synchronous research execution (accepts `ResearchRequest`, returns `ResearchReport`)
- **`POST /research/stream`** — Streaming research with server-sent events (SSE) for real-time updates
- **`POST /documents/upload`** — File upload (accepts multipart file, returns document ID and metadata)
- CORS enabled for all origins

---

### Frontend (`frontend/`)

#### `streamlit_app.py` — Streamlit UI
- File uploader widget (PDF, DOCX, TXT, MD, CSV, JSON)
- Text area for user queries
- "Ask Nexus AI" button to trigger the full research pipeline
- Displays:
  - Final answer/report
  - Sources expander (clickable URLs)
  - Evidence expander (detailed claims with confidence scores)

---

## Data Models

### ResearchRequest
| Field | Type | Description |
|---|---|---|
| `query` | `str` | User's research question |
| `document_ids` | `list[str]` | Optional uploaded document IDs |
| `max_iterations` | `int` | Max critic feedback loops (default: 3) |
| `model` | `str \| None` | Optional model override |

### ResearchReport
| Field | Type | Description |
|---|---|---|
| `content` | `str` | Final Markdown report |
| `confidence` | `float` | Overall confidence score (0–1) |
| `token_usage` | `int` | Total tokens consumed |
| `sources` | `list[Source]` | All cited sources |
| `execution_time` | `float` | Pipeline duration in seconds |
| `evidence` | `list[RankedEvidence]` | Top evidence used |

### Claim
| Field | Type | Description |
|---|---|---|
| `text` | `str` | Claim statement |
| `confidence` | `float` | Extraction confidence (0–1) |
| `source_text` | `str` | Original source excerpt |
| `source` | `Source` | Source metadata |
| `is_opinion` | `bool` | Whether the claim is opinion vs fact |

### Source
| Field | Type | Description |
|---|---|---|
| `title` | `str` | Source title |
| `url` | `str \| None` | Source URL (web) |
| `provider` | `str \| None` | Provider/domain name |
| `document_id` | `str \| None` | Document ID (local) |

---

## Scoring System

### Evidence Score Formula
```
final_score = (confidence * 0.45)
            + (credibility * 0.20)
            + (agreement * 0.20)
            + (recency * 0.10)
            + (document_bonus * 0.05)
            - (contradiction_penalty * 0.15)
```

| Factor | Weight | Description |
|---|---|---|
| Confidence | 0.45 | LLM-assigned confidence in the claim |
| Credibility | 0.20 | Source domain credibility (web) or document bonus (local) |
| Agreement | 0.20 | Keyword overlap agreement with other claims |
| Recency | 0.10 | Freshness score based on content age |
| Document Bonus | 0.05 | Small boost for local document sources |
| Contradiction Penalty | -0.15 | Penalty for claims contradicting others |

### Overall Confidence
```
overall_confidence = average(top_8_claim_scores)
```

### Source Diversity
```
source_diversity = unique_providers / total_sources
```

---

## Key Features

1. **Multi-Agent Architecture** — 7 specialized agents working in a pipeline with a critic feedback loop
2. **Vectorless RAG** — No vector database needed; keyword-based document search keeps the system lightweight
3. **LangGraph Integration** — Optional compiled StateGraph for production-grade workflow management
4. **Confidence Scoring** — Quantitative confidence score per claim and overall report confidence
5. **Critic Feedback Loop** — If evidence is insufficient, the system autonomously refines queries and re-searches
6. **Anti-Hallucination Measures** — Report generator strictly constrained to use only provided evidence; source citation enforced
7. **Graceful Degradation** — Every agent has fallback mechanisms (sentence splitting, basic templates) if the LLM is unavailable
8. **Professional Report Output** — Structured Markdown with Executive Summary, Key Findings, Detailed Analysis, and inline citations
9. **Multi-Format Document Support** — PDF, DOCX, TXT, MD, CSV, JSON
10. **Streaming API** — `/research/stream` endpoint for token-by-token streaming responses
11. **Graph Blueprint Endpoint** — `GET /graph` returns a serializable topology for observability
12. **Retry Logic** — Exponential backoff handles API rate limits without crashing

---

## Configuration

Environment variables (`.env`):

| Variable | Description | Default |
|---|---|---|
| `APP_NAME` | Application name | Nexus AI |
| `ENVIRONMENT` | Runtime environment | development |
| `MISTRAL_API_KEY` | Mistral AI API key | — |
| `MISTRAL_MODEL` | Mistral model name | mistral-large-latest |
| `TAVILY_API_KEY` | Tavily Search API key | — |
| `DOCUMENTS_PATH` | Local documents directory | data/documents |
| `MIN_CONFIDENCE_THRESHOLD` | Minimum confidence for claims | 0.45 |
| `PORT` | FastAPI server port | 8001 |

---

## Dependencies

### Core Dependencies

| Package | Version | Purpose |
|---|---|---|
| `fastapi` | >=0.111.0 | REST API framework |
| `uvicorn[standard]` | >=0.30.0 | ASGI server |
| `pydantic` | >=2.7.0 | Data validation & modeling |
| `pydantic-settings` | >=2.3.0 | Settings from `.env` |
| `python-dotenv` | >=1.0.1 | Environment variable loading |
| `python-multipart` | >=0.0.9 | File upload parsing |
| `httpx` | >=0.27.0 | Async HTTP client |
| `rich` | >=13.7.0 | Console output formatting |
| `langgraph` | >=0.2.0 | Agent workflow graph |
| `streamlit` | >=1.36.0 | Frontend UI |
| `pypdf` | >=4.2.0 | PDF text extraction |
| `python-docx` | >=1.1.2 | DOCX text extraction |

### Optional Dependencies

| Group | Packages | Purpose |
|---|---|---|
| `dev` | pytest, pytest-asyncio, ruff | Testing and linting |
| `faiss` | faiss-cpu, sentence-transformers | Vector search (alternative to keyword) |
| `openai` | openai | OpenAI LLM provider |
| `mistral` | mistralai | Mistral AI LLM provider |

---

## How to Run

```bash
# Install dependencies
pip install -e .

# With optional FAISS vector search
pip install -e ".[faiss]"

# Start the FastAPI backend
python -m nexusai.api.main

# Start the Streamlit frontend (separate terminal)
streamlit run frontend/streamlit_app.py
```

The backend runs on `http://localhost:8001` and the frontend on `http://localhost:8502`.

---

*Generated by opencode — project analysis*
