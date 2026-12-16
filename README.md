# AI Project Intelligence & Risk Advisor

> **Infosys Springboard Virtual Internship 7.0 — Completed Project (Milestones 1, 2, 3 & 4)**  
> A multi-project, RAG-powered AI project management intelligence and risk forecasting platform built with **FastAPI**, **ChromaDB**, **Sentence-Transformers**, **SQLite**, and a modern **Light/Dark Enterprise SaaS UI**.

---

## Table of Contents

1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Objectives & Key Features](#2-objectives--key-features)
3. [Technology Stack](#3-technology-stack)
4. [System Architecture](#4-system-architecture)
5. [Multi-Agent Architecture & Agent Responsibilities](#5-multi-agent-architecture--agent-responsibilities)
6. [RAG Pipeline & Document Ingestion Workflow](#6-rag-pipeline--document-ingestion-workflow)
7. [Multi-Project Isolation & Option A Storage Behavior](#7-multi-project-isolation--option-a-storage-behavior)
8. [Documentation Generation Agent](#8-documentation-generation-agent)
9. [Five-Dimensional Project Health Scoring](#9-five-dimensional-project-health-scoring)
10. [Floating Project AI Assistant](#10-floating-project-ai-assistant)
11. [Milestone-Wise Implementation Summary (Milestones 1–4)](#11-milestone-wise-implementation-summary-milestones-14)
12. [Project Directory Structure](#12-project-directory-structure)
13. [Installation & Execution (Windows)](#13-installation--execution-windows)
14. [Environment Configuration (`.env.example`)](#14-environment-configuration-envexample)
15. [REST API Documentation](#15-rest-api-documentation)
16. [Automated Testing Methodology & Results](#16-automated-testing-methodology--results)
17. [Application Screenshots](#17-application-screenshots)
18. [Sample Input Documents](#18-sample-input-documents)
19. [Submission & QA Documentation Index](#19-submission--qa-documentation-index)
20. [Limitations & Future Enhancements](#20-limitations--future-enhancements)
21. [Contributors](#21-contributors)

---

## 1. Project Overview & Problem Statement

Software engineering teams and student project groups generate scattered planning artifacts—project charters, SRS documents, meeting notes, sprint updates, and risk CSV spreadsheets—across incompatible formats. Extracting project scope, tracking unresolved blockers, spotting schedule threats early, and keeping project documentation current manually is slow and reactive.

**AI Project Intelligence & Risk Advisor** ingests heterogeneous project artifacts (**PDF, DOCX, CSV, TXT**), constructs a strictly isolated **Retrieval-Augmented Generation (RAG)** knowledge base per project, executes a coordinated **multi-agent analysis pipeline**, computes an explainable **0–100 Project Health Score**, generates structured **User Stories, Risk Registers, and Action Items**, and offers a **Floating Project AI Assistant** grounded strictly in uploaded project evidence.

---

## 2. Objectives & Key Features

* **Multi-Project Workspaces:** Create, switch, inspect, and delete independent projects with persistent SQLite metadata (`projects`, `documents`, `analyses`, `generated_docs`, `health_reports`, `chat_messages`).
* **Multi-Format & Incremental Ingestion:** Upload up to **6 documents per batch** (`.pdf`, `.docx`, `.csv`, `.txt`, max 25 MB each) via drag-and-drop or file browser; add incremental meeting notes/updates anytime without reprocessing prior files.
* **Duplicate Protection & Option A Storage:** SHA-256 `content_hash` deduplication (`409` on duplicate uploads) plus temporary staging (`data/tmp_uploads/`) removed automatically once ChromaDB verification succeeds (and preserved on extraction failure).
* **Multi-Agent Intelligence & Health Engine:** Automated extraction of scope/deliverables, categorized risks & delivery forecasts, blockers/decisions/action items, generated Agile documentation, and 5-dimension explainable project health scoring.
* **7-View Light/Dark SaaS Frontend:** Persistent deep-navy sidebar workspace (**Dashboard**, **Workspace**, **Project Insights**, **Documentation**, **Project Health**, **Risk Analysis**, **Settings**) with persistent Light/Dark themes and a bottom-right floating **Project AI Assistant**.
* **Multi-Provider LLM Layer:** Offline grounded context mode (`mock`, zero cost) alongside configurable `gemini`, `ollama`, `grok`, and `anthropic` providers with structured HTTP error handling (`429`, `503`, `504`) and key sanitization.

---

## 3. Technology Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Backend & API** | Python 3.13, FastAPI, Uvicorn, Pydantic v2, `python-multipart`, `python-dotenv` |
| **Frontend UI** | HTML5, CSS3 (Light/Dark enterprise theme variables, SVG charts), Vanilla JavaScript |
| **Document Parsing** | `pypdf` (PDF with `[Page N]` markers), `python-docx` (paragraphs + tables), `pandas` (CSV), UTF-8/Latin-1 I/O (TXT) |
| **Embeddings & Vector DB** | `sentence-transformers/all-MiniLM-L6-v2` (384-D normalized CPU embeddings), ChromaDB (`PersistentClient`, cosine space) |
| **Relational Persistence** | SQLite (`data/platform.db`) with foreign-key cascading and SHA-256 duplicate tracking |
| **LLM Integrations** | Offline grounded `ContextAwareMockLLMClient` (`mock`), plus `gemini`, `ollama`, `grok`, `anthropic` via `LLMClient` |
| **Testing** | Python `unittest`, FastAPI `TestClient`, unified test runner (`scripts/run_all_tests.py`) |

---

## 4. System Architecture

```mermaid
flowchart TB
    UI["Enterprise SaaS Frontend (frontend/index.html, style.css, app.js)<br/>Dashboard | Workspace | Project Insights | Documentation | Project Health | Risk Analysis | Settings<br/>+ Floating Project AI Assistant"]
    API["FastAPI REST API (backend/app/api/server.py)"]
    DB[("Persistent SQLite DB<br/>(data/platform.db)")]
    VDB[("Persistent ChromaDB<br/>(chroma_db/)")]

    subgraph RAG["Option A Ingestion & Isolated RAG Pipeline"]
        STG["Temp Upload Staging<br/>(data/tmp_uploads/) + SHA-256 Check"] --> LDR["DocumentLoader<br/>(PDF [Page N], DOCX, CSV, TXT)"]
        LDR --> CHK["DocumentChunker<br/>(400 chars / 80 overlap)"]
        CHK --> EMB["EmbeddingGenerator<br/>(all-MiniLM-L6-v2)"]
        EMB --> VDB
        VDB --> VER["Verify Chunks & Retrieval<br/>-> Delete Temp File on Success"]
    end

    subgraph AGENTS["Multi-Agent & Intelligence Layer"]
        RET["Document-Diverse Retriever<br/>(where project_id = id)"]
        SCP["ScopeExtractionAgent"]
        RSK["RiskDetectionAgent"]
        BLK["BlockerActionAgent"]
        ORC["AgentOrchestrator"]
        DOC["DocumentationGenerationAgent"]
        HLT["5-Dimension Health Engine"]
        CHT["ProjectChatAgent"]
    end

    UI <--> API
    API <--> DB
    API --> STG
    VER --> DB
    VDB --> RET
    RET --> SCP & RSK & BLK & DOC & CHT
    SCP & RSK & BLK --> ORC
    ORC --> HLT
    ORC & DOC & HLT & CHT --> DB
```

---

## 5. Multi-Agent Architecture & Agent Responsibilities

All agents inherit from `BaseAgent` ([`base_agent.py`](backend/app/agents/base_agent.py)), share `project_id`-filtered multi-angle retrieval, validate outputs via Pydantic v2 schemas, and communicate exclusively through `LLMClient` ([`llm_client.py`](backend/app/core/llm_client.py)):

1. **`ScopeExtractionAgent`** ([`scope_agent.py`](backend/app/agents/scope_agent.py))
   * Extracts `project_name`, `project_goal`, `in_scope` requirements, `out_of_scope` boundaries, `deliverables` (title, description, owner, due date, status), `milestones`, and `roles_and_responsibilities`.
   * Prohibits inventing team members, dates, or marking tasks complete without explicit document evidence.
2. **`RiskDetectionAgent`** ([`risk_agent.py`](backend/app/agents/risk_agent.py))
   * Extracts technical, schedule, resource, operational, and dependency risks (`risk_id`, `title`, `category`, `severity`, `probability`, `impact`, `mitigation_plan`) alongside a `DeliveryForecast` (`overall_risk_level`, `delivery_confidence`, `schedule_threats`, `dependency_gaps`, `key_recommendations`).
3. **`BlockerActionAgent`** ([`blocker_agent.py`](backend/app/agents/blocker_agent.py))
   * Identifies active blockers (`BLK-*`), pending leadership decisions (`DEC-*`), and concrete action items with assignees, deadlines, priorities, and completion status.
4. **`AgentOrchestrator`** ([`orchestrator.py`](backend/app/agents/orchestrator.py))
   * Executes Scope -> Risk -> Blocker sequentially, aggregates `missing_or_unclear_requirements` and `progress_insights`, invokes the 5-dimension health scorer, and returns `ProjectIntelligenceDossier`.
5. **`DocumentationGenerationAgent`** ([`doc_gen_agent.py`](backend/app/agents/doc_gen_agent.py))
   * Produces structured User Stories, Formal Risk Registers, and Action Items grounded in agent outputs + supplemental RAG context.
6. **`ProjectChatAgent`** ([`chat_agent.py`](backend/app/agents/chat_agent.py))
   * Handles natural-language Q&A strictly from the active project's indexed knowledge base and saved project summary.

---

## 6. RAG Pipeline & Document Ingestion Workflow

1. **Multi-Format Parsing (`DocumentLoader` — [`document_loader.py`](backend/app/ingestion/document_loader.py)):**
   * **PDF:** Extracts page text via `pypdf` and annotates page headers (`[Page N]`) for traceable citations.
   * **DOCX:** Extracts both body paragraphs and table cells (` | ` separated) via `python-docx`.
   * **CSV:** Serializes rows into structured `Row N: col: val, ...` records via `pandas`.
   * **TXT:** Reads UTF-8 text with Latin-1 fallback.
2. **Sliding-Window Chunking (`DocumentChunker` — [`chunker.py`](backend/app/rag/chunker.py)):**
   * Splits text into `400`-character windows with `80`-character overlap aligned to natural boundaries (`\n\n`, `\n`, `. `, ` `).
   * Assigns globally collision-free vector IDs: `{project_id}__{doc_id}__{filename}_chunk_{chunk_index}`.
3. **Dense Local Embeddings (`EmbeddingGenerator` — [`embedder.py`](backend/app/rag/embedder.py)):**
   * Computes `384`-dimensional unit-normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2` locally on CPU.
4. **Vector Storage & Document-Diverse Retrieval (`VectorStore` — [`vector_store.py`](backend/app/rag/vector_store.py), `Retriever` — [`retriever.py`](backend/app/rag/retriever.py)):**
   * Upserts embeddings and primitive-sanitized metadata into persistent ChromaDB (`chroma_db/`).
   * `Retriever.retrieve_many()` enforces `where={"project_id": project_id}` and reserves at least one top-matching chunk per distinct document before filling remaining slots by highest cosine similarity—preventing long documents from crowding out concise newly uploaded meeting notes.

---

## 7. Multi-Project Isolation & Option A Storage Behavior

### Project Isolation
* Every SQLite row in `documents`, `analyses`, `generated_docs`, `health_reports`, and `chat_messages` keys on `project_id` with `ON DELETE CASCADE`.
* Every ChromaDB vector stores `project_id` in metadata; every query executes `Retriever.build_where(project_id, file_types)` so documents uploaded to **Project A** can never appear in **Project B** analyses, generated docs, health scores, or assistant responses.

### Option A Temporary Storage & Deduplication ([`server.py`](backend/app/api/server.py), [`rag_service.py`](backend/app/services/rag_service.py))
1. Uploaded files stream to temporary staging (`data/tmp_uploads/{project_id}/{doc_id}__{filename}`) while computing a **SHA-256 `content_hash`**.
2. If an indexed document in the same project already shares that hash, duplicate processing is skipped (`HTTP 409` when all batch files are duplicates, or skipped cleanly in mixed batches).
3. `RAGPipeline.process_file(..., verify_indexing=True)` extracts text (rejecting empty text), embeds, upserts, and verifies both `get_by_id` persistence and filtered retrieval in ChromaDB.
4. **On verification success:** the original staged file is deleted automatically while metadata and vectors remain persistent across restarts.
5. **On failure:** the staged file is retained on disk and recorded with `status="failed"` for inspection.

---

## 8. Documentation Generation Agent

Implemented in [`doc_gen_agent.py`](backend/app/agents/doc_gen_agent.py) (`POST /api/projects/{project_id}/documentation/generate`):

* **User Stories (`US-*`):** `user_role`, `user_story`, `acceptance_criteria`, `priority`, and resolved `source_evidence`.
* **Risk Register (`RSK-*`):** `risk_description`, `risk_category`, `probability`, `impact`, `severity`, `mitigation_strategy`, `responsible_person` (`null` when unmentioned), and `source_evidence`.
* **Action Items (`ACT-*`):** `action_description`, `assigned_person`, `priority`, `due_date`, `status`, linked `related_blocker`, and `source_evidence`.
* Supports full **Regeneration (`?regenerate=true`)** after incremental document uploads, plus **Export MD** and **Export JSON** from the Documentation view.

---

## 9. Five-Dimensional Project Health Scoring

Implemented in [`health_scoring.py`](backend/app/services/health_scoring.py), producing a deterministic **0–100** score across **5 equal-weight (`0.20`) dimensions**:

| Dimension | Signals Evaluated |
| :--- | :--- |
| **1. Scope Clarity** | Presence of documented goal, in-scope requirements, deliverables, and owner/date completeness |
| **2. Timeline Health** | Milestone presence, `schedule_threats`, overdue tasks / delayed milestones, and delivery confidence |
| **3. Risk Level** | Number and severity (`Critical`, `High`, `Medium`, `Low`) of risks and mitigation coverage |
| **4. Blocker Status** | Active blockers by severity and unresolved pending decisions |
| **5. Action Item Progress** | Completion ratio, blocked items, overdue tasks, and ownership assignment |

* **Thresholds:** `80–100` = **Healthy** | `60–79` = **Needs Attention** | `0–59` = **At Risk**.
* Every dimension includes an explicit explanation, evidence bullets, and actionable recommendations; absent optional fields never trigger punitive zero scores.

---

## 10. Floating Project AI Assistant

Accessible from a persistent bottom-right launcher (`#floatingAssistantRoot`) on every screen:

* **Project-Scoped Context:** Automatically binds to the active project (`project_id` retrieval + enriched project dossier summary of deliverables, risks, blockers, pending actions, and recommendations) and persists chat history per project in SQLite.
* **Structured Answers & Honesty:** Status/readiness queries return structured **Project Status**, **Evidence**, **Identified Issues**, and **Recommendation** blocks with `[S#]` source references; unsupported topics explicitly state missing evidence instead of guessing.
* **Multiline & Rich Formatting:** Supports multiline `<textarea>` input (`Enter` to send, `Shift+Enter` for newline), XSS-safe Markdown rendering (headings, bold labels, bullet lists), clear/minimize/close controls, suggested starter prompts, Light/Dark themes, and user-readable API error notices.

---

## 11. Milestone-Wise Implementation Summary (Milestones 1–4)

| Milestone | Scope & Verified Deliverables |
| :--- | :--- |
| **Milestone 1** | Multi-format ingestion (`PDF`, `DOCX`, `CSV`, `TXT`), sliding-window `DocumentChunker`, local `all-MiniLM-L6-v2` embeddings, persistent ChromaDB `VectorStore` & initial RAG pipeline. |
| **Milestone 2** | Multi-project `project_id` isolation, multi-query `Retriever` (`[S1]`/`[S2]` citations), provider-independent `LLMClient`, `ScopeExtractionAgent`, `RiskDetectionAgent`, `BlockerActionAgent`, and `AgentOrchestrator`. |
| **Milestone 3** | Option A temporary upload cleanup & verification, SQLite persistence (`database.py`), `DocumentationGenerationAgent`, 5-dimension `health_scoring.py`, `ProjectChatAgent` + floating assistant, and multi-project SaaS frontend. |
| **Milestone 4** | LLM rate-limit/timeout/auth error propagation without silent mock fallback (`llm_client.py`, `server.py`), SHA-256 duplicate-upload prevention (`409`), PDF `[Page N]` extraction, document-diverse RAG retrieval, enriched chat `project_summary`, grounded mock task-routing fix, and full **7-view Deep-Navy Sidebar Light/Dark SaaS UI** (**Dashboard**, **Workspace**, **Project Insights**, **Documentation**, **Project Health**, **Risk Analysis**, **Settings**). |

---

## 12. Project Directory Structure

```text
Project/
├── .env.example                     # Safe environment configuration template
├── .gitignore                       # Ignores venv, caches, .env, chroma_db, and runtime DBs
├── main.py                          # Application web server entry-point (Uvicorn/FastAPI)
├── requirements.txt                 # Python dependencies
├── README.md                        # Complete project & evaluation documentation
├── backend/
│   └── app/
│       ├── core/
│       │   ├── config.py            # Paths, RAG parameters, and LLM settings
│       │   ├── database.py          # SQLite persistence & SHA-256 duplicate lookup
│       │   └── llm_client.py        # Multi-provider LLM client + HTTP error classification
│       ├── ingestion/
│       │   └── document_loader.py   # Loaders for PDF ([Page N]), DOCX, CSV, TXT
│       ├── rag/
│       │   ├── chunker.py           # Overlapping sliding-window DocumentChunker
│       │   ├── embedder.py          # Local SentenceTransformer (all-MiniLM-L6-v2)
│       │   ├── vector_store.py      # Persistent ChromaDB wrapper with metadata filtering
│       │   └── retriever.py         # Document-diverse multi-query Retriever + [S#] context
│       ├── agents/
│       │   ├── base_agent.py        # Shared context retrieval base class
│       │   ├── scope_agent.py       # Scope & Deliverable Extraction Agent
│       │   ├── risk_agent.py        # Risk Detection & Delivery Forecasting Agent
│       │   ├── blocker_agent.py     # Blocker & Action Item Identification Agent
│       │   ├── doc_gen_agent.py     # Documentation Generation Agent
│       │   ├── chat_agent.py        # Project-Specific Conversational RAG Assistant
│       │   └── orchestrator.py      # Multi-agent orchestration & missing-requirement checks
│       ├── services/
│       │   ├── rag_service.py       # RAGPipeline with Option A indexing verification
│       │   ├── health_scoring.py    # 5-dimension deterministic health scoring engine
│       │   └── context_mock_llm.py  # Grounded offline mock LLM synced to retrieved context
│       └── api/
│           └── server.py            # FastAPI REST endpoints & static frontend server
├── frontend/
│   ├── index.html                   # 7-view SaaS UI + Floating Project AI Assistant
│   ├── style.css                    # Light/Dark enterprise theme & responsive sidebar CSS
│   └── app.js                       # Multi-project workflows, charts, upload & assistant logic
├── data/
│   ├── sample_documents/            # 4 official sample files (PDF, DOCX, CSV, TXT)
│   └── uploaded_project_documents/  # 5 multi-format project evaluation documents
├── docs/
│   ├── README.md                    # Documentation index
│   ├── screenshots/                 # Captured application screenshots (01–10)
│   ├── testing_docs/                # QA & Unit Test reports
│   └── submission_docs/             # Agile & Sprint backlog artifacts
├── scripts/
│   ├── run_all_tests.py             # Unified 18-suite test runner
│   ├── run_demo.py                  # Milestone 1 RAG pipeline demo
│   ├── run_agents_demo.py           # Milestone 2 multi-agent console demo
│   ├── verify_pipeline.py           # End-to-end pipeline verification script
│   ├── generate_samples.py          # Sample documents generator
│   └── check_llm.py                 # Live LLM connectivity diagnostic
└── tests/                           # 18 automated unit & E2E test suites
```

---

## 13. Installation & Execution (Windows)

### Prerequisites
* **Python 3.11+** (tested on **Python 3.13**)
* Windows PowerShell or Command Prompt

### Setup Instructions

```powershell
# 1. Clone the repository and enter the project directory
git clone <your-repository-url>
cd Project

# 2. Create and activate a Python virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
Copy-Item .env.example .env
# Edit .env if you want to connect Gemini, Ollama, Grok, or Anthropic
# Default LLM_PROVIDER=mock runs offline using retrieved document context
```

### Launching the Application

```powershell
python main.py
```

* **Web Application:** Open [http://localhost:8000/](http://localhost:8000/)
* **Interactive Swagger API Docs:** Open [http://localhost:8000/docs](http://localhost:8000/docs)

### CLI Demos & Diagnostics

```powershell
python scripts/run_demo.py         # Milestone 1 RAG pipeline demo
python scripts/run_agents_demo.py  # Milestone 2 multi-agent console demo
python scripts/check_llm.py        # Test LLM provider connectivity from .env
python scripts/run_all_tests.py    # Run all 18 automated unit & E2E test suites
```

---

## 14. Environment Configuration (`.env.example`)

Copy `.env.example` to `.env` (never commit `.env` to GitHub):

| Variable | Description | Default |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | Target provider: `mock` \| `gemini` \| `ollama` \| `grok` \| `anthropic` | `mock` |
| `GEMINI_API_KEY` | Google Gemini API key (only needed when `LLM_PROVIDER=gemini`) | empty |
| `ANTHROPIC_API_KEY` | Anthropic Claude API key (only needed when `LLM_PROVIDER=anthropic`) | empty |
| `GROK_API_KEY` | xAI Grok API key (only needed when `LLM_PROVIDER=grok`) | empty |
| `LLM_MODEL` | Optional model override (blank uses `DEFAULT_MODELS` in `config.py`) | empty |
| `OLLAMA_URL` | Local Ollama endpoint (only used when `LLM_PROVIDER=ollama`) | `http://localhost:11434` |
| `LLM_MAX_TOKENS` | Max output token budget | `4096` |
| `LLM_TIMEOUT_SECONDS` | HTTP timeout for upstream LLM requests | `120` |

> **Note on Provider Errors:** When a hosted provider (`gemini`, `grok`, `anthropic`) is configured without a valid key or hits rate limits (`429`), timeout (`504`), or connection errors (`503`), the API explicitly surfaces those errors rather than silently falling back to mock output.

---

## 15. REST API Documentation

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /api/status` | System health, indexed chunk count, project count, and active LLM config |
| `GET /api/projects` | List all projects with document counts, vector counts, and health summary |
| `POST /api/projects` | Create a new project (`name`, optional `description`) |
| `GET /api/projects/{project_id}` | Fetch project details, documents, saved analysis, docs, and health report |
| `DELETE /api/projects/{project_id}` | Cascade-delete a project, its SQLite records, and its ChromaDB vectors |
| `GET /api/projects/{project_id}/documents` | List project-scoped documents and vector count |
| `POST /api/projects/{project_id}/upload` | Upload up to 6 documents with SHA-256 duplicate checks & Option A cleanup |
| `DELETE /api/projects/{project_id}/documents/{doc_id}` | Delete a single document record and its ChromaDB chunks |
| `POST /api/projects/{project_id}/analyze` | Run Scope, Risk, Blocker agents & 5-dimension Health Scoring |
| `GET /api/projects/{project_id}/analysis` | Retrieve saved `ProjectIntelligenceDossier` |
| `POST /api/projects/{project_id}/documentation/generate` | Generate or regenerate (`?regenerate=true`) User Stories, Risk Register, Action Items |
| `GET /api/projects/{project_id}/documentation` | Retrieve saved generated documentation |
| `POST /api/projects/{project_id}/health` | Calculate or recalculate (`?reanalyze=true`) 5-dimension health report |
| `GET /api/projects/{project_id}/health` | Retrieve saved 5-dimension health report |
| `GET /api/projects/{project_id}/chat` | Fetch project-specific assistant conversation history |
| `POST /api/projects/{project_id}/chat` | Ask a question grounded strictly in the project's indexed documents |
| `DELETE /api/projects/{project_id}/chat` | Clear conversation history for the project |
| `POST /api/upload`, `POST /api/analyze` | Legacy Milestone 1 & 2 compatible endpoints |

---

## 16. Automated Testing Methodology & Results

Testing combines isolated `unittest` module tests, FastAPI `TestClient` integration suites (with temporary SQLite/ChromaDB directories so production data stays untouched), and end-to-end validation covering multi-format uploads, cross-project isolation, incremental document updates, missing-evidence refusal, and `429` error handling (`18/18` suites passing via `python -u scripts/run_all_tests.py`):

| # | Test Suite | Verified Coverage | Status |
| :---: | :--- | :--- | :---: |
| 1 | `tests/test_ingestion.py` | PDF, DOCX, CSV, TXT extraction & metadata | **PASS** |
| 2 | `tests/test_chunking.py` | Sliding window, overlap & boundary preservation | **PASS** |
| 3 | `tests/test_embeddings.py` | `all-MiniLM-L6-v2` 384-D unit-normalized embeddings | **PASS** |
| 4 | `tests/test_vector_store.py` | ChromaDB persistence & cosine similarity search | **PASS** |
| 5 | `tests/test_project_id.py` | `project_id` metadata isolation in ChromaDB | **PASS** |
| 6 | `tests/test_retriever.py` | Multi-query merging, file-type filters, `[S1]` citations | **PASS** |
| 7 | `tests/test_llm_client.py` | Provider client routing, JSON extraction & error handling | **PASS** |
| 8 | `tests/test_scope_agent.py` | Scope, deliverables & milestone extraction | **PASS** |
| 9 | `tests/test_risk_agent.py` | Risk detection & delivery forecasting | **PASS** |
| 10 | `tests/test_blocker_agent.py` | Blockers, pending decisions & action items | **PASS** |
| 11 | `tests/test_agent_orchestrator.py` | Multi-agent dossier orchestration & scoring | **PASS** |
| 12 | `tests/test_api.py` | FastAPI endpoints, UI static routes & Floating Assistant DOM | **PASS** |
| 13 | `tests/test_multi_project_platform.py` | Multi-project CRUD, separation, agents & chat isolation | **PASS** |
| 14 | `tests/test_option_a_storage.py` | Option A temp cleanup, failure retention, 6-file cap & restart | **PASS** |
| 15 | `tests/test_doc_gen_agent.py` | Documentation Generation Agent & `?regenerate=true` | **PASS** |
| 16 | `tests/test_health_scoring.py` | 5-dimension scoring thresholds (`80-100`/`60-79`/`0-59`) & penalties | **PASS** |
| 17 | `tests/test_chat_assistant.py` | Executive queries, `[S#]` citations & missing-evidence honesty | **PASS** |
| 18 | `tests/test_milestone4_e2e.py` | Full PDF/DOCX/CSV/TXT E2E, `409` deduplication, incremental upload, `429` error check | **PASS** |

---

## 17. Application Screenshots

All screenshots below were captured from the running FastAPI application using the official project sample documents and the offline `mock` LLM provider. They demonstrate the application's interface, document ingestion workflow, multi-agent analysis views, project health assessment, generated documentation, and AI assistant interactions.

**Note:** AI-generated outputs shown in these screenshots were produced using the context-grounded mock provider, not a live external LLM API.

### Dashboard Overview & Risk Analysis (Light & Dark Themes)
| Dashboard Landing Page | Dedicated Risk Analysis (Dark Theme) |
| :---: | :---: |
| ![Dashboard Overview](docs/screenshots/09_dashboard_overview.png) | ![Risk Analysis Dark Theme](docs/screenshots/10_risk_analysis_dark_theme.png) |

### Project Workspace & Multi-Document Upload
| Project Workspace | Multi-Document Upload Queue |
| :---: | :---: |
| ![Project Workspace](docs/screenshots/01_project_workspace.png) | ![Multi-Document Upload](docs/screenshots/08_multi_document_upload.png) |

### Project Insights (Scope, Risk Intelligence, Blockers & Actions)
| Scope & Deliverables | Risk Intelligence |
| :---: | :---: |
| ![Scope and Deliverables](docs/screenshots/02_insights_scope_deliverables.png) | ![Risk Intelligence](docs/screenshots/03_insights_risk_intelligence.png) |

| Blockers & Action Items | Generated Documentation |
| :---: | :---: |
| ![Blockers and Actions](docs/screenshots/04_insights_blockers_actions.png) | ![Generated Documentation](docs/screenshots/05_generated_documentation.png) |

### Project Health & Floating Project AI Assistant
| 5-Dimension Project Health | Floating Project AI Assistant |
| :---: | :---: |
| ![Project Health](docs/screenshots/06_project_health.png) | ![Floating AI Assistant](docs/screenshots/07_floating_ai_assistant.png) |

---

## 18. Sample Input Documents

1. **`data/sample_documents/`** (used automatically by CLI demos and Milestone 1 tests):
   * `sample_architecture_brief.pdf` — Technical architecture overview & multi-tier design brief
   * `sample_project_charter.docx` — Charter goals, deliverables, and module responsibility matrix
   * `sample_risk_register.csv` — Tabular risk IDs, categories, severity levels, and mitigations
   * `sample_project_overview.txt` — Milestone summary and project overview
2. **`data/uploaded_project_documents/`** (rich multi-format evaluation set ready for UI testing):
   * `01_Project_Charter_and_Proposal.pdf`
   * `02_Software_Requirements_Specification.docx`
   * `03_Agile_Sprint_Plan_and_Product_Backlog.csv`
   * `04_Meeting_Minutes_and_Decision_Log.txt`
   * `05_Project_Status_Report_and_Risk_Register.docx`

---

## 19. Submission & QA Documentation Index

See [`docs/README.md`](docs/README.md) for the complete index:
* **Testing & Defect Reports:** [`docs/testing_docs/`](docs/testing_docs/) (includes `Unit_Test_Plan_v0.1.xlsx`)
* **Agile & Backlog Deliverables:** [`docs/submission_docs/`](docs/submission_docs/)
* **Screenshots:** [`docs/screenshots/`](docs/screenshots/)

---

## 20. Limitations & Future Enhancements

### Current Verified Limitations
* **Live Hosted LLM Quotas:** Live cloud execution with `LLM_PROVIDER=gemini` depends on external API key quota availability (free-tier limits can return HTTP `429`); offline demos work cleanly via `LLM_PROVIDER=mock` or local `ollama`.
* **Raw Binary Preview Post-Option-A:** Because Option A intentionally deletes temporary staged files once verified in ChromaDB, the Document Library inspects extracted metadata, sizes, and section counts rather than rendering raw original PDF/DOCX binaries inline.
* **Single-User Local Workspace:** Designed for single-team local evaluation without user authentication or role-based access control.

### Planned Future Enhancements
* Role-based authentication (`US-12`) for multi-user team collaboration.
* Scheduled risk monitoring alerts (`US-13`) and formatted PDF/Excel executive report exports (`US-14`).

---

## 21. Contributors

* **Vaishnavi** (`Vaishnavi2005m`) — Project Architecture, Backend RAG & Multi-Agent Pipeline, Frontend SaaS UI, Testing, and Internship Documentation (*Infosys Springboard Virtual Internship 7.0*).
