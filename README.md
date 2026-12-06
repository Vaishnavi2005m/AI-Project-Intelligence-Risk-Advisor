# AI Project Intelligence & Risk Advisor
## Infosys Springboard Virtual Internship 7.0 (Milestone 1 & 2)

### Overview
This project delivers **Milestone 1 & 2** for the **AI Project Intelligence & Risk Advisor** platform in strict adherence to official internship requirements:

1. **Document Ingestion Module (Milestone 1 - Task 3)**:
   - Modular loaders for exactly 4 formats: **PDF**, **DOCX**, **CSV**, and **Plain Text (TXT)**.
   - Preserves source file metadata (filename, absolute path, format, page/row counts, character counts).
2. **RAG Pipeline (Milestone 1 - Task 4)**:
   - **Document Chunking**: Configurable `chunk_size` (400) and `chunk_overlap` (80) with natural boundary preservation and complete source lineage tracking.
   - **Embedding Generation**: Local, open-source sentence transformer embeddings (`sentence-transformers/all-MiniLM-L6-v2`) generating 384-dimensional dense vectors with unit $L_2$ normalization.
   - **Vector Store Indexing**: ChromaDB vector database (`chromadb`) supporting persistent local storage, cosine similarity indexing (`hnsw:space: cosine`), and multi-project metadata isolation.
3. **Multi-Agent Intelligence Pipeline (Milestone 2)**:
   - **Scope and Deliverable Extraction Agent** (`ScopeExtractionAgent`): Identifies project goals, in-scope requirements, out-of-scope boundaries, deliverables with owners/due dates, and milestones.
   - **Risk Detection and Delivery Forecasting Agent** (`RiskDetectionAgent`): Detects technical bottlenecks, latency SLA breaches, and delivery challenges; computes severity, probability, and grounded mitigations.
   - **Blocker and Action Item Identification Agent** (`BlockerActionAgent`): Extracts active blockers, pending technical decisions, and assigned action items with deadlines from meeting notes and sprint updates.
   - **Agent Orchestrator** (`AgentOrchestrator`): Coordinates sequential execution across all agents to compile a unified **`ProjectIntelligenceDossier`** with complete source citation audit trails (`[S1]`, `[S2]`).
4. **Multi-Provider LLM Engine**:
   - Pluggable `LLMClient` supporting **Grok (xAI)**, **Ollama (local open-source)**, **Anthropic Claude**, and an offline **Mock** provider.
5. **Interactive Web Application & REST API**:
   - Single-page drag-and-drop document upload portal (`frontend/index.html`).
   - FastAPI backend server (`main.py`) exposing `POST /api/upload`, `GET /api/status`, `POST /api/analyze`, and interactive Swagger docs at `/docs`.

---

### Project Structure
```text
Project/
├── .env.example                     # Environment variables template
├── .env                             # Private configuration (Grok / Ollama / Claude)
├── .gitignore                       # Git ignore specifications
├── requirements.txt                 # Project dependencies
├── README.md                        # Project documentation
├── PROJECT_GUIDE.md                 # Detailed execution and GitHub guide
├── main.py                          # Application launcher (starts web server)
├── backend/
│   └── app/
│       ├── __init__.py
│       ├── core/
│       │   ├── config.py            # Central configurations & default parameters
│       │   └── llm_client.py        # Unified LLM engine (Grok, Ollama, Claude, Mock)
│       ├── ingestion/
│       │   └── document_loader.py   # Loaders for PDF, DOCX, CSV, TXT
│       ├── rag/
│       │   ├── chunker.py           # DocumentChunker & TextChunk
│       │   ├── embedder.py          # EmbeddingGenerator (SentenceTransformer)
│       │   ├── vector_store.py      # VectorStore (ChromaDB)
│       │   └── retriever.py         # Semantic search with citation tracking
│       ├── agents/
│       │   ├── base_agent.py        # BaseAgent with context assembly
│       │   ├── scope_agent.py       # Scope & Deliverable Extraction Agent
│       │   ├── risk_agent.py        # Risk Detection & Delivery Forecasting Agent
│       │   ├── blocker_agent.py     # Blocker & Action Item Agent
│       │   └── orchestrator.py      # Multi-Agent Orchestrator
│       ├── api/
│       │   └── server.py            # FastAPI REST server & static file host
│       └── services/
│           └── rag_service.py       # Integrated RAG pipeline service
├── frontend/
│   ├── index.html                   # Document upload web portal
│   ├── style.css                    # Professional responsive stylesheet
│   └── app.js                       # Upload controller with real-time stats
├── data/
│   ├── sample_documents/            # Sample test files (.pdf, .docx, .csv, .txt)
│   └── uploads/                     # User uploaded files (isolated by project)
├── docs/
│   ├── BEGINNER_PROJECT_GUIDE.md    # Comprehensive architectural beginner guide
│   └── milestone-1/                 # Submission reports & documentation
├── scripts/
│   ├── run_all_tests.py             # Unified test runner (12/12 suites)
│   ├── run_agents_demo.py           # Multi-agent console demonstration
│   ├── run_demo.py                  # Milestone 1 RAG pipeline demonstration
│   ├── verify_pipeline.py           # End-to-end integration verification
│   ├── generate_samples.py          # Synthetic sample document generator
│   └── check_llm.py                 # LLM provider connectivity check
├── tests/                           # 12 automated unit and integration test suites
└── chroma_db/                       # Local persistent ChromaDB storage
```

---

### Setup & Installation

1. **Activate the virtual environment**:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

---

### Running the Project

All commands should be executed from the project root directory:

#### 1. Start the Interactive Web Server (Browser Upload Portal)
```powershell
python main.py
```
- **Upload Portal**: Open [http://localhost:8000/](http://localhost:8000/) in your browser.
- **Interactive API Documentation (Swagger)**: Available at [http://localhost:8000/docs](http://localhost:8000/docs).

#### 2. Run the Multi-Agent Intelligence Console Demo (Milestone 2)
```powershell
python scripts/run_agents_demo.py
```

#### 3. Run All 12 Automated Verification Tests
```powershell
python scripts/run_all_tests.py
```

#### 4. Check Your LLM Connection (Grok / Ollama / Claude)
```powershell
python scripts/check_llm.py
```

---

### Automated Verification Results (12/12 Passed)

| Test Suite | Focus Area | Status |
| :--- | :--- | :---: |
| `tests/test_ingestion.py` | PDF, DOCX, CSV, TXT extraction & metadata | **PASS** |
| `tests/test_chunking.py` | Sliding window, overlap, boundary preservation | **PASS** |
| `tests/test_embeddings.py` | Sentence Transformers, 384-dim, unit normalization | **PASS** |
| `tests/test_vector_store.py` | ChromaDB persistence, cosine indexing, nearest-neighbor | **PASS** |
| `tests/test_project_id.py` | Multi-project workspace isolation | **PASS** |
| `tests/test_llm_client.py` | Grok, Ollama, Anthropic, and Mock providers | **PASS** |
| `tests/test_retriever.py` | Multi-query merging, citations, file-type filters | **PASS** |
| `tests/test_scope_agent.py` | Scope, deliverables & milestone extraction | **PASS** |
| `tests/test_risk_agent.py` | Risk categorization & delivery forecasting | **PASS** |
| `tests/test_blocker_agent.py` | Blockers, decisions & action items | **PASS** |
| `tests/test_agent_orchestrator.py` | End-to-end multi-agent coordination | **PASS** |
| `tests/test_api.py` | Frontend serving, file uploads, & REST API | **PASS** |
