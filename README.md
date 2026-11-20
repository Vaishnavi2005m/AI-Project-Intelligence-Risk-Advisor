# AI Project Intelligence & Risk Advisor
## Infosys Springboard Virtual Internship 7.0 - Milestone 1

### Overview
This project completes **Milestone 1** for the **AI Project Intelligence & Risk Advisor** platform in strict adherence to official internship requirements:

1. **Document Ingestion Module (Task 3)**:
   - Modular loaders for exactly 4 formats: **PDF**, **DOCX**, **CSV**, and **Plain Text (TXT)**.
   - Preserves source file metadata (filename, absolute path, format, page/row counts, character counts).
2. **RAG Pipeline (Task 4)**:
   - **Document Chunking**: Configurable `chunk_size` and `chunk_overlap` with natural boundary preservation and complete source lineage tracking.
   - **Embedding Generation**: Local, open-source sentence transformer embeddings (`sentence-transformers/all-MiniLM-L6-v2`) generating 384-dimensional dense vectors with unit $L_2$ normalization.
   - **Vector Store Indexing**: ChromaDB vector database (`chromadb`) supporting persistent local storage, cosine similarity indexing, and metadata-scoped querying.
3. **End-to-End Workflow Integration (Step 6)**:
   - `Document Upload -> Text Extraction -> Chunking -> Embedding Generation -> Vector Store Indexing`.

---

### Project Structure
```text
Project/
├── .env.example                     # Environment variables template
├── .gitignore                       # Git ignore specifications
├── requirements.txt                 # Project dependencies
├── README.md                        # Project documentation
├── PROJECT_GUIDE.md                 # Detailed execution and GitHub guide
├── backend/
│   └── app/
│       ├── __init__.py              # Empty init to avoid circular imports
│       ├── core/
│       │   ├── __init__.py
│       │   └── config.py            # Central project configurations
│       ├── ingestion/
│       │   ├── __init__.py
│       │   └── document_loader.py   # Loaders for PDF, DOCX, CSV, TXT
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── chunker.py           # DocumentChunker & TextChunk
│       │   ├── embedder.py          # EmbeddingGenerator (SentenceTransformer)
│       │   └── vector_store.py      # VectorStore (ChromaDB)
│       └── services/
│           ├── __init__.py
│           └── rag_service.py       # End-to-end RAGPipeline service
├── data/
│   └── sample_documents/            # Sample test files (.pdf, .docx, .csv, .txt)
├── docs/
│   └── milestone-1/                 # Documentation directory
├── scripts/
│   ├── generate_samples.py          # Synthetic test document generator
│   ├── run_demo.py                  # Integrated pipeline demonstration
│   └── verify_pipeline.py           # End-to-end pipeline verification
├── tests/
│   ├── test_ingestion.py            # Task 3 ingestion verification script
│   ├── test_chunking.py             # Task 4 chunking verification script
│   ├── test_embeddings.py           # Task 4 embedding verification script
│   └── test_vector_store.py         # Task 4 vector store verification script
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

#### 1. Execute the Complete Integrated Pipeline Demonstration
Runs the full workflow across all 4 document formats and performs sample semantic retrieval queries:
```powershell
python scripts/run_demo.py
```

#### 2. Run Individual Verification Tests
Each component has its own verification script:
- **Document Ingestion (Task 3)**:
  ```powershell
  python tests/test_ingestion.py
  ```
- **Document Chunking (Task 4)**:
  ```powershell
  python tests/test_chunking.py
  ```
- **Embedding Generation (Task 4)**:
  ```powershell
  python tests/test_embeddings.py
  ```
- **Vector Store Indexing (Task 4)**:
  ```powershell
  python tests/test_vector_store.py
  ```
- **Full End-to-End Pipeline Verification**:
  ```powershell
  python scripts/verify_pipeline.py
  ```
