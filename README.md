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
├── .gitignore
├── requirements.txt
├── README.md
├── main.py                          # Integrated pipeline demonstration
├── src/
│   ├── __init__.py                  # Root package exports
│   ├── pipeline.py                  # End-to-end RAGPipeline coordinator
│   ├── generate_samples.py          # Synthetic test document generator
│   ├── verify_ingestion.py          # Task 3 ingestion verification script
│   ├── verify_chunker.py            # Task 4 chunking verification script
│   ├── verify_embedder.py           # Task 4 embedding verification script
│   ├── verify_integration.py        # Task 4 & Step 6 end-to-end verification
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── document_loader.py       # Loaders for PDF, DOCX, CSV, TXT
│   └── rag/
│       ├── __init__.py
│       ├── chunker.py               # DocumentChunker & TextChunk
│       ├── embedder.py              # EmbeddingGenerator (SentenceTransformer)
│       └── vector_store.py          # VectorStore (ChromaDB)
└── data/
    └── sample_documents/            # Sample test files (.pdf, .docx, .csv, .txt)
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

#### 1. Execute the Complete Integrated Pipeline Demonstration
Runs the full workflow across all 4 document formats and performs sample semantic retrieval queries:
```powershell
python main.py
```

#### 2. Run Individual Verification Tests
Each module has its own independent verification suite:
- **Document Ingestion (Task 3)**:
  ```powershell
  python src/verify_ingestion.py
  ```
- **Document Chunking (Task 4)**:
  ```powershell
  python src/verify_chunker.py
  ```
- **Embedding Generation (Task 4)**:
  ```powershell
  python src/verify_embedder.py
  ```
- **Vector Store Indexing (Task 4)**:
  ```powershell
  python src/verify_vector_store.py
  ```
- **Full Integration (Step 6)**:
  ```powershell
  python src/verify_integration.py
  ```
