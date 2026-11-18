# AI Project Intelligence & Risk Advisor
## Infosys Springboard Virtual Internship 7.0 - Milestone 1

### Overview
This project implements the foundation of the AI Project Intelligence & Risk Advisor platform for Milestone 1:
1. **Document Ingestion Module**: Modular loaders to extract text and metadata from 4 formats:
   - PDF (`pypdf`)
   - Word Documents (`python-docx`)
   - Structured tabular data (`pandas` for CSV)
   - Plain text (`txt`)
2. **RAG Pipeline**:
   - **Document Chunking**: Configurable chunk size and overlap while preserving source metadata.
   - **Embedding Generation**: Open-source, local sentence transformer embeddings (`sentence-transformers`).
   - **Vector Store Indexing**: Local vector persistence and similarity retrieval with `ChromaDB`.

---

### Project Structure
```text
Project/
├── .gitignore
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   └── document_loader.py
│   └── rag/
│       ├── __init__.py
│       ├── chunker.py
│       ├── embedder.py
│       └── vector_store.py
└── data/
    └── sample_documents/
```

---

### Environment Setup
1. **Create and activate virtual environment**:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
