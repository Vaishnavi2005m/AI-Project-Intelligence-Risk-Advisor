# AI Project Intelligence & Risk Advisor
## Milestone 1: Complete Execution & GitHub Deployment Guide

---

## 1. Project Overview & Architecture

This project is built for **Milestone 1** of the **Infosys Springboard Virtual Internship 7.0**. It implements the foundational data ingestion and Retrieval-Augmented Generation (RAG) pipeline:

```text
[Document Upload] ──> [Text Extraction] ──> [Chunking] ──> [Embedding Generation] ──> [Vector Store Indexing]
(PDF, DOCX, CSV, TXT)     (Clean Text)       (Size + Overlap)   (all-MiniLM-L6-v2)          (ChromaDB)
```

### Core Components
- **Document Ingestion (`src/ingestion/`)**:
  - `pypdf` for PDF documents
  - `python-docx` for Word documents (.docx) including tables and paragraphs
  - `pandas` for CSV tabular data, converting rows into structured key-value descriptions
  - Standard Python I/O with UTF-8/Latin-1 decoding for plain text files (.txt)
- **Document Chunking (`src/rag/chunker.py`)**:
  - Sliding window chunking with configurable `chunk_size` and `chunk_overlap`
  - Intelligent sentence and natural boundary preservation
  - Complete source metadata and lineage preservation (`source`, `filename`, `file_type`, `chunk_id`, `chunk_index`, character spans)
- **Embedding Generation (`src/rag/embedder.py`)**:
  - Open-source, local Sentence-Transformers model (`all-MiniLM-L6-v2`)
  - Generates dense 384-dimensional embeddings
  - Normalized embeddings ($L_2 = 1.0$) for cosine similarity
  - Deterministic and zero-cost (no paid API keys required)
- **Vector Store Indexing (`src/rag/vector_store.py`)**:
  - Local, persistent storage with **ChromaDB** in `chroma_db/`
  - Cosine distance similarity indexing (`hnsw:space: cosine`)
  - Primitive metadata sanitization ensuring schema stability
  - Nearest-neighbor semantic retrieval with metadata filtering
- **Integrated Pipeline (`src/pipeline.py` & `main.py`)**:
  - End-to-end coordinator tying ingestion, chunking, embedding, and vector storage together

---

## 2. Prerequisites & System Requirements

Before running the project, ensure you have:
1. **Operating System**: Windows 10/11 (or macOS / Linux)
2. **Python**: Python 3.10 to 3.13 installed (verified working on Python 3.13)
   - Check with: `python --version`
3. **Git**: Git installed
   - Check with: `git --version`
4. **Shell**: Windows PowerShell or Command Prompt

---

## 3. Installation & Environment Setup

Follow these exact steps to set up your environment:

### Step 3.1: Open PowerShell in the Project Directory
Navigate to the project root folder:
```powershell
cd C:\Users\HP\OneDrive\Desktop\Springboard_Internship\Project
```

### Step 3.2: Activate the Virtual Environment
A virtual environment named `venv` is already created for this project. Activate it:

**On Windows PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```

> **Note on PowerShell Script Execution**:
> If PowerShell gives an error saying `running scripts is disabled on this system`, run this once:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then run `.\venv\Scripts\Activate.ps1` again.
>
> *(Alternatively, if using Command Prompt (cmd.exe): run `venv\Scripts\activate.bat`)*

When activated, you will see `(venv)` at the beginning of your terminal prompt.

### Step 3.3: Verify Installed Dependencies
All required dependencies are specified in `requirements.txt`:
- `pypdf>=5.0.0`
- `python-docx>=1.1.0`
- `pandas>=2.2.0`
- `sentence-transformers>=3.0.0`
- `chromadb>=0.5.0`

If you ever need to reinstall or install on another machine:
```powershell
pip install -r requirements.txt
```

---

## 4. How to Run the Project

### Option A: Run the Complete Integrated Pipeline Demonstration (Recommended)
This runs the full workflow from start to finish on sample files of all 4 formats and tests semantic queries:
```powershell
python main.py
```

**What it will output:**
1. Pipeline initialization details (model name, vector persistence directory, chunk settings).
2. Document processing across all 4 formats (`sample_architecture_brief.pdf`, `sample_project_charter.docx`, `sample_risk_register.csv`, `sample_project_overview.txt`).
3. Total chunks generated and indexed in ChromaDB.
4. Semantic search queries and top retrieved matches with similarity scores.
5. Summary statistics.

---

### Option B: Run Individual Component Verification Tests
Each module has its own independent verification script:

1. **Test Document Ingestion (Task 3)**:
   ```powershell
   python src/verify_ingestion.py
   ```
   *Verifies extraction from PDF, DOCX, CSV, and TXT files.*

2. **Test Document Chunking (Task 4)**:
   ```powershell
   python src/verify_chunker.py
   ```
   *Verifies chunk size, overlap calculations, boundary splitting, and metadata lineage.*

3. **Test Embedding Generation (Task 4)**:
   ```powershell
   python src/verify_embedder.py
   ```
   *Verifies vector dimension (384-d), determinism, unit normalization, and semantic clustering.*

4. **Test Vector Store Indexing (Task 4)**:
   ```powershell
   python src/verify_vector_store.py
   ```
   *Verifies ChromaDB persistence, vector upserting, nearest-neighbor querying, and metadata filtering.*

5. **Test Full End-to-End Integration (Step 6)**:
   ```powershell
   python src/verify_integration.py
   ```
   *Runs end-to-end automated assertions confirming the entire Milestone 1 pipeline passes.*

---

### Option C: Ingest Your Own Custom Documents
To process your own documents:
1. Place any `.pdf`, `.docx`, `.csv`, or `.txt` file into the `data/sample_documents/` folder.
2. Run `python main.py`, or use Python interactively:
   ```python
   from src.pipeline import RAGPipeline

   # Initialize pipeline
   pipeline = RAGPipeline()

   # Process a single file
   pipeline.process_file("data/sample_documents/your_file.pdf")

   # Or process an entire directory
   pipeline.process_directory("data/sample_documents")

   # Search for answers
   results = pipeline.search("What are the project delivery risks?", n_results=3)
   for r in results:
       print(r["metadata"]["filename"], r["similarity"], r["text"])
   ```

---

## 5. Comprehensive GitHub Guide

### 5.1 What to Push vs. What NOT to Push

#### ✅ WHAT TO PUSH (Source code & configs)
- `src/` (all Python source code)
- `data/sample_documents/` (sample test documents)
- `main.py` (main entry point)
- `requirements.txt` (dependencies list)
- `README.md` (project documentation)
- `PROJECT_GUIDE.md` (execution and git guide)
- `.gitignore` (git ignore configuration)

#### ❌ WHAT NOT TO PUSH (Large, generated, or machine-specific files)
- `venv/` (virtual environment — never commit this! It is hundreds of MBs and machine-specific)
- `chroma_db/` (local vector database folder — generated at runtime)
- `__pycache__/` and `*.pyc` (compiled Python bytecode)
- `.env` (environment variables or credentials)
- IDE configs (`.vscode/`, `.idea/`)

> **Good News**: The [.gitignore](file:///c:/Users/HP/OneDrive/Desktop/Springboard_Internship/Project/.gitignore) file in your project is already configured so Git will automatically ignore `venv/`, `chroma_db/`, bytecode, and temporary files.

---

### 5.2 Step-by-Step: How to Push to GitHub

When you are ready to upload this project to your GitHub account, follow these exact steps:

#### Step 1: Create a New Repository on GitHub
1. Open your browser and go to [github.com](https://github.com).
2. Log in to your GitHub account.
3. In the top right corner, click the **`+`** icon and select **New repository**.
4. Set the repository settings:
   - **Repository name**: e.g. `AI-Project-Intelligence-and-Risk-Advisor` (or any name you prefer)
   - **Description**: `Infosys Springboard Virtual Internship 7.0 - Milestone 1: Document Ingestion and RAG Pipeline`
   - **Visibility**: Select **Public** (or **Private** based on your internship instructions)
   - **Initialize this repository with**: **LEAVE ALL UNCHECKED** (Do NOT add a README, .gitignore, or license — we already have these locally!)
5. Click **Create repository**.
6. Copy the repository URL (e.g., `https://github.com/your-username/AI-Project-Intelligence-and-Risk-Advisor.git`).

---

#### Step 2: Check Your Local Git Status
In PowerShell inside the project directory, verify your local git commits:
```powershell
git status
```
You should see:
```text
On branch master
nothing to commit, working tree clean
```
*(If you see any untracked files you want to commit, run `git add .` and `git commit -m "Update docs"`).*

To see all local commits already recorded for Milestone 1:
```powershell
git log --oneline
```
You will see the 6 Milestone 1 step commits:
- `Step 6: Integration - Connect ingestion and RAG components into end-to-end workflow`
- `Step 5: Task 4 - Implement and verify Vector Store Indexing with ChromaDB`
- `Step 4: Task 4 - Implement and verify Embedding Generation using sentence-transformers`
- `Step 3: Task 4 - Implement and verify Document Chunking with size, overlap, and lineage preservation`
- `Step 2: Task 3 - Implement and verify Document Ingestion for PDF, DOCX, CSV, TXT`
- `Step 1: Project setup, folder structure, requirements, and venv configuration`

---

#### Step 3: Link Your Local Repository to GitHub
Run this command, replacing the URL with your own GitHub repository URL:
```powershell
git remote add origin https://github.com/your-username/AI-Project-Intelligence-and-Risk-Advisor.git
```

Verify that the remote was added:
```powershell
git remote -v
```

---

#### Step 4: Rename Branch to `main` (Standard GitHub Branch Name)
GitHub standardizes on the branch name `main`:
```powershell
git branch -M main
```

---

#### Step 5: Push Your Code to GitHub
Push your committed code to the GitHub remote repository:
```powershell
git push -u origin main
```

- If prompted, log in with your GitHub credentials or Personal Access Token (PAT).
- Once the push completes, refresh your GitHub repository page in your browser.
- You will see all your clean code files, sample documents, tests, and formatted README displayed on GitHub!

---

### 5.3 Future Workflow: How to Make Changes and Push Later

Whenever you make future code updates:

1. **Check status**:
   ```powershell
   git status
   ```
2. **Stage your modified files**:
   ```powershell
   git add .
   ```
3. **Commit with a descriptive message**:
   ```powershell
   git commit -m "Describe what change was made"
   ```
4. **Push to GitHub**:
   ```powershell
   git push
   ```

---

## 6. Troubleshooting & FAQs

### Q1: `ImportError: cannot import name ...`
- **Solution**: Ensure your virtual environment is active (`(venv)` appears in terminal). If not, run `.\venv\Scripts\Activate.ps1`.

### Q2: HuggingFace warning about symlinks on Windows
- **Explanation**: Windows requires Developer Mode for NTFS symlinks. This is completely harmless; `sentence-transformers` automatically falls back to standard file caching, which works 100% identically.

### Q3: `Permission denied` or `database locked` on `chroma_db/`
- **Solution**: If multiple terminal processes or Python scripts access the persistent ChromaDB directory simultaneously, Windows can hold a file lock. Close any background Python processes before re-running.

---

*This guide was generated for Milestone 1 of the Infosys Springboard Virtual Internship 7.0.*
