
"""FastAPI Backend Server for AI Project Intelligence & Risk Advisor.

Supports:
- Multi-project workspace management (create, list, inspect, delete)
- Multi-file document upload, tracking, and per-document removal (PDF, DOCX, CSV, TXT)
- Strict project-wise RAG vector indexing & retrieval in ChromaDB
- Multi-agent analysis (Scope, Risk & Delivery Forecast, Blocker & Action) + Health Score
- Project-specific grounded AI Assistant (RAG chat)
- Legacy endpoints (/api/status, /api/upload, /api/analyze) for backward compatibility
"""

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agents.blocker_agent import BlockerAnalysisResult
from app.agents.chat_agent import ProjectChatAgent
from app.agents.doc_gen_agent import DocumentationGenerationAgent
from app.agents.orchestrator import AgentOrchestrator
from app.agents.risk_agent import RiskAnalysisResult
from app.agents.scope_agent import ScopeAnalysisResult
from app.core import config
from app.core.config import DEFAULT_PROJECT_ID
from app.core.database import PlatformDatabase, make_doc_id
from app.core.llm_client import LLMClient, LLMError
from app.rag.retriever import Retriever
from app.services.context_mock_llm import ContextAwareMockLLMClient
from app.services.health_scoring import evaluate_project_health
from app.services.rag_service import RAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
LEGACY_UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOADS_DIR = PROJECT_ROOT / "data" / "tmp_uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt"}
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB
MAX_FILES_PER_UPLOAD = 6

app = FastAPI(
    title="AI Project Intelligence & Risk Advisor API",
    description="Multi-Project Document Ingestion, RAG Pipeline, Multi-Agent Analysis, and Grounded Chat",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline: Optional[RAGPipeline] = None
_db: Optional[PlatformDatabase] = None


class CreateProjectRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)


class ChatQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


def get_db() -> PlatformDatabase:
    """Lazy-initialize persistent SQLite database and bootstrap existing uploads if DB is empty."""
    global _db
    if _db is None:
        _db = PlatformDatabase()
        if not _db.list_projects():
            default_dir = LEGACY_UPLOADS_DIR / DEFAULT_PROJECT_ID
            if default_dir.exists() and any(
                p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                for p in default_dir.iterdir()
            ):
                _db.create_project(
                    name="Default Workspace",
                    description="Initial project workspace migrated from existing uploaded artifacts.",
                    project_id=DEFAULT_PROJECT_ID,
                )
                for p in sorted(default_dir.iterdir()):
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                        _db.add_document(
                            project_id=DEFAULT_PROJECT_ID,
                            filename=p.name,
                            stored_path=str(p),
                            file_type=p.suffix.lower().lstrip("."),
                            file_size=p.stat().st_size,
                            extracted_chars=0,
                            chunks_count=0,
                            status="indexed",
                        )
    return _db


def get_pipeline() -> RAGPipeline:
    """Lazy initialize RAGPipeline singleton."""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            embedding_model=config.EMBEDDING_MODEL,
            collection_name="project_intelligence_m1",
            persist_directory=config.CHROMA_PATH,
        )
    return _pipeline


def get_llm_client(project_name_hint: Optional[str] = None) -> LLMClient:
    """Return configured LLMClient cleanly, raising explicit LLMError if a live provider lacks a key."""
    provider = config.LLM_PROVIDER.lower()
    if provider == "mock":
        return ContextAwareMockLLMClient(project_name_hint=project_name_hint)

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    grok_key = (os.getenv("GROK_API_KEY", "") or os.getenv("XAI_API_KEY", "")).strip()
    gemini_key = (os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()

    if provider == "gemini" and (not gemini_key or gemini_key.startswith("your_")):
        raise LLMError(
            "GEMINI_API_KEY is not configured in .env. Set a valid Gemini key or set LLM_PROVIDER=mock.",
            status_code=503,
        )
    if provider == "anthropic" and (not anthropic_key or anthropic_key.startswith("your_")):
        raise LLMError(
            "ANTHROPIC_API_KEY is not configured in .env. Set a valid Anthropic key or set LLM_PROVIDER=mock.",
            status_code=503,
        )
    if provider == "grok" and (not grok_key or grok_key.startswith("your_")):
        raise LLMError(
            "GROK_API_KEY is not configured in .env. Set a valid Grok key or set LLM_PROVIDER=mock.",
            status_code=503,
        )

    return LLMClient()


def _raise_llm_http(err: LLMError, prefix: str) -> None:
    """Translate an LLMError into an informative HTTP status code without leaking secrets."""
    code = getattr(err, "status_code", None) or 503
    raise HTTPException(status_code=code, detail=f"{prefix}: {err}") from err


def _require_project(project_id: str) -> Dict[str, Any]:
    project = get_db().get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return project


async def _ingest_single_upload(
    file: UploadFile, project_id: str, record_failure: bool = True
) -> Dict[str, Any]:
    """Validate, persist to disk, ingest into ChromaDB, and record in SQLite."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    filename = Path(file.filename).name
    file_ext = Path(filename).suffix.lower()

    if file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{file_ext}' for '{filename}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
        )

    doc_id = make_doc_id()
    target_dir = UPLOADS_DIR / project_id
    target_dir.mkdir(parents=True, exist_ok=True)
    destination_path = target_dir / f"{doc_id}__{filename}"

    total_bytes = 0
    sha256 = hashlib.sha256()
    try:
        with destination_path.open("wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File '{filename}' exceeds maximum allowed size of 25MB.",
                    )
                sha256.update(chunk)
                buffer.write(chunk)
    except HTTPException:
        if destination_path.exists():
            destination_path.unlink()
        raise
    except Exception as err:
        if destination_path.exists():
            destination_path.unlink()
        raise HTTPException(status_code=500, detail=f"Failed to save '{filename}': {err}") from err

    content_hash = sha256.hexdigest()
    db = get_db()
    dup = db.find_duplicate_document(project_id=project_id, filename=filename, content_hash=content_hash)
    if dup:
        destination_path.unlink(missing_ok=True)
        try:
            if target_dir.exists() and not any(target_dir.iterdir()):
                target_dir.rmdir()
        except OSError:
            pass
        return {
            "success": True,
            "duplicate": True,
            "document": dup,
            "filename": filename,
            "project_id": project_id,
            "format": dup.get("file_type"),
            "extracted_chars": dup.get("extracted_chars", 0),
            "chunks_created": 0,
            "verified": True,
            "temp_file_deleted": True,
            "total_chunks_in_db": get_pipeline().get_project_chunk_count(project_id),
        }

    try:
        pipeline = get_pipeline()
        result = pipeline.process_file(
            file_path=destination_path,
            project_id=project_id,
            extra_metadata={"doc_id": doc_id, "filename": filename},
            verify_indexing=True,
        )
        # Option A: Delete temporary file ONLY after ChromaDB indexing & retrieval are verified
        destination_path.unlink(missing_ok=True)
        try:
            if target_dir.exists() and not any(target_dir.iterdir()):
                target_dir.rmdir()
        except OSError:
            pass

        doc_row = db.add_document(
            project_id=project_id,
            filename=filename,
            stored_path="",
            file_type=result.get("format") or file_ext.lstrip("."),
            file_size=total_bytes,
            extracted_chars=int(result.get("extracted_chars") or 0),
            chunks_count=int(result.get("chunks_count") or 0),
            status="indexed",
            verified=True,
            content_hash=content_hash,
            doc_id=doc_id,
        )
        return {
            "success": True,
            "document": doc_row,
            "filename": filename,
            "project_id": project_id,
            "format": result.get("format"),
            "extracted_chars": result.get("extracted_chars"),
            "chunks_created": result.get("chunks_count"),
            "verified": bool(result.get("verified", True)),
            "temp_file_deleted": not destination_path.exists(),
            "total_chunks_in_db": result.get("total_indexed_now"),
        }
    except Exception as err:
        # Option A safety: keep the temporary file when processing/verification fails
        if record_failure:
            db.add_document(
                project_id=project_id,
                filename=filename,
                stored_path=str(destination_path),
                file_type=file_ext.lstrip("."),
                file_size=total_bytes,
                extracted_chars=0,
                chunks_count=0,
                status="failed",
                verified=False,
                error_message=str(err),
                doc_id=doc_id,
            )
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting '{filename}' into vector store: {err}",
        ) from err


# ------------------------------------------------------------------ Frontend
@app.get("/", summary="Frontend Workspace Portal")
@app.get("/index.html", include_in_schema=False)
@app.get("/frontend", include_in_schema=False)
@app.get("/frontend/index.html", include_in_schema=False)
async def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path, media_type="text/html")


@app.get("/style.css", summary="Frontend Stylesheet")
@app.get("/frontend/style.css", include_in_schema=False)
async def serve_css():
    css_path = FRONTEND_DIR / "style.css"
    if not css_path.exists():
        raise HTTPException(status_code=404, detail="style.css not found.")
    return FileResponse(css_path, media_type="text/css")


@app.get("/app.js", summary="Frontend Controller")
@app.get("/frontend/app.js", include_in_schema=False)
async def serve_js():
    js_path = FRONTEND_DIR / "app.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="app.js not found.")
    return FileResponse(js_path, media_type="application/javascript")


# ------------------------------------------------------------------ System Status
@app.get("/api/status", summary="System Health & Knowledge Base Stats")
async def get_status():
    pipeline = get_pipeline()
    stats = pipeline.get_stats()
    projects = get_db().list_projects()
    return {
        "status": "healthy",
        "default_project_id": DEFAULT_PROJECT_ID,
        "collection_name": stats.get("collection_name"),
        "total_indexed_chunks": stats.get("total_indexed_chunks", 0),
        "total_projects": len(projects),
        "embedding_model": stats.get("embedding_model"),
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.LLM_MODEL or config.DEFAULT_MODELS.get(config.LLM_PROVIDER, "default"),
    }


# ------------------------------------------------------- Multi-Project APIs
@app.get("/api/projects", summary="List All Projects")
async def list_projects():
    db = get_db()
    pipeline = get_pipeline()
    projects = db.list_projects()
    for proj in projects:
        proj["vector_chunk_count"] = pipeline.get_project_chunk_count(proj["id"])
    return {"projects": projects}


@app.post("/api/projects", status_code=201, summary="Create a New Project")
async def create_project(payload: CreateProjectRequest):
    try:
        project = get_db().create_project(name=payload.name, description=payload.description)
        project["vector_chunk_count"] = 0
        return {"project": project}
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.get("/api/projects/{project_id}", summary="Get Project Details, Documents & Analysis")
async def get_project_detail(project_id: str):
    project = _require_project(project_id)
    db = get_db()
    pipeline = get_pipeline()
    documents = db.list_documents(project_id)
    analysis = db.get_analysis(project_id)
    documentation = db.get_documentation(project_id)
    health = db.get_health(project_id)
    project["vector_chunk_count"] = pipeline.get_project_chunk_count(project_id)
    return {
        "project": project,
        "documents": documents,
        "analysis": analysis,
        "documentation": documentation,
        "health": health,
    }


@app.delete("/api/projects/{project_id}", summary="Delete Project and All Associated Data")
async def delete_project(project_id: str):
    _require_project(project_id)
    pipeline = get_pipeline()
    deleted_vectors = pipeline.delete_project_vectors(project_id)

    proj_dir = UPLOADS_DIR / project_id
    if proj_dir.exists():
        shutil.rmtree(proj_dir, ignore_errors=True)

    get_db().delete_project(project_id)
    return {
        "success": True,
        "deleted_project_id": project_id,
        "deleted_vectors": deleted_vectors,
    }


# ----------------------------------------------------- Project Document APIs
@app.get("/api/projects/{project_id}/documents", summary="List Documents for a Project")
async def list_project_documents(project_id: str):
    _require_project(project_id)
    docs = get_db().list_documents(project_id)
    chunk_count = get_pipeline().get_project_chunk_count(project_id)
    return {"project_id": project_id, "documents": docs, "vector_chunk_count": chunk_count}


@app.post("/api/projects/{project_id}/upload", summary="Upload One or Multiple Documents to a Project")
async def upload_project_documents(
    project_id: str,
    files: List[UploadFile] = File(...),
):
    _require_project(project_id)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_FILES_PER_UPLOAD} documents can be uploaded together (received {len(files)}).",
        )

    results: List[Dict[str, Any]] = []
    uploaded_count = 0
    duplicate_count = 0
    failed_count = 0

    for f in files:
        fname = Path(f.filename or "unknown").name
        try:
            res = await _ingest_single_upload(f, project_id=project_id, record_failure=True)
            if res.get("duplicate"):
                duplicate_count += 1
                results.append(
                    {
                        "filename": fname,
                        "status": "duplicate",
                        "success": True,
                        "duplicate": True,
                        "document": res["document"],
                        "chunks_created": 0,
                        "extracted_chars": res["extracted_chars"],
                        "message": f"'{fname}' matches an already indexed document in this project.",
                    }
                )
            else:
                results.append(
                    {
                        "filename": fname,
                        "status": "indexed",
                        "success": True,
                        "duplicate": False,
                        "document": res["document"],
                        "chunks_created": res["chunks_created"],
                        "extracted_chars": res["extracted_chars"],
                        "verified": res.get("verified", True),
                        "temp_file_deleted": res.get("temp_file_deleted", True),
                    }
                )
                uploaded_count += 1
        except HTTPException as err:
            failed_count += 1
            results.append(
                {
                    "filename": fname,
                    "status": "failed",
                    "success": False,
                    "error": err.detail,
                }
            )

    if uploaded_count == 0 and duplicate_count > 0 and failed_count == 0:
        dup_names = ", ".join(r["filename"] for r in results)
        raise HTTPException(
            status_code=409,
            detail={
                "message": f"Duplicate upload skipped: {dup_names} already processed in this project.",
                "results": results,
            },
        )

    if uploaded_count == 0 and failed_count > 0:
        first_err = results[0].get("error", "All file uploads failed.")
        raise HTTPException(
            status_code=400,
            detail={"message": first_err, "results": results},
        )

    return {
        "success": True,
        "project_id": project_id,
        "uploaded_count": uploaded_count,
        "duplicate_count": duplicate_count,
        "failed_count": failed_count,
        "vector_chunk_count": get_pipeline().get_project_chunk_count(project_id),
        "results": results,
    }


@app.delete("/api/projects/{project_id}/documents/{doc_id}", summary="Delete Single Document from Project")
async def delete_project_document(project_id: str, doc_id: str):
    _require_project(project_id)
    db = get_db()
    doc = db.delete_document(project_id=project_id, doc_id=doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found in this project.")

    deleted_vectors = get_pipeline().delete_document_vectors(
        project_id=project_id,
        doc_id=doc_id,
        filename=doc.get("filename"),
    )
    raw_path = doc.get("stored_path", "")
    if raw_path:
        stored_path = Path(raw_path)
        if stored_path.exists() and stored_path.is_file():
            stored_path.unlink(missing_ok=True)

    return {
        "success": True,
        "project_id": project_id,
        "deleted_doc_id": doc_id,
        "deleted_vectors": deleted_vectors,
        "vector_chunk_count": get_pipeline().get_project_chunk_count(project_id),
    }


# --------------------------------------------- Project Analysis & Health APIs
@app.get("/api/projects/{project_id}/analysis", summary="Get Latest Saved Project Analysis")
async def get_project_analysis(project_id: str):
    _require_project(project_id)
    analysis = get_db().get_analysis(project_id)
    if not analysis:
        return {"project_id": project_id, "analysis": None}
    return {"project_id": project_id, "analysis": analysis}


@app.post("/api/projects/{project_id}/analyze", summary="Run Multi-Agent Intelligence Pipeline for Project")
async def analyze_specific_project(project_id: str):
    project = _require_project(project_id)
    db = get_db()
    pipeline = get_pipeline()
    docs = db.list_documents(project_id)
    indexed_docs = [d for d in docs if d.get("status") == "indexed"]
    chunk_count = pipeline.get_project_chunk_count(project_id)

    if chunk_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No indexed documents found in this project. Upload PDF, DOCX, CSV, or TXT files first.",
        )

    try:
        retriever = Retriever.from_pipeline(pipeline, default_project_id=project_id)
        llm = get_llm_client(project_name_hint=project["name"])
        orchestrator = AgentOrchestrator(retriever=retriever, llm_client=llm)
        dossier = orchestrator.analyze_project(project_id=project_id)
        dossier_dict = dossier.model_dump()
        saved = db.save_analysis(
            project_id=project_id,
            dossier=dossier_dict,
            health_score=dossier.health_score,
            health_label=dossier.health_label,
        )
        if dossier.health_report is not None:
            db.save_health(
                project_id=project_id,
                health_report=dossier.health_report.model_dump(),
                overall_score=dossier.health_report.overall_score,
                status=dossier.health_report.status,
            )
        return {
            "success": True,
            "project_id": project_id,
            "document_count": len(indexed_docs),
            "chunk_count": chunk_count,
            "analyzed_at": saved["analyzed_at"],
            "health_score": saved["health_score"],
            "health_label": saved["health_label"],
            "dossier": dossier_dict,
        }
    except HTTPException:
        raise
    except LLMError as err:
        _raise_llm_http(err, "AI analysis failed")
    except Exception as err:
        raise HTTPException(
            status_code=500,
            detail=f"Multi-agent analysis failed: {err}",
        ) from err


# ------------------------------------ Documentation Generation APIs (Module 1)
@app.get("/api/projects/{project_id}/documentation", summary="Get Saved Project Documentation")
async def get_project_documentation(project_id: str):
    _require_project(project_id)
    saved = get_db().get_documentation(project_id)
    if not saved:
        return {"project_id": project_id, "documentation": None}
    return saved


@app.post(
    "/api/projects/{project_id}/documentation/generate",
    summary="Generate or Regenerate Project Documentation (User Stories, Risk Register, Action Items)",
)
async def generate_project_documentation(
    project_id: str,
    regenerate: bool = Query(False),
):
    project = _require_project(project_id)
    db = get_db()
    pipeline = get_pipeline()
    chunk_count = pipeline.get_project_chunk_count(project_id)
    if chunk_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No indexed documents found in this project. Upload PDF, DOCX, CSV, or TXT files first.",
        )

    try:
        retriever = Retriever.from_pipeline(pipeline, default_project_id=project_id)
        llm = get_llm_client(project_name_hint=project["name"])

        saved_analysis = None if regenerate else db.get_analysis(project_id)
        scope_res = None
        risk_res = None
        blocker_res = None
        if saved_analysis and isinstance(saved_analysis.get("dossier"), dict):
            dossier_data = saved_analysis["dossier"]
            if "scope" in dossier_data:
                scope_res = ScopeAnalysisResult(**dossier_data["scope"])
            if "risks" in dossier_data:
                risk_res = RiskAnalysisResult(**dossier_data["risks"])
            if "blockers" in dossier_data:
                blocker_res = BlockerAnalysisResult(**dossier_data["blockers"])
        else:
            orchestrator = AgentOrchestrator(retriever=retriever, llm_client=llm)
            dossier = orchestrator.analyze_project(project_id=project_id)
            db.save_analysis(
                project_id=project_id,
                dossier=dossier.model_dump(),
                health_score=dossier.health_score,
                health_label=dossier.health_label,
            )
            scope_res = dossier.scope
            risk_res = dossier.risks
            blocker_res = dossier.blockers

        doc_agent = DocumentationGenerationAgent(retriever=retriever, llm_client=llm)
        doc_result = doc_agent.run(
            project_id=project_id,
            scope_result=scope_res,
            risk_result=risk_res,
            blocker_result=blocker_res,
        )
        saved_doc = db.save_documentation(
            project_id=project_id,
            documentation=doc_result.model_dump(),
        )
        return {
            "success": True,
            "project_id": project_id,
            "generated_at": saved_doc["generated_at"],
            "documentation": saved_doc["documentation"],
        }
    except HTTPException:
        raise
    except LLMError as err:
        _raise_llm_http(err, "Documentation generation failed")
    except Exception as err:
        raise HTTPException(
            status_code=500,
            detail=f"Documentation generation failed: {err}",
        ) from err


# ------------------------------------------- Project Health APIs (Module 2)
@app.get("/api/projects/{project_id}/health", summary="Get Saved Project Health Score & Breakdown")
async def get_project_health(project_id: str):
    _require_project(project_id)
    saved = get_db().get_health(project_id)
    if not saved:
        return {"project_id": project_id, "health": None}
    return saved


@app.post("/api/projects/{project_id}/health", summary="Calculate or Recalculate 5-Dimension Project Health")
async def calculate_project_health(
    project_id: str,
    reanalyze: bool = Query(False),
):
    project = _require_project(project_id)
    db = get_db()
    pipeline = get_pipeline()
    chunk_count = pipeline.get_project_chunk_count(project_id)
    if chunk_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No indexed documents found in this project. Upload PDF, DOCX, CSV, or TXT files first.",
        )

    try:
        saved_analysis = None if reanalyze else db.get_analysis(project_id)
        if saved_analysis and isinstance(saved_analysis.get("dossier"), dict):
            dossier_data = saved_analysis["dossier"]
            scope_res = ScopeAnalysisResult(**dossier_data["scope"])
            risk_res = RiskAnalysisResult(**dossier_data["risks"])
            blocker_res = BlockerAnalysisResult(**dossier_data["blockers"])
        else:
            retriever = Retriever.from_pipeline(pipeline, default_project_id=project_id)
            llm = get_llm_client(project_name_hint=project["name"])
            orchestrator = AgentOrchestrator(retriever=retriever, llm_client=llm)
            dossier = orchestrator.analyze_project(project_id=project_id)
            db.save_analysis(
                project_id=project_id,
                dossier=dossier.model_dump(),
                health_score=dossier.health_score,
                health_label=dossier.health_label,
            )
            scope_res = dossier.scope
            risk_res = dossier.risks
            blocker_res = dossier.blockers

        report = evaluate_project_health(
            scope=scope_res,
            risks=risk_res,
            blockers=blocker_res,
            project_id=project_id,
        )
        saved_health = db.save_health(
            project_id=project_id,
            health_report=report.model_dump(),
            overall_score=report.overall_score,
            status=report.status,
        )
        return {
            "success": True,
            "project_id": project_id,
            "overall_score": saved_health["overall_score"],
            "status": saved_health["status"],
            "calculated_at": saved_health["calculated_at"],
            "health": saved_health["health"],
        }
    except HTTPException:
        raise
    except LLMError as err:
        _raise_llm_http(err, "Health calculation failed")
    except Exception as err:
        raise HTTPException(
            status_code=500,
            detail=f"Health calculation failed: {err}",
        ) from err


# ---------------------------------------------- Project-Specific Chat APIs
@app.get("/api/projects/{project_id}/chat", summary="Get Project AI Assistant History")
async def get_project_chat_history(project_id: str):
    _require_project(project_id)
    messages = get_db().list_chat_messages(project_id)
    return {"project_id": project_id, "messages": messages}


@app.post("/api/projects/{project_id}/chat", summary="Ask Project-Specific Grounded AI Assistant")
async def ask_project_assistant(project_id: str, payload: ChatQuestionRequest):
    project = _require_project(project_id)
    db = get_db()
    pipeline = get_pipeline()
    clean_question = payload.question.strip()
    if not clean_question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history = db.list_chat_messages(project_id, limit=20)

    # Build a rich, strictly project-scoped intelligence summary if analysis/health exist
    project_summary: Optional[Dict[str, Any]] = None
    saved_analysis = db.get_analysis(project_id)
    saved_health = db.get_health(project_id)
    if saved_analysis and isinstance(saved_analysis.get("dossier"), dict):
        d_data = saved_analysis["dossier"]
        scope_d = d_data.get("scope") or {}
        risks_d = d_data.get("risks") or {}
        blockers_d = d_data.get("blockers") or {}
        project_summary = {
            "project_name": project["name"],
            "project_goal": scope_d.get("project_goal", ""),
            "deliverables": [
                {"title": x.get("title"), "status": x.get("status"), "due_date": x.get("due_date")}
                for x in (scope_d.get("deliverables") or [])[:5]
                if isinstance(x, dict)
            ],
            "risk_count": len(risks_d.get("risks") or []),
            "top_risks": [
                {"id": r.get("risk_id"), "title": r.get("title"), "severity": r.get("severity")}
                for r in (risks_d.get("risks") or [])[:4]
                if isinstance(r, dict)
            ],
            "blocker_count": len(blockers_d.get("blockers") or []),
            "top_blockers": [
                {"id": b.get("blocker_id"), "description": b.get("description"), "severity": b.get("severity")}
                for b in (blockers_d.get("blockers") or [])[:4]
                if isinstance(b, dict)
            ],
            "action_count": len(blockers_d.get("action_items") or []),
            "pending_actions": [
                {"task": a.get("task"), "assignee": a.get("assignee"), "status": a.get("status")}
                for a in (blockers_d.get("action_items") or [])[:5]
                if isinstance(a, dict)
            ],
            "health_score": (saved_health or {}).get("overall_score", d_data.get("health_score")),
            "health_status": (saved_health or {}).get("status", d_data.get("health_label")),
            "recommendations": ((saved_health or {}).get("health") or {}).get("recommendations", [])[:4],
        }

    try:
        retriever = Retriever.from_pipeline(pipeline, default_project_id=project_id)
        llm = get_llm_client(project_name_hint=project["name"])
        chat_agent = ProjectChatAgent(retriever=retriever, llm_client=llm)
        response = chat_agent.ask(
            question=clean_question,
            project_id=project_id,
            history=history,
            project_summary=project_summary,
        )
    except LLMError as err:
        _raise_llm_http(err, "AI assistant failed")
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"AI assistant failed: {err}") from err

    db.add_chat_message(project_id=project_id, role="user", content=clean_question)
    assistant_msg = db.add_chat_message(
        project_id=project_id,
        role="assistant",
        content=response.answer,
        sources=response.sources,
    )
    return {
        "project_id": project_id,
        "question": response.question,
        "answer": response.answer,
        "sources": response.sources,
        "chunks_used": response.chunks_used,
        "has_sufficient_evidence": response.has_sufficient_evidence,
        "message": assistant_msg,
    }


@app.delete("/api/projects/{project_id}/chat", summary="Clear Project AI Assistant History")
async def clear_project_chat(project_id: str):
    _require_project(project_id)
    cleared = get_db().clear_chat_messages(project_id)
    return {"success": True, "project_id": project_id, "cleared_messages": cleared}


# --------------------------------------------- Backward-Compatible Endpoints
@app.post("/api/upload", summary="Upload and Ingest Single Document (Legacy Compatible)")
async def upload_document(
    file: UploadFile = File(...),
    project_id: str = Form(DEFAULT_PROJECT_ID),
):
    get_db().ensure_project(
        project_id=project_id,
        name="Default Workspace" if project_id == DEFAULT_PROJECT_ID else project_id,
    )
    res = await _ingest_single_upload(file, project_id=project_id, record_failure=False)
    return {
        "success": True,
        "message": (
            f"Successfully ingested '{res['filename']}' "
            f"({res.get('extracted_chars', 0)} characters extracted, "
            f"{res.get('chunks_created', 0)} chunks indexed)."
        ),
        "filename": res["filename"],
        "project_id": project_id,
        "format": res.get("format"),
        "extracted_chars": res.get("extracted_chars"),
        "chunks_created": res.get("chunks_created"),
        "total_chunks_in_db": res.get("total_chunks_in_db"),
    }


@app.post("/api/analyze", summary="Execute Multi-Agent Intelligence Analysis (Legacy Compatible)")
async def analyze_project(project_id: str = Query(DEFAULT_PROJECT_ID)):
    try:
        db = get_db()
        proj = db.get_project(project_id)
        pipeline = get_pipeline()
        retriever = Retriever.from_pipeline(pipeline, default_project_id=project_id)
        llm = get_llm_client(project_name_hint=proj["name"] if proj else project_id)
        orchestrator = AgentOrchestrator(retriever=retriever, llm_client=llm)
        dossier = orchestrator.analyze_project(project_id=project_id)
        return dossier.model_dump()
    except LLMError as err:
        _raise_llm_http(err, "AI analysis failed")
    except Exception as err:
        raise HTTPException(
            status_code=500,
            detail=f"Multi-agent analysis failed: {err}",
        ) from err


def start():
    """Run uvicorn server directly."""
    import uvicorn

    uvicorn.run("app.api.server:app", host="0.0.0.0", port=8000, reload=False)


if __name__ == "__main__":
    start()
