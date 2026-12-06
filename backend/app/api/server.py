"""FastAPI Backend Server for AI Project Intelligence & Risk Advisor.

Endpoints:
- GET  /              : Serves the Document Upload Frontend
- GET  /style.css     : Frontend stylesheet
- GET  /app.js        : Frontend JavaScript controller
- POST /api/upload    : Ingests PDF, DOCX, CSV, TXT into the RAG vector store
- GET  /api/status    : Service health, vector store stats, and LLM provider info
- POST /api/analyze   : Runs the multi-agent pipeline for a project
"""

import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.agents.orchestrator import AgentOrchestrator
from app.core import config
from app.core.config import DEFAULT_PROJECT_ID
from app.core.llm_client import LLMClient
from app.rag.retriever import Retriever
from app.services.rag_service import RAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt"}
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB

app = FastAPI(
    title="AI Project Intelligence & Risk Advisor API",
    description="Document Ingestion, RAG Pipeline, and Multi-Agent Analysis Services",
    version="1.0.0",
)

# Enable CORS for local development and browser access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance (singleton for persistent store access)
_pipeline: Optional[RAGPipeline] = None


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


# ------------------------------------------------------------------ Frontend
@app.get("/", summary="Frontend Upload Portal")
@app.get("/index.html", include_in_schema=False)
@app.get("/frontend", include_in_schema=False)
@app.get("/frontend/index.html", include_in_schema=False)
async def serve_index():
    """Serve the single-page document upload interface."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path, media_type="text/html")


@app.get("/style.css", summary="Frontend Stylesheet")
@app.get("/frontend/style.css", include_in_schema=False)
async def serve_css():
    """Serve the CSS stylesheet."""
    css_path = FRONTEND_DIR / "style.css"
    if not css_path.exists():
        raise HTTPException(status_code=404, detail="style.css not found.")
    return FileResponse(css_path, media_type="text/css")


@app.get("/app.js", summary="Frontend Controller")
@app.get("/frontend/app.js", include_in_schema=False)
async def serve_js():
    """Serve the JavaScript controller."""
    js_path = FRONTEND_DIR / "app.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="app.js not found.")
    return FileResponse(js_path, media_type="application/javascript")


# ------------------------------------------------------------------ API Endpoints
@app.get("/api/status", summary="System Health & Knowledge Base Stats")
async def get_status():
    """Return system status, indexed chunk counts, and LLM configuration."""
    pipeline = get_pipeline()
    stats = pipeline.get_stats()
    return {
        "status": "healthy",
        "default_project_id": DEFAULT_PROJECT_ID,
        "collection_name": stats.get("collection_name"),
        "total_indexed_chunks": stats.get("total_indexed_chunks", 0),
        "embedding_model": stats.get("embedding_model"),
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.LLM_MODEL or config.DEFAULT_MODELS.get(config.LLM_PROVIDER, "default"),
    }


@app.post("/api/upload", summary="Upload and Ingest Project Document")
async def upload_document(
    file: UploadFile = File(...),
    project_id: str = Form(DEFAULT_PROJECT_ID),
):
    """Receive a project artifact (PDF, DOCX, CSV, TXT) and ingest into RAG knowledge base.

    Workflow:
    1. Validate format (.pdf, .docx, .csv, .txt) and file size (<= 25MB).
    2. Save document to data/uploads/{project_id}/.
    3. Extract text, chunk with sliding window, embed, and index in ChromaDB.
    4. Return ingestion statistics.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    filename = Path(file.filename).name
    file_ext = Path(filename).suffix.lower()

    if file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{file_ext}'. Allowed formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}.",
        )

    # Prepare project-scoped uploads directory
    target_dir = UPLOADS_DIR / project_id
    target_dir.mkdir(parents=True, exist_ok=True)
    destination_path = target_dir / filename

    # Save file with size enforcement
    total_bytes = 0
    try:
        with destination_path.open("wb") as buffer:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds maximum allowed size of 25MB.",
                    )
                buffer.write(chunk)
    except HTTPException:
        if destination_path.exists():
            destination_path.unlink()
        raise
    except Exception as err:
        if destination_path.exists():
            destination_path.unlink()
        raise HTTPException(status_code=500, detail=f"Failed to save file: {err}") from err

    # Process through RAG Pipeline
    try:
        pipeline = get_pipeline()
        result = pipeline.process_file(file_path=destination_path, project_id=project_id)
    except Exception as err:
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting '{filename}' into vector store: {err}",
        ) from err

    return {
        "success": True,
        "message": (
            f"Successfully ingested '{filename}' "
            f"({result.get('extracted_chars', 0)} characters extracted, "
            f"{result.get('chunks_count', 0)} chunks indexed)."
        ),
        "filename": filename,
        "project_id": project_id,
        "format": result.get("format"),
        "extracted_chars": result.get("extracted_chars"),
        "chunks_created": result.get("chunks_count"),
        "total_chunks_in_db": result.get("total_indexed_now"),
    }


def get_llm_client() -> LLMClient:
    """Return LLMClient instance, with mock response fallback if provider is mock or key is placeholder."""
    provider = config.LLM_PROVIDER.lower()
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    grok_key = (os.getenv("GROK_API_KEY", "") or os.getenv("XAI_API_KEY", "")).strip()
    gemini_key = (os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()

    has_real_key = bool(
        (provider == "gemini" and gemini_key and not gemini_key.startswith("your_"))
        or (provider == "anthropic" and anthropic_key and not anthropic_key.startswith("your_"))
        or (provider == "grok" and grok_key and not grok_key.startswith("your_"))
        or provider == "ollama"
    )
    if provider in ("gemini", "anthropic", "ollama", "grok") and has_real_key:
        return LLMClient()

    import json
    scope_mock = {
        "project_name": "AI Project Intelligence & Risk Advisor",
        "project_goal": "Automate multi-format project document ingestion, RAG indexing, and multi-agent extraction of scope, risks, blockers, and action items.",
        "in_scope": [
            "Document ingestion for PDF, DOCX, CSV, and TXT files",
            "RAG pipeline with sliding-window chunking, all-MiniLM-L6-v2 embeddings, and ChromaDB indexing",
            "Multi-agent extraction of scope, risks, delivery forecasts, blockers, and action items",
        ],
        "out_of_scope": [
            "Custom LLM pre-training or fine-tuning",
            "Milestone 3 & 4 conversational assistant and health scoring dashboard",
        ],
        "deliverables": [
            {
                "title": "Document Ingestion & RAG Pipeline",
                "description": "Extract clean text, chunk with overlap, embed, and index in ChromaDB with project isolation.",
                "owner": "Backend Team",
                "due_date": "Milestone 1 (Week 2)",
                "status": "Completed",
                "sources": ["[S1]"],
            },
            {
                "title": "Multi-Agent Intelligence Layer",
                "description": "ScopeExtractionAgent, RiskDetectionAgent, and BlockerActionAgent coordinated via AgentOrchestrator.",
                "owner": "AI Engineering Team",
                "due_date": "Milestone 2 (Week 4)",
                "status": "Active",
                "sources": ["[S1]", "[S2]"],
            },
        ],
        "milestones": [
            {
                "name": "Milestone 1: Ingestion & RAG Foundation",
                "target_date": "Week 2",
                "deliverables": ["Document Ingestion & RAG Pipeline"],
                "status": "Completed",
                "sources": ["[S1]"],
            },
            {
                "name": "Milestone 2: Multi-Agent Intelligence",
                "target_date": "Week 4",
                "deliverables": ["Multi-Agent Intelligence Layer"],
                "status": "In Progress",
                "sources": ["[S2]"],
            },
        ],
        "roles_and_responsibilities": {
            "Backend Lead": "FastAPI upload, status, and analysis APIs",
            "AI Engineer": "RAG retrieval and multi-agent prompt engineering",
        },
    }
    risk_mock = {
        "risks": [
            {
                "risk_id": "RSK-001",
                "title": "Third-party API Latency Under Peak Load",
                "category": "Technical",
                "description": "External API response latency may exceed SLA thresholds during peak document batch processing.",
                "severity": "High",
                "probability": "Medium",
                "impact": "Delays agent analysis turnaround",
                "mitigation_plan": "Implement in-memory caching and circuit breaker patterns.",
                "sources": ["[S1]"],
            },
            {
                "risk_id": "RSK-002",
                "title": "Key ML Engineer Availability Constraint",
                "category": "Resource",
                "description": "Key ML engineer availability constrained during model evaluation.",
                "severity": "Medium",
                "probability": "Medium",
                "impact": "Potential bottleneck in retrieval tuning",
                "mitigation_plan": "Cross-train secondary engineer and adjust sprint allocations.",
                "sources": ["[S2]"],
            },
            {
                "risk_id": "RSK-003",
                "title": "Client Cloud Infrastructure Provisioning Delay",
                "category": "Schedule",
                "description": "Dependencies on client cloud infrastructure provisioning delayed.",
                "severity": "High",
                "probability": "High",
                "impact": "Threatens deployment timeline",
                "mitigation_plan": "Escalate to project sponsor and pre-configure local staging mocks.",
                "sources": ["[S3]"],
            },
        ],
        "delivery_forecast": {
            "overall_risk_level": "Moderate",
            "delivery_confidence": "High",
            "schedule_threats": ["Client cloud provisioning dependency"],
            "dependency_gaps": ["External LLM API billing/quota setup"],
            "key_recommendations": [
                "Use local staging mocks for deterministic verification",
                "Implement caching for repeated RAG queries",
            ],
        },
    }
    blocker_mock = {
        "blockers": [
            {
                "blocker_id": "BLK-001",
                "description": "Client cloud infrastructure provisioning delayed pending environment approvals.",
                "severity": "High",
                "affected_area": "Deployment & Staging",
                "suggested_resolution": "Escalate to project sponsor and run local staging mocks.",
                "sources": ["[S1]"],
            }
        ],
        "pending_decisions": [
            {
                "decision_id": "DEC-001",
                "topic": "Select production LLM hosting tier (Cloud API vs Local Ollama)",
                "alternatives": ["Hosted API", "Self-hosted Ollama"],
                "decision_maker": "Project Sponsor & Tech Lead",
                "urgency": "Medium",
                "sources": ["[S1]"],
            }
        ],
        "action_items": [
            {
                "task": "Implement in-memory caching and circuit breaker patterns",
                "assignee": "Backend Team",
                "deadline": "Sprint End",
                "status": "Open",
                "priority": "High",
                "sources": ["[S1]"],
            },
            {
                "task": "Cross-train secondary engineer on RAG evaluation",
                "assignee": "Team Lead",
                "deadline": "Week 4",
                "status": "In Progress",
                "priority": "Medium",
                "sources": ["[S2]"],
            },
        ],
    }

    return LLMClient(
        provider="mock",
        mock_responses=[
            json.dumps(scope_mock),
            json.dumps(risk_mock),
            json.dumps(blocker_mock),
        ],
    )


@app.post("/api/analyze", summary="Execute Multi-Agent Intelligence Analysis")
async def analyze_project(project_id: str = Query(DEFAULT_PROJECT_ID)):
    """Run the Scope, Risk, and Blocker agents to generate a ProjectIntelligenceDossier."""
    try:
        pipeline = get_pipeline()
        retriever = Retriever.from_pipeline(pipeline, default_project_id=project_id)
        llm = get_llm_client()
        orchestrator = AgentOrchestrator(retriever=retriever, llm_client=llm)
        dossier = orchestrator.analyze_project(project_id=project_id)
        return dossier.model_dump()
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
