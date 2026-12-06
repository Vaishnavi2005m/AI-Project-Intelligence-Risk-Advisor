"""Main entry-point for AI Project Intelligence & Risk Advisor.

Launches the unified FastAPI backend server serving both:
1. The Document Upload Portal at http://localhost:8000/
2. The RAG Ingestion and Multi-Agent API at http://localhost:8000/api/
3. Interactive Swagger documentation at http://localhost:8000/docs
"""

import sys
from pathlib import Path

# Add backend directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import uvicorn
from app.api.server import app

if __name__ == "__main__":
    print("=" * 75)
    print("    AI PROJECT INTELLIGENCE & RISK ADVISOR - APPLICATION SERVER")
    print("=" * 75)
    print("\nStarting server on http://localhost:8000 ...")
    print("  * Frontend Portal : http://localhost:8000/")
    print("  * API Docs        : http://localhost:8000/docs")
    print("  * Upload Endpoint : POST http://localhost:8000/api/upload")
    print("  * Analyze Endpoint: POST http://localhost:8000/api/analyze")
    print("  * Press Ctrl+C to stop the server.\n")

    uvicorn.run("app.api.server:app", host="0.0.0.0", port=8000, reload=False)
