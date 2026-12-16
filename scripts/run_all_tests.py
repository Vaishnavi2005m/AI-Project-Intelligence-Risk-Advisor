"""Unified Test Runner for AI Project Intelligence & Risk Advisor.

Executes all unit and integration test suites across Milestone 1 and Milestone 2:
1.  Ingestion Loader Suite (PDF, DOCX, CSV, TXT)
2.  Chunking & Sliding Window Overlap Suite
3.  Dense Vector Embedding Generation Suite
4.  Vector Store Persistence & Similarity Search Suite
5.  Multi-Project Isolation (project_id) Suite
6.  Semantic Retriever & Grounded Citations ([S1], [S2]) Suite
7.  LLM Client Integration & JSON Extraction Suite
8.  Scope & Deliverable Extraction Agent Suite
9.  Risk Detection & Delivery Forecasting Agent Suite
10. Blocker & Action Item Identification Agent Suite
11. Multi-Agent Orchestrator (Dossier synthesis) Suite
12. FastAPI Server & Frontend Static Serving Suite
"""

import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TEST_SUITES: List[Tuple[str, str]] = [
    ("Milestone 1 - Document Ingestion", "tests/test_ingestion.py"),
    ("Milestone 1 - Document Chunking", "tests/test_chunking.py"),
    ("Milestone 1 - Embedding Generator", "tests/test_embeddings.py"),
    ("Milestone 1 - ChromaDB Vector Store", "tests/test_vector_store.py"),
    ("Milestone 2 - Multi-Project Isolation", "tests/test_project_id.py"),
    ("Milestone 2 - Semantic Retriever", "tests/test_retriever.py"),
    ("Milestone 2 - LLM Client & Providers", "tests/test_llm_client.py"),
    ("Milestone 2 - Scope Extraction Agent", "tests/test_scope_agent.py"),
    ("Milestone 2 - Risk Detection Agent", "tests/test_risk_agent.py"),
    ("Milestone 2 - Blocker & Action Agent", "tests/test_blocker_agent.py"),
    ("Milestone 2 - Multi-Agent Orchestrator", "tests/test_agent_orchestrator.py"),
    ("Milestone 1 & 2 - FastAPI & Frontend Routes", "tests/test_api.py"),
    ("Upgrade - Multi-Project Isolation & Chat", "tests/test_multi_project_platform.py"),
    ("Milestone 3 - Option A Document Storage", "tests/test_option_a_storage.py"),
    ("Milestone 3 - Documentation Generation Agent", "tests/test_doc_gen_agent.py"),
    ("Milestone 3 - 5-Dimension Health Scoring", "tests/test_health_scoring.py"),
    ("Milestone 3 - Conversational Assistant & RAG", "tests/test_chat_assistant.py"),
    ("Milestone 4 - End-to-End Integration & AI Quality", "tests/test_milestone4_e2e.py"),
]


def run_all() -> None:
    print("=" * 75)
    print("   AI PROJECT INTELLIGENCE & RISK ADVISOR - UNIFIED TEST RUNNER")
    print("=" * 75)
    print(f"Project Directory : {PROJECT_ROOT}")
    print(f"Total Test Suites : {len(TEST_SUITES)}\n")

    python_executable = sys.executable
    passed = 0
    failed = 0
    results = []

    for idx, (title, rel_path) in enumerate(TEST_SUITES, start=1):
        target_file = PROJECT_ROOT / rel_path
        print(f"[{idx:2d}/{len(TEST_SUITES)}] Running {title}...")
        res = subprocess.run(
            [python_executable, str(target_file)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )

        if res.returncode == 0:
            passed += 1
            results.append((title, "PASSED", ""))
            print(f"       Status: PASSED\n")
        else:
            failed += 1
            error_preview = (res.stderr or res.stdout).strip()[-400:]
            results.append((title, "FAILED", error_preview))
            print(f"       Status: FAILED")
            print(f"       Error : {error_preview}\n")

    print("=" * 75)
    print(f"TEST RUN SUMMARY: {passed} PASSED, {failed} FAILED (TOTAL: {len(TEST_SUITES)})")
    print("=" * 75)
    for title, status, err in results:
        indicator = "[PASS]" if status == "PASSED" else "[FAIL]"
        print(f"  {indicator} {title}")

    if failed > 0:
        sys.exit(1)
    else:
        print("\nAll components and agent suites are working correctly!")


if __name__ == "__main__":
    run_all()
