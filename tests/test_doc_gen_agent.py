"""Tests for Phase 3: Documentation Generation Agent & Endpoints."""

import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.agents.blocker_agent import ActionItem, BlockerAnalysisResult, BlockerItem
from app.agents.doc_gen_agent import DocumentationGenerationAgent
from app.agents.risk_agent import DeliveryForecast, RiskAnalysisResult, RiskItem
from app.agents.scope_agent import DeliverableItem, ScopeAnalysisResult
from app.api import server
from app.core.database import PlatformDatabase
from app.core.llm_client import LLMClient
from app.rag.retriever import RetrievedChunk
from app.services.rag_service import RAGPipeline


class TestDocumentationGenerationAgent(unittest.TestCase):
    def test_doc_gen_with_mock_llm_and_no_invented_fields(self):
        fake_chunk = RetrievedChunk(
            chunk_id="p1__charter_chunk_0",
            text="Deliverable: Automated Risk Dashboard. Risk RSK-001: API latency exceeds SLA.",
            similarity=0.9,
            metadata={"project_id": "p1", "filename": "charter.docx", "file_type": "docx", "chunk_index": 0},
        )
        fake_retriever = SimpleNamespace(
            default_project_id="p1",
            retrieve_many=lambda *args, **kwargs: [fake_chunk],
        )

        mock_doc_json = {
            "project_name": "Risk Advisor",
            "user_stories": [
                {
                    "story_id": "US-001",
                    "user_role": "Project Manager",
                    "user_story": "As a Project Manager, I want an automated risk dashboard, so that risks are caught early.",
                    "acceptance_criteria": ["Displays extracted risks with severity", "Cites source documents"],
                    "priority": "High",
                    "source_evidence": ["[S1]"],
                }
            ],
            "risk_register": [
                {
                    "risk_id": "RSK-001",
                    "risk_description": "API latency exceeds SLA",
                    "risk_category": "Technical",
                    "probability": "Medium",
                    "impact": "Delays report generation",
                    "severity": "High",
                    "mitigation_strategy": "Enable response caching",
                    "responsible_person": None,
                    "source_evidence": ["[S1]"],
                }
            ],
            "action_items": [
                {
                    "action_id": "ACT-001",
                    "action_description": "Enable response caching",
                    "assigned_person": None,
                    "priority": "High",
                    "due_date": None,
                    "status": "Open",
                    "related_blocker": None,
                    "source_evidence": ["[S1]"],
                }
            ],
        }
        mock_llm = LLMClient(provider="mock", mock_responses=[json.dumps(mock_doc_json)])
        scope = ScopeAnalysisResult(
            project_id="p1",
            project_name="Risk Advisor",
            deliverables=[DeliverableItem(title="Automated Risk Dashboard")],
            sources_used=["charter.docx (chunk 0)"],
        )
        risks = RiskAnalysisResult(
            project_id="p1",
            risks=[RiskItem(risk_id="RSK-001", title="API latency", description="API latency exceeds SLA", severity="High")],
            delivery_forecast=DeliveryForecast(),
            sources_used=["charter.docx (chunk 0)"],
        )
        blockers = BlockerAnalysisResult(
            project_id="p1",
            blockers=[BlockerItem(blocker_id="BLK-001", description="Staging approval pending")],
            action_items=[ActionItem(task="Enable response caching", priority="High")],
            sources_used=["charter.docx (chunk 0)"],
        )

        agent = DocumentationGenerationAgent(retriever=fake_retriever, llm_client=mock_llm)
        result = agent.run(
            project_id="p1",
            scope_result=scope,
            risk_result=risks,
            blocker_result=blockers,
        )

        self.assertEqual(result.project_name, "Risk Advisor")
        self.assertEqual(len(result.user_stories), 1)
        self.assertEqual(result.user_stories[0].user_role, "Project Manager")
        self.assertTrue(any("charter.docx" in ev for ev in result.user_stories[0].source_evidence))
        self.assertEqual(len(result.risk_register), 1)
        self.assertIsNone(result.risk_register[0].responsible_person)
        self.assertEqual(len(result.action_items), 1)
        self.assertIsNone(result.action_items[0].assigned_person)
        self.assertIsNone(result.action_items[0].due_date)

    def test_documentation_api_generate_get_and_regenerate(self):
        temp_dir = Path(tempfile.mkdtemp(prefix="doc_gen_api_"))
        try:
            test_db = PlatformDatabase(db_path=temp_dir / "platform.db")
            tmp_uploads = temp_dir / "tmp_uploads"
            tmp_uploads.mkdir(parents=True, exist_ok=True)
            test_pipeline = RAGPipeline(
                chunk_size=300,
                chunk_overlap=50,
                collection_name="test_doc_gen",
                persist_directory=temp_dir / "chroma",
            )
            with patch.object(server, "_db", test_db), \
                 patch.object(server, "_pipeline", test_pipeline), \
                 patch.object(server, "UPLOADS_DIR", tmp_uploads), \
                 patch("app.core.config.LLM_PROVIDER", "mock"):
                client = TestClient(server.app)

                proj = client.post("/api/projects", json={"name": "DocGen Workspace"}).json()["project"]
                pid = proj["id"]

                doc_txt = (
                    "Goal: Build automated onboarding portal.\n"
                    "Deliverable: Onboarding Wizard Portal. Owner: Rohan. Due: Week 3.\n"
                    "Risk: Third-party KYC API timeout during peak load. Mitigation: Add retry queue.\n"
                    "Blocker: DevOps sandbox key approval blocked.\n"
                    "Action Item: Rohan to implement retry queue by Friday.\n"
                ).encode("utf-8")
                up = client.post(
                    f"/api/projects/{pid}/upload",
                    files=[("files", ("spec.txt", io.BytesIO(doc_txt), "text/plain"))],
                )
                self.assertEqual(up.status_code, 200)

                gen = client.post(f"/api/projects/{pid}/documentation/generate")
                self.assertEqual(gen.status_code, 200)
                doc_bundle = gen.json()["documentation"]
                self.assertGreater(len(doc_bundle["user_stories"]), 0)
                self.assertGreater(len(doc_bundle["risk_register"]), 0)
                self.assertGreater(len(doc_bundle["action_items"]), 0)

                fetched = client.get(f"/api/projects/{pid}/documentation")
                self.assertEqual(fetched.status_code, 200)
                self.assertEqual(fetched.json()["documentation"]["project_id"], pid)

                # Add more docs and regenerate
                extra = b"Deliverable: Audit Export Module. Risk: Export memory spike under large CSVs."
                client.post(
                    f"/api/projects/{pid}/upload",
                    files=[("files", ("extra_spec.txt", io.BytesIO(extra), "text/plain"))],
                )
                regen = client.post(f"/api/projects/{pid}/documentation/generate?regenerate=true")
                self.assertEqual(regen.status_code, 200)
                self.assertIn("documentation", regen.json())
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
