"""Tests for Phase 5: Conversational Project Intelligence Assistant."""

import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.api import server
from app.core.database import PlatformDatabase
from app.services.rag_service import RAGPipeline


class TestConversationalAssistant(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="chat_assist_"))
        self.test_db = PlatformDatabase(db_path=self.temp_dir / "platform.db")
        self.tmp_uploads = self.temp_dir / "tmp_uploads"
        self.tmp_uploads.mkdir(parents=True, exist_ok=True)
        self.test_pipeline = RAGPipeline(
            chunk_size=300,
            chunk_overlap=50,
            collection_name="test_chat_assistant",
            persist_directory=self.temp_dir / "chroma",
        )
        self.patches = [
            patch.object(server, "_db", self.test_db),
            patch.object(server, "_pipeline", self.test_pipeline),
            patch.object(server, "UPLOADS_DIR", self.tmp_uploads),
            patch("app.core.config.LLM_PROVIDER", "mock"),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(server.app)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_milestone3_questions_missing_evidence_and_history_isolation(self):
        proj_a = self.client.post("/api/projects", json={"name": "Apollo Portal"}).json()["project"]["id"]
        proj_b = self.client.post("/api/projects", json={"name": "Empty Beta"}).json()["project"]["id"]

        doc_a = (
            "Project Charter: Apollo Portal.\n"
            "Goal: Build student analytics dashboard.\n"
            "Deliverable: Analytics API (In Progress, Due: Week 4).\n"
            "Risk RSK-001: Database connection pool saturation under load. Mitigation: Enable PgBouncer.\n"
            "Blocker BLK-001: Cloud staging VPC blocked pending security sign-off.\n"
            "Pending Decision DEC-001: Choose Redis vs Memcached for query caching.\n"
            "Action Item: Priya to request VPC sign-off by Friday.\n"
        ).encode("utf-8")
        self.client.post(
            f"/api/projects/{proj_a}/upload",
            files=[("files", ("apollo_brief.txt", io.BytesIO(doc_a), "text/plain"))],
        )
        # Analyze Apollo Portal so health & summary are available
        self.client.post(f"/api/projects/{proj_a}/analyze")

        questions = [
            "Are we on track?",
            "What are our biggest risks?",
            "Which deliverables are pending?",
            "What blockers are unresolved?",
            "What decisions are pending?",
            "What should our team prioritize next?",
            "Summarize the current project status.",
        ]
        for q in questions:
            res = self.client.post(f"/api/projects/{proj_a}/chat", json={"question": q})
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["answer"].strip())
            self.assertGreater(body["chunks_used"], 0)
            self.assertTrue(any("apollo_brief.txt" in s for s in body["sources"]))

        # Missing evidence on a topic absent from Apollo docs
        missing = self.client.post(
            f"/api/projects/{proj_a}/chat",
            json={"question": "What is the submarine propulsion budget?"},
        )
        self.assertEqual(missing.status_code, 200)
        self.assertFalse(missing.json()["has_sufficient_evidence"])
        self.assertIn("could not find evidence", missing.json()["answer"].lower())

        # Empty project must NOT see Apollo Portal's chunks
        empty_res = self.client.post(
            f"/api/projects/{proj_b}/chat",
            json={"question": "What are our biggest risks?"},
        )
        self.assertEqual(empty_res.status_code, 200)
        self.assertEqual(empty_res.json()["chunks_used"], 0)
        self.assertNotIn("PgBouncer", empty_res.json()["answer"])

        # Per-project conversation history preserved & isolated
        hist_a = self.client.get(f"/api/projects/{proj_a}/chat").json()["messages"]
        hist_b = self.client.get(f"/api/projects/{proj_b}/chat").json()["messages"]
        self.assertEqual(len(hist_a), (len(questions) + 1) * 2)
        self.assertEqual(len(hist_b), 2)


if __name__ == "__main__":
    unittest.main()
