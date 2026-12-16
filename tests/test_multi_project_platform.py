"""End-to-end tests for Multi-Project Management, Multi-File Upload, Strict ChromaDB Isolation,
Multi-Agent Execution, and Grounded Project Chat.
"""

import io
import json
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
from app.rag.retriever import Retriever
from app.services.rag_service import RAGPipeline


class TestMultiProjectPlatform(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="multi_proj_test_"))
        cls.test_db = PlatformDatabase(db_path=cls.temp_dir / "platform.db")
        cls.test_uploads = cls.temp_dir / "uploads"
        cls.test_uploads.mkdir(parents=True, exist_ok=True)
        cls.test_pipeline = RAGPipeline(
            chunk_size=300,
            chunk_overlap=50,
            collection_name="test_multi_project_isolation",
            persist_directory=cls.temp_dir / "chroma",
        )

        cls.patches = [
            patch.object(server, "_db", cls.test_db),
            patch.object(server, "_pipeline", cls.test_pipeline),
            patch.object(server, "UPLOADS_DIR", cls.test_uploads),
            patch("app.core.config.LLM_PROVIDER", "mock"),
        ]
        for p in cls.patches:
            p.start()

        cls.client = TestClient(server.app)

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_end_to_end_multi_project_isolation_and_agents(self):
        # 1. Create two independent projects
        res_a = self.client.post(
            "/api/projects",
            json={
                "name": "Project Alpha E-Commerce",
                "description": "Checkout redesign and Stripe payment gateway integration",
            },
        )
        self.assertEqual(res_a.status_code, 201)
        proj_a = res_a.json()["project"]
        id_a = proj_a["id"]

        res_b = self.client.post(
            "/api/projects",
            json={
                "name": "Project Beta Hospital Triage",
                "description": "Emergency cardiology intake and HL7 FHIR integration",
            },
        )
        self.assertEqual(res_b.status_code, 201)
        proj_b = res_b.json()["project"]
        id_b = proj_b["id"]
        self.assertNotEqual(id_a, id_b)

        # 2. Upload multiple files simultaneously to Project A
        alpha_notes = (
            "Project Alpha E-Commerce Checkout Platform.\n"
            "Goal: Upgrade shopping cart and Stripe payment gateway for mobile checkout.\n"
            "Deliverable: Mobile Checkout Portal. Owner: Priya. Due: Week 3.\n"
            "Risk: Stripe webhook latency spike during flash sales. Mitigation: Add Redis queue.\n"
            "Blocker: Merchant sandbox API credentials pending approval from Finance.\n"
            "Action Item: Priya to request Stripe sandbox keys by Friday.\n"
        ).encode("utf-8")
        alpha_csv = (
            "Risk_ID,Category,Description,Severity,Mitigation_Plan\n"
            "RSK-A1,Technical,Cart session timeout on iOS Safari,High,Persist session in Redis\n"
        ).encode("utf-8")

        up_a = self.client.post(
            f"/api/projects/{id_a}/upload",
            files=[
                ("files", ("alpha_charter.txt", io.BytesIO(alpha_notes), "text/plain")),
                ("files", ("alpha_risks.csv", io.BytesIO(alpha_csv), "text/csv")),
            ],
        )
        self.assertEqual(up_a.status_code, 200)
        self.assertEqual(up_a.json()["uploaded_count"], 2)

        # 3. Upload different files to Project B
        beta_notes = (
            "Project Beta Hospital Cardiology Triage.\n"
            "Goal: Build patient intake dashboard with HL7 FHIR vitals ingestion.\n"
            "Deliverable: Emergency Triage Dashboard. Owner: Dr. Mehta. Due: Week 5.\n"
            "Risk: HL7 FHIR feed delay in ICU ward. Mitigation: Deploy local edge buffer.\n"
            "Blocker: Hospital HIPAA security audit sign-off blocked pending encryption review.\n"
            "Action Item: Dr. Mehta to complete HIPAA encryption checklist by Monday.\n"
        ).encode("utf-8")

        up_b = self.client.post(
            f"/api/projects/{id_b}/upload",
            files=[
                ("files", ("beta_triage.txt", io.BytesIO(beta_notes), "text/plain")),
            ],
        )
        self.assertEqual(up_b.status_code, 200)
        self.assertEqual(up_b.json()["uploaded_count"], 1)

        # Invalid upload check
        bad_up = self.client.post(
            f"/api/projects/{id_a}/upload",
            files=[("files", ("malware.exe", io.BytesIO(b"mz"), "application/octet-stream"))],
        )
        self.assertEqual(bad_up.status_code, 400)

        # 4. Verify each project displays only its own documents
        docs_a = self.client.get(f"/api/projects/{id_a}/documents").json()["documents"]
        docs_b = self.client.get(f"/api/projects/{id_b}/documents").json()["documents"]
        self.assertEqual({d["filename"] for d in docs_a}, {"alpha_charter.txt", "alpha_risks.csv"})
        self.assertEqual({d["filename"] for d in docs_b}, {"beta_triage.txt"})

        # 5. Verify ChromaDB retrieval is project-specific
        retriever = Retriever.from_pipeline(self.test_pipeline)
        chunks_a = retriever.retrieve("payment checkout stripe HIPAA FHIR", n_results=5, project_id=id_a)
        chunks_b = retriever.retrieve("payment checkout stripe HIPAA FHIR", n_results=5, project_id=id_b)
        self.assertTrue(all(c.metadata.get("project_id") == id_a for c in chunks_a))
        self.assertTrue(all(c.metadata.get("project_id") == id_b for c in chunks_b))
        self.assertFalse(any("HIPAA" in c.text or "FHIR" in c.text for c in chunks_a))
        self.assertFalse(any("Stripe" in c.text or "Safari" in c.text for c in chunks_b))

        # 6. Run all 3 agents on Project A
        ana_a = self.client.post(f"/api/projects/{id_a}/analyze")
        self.assertEqual(ana_a.status_code, 200)
        dossier_a = ana_a.json()["dossier"]
        text_a = json.dumps(dossier_a)
        self.assertIn("Stripe", text_a)
        self.assertNotIn("HIPAA", text_a)
        self.assertNotIn("Cardiology", text_a)
        self.assertGreaterEqual(dossier_a["health_score"], 0)
        self.assertLessEqual(dossier_a["health_score"], 100)

        # Verify saved analysis endpoint returns persisted dossier
        saved_a = self.client.get(f"/api/projects/{id_a}/analysis")
        self.assertEqual(saved_a.status_code, 200)
        self.assertEqual(saved_a.json()["analysis"]["dossier"]["project_id"], id_a)

        # 7. Run all 3 agents on Project B
        ana_b = self.client.post(f"/api/projects/{id_b}/analyze")
        self.assertEqual(ana_b.status_code, 200)
        dossier_b = ana_b.json()["dossier"]
        text_b = json.dumps(dossier_b)
        self.assertIn("HIPAA", text_b)
        self.assertNotIn("Stripe", text_b)
        self.assertNotIn("Safari", text_b)

        # 8. Verify project-specific chatbot answers do not mix projects
        chat_a = self.client.post(
            f"/api/projects/{id_a}/chat",
            json={"question": "What are the blockers and payment risks?"},
        )
        self.assertEqual(chat_a.status_code, 200)
        ans_a = chat_a.json()["answer"]
        self.assertNotIn("HIPAA", ans_a)
        self.assertNotIn("Cardiology", ans_a)
        self.assertTrue(any("alpha_" in s for s in chat_a.json()["sources"]))

        chat_b = self.client.post(
            f"/api/projects/{id_b}/chat",
            json={"question": "What are the blockers and compliance issues?"},
        )
        self.assertEqual(chat_b.status_code, 200)
        ans_b = chat_b.json()["answer"]
        self.assertNotIn("Stripe", ans_b)
        self.assertNotIn("Safari", ans_b)
        self.assertTrue(any("beta_triage.txt" in s for s in chat_b.json()["sources"]))

        # 9. Verify individual document removal & project deletion cleanup
        doc_to_del = next(d["id"] for d in docs_a if d["filename"] == "alpha_risks.csv")
        del_doc_res = self.client.delete(f"/api/projects/{id_a}/documents/{doc_to_del}")
        self.assertEqual(del_doc_res.status_code, 200)
        self.assertGreater(del_doc_res.json()["deleted_vectors"], 0)
        remaining_a = self.client.get(f"/api/projects/{id_a}/documents").json()["documents"]
        self.assertEqual([d["filename"] for d in remaining_a], ["alpha_charter.txt"])

        del_proj_b = self.client.delete(f"/api/projects/{id_b}")
        self.assertEqual(del_proj_b.status_code, 200)
        self.assertGreater(del_proj_b.json()["deleted_vectors"], 0)
        self.assertEqual(self.test_pipeline.get_project_chunk_count(id_b), 0)
        self.assertGreater(self.test_pipeline.get_project_chunk_count(id_a), 0)


if __name__ == "__main__":
    unittest.main()
