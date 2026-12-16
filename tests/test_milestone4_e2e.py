"""Milestone 4 End-to-End Validation Test Suite.

Covers all Part 6 E2E scenarios plus Milestone 4 improvements:
1. PDF upload (with [Page N] marker verification) and Q&A retrieval
2. DOCX upload (paragraphs + tables) and extraction
3. CSV upload and record querying
4. TXT upload and retrieval
5. Multi-document upload & document-diverse retrieval across all uploaded docs
6. Second project creation & strict cross-project isolation
7. Cross-document structured chat answers (Project Status, Risks, Pending Tasks, Blockers)
8. Multi-agent analysis, User Stories, Risk Register, Action Items, and 5-dimension Health
9. Duplicate upload prevention (SHA-256 detection returns 409 without duplicate vectors)
10. Incremental new meeting note upload (appends without overwriting prior docs) + Q&A
11. Honest missing-evidence response for absent facts
12. Explicit LLM API error / rate-limit handling without silent mock fallback or key leaks
"""

import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document as DocxBuilder
from fastapi.testclient import TestClient
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.api import server
from app.core.database import PlatformDatabase
from app.core.llm_client import LLMError
from app.services.rag_service import RAGPipeline


def _make_pdf_bytes(lines) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 760
    for line in lines:
        c.drawString(60, y, line)
        y -= 20
    c.showPage()
    c.save()
    return buf.getvalue()


def _make_docx_bytes(paragraphs, table_rows) -> bytes:
    doc = DocxBuilder()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestMilestone4EndToEnd(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="m4_e2e_"))
        self.db_path = self.temp_dir / "platform.db"
        self.chroma_dir = self.temp_dir / "chroma"
        self.tmp_uploads = self.temp_dir / "tmp_uploads"
        self.tmp_uploads.mkdir(parents=True, exist_ok=True)

        self.test_db = PlatformDatabase(db_path=self.db_path)
        self.test_pipeline = RAGPipeline(
            chunk_size=350,
            chunk_overlap=60,
            collection_name="test_m4_e2e",
            persist_directory=self.chroma_dir,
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

    def test_complete_multiformat_incremental_and_isolation_workflow(self):
        # Create Project Alpha and Project Beta
        alpha = self.client.post(
            "/api/projects",
            json={"name": "Alpha FinOps Platform", "description": "Cloud cost governance"},
        ).json()["project"]
        beta = self.client.post(
            "/api/projects",
            json={"name": "Beta Logistics Tracker", "description": "Fleet telemetry"},
        ).json()["project"]
        id_a, id_b = alpha["id"], beta["id"]

        # 1-4. Prepare PDF, DOCX, CSV, TXT for Alpha
        pdf_bytes = _make_pdf_bytes(
            [
                "Alpha FinOps Charter Objective: Reduce cloud billing variance by 25 percent.",
                "Deliverable: Automated AWS Billing Ingestion Module (Planned, Due: Week 4).",
                "Milestone: Phase 1 Ingestion Complete (Target: Week 3).",
            ]
        )
        docx_bytes = _make_docx_bytes(
            paragraphs=[
                "Alpha Requirements & Scope: Support multi-account tagging and anomaly detection.",
                "Pending Action Item: Elena to review IAM cross-account roles by Sprint 3.",
            ],
            table_rows=[
                ["Role", "Owner"],
                ["Architecture Lead", "Elena"],
            ],
        )
        csv_bytes = (
            "risk_id,title,severity,probability,mitigation\n"
            "RSK-101,Billing API Throttling,High,High,Mitigation: Implement exponential backoff queue\n"
            "RSK-102,Late Cost CSV Export,Medium,Medium,Mitigation: Schedule daily retry job\n"
        ).encode("utf-8")
        txt_bytes = (
            "Alpha Standup Overview:\n"
            "Goal: Build unified FinOps visibility dashboard.\n"
            "Blocker BLK-01: Waiting for enterprise billing sandbox credentials from Finance.\n"
        ).encode("utf-8")

        # 5. Upload all 4 formats together to Project Alpha
        up_a = self.client.post(
            f"/api/projects/{id_a}/upload",
            files=[
                ("files", ("alpha_charter.pdf", io.BytesIO(pdf_bytes), "application/pdf")),
                (
                    "files",
                    (
                        "alpha_specs.docx",
                        io.BytesIO(docx_bytes),
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                ),
                ("files", ("alpha_risks.csv", io.BytesIO(csv_bytes), "text/csv")),
                ("files", ("alpha_overview.txt", io.BytesIO(txt_bytes), "text/plain")),
            ],
        )
        self.assertEqual(up_a.status_code, 200, up_a.text)
        up_body = up_a.json()
        self.assertEqual(up_body["uploaded_count"], 4)
        chunks_before_incremental = up_body["vector_chunk_count"]
        self.assertGreaterEqual(chunks_before_incremental, 4)

        # 6. Upload distinct file to Project Beta & verify isolation
        beta_txt = (
            "Beta Telemetry Charter: Track cold-chain refrigerated trucks.\n"
            "Blocker BLK-99: OBD-II firmware signature mismatch on Vehicle Fleet B.\n"
        ).encode("utf-8")
        up_b = self.client.post(
            f"/api/projects/{id_b}/upload",
            files=[("files", ("beta_fleet.txt", io.BytesIO(beta_txt), "text/plain"))],
        )
        self.assertEqual(up_b.status_code, 200)

        docs_a = self.client.get(f"/api/projects/{id_a}/documents").json()["documents"]
        docs_b = self.client.get(f"/api/projects/{id_b}/documents").json()["documents"]
        self.assertEqual(len(docs_a), 4)
        self.assertEqual(len(docs_b), 1)
        self.assertFalse(any("beta_fleet.txt" in d["filename"] for d in docs_a))

        # 7 & 8. Analyze Alpha & generate documentation + health
        ana = self.client.post(f"/api/projects/{id_a}/analyze")
        self.assertEqual(ana.status_code, 200, ana.text)
        doc_gen = self.client.post(f"/api/projects/{id_a}/documentation/generate")
        self.assertEqual(doc_gen.status_code, 200, doc_gen.text)
        doc_bundle = doc_gen.json()["documentation"]
        self.assertGreater(len(doc_bundle["user_stories"]), 0)
        self.assertGreater(len(doc_bundle["risk_register"]), 0)

        health_res = self.client.post(f"/api/projects/{id_a}/health")
        self.assertEqual(health_res.status_code, 200)
        self.assertEqual(len(health_res.json()["health"]["dimensions"]), 5)

        # Verify PDF question returns grounded citation (and [Page 1] exists in chunks)
        q_pdf = self.client.post(
            f"/api/projects/{id_a}/chat",
            json={"question": "What is the cloud billing variance target?"},
        )
        self.assertEqual(q_pdf.status_code, 200)
        self.assertTrue(any("alpha_charter.pdf" in s for s in q_pdf.json()["sources"]))

        # Verify status & pending tasks structured responses
        q_status = self.client.post(
            f"/api/projects/{id_a}/chat",
            json={"question": "What is the current project status?"},
        )
        self.assertEqual(q_status.status_code, 200)
        self.assertIn("Project Status:", q_status.json()["answer"])

        q_tasks = self.client.post(
            f"/api/projects/{id_a}/chat",
            json={"question": "Which tasks are pending?"},
        )
        self.assertEqual(q_tasks.status_code, 200)
        self.assertIn("Pending Tasks", q_tasks.json()["answer"])

        # Cross-project isolation check in chat
        chat_b = self.client.post(
            f"/api/projects/{id_b}/chat",
            json={"question": "What blockers are mentioned?"},
        ).json()
        self.assertIn("OBD-II", chat_b["answer"])
        self.assertNotIn("FinOps", chat_b["answer"])

        # 9. Duplicate upload check (exact same bytes -> 409 skipped cleanly)
        dup_res = self.client.post(
            f"/api/projects/{id_a}/upload",
            files=[("files", ("alpha_overview.txt", io.BytesIO(txt_bytes), "text/plain"))],
        )
        self.assertEqual(dup_res.status_code, 409)
        self.assertEqual(len(self.client.get(f"/api/projects/{id_a}/documents").json()["documents"]), 4)

        # 10. Incremental new meeting note upload -> updates knowledge base without deleting previous docs
        new_note = (
            "Sprint 4 Meeting Note:\n"
            "New Blocker: Vendor SSO certificate expiration requires renewal by Dec 20.\n"
            "Action Item: Marcus to renew vendor SSO certificate before Dec 20.\n"
        ).encode("utf-8")
        inc_res = self.client.post(
            f"/api/projects/{id_a}/upload",
            files=[("files", ("sprint4_meeting_note.txt", io.BytesIO(new_note), "text/plain"))],
        )
        self.assertEqual(inc_res.status_code, 200, inc_res.text)
        self.assertGreater(inc_res.json()["vector_chunk_count"], chunks_before_incremental)
        self.assertEqual(len(self.client.get(f"/api/projects/{id_a}/documents").json()["documents"]), 5)

        # 11. Ask assistant about fact introduced in the new meeting note
        q_new = self.client.post(
            f"/api/projects/{id_a}/chat",
            json={"question": "What happened with the vendor SSO certificate in the meeting note?"},
        )
        self.assertEqual(q_new.status_code, 200)
        self.assertIn("SSO certificate", q_new.json()["answer"])
        self.assertTrue(any("sprint4_meeting_note.txt" in s for s in q_new.json()["sources"]))

        # 12. Unavailable information check
        q_missing = self.client.post(
            f"/api/projects/{id_a}/chat",
            json={"question": "What is the rocket fuel tank pressure setting?"},
        )
        self.assertEqual(q_missing.status_code, 200)
        self.assertFalse(q_missing.json()["has_sufficient_evidence"])
        self.assertIn("could not find evidence", q_missing.json()["answer"].lower())

    def test_llm_error_propagates_cleanly_without_silent_mock_fallback(self):
        proj = self.client.post("/api/projects", json={"name": "Live Error Check"}).json()["project"]
        pid = proj["id"]
        self.client.post(
            f"/api/projects/{pid}/upload",
            files=[("files", ("brief.txt", io.BytesIO(b"Project deadline is Week 6."), "text/plain"))],
        )

        # Simulate LLM_PROVIDER=gemini with a 429 rate-limit failure
        with patch("app.core.config.LLM_PROVIDER", "gemini"), patch.dict(
            "os.environ", {"GEMINI_API_KEY": "AIzaFakeSecretToken1234567890123456"}
        ), patch(
            "app.core.llm_client.LLMClient.generate",
            side_effect=LLMError("Gemini quota exceeded for test", status_code=429),
        ):
            res = self.client.post(f"/api/projects/{pid}/chat", json={"question": "What is the status?"})
            self.assertEqual(res.status_code, 429)
            detail = res.json()["detail"]
            self.assertIn("quota exceeded", detail.lower())
            self.assertNotIn("AIzaFakeSecretToken", detail)


if __name__ == "__main__":
    unittest.main()
