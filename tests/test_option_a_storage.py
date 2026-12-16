"""Tests for Phase 2: Option A Document Storage Behavior.

Verifies:
1. Temporary uploaded files are deleted ONLY after persistent ChromaDB indexing & retrieval verification.
2. When extraction/indexing/verification fails, temporary files are preserved (not silently deleted).
3. Up to 6 files can be uploaded simultaneously; >6 files is rejected cleanly.
4. Adding more documents later appends to existing project vectors without deleting prior knowledge.
5. Persistent ChromaDB retains chunks across a fresh RAGPipeline instantiation (restart simulation).
"""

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
from app.rag.retriever import Retriever
from app.services.rag_service import RAGPipeline


class TestOptionAStorage(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="option_a_test_"))
        self.db_path = self.temp_dir / "platform.db"
        self.chroma_dir = self.temp_dir / "chroma"
        self.tmp_uploads = self.temp_dir / "tmp_uploads"
        self.tmp_uploads.mkdir(parents=True, exist_ok=True)

        self.test_db = PlatformDatabase(db_path=self.db_path)
        self.test_pipeline = RAGPipeline(
            chunk_size=300,
            chunk_overlap=50,
            collection_name="test_option_a",
            persist_directory=self.chroma_dir,
        )
        self.patches = [
            patch.object(server, "_db", self.test_db),
            patch.object(server, "_pipeline", self.test_pipeline),
            patch.object(server, "UPLOADS_DIR", self.tmp_uploads),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(server.app)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_verified_temp_cleanup_and_restart_persistence(self):
        proj = self.client.post("/api/projects", json={"name": "Option A Project"}).json()["project"]
        pid = proj["id"]

        # Upload 2 documents together
        res = self.client.post(
            f"/api/projects/{pid}/upload",
            files=[
                ("files", ("charter.txt", io.BytesIO(b"Project Charter: Cloud migration milestone in Week 4."), "text/plain")),
                ("files", ("notes.txt", io.BytesIO(b"Meeting Notes: Database schema migration finalized."), "text/plain")),
            ],
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["uploaded_count"], 2)
        for item in body["results"]:
            self.assertTrue(item["verified"])
            self.assertTrue(item["temp_file_deleted"])

        # Confirm NO original temporary files remain on disk
        remaining_files = [p for p in self.tmp_uploads.rglob("*") if p.is_file()]
        self.assertEqual(remaining_files, [])

        # Add more documents later -> must append without deleting previous vectors
        res2 = self.client.post(
            f"/api/projects/{pid}/upload",
            files=[("files", ("extra.txt", io.BytesIO(b"Risk: DNS cutover delay during weekend window."), "text/plain"))],
        )
        self.assertEqual(res2.status_code, 200)
        docs = self.client.get(f"/api/projects/{pid}/documents").json()["documents"]
        self.assertEqual(len(docs), 3)

        # Simulate application restart by creating brand-new PlatformDatabase and RAGPipeline on same disk paths
        restarted_db = PlatformDatabase(db_path=self.db_path)
        restarted_pipeline = RAGPipeline(
            chunk_size=300,
            chunk_overlap=50,
            collection_name="test_option_a",
            persist_directory=self.chroma_dir,
        )
        self.assertEqual(len(restarted_db.list_documents(pid)), 3)
        self.assertGreaterEqual(restarted_pipeline.get_project_chunk_count(pid), 3)
        retriever = Retriever.from_pipeline(restarted_pipeline, default_project_id=pid)
        hits = retriever.retrieve("DNS cutover delay", project_id=pid)
        self.assertGreater(len(hits), 0)
        self.assertTrue(any("DNS cutover" in h.text for h in hits))

    def test_failed_processing_preserves_temp_file(self):
        proj = self.client.post("/api/projects", json={"name": "Failure Retention Project"}).json()["project"]
        pid = proj["id"]

        # Upload an empty TXT file -> fails extraction validation -> temp file MUST remain on disk
        res = self.client.post(
            f"/api/projects/{pid}/upload",
            files=[("files", ("empty.txt", io.BytesIO(b"   \n  "), "text/plain"))],
        )
        self.assertEqual(res.status_code, 400)
        docs = self.client.get(f"/api/projects/{pid}/documents").json()["documents"]
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["status"], "failed")
        self.assertEqual(docs[0]["verified"], 0)
        self.assertTrue(Path(docs[0]["stored_path"]).is_file())

    def test_max_six_files_enforced(self):
        proj = self.client.post("/api/projects", json={"name": "Batch Limit Project"}).json()["project"]
        pid = proj["id"]
        seven_files = [
            ("files", (f"doc_{i}.txt", io.BytesIO(f"Content for document {i}".encode()), "text/plain"))
            for i in range(7)
        ]
        res = self.client.post(f"/api/projects/{pid}/upload", files=seven_files)
        self.assertEqual(res.status_code, 400)
        self.assertIn("6", res.json()["detail"])


if __name__ == "__main__":
    unittest.main()
