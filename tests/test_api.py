"""Unit tests for FastAPI endpoints in backend.app.api.server."""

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


class TestAPIServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = Path(tempfile.mkdtemp(prefix="test_api_"))
        cls.test_db = PlatformDatabase(db_path=cls.temp_dir / "platform.db")
        cls.tmp_uploads = cls.temp_dir / "tmp_uploads"
        cls.tmp_uploads.mkdir(parents=True, exist_ok=True)
        cls.test_pipeline = RAGPipeline(
            chunk_size=300,
            chunk_overlap=50,
            collection_name="test_api_collection",
            persist_directory=cls.temp_dir / "chroma",
        )
        cls.patches = [
            patch.object(server, "_db", cls.test_db),
            patch.object(server, "_pipeline", cls.test_pipeline),
            patch.object(server, "UPLOADS_DIR", cls.tmp_uploads),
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

    def test_status_endpoint(self):
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "healthy")
        self.assertIn("llm_provider", data)

    def test_static_routes(self):
        # Index routes
        for path in ["/", "/index.html", "/frontend", "/frontend/index.html"]:
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200, f"Failed for path: {path}")
            self.assertIn("AI Project Intelligence", res.text)
            self.assertIn("Workspace", res.text)
            self.assertIn("Project Insights", res.text)
            self.assertIn("Documentation", res.text)
            self.assertIn("Project Health", res.text)
            self.assertIn("Project AI Assistant", res.text)
            self.assertIn("floatingAssistantRoot", res.text)

        # CSS routes
        for path in ["/style.css", "/frontend/style.css"]:
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200, f"Failed for path: {path}")
            self.assertIn("container", res.text)
            self.assertIn("floating-assistant-root", res.text)

        # JS routes
        for path in ["/app.js", "/frontend/app.js"]:
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200, f"Failed for path: {path}")
            self.assertIn("addEventListener", res.text)
            self.assertIn("assistantLauncherBtn", res.text)

    def test_upload_txt_file(self):
        file_content = b"Project charter test upload content for API verification."
        file_obj = io.BytesIO(file_content)
        response = self.client.post(
            "/api/upload",
            files={"file": ("test_upload_sample.txt", file_obj, "text/plain")},
            data={"project_id": "test_api_project"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data.get("success"))
        self.assertEqual(data.get("format"), "txt")

    def test_upload_invalid_extension(self):
        file_content = b"binary exe content"
        file_obj = io.BytesIO(file_content)
        response = self.client.post(
            "/api/upload",
            files={"file": ("test_bad.exe", file_obj, "application/octet-stream")},
            data={"project_id": "test_api_project"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Unsupported format", response.json()["detail"])

    def test_analyze_endpoint(self):
        response = self.client.post("/api/analyze?project_id=test_api_project")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("scope", data)
        self.assertIn("risks", data)
        self.assertIn("blockers", data)


if __name__ == "__main__":
    unittest.main()
