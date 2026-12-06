"""Unit tests for FastAPI endpoints in backend.app.api.server."""

import io
import sys
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.api.server import app


class TestAPIServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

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

        # CSS routes
        for path in ["/style.css", "/frontend/style.css"]:
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200, f"Failed for path: {path}")
            self.assertIn("container", res.text)

        # JS routes
        for path in ["/app.js", "/frontend/app.js"]:
            res = self.client.get(path)
            self.assertEqual(res.status_code, 200, f"Failed for path: {path}")
            self.assertIn("addEventListener", res.text)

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
