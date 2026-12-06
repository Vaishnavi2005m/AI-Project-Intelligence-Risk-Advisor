"""Unit tests for app.rag.retriever."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.rag.retriever import RetrievedChunk, Retriever, build_context


class TestRetriever(unittest.TestCase):
    def test_build_where_filters(self):
        # Empty
        self.assertIsNone(Retriever.build_where())

        # Project only
        self.assertEqual(Retriever.build_where(project_id="proj_1"), {"project_id": "proj_1"})

        # File type only
        self.assertEqual(Retriever.build_where(file_types=["pdf"]), {"file_type": "pdf"})

        # Multiple file types
        self.assertEqual(
            Retriever.build_where(file_types=["pdf", "docx"]),
            {"file_type": {"$in": ["pdf", "docx"]}},
        )

        # Both project and multiple file types
        expected = {
            "$and": [
                {"project_id": "proj_1"},
                {"file_type": {"$in": ["pdf", "docx"]}},
            ]
        }
        self.assertEqual(Retriever.build_where(project_id="proj_1", file_types=["pdf", "docx"]), expected)

    def test_retrieve_chunks_and_formatting(self):
        fake_embedder = SimpleNamespace(embed_text=lambda text: [0.1] * 384)
        fake_store = SimpleNamespace(
            query_by_embedding=lambda query_embedding, n_results, where: [
                {
                    "chunk_id": "chunk_1",
                    "text": "Project goal is building an automated system.",
                    "similarity": 0.85,
                    "metadata": {"filename": "charter.docx", "file_type": "docx", "chunk_index": 0},
                },
                {
                    "chunk_id": "chunk_2",
                    "text": "Key risk is API latency exceeding threshold.",
                    "similarity": 0.72,
                    "metadata": {"filename": "risk.csv", "file_type": "csv", "chunk_index": 1},
                },
            ]
        )

        retriever = Retriever(embedder=fake_embedder, vector_store=fake_store, default_project_id="proj_1")
        chunks = retriever.retrieve("project risks", n_results=2)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].filename, "charter.docx")
        self.assertEqual(chunks[1].filename, "risk.csv")

        # Test context formatting via build_context
        context, sources = build_context(chunks)
        self.assertIn("[S1]", context)
        self.assertIn("[S2]", context)
        self.assertIn("charter.docx (chunk 0)", sources["S1"].citation())
        self.assertIn("risk.csv (chunk 1)", sources["S2"].citation())

    def test_retrieve_many_deduplication(self):
        fake_embedder = SimpleNamespace(embed_text=lambda text: [0.1] * 384)
        # Store returns duplicate chunk_1 for query 1 and query 2
        fake_store = SimpleNamespace(
            query_by_embedding=lambda query_embedding, n_results, where: [
                {
                    "chunk_id": "chunk_1",
                    "text": "Repeated content",
                    "similarity": 0.9,
                    "metadata": {"filename": "doc.txt", "file_type": "txt", "chunk_index": 0},
                }
            ]
        )
        retriever = Retriever(embedder=fake_embedder, vector_store=fake_store)
        chunks = retriever.retrieve_many(["query 1", "query 2"], n_per_query=2)
        # Should be de-duplicated to 1 chunk
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "chunk_1")


if __name__ == "__main__":
    unittest.main()
