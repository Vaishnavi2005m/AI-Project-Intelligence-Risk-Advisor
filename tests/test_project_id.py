"""Unit tests for multi-project isolation (project_id)."""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.rag.chunker import TextChunk
from app.rag.embedder import EmbeddingGenerator
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore


class TestProjectIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.vector_store = VectorStore(
            collection_name="test_isolation",
            persist_directory=cls.temp_dir,
            in_memory=True,
        )
        cls.embedder = EmbeddingGenerator()
        cls.retriever = Retriever(embedder=cls.embedder, vector_store=cls.vector_store)

        # Add chunks for project_alpha
        texts_alpha = ["Alpha project charter: AI pipeline", "Alpha risk: server cost"]
        embeddings_alpha = cls.embedder.embed_texts(texts_alpha)
        chunks_alpha = [
            TextChunk(
                chunk_id="alpha_1",
                text=texts_alpha[0],
                metadata={"project_id": "project_alpha", "filename": "alpha_charter.txt", "file_type": "txt"},
            ),
            TextChunk(
                chunk_id="alpha_2",
                text=texts_alpha[1],
                metadata={"project_id": "project_alpha", "filename": "alpha_risks.txt", "file_type": "txt"},
            ),
        ]
        cls.vector_store.add_chunks(chunks=chunks_alpha, embeddings=embeddings_alpha)

        # Add chunks for project_beta
        texts_beta = ["Beta project charter: Mobile app", "Beta risk: app store rejection"]
        embeddings_beta = cls.embedder.embed_texts(texts_beta)
        chunks_beta = [
            TextChunk(
                chunk_id="beta_1",
                text=texts_beta[0],
                metadata={"project_id": "project_beta", "filename": "beta_charter.txt", "file_type": "txt"},
            ),
            TextChunk(
                chunk_id="beta_2",
                text=texts_beta[1],
                metadata={"project_id": "project_beta", "filename": "beta_risks.txt", "file_type": "txt"},
            ),
        ]
        cls.vector_store.add_chunks(chunks=chunks_beta, embeddings=embeddings_beta)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_alpha_isolation(self):
        chunks = self.retriever.retrieve("charter and risk", project_id="project_alpha", n_results=5)
        self.assertGreater(len(chunks), 0)
        for c in chunks:
            self.assertEqual(c.metadata.get("project_id"), "project_alpha")

    def test_beta_isolation(self):
        chunks = self.retriever.retrieve("charter and risk", project_id="project_beta", n_results=5)
        self.assertGreater(len(chunks), 0)
        for c in chunks:
            self.assertEqual(c.metadata.get("project_id"), "project_beta")


if __name__ == "__main__":
    unittest.main()
