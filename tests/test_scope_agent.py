"""Unit tests for app.agents.scope_agent."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.agents.scope_agent import ScopeExtractionAgent
from app.core.llm_client import LLMClient
from app.rag.retriever import RetrievedChunk


class TestScopeAgent(unittest.TestCase):
    def test_scope_extraction_with_mock_llm(self):
        # 1. Fake chunks from retriever
        fake_chunk = RetrievedChunk(
            chunk_id="chunk_scope_1",
            text="The project goal is to build an automated intelligence platform. Deliverables include Document Ingestion Pipeline due in Sprint 1.",
            similarity=0.88,
            metadata={"filename": "charter.docx", "file_type": "docx", "chunk_index": 0},
        )
        fake_retriever = SimpleNamespace(
            default_project_id="test_proj",
            retrieve_many=lambda *args, **kwargs: [fake_chunk],
        )

        # 2. Canned JSON response from mock LLM
        mock_payload = {
            "project_name": "AI Intelligence Platform",
            "project_goal": "Build an automated intelligence platform",
            "in_scope": ["Document Ingestion Pipeline", "RAG Search"],
            "out_of_scope": ["Custom LLM training"],
            "deliverables": [
                {
                    "title": "Document Ingestion Pipeline",
                    "description": "Multi-format document parsing",
                    "owner": "Data Team",
                    "due_date": "Sprint 1",
                    "status": "In Progress",
                    "sources": ["[S1]"],
                }
            ],
            "milestones": [
                {
                    "name": "Phase 1 Launch",
                    "target_date": "2026-12-01",
                    "deliverables": ["Document Ingestion Pipeline"],
                    "status": "Active",
                    "sources": ["[S1]"],
                }
            ],
            "roles_and_responsibilities": {"Data Team": "Build ingestion pipeline"},
        }
        mock_llm = LLMClient(provider="mock", mock_responses=[json.dumps(mock_payload)])

        # 3. Execute agent
        agent = ScopeExtractionAgent(retriever=fake_retriever, llm_client=mock_llm)
        result = agent.run(project_id="test_proj")

        # 4. Assertions
        self.assertEqual(result.project_name, "AI Intelligence Platform")
        self.assertEqual(result.project_goal, "Build an automated intelligence platform")
        self.assertEqual(len(result.deliverables), 1)
        self.assertEqual(result.deliverables[0].title, "Document Ingestion Pipeline")
        self.assertEqual(len(result.milestones), 1)
        self.assertTrue(any("charter.docx" in s for s in result.sources_used))


if __name__ == "__main__":
    unittest.main()
