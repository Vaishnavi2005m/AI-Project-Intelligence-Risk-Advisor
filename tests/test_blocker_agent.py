"""Unit tests for app.agents.blocker_agent."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.agents.blocker_agent import BlockerActionAgent
from app.core.llm_client import LLMClient
from app.rag.retriever import RetrievedChunk


class TestBlockerAgent(unittest.TestCase):
    def test_blocker_detection_with_mock_llm(self):
        fake_chunk = RetrievedChunk(
            chunk_id="chunk_blocker_1",
            text="Meeting Notes: BLK-001 - Vector DB cluster permissions blocked by DevOps. Action Item: Alex to submit IAM ticket by Friday.",
            similarity=0.91,
            metadata={"filename": "meeting_notes.txt", "file_type": "txt", "chunk_index": 0},
        )
        fake_retriever = SimpleNamespace(
            default_project_id="test_proj",
            retrieve_many=lambda *args, **kwargs: [fake_chunk],
        )

        mock_payload = {
            "blockers": [
                {
                    "blocker_id": "BLK-001",
                    "description": "Vector DB cluster permissions blocked by DevOps",
                    "severity": "High",
                    "affected_area": "Infrastructure",
                    "suggested_resolution": "Submit IAM approval ticket",
                    "sources": ["[S1]"],
                }
            ],
            "pending_decisions": [
                {
                    "decision_id": "DEC-001",
                    "topic": "Managed ChromaDB vs Self-hosted",
                    "alternatives": ["AWS ECS", "Self-hosted EC2"],
                    "decision_maker": "Tech Lead",
                    "urgency": "High",
                    "sources": ["[S1]"],
                }
            ],
            "action_items": [
                {
                    "task": "Alex to submit IAM ticket",
                    "assignee": "Alex",
                    "deadline": "Friday",
                    "status": "Open",
                    "priority": "High",
                    "sources": ["[S1]"],
                }
            ],
        }
        mock_llm = LLMClient(provider="mock", mock_responses=[json.dumps(mock_payload)])

        agent = BlockerActionAgent(retriever=fake_retriever, llm_client=mock_llm)
        result = agent.run(project_id="test_proj")

        self.assertEqual(len(result.blockers), 1)
        self.assertEqual(result.blockers[0].blocker_id, "BLK-001")
        self.assertEqual(len(result.pending_decisions), 1)
        self.assertEqual(len(result.action_items), 1)
        self.assertEqual(result.action_items[0].assignee, "Alex")
        self.assertTrue(any("meeting_notes.txt" in s for s in result.sources_used))


if __name__ == "__main__":
    unittest.main()
