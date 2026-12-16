"""Unit tests for app.agents.orchestrator."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.agents.orchestrator import AgentOrchestrator
from app.core.llm_client import LLMClient
from app.rag.retriever import RetrievedChunk


class TestAgentOrchestrator(unittest.TestCase):
    def test_orchestrator_full_run(self):
        fake_chunk = RetrievedChunk(
            chunk_id="chunk_orch_1",
            text="Project Charter & Risks: Building AI system. Risk RSK-01 is latency. Blocker BLK-01 is DevOps access.",
            similarity=0.9,
            metadata={"filename": "charter.docx", "file_type": "docx", "chunk_index": 0},
        )
        fake_retriever = SimpleNamespace(
            default_project_id="default",
            retrieve_many=lambda *args, **kwargs: [fake_chunk],
        )

        scope_mock = {
            "project_name": "Project Alpha",
            "project_goal": "Deliver intelligent AI insights",
            "in_scope": ["Document Ingestion", "Agent Intelligence"],
            "out_of_scope": [],
            "deliverables": [{"title": "RAG API", "description": "Backend API", "owner": "Backend Lead", "due_date": "Week 2", "status": "Done", "sources": ["[S1]"]}],
            "milestones": [{"name": "M1", "target_date": "Week 2", "deliverables": ["RAG API"], "status": "Complete", "sources": ["[S1]"]}],
            "roles_and_responsibilities": {"Backend Lead": "FastAPI development"},
        }
        risk_mock = {
            "risks": [{"risk_id": "RSK-01", "title": "Latency", "category": "Technical", "description": "High latency", "severity": "Medium", "probability": "Low", "impact": "Slower UI", "mitigation_plan": "Cache queries", "sources": ["[S1]"]}],
            "delivery_forecast": {"overall_risk_level": "Low", "delivery_confidence": "High", "schedule_threats": [], "dependency_gaps": [], "key_recommendations": []},
        }
        blocker_mock = {
            "blockers": [{"blocker_id": "BLK-01", "description": "DevOps access", "severity": "Medium", "affected_area": "CI/CD", "suggested_resolution": "Grant IAM role", "sources": ["[S1]"]}],
            "pending_decisions": [],
            "action_items": [{"task": "Grant IAM role", "assignee": "DevOps", "deadline": "Monday", "status": "Open", "priority": "Medium", "sources": ["[S1]"]}],
        }

        mock_llm = LLMClient(
            provider="mock",
            mock_responses=[
                json.dumps(scope_mock),
                json.dumps(risk_mock),
                json.dumps(blocker_mock),
            ],
        )

        orchestrator = AgentOrchestrator(retriever=fake_retriever, llm_client=mock_llm)
        dossier = orchestrator.analyze_project(project_id="default")

        self.assertEqual(dossier.project_id, "default")
        self.assertEqual(dossier.scope.project_name, "Project Alpha")
        self.assertEqual(len(dossier.risks.risks), 1)
        self.assertEqual(len(dossier.blockers.blockers), 1)
        self.assertIn("Project Intelligence Analysis for 'Project Alpha'", dossier.executive_summary)
        self.assertTrue(any("charter.docx" in s for s in dossier.all_sources_referenced))


if __name__ == "__main__":
    unittest.main()
