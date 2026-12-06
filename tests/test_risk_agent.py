"""Unit tests for app.agents.risk_agent."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.agents.risk_agent import RiskDetectionAgent
from app.core.llm_client import LLMClient
from app.rag.retriever import RetrievedChunk


class TestRiskAgent(unittest.TestCase):
    def test_risk_detection_with_mock_llm(self):
        fake_chunk = RetrievedChunk(
            chunk_id="chunk_risk_1",
            text="RSK-001: Third-party API latency exceeds SLA threshold under peak load. Mitigation: Cache responses.",
            similarity=0.92,
            metadata={"filename": "risk_register.csv", "file_type": "csv", "chunk_index": 0},
        )
        fake_retriever = SimpleNamespace(
            default_project_id="test_proj",
            retrieve_many=lambda *args, **kwargs: [fake_chunk],
        )

        mock_payload = {
            "risks": [
                {
                    "risk_id": "RSK-001",
                    "title": "Third-party API latency",
                    "category": "Technical",
                    "description": "API latency exceeds SLA under load",
                    "severity": "High",
                    "probability": "Medium",
                    "impact": "Slows response times",
                    "mitigation_plan": "Implement Redis caching",
                    "sources": ["[S1]"],
                }
            ],
            "delivery_forecast": {
                "overall_risk_level": "Moderate",
                "delivery_confidence": "High",
                "schedule_threats": [],
                "dependency_gaps": ["External API rate limits"],
                "key_recommendations": ["Enable caching layer"],
            },
        }
        mock_llm = LLMClient(provider="mock", mock_responses=[json.dumps(mock_payload)])

        agent = RiskDetectionAgent(retriever=fake_retriever, llm_client=mock_llm)
        result = agent.run(project_id="test_proj")

        self.assertEqual(len(result.risks), 1)
        self.assertEqual(result.risks[0].risk_id, "RSK-001")
        self.assertEqual(result.risks[0].severity, "High")
        self.assertEqual(result.delivery_forecast.overall_risk_level, "Moderate")
        self.assertTrue(any("risk_register.csv" in s for s in result.sources_used))


if __name__ == "__main__":
    unittest.main()
