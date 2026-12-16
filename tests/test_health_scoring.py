"""Tests for Phase 4: Explainable 5-Dimension Project Health Scoring & APIs."""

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

from app.agents.blocker_agent import ActionItem, BlockerAnalysisResult, BlockerItem, PendingDecision
from app.agents.risk_agent import DeliveryForecast, RiskAnalysisResult, RiskItem
from app.agents.scope_agent import DeliverableItem, MilestoneItem, ScopeAnalysisResult
from app.api import server
from app.core.database import PlatformDatabase
from app.services.health_scoring import evaluate_project_health, health_status_from_score
from app.services.rag_service import RAGPipeline


class TestHealthScoring(unittest.TestCase):
    def test_status_thresholds(self):
        self.assertEqual(health_status_from_score(100), "Healthy")
        self.assertEqual(health_status_from_score(80), "Healthy")
        self.assertEqual(health_status_from_score(79), "Needs Attention")
        self.assertEqual(health_status_from_score(60), "Needs Attention")
        self.assertEqual(health_status_from_score(59), "At Risk")
        self.assertEqual(health_status_from_score(0), "At Risk")

    def test_healthy_vs_severe_risk_and_overdue_tasks(self):
        healthy_scope = ScopeAnalysisResult(
            project_id="p_healthy",
            project_name="Healthy Project",
            project_goal="Deliver portal on schedule.",
            in_scope=["Upload module", "RAG search"],
            deliverables=[DeliverableItem(title="Portal", owner="Asha", due_date="2027-01-15", status="In Progress")],
            milestones=[MilestoneItem(name="M1", target_date="2027-01-15", status="Active")],
            sources_used=["charter.docx (chunk 0)"],
        )
        healthy_risks = RiskAnalysisResult(
            project_id="p_healthy",
            risks=[],
            delivery_forecast=DeliveryForecast(overall_risk_level="Low", delivery_confidence="High"),
            sources_used=["charter.docx (chunk 0)"],
        )
        healthy_blockers = BlockerAnalysisResult(
            project_id="p_healthy",
            blockers=[],
            pending_decisions=[],
            action_items=[ActionItem(task="Finalize docs", assignee="Asha", deadline="2027-01-10", status="Done")],
            sources_used=["charter.docx (chunk 0)"],
        )
        healthy_report = evaluate_project_health(healthy_scope, healthy_risks, healthy_blockers)
        self.assertEqual(len(healthy_report.dimensions), 5)
        self.assertGreaterEqual(healthy_report.overall_score, 80)
        self.assertEqual(healthy_report.status, "Healthy")

        # Severe risks + critical blockers + overdue tasks
        troubled_risks = RiskAnalysisResult(
            project_id="p_troubled",
            risks=[
                RiskItem(risk_id="R1", title="DB outage risk", description="Single point of failure", severity="Critical"),
                RiskItem(risk_id="R2", title="Vendor delay", description="API delayed", severity="High"),
            ],
            delivery_forecast=DeliveryForecast(
                overall_risk_level="Critical",
                delivery_confidence="Low",
                schedule_threats=["Sprint 2 slip", "Cloud approval delay"],
            ),
            sources_used=["risk.csv (chunk 0)"],
        )
        troubled_blockers = BlockerAnalysisResult(
            project_id="p_troubled",
            blockers=[
                BlockerItem(blocker_id="B1", description="Production credentials blocked", severity="Critical"),
                BlockerItem(blocker_id="B2", description="Security review stalled", severity="High"),
            ],
            pending_decisions=[PendingDecision(decision_id="D1", topic="VPC vendor")],
            action_items=[
                ActionItem(task="Submit IAM ticket (overdue)", deadline="2025-01-01", status="Blocked"),
                ActionItem(task="Fix pipeline", deadline="2025-02-01", status="Open"),
            ],
            sources_used=["notes.txt (chunk 0)"],
        )
        troubled_report = evaluate_project_health(healthy_scope, troubled_risks, troubled_blockers)
        self.assertLess(troubled_report.overall_score, 60)
        self.assertEqual(troubled_report.status, "At Risk")
        self.assertGreater(len(troubled_report.major_risks), 0)
        self.assertGreater(len(troubled_report.major_blockers), 0)
        self.assertGreater(len(troubled_report.recommendations), 0)

    def test_missing_information_does_not_auto_fail(self):
        minimal_scope = ScopeAnalysisResult(
            project_id="p_min",
            project_name="Minimal Docs",
            project_goal="Build MVP service.",
            in_scope=["Core API"],
            deliverables=[DeliverableItem(title="Core API")],
            sources_used=["overview.txt (chunk 0)"],
        )
        minimal_risks = RiskAnalysisResult(
            project_id="p_min",
            risks=[],
            delivery_forecast=DeliveryForecast(overall_risk_level="Low", delivery_confidence="Medium"),
            sources_used=["overview.txt (chunk 0)"],
        )
        minimal_blockers = BlockerAnalysisResult(
            project_id="p_min",
            blockers=[],
            action_items=[],
            sources_used=["overview.txt (chunk 0)"],
        )
        report = evaluate_project_health(minimal_scope, minimal_risks, minimal_blockers)
        self.assertGreaterEqual(report.overall_score, 60)
        self.assertIn(report.status, ("Healthy", "Needs Attention"))

    def test_health_endpoints(self):
        temp_dir = Path(tempfile.mkdtemp(prefix="health_api_"))
        try:
            test_db = PlatformDatabase(db_path=temp_dir / "platform.db")
            tmp_uploads = temp_dir / "tmp_uploads"
            tmp_uploads.mkdir(parents=True, exist_ok=True)
            test_pipeline = RAGPipeline(
                chunk_size=300,
                chunk_overlap=50,
                collection_name="test_health_api",
                persist_directory=temp_dir / "chroma",
            )
            with patch.object(server, "_db", test_db), \
                 patch.object(server, "_pipeline", test_pipeline), \
                 patch.object(server, "UPLOADS_DIR", tmp_uploads), \
                 patch("app.core.config.LLM_PROVIDER", "mock"):
                client = TestClient(server.app)
                pid = client.post("/api/projects", json={"name": "Health Project"}).json()["project"]["id"]
                client.post(
                    f"/api/projects/{pid}/upload",
                    files=[("files", ("status.txt", io.BytesIO(b"Goal: Launch portal. Risk: Latency SLA breach. Blocker: Staging blocked."), "text/plain"))],
                )

                calc = client.post(f"/api/projects/{pid}/health")
                self.assertEqual(calc.status_code, 200)
                body = calc.json()
                self.assertEqual(len(body["health"]["dimensions"]), 5)
                self.assertIn(body["status"], ("Healthy", "Needs Attention", "At Risk"))

                fetched = client.get(f"/api/projects/{pid}/health")
                self.assertEqual(fetched.status_code, 200)
                self.assertEqual(fetched.json()["overall_score"], body["overall_score"])
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
