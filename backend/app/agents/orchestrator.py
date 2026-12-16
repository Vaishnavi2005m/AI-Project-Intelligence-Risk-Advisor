"""Multi-Agent Orchestrator.

Coordinates execution across all project intelligence agents:
- ScopeExtractionAgent
- RiskDetectionAgent
- BlockerActionAgent

Produces a unified ProjectIntelligenceDossier with deterministic health scoring
and grounded progress insights derived from the agent outputs.
"""

from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field

from app.agents.blocker_agent import BlockerActionAgent, BlockerAnalysisResult
from app.agents.risk_agent import RiskAnalysisResult, RiskDetectionAgent
from app.agents.scope_agent import ScopeAnalysisResult, ScopeExtractionAgent
from app.core.config import DEFAULT_PROJECT_ID
from app.core.llm_client import LLMClient
from app.rag.retriever import Retriever
from app.services.health_scoring import (
    ProjectHealthReport,
    evaluate_project_health,
    summarize_health_tuple,
)


def compute_project_health(
    scope: ScopeAnalysisResult,
    risks: RiskAnalysisResult,
    blockers: BlockerAnalysisResult,
) -> Tuple[int, str, List[str]]:
    """Compute explainable 5-dimension project health score (0-100) and status."""
    return summarize_health_tuple(scope=scope, risks=risks, blockers=blockers)


def extract_missing_or_unclear(
    scope: ScopeAnalysisResult,
    risks: RiskAnalysisResult,
    blockers: BlockerAnalysisResult,
) -> List[str]:
    """Identify missing or unclear requirements supported by the extracted scope, gaps, and open decisions."""
    gaps: List[str] = []

    for d in scope.deliverables:
        missing_parts = []
        if not d.owner:
            missing_parts.append("owner")
        if not d.due_date:
            missing_parts.append("due date")
        if missing_parts:
            gaps.append(
                f"Deliverable '{d.title}' has unspecified {' and '.join(missing_parts)}."
            )

    for m in scope.milestones:
        if not m.target_date:
            gaps.append(f"Milestone '{m.name}' has no target completion date documented.")

    for gap in risks.delivery_forecast.dependency_gaps:
        gaps.append(f"Dependency gap: {gap}")

    for dec in blockers.pending_decisions:
        gaps.append(f"Open decision [{dec.decision_id}]: {dec.topic}")

    if not scope.in_scope and scope.sources_used:
        gaps.append("Explicit in-scope requirements were not clearly enumerated in the uploaded text.")

    # Deduplicate preserving order
    seen = set()
    unique: List[str] = []
    for item in gaps:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def build_progress_insights(
    scope: ScopeAnalysisResult,
    risks: RiskAnalysisResult,
    blockers: BlockerAnalysisResult,
) -> List[str]:
    """Summarize grounded project progress signals from deliverables, milestones, and action items."""
    insights: List[str] = []
    total_deliv = len(scope.deliverables)
    if total_deliv:
        completed = sum(
            1
            for d in scope.deliverables
            if d.status.strip().lower() in {"done", "completed", "complete"}
        )
        in_prog = sum(
            1
            for d in scope.deliverables
            if d.status.strip().lower() in {"in progress", "active", "ongoing"}
        )
        insights.append(
            f"{total_deliv} deliverable(s) tracked: {completed} completed, {in_prog} in progress, "
            f"{max(0, total_deliv - completed - in_prog)} planned."
        )

    if scope.milestones:
        insights.append(f"{len(scope.milestones)} milestone(s) identified across project documents.")

    if blockers.action_items:
        done_actions = sum(
            1 for a in blockers.action_items if a.status.strip().lower() in {"done", "completed"}
        )
        insights.append(
            f"{len(blockers.action_items)} action item(s) extracted ({done_actions} done, "
            f"{len(blockers.action_items) - done_actions} open/in progress)."
        )

    if risks.delivery_forecast.schedule_threats:
        insights.append(
            f"{len(risks.delivery_forecast.schedule_threats)} schedule threat(s) flagged in delivery forecast."
        )

    if not insights and (scope.sources_used or risks.sources_used or blockers.sources_used):
        insights.append("Documents analyzed; no explicit progress metrics or milestones were reported.")

    return insights


class ProjectIntelligenceDossier(BaseModel):
    """Consolidated project intelligence assessment from all specialized agents."""

    project_id: str
    scope: ScopeAnalysisResult
    risks: RiskAnalysisResult
    blockers: BlockerAnalysisResult
    executive_summary: str = ""
    all_sources_referenced: List[str] = Field(default_factory=list)
    health_score: int = 100
    health_label: str = "Healthy"
    health_breakdown: List[str] = Field(default_factory=list)
    health_report: Optional[ProjectHealthReport] = None
    missing_or_unclear_requirements: List[str] = Field(default_factory=list)
    progress_insights: List[str] = Field(default_factory=list)


class AgentOrchestrator:
    """Coordinates the multi-agent analysis workflow for a project knowledge base."""

    def __init__(self, retriever: Retriever, llm_client: Optional[LLMClient] = None) -> None:
        """Initialize orchestrator with retriever and LLMClient.

        Args:
            retriever: Configured Retriever instance.
            llm_client: LLMClient instance (defaults to global config if None).
        """
        self.retriever = retriever
        self.llm_client = llm_client or LLMClient()

        # Instantiate specialized agents
        self.scope_agent = ScopeExtractionAgent(retriever=self.retriever, llm_client=self.llm_client)
        self.risk_agent = RiskDetectionAgent(retriever=self.retriever, llm_client=self.llm_client)
        self.blocker_agent = BlockerActionAgent(retriever=self.retriever, llm_client=self.llm_client)

    def analyze_project(self, project_id: Optional[str] = None) -> ProjectIntelligenceDossier:
        """Run all specialized agents sequentially to generate a consolidated intelligence dossier.

        Args:
            project_id: Target project identifier (defaults to configured default).

        Returns:
            ProjectIntelligenceDossier containing comprehensive analysis.
        """
        proj_id = project_id or self.retriever.default_project_id or DEFAULT_PROJECT_ID

        # 1. Scope & Deliverable Analysis
        scope_result = self.scope_agent.run(project_id=proj_id)

        # 2. Risk Detection & Delivery Forecasting
        risk_result = self.risk_agent.run(project_id=proj_id)

        # 3. Blocker & Action Item Extraction
        blocker_result = self.blocker_agent.run(project_id=proj_id)

        # Combine all unique referenced sources
        all_sources = sorted(
            list(
                set(scope_result.sources_used)
                | set(risk_result.sources_used)
                | set(blocker_result.sources_used)
            )
        )

        health_report = evaluate_project_health(
            scope=scope_result, risks=risk_result, blockers=blocker_result, project_id=proj_id
        )
        health_score = health_report.overall_score
        health_label = health_report.status
        health_breakdown = [
            f"{d.name}: {d.score}/100 ({d.status}) — {d.explanation}"
            for d in health_report.dimensions
        ]
        missing_reqs = extract_missing_or_unclear(scope_result, risk_result, blocker_result)
        progress_insights = build_progress_insights(scope_result, risk_result, blocker_result)

        # Build executive summary
        summary_lines = [
            f"Project Intelligence Analysis for '{scope_result.project_name}' (ID: {proj_id}):",
            f"- Health Score: {health_score}/100 ({health_label})",
            f"- Goal: {scope_result.project_goal or 'Not explicitly documented'}",
            f"- Deliverables: {len(scope_result.deliverables)} identified | Milestones: {len(scope_result.milestones)}",
            f"- Identified Risks: {len(risk_result.risks)} (Overall Risk Level: {risk_result.delivery_forecast.overall_risk_level})",
            f"- Active Blockers: {len(blocker_result.blockers)} | Pending Decisions: {len(blocker_result.pending_decisions)} | Action Items: {len(blocker_result.action_items)}",
        ]
        exec_summary = "\n".join(summary_lines)

        return ProjectIntelligenceDossier(
            project_id=proj_id,
            scope=scope_result,
            risks=risk_result,
            blockers=blocker_result,
            executive_summary=exec_summary,
            all_sources_referenced=all_sources,
            health_score=health_score,
            health_label=health_label,
            health_breakdown=health_breakdown,
            health_report=health_report,
            missing_or_unclear_requirements=missing_reqs,
            progress_insights=progress_insights,
        )
