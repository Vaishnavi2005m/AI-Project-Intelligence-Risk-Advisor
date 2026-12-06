"""Multi-Agent Orchestrator.

Coordinates execution across all project intelligence agents:
- ScopeExtractionAgent
- RiskDetectionAgent
- BlockerActionAgent

Produces a unified ProjectIntelligenceDossier.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.agents.blocker_agent import BlockerActionAgent, BlockerAnalysisResult
from app.agents.risk_agent import RiskAnalysisResult, RiskDetectionAgent
from app.agents.scope_agent import ScopeAnalysisResult, ScopeExtractionAgent
from app.core.config import DEFAULT_PROJECT_ID
from app.core.llm_client import LLMClient
from app.rag.retriever import Retriever


class ProjectIntelligenceDossier(BaseModel):
    """Consolidated project intelligence assessment from all specialized agents."""

    project_id: str
    scope: ScopeAnalysisResult
    risks: RiskAnalysisResult
    blockers: BlockerAnalysisResult
    executive_summary: str = ""
    all_sources_referenced: List[str] = Field(default_factory=list)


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

        # Build executive summary
        summary_lines = [
            f"Project Intelligence Analysis for '{scope_result.project_name}' (ID: {proj_id}):",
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
        )
