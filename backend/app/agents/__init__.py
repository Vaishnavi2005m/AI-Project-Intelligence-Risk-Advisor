"""Agents package for AI Project Intelligence & Risk Advisor.

Exports:
- BaseAgent
- ScopeExtractionAgent, ScopeAnalysisResult, DeliverableItem, MilestoneItem
- RiskDetectionAgent, RiskAnalysisResult, RiskItem, DeliveryForecast
- BlockerActionAgent, BlockerAnalysisResult, BlockerItem, PendingDecision, ActionItem
- ProjectChatAgent, ChatResponse
- AgentOrchestrator, ProjectIntelligenceDossier, compute_project_health
"""

from app.agents.base_agent import BaseAgent
from app.agents.blocker_agent import (
    ActionItem,
    BlockerActionAgent,
    BlockerAnalysisResult,
    BlockerItem,
    PendingDecision,
)
from app.agents.chat_agent import ChatResponse, ProjectChatAgent
from app.agents.doc_gen_agent import (
    ActionItemDoc,
    DocumentationGenerationAgent,
    GeneratedDocumentationResult,
    RiskRegisterEntry,
    UserStoryItem,
)
from app.agents.orchestrator import (
    AgentOrchestrator,
    ProjectIntelligenceDossier,
    compute_project_health,
)
from app.agents.risk_agent import (
    DeliveryForecast,
    RiskAnalysisResult,
    RiskDetectionAgent,
    RiskItem,
)
from app.agents.scope_agent import (
    DeliverableItem,
    MilestoneItem,
    ScopeAnalysisResult,
    ScopeExtractionAgent,
)

__all__ = [
    "BaseAgent",
    "ScopeExtractionAgent",
    "ScopeAnalysisResult",
    "DeliverableItem",
    "MilestoneItem",
    "RiskDetectionAgent",
    "RiskAnalysisResult",
    "RiskItem",
    "DeliveryForecast",
    "BlockerActionAgent",
    "BlockerAnalysisResult",
    "BlockerItem",
    "PendingDecision",
    "ActionItem",
    "ProjectChatAgent",
    "ChatResponse",
    "DocumentationGenerationAgent",
    "GeneratedDocumentationResult",
    "UserStoryItem",
    "RiskRegisterEntry",
    "ActionItemDoc",
    "AgentOrchestrator",
    "ProjectIntelligenceDossier",
    "compute_project_health",
]
