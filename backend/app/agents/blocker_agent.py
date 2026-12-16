"""Blocker and Action Item Identification Agent.

Extracts active blockers, pending architectural/product decisions, unresolved issues,
and assigned action items with owners and deadlines from meeting notes and project artifacts.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.agents.base_agent import BaseAgent
from app.core.config import DEFAULT_PROJECT_ID
from app.core.llm_client import LLMError


class BlockerItem(BaseModel):
    """An active blocker or critical impediment."""

    blocker_id: str
    description: str
    severity: str = "High"  # Critical, High, Medium, Low
    affected_area: str = "General"
    suggested_resolution: str = ""
    sources: List[str] = Field(default_factory=list)


class PendingDecision(BaseModel):
    """An open decision awaiting resolution by project leadership or tech leads."""

    decision_id: str
    topic: str
    alternatives: List[str] = Field(default_factory=list)
    decision_maker: Optional[str] = None
    urgency: str = "Medium"  # High, Medium, Low
    sources: List[str] = Field(default_factory=list)


class ActionItem(BaseModel):
    """A concrete task assigned to an individual or team with a target date."""

    task: str
    assignee: Optional[str] = None
    deadline: Optional[str] = None
    status: str = "Open"  # Open, In Progress, Blocked, Done
    priority: str = "Medium"  # High, Medium, Low
    sources: List[str] = Field(default_factory=list)


class BlockerAnalysisResult(BaseModel):
    """Complete structured blockers, pending decisions, and action items result."""

    project_id: str
    blockers: List[BlockerItem] = Field(default_factory=list)
    pending_decisions: List[PendingDecision] = Field(default_factory=list)
    action_items: List[ActionItem] = Field(default_factory=list)
    sources_used: List[str] = Field(default_factory=list)


BLOCKER_SYSTEM_PROMPT = """You are a Project Operations & Delivery Intelligence Agent.
Your task is to analyze project document excerpts (especially meeting minutes, sprint status reports, and architecture notes) to identify:
1. Active blockers and showstoppers obstructing progress
2. Pending decisions and unresolved issues requiring stakeholder resolution
3. Assigned action items with specific owners, deadlines, and current status

STRICT GROUNDING RULES:
- Only extract blockers, decisions, and action items explicitly reported in the uploaded text.
- Do NOT hallucinate tasks, deadlines, or team members, and do not mark tasks as Done unless documented.
- Keep documented facts distinct from suggested_resolution recommendations.
- If an assignee or deadline is not specified, set to null.
- Attribute statements to sources using labels like [S1], [S2].
- Return a single valid JSON object. No prose before or after the JSON.
"""

BLOCKER_PROMPT_TEMPLATE = """Analyze the following document context to identify blockers, unresolved decisions, and action items.

CONTEXT:
{context}

Return a single JSON object with this exact structure:
{{
  "blockers": [
    {{
      "blocker_id": "BLK-001",
      "description": "Clear description of what is blocked and why",
      "severity": "High",
      "affected_area": "Module or team affected",
      "suggested_resolution": "Recommended action to unblock",
      "sources": ["[S1]"]
    }}
  ],
  "pending_decisions": [
    {{
      "decision_id": "DEC-001",
      "topic": "Decision topic or question under debate",
      "alternatives": ["Option A", "Option B"],
      "decision_maker": "Responsible role or person (or null)",
      "urgency": "High",
      "sources": ["[S1]"]
    }}
  ],
  "action_items": [
    {{
      "task": "Specific actionable task",
      "assignee": "Person or role assigned (or null)",
      "deadline": "Target completion date (or null)",
      "status": "Open",
      "priority": "High",
      "sources": ["[S1]"]
    }}
  ]
}}
"""


class BlockerActionAgent(BaseAgent):
    """Extracts blockers, unresolved decisions, and action items from project documents."""

    def __init__(self, retriever: Any, llm_client: Any) -> None:
        super().__init__(retriever, llm_client, agent_name="BlockerActionAgent")

    def run(self, project_id: Optional[str] = None) -> BlockerAnalysisResult:
        """Run blocker and action item identification for the specified project."""
        proj_id = project_id or self.retriever.default_project_id or DEFAULT_PROJECT_ID

        # Targeted multi-angle semantic queries for blockers, decisions, and tasks
        queries = [
            "blocker impediment showstopper dependency delayed stalled",
            "pending decision unresolved issue open question tradeoff",
            "action item next steps assigned owner deadline sprint task",
            "meeting minutes discussion notes status update progress report",
        ]

        # Prioritize operational document types (docx, txt) if available, with general fallback
        context, source_map = self.gather_context(
            queries=queries,
            project_id=proj_id,
            file_types=["docx", "txt", "pdf", "csv"],
            n_per_query=4,
            max_total=10,
            max_chars=7500,
        )

        if not context.strip():
            return BlockerAnalysisResult(
                project_id=proj_id,
                blockers=[],
                pending_decisions=[],
                action_items=[],
                sources_used=[],
            )

        prompt = BLOCKER_PROMPT_TEMPLATE.format(context=context)

        try:
            raw_data = self.llm_client.generate_json(prompt=prompt, system=BLOCKER_SYSTEM_PROMPT)
            if not isinstance(raw_data, dict):
                raise LLMError("LLM output is not a JSON object dictionary.")
        except Exception as err:
            raise LLMError(f"BlockerActionAgent failed to extract blocker JSON: {err}") from err

        used_sources = list({chunk.citation() for chunk in source_map.values()})

        # Process blockers
        blockers = []
        for idx, b in enumerate(raw_data.get("blockers", [])):
            if isinstance(b, dict):
                blockers.append(
                    BlockerItem(
                        blocker_id=str(b.get("blocker_id") or f"BLK-{idx+1:03d}"),
                        description=str(b.get("description") or ""),
                        severity=str(b.get("severity") or "High"),
                        affected_area=str(b.get("affected_area") or "General"),
                        suggested_resolution=str(b.get("suggested_resolution") or ""),
                        sources=b.get("sources") or [],
                    )
                )

        # Process pending decisions
        pending_decisions = []
        for idx, d in enumerate(raw_data.get("pending_decisions", [])):
            if isinstance(d, dict):
                pending_decisions.append(
                    PendingDecision(
                        decision_id=str(d.get("decision_id") or f"DEC-{idx+1:03d}"),
                        topic=str(d.get("topic") or ""),
                        alternatives=d.get("alternatives") or [],
                        decision_maker=d.get("decision_maker"),
                        urgency=str(d.get("urgency") or "Medium"),
                        sources=d.get("sources") or [],
                    )
                )

        # Process action items
        action_items = []
        for a in raw_data.get("action_items", []):
            if isinstance(a, dict):
                action_items.append(
                    ActionItem(
                        task=str(a.get("task") or "Untitled task"),
                        assignee=a.get("assignee"),
                        deadline=a.get("deadline"),
                        status=str(a.get("status") or "Open"),
                        priority=str(a.get("priority") or "Medium"),
                        sources=a.get("sources") or [],
                    )
                )

        return BlockerAnalysisResult(
            project_id=proj_id,
            blockers=blockers,
            pending_decisions=pending_decisions,
            action_items=action_items,
            sources_used=used_sources,
        )
