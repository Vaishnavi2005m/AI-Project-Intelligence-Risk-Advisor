"""Documentation Generation Agent (Milestone 3 - Module 1).

Synthesizes structured project documentation — User Stories, Risk Register, and
Action Items — from Scope, Risk, and Blocker agent outputs combined with
project-scoped RAG retrieval.
"""

import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.agents.base_agent import BaseAgent
from app.agents.blocker_agent import BlockerActionAgent, BlockerAnalysisResult
from app.agents.risk_agent import RiskAnalysisResult, RiskDetectionAgent
from app.agents.scope_agent import ScopeAnalysisResult, ScopeExtractionAgent
from app.core.config import DEFAULT_PROJECT_ID
from app.core.llm_client import LLMError
from app.rag.retriever import RetrievedChunk


class UserStoryItem(BaseModel):
    """Structured Agile user story grounded in project documents."""

    story_id: str
    user_role: str
    user_story: str
    acceptance_criteria: List[str] = Field(default_factory=list)
    priority: str = "Medium"  # High, Medium, Low
    source_evidence: List[str] = Field(default_factory=list)


class RiskRegisterEntry(BaseModel):
    """Formal risk register entry grounded in project documents and RiskDetectionAgent."""

    risk_id: str
    risk_description: str
    risk_category: str = "General"
    probability: str = "Medium"
    impact: str = ""
    severity: str = "Medium"
    mitigation_strategy: str = ""
    responsible_person: Optional[str] = None
    source_evidence: List[str] = Field(default_factory=list)


class ActionItemDoc(BaseModel):
    """Structured action item linked to blockers and owners where available."""

    action_id: str
    action_description: str
    assigned_person: Optional[str] = None
    priority: str = "Medium"
    due_date: Optional[str] = None
    status: str = "Open"
    related_blocker: Optional[str] = None
    source_evidence: List[str] = Field(default_factory=list)


class GeneratedDocumentationResult(BaseModel):
    """Validated structured documentation bundle for a project."""

    project_id: str
    project_name: str = ""
    user_stories: List[UserStoryItem] = Field(default_factory=list)
    risk_register: List[RiskRegisterEntry] = Field(default_factory=list)
    action_items: List[ActionItemDoc] = Field(default_factory=list)
    sources_used: List[str] = Field(default_factory=list)


DOC_GEN_SYSTEM_PROMPT = """You are a Senior Technical Business Analyst and Project Documentation Agent.
Generate structured project documentation using ONLY the provided agent outputs and RAG document excerpts:
1. User Stories (user_role, user_story, acceptance_criteria, priority, source_evidence)
2. Risk Register (risk_id, risk_description, risk_category, probability, impact, severity, mitigation_strategy, responsible_person if available else null, source_evidence)
3. Action Items (action_id, action_description, assigned_person if available else null, priority, due_date if available else null, status, related_blocker if applicable else null, source_evidence)

STRICT GROUNDING RULES:
- Never invent people, due dates, blockers, completion statuses, or requirements not supported by the inputs.
- Never mark an action item as Done/Completed unless the evidence explicitly confirms completion.
- If responsible_person, assigned_person, due_date, or related_blocker is not mentioned, set it to null.
- Include [S1], [S2], or source filenames in source_evidence.
- Return a single valid JSON object only. No markdown fences or commentary.
"""

DOC_GEN_PROMPT_TEMPLATE = """Generate structured project documentation for project '{project_id}'.

EXISTING AGENT OUTPUTS:
{agent_outputs}

CONTEXT:
{context}

Return a single JSON object with this exact structure:
{{
  "project_name": "Project Name",
  "user_stories": [
    {{
      "story_id": "US-001",
      "user_role": "Project Manager",
      "user_story": "As a Project Manager, I want ..., so that ...",
      "acceptance_criteria": ["Criterion 1", "Criterion 2"],
      "priority": "High",
      "source_evidence": ["[S1]"]
    }}
  ],
  "risk_register": [
    {{
      "risk_id": "RSK-001",
      "risk_description": "Description grounded in documents",
      "risk_category": "Technical",
      "probability": "Medium",
      "impact": "Impact description",
      "severity": "High",
      "mitigation_strategy": "Mitigation plan",
      "responsible_person": null,
      "source_evidence": ["[S1]"]
    }}
  ],
  "action_items": [
    {{
      "action_id": "ACT-001",
      "action_description": "Concrete action",
      "assigned_person": null,
      "priority": "High",
      "due_date": null,
      "status": "Open",
      "related_blocker": null,
      "source_evidence": ["[S1]"]
    }}
  ]
}}
"""


def _resolve_evidence(raw_refs: Any, source_map: Dict[str, RetrievedChunk], fallback: List[str]) -> List[str]:
    """Map [S1] tags to human-readable source citations while preserving explicit filenames."""
    refs = raw_refs if isinstance(raw_refs, list) else []
    resolved: List[str] = []
    for ref in refs:
        text = str(ref).strip()
        if not text:
            continue
        key = text.strip("[]")
        if key in source_map:
            resolved.append(f"[{key}] {source_map[key].citation()}")
        else:
            resolved.append(text)
    if not resolved and fallback:
        resolved = list(fallback[:2])
    return list(dict.fromkeys(resolved))


class DocumentationGenerationAgent(BaseAgent):
    """Generates User Stories, Risk Register, and Action Items from agent outputs + RAG."""

    def __init__(self, retriever: Any, llm_client: Any) -> None:
        super().__init__(retriever, llm_client, agent_name="DocumentationGenerationAgent")

    def run(
        self,
        project_id: Optional[str] = None,
        scope_result: Optional[ScopeAnalysisResult] = None,
        risk_result: Optional[RiskAnalysisResult] = None,
        blocker_result: Optional[BlockerAnalysisResult] = None,
    ) -> GeneratedDocumentationResult:
        """Generate validated structured documentation for the specified project."""
        proj_id = project_id or self.retriever.default_project_id or DEFAULT_PROJECT_ID

        # Reuse existing Scope, Risk, and Blocker agents if outputs were not supplied
        if scope_result is None:
            scope_result = ScopeExtractionAgent(
                retriever=self.retriever, llm_client=self.llm_client
            ).run(project_id=proj_id)
        if risk_result is None:
            risk_result = RiskDetectionAgent(
                retriever=self.retriever, llm_client=self.llm_client
            ).run(project_id=proj_id)
        if blocker_result is None:
            blocker_result = BlockerActionAgent(
                retriever=self.retriever, llm_client=self.llm_client
            ).run(project_id=proj_id)

        # Supplemental RAG retrieval for user roles, acceptance criteria, and ownership evidence
        queries = [
            "user roles stakeholders requirements features user workflow",
            "acceptance criteria deliverables success criteria functional specs",
            "risk owner mitigation strategy probability impact severity",
            "action items assigned owner deadline blocker resolution",
        ]
        context, source_map = self.gather_context(
            queries=queries,
            project_id=proj_id,
            n_per_query=4,
            max_total=10,
            max_chars=6500,
        )

        if not context.strip() and not (
            scope_result.sources_used or risk_result.sources_used or blocker_result.sources_used
        ):
            return GeneratedDocumentationResult(
                project_id=proj_id,
                project_name=scope_result.project_name or "Empty Project",
                user_stories=[],
                risk_register=[],
                action_items=[],
                sources_used=[],
            )

        agent_outputs_payload = {
            "scope": scope_result.model_dump(),
            "risks": risk_result.model_dump(),
            "blockers": blocker_result.model_dump(),
        }
        prompt = DOC_GEN_PROMPT_TEMPLATE.format(
            project_id=proj_id,
            agent_outputs=json.dumps(agent_outputs_payload, indent=2),
            context=context or "No supplemental RAG chunks retrieved.",
        )

        try:
            raw_data = self.llm_client.generate_json(prompt=prompt, system=DOC_GEN_SYSTEM_PROMPT)
            if not isinstance(raw_data, dict):
                raise LLMError("LLM output is not a JSON object dictionary.")
        except Exception as err:
            raise LLMError(f"DocumentationGenerationAgent failed to generate valid JSON: {err}") from err

        rag_sources = [chunk.citation() for chunk in source_map.values()]
        all_sources = sorted(
            set(rag_sources)
            | set(scope_result.sources_used)
            | set(risk_result.sources_used)
            | set(blocker_result.sources_used)
        )

        user_stories: List[UserStoryItem] = []
        for idx, us in enumerate(raw_data.get("user_stories", [])):
            if not isinstance(us, dict):
                continue
            story_txt = str(us.get("user_story") or "").strip()
            if not story_txt:
                continue
            criteria = [str(c).strip() for c in (us.get("acceptance_criteria") or []) if str(c).strip()]
            user_stories.append(
                UserStoryItem(
                    story_id=str(us.get("story_id") or f"US-{idx + 1:03d}"),
                    user_role=str(us.get("user_role") or "Project Stakeholder"),
                    user_story=story_txt,
                    acceptance_criteria=criteria,
                    priority=str(us.get("priority") or "Medium"),
                    source_evidence=_resolve_evidence(us.get("source_evidence"), source_map, rag_sources),
                )
            )

        risk_register: List[RiskRegisterEntry] = []
        for idx, r in enumerate(raw_data.get("risk_register", [])):
            if not isinstance(r, dict):
                continue
            desc = str(r.get("risk_description") or "").strip()
            if not desc:
                continue
            resp = r.get("responsible_person")
            resp_clean = str(resp).strip() if resp not in (None, "", "null", "None") else None
            risk_register.append(
                RiskRegisterEntry(
                    risk_id=str(r.get("risk_id") or f"RSK-{idx + 1:03d}"),
                    risk_description=desc,
                    risk_category=str(r.get("risk_category") or "General"),
                    probability=str(r.get("probability") or "Medium"),
                    impact=str(r.get("impact") or ""),
                    severity=str(r.get("severity") or "Medium"),
                    mitigation_strategy=str(r.get("mitigation_strategy") or ""),
                    responsible_person=resp_clean,
                    source_evidence=_resolve_evidence(r.get("source_evidence"), source_map, rag_sources),
                )
            )

        action_items: List[ActionItemDoc] = []
        for idx, a in enumerate(raw_data.get("action_items", [])):
            if not isinstance(a, dict):
                continue
            desc = str(a.get("action_description") or "").strip()
            if not desc:
                continue
            assignee = a.get("assigned_person")
            due = a.get("due_date")
            blocker_ref = a.get("related_blocker")
            action_items.append(
                ActionItemDoc(
                    action_id=str(a.get("action_id") or f"ACT-{idx + 1:03d}"),
                    action_description=desc,
                    assigned_person=str(assignee).strip() if assignee not in (None, "", "null", "None") else None,
                    priority=str(a.get("priority") or "Medium"),
                    due_date=str(due).strip() if due not in (None, "", "null", "None") else None,
                    status=str(a.get("status") or "Open"),
                    related_blocker=(
                        str(blocker_ref).strip()
                        if blocker_ref not in (None, "", "null", "None")
                        else None
                    ),
                    source_evidence=_resolve_evidence(a.get("source_evidence"), source_map, rag_sources),
                )
            )

        return GeneratedDocumentationResult(
            project_id=proj_id,
            project_name=str(raw_data.get("project_name") or scope_result.project_name or ""),
            user_stories=user_stories,
            risk_register=risk_register,
            action_items=action_items,
            sources_used=all_sources,
        )
