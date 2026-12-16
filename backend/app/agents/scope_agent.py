"""Scope and Deliverable Extraction Agent.

Identifies project goals, deliverables, milestones, timelines, and responsibilities
from uploaded documents using grounded RAG retrieval and LLM intelligence.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.agents.base_agent import BaseAgent
from app.core.config import DEFAULT_PROJECT_ID
from app.core.llm_client import LLMError


class DeliverableItem(BaseModel):
    """Specific deliverable or work package."""

    title: str
    description: str = ""
    owner: Optional[str] = None
    due_date: Optional[str] = None
    status: str = "Planned"
    sources: List[str] = Field(default_factory=list)


class MilestoneItem(BaseModel):
    """Project phase milestone or target checkpoint."""

    name: str
    target_date: Optional[str] = None
    deliverables: List[str] = Field(default_factory=list)
    status: str = "Pending"
    sources: List[str] = Field(default_factory=list)


class ScopeAnalysisResult(BaseModel):
    """Complete structured scope and deliverables assessment."""

    project_id: str
    project_name: str = "Unknown Project"
    project_goal: str = ""
    in_scope: List[str] = Field(default_factory=list)
    out_of_scope: List[str] = Field(default_factory=list)
    deliverables: List[DeliverableItem] = Field(default_factory=list)
    milestones: List[MilestoneItem] = Field(default_factory=list)
    roles_and_responsibilities: Dict[str, str] = Field(default_factory=dict)
    sources_used: List[str] = Field(default_factory=list)


SCOPE_SYSTEM_PROMPT = """You are a Project Management Intelligence Agent specializing in project scope analysis.
Your task is to analyze project document excerpts and extract:
1. High-level project goal/purpose
2. In-scope items (what the project includes)
3. Out-of-scope items (what is explicitly excluded)
4. Key deliverables with description, owner, and due date if mentioned
5. Milestones/phases with target dates
6. Roles and responsibilities (who is responsible for what)

STRICT GROUNDING RULES:
- Only extract information explicitly supported by the provided text chunks.
- Do NOT hallucinate dates, deliverables, budgets, completion statuses, or team members.
- Never mark a deliverable or milestone as Completed unless the text explicitly confirms it is finished.
- If an attribute (e.g. owner, due date) is not mentioned, use null.
- Attribute statements to sources using labels like [S1], [S2] in the sources array.
- Respond with a valid JSON object only. No preamble, no markdown fences.
"""

SCOPE_PROMPT_TEMPLATE = """Analyze the following project document context and extract scope, deliverables, and milestones.

CONTEXT:
{context}

Return a single JSON object with this exact structure:
{{
  "project_name": "Name of the project",
  "project_goal": "Primary goal or statement of purpose",
  "in_scope": ["Feature or requirement 1", "Feature or requirement 2"],
  "out_of_scope": ["Explicit non-goal or exclusion 1"],
  "deliverables": [
    {{
      "title": "Deliverable title",
      "description": "Short explanation",
      "owner": "Responsible person or team (or null)",
      "due_date": "Due date if specified (or null)",
      "status": "Planned",
      "sources": ["[S1]"]
    }}
  ],
  "milestones": [
    {{
      "name": "Milestone name",
      "target_date": "Target completion date (or null)",
      "deliverables": ["Associated deliverable title"],
      "status": "Pending",
      "sources": ["[S1]"]
    }}
  ],
  "roles_and_responsibilities": {{
    "Role or Name": "Assigned responsibility"
  }}
}}
"""


class ScopeExtractionAgent(BaseAgent):
    """Extracts project scope, deliverables, milestones, and responsibilities."""

    def __init__(self, retriever: Any, llm_client: Any) -> None:
        super().__init__(retriever, llm_client, agent_name="ScopeExtractionAgent")

    def run(self, project_id: Optional[str] = None) -> ScopeAnalysisResult:
        """Analyze project documents and produce a ScopeAnalysisResult."""
        proj_id = project_id or self.retriever.default_project_id or DEFAULT_PROJECT_ID

        # Targeted multi-angle semantic queries for scope & deliverables
        queries = [
            "project scope objectives goals purpose problem statement",
            "key deliverables features products work packages",
            "project milestones schedule phases timeline delivery dates",
            "roles responsibilities team members lead engineer sponsor",
            "out of scope non goals exclusions limitations",
        ]

        context, source_map = self.gather_context(
            queries=queries,
            project_id=proj_id,
            n_per_query=4,
            max_total=10,
            max_chars=7500,
        )

        if not context.strip():
            return ScopeAnalysisResult(
                project_id=proj_id,
                project_name="Empty Project",
                project_goal="No documents found for this project in the knowledge base.",
            )

        prompt = SCOPE_PROMPT_TEMPLATE.format(context=context)

        try:
            raw_data = self.llm_client.generate_json(prompt=prompt, system=SCOPE_SYSTEM_PROMPT)
            if not isinstance(raw_data, dict):
                raise LLMError("LLM output is not a JSON object dictionary.")
        except Exception as err:
            raise LLMError(f"ScopeExtractionAgent failed to extract scope JSON: {err}") from err

        # Resolve citations to source filenames
        used_sources = list({chunk.citation() for chunk in source_map.values()})

        # Build and validate structured result
        return ScopeAnalysisResult(
            project_id=proj_id,
            project_name=raw_data.get("project_name") or "Unnamed Project",
            project_goal=raw_data.get("project_goal") or "",
            in_scope=raw_data.get("in_scope") or [],
            out_of_scope=raw_data.get("out_of_scope") or [],
            deliverables=[
                DeliverableItem(
                    title=d.get("title", "Untitled"),
                    description=d.get("description", ""),
                    owner=d.get("owner"),
                    due_date=d.get("due_date"),
                    status=d.get("status", "Planned"),
                    sources=d.get("sources", []),
                )
                for d in raw_data.get("deliverables", [])
                if isinstance(d, dict)
            ],
            milestones=[
                MilestoneItem(
                    name=m.get("name", "Unnamed Milestone"),
                    target_date=m.get("target_date"),
                    deliverables=m.get("deliverables", []),
                    status=m.get("status", "Pending"),
                    sources=m.get("sources", []),
                )
                for m in raw_data.get("milestones", [])
                if isinstance(m, dict)
            ],
            roles_and_responsibilities=raw_data.get("roles_and_responsibilities") or {},
            sources_used=used_sources,
        )
