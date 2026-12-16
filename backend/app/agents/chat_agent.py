"""Project-Specific Conversational RAG Assistant Agent (Milestone 3 - Module 3).

Answers user questions grounded strictly in documents belonging to the selected project_id,
with multi-angle ChromaDB retrieval, source citations, conversation continuity, and
honest handling of missing evidence.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.agents.base_agent import BaseAgent
from app.core.config import DEFAULT_PROJECT_ID
from app.rag.retriever import RetrievedChunk, build_context


CHAT_SYSTEM_PROMPT = """You are a senior Project Intelligence & Risk Assistant.
Answer the user's question ONLY using the provided project document excerpts (CONTEXT) and same-project intelligence summary for the selected project.

STRICT GROUNDING & ACCURACY RULES:
- Use uploaded project documents as your primary source of truth. Never reference or infer data from any other project.
- Cite supporting evidence inline using [S1], [S2], etc., naming the document and page/section when present.
- Distinguish clearly between documented facts from the uploaded files and your practical AI recommendations.
- Never invent deadlines, budgets, progress percentages, owners, risks, or task completion statuses. Never claim a task is completed unless the documents explicitly report it as complete.
- Avoid generic project-management platitudes when project-specific facts exist in CONTEXT.
- If the uploaded documents do not contain enough evidence to answer part or all of a question, clearly state what information is unavailable.
- When answering status, tracking, readiness, or overview questions (e.g. "Are we on track?", "What is the current project status?"), structure your response using:
  **Project Status:** On track / At risk / Delayed / Insufficient information
  **Evidence:** Findings grounded in retrieved documents with [S#] citations
  **Identified Issues:** Actual blockers, schedule threats, or risks from the documents (or "None reported in documents")
  **Recommendation:** Concrete next steps grounded in those findings
- For other questions (risks, blockers, tasks, decisions, requirements), use clear headings and bullet points with [S#] citations."""


def _expand_chat_queries(question: str) -> List[str]:
    """Build targeted RAG queries for common project management questions."""
    low = question.lower()
    queries = [question]
    if any(k in low for k in ("on track", "status", "summarize", "summary", "overview", "prioritize", "next")):
        queries.append("project goals deliverables milestones risks blockers action items")
    if any(k in low for k in ("risk", "threat", "delay", "schedule", "challenge")):
        queries.append("risk severity probability impact mitigation schedule delay challenge")
    if any(k in low for k in ("blocker", "unresolved", "impediment", "stuck")):
        queries.append("blocker impediment stalled dependency unresolved issue")
    if any(k in low for k in ("task", "action", "todo", "assign", "responsib", "pending task")):
        queries.append("action item pending task open assignee owner deadline status")
    if any(k in low for k in ("decision", "approval", "pending decision")):
        queries.append("pending decision open question approval tradeoff")
    if any(k in low for k in ("deliverable", "scope", "milestone", "requirement")):
        queries.append("deliverables milestones scope requirement due date status owner")
    return list(dict.fromkeys(queries))


class ChatResponse(BaseModel):
    """Structured answer returned by ProjectChatAgent."""

    project_id: str
    question: str
    answer: str
    sources: List[str] = Field(default_factory=list)
    chunks_used: int = 0
    has_sufficient_evidence: bool = True


class ProjectChatAgent(BaseAgent):
    """Answers natural-language questions grounded in a single project's ChromaDB vectors."""

    def __init__(self, retriever: Any, llm_client: Any) -> None:
        super().__init__(retriever, llm_client, agent_name="ProjectChatAgent")

    def run(self, project_id: Optional[str] = None) -> ChatResponse:
        """Default BaseAgent entrypoint summarizing project status."""
        return self.ask(
            question="Summarize the current project status.",
            project_id=project_id,
        )

    def ask(
        self,
        question: str,
        project_id: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        n_results: int = 5,
        project_summary: Optional[Dict[str, Any]] = None,
    ) -> ChatResponse:
        """Answer a user question strictly from the target project's indexed documents."""
        proj_id = project_id or self.retriever.default_project_id or DEFAULT_PROJECT_ID
        clean_q = (question or "").strip()
        if not clean_q:
            return ChatResponse(
                project_id=proj_id,
                question="",
                answer="Please enter a question about this project.",
                sources=[],
                chunks_used=0,
                has_sufficient_evidence=False,
            )

        queries = _expand_chat_queries(clean_q)
        if hasattr(self.retriever, "retrieve_many") and len(queries) > 1:
            chunks: List[RetrievedChunk] = self.retriever.retrieve_many(
                queries=queries,
                n_per_query=max(3, n_results - 1),
                project_id=proj_id,
                max_total=max(n_results + 2, 7),
            )
        else:
            chunks = self.retriever.retrieve(
                query=clean_q,
                n_results=n_results,
                project_id=proj_id,
            )

        if not chunks:
            return ChatResponse(
                project_id=proj_id,
                question=clean_q,
                answer=(
                    "No indexed documents were found for this project yet. "
                    "Upload PDF, DOCX, CSV, or TXT files to this project before asking questions."
                ),
                sources=[],
                chunks_used=0,
                has_sufficient_evidence=False,
            )

        context, source_map = build_context(chunks, max_chars=7500)
        history_block = ""
        if history:
            recent = history[-6:]
            history_lines = [
                f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
                for m in recent
                if m.get("content")
            ]
            if history_lines:
                history_block = "RECENT CONVERSATION:\n" + "\n".join(history_lines) + "\n\n"

        summary_block = ""
        if project_summary:
            import json

            summary_block = (
                "PROJECT INTELLIGENCE SUMMARY (THIS PROJECT ONLY):\n"
                + json.dumps(project_summary, indent=2)
                + "\n\n"
            )

        prompt = (
            f"{history_block}"
            f"PROJECT ID: {proj_id}\n\n"
            f"{summary_block}"
            f"CONTEXT:\n{context}\n\n"
            f"USER QUESTION:\n{clean_q}\n\n"
            "Provide a clear, grounded answer citing [S1], [S2], etc. from CONTEXT. "
            "If evidence is missing for part or all of the question, state that honestly."
        )

        answer = self.llm_client.generate(prompt=prompt, system=CHAT_SYSTEM_PROMPT).strip()
        citations = sorted({chunk.citation() for chunk in source_map.values()})
        missing_phrase = "could not find evidence" in answer.lower() or "do not mention" in answer.lower()
        return ChatResponse(
            project_id=proj_id,
            question=clean_q,
            answer=answer,
            sources=citations,
            chunks_used=len(source_map),
            has_sufficient_evidence=not missing_phrase,
        )
