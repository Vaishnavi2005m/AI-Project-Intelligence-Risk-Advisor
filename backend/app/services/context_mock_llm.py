"""Context-aware offline LLM client for deterministic, document-grounded mock execution.

When LLM_PROVIDER=mock (or no live API key is configured), this preserves the full
RAG -> Retriever -> Agent pipeline while ensuring every agent and chat response is
derived strictly from the retrieved document chunks of the currently selected project.
"""

import json
import re
from typing import Dict, List, Optional, Tuple

from app.core.llm_client import LLMClient


def _parse_context_blocks(prompt: str) -> List[Tuple[str, str, str]]:
    """Extract [(label, source_name, text), ...] from the CONTEXT section of a prompt."""
    match = re.search(
        r"CONTEXT:\s*(.*?)(?:\n\n(?:Return a single JSON object|USER QUESTION:)|\Z)",
        prompt,
        flags=re.DOTALL,
    )
    if not match:
        return []
    context_body = match.group(1).strip()
    pattern = re.compile(
        r"\[(S\d+)\]\s*Source:\s*([^\n]+)\n(.*?)(?=\n\n\[S\d+\]\s*Source:|\Z)",
        flags=re.DOTALL,
    )
    blocks: List[Tuple[str, str, str]] = []
    for m in pattern.finditer(context_body):
        blocks.append((m.group(1).strip(), m.group(2).strip(), m.group(3).strip()))
    return blocks


def _split_lines(blocks: List[Tuple[str, str, str]]) -> List[Tuple[str, str, str]]:
    """Split block text into non-empty (label, source, line) tuples."""
    items: List[Tuple[str, str, str]] = []
    for label, source, text in blocks:
        for raw_line in re.split(r"[\r\n]+|(?<=[.!?])\s+", text):
            line = raw_line.strip(" -*\t")
            if len(line) >= 12 and not set(line) <= {"=", "-", "_"}:
                items.append((label, source, line))
    return items


def _detect_severity(text: str) -> str:
    low = text.lower()
    if any(w in low for w in ("critical", "severe", "outage", "showstopper", "breach")):
        return "Critical"
    if any(w in low for w in ("high", "delay", "blocked", "blocker", "exceeds", "slip", "overdue")):
        return "High"
    if any(w in low for w in ("medium", "moderate", "constrained", "pending", "concern")):
        return "Medium"
    return "Low"


class ContextAwareMockLLMClient(LLMClient):
    """Mock LLMClient that synthesizes grounded JSON/chat answers from the prompt's retrieved CONTEXT."""

    def __init__(self, project_name_hint: Optional[str] = None) -> None:
        super().__init__(provider="mock", mock_responses=[])
        self.project_name_hint = project_name_hint

    def generate(self, prompt: str, system: str = "", json_mode: bool = False) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt is empty.")
        self.calls.append({"prompt": prompt, "system": system})

        blocks = _parse_context_blocks(prompt)
        lower_sys = (system or "").lower()
        lower_prompt = prompt.lower()

        if "scope analysis" in lower_sys or "extract scope" in lower_prompt:
            return json.dumps(self._build_scope(blocks))
        if "risk and delivery" in lower_sys or "project risks" in lower_prompt:
            return json.dumps(self._build_risks(blocks))
        if "operations & delivery" in lower_sys or "identify blockers" in lower_prompt:
            return json.dumps(self._build_blockers(blocks))
        if "project documentation agent" in lower_sys or "existing agent outputs:" in lower_prompt:
            return json.dumps(self._build_documentation(prompt, blocks))
        return self._build_chat_answer(prompt, blocks)

    def _build_scope(self, blocks: List[Tuple[str, str, str]]) -> Dict:
        lines = _split_lines(blocks)
        project_name = self.project_name_hint or "Project Workspace"
        project_goal = ""
        in_scope: List[str] = []
        out_of_scope: List[str] = []
        deliverables: List[Dict] = []
        milestones: List[Dict] = []
        roles: Dict[str, str] = {}

        for label, _, line in lines:
            low = line.lower()
            if not project_goal and any(
                k in low for k in ("goal", "objective", "purpose", "designed to", "charter", "overview", "platform")
            ):
                project_goal = line
            if any(k in low for k in ("out of scope", "out-of-scope", "excluded", "non-goal")):
                out_of_scope.append(line)
            elif any(k in low for k in ("in scope", "in-scope", "requirement", "feature", "support", "module", "must")):
                if len(in_scope) < 6:
                    in_scope.append(line)

            if any(k in low for k in ("deliverable", "module", "pipeline", "dashboard", "api", "report", "portal")):
                if len(deliverables) < 5:
                    deliverables.append(
                        {
                            "title": line[:70].rstrip(".,:;"),
                            "description": line,
                            "owner": self._extract_owner(line),
                            "due_date": self._extract_date(line),
                            "status": "In Progress" if "progress" in low else "Planned",
                            "sources": [f"[{label}]"],
                        }
                    )

            if any(k in low for k in ("milestone", "phase", "sprint", "week", "deadline")):
                if len(milestones) < 4:
                    milestones.append(
                        {
                            "name": line[:65].rstrip(".,:;"),
                            "target_date": self._extract_date(line),
                            "deliverables": [],
                            "status": "Active",
                            "sources": [f"[{label}]"],
                        }
                    )

            owner = self._extract_owner(line)
            if owner and owner not in roles and len(roles) < 5:
                roles[owner] = line

        if not project_goal and lines:
            project_goal = lines[0][2]
        if not in_scope and lines:
            in_scope = [l[2] for l in lines[:3]]

        return {
            "project_name": project_name,
            "project_goal": project_goal,
            "in_scope": in_scope,
            "out_of_scope": out_of_scope,
            "deliverables": deliverables,
            "milestones": milestones,
            "roles_and_responsibilities": roles,
        }

    def _build_risks(self, blocks: List[Tuple[str, str, str]]) -> Dict:
        lines = _split_lines(blocks)
        risks: List[Dict] = []
        schedule_threats: List[str] = []
        dependency_gaps: List[str] = []
        recommendations: List[str] = []

        for label, _, line in lines:
            low = line.lower()
            is_risk = any(
                k in low
                for k in (
                    "risk",
                    "rsk-",
                    "latency",
                    "delay",
                    "breach",
                    "constraint",
                    "vulnerab",
                    "bottleneck",
                    "shortage",
                    "dependency",
                    "fail",
                    "sla",
                )
            )
            if is_risk and len(risks) < 6:
                sev = _detect_severity(line)
                prob = "High" if any(k in low for k in ("delayed", "exceeds", "high")) else "Medium"
                mitigation = ""
                mit_match = re.search(r"Mitigation(?:_Plan)?:\s*(.+)$", line, flags=re.IGNORECASE)
                if mit_match:
                    mitigation = mit_match.group(1).strip()
                else:
                    mitigation = "Monitor closely and establish contingency buffer based on project docs."
                cat = "Schedule" if "schedule" in low or "delay" in low else (
                    "Resource" if "engineer" in low or "team" in low or "resource" in low else "Technical"
                )
                risks.append(
                    {
                        "risk_id": f"RSK-{len(risks) + 1:03d}",
                        "title": line[:65].rstrip(".,:;"),
                        "category": cat,
                        "description": line,
                        "severity": sev,
                        "probability": prob,
                        "impact": "Potential impact on project schedule or quality grounded in source notes.",
                        "mitigation_plan": mitigation,
                        "sources": [f"[{label}]"],
                    }
                )
                if "delay" in low or "schedule" in low or "deadline" in low:
                    schedule_threats.append(line)
                if "depend" in low or "third-party" in low or "vendor" in low or "api" in low:
                    dependency_gaps.append(line)
                if mit_match:
                    recommendations.append(mitigation)

        high_count = sum(1 for r in risks if r["severity"] in ("High", "Critical"))
        overall = "High" if high_count >= 2 else ("Moderate" if risks else "Low")
        confidence = "Low" if high_count >= 3 else ("Medium" if high_count >= 1 else "High")

        return {
            "risks": risks,
            "delivery_forecast": {
                "overall_risk_level": overall,
                "delivery_confidence": confidence,
                "schedule_threats": schedule_threats[:4],
                "dependency_gaps": dependency_gaps[:4],
                "key_recommendations": recommendations[:4] or (
                    ["Review flagged risks and assign mitigation owners."] if risks else []
                ),
            },
        }

    def _build_blockers(self, blocks: List[Tuple[str, str, str]]) -> Dict:
        lines = _split_lines(blocks)
        blockers: List[Dict] = []
        pending_decisions: List[Dict] = []
        action_items: List[Dict] = []

        for label, _, line in lines:
            low = line.lower()
            if any(k in low for k in ("block", "blk-", "stalled", "impediment", "waiting for", "delay")):
                if len(blockers) < 5:
                    blockers.append(
                        {
                            "blocker_id": f"BLK-{len(blockers) + 1:03d}",
                            "description": line,
                            "severity": _detect_severity(line),
                            "affected_area": "Delivery & Operations",
                            "suggested_resolution": "Escalate owner review and resolve dependency.",
                            "sources": [f"[{label}]"],
                        }
                    )
            if any(k in low for k in ("pending", "decision", "decide", "approval", "tbd", "unresolved")):
                if len(pending_decisions) < 4:
                    pending_decisions.append(
                        {
                            "decision_id": f"DEC-{len(pending_decisions) + 1:03d}",
                            "topic": line,
                            "alternatives": [],
                            "decision_maker": self._extract_owner(line),
                            "urgency": "High" if "urgent" in low or "high" in low else "Medium",
                            "sources": [f"[{label}]"],
                        }
                    )
            if any(k in low for k in ("action", "todo", "assign", "implement", "escalate", "cross-train", "review", "prepare")):
                if len(action_items) < 6:
                    action_items.append(
                        {
                            "task": line,
                            "assignee": self._extract_owner(line),
                            "deadline": self._extract_date(line),
                            "status": "Done" if "completed" in low or "done" in low else (
                                "In Progress" if "in progress" in low else "Open"
                            ),
                            "priority": "High" if "high" in low or "escalate" in low else "Medium",
                            "sources": [f"[{label}]"],
                        }
                    )

        return {
            "blockers": blockers,
            "pending_decisions": pending_decisions,
            "action_items": action_items,
        }

    def _build_documentation(self, prompt: str, blocks: List[Tuple[str, str, str]]) -> Dict:
        """Synthesize User Stories, Risk Register, and Action Items from existing agent JSON + RAG context."""
        agent_data: Dict = {}
        ao_match = re.search(
            r"EXISTING AGENT OUTPUTS:\s*(\{.*?\})\s*\n\nCONTEXT:",
            prompt,
            flags=re.DOTALL,
        )
        if ao_match:
            try:
                agent_data = json.loads(ao_match.group(1))
            except json.JSONDecodeError:
                agent_data = {}

        scope = agent_data.get("scope") or {}
        risks_section = agent_data.get("risks") or {}
        blockers_section = agent_data.get("blockers") or {}
        rag_citations = [f"[{label}] {source}" for label, source, _ in blocks[:3]]

        user_stories: List[Dict] = []
        deliverables = scope.get("deliverables") or []
        in_scope = scope.get("in_scope") or []

        for idx, d in enumerate(deliverables[:5]):
            title = str(d.get("title") or "").strip()
            if not title:
                continue
            role = d.get("owner") or "Project Team Member"
            desc = str(d.get("description") or title).strip()
            ev = list(d.get("sources") or []) or rag_citations[:1] or scope.get("sources_used", [])[:1]
            user_stories.append(
                {
                    "story_id": f"US-{len(user_stories) + 1:03d}",
                    "user_role": role,
                    "user_story": f"As a {role}, I want {title}, so that {desc}.",
                    "acceptance_criteria": [
                        f"Deliverable '{title}' meets documented scope requirements.",
                        *(
                            [f"Completed by target date: {d['due_date']}"]
                            if d.get("due_date")
                            else ["Verified against uploaded project artifacts."]
                        ),
                    ],
                    "priority": "High" if idx < 2 else "Medium",
                    "source_evidence": ev,
                }
            )

        if not user_stories:
            for idx, req in enumerate(in_scope[:4]):
                ev = rag_citations[idx : idx + 1] or rag_citations[:1] or scope.get("sources_used", [])[:1]
                user_stories.append(
                    {
                        "story_id": f"US-{idx + 1:03d}",
                        "user_role": "Project Stakeholder",
                        "user_story": f"As a Project Stakeholder, I want {req}, so that project objectives are satisfied.",
                        "acceptance_criteria": [f"Requirement verified: {req}"],
                        "priority": "High" if idx == 0 else "Medium",
                        "source_evidence": ev,
                    }
                )

        risk_register: List[Dict] = []
        for idx, r in enumerate(risks_section.get("risks") or []):
            desc = str(r.get("description") or r.get("title") or "").strip()
            if not desc:
                continue
            owner = self._extract_owner(desc)
            ev = list(r.get("sources") or []) or rag_citations[:1] or risks_section.get("sources_used", [])[:1]
            risk_register.append(
                {
                    "risk_id": str(r.get("risk_id") or f"RSK-{idx + 1:03d}"),
                    "risk_description": desc,
                    "risk_category": str(r.get("category") or "General"),
                    "probability": str(r.get("probability") or "Medium"),
                    "impact": str(r.get("impact") or ""),
                    "severity": str(r.get("severity") or "Medium"),
                    "mitigation_strategy": str(r.get("mitigation_plan") or ""),
                    "responsible_person": owner,
                    "source_evidence": ev,
                }
            )

        blockers_list = blockers_section.get("blockers") or []
        action_items: List[Dict] = []
        for idx, a in enumerate(blockers_section.get("action_items") or []):
            task = str(a.get("task") or "").strip()
            if not task:
                continue
            related_blk = None
            task_words = {w for w in re.findall(r"[a-z0-9]{4,}", task.lower())}
            for blk in blockers_list:
                blk_words = {w for w in re.findall(r"[a-z0-9]{4,}", str(blk.get("description", "")).lower())}
                if task_words & blk_words:
                    related_blk = f"{blk.get('blocker_id', 'BLK')}: {str(blk.get('description', ''))[:80]}"
                    break
            ev = list(a.get("sources") or []) or rag_citations[:1] or blockers_section.get("sources_used", [])[:1]
            action_items.append(
                {
                    "action_id": f"ACT-{idx + 1:03d}",
                    "action_description": task,
                    "assigned_person": a.get("assignee"),
                    "priority": str(a.get("priority") or "Medium"),
                    "due_date": a.get("deadline"),
                    "status": str(a.get("status") or "Open"),
                    "related_blocker": related_blk,
                    "source_evidence": ev,
                }
            )

        return {
            "project_name": scope.get("project_name") or self.project_name_hint or "Project Workspace",
            "user_stories": user_stories,
            "risk_register": risk_register,
            "action_items": action_items,
        }

    def _build_chat_answer(self, prompt: str, blocks: List[Tuple[str, str, str]]) -> str:
        if not blocks:
            return "No matching document excerpts were found for this project."

        q_match = re.search(
            r"USER QUESTION:\s*(.*?)(?:\n\nProvide a clear|\Z)", prompt, flags=re.DOTALL
        )
        question = q_match.group(1).strip() if q_match else ""
        low_q = question.lower()

        # Optional structured summary for the same project (strictly project-scoped)
        summary_data: Dict = {}
        sum_match = re.search(
            r"PROJECT INTELLIGENCE SUMMARY \(THIS PROJECT ONLY\):\s*(\{.*?\})\s*\n\nCONTEXT:",
            prompt,
            flags=re.DOTALL,
        )
        if sum_match:
            try:
                summary_data = json.loads(sum_match.group(1))
            except json.JSONDecodeError:
                summary_data = {}

        all_lines = _split_lines(blocks)
        citations = ", ".join(f"[{lbl}] {src}" for lbl, src, _ in blocks[:4])

        # Intent-specific grounded responses with structured format
        if any(k in low_q for k in ("on track", "summarize", "summary", "project status", "current status")):
            score = summary_data.get("health_score")
            h_status = summary_data.get("health_status")
            risk_cnt = summary_data.get("risk_count")
            blk_cnt = summary_data.get("blocker_count")
            if score is not None:
                if score >= 80 and (blk_cnt or 0) == 0:
                    proj_status = f"On track (Health: {score}/100 — {h_status})"
                elif score >= 60:
                    proj_status = f"At risk / Needs attention (Health: {score}/100 — {h_status})"
                else:
                    proj_status = f"At risk / Delayed (Health: {score}/100 — {h_status})"
            elif any(w in " ".join(ln.lower() for _, _, ln in all_lines) for w in ("delay", "blocked", "blocker", "overdue", "critical")):
                proj_status = "At risk (Schedule threats or blockers detected in documents)"
            elif all_lines:
                proj_status = "Partially documented (Run full Project Analysis or upload sprint progress updates for a complete status score)"
            else:
                proj_status = "Insufficient information"

            evidence_lines = [f"- {line} [{lbl} — {src}]" for lbl, src, line in all_lines[:4]]
            if summary_data.get("project_goal"):
                evidence_lines.insert(0, f"- Documented Goal: {summary_data['project_goal']}")

            issues = []
            for b in summary_data.get("top_blockers") or []:
                issues.append(f"- Blocker [{b.get('severity', 'High')}]: {b.get('description')}")
            for r in summary_data.get("top_risks") or []:
                issues.append(f"- Risk [{r.get('severity', 'Medium')}]: {r.get('title')}")
            if not issues:
                issues = [
                    f"- {ln} [{lbl} — {src}]"
                    for lbl, src, ln in all_lines
                    if any(w in ln.lower() for w in ("block", "risk", "delay", "constraint", "pending"))
                ][:3]
            issues_text = "\n".join(issues) if issues else "- No explicit blockers or critical schedule delays reported in uploaded documents."

            recs = summary_data.get("recommendations") or []
            rec_text = (
                "\n".join(f"- {r}" for r in recs[:3])
                if recs
                else "- Review open action items and mitigate flagged risks based on the cited documents."
            )

            return (
                f"**Project Status:** {proj_status}\n\n"
                f"**Evidence:**\n" + "\n".join(evidence_lines) + "\n\n"
                f"**Identified Issues:**\n{issues_text}\n\n"
                f"**Recommendation:**\n{rec_text}"
            )

        if any(k in low_q for k in ("prioritize", "priority", "next step", "what should")):
            recs = summary_data.get("recommendations") or []
            prio_lines = [
                (lbl, src, ln)
                for lbl, src, ln in all_lines
                if any(w in ln.lower() for w in ("block", "high", "critical", "mitigat", "action", "deadline", "overdue"))
            ]
            bullets = [f"- {rec}" for rec in recs[:3]] + [
                f"- {ln} [{lbl} — {src}]" for lbl, src, ln in prio_lines[:3]
            ]
            if bullets:
                return "**Recommended Priorities (Grounded in Project Data):**\n\n" + "\n".join(bullets)
            return f"The uploaded documents do not specify explicit priorities yet. Reviewed sources: {citations}."

        if any(k in low_q for k in ("risk", "biggest risk", "challenge")):
            top_risks = summary_data.get("top_risks") or []
            risk_lines = [
                (lbl, src, ln)
                for lbl, src, ln in all_lines
                if any(w in ln.lower() for w in ("risk", "rsk-", "latency", "delay", "sla", "breach", "vulnerab", "constraint"))
            ]
            if risk_lines or top_risks:
                bullets = [f"- {ln} [{lbl} — {src}]" for lbl, src, ln in risk_lines[:4]]
                if not bullets:
                    bullets = [f"- [{r.get('id')}] {r.get('title')} ({r.get('severity')})" for r in top_risks]
                return "**Identified Project Risks:**\n\n" + "\n".join(bullets)
            return f"No explicit risks were found in the uploaded documents for this project. Sources checked: {citations}."

        if any(k in low_q for k in ("blocker", "unresolved")):
            blk_lines = [
                (lbl, src, ln)
                for lbl, src, ln in all_lines
                if any(w in ln.lower() for w in ("block", "blk-", "stalled", "impediment", "pending approval", "waiting"))
            ]
            if blk_lines:
                return "**Unresolved Blockers & Impediments:**\n\n" + "\n".join(
                    f"- {ln} [{lbl} — {src}]" for lbl, src, ln in blk_lines[:4]
                )
            return f"No unresolved blockers are mentioned in this project's uploaded documents. Sources checked: {citations}."

        if any(k in low_q for k in ("task", "action item", "pending task", "todo")):
            pending_acts = summary_data.get("pending_actions") or []
            task_lines = [
                (lbl, src, ln)
                for lbl, src, ln in all_lines
                if any(w in ln.lower() for w in ("action", "todo", "task", "pending", "in progress", "assign", "due", "deliverable"))
            ]
            bullets = [f"- {ln} [{lbl} — {src}]" for lbl, src, ln in task_lines[:4]]
            if not bullets and pending_acts:
                bullets = [
                    f"- {a.get('task')} (Status: {a.get('status')}, Owner: {a.get('assignee') or 'Unassigned'})"
                    for a in pending_acts
                ]
            if bullets:
                return "**Pending Tasks & Action Items:**\n\n" + "\n".join(bullets)
            return f"No explicit pending tasks or action items were found in this project's uploaded documents. Sources checked: {citations}."

        if any(k in low_q for k in ("decision", "pending decision", "approval")):
            dec_lines = [
                (lbl, src, ln)
                for lbl, src, ln in all_lines
                if any(w in ln.lower() for w in ("decision", "pending", "approval", "decide", "tbd", "open question"))
            ]
            if dec_lines:
                return "**Pending Decisions & Approvals:**\n\n" + "\n".join(
                    f"- {ln} [{lbl} — {src}]" for lbl, src, ln in dec_lines[:4]
                )
            return f"No pending decisions were found in this project's uploaded documents. Sources checked: {citations}."

        if any(k in low_q for k in ("deliverable", "pending deliverable", "milestone", "requirement")):
            del_lines = [
                (lbl, src, ln)
                for lbl, src, ln in all_lines
                if any(w in ln.lower() for w in ("deliverable", "milestone", "sprint", "due", "planned", "in progress", "portal", "module", "requirement"))
            ]
            if del_lines:
                return "**Deliverables & Milestones from Project Documents:**\n\n" + "\n".join(
                    f"- {ln} [{lbl} — {src}]" for lbl, src, ln in del_lines[:4]
                )
            return f"No explicit deliverables were found in this project's uploaded documents. Sources checked: {citations}."

        # General grounded lookup + honest missing-evidence check
        stop_words = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "are", "is", "was", "were", "the", "this", "that", "these", "those",
            "our", "your", "project", "about", "does", "have", "has", "with", "from",
            "for", "into", "tell", "give", "show", "find", "list", "current", "any",
        }
        q_words = {
            w for w in re.findall(r"[a-z0-9]{3,}", low_q) if w not in stop_words
        }

        scored_lines: List[Tuple[int, str, str, str]] = []
        for label, source, line in all_lines:
            l_words = set(re.findall(r"[a-z0-9]{3,}", line.lower()))
            overlap = len(q_words & l_words)
            scored_lines.append((overlap, label, source, line))

        scored_lines.sort(key=lambda x: x[0], reverse=True)
        best_overlap = scored_lines[0][0] if scored_lines else 0

        if q_words and best_overlap == 0:
            sample_topics = "; ".join(line[:90] for _, _, line in all_lines[:2])
            return (
                f"I could not find evidence about '{question}' in this project's uploaded documents "
                f"(sources checked: {citations}). "
                + (f"Documented topics available include: {sample_topics}." if sample_topics else "")
            )

        top = [item for item in scored_lines if item[0] > 0][:4] or scored_lines[:3]
        bullets = [f"- {line} [{label} — {source}]" for _, label, source, line in top]
        return "Based on this project's uploaded documents:\n\n" + "\n".join(bullets)

    @staticmethod
    def _extract_owner(text: str) -> Optional[str]:
        m = re.search(
            r"(?:Owner|Assignee|Lead|Responsible|By):\s*([A-Za-z][A-Za-z0-9 &_-]{1,35})",
            text,
            flags=re.IGNORECASE,
        )
        return m.group(1).strip(" .,;:") if m else None

    @staticmethod
    def _extract_date(text: str) -> Optional[str]:
        m = re.search(
            r"(?:Due|Deadline|Target|By):\s*([A-Za-z0-9 ,/-]{2,25})|(Week\s+\d+|Sprint\s+\d+|\d{4}-\d{2}-\d{2})",
            text,
            flags=re.IGNORECASE,
        )
        if not m:
            return None
        return (m.group(1) or m.group(2) or "").strip(" .,;:") or None
