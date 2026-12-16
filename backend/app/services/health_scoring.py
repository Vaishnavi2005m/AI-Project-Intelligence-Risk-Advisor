"""Explainable 5-Dimension Project Health Scoring Service (Milestone 3 - Module 2).

Computes a deterministic 0-100 project health score from extracted Scope, Risk,
and Blocker agent outputs across five dimensions:
1. Scope Clarity
2. Timeline Health
3. Risk Level
4. Blocker Status
5. Action Item Progress

Status categories:
- 80-100: Healthy
- 60-79: Needs Attention
- 0-59: At Risk
"""

from datetime import date
import re
from typing import List, Optional, Tuple
from pydantic import BaseModel, Field

from app.agents.blocker_agent import BlockerAnalysisResult
from app.agents.risk_agent import RiskAnalysisResult
from app.agents.scope_agent import ScopeAnalysisResult


def health_status_from_score(score: int) -> str:
    """Map numeric 0-100 health score to official Milestone 3 status label."""
    if score >= 80:
        return "Healthy"
    if score >= 60:
        return "Needs Attention"
    return "At Risk"


def _is_overdue_text(text: Optional[str], status: Optional[str] = None) -> bool:
    """Detect whether a date/description indicates an overdue or delayed task."""
    if status and status.strip().lower() in {"done", "completed", "complete", "resolved"}:
        return False
    combined = f"{text or ''} {status or ''}".lower()
    if any(k in combined for k in ("overdue", "late", "slipped", "missed deadline", "behind schedule")):
        return True
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text or "")
    if iso_match:
        try:
            due = date.fromisoformat(iso_match.group(1))
            if due < date.today():
                return True
        except ValueError:
            pass
    return False


class HealthDimensionScore(BaseModel):
    """Score, explanation, evidence, and recommendations for one health dimension."""

    key: str
    name: str
    score: int
    weight: float
    status: str
    explanation: str
    evidence: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


class ProjectHealthReport(BaseModel):
    """Complete explainable health assessment for a project."""

    project_id: str
    overall_score: int
    status: str
    dimensions: List[HealthDimensionScore] = Field(default_factory=list)
    major_risks: List[str] = Field(default_factory=list)
    major_blockers: List[str] = Field(default_factory=list)
    summary_explanation: str = ""
    recommendations: List[str] = Field(default_factory=list)
    sources_used: List[str] = Field(default_factory=list)


def evaluate_project_health(
    scope: ScopeAnalysisResult,
    risks: RiskAnalysisResult,
    blockers: BlockerAnalysisResult,
    project_id: Optional[str] = None,
) -> ProjectHealthReport:
    """Compute a grounded, explainable 5-dimension ProjectHealthReport from agent outputs."""
    pid = project_id or scope.project_id or risks.project_id or blockers.project_id
    all_sources = sorted(
        set(scope.sources_used) | set(risks.sources_used) | set(blockers.sources_used)
    )

    if not all_sources:
        empty_dims = [
            HealthDimensionScore(
                key=k,
                name=n,
                score=0,
                weight=0.20,
                status="At Risk",
                explanation="No analyzed document evidence is available for this dimension yet.",
                evidence=[],
                recommendations=["Upload project documents and run multi-agent analysis."],
            )
            for k, n in (
                ("scope_clarity", "Scope Clarity"),
                ("timeline_health", "Timeline Health"),
                ("risk_level", "Risk Level"),
                ("blocker_status", "Blocker Status"),
                ("action_item_progress", "Action Item Progress"),
            )
        ]
        return ProjectHealthReport(
            project_id=pid,
            overall_score=0,
            status="At Risk",
            dimensions=empty_dims,
            summary_explanation="No documents have been analyzed for this project yet.",
            recommendations=["Upload PDF, DOCX, CSV, or TXT documents and run analysis."],
            sources_used=[],
        )

    # 1. Scope Clarity (0.20)
    scope_score = 70
    scope_ev: List[str] = []
    scope_recs: List[str] = []
    if scope.project_goal:
        scope_score += 10
        scope_ev.append(f"Project goal documented: {scope.project_goal[:110]}")
    else:
        scope_recs.append("Document an explicit high-level project goal statement.")

    if len(scope.in_scope) >= 2:
        scope_score += 10
        scope_ev.append(f"{len(scope.in_scope)} in-scope requirements identified.")
    elif len(scope.in_scope) == 1:
        scope_score += 5
        scope_ev.append("1 in-scope requirement identified.")
    else:
        scope_recs.append("Enumerate explicit in-scope deliverables and functional requirements.")

    if scope.deliverables:
        scope_score += 10
        scope_ev.append(f"{len(scope.deliverables)} deliverable(s) extracted.")
        unclear_deliv = sum(1 for d in scope.deliverables if not d.owner or not d.due_date)
        if unclear_deliv:
            penalty = min(unclear_deliv * 4, 12)
            scope_score -= penalty
            scope_ev.append(
                f"{unclear_deliv} deliverable(s) are missing an explicit owner or due date."
            )
            scope_recs.append("Assign owners and target dates to deliverables missing metadata.")
    else:
        scope_recs.append("Define concrete project deliverables in charter or planning documents.")

    scope_score = max(0, min(100, scope_score))
    scope_dim = HealthDimensionScore(
        key="scope_clarity",
        name="Scope Clarity",
        score=scope_score,
        weight=0.20,
        status=health_status_from_score(scope_score),
        explanation=(
            f"Scored {scope_score}/100 based on goal definition, {len(scope.in_scope)} requirement(s), "
            f"and {len(scope.deliverables)} deliverable(s)."
        ),
        evidence=scope_ev or ["Scope details inferred from uploaded documents."],
        recommendations=scope_recs or ["Maintain scope baseline reviews during sprint checkpoints."],
    )

    # 2. Timeline Health (0.20)
    has_timeline_data = bool(
        scope.milestones
        or any(d.due_date for d in scope.deliverables)
        or risks.delivery_forecast.schedule_threats
        or any(a.deadline for a in blockers.action_items)
    )
    timeline_score = 86 if has_timeline_data else 74
    time_ev: List[str] = []
    time_recs: List[str] = []

    if not has_timeline_data:
        time_ev.append("No explicit milestone or deadline dates were specified in the uploaded text.")
        time_recs.append("Add target milestone dates to improve schedule tracking accuracy.")
    else:
        time_ev.append(f"{len(scope.milestones)} milestone(s) tracked.")

    threats = risks.delivery_forecast.schedule_threats or []
    if threats:
        threat_pen = min(len(threats) * 12, 36)
        timeline_score -= threat_pen
        time_ev.extend([f"Schedule threat: {t}" for t in threats[:3]])
        time_recs.append("Create schedule buffers or parallel paths for threatened milestones.")

    overdue_items = [
        a.task for a in blockers.action_items if _is_overdue_text(a.deadline or a.task, a.status)
    ]
    delayed_milestones = [
        m.name for m in scope.milestones if _is_overdue_text(m.target_date or m.name, m.status)
    ]
    overdue_total = len(overdue_items) + len(delayed_milestones)
    if overdue_total:
        overdue_pen = min(overdue_total * 15, 45)
        timeline_score -= overdue_pen
        time_ev.append(f"{overdue_total} overdue task(s) or delayed milestone(s) detected.")
        time_recs.append("Re-baseline overdue deliverables and escalate delayed milestones immediately.")

    conf = risks.delivery_forecast.delivery_confidence.strip().lower()
    if conf == "low":
        timeline_score -= 12
        time_ev.append("Delivery forecast confidence is Low.")
    elif conf == "medium":
        timeline_score -= 4
        time_ev.append("Delivery forecast confidence is Medium.")
    elif conf == "high":
        timeline_score += 4
        time_ev.append("Delivery forecast confidence is High.")

    timeline_score = max(0, min(100, timeline_score))
    timeline_dim = HealthDimensionScore(
        key="timeline_health",
        name="Timeline Health",
        score=timeline_score,
        weight=0.20,
        status=health_status_from_score(timeline_score),
        explanation=(
            f"Scored {timeline_score}/100 reflecting {len(threats)} schedule threat(s), "
            f"{overdue_total} overdue/delayed item(s), and {risks.delivery_forecast.delivery_confidence} delivery confidence."
        ),
        evidence=time_ev,
        recommendations=time_recs or ["Continue tracking milestone dates at weekly checkpoints."],
    )

    # 3. Risk Level (0.20)
    risk_score = 95
    risk_ev: List[str] = []
    risk_recs: List[str] = []
    major_risks: List[str] = []

    if not risks.risks:
        risk_ev.append("No technical, schedule, or resource risks flagged in retrieved documents.")
    else:
        for r in risks.risks:
            sev = r.severity.strip().lower()
            has_mit = bool(r.mitigation_plan and r.mitigation_plan.strip())
            if sev == "critical":
                risk_score -= 22 if has_mit else 28
                major_risks.append(f"[{r.risk_id}] {r.title} (Critical): {r.description}")
            elif sev == "high":
                risk_score -= 14 if has_mit else 18
                major_risks.append(f"[{r.risk_id}] {r.title} (High): {r.description}")
            elif sev == "medium":
                risk_score -= 6 if has_mit else 8
            else:
                risk_score -= 3
            if not has_mit:
                risk_recs.append(f"Define a mitigation plan for {r.risk_id} ({r.title}).")

        risk_ev.append(
            f"{len(risks.risks)} risk(s) identified (Overall level: {risks.delivery_forecast.overall_risk_level})."
        )
        if risks.delivery_forecast.key_recommendations:
            risk_recs.extend(risks.delivery_forecast.key_recommendations[:3])

    risk_score = max(0, min(100, risk_score))
    risk_dim = HealthDimensionScore(
        key="risk_level",
        name="Risk Level",
        score=risk_score,
        weight=0.20,
        status=health_status_from_score(risk_score),
        explanation=(
            f"Scored {risk_score}/100 across {len(risks.risks)} detected risk(s) "
            f"({len(major_risks)} High/Critical)."
        ),
        evidence=risk_ev,
        recommendations=list(dict.fromkeys(risk_recs)) or ["Review the risk register each sprint."],
    )

    # 4. Blocker Status (0.20)
    blocker_score = 95
    blk_ev: List[str] = []
    blk_recs: List[str] = []
    major_blockers: List[str] = []

    if not blockers.blockers and not blockers.pending_decisions:
        blk_ev.append("No active blockers or pending decisions identified.")
    else:
        for b in blockers.blockers:
            sev = b.severity.strip().lower()
            if sev == "critical":
                blocker_score -= 28
                major_blockers.append(f"[{b.blocker_id}] (Critical): {b.description}")
            elif sev == "high":
                blocker_score -= 18
                major_blockers.append(f"[{b.blocker_id}] (High): {b.description}")
            elif sev == "medium":
                blocker_score -= 10
            else:
                blocker_score -= 5
            if b.suggested_resolution:
                blk_recs.append(f"Resolve {b.blocker_id}: {b.suggested_resolution}")

        if blockers.blockers:
            blk_ev.append(f"{len(blockers.blockers)} active blocker(s) reported.")
        if blockers.pending_decisions:
            dec_pen = min(len(blockers.pending_decisions) * 4, 16)
            blocker_score -= dec_pen
            blk_ev.append(f"{len(blockers.pending_decisions)} pending decision(s) awaiting resolution.")
            blk_recs.append("Schedule stakeholder review to close open pending decisions.")

    blocker_score = max(0, min(100, blocker_score))
    blocker_dim = HealthDimensionScore(
        key="blocker_status",
        name="Blocker Status",
        score=blocker_score,
        weight=0.20,
        status=health_status_from_score(blocker_score),
        explanation=(
            f"Scored {blocker_score}/100 with {len(blockers.blockers)} active blocker(s) "
            f"and {len(blockers.pending_decisions)} pending decision(s)."
        ),
        evidence=blk_ev,
        recommendations=list(dict.fromkeys(blk_recs)) or ["Keep monitoring dependencies for emerging blockers."],
    )

    # 5. Action Item Progress (0.20)
    act_ev: List[str] = []
    act_recs: List[str] = []
    actions = blockers.action_items or []
    if not actions:
        action_score = 75
        act_ev.append("No explicit action items were found in the uploaded documents.")
        act_recs.append("Capture action items with owners and target dates in meeting notes.")
    else:
        status_weights = {
            "done": 1.0,
            "completed": 1.0,
            "complete": 1.0,
            "in progress": 0.72,
            "active": 0.72,
            "open": 0.58,
            "pending": 0.55,
            "blocked": 0.15,
        }
        total_w = 0.0
        done_cnt = 0
        blocked_cnt = 0
        overdue_act_cnt = 0
        assigned_cnt = 0

        for a in actions:
            st = a.status.strip().lower()
            total_w += status_weights.get(st, 0.55)
            if st in {"done", "completed", "complete"}:
                done_cnt += 1
            if st == "blocked":
                blocked_cnt += 1
            if _is_overdue_text(a.deadline or a.task, a.status):
                overdue_act_cnt += 1
            if a.assignee:
                assigned_cnt += 1

        avg_progress = (total_w / len(actions)) * 100.0
        action_score = round(40 + avg_progress * 0.55)
        if assigned_cnt >= max(1, len(actions) // 2):
            action_score += 5
        else:
            act_recs.append("Assign explicit owners to unassigned action items.")

        if overdue_act_cnt:
            action_score -= min(overdue_act_cnt * 15, 40)
            act_ev.append(f"{overdue_act_cnt} overdue action item(s) detected.")
            act_recs.append("Prioritize overdue action items immediately.")
        if blocked_cnt:
            action_score -= min(blocked_cnt * 12, 30)
            act_ev.append(f"{blocked_cnt} action item(s) currently blocked.")

        act_ev.insert(
            0,
            f"{done_cnt}/{len(actions)} action item(s) completed; {assigned_cnt}/{len(actions)} have assigned owners.",
        )

    action_score = max(0, min(100, action_score))
    action_dim = HealthDimensionScore(
        key="action_item_progress",
        name="Action Item Progress",
        score=action_score,
        weight=0.20,
        status=health_status_from_score(action_score),
        explanation=(
            f"Scored {action_score}/100 across {len(actions)} extracted action item(s)."
        ),
        evidence=act_ev,
        recommendations=list(dict.fromkeys(act_recs)) or ["Maintain regular action-item follow-up in standups."],
    )

    dimensions = [scope_dim, timeline_dim, risk_dim, blocker_dim, action_dim]
    overall_score = max(0, min(100, round(sum(d.score * d.weight for d in dimensions))))
    overall_status = health_status_from_score(overall_score)

    combined_recs: List[str] = []
    for dim in sorted(dimensions, key=lambda x: x.score):
        for rec in dim.recommendations:
            if rec not in combined_recs:
                combined_recs.append(rec)

    summary_explanation = (
        f"Overall project health is {overall_score}/100 ({overall_status}). "
        f"Strongest area: {max(dimensions, key=lambda d: d.score).name} "
        f"({max(dimensions, key=lambda d: d.score).score}/100); "
        f"lowest area: {min(dimensions, key=lambda d: d.score).name} "
        f"({min(dimensions, key=lambda d: d.score).score}/100)."
    )

    return ProjectHealthReport(
        project_id=pid,
        overall_score=overall_score,
        status=overall_status,
        dimensions=dimensions,
        major_risks=major_risks,
        major_blockers=major_blockers,
        summary_explanation=summary_explanation,
        recommendations=combined_recs[:6],
        sources_used=all_sources,
    )


def summarize_health_tuple(
    scope: ScopeAnalysisResult,
    risks: RiskAnalysisResult,
    blockers: BlockerAnalysisResult,
) -> Tuple[int, str, List[str]]:
    """Return (overall_score, status, dimension_summary_lines) for orchestrator compatibility."""
    report = evaluate_project_health(scope=scope, risks=risks, blockers=blockers)
    lines = [
        f"{d.name}: {d.score}/100 ({d.status}) — {d.explanation}"
        for d in report.dimensions
    ]
    return report.overall_score, report.status, lines
