"""Command-line demo running the Multi-Agent Intelligence Orchestrator.

Runs:
1. ScopeExtractionAgent
2. RiskDetectionAgent
3. BlockerActionAgent
4. Synthesizes ProjectIntelligenceDossier
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.agents.orchestrator import AgentOrchestrator
from app.api.server import get_llm_client, get_pipeline
from app.core import config
from app.rag.retriever import Retriever


def run_agents_demo() -> None:
    print("=" * 75)
    print("   AI PROJECT INTELLIGENCE & RISK ADVISOR - MULTI-AGENT DEMO")
    print("=" * 75)

    pipeline = get_pipeline()
    stats = pipeline.get_stats()
    indexed_count = stats.get("total_indexed_chunks", 0)
    print(f"ChromaDB Knowledge Base: {indexed_count} indexed chunks")

    if indexed_count == 0:
        print("Knowledge base is empty. Ingesting sample documents from data/sample_documents...")
        pipeline.process_directory(config.SAMPLE_DOCS)
        stats = pipeline.get_stats()
        print(f"Ingested {stats.get('total_indexed_chunks', 0)} chunks.")

    retriever = Retriever.from_pipeline(pipeline, default_project_id=config.DEFAULT_PROJECT_ID)
    llm = get_llm_client()

    print(f"Active LLM Provider: {llm.provider.upper()} (Model: {llm.model})")
    print("Executing Multi-Agent Workflow (Scope -> Risk -> Blocker)...\n")

    orchestrator = AgentOrchestrator(retriever=retriever, llm_client=llm)
    dossier = orchestrator.analyze_project(project_id=config.DEFAULT_PROJECT_ID)

    # 1. Scope
    print("=" * 75)
    print(f"1. SCOPE & DELIVERABLES: {dossier.scope.project_name}")
    print("=" * 75)
    print(f"Goal: {dossier.scope.project_goal}")
    if dossier.scope.in_scope:
        print("\nIn Scope:")
        for item in dossier.scope.in_scope:
            print(f"  - {item}")
    if dossier.scope.deliverables:
        print("\nDeliverables:")
        for d in dossier.scope.deliverables:
            print(f"  * {d.title} (Owner: {d.owner or 'Unassigned'}, Due: {d.due_date or 'TBD'})")
            if d.description:
                print(f"    {d.description}")

    # 2. Risks
    print("\n" + "=" * 75)
    print(f"2. RISK RADAR (Overall Risk: {dossier.risks.delivery_forecast.overall_risk_level})")
    print("=" * 75)
    print(f"Delivery Confidence: {dossier.risks.delivery_forecast.delivery_confidence}")
    for r in dossier.risks.risks:
        print(f"\n  [{r.risk_id}] {r.title} (Severity: {r.severity}, Probability: {r.probability})")
        print(f"    Description: {r.description}")
        if r.mitigation_plan:
            print(f"    Mitigation : {r.mitigation_plan}")

    # 3. Blockers & Actions
    print("\n" + "=" * 75)
    print(f"3. BLOCKERS & ACTIONS ({len(dossier.blockers.blockers)} Blockers, {len(dossier.blockers.action_items)} Actions)")
    print("=" * 75)
    for b in dossier.blockers.blockers:
        print(f"\n  [{b.blocker_id}] {b.description} (Severity: {b.severity}, Area: {b.affected_area})")
        if b.suggested_resolution:
            print(f"    Resolution: {b.suggested_resolution}")

    if dossier.blockers.action_items:
        print("\nAction Items:")
        for a in dossier.blockers.action_items:
            print(f"  * {a.task} [Assignee: {a.assignee or 'Team'}, Deadline: {a.deadline or 'TBD'}, Status: {a.status}]")

    print("\n" + "=" * 75)
    print("Referenced Sources:")
    for s in dossier.all_sources_referenced:
        print(f"  - {s}")
    print("=" * 75)
    print("Multi-Agent Intelligence Analysis Completed Successfully!\n")


if __name__ == "__main__":
    run_agents_demo()
