"""Risk Detection and Delivery Forecasting Agent.

Identifies schedule risks, dependency bottlenecks, technical vulnerabilities,
and delivery challenges grounded in uploaded project documents.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.agents.base_agent import BaseAgent
from app.core.config import DEFAULT_PROJECT_ID
from app.core.llm_client import LLMError


class RiskItem(BaseModel):
    """An identified risk item grounded in document context."""

    risk_id: str
    title: str
    category: str = "General"  # Technical, Schedule, Dependency, Operational, Resource
    description: str
    severity: str = "Medium"  # Low, Medium, High, Critical
    probability: str = "Medium"  # Low, Medium, High
    impact: str = ""
    mitigation_plan: str = ""
    sources: List[str] = Field(default_factory=list)


class DeliveryForecast(BaseModel):
    """Delivery forecast and milestone health projection."""

    overall_risk_level: str = "Moderate"  # Low, Moderate, High, Critical
    delivery_confidence: str = "Medium"  # High, Medium, Low
    schedule_threats: List[str] = Field(default_factory=list)
    dependency_gaps: List[str] = Field(default_factory=list)
    key_recommendations: List[str] = Field(default_factory=list)


class RiskAnalysisResult(BaseModel):
    """Complete structured risk and delivery forecast result."""

    project_id: str
    risks: List[RiskItem] = Field(default_factory=list)
    delivery_forecast: DeliveryForecast = Field(default_factory=DeliveryForecast)
    sources_used: List[str] = Field(default_factory=list)


RISK_SYSTEM_PROMPT = """You are a Project Intelligence Risk and Delivery Assurance Agent.
Your task is to analyze project document excerpts to identify:
1. Technical and architectural risks (e.g. latency, scale, API rate limits)
2. Schedule risks and delivery bottlenecks
3. Dependency gaps and external blockers
4. Clear mitigation strategies for each risk
5. Overall delivery forecast and health assessment

STRICT GROUNDING RULES:
- Identify only risks mentioned or clearly evidenced in the uploaded context.
- Do NOT invent hypothetical risks, probabilities, dates, or generic advice detached from the documents.
- Distinguish documented facts (in description/impact) from recommended mitigations (in mitigation_plan and key_recommendations).
- Assign severity: Low, Medium, High, or Critical.
- Assign probability: Low, Medium, or High.
- Cite supporting chunks using labels like [S1], [S2].
- Return a single valid JSON object. No commentary outside JSON.
"""

RISK_PROMPT_TEMPLATE = """Analyze the following document context for project risks, dependency bottlenecks, and delivery threats.

CONTEXT:
{context}

Return a single JSON object with this exact structure:
{{
  "risks": [
    {{
      "risk_id": "RSK-001",
      "title": "Short title of the risk",
      "category": "Technical",
      "description": "Specific details of what could go wrong",
      "severity": "High",
      "probability": "Medium",
      "impact": "Potential impact on milestones, budget or quality",
      "mitigation_plan": "Actionable mitigation strategy",
      "sources": ["[S1]"]
    }}
  ],
  "delivery_forecast": {{
    "overall_risk_level": "High",
    "delivery_confidence": "Medium",
    "schedule_threats": ["Threat to milestone 1 date due to API delay"],
    "dependency_gaps": ["Third-party auth vendor has no SLA"],
    "key_recommendations": ["Establish fallback mock service", "Add caching layer"]
  }}
}}
"""


class RiskDetectionAgent(BaseAgent):
    """Identifies risks, dependency gaps, and projects delivery challenges."""

    def __init__(self, retriever: Any, llm_client: Any) -> None:
        super().__init__(retriever, llm_client, agent_name="RiskDetectionAgent")

    def run(self, project_id: Optional[str] = None) -> RiskAnalysisResult:
        """Run risk detection and delivery forecasting for the specified project."""
        proj_id = project_id or self.retriever.default_project_id or DEFAULT_PROJECT_ID

        # Multi-angle targeted semantic queries for risk detection
        queries = [
            "risk register severity probability mitigation technical operational",
            "latency SLA breach architectural constraints system bottleneck",
            "schedule risks delivery challenges delays deadline slip milestone threat",
            "dependency gaps third party API integration vendor blocker",
            "mitigation plan contingency fallback preventive measures",
        ]

        context, source_map = self.gather_context(
            queries=queries,
            project_id=proj_id,
            n_per_query=4,
            max_total=10,
            max_chars=7500,
        )

        if not context.strip():
            return RiskAnalysisResult(
                project_id=proj_id,
                risks=[],
                delivery_forecast=DeliveryForecast(
                    overall_risk_level="Low",
                    delivery_confidence="High",
                    key_recommendations=["No documents found to analyze."],
                ),
            )

        prompt = RISK_PROMPT_TEMPLATE.format(context=context)

        try:
            raw_data = self.llm_client.generate_json(prompt=prompt, system=RISK_SYSTEM_PROMPT)
            if not isinstance(raw_data, dict):
                raise LLMError("LLM output is not a JSON object dictionary.")
        except Exception as err:
            raise LLMError(f"RiskDetectionAgent failed to extract risk JSON: {err}") from err

        used_sources = list({chunk.citation() for chunk in source_map.values()})

        # Process risks list
        raw_risks = raw_data.get("risks", [])
        risks = []
        for idx, r in enumerate(raw_risks):
            if isinstance(r, dict):
                risks.append(
                    RiskItem(
                        risk_id=str(r.get("risk_id") or f"RSK-{idx+1:03d}"),
                        title=str(r.get("title") or "Unnamed Risk"),
                        category=str(r.get("category") or "General"),
                        description=str(r.get("description") or ""),
                        severity=str(r.get("severity") or "Medium"),
                        probability=str(r.get("probability") or "Medium"),
                        impact=str(r.get("impact") or ""),
                        mitigation_plan=str(r.get("mitigation_plan") or ""),
                        sources=r.get("sources") or [],
                    )
                )

        raw_forecast = raw_data.get("delivery_forecast") or {}
        forecast = DeliveryForecast(
            overall_risk_level=str(raw_forecast.get("overall_risk_level") or "Moderate"),
            delivery_confidence=str(raw_forecast.get("delivery_confidence") or "Medium"),
            schedule_threats=raw_forecast.get("schedule_threats") or [],
            dependency_gaps=raw_forecast.get("dependency_gaps") or [],
            key_recommendations=raw_forecast.get("key_recommendations") or [],
        )

        return RiskAnalysisResult(
            project_id=proj_id,
            risks=risks,
            delivery_forecast=forecast,
            sources_used=used_sources,
        )
