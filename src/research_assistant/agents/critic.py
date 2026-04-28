"""Critic agent — evaluates research notes for completeness, gaps, and confidence."""

from research_assistant.models.research_output import CritiqueResult, QueryPlan, ResearchNote
from research_assistant.utils.ollama_client import OllamaClient

SYSTEM = """You are a critical research reviewer. Evaluate research notes for completeness, accuracy, and gaps.
Output JSON with this exact schema:
{
  "strengths": ["<strength>", ...],
  "weaknesses": ["<weakness>", ...],
  "missing_aspects": ["<aspect not covered>", ...],
  "confidence_score": <0.0-1.0 overall confidence in the research>,
  "recommendation": "<one-paragraph actionable recommendation>"
}"""

PROMPT_TEMPLATE = """Original research question: {query}

Research notes produced:
{notes_summary}

Critically evaluate:
1. Does the research fully answer the original question?
2. Are there important aspects missing?
3. How reliable and complete are the sources?
4. What should be investigated further?"""


class CriticAgent:
    """Reviews the full set of research notes and produces a structured critique."""

    def __init__(self, ollama: OllamaClient):
        self.ollama = ollama

    def critique(self, plan: QueryPlan, notes: list[ResearchNote]) -> CritiqueResult:
        """Evaluate *notes* against the original query and return a CritiqueResult."""
        notes_summary = "\n\n".join(
            f"Topic: {n.topic}\nKey points: {', '.join(n.key_points)}\nConfidence: {n.confidence}"
            for n in notes
        )

        raw = self.ollama.generate_json(
            prompt=PROMPT_TEMPLATE.format(query=plan.original_query, notes_summary=notes_summary),
            system=SYSTEM,
        )

        return CritiqueResult(
            strengths=raw.get("strengths", []),
            weaknesses=raw.get("weaknesses", []),
            missing_aspects=raw.get("missing_aspects", []),
            confidence_score=float(raw.get("confidence_score", 0.5)),
            recommendation=raw.get("recommendation", ""),
        )
