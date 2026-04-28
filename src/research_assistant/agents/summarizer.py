"""Summarizer agent — synthesizes retrieved sources into structured research notes."""

from research_assistant.models.research_output import Citation, QueryPlan, ResearchNote
from research_assistant.utils.ollama_client import OllamaClient

SYSTEM = """You are a research summarizer. Given a sub-question and relevant source excerpts, produce a structured research note.
Output JSON with this exact schema:
{
  "topic": "<concise topic title>",
  "content": "<detailed synthesis of the sources, 2-4 paragraphs>",
  "key_points": ["<key finding>", ...],
  "confidence": <0.0-1.0 float based on source quality and coverage>
}"""

PROMPT_TEMPLATE = """Sub-question: {sub_query}

Source excerpts:
{excerpts}

Synthesize the above sources into a structured research note answering the sub-question.
List 3-5 key points."""

_MAX_CITATIONS_PER_NOTE = 4


class SummarizerAgent:
    """Produces one ResearchNote per sub-query by synthesising the top citations."""

    def __init__(self, ollama: OllamaClient):
        self.ollama = ollama

    def summarize(self, plan: QueryPlan, citations: list[Citation]) -> list[ResearchNote]:
        """Generate a ResearchNote for each sub-query in *plan* using *citations* as sources."""
        notes: list[ResearchNote] = []

        for sub_query in plan.sub_queries:
            relevant = self._pick_relevant(citations)
            if not relevant:
                continue

            excerpts = "\n\n".join(
                f"[{i+1}] Source: {c.source}\n{c.excerpt}" for i, c in enumerate(relevant)
            )

            raw = self.ollama.generate_json(
                prompt=PROMPT_TEMPLATE.format(sub_query=sub_query, excerpts=excerpts),
                system=SYSTEM,
            )

            notes.append(ResearchNote(
                topic=raw.get("topic", sub_query),
                content=raw.get("content", ""),
                key_points=raw.get("key_points", []),
                confidence=float(raw.get("confidence", 0.5)),
                citations=relevant,
            ))

        return notes

    def _pick_relevant(self, citations: list[Citation]) -> list[Citation]:
        """Return the top-scored citations up to the per-note limit."""
        return sorted(citations, key=lambda c: c.relevance_score, reverse=True)[:_MAX_CITATIONS_PER_NOTE]
