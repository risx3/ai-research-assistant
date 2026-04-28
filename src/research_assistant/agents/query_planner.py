"""Query Planner agent — decomposes a research question into focused sub-queries."""

from research_assistant.models.research_output import QueryPlan
from research_assistant.utils.ollama_client import OllamaClient

SYSTEM = """You are a research query planner. Given a research question, decompose it into focused sub-queries and extract search keywords.
Output JSON with this exact schema:
{
  "sub_queries": ["<specific sub-question>", ...],
  "search_keywords": ["<keyword>", ...],
  "reasoning": "<brief explanation of your decomposition strategy>"
}"""

PROMPT_TEMPLATE = """Research question: {query}

Decompose this into 3-5 focused sub-queries that together fully answer the original question.
Extract 5-8 specific search keywords or phrases."""


class QueryPlannerAgent:
    """Breaks a broad research question into targeted sub-queries and search keywords."""

    def __init__(self, ollama: OllamaClient):
        self.ollama = ollama

    def plan(self, query: str) -> QueryPlan:
        """Decompose *query* into a structured QueryPlan."""
        raw = self.ollama.generate_json(
            prompt=PROMPT_TEMPLATE.format(query=query),
            system=SYSTEM,
        )
        return QueryPlan(
            original_query=query,
            sub_queries=raw.get("sub_queries", [query]),
            search_keywords=raw.get("search_keywords", []),
            reasoning=raw.get("reasoning", ""),
        )
