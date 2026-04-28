"""Retriever agent — fetches relevant sources from the vector store and the web."""

from research_assistant.config import config
from research_assistant.models.research_output import Citation, QueryPlan
from research_assistant.utils.vector_store import VectorStore


class RetrieverAgent:
    """Collects citations by searching the local vector store and optionally the web.

    Args:
        vector_store: Initialised VectorStore to query for local documents.
        web_search_enabled: Override the global config flag for web search.
        max_retrieval_docs: Override the global config limit for vector search results.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        web_search_enabled: bool | None = None,
        max_retrieval_docs: int | None = None,
    ):
        self.vector_store = vector_store
        self.web_search_enabled = (
            web_search_enabled if web_search_enabled is not None else config.web_search_enabled
        )
        self.max_retrieval_docs = max_retrieval_docs or config.max_retrieval_docs

    def retrieve(self, plan: QueryPlan) -> list[Citation]:
        """Return deduplicated, relevance-sorted citations for all sub-queries in *plan*."""
        seen_sources: set[str] = set()
        citations: list[Citation] = []

        for sub_query in plan.sub_queries:
            results = self.vector_store.search(sub_query, n_results=self.max_retrieval_docs)
            for r in results:
                if r["source"] not in seen_sources:
                    seen_sources.add(r["source"])
                    citations.append(Citation(
                        source=r["source"],
                        url=r["url"] or None,
                        excerpt=r["content"][:500],
                        relevance_score=r["relevance_score"],
                    ))

        if self.web_search_enabled:
            for c in self._web_search(plan.search_keywords):
                if c.source not in seen_sources:
                    seen_sources.add(c.source)
                    citations.append(c)

        return sorted(citations, key=lambda c: c.relevance_score, reverse=True)

    def _web_search(self, keywords: list[str]) -> list[Citation]:
        """Search DuckDuckGo with the top keywords and return citations."""
        try:
            from ddgs import DDGS
        except ImportError:
            return []

        citations: list[Citation] = []
        query = " ".join(keywords[:4])
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=config.web_search_max_results):
                    citations.append(Citation(
                        source=r.get("title") or r.get("href", "unknown"),
                        url=r.get("href"),
                        excerpt=r.get("body", "")[:500],
                        relevance_score=0.5,
                    ))
        except Exception:
            pass
        return citations
