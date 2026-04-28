"""ChromaDB-backed vector store with word-level text chunking."""

import hashlib
from pathlib import Path

import chromadb
from chromadb.config import Settings

from research_assistant.config import config
from research_assistant.utils.ollama_client import OllamaClient


class VectorStore:
    """Persistent vector store for document chunks, using cosine similarity search."""

    def __init__(self, ollama: OllamaClient):
        self.ollama = ollama
        self.client = chromadb.PersistentClient(
            path=config.chroma_persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="research_docs",
            metadata={"hnsw:space": "cosine"},
        )

    def _chunk_text(self, text: str) -> list[str]:
        """Split text into overlapping word-level chunks."""
        size, overlap = config.chunk_size, config.chunk_overlap
        words = text.split()
        chunks: list[str] = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i : i + size])
            if chunk:
                chunks.append(chunk)
            i += size - overlap
        return chunks

    def add_document(self, text: str, source: str, url: str | None = None) -> int:
        """Chunk, embed, and upsert a document. Returns the number of chunks stored."""
        chunks = self._chunk_text(text)
        ids, embeddings, docs, metas = [], [], [], []
        for idx, chunk in enumerate(chunks):
            doc_id = hashlib.md5(f"{source}:{idx}:{chunk[:50]}".encode()).hexdigest()
            ids.append(doc_id)
            embeddings.append(self.ollama.embed(chunk))
            docs.append(chunk)
            metas.append({"source": source, "url": url or "", "chunk_idx": idx})

        self.collection.upsert(ids=ids, embeddings=embeddings, documents=docs, metadatas=metas)
        return len(chunks)

    def add_file(self, path: str | Path) -> int:
        """Index a local PDF, TXT, or MD file. Returns the number of chunks stored."""
        path = Path(path)
        if path.suffix == ".pdf":
            text = self._read_pdf(path)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        return self.add_document(text, source=path.name, url=None)

    def search(self, query: str, n_results: int | None = None) -> list[dict]:
        """Return the top-n most relevant chunks for a query.

        Returns an empty list when the collection has no documents yet.
        Each result dict contains ``content``, ``source``, ``url``, and
        ``relevance_score`` (0–1, higher is better).
        """
        if self.collection.count() == 0:
            return []

        n = n_results or config.max_retrieval_docs
        embedding = self.ollama.embed(query)
        results = self.collection.query(
            query_embeddings=[embedding],
            n_results=min(n, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "content": doc,
                "source": meta["source"],
                "url": meta.get("url", ""),
                "relevance_score": round(1 - dist, 4),
            })
        return output

    def count(self) -> int:
        """Return the total number of chunks stored."""
        return self.collection.count()

    @staticmethod
    def _read_pdf(path: Path) -> str:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
