"""Retriever: finds the document chunks an agent or the chat assistant should read.

It sits on top of the embedder and the vector store and adds:
    - project isolation (only chunks of one project_id)
    - file-type filters (for example only meeting notes in .docx or .txt)
    - several queries at once, merged and de-duplicated
    - a ready-to-use context block with source labels [S1], [S2], ... so that an LLM
      answer can be traced back to the exact file and chunk.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class RetrievedChunk:
    """One chunk returned by the retriever."""

    chunk_id: str
    text: str
    similarity: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def filename(self) -> str:
        return str(self.metadata.get("filename", "unknown"))

    @property
    def file_type(self) -> str:
        return str(self.metadata.get("file_type", ""))

    @property
    def chunk_index(self) -> int:
        return int(self.metadata.get("chunk_index", 0))

    def citation(self) -> str:
        """Short human-readable source, for example 'meeting_notes.docx (chunk 2)'."""
        return f"{self.filename} (chunk {self.chunk_index})"


class Retriever:
    """Semantic retrieval over the project knowledge base."""

    def __init__(self, embedder: Any, vector_store: Any, default_project_id: Optional[str] = None) -> None:
        """
        Args:
            embedder: Object with `embed_text(str) -> list[float]` (EmbeddingGenerator).
            vector_store: Object with `query_by_embedding(...)` (VectorStore).
            default_project_id: Used when a call does not pass project_id.
        """
        self.embedder = embedder
        self.vector_store = vector_store
        self.default_project_id = default_project_id

    @classmethod
    def from_pipeline(cls, pipeline: Any, default_project_id: Optional[str] = None) -> "Retriever":
        """Build a retriever that reuses the embedder and store of an existing RAGPipeline."""
        return cls(pipeline.embedder, pipeline.vector_store, default_project_id)

    # ----------------------------------------------------------------- filters
    @staticmethod
    def build_where(
        project_id: Optional[str] = None, file_types: Optional[Sequence[str]] = None
    ) -> Optional[Dict[str, Any]]:
        """Build a ChromaDB `where` filter from a project id and/or file types."""
        conditions: List[Dict[str, Any]] = []
        if project_id:
            conditions.append({"project_id": project_id})
        if file_types:
            types = [t.lower().lstrip(".") for t in file_types]
            conditions.append({"file_type": types[0]} if len(types) == 1 else {"file_type": {"$in": types}})
        if not conditions:
            return None
        return conditions[0] if len(conditions) == 1 else {"$and": conditions}

    # --------------------------------------------------------------- retrieval
    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        project_id: Optional[str] = None,
        file_types: Optional[Sequence[str]] = None,
        min_similarity: float = 0.0,
    ) -> List[RetrievedChunk]:
        """Return the chunks most similar to `query`, best first."""
        if not query or not query.strip():
            return []
        where = self.build_where(project_id or self.default_project_id, file_types)
        embedding = self.embedder.embed_text(query)
        rows = self.vector_store.query_by_embedding(query_embedding=embedding, n_results=n_results, where=where)
        chunks = [
            RetrievedChunk(
                chunk_id=r["chunk_id"], text=r["text"], similarity=float(r["similarity"]), metadata=r.get("metadata") or {}
            )
            for r in rows
        ]
        return [c for c in chunks if c.similarity >= min_similarity]

    def retrieve_many(
        self,
        queries: Sequence[str],
        n_per_query: int = 4,
        project_id: Optional[str] = None,
        file_types: Optional[Sequence[str]] = None,
        min_similarity: float = 0.0,
        max_total: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Run several queries, merge the results and remove duplicates.

        A chunk found by more than one query is kept once, with its best similarity.
        Agents use this to look at a topic from several angles (for example
        'project goals', 'objectives', 'success criteria').
        """
        best: Dict[str, RetrievedChunk] = {}
        for q in queries:
            for chunk in self.retrieve(q, n_per_query, project_id, file_types, min_similarity):
                if chunk.chunk_id not in best or chunk.similarity > best[chunk.chunk_id].similarity:
                    best[chunk.chunk_id] = chunk
        merged = sorted(best.values(), key=lambda c: c.similarity, reverse=True)
        if not max_total or len(merged) <= max_total:
            return merged

        # Ensure multi-document representation: keep top chunk from each distinct document
        # first so newly uploaded or concise files are not crowded out by one large doc.
        selected: List[RetrievedChunk] = []
        seen_ids = set()
        seen_files = set()
        for chunk in merged:
            doc_key = str(chunk.metadata.get("doc_id") or chunk.filename)
            if doc_key not in seen_files:
                seen_files.add(doc_key)
                selected.append(chunk)
                seen_ids.add(chunk.chunk_id)
                if len(selected) >= max_total:
                    return selected

        for chunk in merged:
            if chunk.chunk_id not in seen_ids:
                selected.append(chunk)
                seen_ids.add(chunk.chunk_id)
                if len(selected) >= max_total:
                    break
        return selected


def build_context(chunks: Sequence[RetrievedChunk], max_chars: int = 8000) -> Tuple[str, Dict[str, RetrievedChunk]]:
    """Turn chunks into a prompt-ready context block.

    Each chunk gets a label [S1], [S2], ... The LLM is asked to cite these labels, and the
    returned dict maps each label back to the chunk (file name, chunk index, text).

    Returns:
        (context_text, {label: chunk}). Chunks that would exceed `max_chars` are left out.
    """
    parts: List[str] = []
    sources: Dict[str, RetrievedChunk] = {}
    used = 0
    for chunk in chunks:
        label = f"S{len(sources) + 1}"
        block = f"[{label}] Source: {chunk.citation()}\n{chunk.text.strip()}"
        if used + len(block) > max_chars and sources:
            break
        parts.append(block)
        sources[label] = chunk
        used += len(block)
    return "\n\n".join(parts), sources
