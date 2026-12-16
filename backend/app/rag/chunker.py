"""Document Chunking Module.

Implements text chunking with configurable chunk size, chunk overlap,
and preservation of source document metadata.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import uuid

from app.ingestion.document_loader import Document


@dataclass
class TextChunk:
    """Represents a discrete text chunk produced from a parent document."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate chunk fields."""
        if not self.chunk_id:
            self.chunk_id = str(uuid.uuid4())
        if not isinstance(self.text, str):
            raise TypeError("Chunk text must be a string.")
        if not isinstance(self.metadata, dict):
            raise TypeError("Chunk metadata must be a dictionary.")


class DocumentChunker:
    """Splits document text into overlapping chunks while preserving lineage metadata."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: Optional[List[str]] = None,
    ) -> None:
        """Initialize chunker with size and overlap configuration.

        Args:
            chunk_size: Maximum character length for each chunk (default: 500).
            chunk_overlap: Number of characters to overlap between adjacent chunks (default: 100).
            separators: Hierarchy of separators to split text naturally (default: paragraphs, lines, sentences, spaces).

        Raises:
            ValueError: If chunk_size <= 0 or chunk_overlap >= chunk_size or chunk_overlap < 0.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " "]

    def _split_text_with_overlap(self, text: str) -> List[Dict[str, Any]]:
        """Split a raw text string into chunks respecting size, overlap, and boundaries.

        Returns a list of dicts with 'text', 'start_char', and 'end_char'.
        """
        clean_text = text.strip()
        if not clean_text:
            return []

        # If text is already smaller than or equal to chunk_size, return it whole
        if len(clean_text) <= self.chunk_size:
            return [{"text": clean_text, "start_char": 0, "end_char": len(clean_text)}]

        step = self.chunk_size - self.chunk_overlap
        chunks: List[Dict[str, Any]] = []
        start = 0
        total_len = len(clean_text)

        while start < total_len:
            end = min(start + self.chunk_size, total_len)

            # If we are not at the end of the text, try to break at a natural separator
            if end < total_len:
                best_break = -1
                for sep in self.separators:
                    # Look for the separator in the last 20% of the chunk window
                    search_start = max(start, end - int(self.chunk_size * 0.3))
                    pos = clean_text.rfind(sep, search_start, end)
                    if pos != -1:
                        best_break = pos + len(sep)
                        break

                if best_break != -1 and best_break > start:
                    end = best_break

            chunk_content = clean_text[start:end].strip()
            if chunk_content:
                chunks.append(
                    {
                        "text": chunk_content,
                        "start_char": start,
                        "end_char": end,
                    }
                )

            # Advance start pointer
            if end >= total_len:
                break

            # Calculate next start point taking overlap into account
            next_start = end - self.chunk_overlap
            if next_start <= start:
                next_start = start + step
            start = next_start

        return chunks

    def chunk_document(self, document: Document) -> List[TextChunk]:
        """Split a Document into TextChunk objects preserving parent metadata.

        Args:
            document: Ingested Document instance.

        Returns:
            List of TextChunk instances with preserved and enriched metadata.
        """
        raw_chunks = self._split_text_with_overlap(document.text)
        filename = document.metadata.get("filename", "unknown")
        # When project_id / doc_id are present, include them in the chunk ID so multiple
        # projects or documents with identical filenames never overwrite each other.
        project_id = document.metadata.get("project_id")
        doc_id = document.metadata.get("doc_id")
        base_name = f"{doc_id}__{filename}" if doc_id else filename
        id_prefix = f"{project_id}__{base_name}" if project_id else base_name
        total_chunks = len(raw_chunks)

        text_chunks: List[TextChunk] = []
        for idx, chunk_info in enumerate(raw_chunks):
            # Create a deterministic, human-readable chunk_id
            chunk_id = f"{id_prefix}_chunk_{idx}"

            # Copy parent metadata and add chunk-specific attributes
            metadata = dict(document.metadata)
            metadata.update(
                {
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "start_char": chunk_info["start_char"],
                    "end_char": chunk_info["end_char"],
                    "chunk_char_count": len(chunk_info["text"]),
                }
            )

            text_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=chunk_info["text"],
                    metadata=metadata,
                )
            )

        return text_chunks

    def chunk_documents(self, documents: List[Document]) -> List[TextChunk]:
        """Split multiple Document instances into TextChunks.

        Args:
            documents: List of Document instances.

        Returns:
            Aggregated list of all TextChunk instances.
        """
        all_chunks: List[TextChunk] = []
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        return all_chunks
