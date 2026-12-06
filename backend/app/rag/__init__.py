"""RAG pipeline package exports.

The embedder is imported lazily: loading sentence-transformers (and PyTorch) takes
several seconds, so modules that do not need embeddings (chunker, retriever tests)
stay fast. `from app.rag import EmbeddingGenerator` still works.
"""

from app.rag.chunker import DocumentChunker, TextChunk
from app.rag.vector_store import VectorStore

__all__ = ["DocumentChunker", "TextChunk", "EmbeddingGenerator", "VectorStore"]


def __getattr__(name):
    if name == "EmbeddingGenerator":
        from app.rag.embedder import EmbeddingGenerator

        return EmbeddingGenerator
    raise AttributeError(f"module 'app.rag' has no attribute {name!r}")
