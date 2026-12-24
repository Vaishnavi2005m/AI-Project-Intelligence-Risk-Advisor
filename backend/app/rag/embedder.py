"""Embedding Generation Module.

Generates numerical dense vector embeddings from text chunks using
sentence-transformers (default: all-MiniLM-L6-v2).
"""

import os
from typing import Any, Dict, List, Optional, Union
import numpy as np
from sentence_transformers import SentenceTransformer

from app.rag.chunker import TextChunk

# Suppress Hugging Face symlink warning on Windows systems without developer mode
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


class EmbeddingGenerator:
    """Manages embedding model lifecycle and generates dense numerical vectors."""

    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
    ) -> None:
        """Initialize the embedding generator.

        Args:
            model_name: HuggingFace/Sentence-Transformers model name or local path.
            device: Target compute device ('cpu', 'cuda', etc.). If None, automatically selected.
        """
        self.model_name = model_name
        self.device = device
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            self._model = SentenceTransformer(
                model_name_or_path=model_name,
                device=device or "cpu",
                local_files_only=True,
            )
        except Exception:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
            self._model = SentenceTransformer(
                model_name_or_path=model_name,
                device=device or "cpu",
            )
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline
        # Use get_embedding_dimension with fallback for version compatibility
        if hasattr(self._model, "get_embedding_dimension"):
            self._dimension = self._model.get_embedding_dimension()
        else:
            self._dimension = self._model.get_sentence_embedding_dimension()

    @property
    def dimension(self) -> int:
        """Return the vector dimensionality produced by this model (e.g., 384)."""
        return int(self._dimension)

    def embed_text(self, text: str) -> List[float]:
        """Generate a dense numerical vector embedding for a single text string.

        Args:
            text: Text string to embed.

        Returns:
            List of floats representing the embedding vector.
        """
        if not isinstance(text, str):
            raise TypeError("Text input must be a string.")
        if not text.strip():
            raise ValueError("Cannot generate embedding for empty or whitespace-only text.")

        embedding = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    def embed_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        """Generate embeddings for a list of text strings in batches.

        Args:
            texts: List of strings to encode.
            batch_size: Number of texts per batch.
            show_progress_bar: Whether to display a progress indicator.

        Returns:
            List of embedding vectors (each vector is a list of floats).
        """
        if not texts:
            return []

        # Validate texts
        cleaned_texts = [t if isinstance(t, str) and t.strip() else " " for t in texts]

        embeddings = self._model.encode(
            cleaned_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
        )
        return embeddings.tolist()

    def embed_chunks(
        self,
        chunks: List[TextChunk],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        """Generate embeddings for a collection of TextChunk objects.

        Ensures that the exact same embedding model and normalization
        are applied consistently across all chunks in the pipeline.

        Args:
            chunks: List of TextChunk objects from the chunking module.
            batch_size: Batch size for encoding.
            show_progress_bar: Whether to show progress bar during encoding.

        Returns:
            List of numerical embedding vectors corresponding index-by-index to the chunks.
        """
        if not chunks:
            return []

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embed_texts(
            texts=texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
        )

        assert len(embeddings) == len(chunks), (
            f"Embedding count ({len(embeddings)}) must match chunk count ({len(chunks)})"
        )
        return embeddings
