"""Verification script for Task 4: Embedding Generation.

Tests embedding model initialization, vector dimension, determinism/consistency,
semantic similarity fidelity, and chunk batch embedding.
"""

import sys
from pathlib import Path
import numpy as np

# Ensure backend folder is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ingestion.document_loader import DocumentLoader
from app.rag.chunker import DocumentChunker
from app.rag.embedder import EmbeddingGenerator


def cosine_similarity(v1: list, v2: list) -> float:
    """Calculate cosine similarity between two float vectors."""
    a = np.array(v1)
    b = np.array(v2)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def verify_embedding_pipeline() -> None:
    print("=" * 60)
    print("Verification: Embedding Generation Module")
    print("=" * 60)

    # 1. Initialization and dimension
    print("\n1. Initializing EmbeddingGenerator (model: all-MiniLM-L6-v2)...")
    embedder = EmbeddingGenerator()
    print(f"Model Name           : {embedder.model_name}")
    print(f"Embedding Dimension  : {embedder.dimension}")
    assert embedder.dimension == 384, f"Expected dimension 384, got {embedder.dimension}"
    print("Passed: Correct model loaded with expected dimension 384.")

    # 2. Single text embedding
    print("\n2. Testing Single Text Embedding...")
    sample_text = "Project schedule risk due to delays in third-party API integration."
    vector = embedder.embed_text(sample_text)
    assert isinstance(vector, list), "Embedding should be a Python list"
    assert len(vector) == 384, f"Vector length mismatch: {len(vector)}"
    assert all(isinstance(val, float) for val in vector), "All elements must be floats"
    norm = np.linalg.norm(vector)
    assert abs(norm - 1.0) < 1e-4, f"Embedding is not normalized: norm={norm}"
    print(f"Generated Vector Length: {len(vector)}, L2 Norm: {norm:.4f}")
    print("Passed: Single text embedded successfully with float elements.")

    # 3. Consistency / Determinism check
    print("\n3. Testing Model Consistency...")
    vector_repeat = embedder.embed_text(sample_text)
    diff = np.max(np.abs(np.array(vector) - np.array(vector_repeat)))
    assert diff < 1e-6, f"Embeddings are not deterministic across calls: diff={diff}"
    print(f"Maximum absolute difference between repeated runs: {diff}")
    print("Passed: Consistent and deterministic embeddings guaranteed.")

    # 4. Semantic Similarity Sanity Check
    print("\n4. Testing Semantic Similarity Fidelity...")
    doc_text = "Severe technical risk: database query latency exceeds allowable SLA threshold."
    relevant_query = "Database performance issues and slow response times breach SLA."
    irrelevant_query = "The company cafeteria serves fresh salads and sandwiches daily."

    vec_doc = embedder.embed_text(doc_text)
    vec_rel = embedder.embed_text(relevant_query)
    vec_irrel = embedder.embed_text(irrelevant_query)

    sim_rel = cosine_similarity(vec_doc, vec_rel)
    sim_irrel = cosine_similarity(vec_doc, vec_irrel)

    print(f"Similarity with relevant query   : {sim_rel:.4f}")
    print(f"Similarity with irrelevant query : {sim_irrel:.4f}")
    assert sim_rel > sim_irrel, "Relevant text must score significantly higher than irrelevant text"
    assert sim_rel > 0.5, f"Relevant semantic similarity should be > 0.5, got {sim_rel}"
    assert sim_irrel < 0.25, f"Irrelevant semantic similarity should be low, got {sim_irrel}"
    print("Passed: Embedding vectors exhibit strong semantic clustering.")

    # 5. Embedding Ingested Document Chunks
    print("\n5. Embedding Real Document Chunks from Sample Documents...")
    samples_dir = PROJECT_ROOT / "data" / "sample_documents"
    documents = DocumentLoader.load_directory(samples_dir)
    chunker = DocumentChunker(chunk_size=250, chunk_overlap=50)
    chunks = chunker.chunk_documents(documents)

    print(f"Total chunks to embed: {len(chunks)}")
    embeddings = embedder.embed_chunks(chunks)

    assert len(embeddings) == len(chunks), "Count of embeddings does not match chunk count"
    for i, emb in enumerate(embeddings):
        assert len(emb) == 384, f"Chunk {i} embedding has invalid dimension {len(emb)}"

    print(f"Successfully generated {len(embeddings)} dense embeddings (384-d each) for all chunks.")

    print("\n" + "=" * 60)
    print("ALL EMBEDDING GENERATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    verify_embedding_pipeline()
