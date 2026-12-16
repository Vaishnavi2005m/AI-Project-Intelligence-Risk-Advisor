"""Verification script for Task 4: Vector Store Indexing.

Tests ChromaDB setup, chunk and embedding indexing, metadata preservation,
similarity querying, metadata filtering, and ID lookups.
"""

import shutil
import sys
from pathlib import Path

# Ensure backend folder is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ingestion.document_loader import DocumentLoader
from app.rag.chunker import DocumentChunker, TextChunk
from app.rag.embedder import EmbeddingGenerator
from app.rag.vector_store import VectorStore


def verify_vector_store() -> None:
    print("=" * 60)
    print("Verification: Vector Store Indexing with ChromaDB")
    print("=" * 60)

    test_db_dir = PROJECT_ROOT / "test_chroma_db"
    if test_db_dir.exists():
        shutil.rmtree(test_db_dir, ignore_errors=True)

    try:
        # 1. Initialize VectorStore
        print("\n1. Initializing VectorStore (Persistent Mode)...")
        store = VectorStore(
            collection_name="test_project_intel",
            persist_directory=test_db_dir,
        )
        print(f"Collection Name   : {store.collection_name}")
        print(f"Persist Directory : {store.persist_directory}")
        assert store.count() == 0, "Initial collection should be empty"
        print("Passed: VectorStore initialized with count = 0.")

        # 2. Ingest, Chunk, and Embed Sample Documents
        print("\n2. Ingesting, Chunking, and Embedding Sample Documents...")
        samples_dir = PROJECT_ROOT / "data" / "sample_documents"
        documents = DocumentLoader.load_directory(samples_dir)
        chunker = DocumentChunker(chunk_size=250, chunk_overlap=50)
        chunks = chunker.chunk_documents(documents)
        embedder = EmbeddingGenerator()
        embeddings = embedder.embed_chunks(chunks)

        print(f"Generated {len(chunks)} chunks and {len(embeddings)} corresponding embeddings.")
        assert len(chunks) == len(embeddings), "Mismatch between chunks and embeddings"

        # 3. Index into ChromaDB
        print("\n3. Indexing Chunks and Embeddings into ChromaDB...")
        store.add_chunks(chunks=chunks, embeddings=embeddings)
        total_indexed = store.count()
        print(f"Total Indexed in ChromaDB: {total_indexed}")
        assert total_indexed == len(chunks), f"Expected {len(chunks)} items indexed, got {total_indexed}"
        print("Passed: All chunks and embeddings successfully indexed!")

        # 4. Verify Metadata Preservation via get_by_id
        print("\n4. Verifying Metadata and Lineage Preservation...")
        sample_chunk = chunks[0]
        retrieved = store.get_by_id(sample_chunk.chunk_id)
        assert retrieved is not None, f"Chunk {sample_chunk.chunk_id} not found by ID"
        print(f"Lookup chunk ID  : {retrieved['chunk_id']}")
        print(f"Retrieved meta   : {retrieved['metadata']}")
        print(f"Original source  : {sample_chunk.metadata['source']}")

        assert retrieved["metadata"]["filename"] == sample_chunk.metadata["filename"]
        assert retrieved["metadata"]["file_type"] == sample_chunk.metadata["file_type"]
        assert retrieved["metadata"]["source"] == sample_chunk.metadata["source"]
        assert int(retrieved["metadata"]["chunk_index"]) == sample_chunk.metadata["chunk_index"]
        print("Passed: Full source document lineage and metadata preserved accurately.")

        # 5. Querying by Semantic Similarity
        print("\n5. Testing Vector Similarity Query...")
        query_text = "What are the latency SLA risks and mitigation patterns?"
        query_vec = embedder.embed_text(query_text)
        results = store.query_by_embedding(query_embedding=query_vec, n_results=3)

        print(f"Query: '{query_text}'")
        print(f"Retrieved {len(results)} nearest chunks:")
        for idx, res in enumerate(results, start=1):
            print(f"  Result {idx}:")
            print(f"    Chunk ID   : {res['chunk_id']}")
            print(f"    File       : {res['metadata'].get('filename')} ({res['metadata'].get('file_type')})")
            print(f"    Similarity : {res['similarity']}")
            print(f"    Preview    : '{res['text'][:90]}...'")

        assert len(results) == 3, f"Expected 3 results, got {len(results)}"
        # The top result should be from sample_risk_register.csv or architecture
        top_result = results[0]
        assert "risk" in top_result["text"].lower() or "sla" in top_result["text"].lower(), (
            "Top result should be semantically relevant to SLA risks"
        )
        print("Passed: Semantic nearest-neighbor retrieval working accurately!")

        # 6. Metadata Filtering
        print("\n6. Testing Metadata Filtered Retrieval (where={'file_type': 'pdf'})...")
        pdf_results = store.query_by_embedding(
            query_embedding=query_vec,
            n_results=2,
            where={"file_type": "pdf"},
        )
        print(f"Filtered Results Count: {len(pdf_results)}")
        for r in pdf_results:
            assert r["metadata"]["file_type"] == "pdf", "Filtered query returned non-pdf item"
            print(f"  Confirmed PDF chunk: {r['chunk_id']}")
        print("Passed: Metadata filtering accurately limits vector search scope.")

        print("\n" + "=" * 60)
        print("ALL VECTOR STORE INDEXING CHECKS PASSED SUCCESSFULLY!")
        print("=" * 60)

    finally:
        # Clean up temporary test database
        if test_db_dir.exists():
            shutil.rmtree(test_db_dir, ignore_errors=True)


if __name__ == "__main__":
    verify_vector_store()
