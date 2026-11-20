"""Verification script for Task 4: Document Chunking.

Tests chunk size, chunk overlap, boundary detection, metadata preservation,
and chunking on real ingested sample files.
"""

import sys
from pathlib import Path

# Ensure backend folder is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ingestion.document_loader import Document, DocumentLoader
from app.rag.chunker import DocumentChunker, TextChunk


def test_chunker_basic_validation() -> None:
    print("Test 1: Parameter Validation Checks")
    print("-" * 50)

    # Invalid chunk_size <= 0
    try:
        DocumentChunker(chunk_size=0, chunk_overlap=10)
        assert False, "Should fail when chunk_size <= 0"
    except ValueError as e:
        print(f"Passed: Caught expected error for chunk_size=0: {e}")

    # Invalid chunk_overlap >= chunk_size
    try:
        DocumentChunker(chunk_size=100, chunk_overlap=100)
        assert False, "Should fail when chunk_overlap >= chunk_size"
    except ValueError as e:
        print(f"Passed: Caught expected error for chunk_overlap >= chunk_size: {e}")

    # Invalid negative overlap
    try:
        DocumentChunker(chunk_size=100, chunk_overlap=-5)
        assert False, "Should fail when chunk_overlap < 0"
    except ValueError as e:
        print(f"Passed: Caught expected error for negative overlap: {e}")


def test_chunking_and_overlap() -> None:
    print("\nTest 2: Chunking Mechanics & Overlap Integrity")
    print("-" * 50)

    sample_text = (
        "Artificial Intelligence (AI) in project intelligence transforms raw project artifacts into "
        "actionable delivery insights. Retrieval-Augmented Generation (RAG) grounds language models "
        "with specific project documents such as scope definitions, risk matrices, and sprint velocity charts. "
        "By dividing documents into smaller chunks and indexing them in a vector database, teams can query "
        "their historical and active sprint data efficiently."
    )

    doc = Document(
        text=sample_text,
        metadata={"filename": "test_doc.txt", "file_type": "txt", "source": "/path/test_doc.txt"},
    )

    chunker = DocumentChunker(chunk_size=150, chunk_overlap=40)
    chunks = chunker.chunk_document(doc)

    print(f"Original Text Length : {len(sample_text)} characters")
    print(f"Number of Chunks     : {len(chunks)}")

    assert len(chunks) > 1, f"Expected multiple chunks, got {len(chunks)}"

    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i} (ID: {chunk.chunk_id}, Length: {len(chunk.text)}):")
        print(f"  Metadata: {chunk.metadata}")
        print(f"  Content: '{chunk.text}'")

        # Verify metadata preservation
        assert chunk.metadata["filename"] == "test_doc.txt"
        assert chunk.metadata["file_type"] == "txt"
        assert chunk.metadata["source"] == "/path/test_doc.txt"
        assert chunk.metadata["chunk_index"] == i
        assert chunk.metadata["total_chunks"] == len(chunks)
        assert len(chunk.text) <= 150 + 20, "Chunk text exceeds maximum window threshold"

    print("\nOverlap Check: Verifying adjacent chunks overlap in content...")
    for i in range(len(chunks) - 1):
        c1_tail = chunks[i].text[-25:]
        c2_head = chunks[i + 1].text[:60]
        # At least some overlapping words should appear in c2_head
        shared_words = [w for w in c1_tail.split() if len(w) > 3 and w in c2_head]
        assert len(shared_words) > 0, f"Expected overlapping words between chunk {i} and {i+1}"
    print("Passed: Verified adjacent chunks maintain semantic continuity!")


def test_chunking_ingested_documents() -> None:
    print("\nTest 3: Chunking Ingested Documents from Step 2")
    print("-" * 50)

    samples_dir = PROJECT_ROOT / "data" / "sample_documents"
    documents = DocumentLoader.load_directory(samples_dir)
    assert len(documents) == 4, f"Expected 4 loaded documents, got {len(documents)}"

    # Configure chunker with chunk_size=200, overlap=50
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=50)
    all_chunks = chunker.chunk_documents(documents)

    print(f"Total documents loaded : {len(documents)}")
    print(f"Total chunks generated : {len(all_chunks)}")

    assert len(all_chunks) >= 4, "Should produce at least 1 chunk per document"

    # Verify every chunk has proper source tracking
    for chunk in all_chunks:
        assert "filename" in chunk.metadata, "Missing filename in metadata"
        assert "source" in chunk.metadata, "Missing source in metadata"
        assert "file_type" in chunk.metadata, "Missing file_type in metadata"
        assert "chunk_index" in chunk.metadata, "Missing chunk_index in metadata"
        assert "chunk_id" in chunk.metadata, "Missing chunk_id in metadata"
        assert len(chunk.text.strip()) > 0, "Chunk text cannot be empty"

    print("\nSummary per document:")
    docs_summary = {}
    for c in all_chunks:
        fn = c.metadata["filename"]
        docs_summary[fn] = docs_summary.get(fn, 0) + 1

    for fn, count in docs_summary.items():
        print(f"  - {fn}: {count} chunk(s)")

    print("\nALL CHUNKING CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_chunker_basic_validation()
    test_chunking_and_overlap()
    test_chunking_ingested_documents()
