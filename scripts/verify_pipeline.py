"""Automated verification script for Step 6: Integration.

Validates the full end-to-end workflow:
Document Upload -> Text Extraction -> Chunking -> Embedding Generation -> Vector Store Indexing.
"""

import shutil
import sys
from pathlib import Path

# Ensure backend folder is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.rag_service import RAGPipeline


def test_end_to_end_integration() -> None:
    print("=" * 65)
    print("Integration Verification: Full Milestone 1 RAG Workflow")
    print("=" * 65)

    test_db = PROJECT_ROOT / "test_integration_chroma"
    if test_db.exists():
        shutil.rmtree(test_db, ignore_errors=True)

    try:
        # Initialize pipeline
        pipeline = RAGPipeline(
            chunk_size=250,
            chunk_overlap=50,
            embedding_model="all-MiniLM-L6-v2",
            collection_name="integration_test_collection",
            persist_directory=test_db,
        )

        samples_dir = PROJECT_ROOT / "data" / "sample_documents"

        # 1. Test single file workflow: PDF
        print("\n1. Testing single-file pipeline execution (PDF)...")
        pdf_path = samples_dir / "sample_architecture_brief.pdf"
        res_pdf = pipeline.process_file(pdf_path)
        print(f"  Result: {res_pdf}")
        assert res_pdf["format"] == "pdf"
        assert res_pdf["chunks_count"] > 0
        assert res_pdf["total_indexed_now"] > 0
        print("Passed: PDF file processed end-to-end through all RAG stages.")

        # 2. Test directory batch workflow (All 4 formats)
        print("\n2. Testing directory batch pipeline execution (PDF, DOCX, CSV, TXT)...")
        batch_summary = pipeline.process_directory(samples_dir)
        print(f"  Documents loaded: {batch_summary['documents_loaded']}")
        print(f"  Chunks created  : {batch_summary['chunks_created']}")
        print(f"  Total in DB     : {batch_summary['total_indexed_in_db']}")
        assert batch_summary["documents_loaded"] == 4, "Must load all 4 sample document formats"
        assert batch_summary["total_indexed_in_db"] >= batch_summary["chunks_created"]

        formats_seen = {details["file_type"] for details in batch_summary["files"].values()}
        assert formats_seen == {"pdf", "docx", "csv", "txt"}, f"Expected all 4 formats, got: {formats_seen}"
        print("Passed: All 4 formats ingested, chunked, embedded, and indexed in batch.")

        # 3. Test Retrieval Quality & Source Traceability
        print("\n3. Testing Retrieval Quality & Lineage Retention...")
        query = "API latency and mitigation patterns for SLA breach"
        matches = pipeline.search(query=query, n_results=3)

        assert len(matches) > 0, "Pipeline search returned 0 results"
        print(f"  Query: '{query}'")
        for i, m in enumerate(matches, 1):
            print(f"    Match {i}: {m['metadata']['filename']} (Similarity: {m['similarity']:.4f})")
            assert "source" in m["metadata"], "Source path missing from retrieved metadata"
            assert "filename" in m["metadata"], "Filename missing from retrieved metadata"
            assert "file_type" in m["metadata"], "File type missing from retrieved metadata"
            assert "chunk_id" in m, "Chunk ID missing from retrieved result"

        print("Passed: Semantic retrieval returns grounded chunks with full source lineage.")

        # 4. Pipeline Stats
        stats = pipeline.get_stats()
        assert stats["total_indexed_chunks"] > 0
        assert stats["embedding_dimension"] == 384
        print(f"\n4. Pipeline Stats verified: {stats}")

        print("\n" + "=" * 65)
        print("FULL MILESTONE 1 INTEGRATION SUCCESSFULLY VERIFIED!")
        print("=" * 65)

    finally:
        if test_db.exists():
            shutil.rmtree(test_db, ignore_errors=True)


if __name__ == "__main__":
    test_end_to_end_integration()
