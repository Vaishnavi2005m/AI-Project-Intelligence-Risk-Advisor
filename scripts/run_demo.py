"""Main entry-point for Milestone 1: AI Project Intelligence & Risk Advisor.

Executes the complete integrated workflow:
Document Upload -> Text Extraction -> Chunking -> Embedding Generation -> Vector Store Indexing.
"""

import sys
from pathlib import Path

# Add backend to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHROMA_PATH,
    EMBEDDING_MODEL,
    SAMPLE_DOCS,
)
from app.services.rag_service import RAGPipeline


def run_pipeline_demo() -> None:
    print("=" * 70)
    print("   AI PROJECT INTELLIGENCE & RISK ADVISOR - MILESTONE 1 PIPELINE")
    print("=" * 70)

    samples_dir = SAMPLE_DOCS
    db_dir = CHROMA_PATH

    print(f"\n[STEP 1] Initializing Integrated RAG Pipeline...")
    print(f"  * Document Source   : {samples_dir}")
    print(f"  * Vector Persistence: {db_dir}")
    print(f"  * Embedding Model   : {EMBEDDING_MODEL} (384-dimensional dense vectors)")
    print(f"  * Chunk Configuration: chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP}")

    pipeline = RAGPipeline(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        embedding_model=EMBEDDING_MODEL,
        collection_name="project_intelligence_m1",
        persist_directory=db_dir,
    )

    print(f"\n[STEP 2] Processing Documents across all 4 supported formats...")
    print("  Supported Formats: PDF, DOCX, CSV, TXT\n" + "-" * 70)

    # Process all sample documents in the directory
    summary = pipeline.process_directory(samples_dir)

    print(f"  Ingestion Summary:")
    print(f"  * Total Documents Loaded : {summary['documents_loaded']}")
    print(f"  * Total Chunks Created   : {summary['chunks_created']}")
    print(f"  * Total Chunks in DB     : {summary['total_indexed_in_db']}")
    print(f"\n  Breakdown by File:")
    for fname, details in summary["files"].items():
        print(f"    - [{details['file_type'].upper():4s}] {fname} ({details['char_count']} chars)")

    print("\n" + "-" * 70)
    print("[STEP 3] Verifying Semantic Retrieval (RAG Query Execution)")
    print("-" * 70)

    test_queries = [
        "What technical risks are associated with third-party APIs and latency?",
        "What is the charter and scope boundary of Milestone 1?",
    ]

    for q_idx, query in enumerate(test_queries, start=1):
        print(f"\nQuery #{q_idx}: \"{query}\"")
        results = pipeline.search(query=query, n_results=2)

        for r_idx, res in enumerate(results, start=1):
            meta = res["metadata"]
            print(f"  Match {r_idx} [Similarity: {res['similarity']:.4f}]")
            print(f"    Source File : {meta.get('filename')} (Format: {meta.get('file_type')})")
            print(f"    Chunk ID    : {res['chunk_id']}")
            preview = res["text"].replace("\n", " ")[:120]
            print(f"    Content     : \"{preview}...\"")

    print("\n" + "=" * 70)
    print("Pipeline Stats:")
    for k, v in pipeline.get_stats().items():
        print(f"  {k:22s}: {v}")
    print("=" * 70)
    print("Milestone 1 Workflow Executed and Verified Successfully!")


if __name__ == "__main__":
    run_pipeline_demo()
