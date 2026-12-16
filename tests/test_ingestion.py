"""Verification script for Task 3: Document Ingestion Module.

Tests extracting text and metadata from PDF, DOCX, CSV, and TXT files.
"""

import sys
from pathlib import Path

# Ensure backend folder is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ingestion.document_loader import DocumentLoader


def verify_all_formats() -> None:
    samples_dir = PROJECT_ROOT / "data" / "sample_documents"
    print(f"Verifying document ingestion against directory: {samples_dir}\n" + "=" * 60)

    sample_files = [
        "sample_architecture_brief.pdf",
        "sample_project_charter.docx",
        "sample_risk_register.csv",
        "sample_project_overview.txt",
    ]

    all_passed = True

    for filename in sample_files:
        file_path = samples_dir / filename
        print(f"\nTesting File: {filename}")
        print("-" * 50)

        if not file_path.exists():
            print(f"FAILED: File does not exist: {file_path}")
            all_passed = False
            continue

        try:
            doc = DocumentLoader.load_document(file_path)
            print(f"Extraction Status : SUCCESS")
            print(f"Format            : {doc.metadata.get('file_type')}")
            print(f"Character Count   : {doc.metadata.get('char_count')}")
            print(f"Metadata Captured : {doc.metadata}")
            preview = doc.text[:140].replace("\n", " ")
            print(f"Extracted Preview : '{preview}...'")

            # Basic assertions
            assert len(doc.text.strip()) > 0, "Extracted text cannot be empty"
            assert doc.metadata.get("filename") == filename, "Filename metadata mismatch"
            assert doc.metadata.get("source") == str(file_path.resolve()), "Source path mismatch"

        except Exception as err:
            print(f"FAILED: Exception occurred: {err}")
            all_passed = False

    print("\n" + "=" * 60)
    # Test batch directory loader as well
    batch_docs = DocumentLoader.load_directory(samples_dir)
    print(f"Directory Loader Verification: Loaded {len(batch_docs)} documents.")
    assert len(batch_docs) == 4, f"Expected 4 documents from directory loader, got {len(batch_docs)}"

    if all_passed:
        print("\nALL 4 FORMATS VERIFIED SUCCESSFULLY!")
    else:
        print("\nVERIFICATION ENCOUNTERED FAILURES.")
        exit(1)


if __name__ == "__main__":
    verify_all_formats()
