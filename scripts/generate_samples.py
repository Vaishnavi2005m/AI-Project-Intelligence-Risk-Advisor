"""Generate the 4 official sample project documents in data/sample_documents/."""

import csv
from pathlib import Path

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "sample_documents"


def generate_samples() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. PDF: sample_architecture_brief.pdf
    pdf_path = SAMPLES_DIR / "sample_architecture_brief.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    text_obj = c.beginText(72, 720)
    text_obj.setFont("Helvetica", 11)
    for line in [
        "Architecture Brief: Retrieval-Augmented Generation",
        "1. Ingestion Layer: Extracts raw text and metadata across disparate formats.",
        "2. Chunking Layer: Divides text into manageable overlapping semantic windows.",
        "3. Embedding Layer: Encodes text chunks into dense vector representations.",
        "4. Vector Store: Indexes vector embeddings with ChromaDB for nearest-neighbor search.",
        "Source tracking ensures all stored chunks trace back to their origin files.",
    ]:
        text_obj.textLine(line)
    c.drawText(text_obj)
    c.save()

    # 2. DOCX: sample_project_charter.docx
    docx_path = SAMPLES_DIR / "sample_project_charter.docx"
    doc = DocxDocument()
    doc.add_heading("Project Charter: AI Intelligence Platform", level=1)
    doc.add_paragraph(
        "This document defines the high-level charter, scope boundaries, and operational "
        "assumptions for the AI Project Intelligence and Risk Advisor system."
    )
    doc.add_heading("Scope Boundaries", level=2)
    doc.add_paragraph(
        "Milestone 1 focuses strictly on data ingestion (PDF, DOCX, CSV, TXT) and core "
        "RAG pipeline components including chunking, embedding generation, and vector database indexing."
    )
    table = doc.add_table(rows=2, cols=3)
    headers = ["Module", "Responsibility", "Format Support"]
    row_vals = ["Ingestion Engine", "Extract clean text & metadata", "PDF, DOCX, CSV, TXT"]
    for col_idx, val in enumerate(headers):
        table.rows[0].cells[col_idx].text = val
    for col_idx, val in enumerate(row_vals):
        table.rows[1].cells[col_idx].text = val
    doc.save(str(docx_path))

    # 3. TXT: sample_project_overview.txt
    txt_path = SAMPLES_DIR / "sample_project_overview.txt"
    txt_content = (
        "Project Intelligence & Risk Advisor - Project Overview\n"
        "====================================================\n\n"
        "The AI Project Intelligence & Risk Advisor is designed to assist software delivery\n"
        "teams by analyzing historical sprint data, project documentation, and risk registers.\n"
        "Key objectives include:\n"
        "1. Real-time extraction of project documentation across diverse formats.\n"
        "2. Retrieval-Augmented Generation (RAG) to provide grounded context for analysis.\n"
        "3. Proactive risk identification before project deadlines are jeopardized.\n"
    )
    txt_path.write_text(txt_content, encoding="utf-8")

    # 4. CSV: sample_risk_register.csv
    csv_path = SAMPLES_DIR / "sample_risk_register.csv"
    rows = [
        ["Risk_ID", "Category", "Description", "Severity", "Mitigation_Plan"],
        [
            "RSK-001",
            "Technical",
            "Third-party API latency exceeds SLA threshold during peak loads.",
            "High",
            "Implement in-memory caching and circuit breaker patterns.",
        ],
        [
            "RSK-002",
            "Resource",
            "Key ML engineer availability constrained during model fine-tuning.",
            "Medium",
            "Cross-train secondary engineer and adjust sprint allocations.",
        ],
        [
            "RSK-003",
            "Schedule",
            "Dependencies on client cloud infrastructure provisioning delayed.",
            "High",
            "Escalate to project sponsor and pre-configure local staging mocks.",
        ],
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"Generated 4 sample documents in {SAMPLES_DIR}")


if __name__ == "__main__":
    generate_samples()
