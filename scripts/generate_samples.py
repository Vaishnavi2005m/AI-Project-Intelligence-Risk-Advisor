"""Generate sample documents for all 4 supported formats: PDF, DOCX, CSV, TXT."""

import sys
from pathlib import Path

# Ensure backend folder is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from docx import Document as DocxDocument
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def create_sample_files(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Plain Text (TXT)
    txt_path = target_dir / "sample_project_overview.txt"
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
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt_content)
    print(f"Created TXT: {txt_path.name}")

    # 2. Tabular Data (CSV)
    csv_path = target_dir / "sample_risk_register.csv"
    risk_data = {
        "Risk_ID": ["RSK-001", "RSK-002", "RSK-003"],
        "Category": ["Technical", "Resource", "Schedule"],
        "Description": [
            "Third-party API latency exceeds SLA threshold during peak loads.",
            "Key ML engineer availability constrained during model fine-tuning.",
            "Dependencies on client cloud infrastructure provisioning delayed.",
        ],
        "Severity": ["High", "Medium", "High"],
        "Mitigation_Plan": [
            "Implement in-memory caching and circuit breaker patterns.",
            "Cross-train secondary engineer and adjust sprint allocations.",
            "Escalate to project sponsor and pre-configure local staging mocks.",
        ],
    }
    df = pd.DataFrame(risk_data)
    df.to_csv(csv_path, index=False)
    print(f"Created CSV: {csv_path.name}")

    # 3. Word Document (DOCX)
    docx_path = target_dir / "sample_project_charter.docx"
    doc = DocxDocument()
    doc.add_heading("Project Charter: AI Intelligence Platform", level=0)
    doc.add_paragraph(
        "This document defines the high-level charter, scope boundaries, and operational "
        "assumptions for the AI Project Intelligence and Risk Advisor system."
    )
    doc.add_heading("Scope Boundaries", level=1)
    doc.add_paragraph(
        "Milestone 1 focuses strictly on data ingestion (PDF, DOCX, CSV, TXT) and core RAG pipeline "
        "components including chunking, embedding generation, and vector database indexing."
    )
    table = doc.add_table(rows=1, cols=3)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Module"
    hdr_cells[1].text = "Responsibility"
    hdr_cells[2].text = "Format Support"
    row_cells = table.add_row().cells
    row_cells[0].text = "Ingestion Engine"
    row_cells[1].text = "Extract clean text & metadata"
    row_cells[2].text = "PDF, DOCX, CSV, TXT"
    doc.save(str(docx_path))
    print(f"Created DOCX: {docx_path.name}")

    # 4. PDF Document
    pdf_path = target_dir / "sample_architecture_brief.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, 750, "Architecture Brief: Retrieval-Augmented Generation")
    c.setFont("Helvetica", 11)
    c.drawString(72, 720, "1. Ingestion Layer: Extracts raw text and metadata across disparate formats.")
    c.drawString(72, 700, "2. Chunking Layer: Divides text into manageable overlapping semantic windows.")
    c.drawString(72, 680, "3. Embedding Layer: Encodes text chunks into dense vector representations.")
    c.drawString(72, 660, "4. Vector Store: Indexes vector embeddings with ChromaDB for nearest-neighbor search.")
    c.drawString(72, 630, "Source tracking ensures all stored chunks trace back to their origin files.")
    c.showPage()
    c.save()
    print(f"Created PDF: {pdf_path.name}")


if __name__ == "__main__":
    target = PROJECT_ROOT / "data" / "sample_documents"
    create_sample_files(target)
