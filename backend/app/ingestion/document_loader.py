"""Document Ingestion Module.

Supports extracting text and metadata from four official document formats:
1. PDF (.pdf) - via pypdf
2. DOCX (.docx) - via python-docx
3. CSV (.csv) - via pandas
4. Plain Text (.txt) - via standard Python I/O
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Union
import os

import pandas as pd
from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass
class Document:
    """Represents an ingested document with extracted text content and metadata."""

    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate document properties."""
        if not isinstance(self.text, str):
            raise TypeError("Document text must be a string.")
        if not isinstance(self.metadata, dict):
            raise TypeError("Document metadata must be a dictionary.")


class DocumentLoader:
    """Modular document loader supporting PDF, DOCX, CSV, and TXT files."""

    SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt"}

    @classmethod
    def load_pdf(cls, file_path: Union[str, Path]) -> Document:
        """Extract text from a PDF document using pypdf.

        Args:
            file_path: Path to the PDF file.

        Returns:
            Document instance with extracted text and source metadata.
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        reader = PdfReader(str(path))
        extracted_pages: List[str] = []

        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                extracted_pages.append(f"[Page {page_idx}]\n{page_text.strip()}")

        full_text = "\n\n".join(extracted_pages)
        metadata = {
            "source": str(path),
            "filename": path.name,
            "file_type": "pdf",
            "page_count": len(reader.pages),
            "char_count": len(full_text),
        }
        return Document(text=full_text, metadata=metadata)

    @classmethod
    def load_docx(cls, file_path: Union[str, Path]) -> Document:
        """Extract text from a Word document (.docx) using python-docx.

        Extracts text from paragraphs as well as table cells to ensure complete coverage.

        Args:
            file_path: Path to the DOCX file.

        Returns:
            Document instance with extracted text and source metadata.
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"DOCX file not found: {path}")

        doc = DocxDocument(str(path))
        text_parts: List[str] = []

        # Extract paragraphs
        for para in doc.paragraphs:
            stripped = para.text.strip()
            if stripped:
                text_parts.append(stripped)

        # Extract text from tables if any
        for table in doc.tables:
            for row in table.rows:
                row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_cells:
                    text_parts.append(" | ".join(row_cells))

        full_text = "\n\n".join(text_parts)
        metadata = {
            "source": str(path),
            "filename": path.name,
            "file_type": "docx",
            "paragraph_count": len(doc.paragraphs),
            "table_count": len(doc.tables),
            "char_count": len(full_text),
        }
        return Document(text=full_text, metadata=metadata)

    @classmethod
    def load_csv(cls, file_path: Union[str, Path]) -> Document:
        """Extract structured tabular text from a CSV file using pandas.

        Converts each row into key-value descriptive text to make tabular data
        semantically meaningful for downstream RAG chunking and embedding.

        Args:
            file_path: Path to the CSV file.

        Returns:
            Document instance with structured textual representation and metadata.
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CSV file not found: {path}")

        df = pd.read_csv(str(path))
        rows_text: List[str] = []

        for index, row in df.iterrows():
            row_items = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
            if row_items:
                rows_text.append(f"Row {index + 1}: " + ", ".join(row_items))

        full_text = "\n".join(rows_text)
        metadata = {
            "source": str(path),
            "filename": path.name,
            "file_type": "csv",
            "row_count": len(df),
            "column_count": len(df.columns),
            "columns": list(df.columns),
            "char_count": len(full_text),
        }
        return Document(text=full_text, metadata=metadata)

    @classmethod
    def load_txt(cls, file_path: Union[str, Path]) -> Document:
        """Extract text from a plain text file (.txt).

        Handles UTF-8 with fallback to Latin-1 encoding.

        Args:
            file_path: Path to the TXT file.

        Returns:
            Document instance with extracted text and source metadata.
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"TXT file not found: {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                full_text = f.read()
        except UnicodeDecodeError:
            with open(path, "r", encoding="latin-1") as f:
                full_text = f.read()

        line_count = len(full_text.splitlines())
        metadata = {
            "source": str(path),
            "filename": path.name,
            "file_type": "txt",
            "line_count": line_count,
            "char_count": len(full_text),
        }
        return Document(text=full_text.strip(), metadata=metadata)

    @classmethod
    def load_document(cls, file_path: Union[str, Path]) -> Document:
        """Automatically dispatch and load a document based on its file extension.

        Args:
            file_path: Path to the document.

        Returns:
            Document instance.

        Raises:
            ValueError: If the file extension is not supported.
            FileNotFoundError: If the target file does not exist.
        """
        path = Path(file_path).resolve()
        extension = path.suffix.lower()

        if extension == ".pdf":
            return cls.load_pdf(path)
        elif extension == ".docx":
            return cls.load_docx(path)
        elif extension == ".csv":
            return cls.load_csv(path)
        elif extension == ".txt":
            return cls.load_txt(path)
        else:
            raise ValueError(
                f"Unsupported file format '{extension}'. Supported formats: {sorted(cls.SUPPORTED_EXTENSIONS)}"
            )

    @classmethod
    def load_directory(cls, directory_path: Union[str, Path]) -> List[Document]:
        """Scan a directory and ingest all supported document files (.pdf, .docx, .csv, .txt).

        Args:
            directory_path: Directory path to scan.

        Returns:
            List of ingested Document instances.
        """
        dir_path = Path(directory_path).resolve()
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Directory not found: {dir_path}")

        documents: List[Document] = []
        for root, _, files in os.walk(dir_path):
            for file in sorted(files):
                file_path = Path(root) / file
                if file_path.suffix.lower() in cls.SUPPORTED_EXTENSIONS:
                    try:
                        doc = cls.load_document(file_path)
                        documents.append(doc)
                    except Exception as err:
                        print(f"Error loading {file_path.name}: {err}")

        return documents
