"""Integrated RAG Pipeline Module.

Connects the Document Ingestion Module and the three RAG components:
Document Ingestion -> Text Extraction -> Chunking -> Embedding Generation -> Vector Store Indexing.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from app.core.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHROMA_PATH,
    DEFAULT_PROJECT_ID,
    EMBEDDING_MODEL,
)
from app.ingestion.document_loader import Document, DocumentLoader
from app.rag.chunker import DocumentChunker, TextChunk
from app.rag.embedder import EmbeddingGenerator
from app.rag.vector_store import VectorStore


class RAGPipeline:
    """Orchestrates the complete Milestone 1 & 2 RAG workflow."""

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        embedding_model: str = EMBEDDING_MODEL,
        collection_name: str = "project_intelligence",
        persist_directory: Optional[Union[str, Path]] = CHROMA_PATH,
        in_memory: bool = False,
    ) -> None:
        """Initialize the integrated pipeline components.

        Args:
            chunk_size: Maximum character length per chunk.
            chunk_overlap: Overlapping characters between adjacent chunks.
            embedding_model: Sentence-Transformers embedding model name.
            collection_name: Target ChromaDB collection name.
            persist_directory: Local disk storage path for ChromaDB.
            in_memory: If True, uses in-memory vector storage.
        """
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = EmbeddingGenerator(model_name=embedding_model)
        self.vector_store = VectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory,
            in_memory=in_memory,
        )

    def process_file(
        self,
        file_path: Union[str, Path],
        project_id: str = DEFAULT_PROJECT_ID,
        extra_metadata: Optional[Dict[str, Any]] = None,
        verify_indexing: bool = True,
    ) -> Dict[str, Any]:
        """Execute the end-to-end workflow on a single document file.

        Workflow:
        1. Text Extraction (DocumentLoader)
        2. Chunking (DocumentChunker)
        3. Embedding Generation (EmbeddingGenerator)
        4. Vector Store Indexing (VectorStore)
        5. Verification of stored chunks and retrieval (when verify_indexing=True)

        Args:
            file_path: Path to the target PDF, DOCX, CSV, or TXT file.
            project_id: Project this document belongs to (keeps projects separate).
            extra_metadata: Optional extra metadata (e.g., doc_id, display filename).
            verify_indexing: Confirm chunks are stored and retrievable in ChromaDB.

        Returns:
            Dictionary containing processing summary and chunk metrics.
        """
        path = Path(file_path).resolve()

        # Step 1: Text Extraction
        document = DocumentLoader.load_document(path)
        if not document.text.strip():
            raise ValueError(f"No extractable text found in '{path.name}'.")
        document.metadata["project_id"] = project_id
        if extra_metadata:
            document.metadata.update(extra_metadata)

        # Step 2: Document Chunking
        chunks = self.chunker.chunk_document(document)
        if not chunks:
            raise ValueError(f"Document '{path.name}' produced 0 text chunks.")

        # Step 3: Embedding Generation
        embeddings = self.embedder.embed_chunks(chunks)

        # Step 4: Vector Store Indexing
        self.vector_store.add_chunks(chunks=chunks, embeddings=embeddings)

        # Step 5: Verify indexing & retrieval in ChromaDB before caller removes temp file
        verified = True
        if verify_indexing:
            verified = self.verify_document_indexed(
                chunks=chunks,
                sample_embedding=embeddings[0],
                project_id=project_id,
                doc_id=document.metadata.get("doc_id"),
            )
            if not verified:
                raise RuntimeError(
                    f"ChromaDB verification failed for '{document.metadata.get('filename', path.name)}'."
                )

        return {
            "file": document.metadata.get("filename", path.name),
            "project_id": project_id,
            "format": document.metadata.get("file_type"),
            "extracted_chars": len(document.text),
            "chunks_count": len(chunks),
            "verified": verified,
            "total_indexed_now": self.vector_store.count(),
        }

    def verify_document_indexed(
        self,
        chunks: List[TextChunk],
        sample_embedding: List[float],
        project_id: str,
        doc_id: Optional[str] = None,
    ) -> bool:
        """Verify that every chunk exists in ChromaDB and retrieval returns a grounded match."""
        if not chunks:
            return False

        # 1. Confirm all chunk IDs are persisted
        for chunk in chunks:
            if self.vector_store.get_by_id(chunk.chunk_id) is None:
                return False

        # 2. Confirm metadata-scoped retrieval works for this project/document
        where: Dict[str, Any] = {"project_id": project_id}
        if doc_id:
            where = {"$and": [{"project_id": project_id}, {"doc_id": doc_id}]}
        hits = self.vector_store.query_by_embedding(
            query_embedding=sample_embedding,
            n_results=1,
            where=where,
        )
        return len(hits) > 0

    def process_directory(
        self, directory_path: Union[str, Path], project_id: str = DEFAULT_PROJECT_ID
    ) -> Dict[str, Any]:
        """Execute the end-to-end workflow on all supported documents in a directory.

        Workflow:
        1. Batch Text Extraction across all supported files (.pdf, .docx, .csv, .txt)
        2. Document Chunking across all documents
        3. Consistent Embedding Generation across all chunks
        4. Vector Store Indexing into ChromaDB

        Args:
            directory_path: Directory containing project documentation.
            project_id: Project these documents belong to.

        Returns:
            Dictionary containing batch processing summary.
        """
        dir_path = Path(directory_path).resolve()

        # Step 1: Ingestion / Extraction
        documents = DocumentLoader.load_directory(dir_path)
        if not documents:
            return {
                "directory": str(dir_path),
                "project_id": project_id,
                "documents_loaded": 0,
                "chunks_indexed": 0,
                "total_indexed": self.vector_store.count(),
            }

        for doc in documents:
            doc.metadata["project_id"] = project_id

        # Step 2: Chunking
        chunks = self.chunker.chunk_documents(documents)

        # Step 3: Embedding Generation
        embeddings = self.embedder.embed_chunks(chunks)

        # Step 4: Vector Store Indexing
        self.vector_store.add_chunks(chunks=chunks, embeddings=embeddings)

        # Summary breakdown by file
        files_breakdown: Dict[str, Dict[str, Any]] = {}
        for doc in documents:
            fn = doc.metadata.get("filename", "unknown")
            files_breakdown[fn] = {
                "file_type": doc.metadata.get("file_type"),
                "char_count": doc.metadata.get("char_count"),
            }

        return {
            "directory": str(dir_path),
            "project_id": project_id,
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "total_indexed_in_db": self.vector_store.count(),
            "files": files_breakdown,
        }

    def search(
        self,
        query: str,
        n_results: int = 3,
        where: Optional[Dict[str, Any]] = None,
        project_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve most relevant chunks for a natural language query.

        Encodes query with the same embedding model and performs nearest-neighbor search.

        Args:
            query: User search query string.
            n_results: Number of top results to return.
            where: Optional metadata filter dict.
            project_id: Optional. Only search chunks of this project.

        Returns:
            List of result dicts with chunk_id, text, metadata, distance, and similarity score.
        """
        if not query.strip():
            return []

        if project_id:
            project_filter = {"project_id": project_id}
            where = {"$and": [project_filter, where]} if where else project_filter

        # Generate query embedding using the same model consistently
        query_embedding = self.embedder.embed_text(query)

        # Retrieve nearest neighbor chunks from vector store
        return self.vector_store.query_by_embedding(
            query_embedding=query_embedding,
            n_results=n_results,
            where=where,
        )

    def get_project_chunk_count(self, project_id: str) -> int:
        """Return total ChromaDB chunks indexed for a specific project."""
        return self.vector_store.count_by_where({"project_id": project_id})

    def delete_document_vectors(
        self,
        project_id: str,
        doc_id: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> int:
        """Delete ChromaDB vectors belonging to a specific document in a project."""
        if doc_id:
            deleted = self.vector_store.delete_by_where(
                {"$and": [{"project_id": project_id}, {"doc_id": doc_id}]}
            )
            if deleted > 0:
                return deleted
        if filename:
            return self.vector_store.delete_by_where(
                {"$and": [{"project_id": project_id}, {"filename": filename}]}
            )
        return 0

    def delete_project_vectors(self, project_id: str) -> int:
        """Delete all ChromaDB vectors belonging to a project."""
        return self.vector_store.delete_by_where({"project_id": project_id})

    def get_stats(self) -> Dict[str, Any]:
        """Return operational statistics of the RAG pipeline."""
        return {
            "collection_name": self.vector_store.collection_name,
            "persist_directory": self.vector_store.persist_directory,
            "total_indexed_chunks": self.vector_store.count(),
            "embedding_model": self.embedder.model_name,
            "embedding_dimension": self.embedder.dimension,
            "chunk_size": self.chunker.chunk_size,
            "chunk_overlap": self.chunker.chunk_overlap,
        }
