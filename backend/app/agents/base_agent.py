"""Base class for all Project Intelligence & Risk Advisor agents.

Provides standardized retrieval gathering, context construction with citation tracking,
and structured JSON communication through the LLMClient.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.core.llm_client import LLMClient
from app.rag.retriever import RetrievedChunk, Retriever, build_context


class BaseAgent(ABC):
    """Abstract base class for all AI Project Intelligence agents."""

    def __init__(
        self,
        retriever: Retriever,
        llm_client: LLMClient,
        agent_name: str = "BaseAgent",
    ) -> None:
        """Initialize the agent with a Retriever and LLMClient.

        Args:
            retriever: Retriever connected to the project knowledge base.
            llm_client: Provider-independent LLM client.
            agent_name: Descriptive name of the agent.
        """
        self.retriever = retriever
        self.llm_client = llm_client
        self.agent_name = agent_name

    def gather_context(
        self,
        queries: Sequence[str],
        project_id: Optional[str] = None,
        file_types: Optional[Sequence[str]] = None,
        n_per_query: int = 4,
        max_total: int = 10,
        max_chars: int = 8000,
    ) -> Tuple[str, Dict[str, RetrievedChunk]]:
        """Retrieve relevant document chunks and format them into a cited context block.

        Args:
            queries: Multiple topic queries to search from different angles.
            project_id: Project identifier to isolate retrieval.
            file_types: Optional file format filter (e.g. ["docx", "txt"]).
            n_per_query: Number of chunks to fetch per query.
            max_total: Maximum number of deduplicated chunks to include.
            max_chars: Character limit for the combined context.

        Returns:
            Tuple of (formatted_context_str, source_lookup_dict).
        """
        chunks = self.retriever.retrieve_many(
            queries=queries,
            n_per_query=n_per_query,
            project_id=project_id,
            file_types=file_types,
            max_total=max_total,
        )
        return build_context(chunks, max_chars=max_chars)

    @abstractmethod
    def run(self, project_id: Optional[str] = None) -> Any:
        """Execute the agent's intelligence analysis for the specified project.

        Args:
            project_id: The target project ID.

        Returns:
            Structured analysis result model or dictionary.
        """
        pass
