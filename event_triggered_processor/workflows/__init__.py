"""
LangGraph-based document processing workflow.

This package provides a state machine orchestration for document processing:
- State model (ProcessingState)
- Node functions (extract_text, redact_pii, extract_fields, unmask_values, format_response)
- Graph definition (StateGraph with compiled workflow)
"""

from workflows.graph import get_processing_graph, create_processing_graph
from workflows.state import ProcessingState

__all__ = [
    "get_processing_graph",
    "create_processing_graph",
    "ProcessingState",
]
