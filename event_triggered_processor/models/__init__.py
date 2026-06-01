"""
Data models for document processing.

This module contains all Pydantic models for:
- Input validation (request schema)
- Output formatting (response schema)
- Redaction tokens (PII handling)
"""

from models.input_schema import (
    ProcessingRequest,
    DocumentItem,
    FieldDefinition,
    AttributeItem
)

from models.output_schema import (
    ProcessingResponse,
    ExtractedField,
    ProcessingMetadata,
    ProcessingStatus,
    ExtractionResponse,
    FieldValueItem,
    FieldValue
)

from models.redaction_models import (
    RedactionToken,
    RedactionResult,
    PIICategory
)

__all__ = [
    # Input models
    "ProcessingRequest",
    "DocumentItem",
    "FieldDefinition",
    "AttributeItem",
    
    # Output models
    "ProcessingResponse",
    "ExtractedField",
    "ProcessingMetadata",
    "ProcessingStatus",
    "ExtractionResponse",
    "FieldValueItem",
    "FieldValue",
    
    # Redaction models
    "RedactionToken",
    "RedactionResult",
    "PIICategory",
]
