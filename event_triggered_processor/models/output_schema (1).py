"""
Output schema models.

Defines the response structure returned by the document processor.
"""

from typing import Dict, Any, Optional, List
from enum import Enum
from pydantic import BaseModel, Field
from datetime import datetime


class ProcessingStatus(str, Enum):
    """Processing status enumeration."""
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    PROCESSING = "processing"


class FieldValue(BaseModel):
    """
    Single field value with metadata.
    
    Example:
        {
            "documentId": "doc1",
            "retrievedValue": "FRAIKIN FRANCE",
            "confidenceScore": "0.95",
            "pageNumber": "1",
            "sectionName": "Contract Details"
        }
    """
    documentId: str = Field(..., description="Document identifier")
    retrievedValue: str = Field(..., description="Extracted value from document")
    confidenceScore: str = Field(default="", description="Confidence score (0.00-1.00 from LLM, or empty if NA)")
    pageNumber: str = Field(default="", description="Page number where value was found (from LLM or empty)")
    sectionName: str = Field(default="", description="Section name where value was found")


class FieldValueItem(BaseModel):
    """
    Field key with list of extracted values.
    
    Supports multiple values per field from different documents or locations.
    
    Example:
        {
            "fieldKey": "Raison Sociale",
            "fieldName": "Raison Sociale",
            "fieldValues": [
                {
                    "documentId": "doc1",
                    "retrievedValue": "FRAIKIN FRANCE",
                    "confidenceScore": "",
                    "pageNumber": "1",
                    "sectionName": "Contract Details"
                }
            ]
        }
    """
    fieldKey: str = Field(..., description="Field key from input schema")
    fieldName: Optional[str] = Field("", description="Field name from input schema")
    fieldValues: List[FieldValue] = Field(..., description="List of extracted values for this field")


class GridFieldValue(BaseModel):
    """Field value within a grid row."""
    documentId: str = Field(..., description="Document identifier")
    retrievedValue: str = Field(..., description="Extracted value")
    confidenceScore: str = Field(default="", description="Confidence score (0.00-1.00 from LLM, or empty if NA)")
    pageNumber: str = Field(default="", description="Page number")
    sectionName: str = Field(default="", description="Section name")


class GridFieldValueItem(BaseModel):
    """Field with values in a grid row."""
    fieldKey: str = Field(..., description="Field key")
    fieldName: Optional[str] = Field("", description="Field name from input schema")
    fieldValues: List[GridFieldValue] = Field(..., description="Field values")


class GridRow(BaseModel):
    """Single row in a grid/table."""
    order: str = Field(..., description="Row order/index")
    documentId: str = Field(..., description="Document identifier")
    pageNumber: str = Field(default="", description="Page number")
    sectionName: str = Field(default="", description="Section name")
    confidenceScore: str = Field(default="", description="Confidence score")
    fieldValuesList: List[GridFieldValueItem] = Field(..., description="Fields in this row")


class GridValueItem(BaseModel):
    """Grid/table with rows."""
    gridKey: str = Field(..., description="Grid key")
    documentId: str = Field(..., description="Document identifier")
    pageNumber: str = Field(..., description="Page number")
    sectionName: str = Field(default="", description="Section name")
    confidenceScore: str = Field(default="", description="Confidence score")
    rowList: List[GridRow] = Field(..., description="List of rows")

class DocumentItem(BaseModel):
    """
    Single document item in welcome pack response.
    
    Example:
        {
            "documentId": "Contract DGE EPS T3",
            "documentName": "Contract DGE EPS T3.pdf",
            "value": "OUI",
            "matched_keywords": ["keyword1", "keyword2"],
            "doc_type": ["contract"],
            "matched_keywords_count": 2
        }
    """
    documentId: str = Field(..., description="Document identifier")
    documentName: str = Field(..., description="Document filename")
    value: str = Field(..., description="Matched value (e.g., 'OUI', 'NON')")
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="List of keywords that matched in the document"
    )
    doc_type: List[str] = Field(
        default_factory=list,
        description="Document type classification"
    )
    matched_keywords_count: int = Field(
        default=0,
        description="Total count of matched keywords"
    )

class ExtractionResponse(BaseModel):
    """
    Main extraction response with structured field values and optional grid values.
    
    This is the final output format stored in DynamoDB.
    
    Example:
        {
            # "messageTypeVersion": "1.0",
            # "requestIdentifier": "",
            "bu": "",
            "version": "2",
            "status": "success",
            "fieldValuesList": [
                {
                    "fieldKey": "Raison Sociale",
                    "fieldName": "Raison Sociale",
                    "fieldValues": [
                        {
                            "documentId": "doc1",
                            "retrievedValue": "FRAIKIN FRANCE",
                            "confidenceScore": "",
                            "pageNumber": "1",
                            "sectionName": "Contract Details"
                        }
                    ]
                }
            ]
        }
    """
    
    bu: str = Field(default="", description="Business Unit code")
    version: str = Field(default="", description="Workflow version  or identifier")
    messageTypeVersion: str = Field(default="1.0", description="Message type version")
    requestIdentifier: str = Field(default="", description="Request identifier (always empty)")
    status: str = Field(..., description="Processing status (success/failed)")
    fieldValuesList: Optional[List[FieldValueItem]] = Field(
        default_factory=list,
        description="List of extracted fields with values"
    )
    gridValuesList: Optional[List[GridValueItem]] = Field(
        default_factory=list,
        description="List of extracted grid/table values (payslip only)"
    )
    documentsList: List[DocumentItem] = Field(
        default_factory=list,
        description="List of processed documents with match information"
    )
    unmasked_response: Optional[Dict[str,Any]] = Field(default=None)
#op for wecome

class ExtractedField(BaseModel):
    """
    Single extracted field with metadata (legacy format).
    
    Example:
        {
            "value": "ACME Corporation",
            "confidence": 0.95,
            "source": "page 1"
        }
    """
    value: Any = Field(..., description="Extracted field value")
    confidence: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0)"
    )
    source: Optional[str] = Field(
        None,
        description="Source location in document"
    )


class ProcessingMetadata(BaseModel):
    """
    Processing metadata and statistics.
    
    Includes:
    - Processing time
    - Document info
    - Redaction statistics
    - LLM usage
    """
    documentId: str = Field(..., description="Document identifier")
    filename: str = Field(..., description="Original filename")
    processingTimeMs: float = Field(..., description="Total processing time in milliseconds")
    
    # Extraction stats
    textExtracted: bool = Field(default=True, description="Whether text extraction succeeded")
    extractedCharacters: int = Field(default=0, description="Number of characters extracted")
    
    # Redaction stats
    redactionEnabled: bool = Field(default=True, description="Whether redaction was enabled")
    entitiesRedacted: int = Field(default=0, description="Number of PII entities redacted")
    redactionCategories: List[str] = Field(
        default_factory=list,
        description="List of PII categories found"
    )
    
    # LLM stats
    llmModel: Optional[str] = Field(None, description="LLM model used")
    llmTokensUsed: Optional[int] = Field(None, description="Tokens consumed")
    
    # Timestamps
    startedAt: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat() + 'Z',
        description="Processing start time (ISO 8601)"
    )
    completedAt: Optional[str] = Field(
        None,
        description="Processing completion time (ISO 8601)"
    )


class ProcessingResponse(BaseModel):
    """
    Main response schema for document processing.
    
    Example Success Response:
        {
            "status": "success",
            "documentId": "doc1",
            "extractedFields": {
                "Raison Sociale": "ACME Corporation",
                "Code Postal": "75001",
                "Ville": "Paris",
                "Effectif CONTRAT": 150
            },
            "metadata": {
                "documentId": "doc1",
                "filename": "contract.pdf",
                "processingTimeMs": 5430.2,
                "entitiesRedacted": 12,
                "llmModel": "gpt-4"
            }
        }
    
    Example Error Response:
        {
            "status": "failed",
            "documentId": "doc1",
            "error": "Failed to extract text from PDF",
            "errorType": "EXTRACTION_ERROR"
        }
    """
    status: ProcessingStatus = Field(..., description="Processing status")
    documentId: str = Field(..., description="Document identifier")
    
    # Success fields
    extractedFields: Optional[Dict[str, Any]] = Field(
        None,
        description="Extracted field values (fieldKey -> value mapping)"
    )
    metadata: Optional[ProcessingMetadata] = Field(
        None,
        description="Processing metadata and statistics"
    )
    
    # Error fields
    error: Optional[str] = Field(
        None,
        description="Error message if processing failed"
    )
    errorType: Optional[str] = Field(
        None,
        description="Error type category (EXTRACTION_ERROR, REDACTION_ERROR, LLM_ERROR)"
    )
    errorDetails: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional error details for debugging"
    )
    
    class Config:
        """Pydantic config."""
        json_schema_extra = {
            "example": {
                "status": "success",
                "documentId": "doc1",
                "extractedFields": {
                    "Raison Sociale": "ACME Corporation",
                    "Code Postal": "75001",
                    "Ville": "Paris",
                    "Effectif CONTRAT": 150,
                    "Date signature du contrat": "2024-03-15"
                },
                "metadata": {
                    "documentId": "doc1",
                    "filename": "contract.pdf",
                    "processingTimeMs": 5430.2,
                    "textExtracted": True,
                    "extractedCharacters": 15234,
                    "redactionEnabled": True,
                    "entitiesRedacted": 12,
                    "redactionCategories": ["Email", "Phone", "Person"],
                    "llmModel": "gpt-4",
                    "llmTokensUsed": 2340,
                    "startedAt": "2024-03-15T10:30:00Z",
                    "completedAt": "2024-03-15T10:30:05Z"
                }
            }
        }


class BatchProcessingResponse(BaseModel):
    """
    Response for batch document processing.
    
    Used when processing multiple documents in a single request.
    """
    status: ProcessingStatus = Field(..., description="Overall batch status")
    totalDocuments: int = Field(..., description="Total number of documents")
    successCount: int = Field(default=0, description="Number of successfully processed documents")
    failedCount: int = Field(default=0, description="Number of failed documents")
    
    results: List[ProcessingResponse] = Field(
        default_factory=list,
        description="Individual document processing results"
    )
    
    batchMetadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Overall batch processing metadata"
    )
