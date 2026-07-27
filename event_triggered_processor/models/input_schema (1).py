"""
Input schema validation models.

Validates the incoming request structure from the API.
Based on the provided input schema with French field names.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, field_validator

class BrazilOcr(BaseModel):
    """Brazil-specific OCR configuration."""
    Brazil_ocr: str


class AttributeItem(BaseModel):
    """Document attribute (e.g., file-format, file-categorization)."""
    key: str
    value: str


class DocumentItem(BaseModel):
    """
     Document to be processed  (supports OLD and NEW formats).

    NEW FORMAT Example:
        {
            "documentId": "doc1",
            "documentName": "contract.pdf",
            "documentType": "application/pdf",
            "documentCategory": "contract",
            "documentLanguage": "en",
            "documentContext": "Extract employment contract details",
            "documentCategoryToValidate": "payslip"
        }
    
    OLD FORMAT Example:
        {
            "documentId": "doc1",
            "documentName": "document1.pdf",
            "documentType": "application/pdf",
            "documentURL": "https://s3.../contract.pdf",
            "associatedAttributesList": [
                {"key": "file-format", "value": "pdf"},
                {"key": "file-categorization", "value": "contract"}
            ]
        }
    """
    documentId: str = Field(..., description="Unique document identifier")
    documentName: Optional[str] = Field(None, description="Original document name")
    documentType: Optional[str] = Field(None, description="Document MIME type (e.g., 'application/pdf')")
    documentCategory: Optional[str] = Field(None, description="Document category (e.g., 'contract')")
    documentLanguage: Optional[str] = Field(None, description="Document language (e.g., 'en')")
    documentContext: Optional[str] = Field(None, description="Document context (e.g., 'Extract employment contract details')")
    documentURL: str = Field(..., description="S3 URL or file path")
    documentCategoryToValidate: Optional[str] = Field(None, description="Document category to validate (e.g., 'payslip')")
    associatedAttributesList: List[AttributeItem] = Field(
        default_factory=list,
        description="Document metadata attributes"
    )
    fieldList: Optional[List[Dict[str,Any]]] = Field(default_factory=list, description="Optional fieldList at document level")
    gridList: Optional[List[Dict[str,Any]]] = Field(default_factory=list, description="Optional gridList at document level")
    
    def get_attribute(self, key: str) -> Optional[str]:
        """Get attribute value by key."""
        if not self.associatedAttributesList:
            return None
        for attr in self.associatedAttributesList:
            if attr.key == key:
                return attr.value
        return None
    
    @property
    def file_format(self) -> Optional[str]:
        """Get file format (e.g., 'pdf', 'docx')."""
        return self.get_attribute("file-format")
    
    @property
    def file_category(self) -> Optional[str]:
        """Get file categorization - prioritizes NEW format over OLD."""
        # Priority 1: NEW format (documentCategory)
        if self.documentCategory:
            return self.documentCategory
        
        # Priority 2: OLD format (associatedAttributesList)
        return self.get_attribute("file-categorization")


class  FieldDefinition(BaseModel):
    """
   NEW FORMAT Example:
        {
            "fieldKey": "Raison_Sociale",
            "fieldName": "Raison Sociale",
            "fieldType": "string",
            "fieldContext": "Company legal name from contract header"
        }
    
    OLD FORMAT Example:
        {
            "fieldKey": "Raison Sociale",
            "fieldName": "Raison Sociale",
            "fieldType": "string",
            "fieldHelpText": "",
            "additionalPrompt": "",
            "additionalContext": "",
            "fieldContextList": []
        }
    """
    fieldKey: str = Field(..., description="Unique field identifier (used as key in output)")
    fieldName: str = Field(..., description="Display name of the field")
    fieldType: str = Field(
        default="string",
        description="Data type: 'string', 'number', 'date', 'boolean'"
    )
    fieldContext: Optional[str] = Field(
        default="",
        description="NEW: Consolidated context/instructions for field extraction (prioritized over old fields)"
    )
    fieldHelpText: Optional[str] = Field(
        default="",
        description="Help text for field extraction"
    )
    additionalPrompt: Optional[str] = Field(
        default="",
        description="Additional instructions for LLM"
    )
    additionalContext: Optional[str] = Field(
        default="",
        description="Additional context for field extraction"
    )
    fieldContextList: Optional[List[Dict[str, Any]]] = Field(
        default_factory=list,
        description="Additional context items"
    )
    
    @field_validator('fieldType')
    @classmethod
    def validate_field_type(cls, v):
        """Validate field type is supported."""
        allowed_types = ['string', 'number', 'date', 'boolean', 'array', 'object','decimal']
        if v not in allowed_types:
            # Default to string if unknown type
            return 'string'
        return v
    
    def get_context(self) -> str:
        """Get field context - prioritizes NEW format over OLD."""
        # Priority 1: NEW format (fieldContext)
        if self.fieldContext:
            return self.fieldContext

         # Priority 2: OLD format - merge available context
        context_parts = []
        if self.additionalContext:
            context_parts.append(self.additionalContext)
        if self.fieldHelpText:
            context_parts.append(self.fieldHelpText)
        if self.additionalPrompt:
            context_parts.append(self.additionalPrompt)
        
        return " | ".join(context_parts) if context_parts else ""


class GridFieldDefinition(BaseModel):
    """Field definition within a grid/table."""
    fieldKey: str
    fieldName: str
    fieldType: str
    # NEW FORMAT field (prioritized)
    fieldContext: Optional[str] = Field(default="", description="NEW: Field context/instructions")
    
    # OLD FORMAT fields (backward compatibility)
    fieldHelpText: Optional[str] = Field(default="", description="OLD: Help text")
    additionalPrompt: Optional[str] = Field(default="", description="OLD: Additional prompt")
    additionalContext: Optional[str] = Field(default="", description="OLD: Additional context")

    def get_context(self) -> str:
        """Get field context - prioritizes NEW format over OLD."""
        # Priority 1: NEW format (fieldContext)
        if self.fieldContext:
            return self.fieldContext

        # Priority 2: OLD format - merge available context
        context_parts = []
        if self.additionalContext:
            context_parts.append(self.additionalContext)
        if self.fieldHelpText:
            context_parts.append(self.fieldHelpText)
        if self.additionalPrompt:
            context_parts.append(self.additionalPrompt)

        return " | ".join(context_parts) if context_parts else ""


class GridDefinition(BaseModel):
    """Grid/table structure definition."""
    gridKey: str
    gridName: str
    fieldList: Optional[List[GridFieldDefinition]] = Field(default_factory=list)
     # NEW FORMAT field (prioritized)
    gridContext: Optional[str] = Field(default="", description="NEW: Grid-level context/instructions")
    
    # OLD FORMAT field (backward compatibility)
    gridContextList: Optional[List[Dict[str, Any]]] = Field(
        default_factory=list,
        description="OLD: Grid context list (use gridContext instead)"
    )
    
    def get_context(self) -> str:
        """Get grid context - prioritizes NEW format over OLD."""
        if self.gridContext:
            return self.gridContext
        return ""
  
# NEW FORMAT: IntentItem
class IntentItem(BaseModel):
    """Intent-based classification item (NEW format)."""
    category: Optional[str] = Field(default=None, description="Document category/type")
    categoryDescription: Optional[str] = Field(default=None, description="Optional category context for LLM classification")
    documentIntent: Optional[List[str]] = Field(default_factory=list, description="Intent keywords for classification")
    intentsMatchType: Optional[str] = Field(default="OR", description="Match logic: 'AND' or 'OR'")

    @field_validator('intentsMatchType')
    @classmethod
    def validate_intents_match_type(cls, v):
        if v not in ['AND', 'OR']:
            return "OR"
        return v
    
    @field_validator('documentIntent')
    @classmethod
    def validate_document_intent(cls, v):
        if not v:
            return []
        return v

    
    @field_validator('category')
    @classmethod
    def validate_document_category(cls, v):
        if v:
            return v.strip()
        return None

    @field_validator('categoryDescription')
    @classmethod
    def validate_category_description(cls, v):
        if v is None:
            return ""
        cleaned = v.strip()
        return cleaned if cleaned else ""

# OLD FORMAT: KeywordItem (backward compatibility)

# class KeywordItem(BaseModel):
#     docType: Optional[str] = Field(default=None, description="Type of document")
#     keywords: Optional[List[str]] = Field(default_factory=list, description="Optional Keywords")
#     matchType: Optional[str] = Field(default="OR", description="Matching logic - default 'OR'")

#     @field_validator('matchType')
#     @classmethod
#     def validate_match_type(cls, v):
#         if v not in ['AND', 'OR']:
#             return "OR"
#         return v
    
#     @field_validator('keywords')
#     @classmethod
#     def validate_keywords(cls, v):
#         if not v:
#             return []
        
#         for keyword in v:
#             if not keyword.strip():
#                 raise ValueError("Keywords cannot be empty strings")
#             if len(keyword.strip()) < 2:
#                 raise ValueError("Keywords must be at least 2 characters long")
#         return v
    
#     @field_validator('docType')
#     @classmethod
#     def validate_docType(cls,v):
#         if v:
#             return v.strip()
#         return None
class ProcessingRequest(BaseModel):
    """
    Main request schema for document processing.
    
    This validates the entire input JSON structure.
    
     NEW FORMAT Example:
        {
            "bu": "Italy",
            "version": "6",
            "fieldListLanguageCode": "it",
            "documentsList": [...],
            "fieldList": [...],
            "intents": [{"documentCategory": "contract", "documentIntent": [], "intentsMatchType": "OR"}]
        }

    OLD FORMAT Example:
        {
            "messageTypeVersion": "1.0",
            "requestIdentifier": "custom-request-id",
            "languageCode": "fr",
            "documentsList": [...],
            "fieldList": [...],
            "keywords_list": ["contract", "agreement", "signature"]
        }
    """    
     # ========== NEW MANDATORY FIELDS ==========
    bu: str = Field(..., description="Business Unit (e.g., 'Italy', 'France') - MANDATORY")
    version: str = Field(..., description="Workflow version for routing - MANDATORY")
      # ========== NEW OPTIONAL FIELDS ==========
    fieldListLanguageCode: Optional[str] = Field(
        default=None,
        description="Language code for field extraction prompts"
    )
    outputFormat: Optional[str] = Field(
        default="json",
        description="Output format: 'json' (default), 'excel', or 'csv'"
    )
    intents: Optional[List[IntentItem]] = Field(
        default_factory=list,
        description="NEW FORMAT: Intent-based classification list"
    )
    # ========== OLD FIELDS (NOW OPTIONAL FOR BACKWARD COMPATIBILITY) ==========

    messageTypeVersion: Optional[str] = Field(
        default="1.0",
        description="Message schema version (OPTIONAL)"
    )
    requestIdentifier: Optional[str] = Field(
        default="",
        description="Optional request identifier from client (empty if not provided)"
    )
    languageCode: Optional[str] = Field(
        default="en",
        description="Language code (e.g., 'en', 'fr', 'de')"
    )
    documentsList: List[DocumentItem] = Field(
        ...,
        min_length=1,
        description="List of documents to process"
    )
    fieldList: Optional[List[FieldDefinition]] = Field(
        default_factory=list, 
        description="List of fields to extract"
    )
    gridList: Optional[List[GridDefinition]] = Field(
        default_factory=list,
        description="List of grid/table structures to extract"
    )
    # keywords_list: Optional[List[KeywordItem]] = Field(
    #     default_factory=list,
    #     description="Optional list of document types with associated keywords and match criteria"
    #     )
    
    # ✅ NEW FIELD 1: Document Context for Generic Extraction
    documentContext: Optional[str] = Field(
        default="analyze properly",
        description=(
            "Natural language instructions for generic extraction. "
            "Tells the LLM/Vision model what information to extract. "
            "Required for 'default' (text) and 'default_image' (image) workflows. "
            "Example: 'Extract invoice number, date, total amount, and vendor name from this document.'"
        )
    )
    
    client_prompt: Optional[str] = Field(
        default=None,
        description="Optional client prompt for generic extraction flow. If present, triggers generic node flow."
    )
    
    @field_validator('version')
    @classmethod
    def validate_version(cls, v):
        """Validate version is provided"""
        if not v:
            raise ValueError("version is mandatory")
        
        if not isinstance(v, str):
            raise ValueError("version must be a string")
        normalized = v.strip().lower()
        allowed_non_numeric = {"2e"}
        if not (normalized.isdigit() or normalized in allowed_non_numeric):
            raise ValueError("version must be a numeric string (e.g., '1', '2', '3') or a supported version like '2e'")

        return normalized
    
    @field_validator('bu')
    @classmethod
    def validate_bu(cls, v):
        """Validate BU is provided"""
        if not v or not v.strip():
            raise ValueError("bu (Business Unit) is mandatory and cannot be empty")
        return v.strip()
    
    @field_validator('intents')
    @classmethod
    def validate_intents(cls, v):
        """Validate intents list"""
        if v is None:
            return []
        return v
    
    @field_validator('outputFormat')
    @classmethod
    def validate_output_format(cls, v):
        """Validate outputFormat is supported"""
        if v is None:
            return "json"  # Default
        
        allowed_formats = ['json', 'excel', 'csv']
        v_lower = v.lower().strip()
        
        if v_lower not in allowed_formats:
            raise ValueError(f"Invalid outputFormat '{v}'. Allowed formats: {', '.join(allowed_formats)}")
        
        return v_lower
    
    # @field_validator('languageCode')
    # def validate_language_code(cls, v):
    #     """Validate language code."""
    #     supported_languages = ['en', 'fr', 'de', 'es', 'it', 'pt', 'nl']
    #     if v not in supported_languages:
    #         # Default to English if unsupported
    #         return 'en'
    #     return v.lower()
    
    # @field_validator('keywords_list')
    # @classmethod
    # def validate_keywords_list(cls, v):
    #     if v is None:
    #         return []
    #     # If v is a list of dicts, just return as is (or validate structure if needed)
    #     return v
    
    class Config:
        """Pydantic config."""
        json_schema_extra = {
            "example_new_format": {
                "bu": "Italy",
                "version": "6",
                "fieldListLanguageCode": "it",
                "documentsList": [
                    {
                        "documentId": "Contract_DGE_MM_T1",
                        "documentName": "Contract_DGE_MM_T1.pdf",
                        "documentType": "application/pdf",
                        "documentCategory": "contract",
                        "documentLanguage": "it",
                        "documentContext": "Extract employment contract details"
                    }
                ],
                "fieldList": [
                    {
                        "fieldKey": "Raison_Sociale",
                        "fieldName": "Raison Sociale",
                        "fieldType": "string",
                        "fieldContext": "Company legal name from header"
                    },
                    {
                        "fieldKey": "Code_Postal",
                        "fieldName": "Code Postal",
                        "fieldType": "string",
                        "fieldContext": "Postal code"
                    }
                ],
                "gridList": [
                    {
                        "gridKey": "fee_table",
                        "gridName": "Fee details",
                        "gridContext": "Table showing pricing breakdown",
                        "fieldList": [
                            {
                                "fieldKey": "price-type",
                                "fieldName": "Price Type",
                                "fieldType": "string",
                                "fieldContext": "Type of fee"
                            },
                            {
                                "fieldKey": "price",
                                "fieldName": "Price",
                                "fieldType": "decimal",
                                "fieldContext": "Amount in EUR"
                            }
                        ]
                    }
                ],
                "intents": [
                    {
                        "documentCategory": "Comunicazione Obbligatoria",
                        "documentIntent": ["mandatory", "communication"],
                        "intentMatchType": "OR"
                    }
                ]
            },
            
            "example_old_format": {
                "messageTypeVersion": "1.0",
                "languageCode": "fr",
                "documentsList": [
                    {
                        "documentId": "doc1",
                        "documentURL": "https://bucket.s3.amazonaws.com/contract.pdf",
                        "associatedAttributesList": [
                            {"key": "file-format", "value": "pdf"},
                            {"key": "file-categorization", "value": "contract"}
                        ]
                    }
                ],
                "fieldList": [
                    {
                        "fieldKey": "Raison Sociale",
                        "fieldName": "Raison Sociale",
                        "fieldType": "string",
                        "fieldHelpText": "Company name",
                        "additionalPrompt": "",
                        "additionalContext": ""
                    },
                    {
                        "fieldKey": "Code Postal",
                        "fieldName": "Code Postal",
                        "fieldType": "string"
                    }
                ],
                "gridList": [
                    {
                        "gridKey": "concepto_table",
                        "gridName": "concepto_table",
                        "fieldList": [{
                            "fieldKey": "concepto",
                            "fieldName": "concepto",
                            "fieldType": "string",
                            "fieldHelpText": "",
                            "additionalPrompt": "",
                            "additionalContext": ""
                        }]  
                    }
                ],
                "keywords_list": [{ 
                        "docType":"aadhaar", 
                        "keywords":["a_key_1", "a_key_2"], 
                        "matchType":"AND" 
                    }
                ]
            }
        }
