"""
Request/Response Models for Presigned URL Lambda
Project: Olympus
Owner: Deepak Kumar Singh

Pydantic models for request validation and response structure.
"""

from typing import List, Optional, Union
from pydantic import BaseModel, Field, field_validator , model_validator


class UploadRequest(BaseModel):
    """Request body for POST /upload - Direct format without wrapper"""
    bu: str = Field(description="Bussiness unit code")
    version: str = Field(description="Workflow code for routing the document to specific workflow")
    fieldListLanguageCode: Optional[str] = Field(default="", description="Language code for field lists for prompts")
    outputFormat: Optional[str] = Field(default='json', description="Optional output format specification")
    messageTypeVersion: Optional[str] = Field(default='1.0', description="Message schema version")
    requestIdentifier: Optional[str] = Field(default="", description="Optional request identifier")
    languageCode: Optional[str] = Field(default="", description="Language code (e.g., 'en', 'fr', 'de')")
    documentsList: List[dict] = Field(..., min_length=1, max_length=15, description="List of documents to upload")
    fieldList: Optional[List[dict]] = Field(default_factory=list, description="List of fields to extract")
    gridList: Optional[List[dict]] = Field(default_factory=list, description="List of grid/table structures to extract")
    keywords_list: Optional[List[dict]] = Field(
        default_factory=list,
        description="List of docTypes for welcome pack document classification"
    )
    intents: Optional[List[dict]] = Field(
        default_factory=list,
        description="List of documentCategory for welcome pack document classification"
    )
    clientPrompt: Optional[str] = Field(
        default=None,
        description="Optional client prompt for generic extraction flow. If present, triggers generic node flow."
    )
    documentContext: Optional[str] = Field(
        default=None,
        description="Optional natural language instructions for extraction. Example: 'Extract invoice number and date.'"
    )
    fieldList_scope: Optional[str]=Field(default=None)
    gridList_scope: Optional[str]=Field(default=None)
    documentCategoryToValidate: Optional[str] = Field(default=None, description ="document category to validate in validation classification workflow")
    DocCategory: Optional[Union[str, List[str]]] = Field(
        default=None,
        description=(
            "Version 0: top-level category hint. Single string ('payslip') or list "
            "(['payslip','contract']). Used when per-document DocumentCategory is absent. "
            "Restricts intent match and LLM classification to only these types."
        )
    )
    metaData: Optional[bool] = Field(
        default=False,
        description=(
            "When True, the LLM returns pageNumber, sectionName, and confidenceScore "
            "alongside each retrieved value. When False (default), the LLM returns only "
            "fieldName and fieldValue in a flat format."
        )
    )
    @staticmethod
    def _validate_field_item(item, idx, container_name):
        """Validate a single field item structure"""
        if not isinstance(item, dict):
            raise ValueError(f"{container_name}[{idx}] must be a dictionary")
        
        required_fields = ["fieldKey", "fieldName", "fieldType"]
        for field_name in required_fields:
            if field_name not in item:
                raise ValueError(f"{container_name}[{idx}] missing required field: {field_name}")
        
        return item


    @field_validator('bu', 'version')
    @classmethod
    def not_empty(cls, v, field):
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{field.name} must be a non-empty string")
        return v.lower()
    
    @field_validator('documentsList')
    @classmethod
    def validate_documents_list(cls, v):
        """Validate documentsList has required fields"""
        if not isinstance(v, list):
            raise ValueError("documentsList must be a list")
        
        if len(v) == 0:
            raise ValueError("documentsList must contain at least one document")
        
        if len(v) > 15:
            raise ValueError("documentsList cannot contain more than 15 documents")
          # Validate each document has required fields
        for idx, doc in enumerate(v):
            if not isinstance(doc, dict):
                raise ValueError(f"Document at index {idx} must be a dictionary")
            
            if 'documentId' not in doc:
                raise ValueError(f"Document at index {idx} missing document ID")
            
            if 'documentName' not in doc:
                raise ValueError(f"Document at index {idx} missing required field: 'documentName'")
            
            if 'documentType' not in doc:
                raise ValueError(f"Document at index {idx} missing required field: 'documentType'")
            
            # Validate filename
            filename = doc['documentName']
            if not filename or not isinstance(filename, str):
                raise ValueError(f"Document at index {idx} has invalid documentName")
            
            invalid_chars = ['/', '\\', '<', '>', ':', '"', '|', '?', '*']
            for char in invalid_chars:
                if char in filename:
                    raise ValueError(f"Document at index {idx}: documentName contains invalid character: {char}")
        
        return v

    @field_validator('fieldList')
    @classmethod
    def validate_field_list(cls, v):
        if v is None:
            return []

        if not isinstance(v, list):
            raise ValueError("fieldList must be a list")

        for idx, item in enumerate(v):
            cls._validate_field_item(item, idx, "fieldList")

        return v

    @field_validator('gridList')
    @classmethod
    def validate_grid_list(cls, v):
        if v is None:
            return []

        if not isinstance(v, list):
            raise ValueError("gridList must be a list")

        for idx, grid in enumerate(v):
            if not isinstance(grid, dict):
                raise ValueError(f"gridList[{idx}] must be a dictionary")

            for required_key in ("gridKey", "gridName", "fieldList"):
                if required_key not in grid:
                    raise ValueError(f"gridList[{idx}] missing required field: '{required_key}'")

            if not isinstance(grid["gridKey"], str):
                raise ValueError(f"gridList[{idx}]['gridKey'] must be of type str")

            if not isinstance(grid["gridName"], str):
                raise ValueError(f"gridList[{idx}]['gridName'] must be of type str")
            if "gridContext" in grid:
                if not isinstance(grid["gridContext"], str):
                    raise ValueError(f"gridList[{idx}]['gridContext'] must be of type str")
            if not isinstance(grid["fieldList"], list) or len(grid["fieldList"]) == 0:
                raise ValueError(f"gridList[{idx}]['fieldList'] must be a non-empty list")

            for field_idx, field_item in enumerate(grid["fieldList"]):
                cls._validate_field_item(field_item, field_idx, f"gridList[{idx}]['fieldList']")

        return v
    
    @field_validator('keywords_list')
    @classmethod
    def validate_keywords_list(cls, v):
        if v is None:
            return []
        for idx, item in enumerate(v):
            if not isinstance(item, dict):
                raise ValueError(f"keywords_list[{idx}] must be a dict")
            if "docType" in item and not isinstance(item["docType"],str):
                raise ValueError(f"Invalid docType : {item['docType']} , docType should be a string")
            if "keywords" in item:
                if not isinstance(item["keywords"],list) or not all(isinstance(k,str) for k in item["keywords"]):
                    raise ValueError(f"keywords_list[{idx}]['keywords'] must be a list of strings")
            if "matchType" in item:
                if item["matchType"] not in ["AND", "OR"]:
                    raise ValueError(f"keywords_list[{idx}]['matchType'] must be 'AND' or 'OR'")
            
            item.setdefault("keywords",[])
            item.setdefault("matchType","OR")
            item.setdefault("docType",None)
            
        return v
    
    @field_validator('intents')
    @classmethod
    def validate_intents(cls, v):
        if v is None:
            return []
        for idx, item in enumerate(v):
            if not isinstance(item, dict):
                raise ValueError(f"intents [{idx}] must be a dict")
            if "documentCategory" in item and not isinstance(item["documentCategory"],str):
                raise ValueError(f"Invalid documentCategory : {item['documentCategory']} , documentCategory should be a string")
            if "documentIntent" in item:
                if not isinstance(item["documentIntent"],list) or not all(isinstance(k,str) for k in item["documentIntent"]):
                    raise ValueError(f"intents[{idx}]['documentIntent'] must be a list of strings")
            if "intentMatchType" in item:
                if item["intentMatchType"] not in ["AND", "OR"]:
                    raise ValueError(f"intents[{idx}]['intentMatchType'] must be 'AND' or 'OR'")
            if "categoryDescription" in item and item["categoryDescription"] is not None:
                if not isinstance(item["categoryDescription"], str):
                    raise ValueError(f"intents[{idx}]['categoryDescription'] must be a string")
            
            item.setdefault("documentCategory",None)
            item.setdefault("documentIntent",[])
            item.setdefault("intentMatchType","OR")

            description = item.get("categoryDescription")
            if description is None:
                item["categoryDescription"] = ""
            else:
                item["categoryDescription"] = description.strip()
            
        return v
    
    # Validating pydantic model after creation that it contains required output schema or not
    @model_validator(mode="after")
    def validate_documents_schema(self):
        # If version == '9', clientPrompt must be present and non-empty
        if str(self.version).strip() == "9":
            if not self.clientPrompt or not str(self.clientPrompt).strip():
                raise ValueError("For version 9, 'clientPrompt' is required and must be a non-empty string.")
        """Model validator for validating document structure"""
        parent_fieldList = self.fieldList
        parent_gridList = self.gridList
        documents = self.documentsList
        version = str(self.version).strip() if self.version is not None else ""
        has_child_fields = all(doc.get('fieldList') or doc.get('gridList') for doc in documents)

        #Specifying the field and grid list's scope for further output generation
        if parent_fieldList or parent_gridList:
            self.fieldList_scope = "parent"
            self.gridList_scope = "parent"

        elif has_child_fields:
            self.fieldList_scope = "child"
            self.gridList_scope = "child"

        else:
            self.fieldList_scope = None
            self.gridList_scope = None

        #Skipping model validation if client prompt is present , as there are no fieldList present in generic flow's payload
        if self.clientPrompt:
            return self
        
        #Skipping validation if fieldList and gridList present at parent level
        if parent_fieldList or parent_gridList:
            return self
        
        #Schema not required for routing versions 
        if version in ["0", "0b", "3", "4", "5"]:
            return self

        #workflows where model validation will not be applicable because there is no role of fieldList
        schema_not_required = {"welcome_pack","payslip","payslip_global","classification_validation"}

        for idx,doc in enumerate(documents):
            categorization = None
            for attr in doc.get("associatedAttributesList",[]):
                if attr.get("key")=="file-categorization":
                    categorization = attr.get("value")
                    break

            if categorization in schema_not_required:
                continue

            if not doc.get("fieldList") and not doc.get("gridList"):
                raise ValueError(f"Document at index {idx} missing required field: 'fieldList' and 'gridList' since no parent level fieldList or gridList provided and document categorization is not in {schema_not_required}")
            
            # Validate child-level fieldList if present
            if "fieldList" in doc:
                child_fieldList = doc["fieldList"]
                if isinstance(child_fieldList, list):
                    for field_idx, field_item in enumerate(child_fieldList):
                        self._validate_field_item(field_item, field_idx, f"documentsList[{idx}]['fieldList']")
            
            # Validate child-level gridList if present
            if "gridList" in doc:
                child_gridList = doc["gridList"]
                if isinstance(child_gridList, list):
                    for grid_idx, grid in enumerate(child_gridList):
                        if not isinstance(grid, dict):
                            raise ValueError(f"documentsList[{idx}]['gridList'][{grid_idx}] must be a dictionary")
                        
                        for required_key in ("gridKey", "gridName", "fieldList"):
                            if required_key not in grid:
                                raise ValueError(f"documentsList[{idx}]['gridList'][{grid_idx}] missing required field: '{required_key}'")
                        
                        if isinstance(grid["fieldList"], list):
                            for field_idx, field_item in enumerate(grid["fieldList"]):
                                self._validate_field_item(field_item, field_idx, f"documentsList[{idx}]['gridList'][{grid_idx}]['fieldList']")
                
        return self
    
    class Config:
        json_schema_extra = {
            "example": {
                "brazil_ocr": "AZURE",
                "messageTypeVersion": "1.0",
                "languageCode": "fr",
                "documentsList": [
                    {
                        "documentId": "doc1",
                        "documentName": "document1.pdf",
                        "documentType": "application/pdf",
                        "documentURL": "",
                        "associatedAttributesList": [
                            {"key": "file-format", "value": "pdf"},
                            {"key": "file-categorization", "value": "contract"}
                        ]
                    }
                ],
                "fieldList": [
                    {
                        "fieldKey": "company_name",
                        "fieldName": "Company Name",
                        "fieldType": "string",
                        "fieldHelpText": "",
                        "additionalPrompt": "",
                        "additionalContext": "",
                        "fieldContextList": []
                    }
                ],
                "gridList": [
                    {
                        "gridKey": "salary_table",
                        "gridName": "Salary Breakdown",
                        "fieldList": [
                            {"fieldKey": "description", "fieldName": "Description", "fieldType": "string"},
                            {"fieldKey": "amount", "fieldName": "Amount", "fieldType": "decimal"}
                        ]
                    }
                ],
                 "keywords_list": [
                    {
                        "docType": "aadhaar",
                        "keywords": ["a_key_1", "a_key_2"],
                        "matchType": "AND"
                    },
                    {
                        "docType": "pan",
                        "keywords": ["a_key_1", "a_key_2"],
                        "matchType": "OR"
                    }
                ],

            }
        }


class PresignedUrlInfo(BaseModel):
    """Presigned URL information for a single file"""
    filename: str
    presigned_url: str
    s3_key: str
    expires_at: str
    fields: Optional[dict] = None  # POST form fields for S3 upload
    keywords_list: Optional[List[dict]] = Field(None, description="Optional list of document types with associated keywords and match criteria")

class UploadResponse(BaseModel):
    """Response body for POST /upload"""
    job_id: str
    upload_urls: List[PresignedUrlInfo]
    max_file_size_mb: int
    expires_at: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "job_id": "123e4567-e89b-12d3-a456-426614174000",
                "upload_urls": [
                    {
                        "filename": "document1.pdf",
                        "presigned_url": "https://bucket.s3.amazonaws.com/...",
                        "s3_key": "uploads/job-id/document1.pdf",
                        "expires_at": "2025-11-21T12:00:00Z"
                    }
                ],
                "max_file_size_mb": 100,
                "expires_at": "2025-11-21T12:00:00Z"
            }
        }


class ErrorResponse(BaseModel):
    """Error response structure"""
    error: str
    message: Optional[str] = None
    details: Optional[List[str]] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "File validation failed",
                "details": [
                    "File size exceeds maximum 100MB",
                    "File type 'exe' not allowed"
                ]
            }
        }
