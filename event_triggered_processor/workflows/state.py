"""
State model for the LangGraph-based document processing workflow.

This module defines the ProcessingState TypedDict that represents the complete
state of the document processing pipeline as it flows through the graph nodes.
"""

from typing import TypedDict, Optional, List, Dict, Any


class ProcessingState(TypedDict):
    """
    State that flows through the document processing graph.
    
    Each node in the graph reads from and writes to this state.
    The state accumulates information as it flows through:
    - Contract: extract_text -> redact_pii -> extract_fields -> unmask_values -> format_response
    - Payslip: prepare_payslip -> mask_pii_payslip -> extract_per_page_payslip -> format_payslip_output
    - Welcome Pack: extract_welcome_text -> redact_welcome_pii -> classify_welcome_llm -> unmask_welcome_values -> format_welcome_response
    - Generic Text: generic_extract_text -> generic_redact_pii -> generic_LLM -> generic_unmask_values -> generic_format_response
    - Generic Image: node1_ocr -> node2_pii_redaction -> node3_polygon_mapping -> node4_masking -> node5_vision_llm -> node6_unredaction -> node7_format   
    """
     # ========== NEW MANDATORY FIELDS (from request) ==========
    bu: Optional[str]  # Business unit (e.g., "Italy", "France") - MANDATORY in new format
    version: Optional[str]  # Workflow version for routing (e.g., "1", "2", "6") - MANDATORY in new format
    fieldListLanguageCode: Optional[str]  # Language code specifically for field extraction prompts
    outputFormat: Optional[str]  # Output format: "json" (default), "excel", "csv"
    intents: Optional[List[Dict[str, Any]]]  # NEW format: [{"documentCategory": "...", "documentIntent": [], "intentMatchType": "OR"}]

    # Input data (from Lambda event)
    document_id: str
    s3_bucket: str
    s3_key: str
    field_list: List[Dict[str, Any]]  # List of Field objects as dicts
    request_id: str
    # file_categorization: Optional[str]
    client_prompt: Optional[str]
    
    # SHARED: Document context for both Generic Text and Generic Image extraction
    document_context: Optional[str]  # Context/instructions for generic extraction workflows
      # MetaData flag — controls LLM response format and output enrichment
    meta_data: Optional[bool]  # True → include pageNumber/sectionName/confidenceScore; False → flat field/value only
    # Routing and metadata
    version: Optional[str]  # Workflow version for routing
    file_category: Optional[str]  # "contract" or "payslip"
    language_code: Optional[str]  # Language code from request
    request_identifier: Optional[str]  # From input schema
    total_pages: Optional[int]  # Total document pages used by v2e routing
    # Text extraction results (contract pipeline)
    extracted_text: Optional[str]
    extraction_metadata: Optional[Dict[str, Any]]
    
    # PII redaction results (contract pipeline)
    redacted_text: Optional[str]
    redaction_result: Optional[Any]  # RedactionResult object
    entity_map: Optional[dict]
    
    # LLM field extraction results (contract pipeline)
    llm_response: Optional[Dict[str, Any]]  # fieldValuesList structure
    
    # ========== V2E (LARGE PDF IMAGE FLOW) FIELDS ==========
    field_page_map: Optional[List[Dict[str, Any]]]  # v2e locate-pages output
    v2e_page_chunks: Optional[List[List[int]]]  # planned page chunks for v2e image extraction
    v2e_chunk_results: Optional[List[Dict[str, Any]]]  # per-chunk extraction results
    # Unmasked results (contract pipeline)
    unmasked_response: Optional[Dict[str, Any]]
    
    
    # ========== WELCOME PACK SPECIFIC FIELDS ==========
    
    # Input keywords for Welcome Pack validation
    keywords: Optional[List[str]]  # Simple list of keywords to search
    keywords_list: Optional[List[Dict[str, Any]]]  # Structured: [{"docType": "...", "keywords": [...], "matchType": "AND/OR"}]
    input_keywords: Optional[List[str]]  # Original input keywords (preserved through pipeline)
    
    # Welcome Pack text validation results
    validation_status: Optional[str]  # "valid" (keywords found), "needs_llm" (no keywords), "rejected" (error)
    matched_keywords: Optional[List[str]]  # Keywords found during direct text search
    matched_results: Optional[List[str]]  # Alias/alternative for matched_keywords
    keyword_count: Optional[int]  # Number of keywords matched in direct search
    needs_llm_fallback: Optional[bool]  # True if LLM classification is needed
    
    # Company/SIREN extraction (Welcome Pack)
    extracted_siren: Optional[str]  # Company SIREN number extracted from document
    extracted_company_name: Optional[str]  # Company name extracted from document
    
    
    # Welcome Pack text extraction
    extracted_text_str: Optional[str]  # Extracted text from document for Welcome Pack processing
    
    
    # LLM classification results (Welcome Pack fallback)
    llm_matched_keywords: Optional[List[str]]  # Keywords identified by LLM
    llm_matched_results: Optional[List[str]]  # Alias/alternative for llm_matched_keywords
    llm_keyword_count: Optional[int]  # Number of keywords found by LLM
    llm_classification_complete: Optional[bool]  # True when LLM processing is done
    
    # Welcome Pack final result
    welcome_pack_result: Optional[str]  # "valid", "needs_llm", "rejected"
    detected_doc_type: Optional[str]  # Document type matched from keywords_list or LLM analysis
    suggested_doc_type: Optional[str] # Document type suggested by LLM
    confidence_score: Optional[float]  # Confidence score from LLM
    best_match: Optional[Dict[str, Any]]  # Best matching document type with details {"docType": "...", "keywords": [...], "count": N}
    unmask_complete: Optional[bool]  # True when unmasking is complete
    
    # ========== END WELCOME PACK FIELDS ==========

    # ========== CLASSIFICATION VALIDATION FIELDS ==========
    documentCategoryToValidate: Optional[str]  # Requested category from payload for validation (camelCase)
    document_category_to_validate: Optional[str]  # Requested category from payload for validation
    is_valid: Optional[bool]  # LLM validation outcome for provided document type
    validation_complete: Optional[bool]  # True when classification validation node finishes
    llm_raw_response: Optional[str]  # Raw JSON response content from LLM validation
    classification_extracted_text: Optional[str]  # Reserved field for classification extraction text
    classification_redacted_text: Optional[str]  # Reserved field for classification redacted text
    suggested_doc_confidence_score: Optional[float] # Confidence score for LLM's suggested document type (0.0 to 1.0)

    # ========== END CLASSIFICATION VALIDATION FIELDS ==========
    
    # ========== GENERIC IMAGE EXTRACTION FIELDS ==========
    
    # OCR Extraction (node1)
    ocr_result: Optional[Dict[str, Any]]  # OCR results with polygon coordinates: {"pages": [...]}
    raw_text: Optional[str]  # Raw text extracted from OCR (also used by redaction)
    page_images: Optional[List[Dict[str, Any]]]  # Original page images: [{"page_number": 1, "image": PIL.Image}]
    file_bytes: Optional[bytes]  # Original file bytes for image processing
    
    # PII Polygon Mapping (node3)
    pii_polygon_map: Optional[List[Dict[str, Any]]]  # PII tokens mapped to polygons: [{"token_id": "...", "polygon": [...], ...}]
    
    # Image Masking (node4)
    masked_images: Optional[List[Dict[str, Any]]]  # Masked page images: [{"page_number": 1, "image": PIL.Image, "base64": "..."}]
    masked_image_urls: Optional[List[str]]  # Base64 data URLs for Vision LLM: ["data:image/png;base64,..."]
    
    # Vision LLM Extraction (node5)
    extracted_data: Optional[Dict[str, Any]]  # Raw extracted data from Vision LLM (before unmasking)
    vision_llm_response: Optional[Dict[str, Any]]  # Full Vision LLM response object
    
    # Unredaction (node6)
    unredacted_data: Optional[Dict[str, Any]]  # Final data after PII unmasking
    
    # Workflow messages/logging
    messages: Optional[List[str]]  # Processing messages/logs accumulated through workflow
    
    # ========== END GENERIC IMAGE EXTRACTION FIELDS ==========
    
    
    
    # Payslip-specific fields (in-memory processing)
    pdf_bytes: Optional[bytes]  # PDF file bytes for in-memory processing
    pdf_filename: Optional[str]  # Filename of the PDF being processed
    temp_directory: Optional[str]  # Temp folder for payslip processing (if needed)
    fields_needed: Optional[List[str]]  # Simplified field list (just field names)
    gridlist: Optional[List[Dict[str, Any]]]  # Table/grid extraction config
    documents: Optional[List[Dict[str, Any]]]  # Document metadata
    document_type: Optional[str]  # "pdf_readable", "pdf_scanned", etc.
    pii_positions_with_tokens: Optional[List[tuple]]  # [(page_num, bbox, token_id, original_value), ...] for visual masking
    masked_page_images: Optional[List[Dict[str, Any]]]  # Rendered and masked page images
    masking_result: Optional[Dict[str, Any]]  # PII masking results for payslip
    extraction_result: Optional[Dict[str, Any]]  # Per-page extraction results
    unredacted_response: Optional[Dict[str, Any]]  # After unmasking (payslip)
    first_page_text: Optional[str]  # Text extracted from the first page of the payslip PDF 
    input_json: Optional[str]
    contextList: Optional[List]
    job_id: Optional[str]
    # Chunk-mode fields — LangGraph strips keys not declared here, so these
    # MUST be present or chunk workers process the full doc instead of their slice.
    chunk_mode: Optional[bool]
    chunk_info: Optional[Dict[str, Any]]
    page_entity_maps: Optional[List[Dict[str, Any]]]
    # Final formatted response (both pipelines)
    final_response: Optional[list[Any] | Dict[str, Any]]  # ExtractionResponse as dict
    redacted_pdf_filepath: Optional[str] # S3 path to redacted PDF (if applicable) 
    # Error tracking
    error: Optional[str]
    status: str  # "success", "error", "processing", "completed"
    
    # Metadata for observability
    processing_time_ms: Optional[float]
    node_timings: Optional[Dict[str, float]]
    
    # ========== VERSION 0 FIELDS ==========
    payload_document_type: Optional[str]   # documentCategory at doc level (single doc override)
    allowed_categories: Optional[List[str]] # top-level documentCategory normalised to list
    resolved_document_type: Optional[str]  # Final resolved document type after classification
    classification_source: Optional[str]   # "payload", "intent_exact", "llm_fallback"
    unsupported_reason: Optional[str]      # Reason when document type is unsupported
    # ========== END VERSION 0 FIELDS ==========
