"""Classification Validation Workflow Nodes : Used to validate if the provided documentCategoryToValidate
is correct for the given redacted document text using LLM analysis."""

import json
import time
import os
from typing import Dict, Any

from services.document_extractor import DocumentExtractor
from services.gateway_redaction_service import GatewayRedactionService
from services.llm_service import LLMService
from services.config import AzureConfig
from utils import S3Helper, DynamoDBHelper
from aws_lambda_powertools import Logger
logger = Logger(service="classification validation workflow")

# Environment variables
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
PROMPTS_TABLE_NAME = os.environ['PROMPTS_TABLE_NAME']
MAX_PAGES = int(os.environ.get("MAX_PAGES",3))

dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)

async def extract_classification_text_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classification Validation Node 1: Extract text from document.
    
    This node:
    1. Downloads document from S3
    2. Extracts text using DocumentExtractor
    3. Extracts first MAX_PAGES (3 by default) for LLM validation
    
    Args:
        state: Current processing state containing s3_bucket, s3_key, documentCategoryToValidate, document_context
        
    Returns:
        Updated state with extracted text (first 3 pages only)
    """
    start_time = time.time()
    logger.info("[extract_classification_text_node] Starting classification validation text extraction for document %s", 
                state.get('document_id', 'unknown'))
    logger.info("[extract_classification_text_node] ENTRY - Starting classification validation text extraction", extra={
        "document_id": state.get('document_id', 'unknown'),
        "documentCategoryToValidate": (
            state.get("documentCategoryToValidate")
            or state.get("document_category_to_validate")
            or state.get("valid_document_type")
            or "unknown"
        ),
        "has_s3_bucket": "s3_bucket" in state,
        "has_s3_key": "s3_key" in state,
        "state_keys": list(state.keys())
    })
    try:
        if "s3_bucket" not in state or "s3_key" not in state:
            error_msg = f"Missing required keys. Available keys: {list(state.keys())}"
            logger.error("[extract_classification_text_node] %s", error_msg)
            return {
                "error": "Missing s3_bucket or s3_key in state",
                "status": "error"
            }
        
        # Download and extract text from document
        logger.info("[extract_classification_text_node] Downloading document from S3")
        logger.info("[extract_classification_text_node] Bucket: %s, Key: %s", 
                   state["s3_bucket"], state["s3_key"])
        
        s3_helper = S3Helper(region_name=AWS_REGION)
        file_bytes = s3_helper.download_file(state["s3_bucket"], state["s3_key"])
        
        logger.info("[extract_classification_text_node] Downloaded %d bytes", len(file_bytes))
        logger.info("[extract_classification_text_node] Starting text extraction")
        
        doc_extractor = DocumentExtractor()
        extraction_result = await doc_extractor.extract_from_bytes(
            file_bytes,
            state["s3_key"].split('/')[-1],
            s3_bucket = state["s3_bucket"],
            s3_key = state["s3_key"]
        )

        page_count = len(extraction_result.get("pages", []))
        logger.info("[extract_classification_text_node] Successfully extracted text from %d pages", page_count)
        
        pages = extraction_result.get("pages", [])
        
        # Extract first MAX_PAGES for LLM validation
        llm_pages = pages[:MAX_PAGES]
        logger.info("[extract_classification_text_node] Using first %d pages for LLM validation", len(llm_pages))

        llm_text_str = " ".join([
            page.get("page_content", "")
            for page in llm_pages
        ])
        
        # ✅ Enhanced validation logging
        logger.info("[extract_classification_text_node] ========== EXTRACTION VALIDATION ==========")
        logger.info("[extract_classification_text_node] Total pages extracted: %d", page_count)
        logger.info("[extract_classification_text_node] Pages used for validation: %d", len(llm_pages))
        logger.info("[extract_classification_text_node] Extracted text length: %d characters", len(llm_text_str))
        logger.info("[extract_classification_text_node] Text is empty: %s", "YES " if not llm_text_str.strip() else "NO")
        logger.info("Extracted Text (Starting 3 pages) : %s",llm_text_str)

        if not llm_text_str.strip():
            logger.error("[extract_classification_text_node] CRITICAL: No text extracted from PDF!")
            logger.error("[extract_classification_text_node] Page structure: %s", 
                        json.dumps(extraction_result.get("pages", [])[:1], indent=2)[:500])
            logger.error("[extract_classification_text_node] Available keys in first page: %s",
                        list(extraction_result.get("pages", [{}])[0].keys()) if extraction_result.get("pages") else "NO PAGES")
            
            # Return error state
            return {
                "error": "No text extracted from document",
                "status": "error",
                "extracted_text": "",
                "validation_status": "failed"
            }
        
        logger.info("[extract_classification_text_node] Text extracted successfully")
        logger.info("[extract_classification_text_node] First 500 characters of validation text:")
        logger.info("%s", llm_text_str[:500])
        logger.info("[extract_classification_text_node] ==========================================")
        
        # Get documentCategoryToValidate for validation
        document_category_to_validate = (
            state.get("documentCategoryToValidate")
            or state.get("document_category_to_validate")
            or state.get("valid_document_type")
        )
        document_context = state.get("document_context", "")

        logger.info("[extract_classification_text_node] documentCategoryToValidate for validation: %s", document_category_to_validate)
        logger.info("[extract_classification_text_node] Document context: %s", document_context)
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        logger.info("[extract_classification_text_node] Extraction complete in %.2f ms", elapsed_ms)
        
        return {
            "extracted_text": llm_text_str,
            "documentCategoryToValidate": document_category_to_validate,
            "document_category_to_validate": document_category_to_validate,
            "valid_document_type": document_category_to_validate,
            "document_context": document_context,
            "validation_status": "extraction_complete",
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "extract_classification_text": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[extract_classification_text_node] Error during text extraction: %s", str(e), exc_info=True)
        return {
            "error": f"Classification validation text extraction failed: {str(e)}",
            "status": "error"
        }

async def redact_classification_text_pii_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classification Validation Node 2: Redact PII from extracted text for LLM classification.
    
    Redacts PII using Gateway redaction service to protect sensitive information.
    
    Args:
        state: Current processing state with extracted_text
        
    Returns:
        Updated state with redacted_text and redaction_result
    """
    start_time = time.time()
    logger.info("[redact_classification_text_pii_node] Starting PII redaction for classification validation LLM fallback")
    
    try:
        extracted_text = state.get("extracted_text", "")
        logger.info(f"[redact_classification_text_pii_node] Extracted text length: {len(extracted_text)} characters")
        
        if not extracted_text:
            raise ValueError("No extracted text available for redaction")
        
        # Load Azure config for Gateway service
        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        
        # Redact PII using Gateway service
        gateway_service = GatewayRedactionService(config=config)
        decoded_text = extracted_text.encode().decode('unicode_escape')
        redaction_result = await gateway_service.redact_async(
            decoded_text,
            language=state.get("language_code")
        )

        entity_map = {token.token_id: token.original_value for token in redaction_result.tokens}

        # Log redaction statistics
        entity_count = len(redaction_result.tokens)
        logger.info("[redact_classification_text_pii_node] Redacted %d PII entities", entity_count)
        logger.info("Redaction Result : %s",redaction_result.redacted_text)
        logger.info("Entity Map : %s",entity_map)
        
        if entity_count > 0:
            entity_types = {}
            for token in redaction_result.tokens:
                # Assuming tokens have type information
                entity_type = getattr(token, 'entity_type', 'UNKNOWN')
                entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
            
            logger.info("[redact_classification_text_pii_node] Entity types redacted: %s", entity_types)
        
        elapsed_ms = (time.time() - start_time) * 1000
        logger.info("[redact_classification_text_pii_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })
        return {
            "redacted_text": redaction_result.redacted_text,
            "redaction_result": redaction_result,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "redact_classification_text_pii": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[redact_classification_text_pii_node] Error redacting PII: %s", str(e))
        return {
            "error": f"Classification validation PII redaction failed: {str(e)}",
            "status": "error"
        }


async def validate_classification_llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classification Validation Node 3: Validate if provided documentCategoryToValidate matches the document text.
    
    Uses LLM to analyze the semantic meaning of the redacted document text and check 
    if it aligns with the provided documentCategoryToValidate.
    
    Args:
        state: Current processing state with redacted_text, documentCategoryToValidate, document_context
        
    Returns:
        Updated state with validation results (True/False + confidence score + suggested_doc_type + suggested_doc_confidence_score)
    """
    start_time = time.time()
    logger.info("[validate_classification_llm_node] ========== STARTING LLM VALIDATION ==========")
    logger.info("[validate_classification_llm_node] Starting LLM validation for classification validation workflow")
    
    try:
        redacted_text = state.get("redacted_text", "")
        document_category = (
            state.get("documentCategoryToValidate")
            or state.get("document_category_to_validate")
        )
        document_context = state.get("document_context", "")
        
        logger.info("[validate_classification_llm_node] Input validation", extra={
            "has_redacted_text": bool(redacted_text),
            "redacted_text_length": len(redacted_text) if redacted_text else 0,
            "documentCategoryToValidate": document_category,
            "document_context": document_context
        })
        
        if not redacted_text:
            error_msg = "No redacted text available for LLM validation"
            logger.error("[validate_classification_llm_node] %s", error_msg)
            raise ValueError(error_msg)
        
        if not document_category:
            logger.warning(
                "[validate_classification_llm_node] documentCategoryToValidate not provided. "
                "Proceeding with suggestion-only classification mode."
            )
        
        # Load validation prompt from DynamoDB
        logger.info("[validate_classification_llm_node] Loading LLM validation prompt from DynamoDB", extra={
            "table_name": PROMPTS_TABLE_NAME,
            "prompt_id": "CLASSIFICATION_VALIDATION_PROMPT"
        })
        
        try:
            prompt_item = dynamodb_helper.get_item(
                table_name=PROMPTS_TABLE_NAME,
                key={"prompt_id": "CLASSIFICATION_VALIDATION_PROMPT"}
            )
            
            if not prompt_item:
                logger.warning("[validate_classification_llm_node] Validation prompt not found in DynamoDB, using default")
                prompt_template = None
            else:
                if "PROMPT" not in prompt_item:
                    logger.warning("[validate_classification_llm_node] PROMPT field missing, using default")
                    prompt_template = None
                else:
                    prompt_template = prompt_item["PROMPT"]
                    logger.info("[validate_classification_llm_node] Loaded LLM validation prompt successfully", extra={
                        "prompt_length": len(prompt_template),
                        "prompt_preview": prompt_template[:200]
                    })
            
        except Exception as e:
            logger.warning("[validate_classification_llm_node] Error loading prompt from DynamoDB: %s. Using default.", str(e))
            prompt_template = None
        
        # Load Azure config for LLM service
        logger.info("[validate_classification_llm_node] Loading Azure configuration")
        try:
            config = AzureConfig.from_env()
            logger.info("[validate_classification_llm_node] Loaded config from environment")
        except (ValueError, KeyError) as e:
            logger.info("[validate_classification_llm_node] Environment config not available, loading from Secrets Manager")
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
            logger.info("[validate_classification_llm_node] Loaded config from Secrets Manager")
        
        # Call LLM for validation
        logger.info("[validate_classification_llm_node] Calling LLM service for validation", extra={
            "documentCategoryToValidate": document_category,
            "max_tokens": 100,
            "temperature": 0.3
        })
        
        llm_service = LLMService(config=config)

        SYSTEM_PROMPT = """You are an expert document classification validator.

Your task is to validate if a provided documentCategoryToValidate aligns with the actual document text.

You will analyze the semantic meaning of the provided document text and document context (if provided) 
and determine whether it matches the provided documentCategoryToValidate and also evaluate a confidence score
between 0.00 to 1.00 .

Rules:
- Carefully analyze the document text and understand its semantic meaning.
- Consider the document context if provided to make a better judgment.
- If the provided documentCategoryToValidate matches the document text, set validationStatus to true and evaluate a confidence score between 0.00 to 1.00
to represent that how much confident you are on considering provided documentCategoryToValidate valid.
- If the provided documentCategoryToValidate does not match, set validationStatus to false , evaluate a confidence score between 0.00 to 1.00
to represent that how much confident you are on considering provided documentCategoryToValidate is valid (probably if you are setting validationStatus "false"
then in such case confidence score for provided documentCategoryToValidate will be very low) and provide suggestedDocType , also evaluate a 
confidence score for your suggested document type between 0.00 to 1.00 to represent your confidence in the suggestion.
- If documentCategoryToValidate is not provided or is empty, set validationStatus to false and provide suggestedDocType based on semantic understanding of provided
document text and evaluate a confidence score for your suggested document type between 0.00 to 1.00 to represent your confidence in the suggestion.
- confidenceScore must be a number between 0.00 and 1.00 when documentCategoryToValidate is provided.
- confidenceScore must be "NONE" when documentCategoryToValidate is not provided.

Output requirements (STRICT):
- Return ONLY valid JSON object, no markdown, no prose.
- Use exactly this schema:

if documentCategoryToValidate matched document text very accurately
{
    "validationStatus": true,
    "confidenceScore": 1.00,
    "suggestedDocType": "NONE",
    "suggestedDocConfidenceScore": "NONE"
}

if documentCategoryToValidate did not matched document text
{
    "validationStatus": false,
    "confidenceScore": <your evaluated confidence score for the provided documentCategoryToValidate between 0.00 to 1.00 , probably this should be very low in this case>,
    "suggestedDocType": "<your most confident suggestion>",
    "suggestedDocConfidenceScore": "<your evaluated confidence score between 0.00 to 1.00 based upon your confidence for your suggested document type>"
}

if documentCategoryToValidate did not provided or missing
{
    "validationStatus": false,
    "confidenceScore": "NONE",
    "suggestedDocType": "<your most confident suggestion>",
    "suggestedDocConfidenceScore": "<your evaluated confidence score between 0.00 to 1.00 based upon your confidence for your suggested document type>"
}

Allowed values and behavior:
- validationStatus: boolean true or false.
- confidenceScore: float in [0.00, 1.00] when documentCategoryToValidate is provided, and "NONE" when documentCategoryToValidate is not provided.
- suggestedDocType: "NONE" when validationStatus is true, otherwise a single suggested doc type string.
- suggestedDocConfidenceScore: float in [0.00, 1.00] representing confidence in the suggested document type."""
        # Build validation prompt
        document_context_text = document_context or "Not provided"
        category_text = document_category if document_category else "Not provided"
        language_code = state.get("language_code", "en")
        field_list_language_code = state.get("fieldListLanguageCode", "")
        basic_validation_prompt = (
            f"Document Category to Validate: {category_text}\n\n"
            f"Document Context: {document_context_text}\n\n"
            f"Document Text:\n{redacted_text}\n\n"
            "If category is provided, validate it against the text. "
            "If category is not provided, suggest one best document category."
        )

        if prompt_template:
            try:
                validation_prompt = prompt_template.format(
                    documentCategoryToValidate=document_category,
                    document_text=redacted_text,
                    document_context=document_context if document_context else None,
                    language_code=language_code,
                    field_list_language_code=field_list_language_code
                )
            except KeyError as ke:
                logger.warning("[validate_classification_llm_node] Prompt template format error: %s. Using basic prompt.", str(ke))
                validation_prompt = basic_validation_prompt
        else:
            validation_prompt = basic_validation_prompt
        
        logger.info("[validate_classification_llm_node] Validation prompt prepared", extra={
            "prompt_length": len(validation_prompt)
        })
        logger.info("[validate_classification_llm_node] Validation prompt content", extra={
            "validation_prompt": validation_prompt
        })
        llm_response = await llm_service.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": validation_prompt
                }
            ],
            max_tokens=100,
            temperature=0.3,
            response_format="json_object",
            job_id=state.get("job_id"),
            purpose="ClassificationValidation",
        )
        
        logger.info(f"[validate_classification_llm_node] LLM Response: {llm_response}")
        
        # Parse LLM JSON response
        logger.info("[validate_classification_llm_node] Parsing LLM response", extra={
            "llm_response_type": type(llm_response).__name__
        })
        if isinstance(llm_response, dict):
            raw_content = llm_response.get("content", llm_response)
        else:
            raw_content = llm_response

        if isinstance(raw_content, dict):
            parsed_response = raw_content
            llm_content = json.dumps(parsed_response)
        else:
            llm_content = str(raw_content).strip()
            parsed_response = json.loads(llm_content)

        validation_status_raw = parsed_response.get("validationStatus", False)
        confidence_score_raw = parsed_response.get("confidenceScore", "NONE")
        suggested_doc_type_raw = parsed_response.get("suggestedDocType", "NONE")
        suggested_confidence_score_raw = parsed_response.get("suggestedDocConfidenceScore", "NONE")

        logger.info("Validation Status Raw: %s",validation_status_raw)
        logger.info("Confidence Score Raw : %s ",confidence_score_raw)
        logger.info("Suggested Document Type : %s",suggested_doc_type_raw)
        logger.info("Suggested Confidence Score Raw : %s",suggested_confidence_score_raw)

        if isinstance(validation_status_raw, bool):
            is_valid = validation_status_raw
        elif isinstance(validation_status_raw, str):
            is_valid = validation_status_raw.strip().lower() == "true"
        else:
            is_valid = bool(validation_status_raw)
        suggested_doc_type = None
        confidence_score = None
        suggested_doc_confidence_score = None

        try:
            confidence_score = float(confidence_score_raw)
            if not (0.0 <= confidence_score <= 1.0):
                logger.warning("[validate_classification_llm_node] Confidence score out of range: %s", confidence_score_raw)
                confidence_score = None
        except (TypeError, ValueError):
            logger.warning("[validate_classification_llm_node] Invalid confidence score: %s", confidence_score_raw)
            confidence_score = None

        if not is_valid:
            suggested_doc_type = str(suggested_doc_type_raw).strip() if suggested_doc_type_raw is not None else None
            if not suggested_doc_type or suggested_doc_type.upper() == "NONE":
                suggested_doc_type = None

            if suggested_confidence_score_raw is not None and str(suggested_confidence_score_raw).strip().upper() != "NONE":
                try:
                    suggested_doc_confidence_score = float(suggested_confidence_score_raw)
                    if not (0.0 <= suggested_doc_confidence_score <= 1.0):
                        logger.warning(
                            "[validate_classification_llm_node] Suggested confidence score out of range: %s",
                            suggested_confidence_score_raw
                        )
                        suggested_doc_confidence_score = None
                except (TypeError, ValueError):
                    logger.warning(
                        "[validate_classification_llm_node] Invalid suggested confidence score: %s",
                        suggested_confidence_score_raw
                    )
                    suggested_doc_confidence_score = None

        logger.info("[validate_classification_llm_node] Parsed JSON result", extra={
            "validationStatus": is_valid,
            "confidenceScore": confidence_score,
            "suggestedDocType": suggested_doc_type,
            "suggestedDocConfidenceScore": suggested_doc_confidence_score
        })
        
        logger.info("[validate_classification_llm_node] ========== LLM VALIDATION COMPLETE ==========")
        logger.info("[validate_classification_llm_node] Validation summary", extra={
            "is_valid": is_valid,
            "confidence_score": confidence_score,
            "suggested_doc_type": suggested_doc_type,
            "suggested_doc_confidence_score": suggested_doc_confidence_score,
            "processing_time_ms": (time.time() - start_time) * 1000,
            "llm_raw_response": llm_content
        })
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return {
            "is_valid": is_valid,
            "confidence_score": confidence_score,
            "suggested_doc_type": suggested_doc_type,
            "suggested_doc_confidence_score": suggested_doc_confidence_score,
            "validation_complete": True,
            "llm_raw_response": llm_content,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "validate_classification_llm": elapsed_ms
            }
        }
        
    except ValueError as ve:
        error_msg = f"Validation error in LLM validation: {str(ve)}"
        logger.error("[validate_classification_llm_node] %s", error_msg)
        return {
            "error": error_msg,
            "status": "error"
        }
    except RuntimeError as runtime_error:
        error_msg = f"Runtime error in LLM validation: {str(runtime_error)}"
        logger.error("[validate_classification_llm_node] %s", error_msg)
        return {
            "error": error_msg,
            "status": "error"
        }
    except Exception as e:
        error_msg = f"Classification validation LLM validation failed: {str(e)}"
        logger.error("[validate_classification_llm_node] Unexpected error: %s", error_msg, exc_info=True, extra={
            "error_type": type(e).__name__,
            "error_details": str(e)
        })
        return {
            "error": error_msg,
            "status": "error"
        }

async def unmask_classification_values_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classification Validation Node 4: Unmask PII values if needed.
    
    For classification validation workflow, this node is minimal since we don't extract
    SIREN or company names. It mainly passes through the state.
    
    Args:
        state: Current processing state
        
    Returns:
        Updated state with unmask_complete flag
    """
    start_time = time.time()
    logger.info("[unmask_classification_values_node] Completing classification validation workflow")
    
    try:
        elapsed_ms = (time.time() - start_time) * 1000
        
        return {
            **state,
            "unmask_complete": True,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "unmask_classification_values": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[unmask_classification_values_node] Error: %s", str(e))
        return {
            "error": f"Classification validation workflow step failed: {str(e)}",
            "status": "error"
        }


async def format_classification_response_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classification Validation Node 5: Format final response with validation results.
    
    Creates the final response format with LLM validation results.
    
    Args:
        state: Current processing state with validation results (is_valid, confidence_score, suggested_doc_type, suggested_doc_confidence_score)
        
    Returns:
        Updated state with final_response and status="success"
    """
    start_time = time.time()
    logger.info("[format_classification_response_node] Formatting classification validation response")
    
    try:
        # Get document and validation information
        document_id = state.get("document_id", "unknown")
        document_name = state["s3_key"].split('/')[-1] if state.get("s3_key") else "unknown.pdf"
        document_category_to_validate = (
            state.get("documentCategoryToValidate")
            or state.get("document_category_to_validate")
            or state.get("valid_document_type")
        )
        
        # Get validation results
        is_valid = state.get("is_valid", False)
        confidence_score = state.get("confidence_score")
        suggested_doc_type = state.get("suggested_doc_type")
        suggested_doc_confidence_score = state.get("suggested_doc_confidence_score")
        
        logger.info("[format_classification_response_node] Document Entry Details:", extra={
            "document_id": document_id,
            "document_name": document_name,
            "is_valid": is_valid,
            "confidence_score": confidence_score,
            "suggested_doc_type": suggested_doc_type,
            "suggested_doc_confidence_score": suggested_doc_confidence_score
        })
        
        # Create document entry based on validation result
        if is_valid:
            # Validation passed - return TRUE with confidence score
            document_entry = {
                "documentId": document_id,
                "documentName": document_name,
                "documentCategoryToValidate": document_category_to_validate,
                "validationStatus": True,
                "confidenceScore": confidence_score,
                "suggestedDocType": None,
                "suggestedDocConfidenceScore": None
                
            }
            status = "success"
        else:
            # Validation failed - return FALSE with suggested doc type
            document_entry = {
                "documentId": document_id,
                "documentName": document_name,
                "documentCategoryToValidate": document_category_to_validate,
                "validationStatus": False,
                "confidenceScore": confidence_score,
                "suggestedDocType": suggested_doc_type if suggested_doc_type else "UNABLE_TO_CLASSIFY",
                "suggestedDocConfidenceScore": suggested_doc_confidence_score
                
            }
            status = "success"
        
        logger.info("[format_classification_response_node] Document Entry: %s", document_entry)
        
        elapsed_ms = (time.time() - start_time) * 1000
        total_processing_time = sum(state.get("node_timings", {}).values()) + elapsed_ms
        
        # Create final response structure
        final_response = {
            "bu":state.get("bu",""),
            "version":state.get("version",""),
            "documentsList": [document_entry],
            "status": status,
            "total_processing_time_ms": total_processing_time
        }
        
        node_timings = state.get("node_timings", {})
        node_timings["format_classification_response"] = elapsed_ms
        
        logger.info("[format_classification_response_node] Classification validation processing complete in %.2fms", 
                   total_processing_time)
        
        # Log complete response for debugging
        logger.info("[format_classification_response_node] FINAL CLASSIFICATION VALIDATION RESPONSE", extra={
            "final_response": final_response,
            "validation_status": is_valid,
            "total_processing_time_ms": total_processing_time
        })
        
        # Return the final response
        return {
            "final_response": final_response,
            "status": "success",
            "processing_time_ms": total_processing_time,
            "node_timings": node_timings,
            "validation_status": is_valid
        }
        
    except Exception as e:
        logger.error("[format_classification_response_node] Error formatting classification validation response: %s", str(e))
        return {
            "error": f"Classification validation response formatting failed: {str(e)}",
            "status": "error"
        }
