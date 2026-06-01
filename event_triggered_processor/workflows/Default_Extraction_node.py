"""
Generic Extraction Nodes - Text-based Document Processing
Reuses existing nodes from workflows/nodes.py with ProcessingState from state.py.

Flow: Extract Text → Redact PII → Classification →  Unmask Values → Format Response

These are simple wrapper nodes that call the base nodes from nodes.py.
Similar pattern to WelcomePack_nodes.py.
"""
from typing import Dict, Any
import json
import time
import os
import re 
from aws_lambda_powertools import Logger

from workflows.state import ProcessingState
from workflows.nodes import (
    extract_text_node,
    redact_pii_node,
    unmask_values_node,
    format_response_node
)

from services.llm_service import LLMService
from services.config import AzureConfig
from utils import DynamoDBHelper

logger = Logger(service="event-processor-v3-langgraph")

# Environment variables
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
PROMPTS_TABLE_NAME = os.environ['PROMPTS_TABLE_NAME']

dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)


# ============================================================================
# GENERIC EXTRACTION NODES (Wrappers around base nodes from nodes.py)
# ============================================================================

async def default_extract_text_node(state: ProcessingState) -> ProcessingState:
    """
    Generic text extraction node - wraps extract_text_node from nodes.py.
    
    Args:
        state: Current ProcessingState
        
    Returns:
        Updated ProcessingState with extracted_text
    """
    start_time = time.time()

    logger.info("[generic_extract_text_node] Starting text extraction", extra={
        "document_id": state.get("document_id"),
        "s3_key": state.get("s3_key")
    })
    
    # Call base extraction node
    result = await extract_text_node(state)
    
    logger.info("[generic_extract_text_node] Text extraction completed", extra={
        "document_id": state.get("document_id"),
        "text_length": len(result.get("extracted_text", ""))
    })
    logger.info("[generic_extract_text_node] Extracted text preview", extra={
        "document_id": state.get("document_id"),
        "extracted_text_preview": result.get("extracted_text", "")[:500]
    })
    elapsed_ms = (time.time() - start_time) * 1000
    logger.info("[default_extract_text_node] Node completed", extra={
        "node_execution_time_ms": elapsed_ms,
        "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
    })

    return result


async def default_redact_pii_node(state: ProcessingState) -> ProcessingState:
    """
    Generic PII redaction node - wraps redact_pii_node from nodes.py.
    
    Args:
        state: Current ProcessingState
        
    Returns:
        Updated ProcessingState with redacted_text and redaction_result
    """
    start_time = time.time()

    logger.info("[generic_redact_pii_node] Starting PII redaction", extra={
        "document_id": state.get("document_id")
    })
    
    # Call base redaction node
    result = await redact_pii_node(state)
    
    logger.info("[generic_redact_pii_node] PII redaction completed", extra={
        "document_id": state.get("document_id"),
        "redacted_text_length":(result.get("redacted_text", "")),
        
    })
    logger.info(f"Redacted text is {result.get('redacted_text', '')}")
    elapsed_ms = (time.time() - start_time) * 1000
    logger.info("[default_redact_pii_node] Node completed", extra={
        "node_execution_time_ms": elapsed_ms,
        "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
    })
    return result


async def default_LLM_node(state: ProcessingState) -> ProcessingState:
    """
    Generic LLM field extraction node - uses DynamoDB prompt with extracted_text, document_context, and field_list.
    Returns output in the same structure as contract extraction (fieldValuesList).
    """
    import json
    import time

    start_time = time.time()
    logger.info("[generic_extract_fields_node] ========== STARTING GENERIC LLM EXTRACTION ==========")
    logger.info("[generic_extract_fields_node] Starting field extraction", extra={
        "document_id": state.get("document_id"),
        "has_document_context": "document_context" in state
    })

    try:
        redacted_text = state.get("redacted_text", "")
        extracted_text = state.get("extracted_text", "")
        document_context = state.get("document_context", "")
        field_list = state.get("field_list", [])
        client_prompt = state.get("client_prompt")

        logger.info("[generic_extract_fields_node] Input validation", extra={
            "has_redacted_text": bool(redacted_text),
            "redacted_text_length": len(redacted_text) if redacted_text else 0,
            "has_document_context": bool(document_context),
            "document_context_length": len(document_context) if document_context else 0,
            "has_client_prompt": bool(client_prompt),
            "field_list_count": len(field_list)
        })

        if not redacted_text:
            error_msg = "No redacted text available for LLM extraction"
            logger.error("[generic_extract_fields_node] %s", error_msg)
            return {
                **state,
                "error": error_msg,
                "status": "error"
            }

        # Load prompt template
        if client_prompt:
            logger.info("[generic_extract_fields_node] Using client-provided prompt")
            prompt_template = client_prompt
        else:
            logger.info("[generic_extract_fields_node] Loading prompt from DynamoDB", extra={
                "table_name": PROMPTS_TABLE_NAME,
                "prompt_id": "GenericExtraction_prompt"
            })
            try:
                prompt_item = dynamodb_helper.get_item(
                    table_name=PROMPTS_TABLE_NAME,
                    key={"prompt_id": "GenericExtraction_prompt"}
                )
                if not prompt_item:
                    error_msg = "GenericExtraction_prompt not found in DynamoDB"
                    logger.error("[generic_extract_fields_node] %s", error_msg)
                    return {
                        **state,
                        "error": error_msg,
                        "status": "error"
                    }
                if "PROMPT" not in prompt_item:
                    error_msg = "PROMPT field missing in GenericExtraction_prompt item"
                    logger.error("[generic_extract_fields_node] %s. Available keys: %s",
                                 error_msg, list(prompt_item.keys()))
                    return {
                        **state,
                        "error": error_msg,
                        "status": "error"
                    }
                prompt_template = prompt_item["PROMPT"]
                if not prompt_template:
                    error_msg = "GenericExtraction_prompt is empty"
                    logger.error("[generic_extract_fields_node] %s", error_msg)
                    return {
                        **state,
                        "error": error_msg,
                        "status": "error"
                    }
                logger.info("[generic_extract_fields_node] ✅ Loaded prompt successfully", extra={
                    "prompt_length": len(prompt_template),
                    "prompt_preview": prompt_template[:200]
                })
            except Exception as e:
                error_msg = f"Error loading GenericExtraction_prompt: {str(e)}"
                logger.error("[generic_extract_fields_node] %s", error_msg, exc_info=True)
                return {
                    **state,
                    "error": error_msg,
                    "status": "error"
                }

        # Format prompt with extracted_text, document_context, and field_list
        logger.info("[generic_extract_fields_node] Formatting prompt template")
        try:
            format_args = {
                "extracted_text": redacted_text[:8000],  # Limit for token management
                "document_context": document_context,
                "field_list": json.dumps(field_list, ensure_ascii=False)
            }
            logger.info("[generic_extract_fields_node] Format arguments prepared", extra={
                "format_args_keys": list(format_args.keys()),
                "extracted_text_length": len(format_args["extracted_text"]),
                "field_list_length": len(format_args["field_list"])
            })
            extraction_prompt = prompt_template.format(**format_args)
            logger.info("[generic_extract_fields_node] ✅ Prompt formatted successfully", extra={
                "final_prompt_length": len(extraction_prompt),
                "final_prompt_preview": extraction_prompt[:300]
            })
        except KeyError as ke:
            error_msg = f"Prompt template missing required placeholder: {ke}"
            logger.error("[generic_extract_fields_node] %s", error_msg, extra={
                "missing_placeholder": str(ke),
                "available_args": list(format_args.keys()),
                "prompt_template_preview": prompt_template[:300]
            })
            return {
                **state,
                "error": error_msg,
                "status": "error"
            }
        except Exception as e:
            error_msg = f"Error formatting prompt: {str(e)}"
            logger.error("[generic_extract_fields_node] %s", error_msg, exc_info=True)
            return {
                **state,
                "error": error_msg,
                "status": "error"
            }

        # Load Azure config for LLM service
        logger.info("[generic_extract_fields_node] Loading Azure configuration")
        try:
            config = AzureConfig.from_env()
            logger.info("[generic_extract_fields_node] ✅ Loaded config from environment")
        except (ValueError, KeyError):
            logger.info("[generic_extract_fields_node] Environment config not available, loading from Secrets Manager")
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
            logger.info("[generic_extract_fields_node] ✅ Loaded config from Secrets Manager")

        # Call LLM for extraction
        logger.info("[generic_extract_fields_node] Calling LLM service", extra={
            "max_tokens": 2000,
            "temperature": 0.1,
            "response_format": "json_object"
        })

        llm_service = LLMService(config=config)
        llm_response = await llm_service.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are a document data extraction assistant. Extract the requested information from the document text based on the provided context and return valid JSON."
                },
                {
                    "role": "user",
                    "content": extraction_prompt
                }
            ],
            max_tokens=2000,
            temperature=0.1,
            response_format={"type": "json_object"}
        )

        # Parse LLM response
        logger.info("[generic_extract_fields_node] Parsing LLM response", extra={
            "llm_response_type": type(llm_response).__name__,
            "llm_response_keys": list(llm_response.keys()) if isinstance(llm_response, dict) else [],
            "llm_response_preview": str(llm_response)[:500]
        })

        if isinstance(llm_response, dict):
            llm_content = llm_response.get("content", "")
            logger.info("[generic_extract_fields_node] Extracted content from dict response")
        else:
            llm_content = str(llm_response)
            logger.info("[generic_extract_fields_node] Converted response to string")

        # Parse JSON response
        try:
            if isinstance(llm_content, str):
                # Remove code block markers if present
                llm_content_clean = re.sub(r"^```(?:json)?|```$", "", llm_content.strip(), flags=re.MULTILINE).strip()
                extracted_data = json.loads(llm_content_clean)
            else:
                extracted_data = llm_content

            logger.info("[generic_extract_fields_node] ✅ Successfully parsed JSON response", extra={
                "extracted_keys": list(extracted_data.keys()) if isinstance(extracted_data, dict) else []
            })

        except json.JSONDecodeError as je:
            error_msg = f"Failed to parse LLM response as JSON: {str(je)}"
            logger.error("[generic_extract_fields_node] %s", error_msg, extra={
                "llm_content_preview": str(llm_content)[:500]
            })
            return {
                **state,
                "error": error_msg,
                "status": "error"
            }

        # Validate response structure
        if not isinstance(extracted_data, dict):
            error_msg = f"LLM response is not a dictionary: {type(extracted_data)}"
            logger.error("[generic_extract_fields_node] %s", error_msg)
            return {
                **state,
                "error": error_msg,
                "status": "error"
            }

        # Ensure fieldValuesList exists (for compatibility with contract extraction)
        if "fieldValuesList" not in extracted_data:
            logger.warning("[generic_extract_fields_node] fieldValuesList missing, wrapping response")
            extracted_data = {"fieldValuesList": [extracted_data]}

        elapsed_ms = (time.time() - start_time) * 1000

        logger.info("[generic_extract_fields_node] ========== GENERIC LLM EXTRACTION COMPLETE ==========")
        logger.info("[generic_extract_fields_node] Extraction summary", extra={
            "document_id": state.get("document_id"),
            "fields_extracted": len(extracted_data.get("fieldValuesList", [])),
            "processing_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),

        })

        # Update state with LLM response
        return {
            **state,
            "llm_response": extracted_data,
            "node_timings": {
                **(state.get("node_timings") or {}),
                "generic_extract_fields": elapsed_ms
            }
        }

    except Exception as e:
        error_msg = f"Generic field extraction failed: {str(e)}"
        logger.error("[generic_extract_fields_node] Unexpected error: %s", error_msg, exc_info=True, extra={
            "error_type": type(e).__name__,
            "error_details": str(e)
        })
        return {
            **state,
            "error": error_msg,
            "status": "error"
        }



async def default_unmask_values_node(state: ProcessingState) -> ProcessingState:
    """
    Generic unmask node - wraps unmask_values_node from nodes.py.
    
    Args:
        state: Current ProcessingState
        
    Returns:
        Updated ProcessingState with unmasked_response
    """
    start_time = time.time()
    logger.info("[generic_unmask_values_node] Starting value unmasking", extra={
        "document_id": state.get("document_id")
    })
    logger.info("[generic_unmask_values_node] State received in unmask node", extra={
    "document_id": state.get("document_id"),
    "has_llm_response": "llm_response" in state,
    "llm_response_preview": str(state.get("llm_response", ""))[:300],
    "has_redaction_result": "redaction_result" in state,
    
})
    # Call base unmask node
    result = await unmask_values_node(state)
    
    logger.info("[generic_unmask_values_node] Unmasking completed", extra={
        "document_id": state.get("document_id")
    })
    logger.info("[generic_unmask_values_node] Unmask node result", extra={
    "document_id": state.get("document_id"),
    "result_preview": str(result)[:1000]  # limit to 1000 chars for readability
})
    elapsed_ms = (time.time() - start_time) * 1000
    logger.info("[generic_unmask_values_node] Unmask node completed", extra={
        "document_id": state.get("document_id"),
        "node_execution_time_ms": elapsed_ms,
        "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
    })
    return result


async def default_format_response_node(state: ProcessingState) -> ProcessingState:
    """
    Formats the final extraction response for generic text extraction only.
    Calculates processing time using node_timings.
    """
    import time
    start_time = time.time()

    # Extract variables from state
    document_type = "default"
    request_identifier = state.get("request_identifier")
    document_context = state.get("document_context")
    job_id = state.get("job_id")
    node_timings = state.get("node_timings", {}) 
    detected_result = (
        state.get("unmasked_response")
        or state.get("llm_response") 
        or {}
    )

    # Calculate elapsed time for this node and total processing time
    elapsed_ms = (time.time() - start_time) * 1000
    total_processing_time = sum(node_timings.values()) + elapsed_ms

    # Handle Default Text Extraction
    if document_type == 'default' and detected_result:
        logger.info("📄 Compiling Default TEXT extraction result")
        field_values_list = detected_result.get("fieldValuesList", [])
        extracted_fields = {}
        for item in field_values_list:
            if "fieldKey" in item and "fieldValues" in item:
                values = [fv.get("retrievedValue") for fv in item["fieldValues"] if "retrievedValue" in fv]
                extracted_fields[item["fieldKey"]] = values[0] if len(values) == 1 else values
            else:
                extracted_fields.update(item)
        logger.info("Extracted fields dict", extra={"extracted_fields": extracted_fields})
        compiled_result = {
            "messageTypeVersion": "1.0",
            "requestIdentifier": request_identifier,
            "status": "success",
            "extractionType": "text",
            "extractedFields": extracted_fields,
            "metadata": detected_result.get("metadata", {}),
            "processingTimeMs": total_processing_time,
            "documentContext": document_context
        }
        logger.info("✅ Generic TEXT extraction compiled", extra={
            "job_id": job_id,
            "fields_count": len(compiled_result["extractedFields"]),
            "processing_time_ms": total_processing_time
        })
        node_timings["format_response"] = elapsed_ms
        return {
            "final_response": compiled_result,
            "status": "success",
            "processing_time_ms": total_processing_time,
            "node_timings": node_timings
        }

    # If nothing matched, return error
    logger.error("[default_format_response_node] No valid extraction result found for formatting.")
    logger.error("[default_format_response_node] State at error:", extra={
        "node_execution_time_ms": elapsed_ms,
        "node_execution_time_seconds": round(elapsed_ms / 1000, 2),  
    })
    return {
        **state,
        "error": "No valid extraction result found for formatting.",
        "status": "error"
    }


# Export nodes
__all__ = [
    "default_extract_text_node",
    "default_redact_pii_node",
    "default_LLM_node",
    "default_unmask_values_node",
    "default_format_response_node"
]