"""
Generic node functions for the LangGraph document processing workflow.

Each node is a function that takes the current state and returns
updated state fields. Nodes are composed into a graph in graph.py.
"""

import asyncio
from datetime import datetime
import json
import time
import logging
import os
from typing import Dict, Any

from models.input_schema import FieldDefinition
from services.document_extractor import DocumentExtractor
from services.gateway_redaction_service import GatewayRedactionService
from services.llm_service import LLMService
from services.config import AzureConfig
from prompts.extraction_prompt import EXTRACTION_PROMPT_TEMPLATE
from prompts.field_mapping import get_extraction_type, get_aliases
from utils import S3Helper, DynamoDBHelper
from prompts.system_prompts import Playground_System_Prompt
from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")

# Environment variables for config
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
PROMPTS_TABLE_NAME = os.environ['PROMPTS_TABLE_NAME']

dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)

async def generic_extract_text_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 1: Extract text from the document stored in S3.
    
    Args:
        state: Current processing state
        
    Returns:
    Updated state with extracted_text and extraction_metadata
    """
    start_time = time.time()
    logger.info("Generic flow started")
    logger.info("[generic_extract_text_node] Starting text extraction for document %s", state['document_id'])
    
    try:
        s3_helper = S3Helper(region_name=AWS_REGION)
        file_bytes = s3_helper.download_file(state["s3_bucket"], state["s3_key"])
        # Extract text from document
        doc_extractor = DocumentExtractor()
        extraction_result = await doc_extractor.extract_from_bytes(
            file_bytes,
            state["s3_key"].split('/')[-1]
        )

        logger.info("[generic_extract_text_node] TEXT EXTRACTION PAGE INFO", extra={
            "num_pages_extracted": len(extraction_result.get("pages", []))
        })

        extracted_text = json.dumps(extraction_result["pages"], indent=2)

        # Log page information availability
        pages_info = extraction_result.get("pages", [])
        logger.info("[generic_extract_text_node] PAGE STRUCTURE INFO", extra={
            "has_page_info": len(pages_info) > 0,
            "num_pages": len(pages_info),
            "passing_to_llm": "NO - only concatenated text"
        })
        
        elapsed_ms = (time.time() - start_time) * 1000
        # logger.info("[generic_extract_text_node] Extracted %d characters in %.2fms", len(extracted_text), elapsed_ms)
        logger.info("[generic_extract_text_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
            "characters_extracted": len(extracted_text)
        })
        logger.info(f"generic extract text node succeeded, generic extracted text : {extracted_text} ")
        
        return {
            "extracted_text": extracted_text,
            "extraction_metadata": {
                "text_length": len(extracted_text),
                "extraction_time_ms": elapsed_ms
            },
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "extract_text": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[generic_extract_text_node] Error extracting text: %s", str(e))
        return {
            "error": f"Text extraction failed: {str(e)}",
            "status": "error"
        }

async def generic_redact_pii_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 2: Redact PII from the extracted text using Gateway service.
    
    Args:
        state: Current processing state
        
    Returns:
        Updated state with redacted_text and redaction_result    """
    start_time = time.time()
    logger.info("[generic_redact_pii_node] Starting PII redaction for document %s", state['document_id'])
    
    try:
        logger.info("Generic Redaction Started")
        # Load Azure config
        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)

        gateway_service = GatewayRedactionService(config=config)
        extracted_text = state.get("extracted_text", "")
        decoded_text = extracted_text.encode().decode('unicode_escape')
        redaction_result = await gateway_service.redact_async(decoded_text)

        # Log redaction entity map
        entity_map = {token.token_id: token.original_value for token in redaction_result.tokens}
        logger.info("[generic_redact_pii_node] REDACTION ENTITY MAP", extra={"entity_map": entity_map})
        logger.info("Redaction Result : %s",redaction_result.redacted_text)
        
        elapsed_ms = (time.time() - start_time) * 1000
        # logger.info("[generic_redact_pii_node] Redacted %d tokens in %.2fms", len(redaction_result.tokens), elapsed_ms)
        logger.info("[generic_redact_pii_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })
        logger.info(f"Generic Redaction Succeeded, redacted text : {redaction_result.redacted_text}, redaction result : {redaction_result}")
        return {
            "redacted_text": redaction_result.redacted_text,
            "entity_map": entity_map,
            "redaction_result": redaction_result,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "redact_pii": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[generic_redact_pii_node] Error redacting PII: %s", str(e))
        logger.error("Generic Redaction Faced Error")
        return {
            "error": f"PII redaction failed: {str(e)}",
            "status": "error"
        }

async def generic_extract_fields_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 3: Extract structured fields from redacted text using LLM.
    
    Args:
        state: Current processing state
        
    Returns:
        Updated state with llm_response (fieldValuesList structure)
    """
    start_time = time.time()
    logger.info("[generic_extract_fields_node] Starting LLM field extraction for document %s", state['document_id'])
    
    try:
        logger.info("Generic Field Extraction Started")
       
        # Get document_id from state
        document_id = state.get("document_id", "")
        document_context = state.get("document_context")
        language_code = state.get("language_code")
        redacted_text = state.get("redacted_text", "")   
        client_prompt = state.get("client_prompt")
        if not redacted_text:
            raise ValueError("No redacted text available for field extraction")

        # Load DB prompt from DynamoDB (same pattern as classification_validation_nodes)
        try:
            prompt_item = dynamodb_helper.get_item(
                table_name=PROMPTS_TABLE_NAME,
                key={"prompt_id": "PLAYGROUND_PROMPT"}
            )
            db_prompt = prompt_item.get("PROMPT","")
            logger.info("[generic_extract_fields_node] DB prompt loaded from DynamoDB" if prompt_item else
                        "[generic_extract_fields_node] DB prompt not found in DynamoDB")
        except Exception as e:
            logger.warning("[generic_extract_fields_node] Failed to load DB prompt from DynamoDB: %s.", str(e))

        user_prompt = db_prompt
        logger.info("DB Prompt : %s",user_prompt)
        logger.info("Client Prompt : %s",client_prompt)
        
        # Add document ID and text to prompt
        user_prompt += f"Query : \n{client_prompt}"

        if not client_prompt:
            raise ValueError("Client prompt is required for field extraction but was not provided in input.")

        if language_code:
            user_prompt += f"\n\nDocument Language: {language_code}"
        if document_context:
            user_prompt += f"\n\nDocument Context: {document_context}"
        user_prompt += f"\n\nDocument text:\n---\n{redacted_text}\n---"
        logger.info("Playground's User Promot : %s",user_prompt)
        
        # Log the COMPLETE prompt as a single JSON entry in CloudWatch
        logger.info("[generic_extract_fields_node] COMPLETE PROMPT SENT TO LLM", extra={
            "complete_prompt": user_prompt,
            "document_id": document_id,
            "language_code": state.get("language_code"),
            "redacted_text_length": len(redacted_text)
        })
        
        # Load Azure config
        try:
            logger.info("[generic_extract_fields_node] Fetching Azure config from environment or Secrets Manager")
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            logger.info("[generic_extract_fields_node] Fetching Azure config from Secrets Manager")
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)

        # Call LLM
        llm_service = LLMService(config=config)
        llm_response_dict = await llm_service.chat_completion(
            messages=[
                {"role": "system", "content": Playground_System_Prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format="string",
            job_id=state.get("job_id"),
            purpose="Playground",
        )
        logger.info("LLM Response Dict : %s", llm_response_dict)

        # String response - store content directly without JSON parsing
        llm_response = llm_response_dict.get("content", "")

        # Log COMPLETE raw LLM response
        logger.info("[generic_extract_fields_node] COMPLETE LLM RESPONSE", extra={
            "complete_llm_response": llm_response,
            "response_length": len(llm_response)
        })
        
        elapsed_ms = (time.time() - start_time) * 1000
        logger.info("[generic_extract_fields_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })
        logger.info(f"Generic Field Extraction Succeeded, llm response : {llm_response}")
        return {
            "llm_response": llm_response,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "extract_fields": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("Generic Field Extraction Faced Error")
        logger.error("[generic_extract_fields_node] Error extracting fields: %s", str(e))
        return {
            "error": f"Field extraction failed: {str(e)}",
            "status" : "error"
        }


async def generic_unmask_values_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 4: Unmask PII tokens in extracted field values.
    
    Args:
        state: Current processing state
        
    Returns:
        Updated state with unmasked_response
    """
    start_time = time.time()
    logger.info("[generic_unmask_values_node] Starting value unmasking for document %s", state['document_id'])
    
    try:
        entity_map = state["entity_map"]
        llm_response = state["llm_response"]
        
        # Deep copy the response to avoid mutating original
        import copy
        unmasked_response = copy.deepcopy(llm_response)
        
        def unmasking(response):
            if isinstance(response,dict):
                for i,j in response.items():
                    response[i] = unmasking(j)
                return response

            elif isinstance(response,str):
                unmasked = response

                for token_id,original in entity_map.items():
                    unmasked = unmasked.replace(token_id ,original)
                return unmasked
            
            elif isinstance(response,list):
                return [unmasking(i) for i in response]
            
            else:
                return response
            
        unmasked_response = unmasking(unmasked_response)
            

        
        elapsed_ms = (time.time() - start_time) * 1000
        logger.info("[generic_unmask_values_node] Unmasked values in %.2fms", elapsed_ms)
        
        return {
            "unmasked_response": unmasked_response,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "unmask_values": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[generic_unmask_values_node] Error unmasking values: %s", str(e))
        return {
            "error": f"Value unmasking failed: {str(e)}",
            "status": "error"
        }

async def generic_format_response_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 5: Format the final response as ExtractionResponse.
      Args:
        state: Current processing state
        
    Returns:
        Updated state with final_response and status="success"
    """
    start_time = time.time()
    logger.info("[generic_format_response_node] Formatting final response for document %s", state['document_id'])
    logger.info("Generic Response Formating Started")
    
    try:
    
        # Create final response - use request_identifier from input_schema (not job_id)
        final_response = state["unmasked_response"]
        
        elapsed_ms = (time.time() - start_time) * 1000
        total_time = sum(state.get("node_timings", {}).values()) + elapsed_ms
        
        logger.info("[generic_format_response_node] Formatted response in %.2fms (total: %.2fms)", elapsed_ms, total_time)
        logger.info(f"Generic Response Formating Succeeded, final response : {final_response}")
        return {
            "bu": state.get("bu"),
            "version": state.get("version"),
            "final_response": final_response,
            "status": "success",
            "processing_time_ms": total_time,
            "node_timings": {
                **(state.get("node_timings") or {}),
                "format_response": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[generic_format_response_node] Error formatting response: %s", str(e))
        logger.error("Generic Response Formating Faced Error")
        return {
            "error": f"Response formatting failed: {str(e)}",
            "status": "error"
        }


def _fix_document_ids(
    llm_response: Dict[str, Any],
    correct_document_id: str
) -> Dict[str, Any]:
    """
    Fix all documentIds in LLM response to use the correct value.
    LLM often generates random UUIDs instead of using the provided documentId.
    
    Args:
        llm_response: LLM response with fieldValuesList
        correct_document_id: The correct documentId from input
        
    Returns:
        Updated llm_response with corrected documentIds
    """
    for field_item in llm_response.get("fieldValuesList", []):
        for field_value in field_item.get("fieldValues", []):
            # Overwrite whatever documentId the LLM returned
            field_value["documentId"] = correct_document_id
    
    return llm_response


def _ensure_all_fields_present(
    llm_response: Dict[str, Any],
    field_list: list,
    document_id: str
) -> Dict[str, Any]:
    """
    Ensure all requested fields are present in LLM response.
    Add missing fields with "NA" value.
    
    Args:
        llm_response: LLM response with fieldValuesList
        field_list: List of Field objects
        document_id: Document identifier
        
    Returns:
        Updated llm_response with all fields present
    """
    existing_field_keys = {
        item["fieldKey"] for item in llm_response.get("fieldValuesList", [])
    }
    
    for field in field_list:
        if (field.fieldKey) not in existing_field_keys:
            llm_response.setdefault("fieldValuesList", []).append({
                "fieldKey": field.fieldKey,
                "fieldValues": [{
                    "documentId": document_id,
                    "retrievedValue": "NA",
                    "confidenceScore": "",
                    "pageNumber": "",
                    "sectionName": ""
                }]
            })
    
    return llm_response




