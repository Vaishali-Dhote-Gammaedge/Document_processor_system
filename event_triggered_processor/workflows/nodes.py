"""
Node functions for the LangGraph document processing workflow.

Each node is a function that takes the current state and returns
updated state fields. Nodes are composed into a graph in graph.py.
"""

import asyncio
from datetime import datetime
import io
import json
import re
import time
import traceback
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
from prompts.grid_prompt import RawTextToLLM_GRID_PROMPT, RawTextToLLM_GRID_PROMPT_SIMPLE
from prompts.system_prompts import Contract_System_Prompt, RawTextToLLM_System_Prompt


from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")

# Environment variables for config
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
PROMPTS_TABLE_NAME = os.environ['PROMPTS_TABLE_NAME']

dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)

# Prompt IDs when metaData=True  (LLM returns pageNumber, sectionName, confidenceScore)
VERSION_TO_PROMPT_MAP_WITH_METADATA = {
    "0": "RawTextToLLM_PROMPT_with_metaData",
    "6": "Contract_with_metaData",
    "1": "RawTextToLLM_PROMPT_with_metaData",
}
# Prompt IDs when metaData=False (LLM returns flat field/value only)
VERSION_TO_PROMPT_MAP_WITHOUT_METADATA = {
    "0": "RawTextToLLM_PROMPT_without_metaData",
    "6": "Contract_without_metaData",
    "1": "RawTextToLLM_PROMPT_without_metaData",
}
VERSION_TO_SYSTEM_PROMPT_MAP = {
    "0": RawTextToLLM_System_Prompt,
    "6": Contract_System_Prompt,
    "1": RawTextToLLM_System_Prompt,
}
async def extract_text_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 1: Extract text from the document stored in S3.
    
    Args:
        state: Current processing state
        
    Returns:
    Updated state with extracted_text and extraction_metadata
    """
    start_time = time.time()
    logger.info("[extract_text_node] Starting text extraction for document %s", state['document_id'])
    
    try:
        s3_helper = S3Helper(region_name=AWS_REGION)
        file_bytes = s3_helper.download_file(state["s3_bucket"], state["s3_key"])
        # Extract text from document
        # Use markdown extraction (pymupdf4llm) when gridList is present to preserve table structure
        # Other versions: use pymupdf4llm markdown when gridList present, else pdfplumber plain text
        version = state.get("version", "")
        use_markdown = bool(state.get("gridlist"))
        force_azure_ocr = version == "6"
        doc_extractor = DocumentExtractor()
        extraction_result = await doc_extractor.extract_from_bytes(
            file_bytes,
            state["s3_key"].split('/')[-1],
            s3_bucket=state["s3_bucket"],
            s3_key=state["s3_key"],
            use_markdown=use_markdown,
            force_azure_ocr=force_azure_ocr           
        )
        logger.info(f"Textract client region: {AWS_REGION}")
        logger.info("[extract_text_node] TEXT EXTRACTION PAGE INFO", extra={
            "num_pages_extracted": len(extraction_result.get("pages", []))
        })

        extracted_text = json.dumps(extraction_result["pages"], indent=2)

        # Log page information availability
        pages_info = extraction_result.get("pages", [])
        logger.info("[extract_text_node] PAGE STRUCTURE INFO", extra={
            "has_page_info": len(pages_info) > 0,
            "num_pages": len(pages_info),
            "passing_to_llm": "NO - only concatenated text"
        })
        
        elapsed_ms = (time.time() - start_time) * 1000
        # logger.info("[extract_text_node] Extracted %d characters in %.2fms", len(extracted_text), elapsed_ms)
        logger.info("[extract_text_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
            "characters_extracted": len(extracted_text)
        })
        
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
        logger.error("[extract_text_node] Error extracting text: %s", str(e))
        return {
            "error": f"Text extraction failed: {str(e)}",
            "status": "error"
        }


async def redact_pii_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 2: Redact PII from the extracted text using Gateway service.
    
    Args:
        state: Current processing state
        
    Returns:
        Updated state with redacted_text and redaction_result    """
    start_time = time.time()
    logger.info("[redact_pii_node] Starting PII redaction for document %s", state['document_id'])
    
    try:
        # Load Azure config
        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        gateway_service = GatewayRedactionService(config=config)
        extracted_text = state.get("extracted_text", "")
        decoded_text = extracted_text.encode().decode('unicode_escape')
        redaction_result = await gateway_service.redact_async(decoded_text)
        logger.info("Redaction Result : %s",redaction_result)

        # Log redaction entity map
        entity_map = {token.token_id: token.original_value for token in redaction_result.tokens}
        logger.info("[redact_pii_node] REDACTION ENTITY MAP", extra={"entity_map": entity_map})
        
        elapsed_ms = (time.time() - start_time) * 1000
        # logger.info("[redact_pii_node] Redacted %d tokens in %.2fms", len(redaction_result.tokens), elapsed_ms)
        logger.info("[redact_pii_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
            "entities_redacted": len(redaction_result.tokens)
        })
        return {
            "redacted_text": redaction_result.redacted_text,
            "redaction_result": redaction_result,
            "entity_map": entity_map,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "redact_pii": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[redact_pii_node] Error redacting PII: %s", str(e))
        return {
            "error": f"PII redaction failed: {str(e)}",
            "status": "error"
        }


async def extract_fields_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 4: Extract structured fields from redacted text using LLM.
    
    Args:
        state: Current processing state
        
    Returns:
        Updated state with llm_response (fieldValuesList structure)
    """
    start_time = time.time()
    logger.info("[extract_fields_node] Starting LLM field extraction for document %s", state['document_id'])
    
    try:
        # Get file categorization
        version = state.get("version")
        meta_data = state.get("meta_data", False) or False
        
        # Convert field_list dicts to FieldDefinition objects
        field_objects = [FieldDefinition(**field_dict) for field_dict in state["field_list"]]
        
        # Build fieldName → fieldKey map for post-LLM remapping (contract flow)
        field_name_to_key = {
            field.fieldName: field.fieldKey for field in field_objects
        }
        # Prepare field instructions for prompt with extraction type and aliases (like their working code)
        field_instructions = []
        for field in field_objects:
            # Send fieldName only; fieldKey remapped post-LLM
            instruction = f"""
                FieldName: "{field.fieldName}"
                    - fieldType: {field.fieldType}"""
            if field.fieldContext:  #  Attribute access
                instruction += f"\n- fieldContext: {field.fieldContext}"  #  Attribute access
            field_instructions.append(instruction)
        
        # Join all field instructions
        field_instructions_str = "\n".join(field_instructions)
        
        fields_list = ", ".join([f'"{field.fieldName}"' for field in field_objects])

        # Build grid-related format variables (empty strings when no grids requested)
        grid_list = state.get("gridlist", [])
        grid_definitions = ""
        _example_parts = []
        logger.info("[extract_fields_node] gridlist from state", extra={"gridlist_count": len(grid_list), "gridlist_keys": [g.get('gridKey') for g in grid_list]})
        if grid_list:
            for grid in grid_list:
                grid_key = grid.get('gridKey', '')
                grid_name = grid.get('gridName', grid_key)
                grid_definitions += f'  "{grid_key}" ({grid_name})'
                grid_context = grid.get('gridContext', '')
                logger.info("[extract_fields_node] Found grid context", extra={"grid_key": grid_key, "grid_context": grid_context})
                if grid_context:
                    grid_definitions += f" [gridContext: {grid_context}]"
                grid_fields = grid.get('fieldList', [])
                if grid_fields:
                    grid_definitions += f"  \"{grid_key}\" ({grid_name}):\n"
                    for gf in grid_fields:
                        fk = gf.get('fieldKey', '')
                        fn = gf.get('fieldName', fk)
                        ft = gf.get('fieldType', '')
                        fc = gf.get('fieldContext', '')
                        line = f'  - fieldName="{fn}" (fieldType={ft})'  # fieldKey hidden from LLM; remapped after response
                        if fc:
                            line += f": [fieldContext: {fc}]"
                        grid_definitions += line + "\n"

            for _g in grid_list:
                _gk = _g.get('gridKey', 'gridKey')
                _gfname_map = {f.get('fieldKey', ''): f.get('fieldName', f.get('fieldKey', '')) for f in _g.get('fieldList', [])}
                _gf = [f.get('fieldKey', '') for f in _g.get('fieldList', [])][:2]
                _row = ', '.join(f'"{_gfname_map.get(fk, fk)}": "value"' for fk in _gf)  # fieldName only
                if meta_data:
                    _example_parts.append(f'"{_gk}": [{{"p": "1", "s": "Section", "c": "1", {_row}}}]')
                else:
                    _example_parts.append(f'"{_gk}": [{{{_row}}}]')

        # Get document_id from state
        document_id = state.get("document_id", "")
        
        redacted_text = state.get("redacted_text", "")   
        if not redacted_text:
            raise ValueError("No redacted text available for field extraction")
        
        


        if not version:
            raise ValueError("Missing 'version' after classifier")

        # Select prompt map based on metaData flag
        prompt_map = VERSION_TO_PROMPT_MAP_WITH_METADATA if meta_data else VERSION_TO_PROMPT_MAP_WITHOUT_METADATA
        prompt_id = prompt_map.get(version)
        logger.info("[extract_fields_node] metaData=%s → prompt_id=%s", meta_data, prompt_id)

        if not prompt_id:
            supported = ", ".join(sorted(prompt_map.keys()))
            raise ValueError(
                f"Unknown category '{version}'. "
                f"Supported categories: {supported}"
            )

        logger.info(f"[extract_fields_node] Category '{version}' → Prompt ID '{prompt_id}'")

        # ====== FETCH PROMPT FROM DYNAMODB ======
        try:
            item = dynamodb_helper.get_item(
                table_name=PROMPTS_TABLE_NAME,
                key={"prompt_id": prompt_id}
            )

            if not item:
                error_msg = f"Prompt '{prompt_id}' not found in DynamoDB"
                logger.error(error_msg)
                raise ValueError(error_msg)

            PROMPT_TEMPLATE = item.get("PROMPT", None)

            if not PROMPT_TEMPLATE:
                error_msg = f"'PROMPT' field missing for '{prompt_id}'. Keys: {list(item.keys())}"
                logger.error(error_msg)
                raise ValueError(error_msg)

            logger.info(
                f"Loaded prompt '{prompt_id}' successfully",
                extra={"prompt_id": prompt_id, "prompt_length": len(PROMPT_TEMPLATE)}
            )

        except ValueError:
            raise
        except Exception as e:
            error_msg = f"Unexpected DynamoDB error for prompt '{prompt_id}': {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise RuntimeError(error_msg) from e

        #Fetching document context from state if available
        document_context = state.get("document_context", "")
        field_list_language_code = state.get("fieldListLanguageCode","") 
        logger.info("field_list_language_code : %s",field_list_language_code)
        user_prompt_template = PROMPT_TEMPLATE.format(
            language_code=state.get("language_code", "en"),
            field_list_language_code=field_list_language_code,
            num_documents=1,
            fields_list=fields_list,
            field_instructions=field_instructions_str,
            document_context=document_context,
            grid_definitions=grid_definitions,
            grid_example=', '.join(_example_parts),
            all_grid_keys=', '.join(repr(g.get('gridKey', '')) for g in grid_list)
        )
        if not grid_list or grid_list == []:
           user_prompt = user_prompt_template
        elif grid_list:
            grid_prompt_template = RawTextToLLM_GRID_PROMPT if meta_data else RawTextToLLM_GRID_PROMPT_SIMPLE
            grid_prompt = grid_prompt_template.format(
            language_code=state.get("language_code", "en"),
            field_list_language_code=field_list_language_code,
            num_documents=1,
            fields_list=fields_list,
            field_instructions=field_instructions_str,
            document_context=document_context,
            grid_definitions=grid_definitions,
            grid_example=', '.join(_example_parts),
            all_grid_keys=', '.join(repr(g.get('gridKey', '')) for g in grid_list)
        )
            user_prompt = f"<|{user_prompt_template}|>\n{grid_prompt}"

        logger.info("[extract_fields_node] Document Context : %s", document_context)

        # Add document ID and text to prompt
        user_prompt += f"\n\n**Document ID to use in response: {document_id}**"
        user_prompt += f"\n\nDocument text:\n---\n{redacted_text}\n---"
        
        # Log the COMPLETE prompt as a single JSON entry in CloudWatch
        logger.info("[extract_fields_node] COMPLETE PROMPT SENT TO LLM", extra={
            "complete_prompt": user_prompt,
            "document_id": document_id,
            "language_code": state.get("language_code"),
            "num_fields": len(field_objects),
            "prompt_length": len(user_prompt),
            "redacted_text_length": len(redacted_text)
        })
        
        # Load Azure config
        try:
            logger.info("[extract_fields_node] Fetching Azure config from environment or Secrets Manager")
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            logger.info("[extract_fields_node] Fetching Azure config from Secrets Manager")
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)

          # System prompt
        system_prompt = VERSION_TO_SYSTEM_PROMPT_MAP.get(version, Contract_System_Prompt)
        
        # Log system prompt
        logger.info("[extract_fields_node] SYSTEM PROMPT:", extra={"system_prompt": system_prompt})
        
        # Call LLM
        llm_service = LLMService(config=config)
        llm_response_dict = await llm_service.chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format="json_object",
            job_id=state.get("job_id"),
            purpose="Contract" if version == "6" else "RawTextToLLM",
        )
        logger.info("[extract_fields_node] LLM Response : %s", llm_response_dict)
          # Parse JSON response from the content field
        import json
        llm_response_text = llm_response_dict.get("content", "{}")
        llm_response = json.loads(llm_response_text)
        
        # Remap fieldName → fieldKey when:
        #   - versions 1, 6 always (LLM instructed to return fieldName only)
        #   - any version with metaData=True (rich prompt instructs LLM to return fieldName)
        llm_response = _remap_fieldname_to_fieldkey(llm_response, field_name_to_key)
        logger.info("[extract_fields_node] LLM Response after remapping field names : %s", llm_response)
        # Extract compact grid data from LLM response and transform into full gridValuesList structure
        if grid_list:
            if meta_data:
                # metaData=True: LLM returns grid rows at top-level keys with p/s/c fields
                grid_keys = {g.get('gridKey', '') for g in grid_list}
                llm_keys_lower = {k.lower(): k for k in llm_response.keys()}
                raw_grids = {}
                for gk in grid_keys:
                    matched_llm_key = llm_keys_lower.get(gk.lower())
                    if matched_llm_key is not None:
                        raw_grids[gk] = llm_response[matched_llm_key]
                logger.info("[extract_fields_node] GRID MATCHING DEBUG (meta_data=True)", extra={
                    "expected_grid_keys": list(grid_keys),
                    "llm_response_keys": list(llm_response.keys()),
                    "matched_raw_grids": {k: type(v).__name__ for k, v in raw_grids.items()}
                })
                # Remove matched raw keys before building gridValuesList
                for gk in grid_keys:
                    matched_llm_key = llm_keys_lower.get(gk.lower())
                    if matched_llm_key:
                        llm_response.pop(matched_llm_key, None)
                if raw_grids:
                    llm_response["gridValuesList"] = _build_grid_values_list(raw_grids, grid_list, document_id)
                else:
                    logger.warning("[extract_fields_node] No compact grid data found in LLM response (meta_data=True).")
                    if "gridValuesList" not in llm_response:
                        llm_response["gridValuesList"] = []
            else:
                # metaData=False: LLM nests all grids under 'gridValuesList' key (simple/no p/s/c)
                raw_grid_obj = llm_response.pop("gridValuesList", None)
                if isinstance(raw_grid_obj, dict) and raw_grid_obj:
                    grid_key_map = {g.get('gridKey', '').lower(): g.get('gridKey', '') for g in grid_list}
                    raw_grids = {}
                    for llm_gk, rows in raw_grid_obj.items():
                        matched = grid_key_map.get(llm_gk.lower())
                        if matched:
                            raw_grids[matched] = rows
                    logger.info("[extract_fields_node] GRID MATCHING DEBUG (meta_data=False)", extra={
                        "expected_grid_keys": [g.get('gridKey') for g in grid_list],
                        "llm_gridValuesList_keys": list(raw_grid_obj.keys()),
                        "matched_raw_grids": list(raw_grids.keys())
                    })
                    llm_response["gridValuesList"] = _build_grid_values_list_simple(raw_grids, grid_list, document_id)
                else:
                    logger.warning("[extract_fields_node] gridValuesList missing or not a dict in LLM response — falling back to top-level key matching")
                    grid_keys = {g.get('gridKey', '') for g in grid_list}
                    llm_keys_lower = {k.lower(): k for k in llm_response.keys()}
                    raw_grids = {}
                    for gk in grid_keys:
                        matched_llm_key = llm_keys_lower.get(gk.lower())
                        if matched_llm_key is not None:
                            raw_grids[gk] = llm_response[matched_llm_key]
                    for gk in grid_keys:
                        matched_llm_key = llm_keys_lower.get(gk.lower())
                        if matched_llm_key:
                            llm_response.pop(matched_llm_key, None)
                    if raw_grids:
                        llm_response["gridValuesList"] = _build_grid_values_list_simple(raw_grids, grid_list, document_id)
                    else:
                        llm_response["gridValuesList"] = []

        # ── Normalize flat LLM output → fieldValuesList ──────────────────────
        # The LLM sometimes returns {"fieldKey": "value"} instead of the full
        # fieldValuesList structure.  Convert it here so all downstream code
        # (unmask, format, ensure_all_fields) can rely on fieldValuesList.
        # Also handles the case where fieldValuesList exists but items are flat
        # e.g. [{"fieldName": "value"}] instead of [{"fieldKey":..., "fieldValues":[...]}]
        fvl = llm_response.get("fieldValuesList", [])
        is_flat_inside = (
            isinstance(fvl, list)
            and len(fvl) > 0
            and isinstance(fvl[0], dict)
            and "fieldKey" not in fvl[0]
        )
        if "fieldValuesList" not in llm_response or is_flat_inside:
            if is_flat_inside:
                logger.warning(
                    "[extract_fields_node] fieldValuesList items are flat {fieldName: value} dicts – normalizing",
                    extra={"sample_keys": list(fvl[0].keys()) if fvl else []}
                )
                # Merge all flat items into a single flat dict then normalize
                flat_dict = {}
                for item in fvl:
                    flat_dict.update(item)
                # Preserve gridValuesList if already built
                grid_values = llm_response.get("gridValuesList")
                llm_response = flat_dict
                if grid_values is not None:
                    llm_response["gridValuesList"] = grid_values
            else:
                logger.warning(
                    "[extract_fields_node] fieldValuesList missing – normalizing flat LLM response",
                    extra={"flat_keys": [k for k in llm_response if k != "gridValuesList"]}
                )
            llm_response = _normalize_flat_llm_response(
                llm_response,
                field_objects,
                document_id
            )
        # ─────────────────────────────────────────────────────────────────────

        # Log LLM extracted entity map for Raison Sociale
        llm_entity_map = {}
        for field_item in llm_response.get("fieldValuesList", []):
            if field_item.get("fieldKey") == "Raison Sociale":
                for field_value in field_item.get("fieldValues", []):
                    llm_entity_map["Raison Sociale"] = field_value.get("retrievedValue")
        logger.info("[extract_fields_node] LLM EXTRACTED ENTITIES", extra={"llm_entity_map": llm_entity_map})
        logger.info("test log")

        # Log COMPLETE raw LLM response as a single JSON entry
        logger.info("[extract_fields_node] COMPLETE LLM RESPONSE", extra={
            "complete_llm_response": llm_response_text,
            "response_length": len(llm_response_text),
            "fields_returned": len(llm_response.get("fieldValuesList", []))
        })
        
        # Ensure all fields are present (add "NA" for missing fields)
        llm_response = _ensure_all_fields_present(
            llm_response,
            field_objects,
            state["document_id"]
        )
        
        # Fix all documentIds to use the correct value (LLM often generates wrong IDs)
        llm_response = _fix_document_ids(llm_response, state["document_id"])

        # Clean newlines/tabs from every retrievedValue (applies to all versions)
        llm_response = _clean_retrieved_values(llm_response)
        logger.info("[extract_fields_node] LLM Response after fixing document IDs : %s", llm_response)
        
        elapsed_ms = (time.time() - start_time) * 1000
        # logger.info("[extract_fields_node] Extracted %d fields in %.2fms", 
        #            len(llm_response.get('fieldValuesList', [])), elapsed_ms)
        logger.info("[extract_fields_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
            "fields_extracted": len(llm_response.get('fieldValuesList', []))
        })
        return {
            "llm_response": llm_response,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "extract_fields": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[extract_fields_node] Error extracting fields: %s", str(e))
        return {
            "error": f"Field extraction failed: {str(e)}",
            "status": "error"
        } 

async def unmask_values_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 5: Unmask PII tokens in extracted field values.
    
    Args:
        state: Current processing state
        
    Returns:
        Updated state with unmasked_response
    """
    start_time = time.time()
    logger.info("[unmask_values_node] Starting value unmasking for document %s", state['document_id'])
    
    try:
        redaction_result = state["redaction_result"]
        llm_response = state["llm_response"]
        
        # Deep copy the response to avoid mutating original
        import copy
        unmasked_response = copy.deepcopy(llm_response)
          # Unmask each field value
        for field_item in unmasked_response.get("fieldValuesList", []):
            for field_value in field_item.get("fieldValues", []):
                retrieved_value = field_value["retrievedValue"]
                
                # Skip if value is "NA" or "NO"
                if retrieved_value in ["NA", "NO"]:
                    continue
                
                # Convert to string if it's a number (e.g., for number/date fields)
                if not isinstance(retrieved_value, str):
                    retrieved_value = str(retrieved_value)
                  # Replace PII tokens with original values
                unmasked_value = retrieved_value
                for token in redaction_result.tokens:
                    unmasked_value = unmasked_value.replace(
                        token.token_id,
                        token.original_value
                    )

                
                if not isinstance(unmasked_value, str):
                    unmasked_value = str(unmasked_value)
                    
                # Update with unmasked value (UTF-8 preserved)
                field_value["retrievedValue"] = unmasked_value
        
        # Unmask gridValuesList if present
        for grid_item in unmasked_response.get("gridValuesList", []):
            for row in grid_item.get("rowList", []):
                for field_item in row.get("fieldValuesList", []):
                    for field_value in field_item.get("fieldValues", []):
                        retrieved_value = field_value.get("retrievedValue", "")
                        
                        # Skip if value is "NA" or "NO"
                        if retrieved_value in ["NA", "NO"]:
                            continue
                        
                        # Convert to string if needed
                        if not isinstance(retrieved_value, str):
                            retrieved_value = str(retrieved_value)
                        
                        # Replace PII tokens with original values
                        unmasked_value = retrieved_value
                        for token in redaction_result.tokens:
                            unmasked_value = unmasked_value.replace(
                                token.token_id,
                                token.original_value
                            )
                        
                        field_value["retrievedValue"] = unmasked_value
        
        # Log unmasked entity map for Raison Sociale
        unmasked_entity_map = {}
        for field_item in unmasked_response.get("fieldValuesList", []):
            if field_item.get("fieldKey") == "Raison Sociale":
                for field_value in field_item.get("fieldValues", []):
                    unmasked_entity_map["Raison Sociale"] = field_value.get("retrievedValue")
        logger.info("[unmask_values_node] UNMASKED ENTITY MAP", extra={"unmasked_entity_map": unmasked_entity_map})

        # Clean newlines/tabs that were re-introduced when PII tokens were swapped
        # back for original OCR values (which may contain raw line-breaks).
        unmasked_response = _clean_retrieved_values(unmasked_response)
        
        elapsed_ms = (time.time() - start_time) * 1000
        # logger.info("[unmask_values_node] Unmasked values in %.2fms", elapsed_ms)
        # logger.info("[unmask_values_node] Tokens for unmasking", extra={"tokens": [t.token_id for t in redaction_result.tokens]})
        # logger.info("[unmask_values_node] Unmasking with tokens", extra={
        #     "tokens": [t.token_id for t in redaction_result.tokens]
        # })
        # logger.info("[unmask_values_node] LLM response before unmasking", extra={
        #     "llm_response": str(llm_response)[:300]
        # })
        logger.info("[unmask_values_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
            "tokens_count": len(redaction_result.tokens),
            "tokens": [t.token_id for t in redaction_result.tokens],
            "llm_response_preview": str(llm_response)[:300]
        })
        return {
            "unmasked_response": unmasked_response,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "unmask_values": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[unmask_values_node] Error unmasking values: %s", str(e))
        return {
            "error": f"Value unmasking failed: {str(e)}",
            "status": "error"
        }


async def format_response_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 6: Format the final response as ExtractionResponse.
      Args:
        state: Current processing state
        
    Returns:
        Updated state with final_response and status="success"
    """
    start_time = time.time()
    logger.info("[format_response_node] Formatting final response for document %s", state['document_id'])
    
    try:
        from models.output_schema import ExtractionResponse
        
        unmasked_response = state["unmasked_response"]
        
        # Create final response - use request_identifier from input_schema (not job_id)
        grid_values_list = unmasked_response.get("gridValuesList", [])
        logger.info("[format_response_node] gridValuesList from LLM", extra={"grid_count": len(grid_values_list)})
        
        final_response = ExtractionResponse(
            # messageTypeVersion="1.0",
            # requestIdentifier=state.get("request_identifier", ""),  # ✅ Use from input_schema
            bu=state.get("bu", ""),
            version=state.get("version", ""),
            status="success",
            fieldValuesList=unmasked_response["fieldValuesList"]
        )
        # Build the final dict and inject gridValuesList as raw to avoid strict Pydantic
        # coercion failures on required fields (pageNumber, order, documentId) if the
        # LLM returns slightly non-standard structure.
        response_dict = final_response.model_dump()
        if grid_values_list:
            response_dict["gridValuesList"] = grid_values_list
        
        elapsed_ms = (time.time() - start_time) * 1000
        total_time = sum(state.get("node_timings", {}).values()) + elapsed_ms
        
        logger.info("[format_response_node] Final response structure", extra={
            "final_response_keys": list(response_dict.keys()),
            "grid_values_list": grid_values_list,
            "response_dict": str(response_dict)[:500]  # Log a preview of the response
        })
        # logger.info("[format_response_node] Formatted response in %.2fms (total: %.2fms)", elapsed_ms, total_time)
        logger.info("[format_output_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })
        return {
            "final_response": response_dict,
            "status": "success",
            "processing_time_ms": total_time,
            "node_timings": {
                **(state.get("node_timings") or {}),
                "format_response": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[format_response_node] Error formatting response: %s", str(e))
        return {
            "error": f"Response formatting failed: {str(e)}",
            "status": "error"
        }


async def export_to_excel_node_default(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 7: Export extracted fields to Excel (default implementation).
    Creates one sheet per document in the same Excel file, uploaded to S3.

    Args:
        state: Current processing state

    Returns:
        Updated state with excel_s3_key
    """
    start_time = time.time()
    logger.info("[export_to_excel_node_default] Starting Excel export")

    # Only generate Excel when the caller explicitly requested it via outputFormat.
    output_format = (state.get("outputFormat") or "").lower()
    if output_format != "excel":
        logger.info(
            "[export_to_excel_node_default] Skipping Excel export — outputFormat is '%s', not 'excel'",
            output_format
        )
        return {
            "status": "success",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "export_to_excel": 0
            }
        }

    try:
        from services.excel_exporter import extract_data_from_default_flow
        import pandas as pd
        from botocore.exceptions import ClientError

        final_response = state["final_response"]
        
        # Extract DataFrames (one per document)
        doc_dataframes = extract_data_from_default_flow(final_response)
        logger.info("[export_to_excel_node_default] Extracted documents: %s", list(doc_dataframes.keys()))

        s3_helper = S3Helper(region_name=AWS_REGION)
        bucket_name = state["s3_bucket"]
        key = f"outputs/{state['job_id']}/final_output.xlsx"

        # Step 1: Try to load existing Excel from S3
        existing_sheets = {}
        try:
            existing_file_bytes = s3_helper.download_file(bucket=bucket_name, key=key)
            existing_buffer = io.BytesIO(existing_file_bytes)
            existing_sheets = pd.read_excel(existing_buffer, sheet_name=None, engine="openpyxl", dtype=str, keep_default_na=False)
            logger.info("[export_to_excel_node_default] Loaded existing Excel with sheets: %s", list(existing_sheets.keys()))
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                logger.info("[export_to_excel_node_default] No existing Excel found, creating new one")
            else:
                raise

        # Step 2: Merge new DataFrames with existing sheets
        for doc_id, new_df in doc_dataframes.items():
            # Sanitize sheet name: max 31 chars, no invalid chars
            sheet_name = re.sub(r'[\\/*?:\[\]]', '_', str(doc_id))[:31]
            
            # Convert to string to preserve "NA" values
            new_df = new_df.astype(str)
            
            if sheet_name in existing_sheets:
                logger.info("[export_to_excel_node_default] Sheet '%s' exists, appending %d rows", sheet_name, len(new_df))
                # Append to existing sheet
                existing_sheets[sheet_name] = pd.concat(
                    [existing_sheets[sheet_name], new_df],
                    ignore_index=True
                )
            else:
                logger.info("[export_to_excel_node_default] Creating new sheet '%s' with %d rows", sheet_name, len(new_df))
                # Create new sheet
                existing_sheets[sheet_name] = new_df

        # Step 3: Sort sheets by documentId (doc1, doc2, doc3, ...)
        sorted_sheets = {}
        try:
            # Try to sort numerically: doc1, doc2, doc3, ...
            sorted_keys = sorted(
                existing_sheets.keys(),
                key=lambda x: int(''.join(filter(str.isdigit, x))) if any(c.isdigit() for c in x) else float('inf')
            )
        except:
            # Fallback to alphabetical sort
            sorted_keys = sorted(existing_sheets.keys())
        
        for sheet_name in sorted_keys:
            sorted_sheets[sheet_name] = existing_sheets[sheet_name]
        
        logger.info("[export_to_excel_node_default] Sheet order: %s", list(sorted_sheets.keys()))

        # Step 4: Write all sheets to Excel
        output_buffer = io.BytesIO()
        # openpyxl writes entirely in-memory (no /tmp temp files) — avoids
        # Lambda /tmp exhaustion that xlsxwriter suffers on warm reuse.
        with pd.ExcelWriter(output_buffer, engine='openpyxl') as writer:
            for sheet_name, df in sorted_sheets.items():
                
                # Reorder columns: documentId first
                cols = df.columns.tolist()
                if 'documentId' in cols:
                    cols.remove('documentId')
                    df = df[['documentId'] + cols]
                
                logger.info(
                    "[export_to_excel_node_default] Writing sheet '%s' with %d rows and %d columns",
                    sheet_name, len(df), len(df.columns)
                )
                df.to_excel(writer, index=False, sheet_name=sheet_name)
        
        output_buffer.seek(0)
        excel_bytes = output_buffer.read()

        # Step 5: Upload to S3
        s3_helper.upload_file(
            bucket=bucket_name,
            key=key,
            data=excel_bytes,
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info("[export_to_excel_node_default] Exported and uploaded Excel in %.2fms", elapsed_ms)

        return {
            "excel_s3_key": key,
            "status": "success",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "export_to_excel": elapsed_ms
            }
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.error("[export_to_excel_node_default] Error: %s", str(e), exc_info=True)
        return {
            "error": f"Export to Excel failed: {str(e)}",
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


def _build_grid_values_list(
    raw_grids: Dict[str, Any],
    grid_list: list,
    document_id: str
) -> list:
    """
    Transform compact LLM grid output into the expected gridValuesList structure.

    The LLM returns flat compact rows per grid key:
        {"gridKey": [{"p": "3", "s": "1.3 Section", "c": "1", "FieldKey1": "val", ...}, ...]}

    Reserved row keys: p=pageNumber, s=sectionName, c=confidenceScore.
    All other keys are treated as field values if they match the declared fieldList.
    """
    grid_values_list = []

    for grid in grid_list:
        grid_key = grid.get('gridKey', '')
        grid_name = grid.get('gridName', grid_key)
        field_list = grid.get('fieldList', [])
        valid_field_keys = [f.get('fieldKey', '') for f in field_list]
        field_name_map = {f.get('fieldKey', ''): f.get('fieldName', f.get('fieldKey', '')) for f in field_list}
        # Reverse map: fieldName → fieldKey (for remapping when LLM returns fieldName)
        field_name_to_key_map = {f.get('fieldName', f.get('fieldKey', '')): f.get('fieldKey', '') for f in field_list}

        raw_rows = raw_grids.get(grid_key)
        if raw_rows is None:
            logger.warning("[_build_grid_values_list] Skipping gridKey '%s': key not found in raw_grids", grid_key)
            continue
        if not isinstance(raw_rows, list):
            logger.warning("[_build_grid_values_list] Skipping gridKey '%s': expected list, got %s (%r)", grid_key, type(raw_rows).__name__, raw_rows)
            continue
        if len(raw_rows) == 0:
            logger.info("[_build_grid_values_list] GridKey '%s': LLM returned empty list (no rows found in document)", grid_key)
            continue

        row_list = []
        for i, row_dict in enumerate(raw_rows):
            if not isinstance(row_dict, dict):
                continue

            page_number = str(row_dict.get('p', ''))
            section_name = str(row_dict.get('s', ''))
            confidence_score = str(row_dict.get('c', ''))

            field_values_list = []
            for fk in valid_field_keys:
                fn = field_name_map.get(fk, fk)  # fieldName for this fieldKey
                # LLM may return fieldName or fieldKey as the row key — try both
                raw_val = row_dict.get(fk) if fk in row_dict else row_dict.get(fn)
                if raw_val is not None:
                    field_values_list.append({
                        "fieldKey": fk,
                        "fieldName": fn,
                        "fieldValues": [{
                            "retrievedValue": str(raw_val) if raw_val is not None else "",
                            "confidenceScore": confidence_score,
                            "pageNumber": page_number,
                            "sectionName": section_name
                        }]
                    })

            row_list.append({
                "order": str(i + 1),
                "pageNumber": page_number,
                "sectionName": section_name,
                "confidenceScore": confidence_score,
                "fieldValuesList": field_values_list
            })

        if not row_list:
            continue

        first_row = row_list[0]
        grid_values_list.append({
            "gridKey": grid_key,
            "gridName": grid_name,
            "documentId": document_id,
            "pageNumber": first_row["pageNumber"],
            "sectionName": first_row["sectionName"],
            "confidenceScore": first_row["confidenceScore"],
            "rowList": row_list
        })

    return grid_values_list


def _build_grid_values_list_simple(
    raw_grids: Dict[str, Any],
    grid_list: list,
    document_id: str
) -> list:
    """
    Simplified version of _build_grid_values_list.
    No pageNumber, sectionName or confidenceScore — just order + fieldValuesList per row.

    LLM compact row format (no p/s/c):
        {"FieldKey1": "val", "FieldKey2": "val", ...}
    """
    grid_values_list = []

    for grid in grid_list:
        grid_key = grid.get('gridKey', '')
        grid_name = grid.get('gridName', grid_key)
        field_list = grid.get('fieldList', [])
        valid_field_keys = [f.get('fieldKey', '') for f in field_list]
        field_name_map = {f.get('fieldKey', ''): f.get('fieldName', f.get('fieldKey', '')) for f in field_list}
        # Reverse map: fieldName → fieldKey (for remapping when LLM returns fieldName)
        field_name_to_key_map = {f.get('fieldName', f.get('fieldKey', '')): f.get('fieldKey', '') for f in field_list}

        raw_rows = raw_grids.get(grid_key)
        if raw_rows is None:
            logger.warning("[_build_grid_values_list_simple] Skipping gridKey '%s': not found in raw_grids", grid_key)
            continue
        if not isinstance(raw_rows, list):
            logger.warning("[_build_grid_values_list_simple] Skipping gridKey '%s': expected list, got %s", grid_key, type(raw_rows).__name__)
            continue
        if len(raw_rows) == 0:
            logger.info("[_build_grid_values_list_simple] GridKey '%s': LLM returned empty list", grid_key)
            continue

        row_list = []
        for i, row_dict in enumerate(raw_rows):
            if not isinstance(row_dict, dict):
                continue

            field_values_list = []
            for fk in valid_field_keys:
                fn = field_name_map.get(fk, fk)  # fieldName for this fieldKey
                # LLM may return fieldName or fieldKey as the row key — try both
                raw_val = row_dict.get(fk) if fk in row_dict else row_dict.get(fn)
                str_val = str(raw_val).strip() if raw_val is not None else ""
                field_values_list.append({
                    "fieldKey": fk,
                    "fieldName": fn,
                    "fieldValues": [{
                        "retrievedValue": str_val if str_val else "NA"
                    }]
                })

            row_list.append({
                "order": str(i + 1),
                "fieldValuesList": field_values_list
            })

        if not row_list:
            continue

        grid_values_list.append({
            "gridKey": grid_key,
            "gridName": grid_name,
            "documentId": document_id,
            "rowList": row_list
        })

    return grid_values_list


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
    logger.info("[_ensure_all_fields_present] Total fields in payload: %d", len(field_list))

    existing_field_keys = {
        item["fieldKey"] for item in llm_response.get("fieldValuesList", [])
    }
    logger.info("[_ensure_all_fields_present] Total fields in LLM response: %d", len(existing_field_keys))

    for field in field_list:
        if (field.fieldKey) not in existing_field_keys:
            logger.warning("[_ensure_all_fields_present] Field MISSING in LLM response, adding NA: fieldKey=%s, fieldName=%s", 
                           field.fieldKey, field.fieldName)
            llm_response.setdefault("fieldValuesList", []).append({
                "fieldKey": field.fieldKey,
                "fieldName": field.fieldName,
                "fieldValues": [{
                    "documentId": document_id,
                    "retrievedValue": "NA",
                }]
            })
    logger.info("[_ensure_all_fields_present] Total fields after filling missing: %d", 
                len(llm_response.get("fieldValuesList", [])))
    return llm_response

def _normalize_flat_llm_response(
    llm_response: Dict[str, Any],
    field_objects: list,
    document_id: str
) -> Dict[str, Any]:
    """
    Convert a flat {"fieldKey": "value", ...} LLM response into the canonical
    fieldValuesList structure expected by all downstream nodes.

    Grid data (gridValuesList key) is preserved untouched.
    Any key not matched to a known fieldKey or fieldName is still included
    so no data is silently dropped.
    """
    # Build lookup maps from field_objects
    key_to_name: Dict[str, str] = {f.fieldKey: f.fieldName for f in field_objects}
    name_to_key: Dict[str, str] = {f.fieldName.casefold(): f.fieldKey for f in field_objects}

    def _resolve(raw_key: str):
        raw_key = (raw_key or "").strip()
        if raw_key in key_to_name:
            return raw_key, key_to_name[raw_key]
        mapped = name_to_key.get(raw_key.casefold())
        if mapped:
            return mapped, key_to_name.get(mapped, raw_key)
        return raw_key, key_to_name.get(raw_key, raw_key)

    def _clean(val) -> str:
        """Replace newlines/tabs with a space and strip surrounding whitespace."""
        if val is None:
            return "NA"
        s = str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("\t", " ")
        return " ".join(s.split())

    def _build_fv(raw_val) -> Dict[str, Any]:
        if isinstance(raw_val, dict):
            retrieved = raw_val.get("retrievedValue",
                        raw_val.get("value",
                        raw_val.get("text", "NA")))
            return {
                "documentId": str(raw_val.get("documentId") or document_id),
                "retrievedValue": _clean(retrieved),
            }
        return {
            "documentId": str(document_id),
            "retrievedValue": _clean(raw_val),
        }

    grid_values_list = llm_response.get("gridValuesList")

    # ── Detect document-ID-keyed wrapper ─────────────────────────────────────
    # Shape: {"doc1": [{"fieldKey": "value", ...}, ...]}
    # If EVERY top-level value is a list of flat dicts (no "fieldKey"/"fieldValues"
    # keys), treat the whole thing as a doc-id wrapper and merge all inner dicts
    # into one flat dict before iterating.
    def _is_doc_id_wrapper(resp: dict) -> bool:
        skip = {"gridValuesList", "fieldValuesList", "confidence_score", "confidenceScore"}
        candidates = {k: v for k, v in resp.items() if k not in skip}
        if not candidates:
            return False
        for val in candidates.values():
            if not isinstance(val, list):
                return False
            for item in val:
                if not isinstance(item, dict):
                    return False
                # If any item already has proper fieldKey/fieldValues it's NOT a wrapper
                if "fieldKey" in item or "fieldValues" in item:
                    return False
        return True

    if _is_doc_id_wrapper(llm_response):
        logger.info("[_normalize_flat_llm_response] Detected doc-ID-keyed wrapper, unwrapping")
        merged: Dict[str, Any] = {}
        for val in llm_response.values():
            if isinstance(val, list):
                for item in val:
                    if isinstance(item, dict):
                        merged.update(item)
        llm_response = merged
    # ─────────────────────────────────────────────────────────────────────────

    field_values_list = []

    for raw_key, raw_val in llm_response.items():
        if raw_key in ("gridValuesList", "fieldValuesList"):
            continue
        if raw_key in ("confidence_score", "confidenceScore"):
            continue
        field_key, field_name = _resolve(str(raw_key))
        if not field_key:
            continue
        if isinstance(raw_val, list):
            # LLM returned a list of value-objects for a single field
            field_values = [_build_fv(v) for v in raw_val]
        else:
            field_values = [_build_fv(raw_val)]
        field_values_list.append({
            "fieldKey": field_key,
            "fieldName": field_name,
            "fieldValues": field_values,
        })

    result: Dict[str, Any] = {"fieldValuesList": field_values_list}
    if grid_values_list is not None:
        result["gridValuesList"] = grid_values_list
    return result


def _clean_retrieved_values(llm_response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Strip newlines and tabs from every retrievedValue in fieldValuesList
    (and inside gridValuesList rowList fieldValuesList).
    Applies to all versions so OCR-introduced line breaks never reach the output.
    """
    def _clean(val) -> str:
        if val is None:
            return "NA"
        s = str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("\t", " ")
        return " ".join(s.split())

    for field_item in llm_response.get("fieldValuesList", []):
        for fv in field_item.get("fieldValues", []):
            if isinstance(fv, dict) and "retrievedValue" in fv:
                fv["retrievedValue"] = _clean(fv["retrievedValue"])

    for grid_item in llm_response.get("gridValuesList", []):
        for row in grid_item.get("rowList", []):
            for field_item in row.get("fieldValuesList", []):
                for fv in field_item.get("fieldValues", []):
                    if isinstance(fv, dict) and "retrievedValue" in fv:
                        fv["retrievedValue"] = _clean(fv["retrievedValue"])

    return llm_response


def _remap_fieldname_to_fieldkey(llm_response, field_name_to_key):
    """
    Remap fieldName to fieldKey in the LLM response, and ensure fieldName is preserved.
    Args:
        llm_response (dict): The LLM response containing fieldValuesList.
        field_name_to_key (dict): Mapping from fieldName to fieldKey.
    Returns:
        dict: The updated LLM response with both fieldKey and fieldName.
    """
    for field_item in llm_response.get("fieldValuesList", []):
        field_name = field_item.pop("fieldName", None)
        if field_name and field_name in field_name_to_key:
            field_item["fieldKey"] = field_name_to_key[field_name]
            field_item["fieldName"] = field_name  # Ensure fieldName is preserved
        elif field_name:
            field_item["fieldKey"] = field_name
            field_item["fieldName"] = field_name
    return llm_response



