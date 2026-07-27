

import asyncio
import json
import time
import re
import logging
import os
from typing import Dict, Any, List, Optional

from services.document_extractor import DocumentExtractor
from services.gateway_redaction_service import GatewayRedactionService
from services.llm_service import LLMService
from services.config import AzureConfig
from utils import S3Helper, DynamoDBHelper

from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")

# Environment variables
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
PROMPTS_TABLE_NAME = os.environ['PROMPTS_TABLE_NAME']
MAX_PAGES = int(os.environ.get("MAX_PAGES",3))

dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)

async def extract_AutoClassification_text_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    AutoClassification Node 1: Extract text from document and perform initial documentIntent/entity extraction.
    
    This node:
    1. Downloads document from S3
    2. Extracts text using DocumentExtractor
    3. Searches for input documentIntent in extracted text
    4. Extracts SIREN number using regex patterns
    5. Extracts company name using French company patterns
    6. Determines next flow based on findings
    
    Args:
        state: Current processing state containing s3_bucket, s3_key, Intents list
        
    Returns:
        Updated state with extraction results and flow decision
    """
    start_time = time.time()
    logger.info("[extract_AutoClassification_text_node] Starting AutoClassification text extraction for document %s", 
                state.get('document_id', 'unknown'))
    logger.info("[extract_AutoClassification_text_node] ENTRY - Starting AutoClassification text extraction", extra={
        "document_id": state.get('document_id', 'unknown'),
        "has_s3_bucket": "s3_bucket" in state,
        "has_s3_key": "s3_key" in state,
        "state_keys": list(state.keys())
    })
    try:
        if "s3_bucket" not in state or "s3_key" not in state:
            error_msg = f"Missing required keys. Available keys: {list(state.keys())}"
            logger.error("[extract_AutoClassification_text_node] %s", error_msg)
            return {
                "error": "Missing s3_bucket or s3_key in state",
                "status": "error"
            }
        
        # Download and extract text from document
        logger.info("[extract_AutoClassification_text_node] Downloading document from S3")
        logger.info("[extract_AutoClassification_text_node] Bucket: %s, Key: %s",
                   state["s3_bucket"], state["s3_key"])
        
        s3_helper = S3Helper(region_name=AWS_REGION)
        file_bytes = s3_helper.download_file(state["s3_bucket"], state["s3_key"])

        logger.info("[extract_AutoClassification_text_node] Downloaded %d bytes", len(file_bytes))
        logger.info("[extract_AutoClassification_text_node] Starting text extraction")

        doc_extractor = DocumentExtractor()
        extraction_result = await doc_extractor.extract_from_bytes(
            file_bytes,
            state["s3_key"].split('/')[-1],
            s3_bucket = state["s3_bucket"],
            s3_key = state["s3_key"]
        )

        page_count = len(extraction_result.get("pages", []))
        logger.info("[extract_AutoClassification_text_node] Successfully extracted text from %d pages", page_count)

        pages = extraction_result.get("pages", [])

        full_text_str = " ".join([
            page.get("page_content","")
            for page in pages
        ])
        logger.info(f"[extract_AutoClassification_text_node] full_text_str : {full_text_str[:500]}")

        llm_pages = pages[:MAX_PAGES]
        logger.info(f"[extract_AutoClassification_text_node] llm_pages : {llm_pages}")

        llm_text_str = " ".join([
            page.get("page_content","")
            for page in llm_pages
        ])
        logger.info(f"[extract_AutoClassification_text_node] llm_text_str : {llm_text_str}")


        # ✅ Enhanced validation logging
        logger.info("[extract_AutoClassification_text_node] ========== EXTRACTION VALIDATION ==========")
        logger.info("[extract_AutoClassification_text_node] Pages extracted: %d", page_count)
        logger.info("[extract_AutoClassification_text_node] Extracted text length: %d characters", len(full_text_str))
        logger.info("[extract_AutoClassification_text_node] Text is empty: %s", "YES ⚠️" if not full_text_str.strip() else "NO")

        if not full_text_str.strip():
            logger.error("[extract_AutoClassification_text_node] ❌ CRITICAL: No text extracted from PDF!")
            logger.error("[extract_AutoClassification_text_node] Page structure: %s", 
                        json.dumps(extraction_result.get("pages", [])[:1], indent=2)[:500])
            logger.error("[extract_AutoClassification_text_node] Available keys in first page: %s",
                        list(extraction_result.get("pages", [{}])[0].keys()) if extraction_result.get("pages") else "NO PAGES")
            
            # Return error state
            return {
                "error": "No text extracted from document",
                "status": "error",
                "extracted_text": "",
                "extracted_text_str": "",
                "validation_status": "failed"
            }

        logger.info("[extract_AutoClassification_text_node] ✅ Text extracted successfully")
        logger.info("[extract_AutoClassification_text_node] First 500 characters:")
        logger.info("%s", full_text_str[:500])
        logger.info("[extract_AutoClassification_text_node] ==========================================")

        # Extract SIREN number
        logger.info("[extract_AutoClassification_text_node] Extracting SIREN number")
        extracted_siren = _extract_siren_number(full_text_str)
        logger.info("[extract_AutoClassification_text_node] SIREN extraction result: %s", 
                   extracted_siren if extracted_siren else "None")
        
        # Extract company name
        logger.info("[extract_AutoClassification_text_node] Extracting company name")
        extracted_company_name = _extract_company_name(full_text_str)
        logger.info("[extract_AutoClassification_text_node] Company name extraction result: %s", 
                   extracted_company_name if extracted_company_name else "None")
        
        # Get Intent list to check
        

        #Get intents list to check
        intents = state.get("intents", [])
        if not intents or all(not kw.get("documentIntent") for kw in intents) or all(not (kw.get("category") ) for kw in intents):
            logger.info("documentIntent/category not in intents , direct calling LLM for classification")
            elapsed_ms = (time.time() - start_time)*1000

            # Convert Pydantic models to dicts WITH categoryDescription for LLM fallback
            if intents and not isinstance(intents[0], dict):
                intents = [
                    {
                        'category': kw.category,
                        'categoryDescription': kw.categoryDescription,
                        'documentIntent': kw.documentIntent,
                        'intentsMatchType': kw.intentsMatchType
                    }
                    for kw in intents
                ]
                logger.info("[extract_AutoClassification_text_node] Converted %d Pydantic models to dicts for LLM fallback", len(intents))

            return {
                "extracted_text_str": llm_text_str,
                "extracted_text":llm_text_str,
                "intents": intents,
                "extracted_siren": extracted_siren,
                "extracted_company_name": extracted_company_name,
                "matched_results": [],
                "needs_llm_fallback": True,
                "validation_status": "needs_llm",
                "status": "processing",
                "node_timings": {
                    **(state.get("node_timings") or {}),
                    "extract_AutoClassification_text": elapsed_ms
                }
            }

        # Convert Pydantic models to dicts if needed
        if intents and not isinstance(intents[0], dict):
            intents = [
                {
                    'category': kw.category,
                    'documentIntent': kw.documentIntent,
                    'intentsMatchType': kw.intentsMatchType
                }
                for kw in intents
            ]
            logger.info("[extract_AutoClassification_text_node] Converted %d Pydantic models to dicts", len(intents))

        logger.info("[extract_AutoClassification_text_node] Processing %d documentIntent groups", len(intents))

        # Track all matched results
        matched_results = []
        any_document_intent_found = False
        
        # Process each documentIntent group
        # for keyword_group in intents:
        #     category = keyword_group.get("category", "unknown")
        #     documentIntent = keyword_group.get("documentIntent", [])
        #     intentMatchType = keyword_group.get("intentMatchType", "AND")

        #     logger.info("[extract_AutoClassification_text_node] Checking %s documentIntent: %s (intentMatchType: %s)", 
        #                 category, documentIntent, intentMatchType)
            

        for keyword_group in intents:
            category = keyword_group.get("category")
            documentIntent = keyword_group.get("documentIntent", [])
            intentsMatchType = keyword_group.get("intentsMatchType", "AND")

            logger.info("[extract_AutoClassification_text_node] Checking %s documentIntent: %s (intentsMatchType: %s)", 
                        category, documentIntent, intentsMatchType)
            
            # Match documentIntent in extracted text
            matched_documentIntent = []
            text_lower = full_text_str.lower()
            
            for keyword in documentIntent:
                keyword_lower = keyword.lower().strip()
                
                if keyword_lower in text_lower:
                    matched_documentIntent.append(keyword)
                    
                    # Find context where keyword appears
                    start_idx = text_lower.find(keyword_lower)
                    context_start = max(0, start_idx - 50)
                    context_end = min(len(full_text_str), start_idx + len(keyword) + 50)
                    context = full_text_str[context_start:context_end]

                    logger.info("[extract_AutoClassification_text_node] ✅ DOCUMENTINTENT FOUND: %s at position %d",
                                keyword, start_idx)

                    logger.info("[extract_AutoClassification_text_node] Context: %s", context)
                else:
                    logger.info("[extract_AutoClassification_text_node] ❌ DOCUMENTINTENT NOT FOUND: %s", keyword)
                    if not full_text_str.strip():
                        logger.error("[extract_AutoClassification_text_node] ❌ CRITICAL: No text extracted from PDF!")
                        logger.error("[extract_AutoClassification_text_node] Page structure: %s", 
                            json.dumps(extraction_result.get("pages", [])[:1], indent=2)[:500])
                        logger.error("[extract_AutoClassification_text_node] Available keys in first page: %s",
                            list(extraction_result.get("pages", [{}])[0].keys()) if extraction_result.get("pages") else "NO PAGES")
            
            # Apply match type logic
            is_match = False
            if intentsMatchType.upper() == "AND":
                is_match = len(matched_documentIntent) == len(documentIntent)
            elif intentsMatchType.upper() == "OR":
                is_match = len(matched_documentIntent) > 0
            
            # Store result
            matched_results.append({
                "category": category,
                "documentIntent": documentIntent,
                "intentsMatchType": intentsMatchType,
                "matched_documentIntent": matched_documentIntent,
                "keyword_count": len(matched_documentIntent),
                "is_match": is_match
            })
            
            if is_match:
                any_document_intent_found = True

            logger.info("[extract_AutoClassification_text_node] %s: Found %d/%d matching documentIntent: %s (match: %s)", 
                       category, len(matched_documentIntent), len(documentIntent), matched_documentIntent, is_match)
        
        
        # Determine validation status and next action
        all_conditions_met = bool(extracted_siren and extracted_company_name and any_document_intent_found)
        
        elapsed_ms = (time.time() - start_time) * 1000

        logger.info("[extract_AutoClassification_text_node] Extraction complete in %.2f ms", elapsed_ms)
        logger.info("[extract_AutoClassification_text_node] Summary:", extra={
            "documentIntent_found": any_document_intent_found,
            "siren_found": bool(extracted_siren),
            "company_name_found": bool(extracted_company_name),
            "all_conditions_met": all_conditions_met,
            "matched_groups": len([r for r in matched_results if r["is_match"]])
        })
        
        # ✅ ADD THIS DEBUG LOG
        logger.info("[extract_AutoClassification_text_node] matched_results detail:", extra={
            "total_results": len(matched_results),
        "matched_results": matched_results,
        "is_match_flags": [r.get("is_match", False) for r in matched_results],
        "keyword_counts": [r.get("keyword_count", 0) for r in matched_results]
        })
        # Scenario 1: All conditions met (documentIntent + SIREN + company name)
        if all_conditions_met:
            logger.info("[extract_AutoClassification_text_node] All conditions met - proceeding to format response")
            best_match = None
    
            if matched_results:
                # Sort by keyword_count descending, take first
                sorted_matches = sorted(
                [r for r in matched_results if r["is_match"]], 
                key=lambda x: x["keyword_count"], 
                reverse=True
                )
                if sorted_matches:
                    best_match = sorted_matches[0]
                    logger.info("[extract_AutoClassification_text_node] Best match selected: %s with %d documentIntent", 
                    best_match["category"], best_match["keyword_count"])
                else:
                    logger.warning("[extract_AutoClassification_text_node] No matching results found despite all_conditions_met=True")
            else:
                logger.warning("[extract_AutoClassification_text_node] matched_results is empty!")

            # ✅ ADD DEBUG LOG to verify best_match before return
            logger.info("[extract_AutoClassification_text_node] Returning state with best_match: %s", 
                "Found" if best_match else "None",
                extra={"best_match": best_match})
            logger.info("[extract_AutoClassification_text_node] Node completed", extra={
                "node_execution_time_ms": elapsed_ms,
                "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
            })

            return {
                "full_text_str": full_text_str,
                "extracted_text_str": full_text_str,
                "llm_text_str":llm_text_str,
                "intents": intents,
                "extracted_siren": extracted_siren,
                "extracted_company_name": extracted_company_name,
                "matched_results": matched_results,
                "needs_llm_fallback": False,
                "best_match": best_match,
                "validation_status": "complete",
                "AutoClassification_result": "OUI",
                "status": "processing",
                "node_timings": {
                    **(state.get("node_timings") or {}),
                    "extract_AutoClassification_text": elapsed_ms
                }
            }
        
        # Scenario 2: No documentIntent found 
        elif not any_document_intent_found:
            logger.info("[extract_AutoClassification_text_node] No documentIntent found")
            logger.info("[AutoClassificationpack_extract_text_node] Node completed", extra={
                "node_execution_time_ms": elapsed_ms,
                "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
            })
            
            return {
                "full_text_str": full_text_str,
                "extracted_text_str": full_text_str,
                "llm_text_str":llm_text_str,
                "intents": intents,
                "extracted_siren": extracted_siren,
                "extracted_company_name": extracted_company_name,
                "matched_results": matched_results,
                "needs_llm_fallback": False,
                "best_match": None,
                "validation_status": "incomplete",
                "AutoClassification_result": "NOT OUI",
                "status": "processing",
                "node_timings": {
                    **(state.get("node_timings") or {}),
                    "extract_AutoClassification_text": elapsed_ms
                }
            }
        
        # Scenario 3: documentIntent found but missing SIREN or company name
        else:
            logger.info("[extract_AutoClassification_text_node] documentIntent found but missing required data - incomplete validation")
            if matched_results:
                sorted_matches = sorted(
                [r for r in matched_results if r["is_match"]],
                key=lambda x: x["keyword_count"],
                reverse=True
            )
            if sorted_matches:
                best_match = sorted_matches[0]
            logger.info(
                "[extract_AutoClassification_text_node][SCENARIO3] Logging incomplete validation result",
                extra={
                        "type": best_match["matched_documentIntent"] if best_match else [],
                        "docMatchCount": best_match["keyword_count"] if best_match else 0,
                        "detectedCategory": best_match["category"] if best_match else "unknown"
                    }
                )
            logger.info("[extract_AutoClassification_text_node] Node completed", extra={
                "node_execution_time_ms": elapsed_ms,
                "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
            })
            return {
                "full_text_str": full_text_str,
                "extracted_text_str": full_text_str,
                "llm_text_str":llm_text_str,
                "intents": intents,
                "extracted_siren": extracted_siren,
                "extracted_company_name": extracted_company_name,
                "matched_results": matched_results,
                "needs_llm_fallback": False,
                "best_match": best_match,
                "validation_status": "incomplete",
                "AutoClassification_result": "NOT OUI",
                "status": "processing",
                "node_timings": {
                    **(state.get("node_timings") or {}),
                    "extract_AutoClassification_text": elapsed_ms
                }
            }
        
    except Exception as e:
        logger.error("[extract_AutoClassification_text_node] Error during text extraction: %s", str(e), exc_info=True)
        return {
            "error": f"AutoClassification text extraction failed: {str(e)}",
            "status": "error"
        }

async def redact_AutoClassification_pii_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    AutoClassification Pack Node 2: Redact PII from extracted text for LLM classification.
    
    Only called when documentIntent was not found and LLM fallback is needed.
    Uses Gateway redaction service to protect sensitive information.
    
    Args:
        state: Current processing state with extracted_text
        
    Returns:
        Updated state with redacted_text and redaction_result
    """
    start_time = time.time()
    logger.info("[redact_AutoClassification_pii_node] Starting PII redaction for AutoClassification LLM fallback")

    try:
        extracted_text = state.get("extracted_text", "")
        logger.info(f"[redact_AutoClassification_pii_node] extracted_text : {extracted_text}")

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

        # Log redaction statistics
        entity_count = len(redaction_result.tokens)
        logger.info("[redact_AutoClassification_pii_node] Redacted %d PII entities", entity_count)
        
        if entity_count > 0:
            entity_types = {}
            for token in redaction_result.tokens:
                # Assuming tokens have type information
                entity_type = getattr(token, 'entity_type', 'UNKNOWN')
                entity_types[entity_type] = entity_types.get(entity_type, 0) + 1
            
            logger.info("[redact_AutoClassification_pii_node] Entity types redacted: %s", entity_types)
        
        elapsed_ms = (time.time() - start_time) * 1000
        logger.info("[redact_AutoClassification_pii_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })
        return {
            "redacted_text": redaction_result.redacted_text,
            "redaction_result": redaction_result,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "redact_AutoClassification_pii": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[redact_AutoClassification_pii_node] Error redacting PII: %s", str(e))
        return {
            "error": f"AutoClassification PII redaction failed: {str(e)}",
            "status": "error"
        }


async def classify_AutoClassification_llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    AutoClassification Pack Node 3: Use LLM to classify document and identify document type.

    Called when initial keyword search failed. Uses redacted text to protect PII.
    LLM analyzes document and returns the matching document type.
    
    Args:
        state: Current processing state with redacted_text and documentIntent_list
        
    Returns:
        Updated state with LLM classification results containing doc_type
    """
    start_time = time.time()
    logger.info("[classify_AutoClassification_llm_node] ========== STARTING LLM CLASSIFICATION ==========")
    logger.info("[classify_AutoClassification_llm_node] Starting LLM classification for AutoClassification pack")

    try:
        redacted_text = state.get("redacted_text", "")
        # documentIntent_list = state.get("documentIntent_list", [])
        intents = state.get("intents", [])

        logger.info("[classify_AutoClassification_llm_node] Input validation", extra={
            "has_redacted_text": bool(redacted_text),
            "redacted_text_length": len(redacted_text) if redacted_text else 0,
            "intents_length": len(intents) if intents else 0
        })
        
        if not redacted_text:
            error_msg = "No redacted text available for LLM classification"
            logger.error("[classify_AutoClassification_llm_node] %s", error_msg)
            raise ValueError(error_msg)
        
        # Convert Pydantic models to dicts if needed
        if intents and not isinstance(intents[0], dict):
            logger.info("[classify_AutoClassification_llm_node] Converting Pydantic models to dicts")
            intents = [
                {
                    'category': kw.category,
                    'categoryDescription': kw.categoryDescription,
                    'documentIntent': kw.documentIntent,
                    'intentsMatchType': kw.intentsMatchType
                }
                for kw in intents
            ]
            logger.info("[classify_AutoClassification_llm_node] Converted %d Pydantic models to dicts", len(intents))

        logger.info("[classify_AutoClassification_llm_node] Processing %d intent groups", len(intents))

        # Load AutoClassification LLM prompt from DynamoDB
        logger.info("[classify_AutoClassification_llm_node] Loading LLM prompt from DynamoDB", extra={
            "table_name": PROMPTS_TABLE_NAME,
            "prompt_id": "AutoClassification_LLM_PROMPT"
        })
        
        try:
            prompt_item = dynamodb_helper.get_item(
                table_name=PROMPTS_TABLE_NAME,
                key={"prompt_id": "AutoClassification_LLM_PROMPT"}
            )
            
            if not prompt_item:
                error_msg = "AutoClassification LLM prompt not found in DynamoDB"
                logger.error("[classify_AutoClassification_llm_node] %s", error_msg)
                raise ValueError(error_msg)
            
            if "PROMPT" not in prompt_item:
                error_msg = "PROMPT field missing in AutoClassification LLM prompt item"
                logger.error("[classify_AutoClassification_llm_node] %s. Available keys: %s",
                           error_msg, list(prompt_item.keys()))
                raise ValueError(error_msg)
            
            prompt_template = prompt_item["PROMPT"]
            
            if not prompt_template:
                error_msg = "AutoClassification LLM prompt is empty"
                logger.error("[classify_AutoClassification_llm_node] %s", error_msg)
                raise ValueError(error_msg)

            logger.info("[classify_AutoClassification_llm_node] ✅ Loaded LLM prompt successfully", extra={
                "prompt_length": len(prompt_template),
                "prompt_preview": prompt_template,
              	"Prompt_table_name":PROMPTS_TABLE_NAME
            })
            
        except ValueError:
            raise
        except Exception as e:
            error_msg = f"Error loading AutoClassification LLM prompt: {str(e)}"
            logger.error("[classify_AutoClassification_llm_node] %s", error_msg, exc_info=True)
            raise RuntimeError(error_msg) from e
        
        # Collect all document types to present to LLM
        category_list = [kg.get("category") for kg in intents if kg.get("category")]
        doc_types_str = "\n- ".join(category_list)

        context_candidates = []
        for kg in intents:
            raw_category = kg.get("category")
            category_name = str(raw_category).strip() if raw_category is not None else ""
            if not category_name:
                continue
            context_candidates.append(str(kg.get("categoryDescription", "")).strip())

        include_doc_type_context = bool(category_list) and any(context_candidates)
        if include_doc_type_context:
            doc_type_context_lines = []
            for kg in intents:
                raw_category = kg.get("category")
                category_name = str(raw_category).strip() if raw_category is not None else ""
                if not category_name:
                    continue
                raw_description = kg.get("categoryDescription")
                category_description = str(raw_description).strip() if raw_description is not None else ""
                doc_type_context_lines.append(f"- {category_name}: {category_description}")
            doc_type_context = "Available Document Types with context:\n" + "\n".join(doc_type_context_lines)
        else:
            doc_type_context = ""

        has_category_list = bool(category_list)
        document_context = state.get("document_context")
        language_code = state.get("language_code", "en")
        field_list_language_code = state.get("fieldListLanguageCode", "")
        logger.info("Document Context : %s",document_context)
        
        descriptions_count = sum(1 for kg in intents if kg.get("category") and kg.get("categoryDescription"))
        category_descriptions_map = {
            kg.get("category"): kg.get("categoryDescription")
            for kg in intents if kg.get("category")
        }
        logger.info("[classify_AutoClassification_llm_node] Preparing document types for LLM", extra={
            "total_categories": len(category_list),
            "categories": category_list,
            "categoryDescription_count": descriptions_count,
            "include_doc_type_context": include_doc_type_context,
            "context_candidates": context_candidates,
            "categoryDescriptions": category_descriptions_map
        })
        
        # Format prompt with all document types
        logger.info("[classify_AutoClassification_llm_node] Formatting prompt template")
        
        try:
            format_args = {
                "doc_type": doc_types_str,
                "doc_type_context": doc_type_context,
                "document_text": redacted_text,
                "document_context": document_context,
                "language_code": language_code,
                "field_list_language_code": field_list_language_code
            }
            
            logger.info("Document Context : %s",document_context)
            logger.info("[classify_AutoClassification_llm_node] Format arguments prepared", extra={
                "format_args_keys": list(format_args.keys()),
                "category_count": len(category_list),
                "document_text_length": len(format_args["document_text"])
            })
            
            classification_prompt = prompt_template.format(**format_args)

            logger.info("[classify_AutoClassification_llm_node] ✅ Prompt formatted successfully", extra={
                "final_prompt_length": len(classification_prompt),
                "final_prompt_preview": classification_prompt,
                "doc_type_context_included": include_doc_type_context,
                "doc_type_context_length": len(doc_type_context) if include_doc_type_context else 0,
                "context_section_removed": not include_doc_type_context
            })
            
        except KeyError as ke:
            error_msg = f"Prompt template missing required placeholder: {ke}"
            logger.error("[classify_AutoClassification_llm_node] %s", error_msg, extra={
                "missing_placeholder": str(ke),
                "available_args": list(format_args.keys()) if 'format_args' in locals() else [],
                "prompt_template_preview": prompt_template
            })
            raise ValueError(error_msg) from ke
        except Exception as e:
            error_msg = f"Error formatting prompt: {str(e)}"
            logger.error("[classify_AutoClassification_llm_node] %s", error_msg, exc_info=True)
            raise
        
        # Load Azure config for LLM service
        logger.info("[classify_AutoClassification_llm_node] Loading Azure configuration")
        try:
            config = AzureConfig.from_env()
            logger.info("[classify_AutoClassification_llm_node] ✅ Loaded config from environment")
        except (ValueError, KeyError) as e:
            logger.info("[classify_AutoClassification_llm_node] Environment config not available, loading from Secrets Manager")
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
            logger.info("[classify_AutoClassification_llm_node] ✅ Loaded config from Secrets Manager")

        # Call LLM for classification
        logger.info("[classify_AutoClassification_llm_node] Calling LLM service", extra={
            "max_tokens": 50,
            "temperature": 0.3,
            "response_format": "text"
        })
        
        llm_service = LLMService(config=config)
        SYSTEM_PROMPT = """You are an expert document classification assistant.

Your task is to identify the correct document type based on the document text and document context (if provided).
In case you are unable to classify or identify the appropriate document type, suggest 1 appropriate and confident
document type and evaluate a confidence score between 0.00 to 1.00.

Rules:
- If document types are provided, analyze the document text and document context (if provided) and select the best
  matching document type from the provided list.
- Evaluate a confidence score between 0.00 to 1.00 for your identified document type.
- Do NOT generate a new document type when a document type list is provided.
- If none of the provided document types match, set Detected_Doc_Type to "NONE" and provide a suggested document type.
- If document types are NOT provided, identify the correct document type using semantic understanding.
- If you cannot determine the document type, set Detected_Doc_Type to "NONE" and provide a suggested document type.
- confidence_score must be a float between 0.00 and 1.00.

Output requirements (STRICT):
- Return ONLY a valid JSON object, no markdown, no prose.
- Use exactly this schema:

if document type identified:
{
    "Detected_Doc_Type": "<matched document type from the list>",
    "Suggested_Doc_Type": "NONE",
    "Confidence_Score": <float between 0.00 and 1.00>
}

if document type not identified:
{
    "Detected_Doc_Type": "NONE",
    "Suggested_Doc_Type": "<your 1 suggested document type>",
    "Confidence_Score": <float between 0.00 and 1.00 for your suggested document type>
}"""
        
        llm_response = await llm_service.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content":  SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": classification_prompt
                }
            ],
            max_tokens=100,
            temperature=0.3,
            response_format="json_object",
            job_id=state.get("job_id"),
            purpose="Classification",
        )
        logger.info(f"LLM Response : {llm_response}")
        
        # Parse LLM JSON response
        logger.info("[classify_AutoClassification_llm_node] Parsing LLM response", extra={
            "llm_response_type": type(llm_response).__name__,
            "llm_response_keys": list(llm_response.keys()) if isinstance(llm_response, dict) else []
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

        logger.info(f"LLM Content : {llm_content}")

        llm_detected_doc_type_raw = parsed_response.get("Detected_Doc_Type") or parsed_response.get("detected_doc_type")
        llm_suggested_doc_type_raw = parsed_response.get("Suggested_Doc_Type") or parsed_response.get("suggested_doc_type")
        llm_confidence_score_raw = parsed_response.get("Confidence_Score") or parsed_response.get("confidence_score")

        llm_detected_doc_type = str(llm_detected_doc_type_raw).strip() if llm_detected_doc_type_raw is not None else None
        llm_suggested_doc_type = str(llm_suggested_doc_type_raw).strip() if llm_suggested_doc_type_raw is not None else None
        try:
            llm_confidence_score = float(llm_confidence_score_raw) if llm_confidence_score_raw is not None else None
            if llm_confidence_score is not None and not (0.0 <= llm_confidence_score <= 1.0):
                logger.warning("[classify_AutoClassification_llm_node] Confidence score out of range: %s", llm_confidence_score_raw)
                llm_confidence_score = None
        except (TypeError, ValueError):
            logger.warning("[classify_AutoClassification_llm_node] Invalid confidence score: %s", llm_confidence_score_raw)
            llm_confidence_score = None

        logger.info("LLM Detected Doc Type : %s", llm_detected_doc_type)
        logger.info("LLM Suggested Doc Type : %s", llm_suggested_doc_type)
        logger.info("LLM Confidence Score : %s", llm_confidence_score)
        
        # Validate if returned doc_type is in our list or exclusive to LLM
        detected_doc_type = None
        is_match = False
        classification_mode = "no_match"
        suggested_doc_type = None

        if llm_suggested_doc_type and llm_suggested_doc_type.strip().upper()!="NONE":
            suggested_doc_type = llm_suggested_doc_type.strip()

        else:
            suggested_doc_type = None

        logger.info("[classify_AutoClassification_llm_node] Validating LLM response against document types")

        if has_category_list:
            for category_name in category_list:
                if llm_detected_doc_type.lower().strip()==category_name.lower().strip():
                    detected_doc_type = category_name
                    is_match = True
                    break

            if not is_match:
                if llm_detected_doc_type and llm_detected_doc_type.strip().upper()!="NONE":
                    detected_doc_type = llm_detected_doc_type.strip()
                    is_match = False
                
                else:
                    detected_doc_type = None
                    is_match = False

        else:
            if llm_detected_doc_type and llm_detected_doc_type.strip().upper()!="NONE":
                detected_doc_type = llm_detected_doc_type.strip()
                is_match = False

            else:
                detected_doc_type = None
                is_match = False
        
        # Build result structure
        llm_result = {
            "detected_doc_type": detected_doc_type,
            "suggested_doc_type":suggested_doc_type,
            "confidence_score": llm_confidence_score,
            "classification_mode": classification_mode,
            "is_match": is_match,
            "llm_raw_response": llm_content
        }
        
        elapsed_ms = (time.time() - start_time) * 1000

        logger.info("[classify_AutoClassification_llm_node] ========== LLM CLASSIFICATION COMPLETE ==========")
        logger.info("[classify_AutoClassification_llm_node] Classification summary", extra={
            "detected_doc_type": detected_doc_type,
            "suggested_doc_type": suggested_doc_type,
            "is_match": is_match,
            "processing_time_ms": elapsed_ms,
            "llm_raw_response": llm_content
        })
        
        return {
            "llm_matched_results": [llm_result],  # Keep as list for compatibility
            "llm_classification_complete": True,
            "detected_doc_type": detected_doc_type,
            "suggested_doc_type":suggested_doc_type,
            "confidence_score": llm_confidence_score,
            "is_match": is_match,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "classify_AutoClassification_llm": elapsed_ms
            }
        }
        
    except ValueError as ve:
        error_msg = f"Validation error in LLM classification: {str(ve)}"
        logger.error("[classify_AutoClassification_llm_node] %s", error_msg)
        return {
            "error": error_msg,
            "status": "error"
        }
    except RuntimeError as runtime_error:
        error_msg = f"Runtime error in LLM classification: {str(runtime_error)}"
        logger.error("[classify_AutoClassification_llm_node] %s", error_msg)
        return {
            "error": error_msg,
            "status": "error"
        }
    except Exception as e:
        error_msg = f"AutoClassification LLM classification failed: {str(e)}"
        logger.error("[classify_AutoClassification_llm_node] Unexpected error: %s", error_msg, exc_info=True, extra={
            "error_type": type(e).__name__,
            "error_details": str(e)
        })
        return {
            "error": error_msg,
            "status": "error"
        }

async def unmask_AutoClassification_values_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    AutoClassification Node 4: Unmask PII values after LLM classification.
    
    Restores original PII values in extracted entities (SIREN, company name)
    using the redaction token mapping.
    
    Args:
        state: Current processing state with redaction_result and extracted entities
        
    Returns:
        Updated state with unmasked entity values
    """
    start_time = time.time()
    logger.info("[unmask_AutoClassification_values_node] Starting PII unmasking for AutoClassification")
    
    try:
        redaction_result = state.get("redaction_result")
        
        if not redaction_result:
            logger.warning("[unmask_AutoClassification_values_node] No redaction result - skipping unmask")
            return {
                **state,
                "unmask_complete": True,
                "status": "processing",
                "node_timings": {
                    **(state.get("node_timings") or {}),
                    "unmask_AutoClassification_values": 0
                }
            }
        
        # Unmask SIREN if present
        extracted_siren = state.get("extracted_siren")
        if extracted_siren:
            unmasked_siren = _unmask_value(extracted_siren, redaction_result)
            if unmasked_siren != extracted_siren:
                logger.info("[unmask_AutoClassification_values_node] Unmasked SIREN: %s -> %s", 
                           extracted_siren, unmasked_siren)
                state["extracted_siren"] = unmasked_siren
        
        # Unmask company name if present
        extracted_company_name = state.get("extracted_company_name")
        if extracted_company_name:
            unmasked_company = _unmask_value(extracted_company_name, redaction_result)
            if unmasked_company != extracted_company_name:
                logger.info("[unmask_AutoClassification_values_node] Unmasked company name: %s -> %s", 
                           extracted_company_name, unmasked_company)
                state["extracted_company_name"] = unmasked_company
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return {
            **state,
            "unmask_complete": True,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "unmask_AutoClassification_values": elapsed_ms
            }
        }
        
    except Exception as e:
        logger.error("[unmask_AutoClassification_values_node] Error unmasking values: %s", str(e))
        return {
            "error": f"AutoClassification value unmasking failed: {str(e)}",
            "status": "error"
        }


async def format_AutoClassification_response_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    AutoClassification Node 5: Format final response in documentsList structure.

    Creates the final response format expected by AutoClassification clients.
    Handles both direct classification and LLM fallback results.
    
    Args:
        state: Current processing state with all classification results
        
    Returns:
        Updated state with final_response and status="success"
    """
    start_time = time.time()
    logger.info("[format_AutoClassification_response_node] Formatting AutoClassification response")
    
    try:
        # Get document information
        document_id = state.get("document_id", "unknown")
        document_name = state["s3_key"].split('/')[-1] if state.get("s3_key") else "unknown.pdf"
        suggestedCategory = state.get("suggested_doc_type")
        detectedCategory = state.get("detected_doc_type")
        confidenceScore = state.get("confidence_score")
        #Debug Log
        logger.info("Detected Category : %s",detectedCategory)
        logger.info("Suggested Category : %s",suggestedCategory)
        logger.info("Confidence Score : %s",confidenceScore)
        
        # Determine final result based on classification method
        if state.get("llm_classification_complete"):
            # LLM fallback was used
            llm_matched_results = state.get("llm_matched_results", [])
            extracted_siren = state.get("extracted_siren")
            extracted_company_name = state.get("extracted_company_name")
            llm_success = False

            if detectedCategory and detectedCategory.upper()!="NONE":
                llm_success = True
            
            # Check if all conditions are met after LLM classification
            siren_found = extracted_siren is not None
            company_found = extracted_company_name is not None
            
            all_conditions_met = llm_success and siren_found and company_found
            
            value_result = "OUI" if all_conditions_met else "NOT OUI"
            classification_method = "LLM_fallback"
            status = "success"
            logger.info("[format_AutoClassification_response_node] LLM fallback result: %s", value_result)
            logger.info("[format_AutoClassification_response_node] LLM Classification Success: %s", llm_success)
            logger.info("[format_AutoClassification_response_node] Category Detected: %s, Category Suggested: %s, SIREN: %s, Company: %s, Mode: %s", 
                       detectedCategory, 
                       suggestedCategory,
                       "Found" if siren_found else "Missing",
                       "FOUND" if company_found else "Missing",
                       classification_method)
        
        else:
            # Direct classification was used
            value_result = state.get("AutoClassification_result", "NOT OUI")
            matched_results = state.get("matched_results", [])
            best_match = state.get("best_match")
            
            if best_match:
                matched_documentIntent = best_match["matched_documentIntent"]
                doc_match_count = best_match["keyword_count"]
                detected_doc_type = best_match["category"]
            else:
                matched_documentIntent = []
                doc_match_count = 0
                detected_doc_type = None

            logger.info("Detected Category : %s",detected_doc_type)    
            classification_method = "direct_keyword"
            classification_mode = "direct_keyword"
            if value_result == "NOT OUI" and matched_documentIntent:
                status = "success"
            else:
                status = "success"
            logger.info("[format_AutoClassification_response_node] Direct classification result: %s", value_result)
        
        # Create document entry as per the classification method
        if classification_method == "direct_keyword":
            document_entry = {
                "documentId": document_id,
                "documentName": document_name,
                "value": value_result,
                "matched_documentIntent": matched_documentIntent,  # Array of matched documentIntent
                "docMatchCount": doc_match_count,
                "detectedCategory": detected_doc_type  # New field for detected category
            }

        else:
            document_entry = {
                "documentId": document_id,
                "documentName":document_name,
                "value":value_result,
                "detectedCategory":detectedCategory,
                "suggestedCategory":suggestedCategory,
                "confidenceScore": confidenceScore
            }
        logger.info("Document Entry : %s",document_entry)

        elapsed_ms = (time.time() - start_time) * 1000
        total_processing_time = sum(state.get("node_timings", {}).values()) + elapsed_ms
        # Create final response structure
        final_response = {
            "bu":state.get("bu",""),
            "version":state.get("version",""),
            "documentsList": [document_entry],
            "status": status,
            "classification_method": classification_method,
            "total_processing_time_ms": total_processing_time
        }
        
        
        
        node_timings = state.get("node_timings", {})
        node_timings["format_AutoClassification_response"] = elapsed_ms

        logger.info("[format_AutoClassification_response_node] AutoClassification processing complete in %.2fms",
                   total_processing_time)
        
        # Log complete response for debugging
        logger.info("[format_AutoClassification_response_node] FINAL AUTOCLASSIFICATION RESPONSE", extra={
            "final_response": final_response,
            "classification_method": classification_method,
            "total_processing_time_ms": total_processing_time
        })
        
        # Return only the final_response content without metadata
        return {
            "final_response": final_response,  # ✅ This is the key field app.py expects!
            "status": "success",
            "processing_time_ms": total_processing_time,
            "node_timings": node_timings,
            "classification_method": classification_method
        }
        
        
    except Exception as e:
        logger.error("[format_AutoClassification_response_node] Error formatting AutoClassification response: %s", str(e))
        return {
            "error": f"AutoClassification response formatting failed: {str(e)}",
            "status": "error"
        }
# Helper functions

def _find_matching_documentIntent(text: str, documentIntent: List[str]) -> List[str]:
    """Find documentIntent that match in the extracted text."""
    text_lower = text.lower()
    matched_documentIntent = []
    
    for keyword in documentIntent:
        if keyword.lower() in text_lower:
            matched_documentIntent.append(keyword)
            logger.debug("DocumentIntent matched: '%s'", keyword)
    
    return matched_documentIntent


def _extract_siren_number(text: str) -> Optional[str]:
    """
    Extract SIREN number using comprehensive regex patterns.
    
    Supports formats:
    - Numéro SIREN: 789 456 123
    - Numéro SIRET: 789 456 123 00027 (extracts first 9 digits)
    - SIREN: 789456123
    - Various separator formats (spaces, dots)
    
    Returns:
        9-digit SIREN number if found, None otherwise
    """
    siren_patterns = [
        # Pattern 1: "Numéro SIREN:" with spaces or dots
        r'Num[ée]ro\s+SIREN\s*[:\-]?\s*(\d{3}[\s\.]?\d{3}[\s\.]?\d{3})\b',
        
        # Pattern 2: "Numéro SIREN:" with no separators
        r'Num[ée]ro\s+SIREN\s*[:\-]?\s*(\d{9})\b',
        
        # Pattern 3: Standard "SIREN:" with no separators
        r'\bSIREN\s*[:\-]?\s*(\d{9})\b',
        
        # Pattern 4: Standard "SIREN:" with spaces or dots
        r'\bSIREN\s*[:\-]?\s*(\d{3}[\s\.]?\d{3}[\s\.]?\d{3})\b',
        
        # Pattern 5: Extract SIREN from SIRET (before the 5-digit establishment code)
        r'Num[ée]ro\s+SIRET\s*[:\-]?\s*(\d{3}[\s\.]?\d{3}[\s\.]?\d{3})[\s\.]?\d{5}\b',
        
        # Pattern 6: Extract SIREN from SIRET without spaces
        r'\bSIRET\s*[:\-]?\s*(\d{9})\d{5}\b',
        
        # Pattern 7: 9-digit pattern near "SIREN" keyword (with separators)
        r'\b(\d{3}[\s\.]?\d{3}[\s\.]?\d{3})\b(?=.*(?:SIREN|Siren|siren))',
        
        # Pattern 8: 9-digit pattern near "SIREN" keyword (no separators)
        r'\b(\d{9})\b(?=.*(?:SIREN|Siren|siren))',
        
        # Pattern 9: Any 9-digit pattern with spaces or dots (fallback)
        r'\b(\d{3}[\s\.]?\d{3}[\s\.]?\d{3})\b',
        
        # Pattern 10: Any 9 consecutive digits (fallback)
        r'\b(\d{9})\b'
    ]
    
    logger.info("[_extract_siren_number] Starting SIREN extraction with %d patterns", len(siren_patterns))
    logger.debug("[_extract_siren_number] Text preview (first 500 chars): %s", text[:500])
    
    for idx, pattern in enumerate(siren_patterns, 1):
        logger.debug("[_extract_siren_number] Trying pattern %d: %s", idx, pattern)
        
        # ✅ Use re.IGNORECASE, re.MULTILINE, and re.DOTALL flags
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE | re.DOTALL)
        
        if matches:
            logger.info("[_extract_siren_number] Pattern %d found %d match(es): %s", 
                       idx, len(matches), matches[:3])  # Show first 3 matches
        
        for match_idx, match in enumerate(matches, 1):
            logger.debug("[_extract_siren_number] Processing match %d/%d: '%s'", 
                        match_idx, len(matches), match)
            
            # Clean the match (remove spaces and dots)
            clean_siren = re.sub(r'[\s\.]', '', match)
            logger.debug("[_extract_siren_number] After cleaning: '%s' (length: %d)", 
                        clean_siren, len(clean_siren))
            
            # Validate: must be exactly 9 digits and not start with 0
            if len(clean_siren) == 9 and clean_siren.isdigit() and not clean_siren.startswith('0'):
                logger.info("[_extract_siren_number] ✅ Found valid SIREN: %s using pattern %d", 
                           clean_siren, idx)
                return clean_siren
            else:
                # Log why validation failed
                validation_issues = []
                if len(clean_siren) != 9:
                    validation_issues.append(f"length={len(clean_siren)} (expected 9)")
                if not clean_siren.isdigit():
                    validation_issues.append("contains non-digits")
                if clean_siren.startswith('0'):
                    validation_issues.append("starts with 0")
                
                logger.debug("[_extract_siren_number] ❌ Validation failed: %s - Issues: %s", 
                            clean_siren, ', '.join(validation_issues))
    
    logger.warning("[_extract_siren_number] ❌ No valid SIREN found after checking %d patterns", 
                  len(siren_patterns))
    return None


def _extract_company_name(text: str) -> Optional[str]:
    """
    Extract French company name using regex patterns.
    
    Returns:
        Company name if found, None otherwise
    """
    company_patterns = [
        # French company types with legal forms
        r'([A-ZÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞß][A-Za-zàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ\s\-&\.]{2,50})\s+(SA|SARL|SAS|EURL|SNC|SCS|SASU)\b',
        
        # With "Société" prefix
        r'Société\s+([A-ZÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ÷øùúûüýþÿ\s\-&\.]{2,50})\s+(SA|SARL|SAS|EURL|SNC|SCS|SASU)\b',
        
        # Multi-line company names
        r'([A-ZÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖ÷øùúûüýþÿ\s\-&\.]{2,50})\s*[\r\n]+\s*(SA|SARL|SAS|EURL|SNC|SCS|SASU)\b',
        
        # Fallback patterns for basic company identification
        r'Raison\s+sociale\s*[:\-]?\s*([A-Za-zàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ\s\-&\.]{3,60})',
        r'Nom\s+de\s+l\'entreprise\s*[:\-]?\s*([A-Za-zàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ\s\-&\.]{3,60})',
        r'Entreprise\s*[:\-]?\s*([A-Za-zàáâãäåæçèéêëìíîïðñòóôõö÷øùúûüýþÿ\s\-&\.]{3,60})'
    ]
    
    for pattern in company_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        if matches:
            if isinstance(matches[0], tuple):
                # For patterns that capture multiple groups (company name + legal form)
                company_name = matches[0][0].strip() if matches[0][0] else ""
                legal_form = matches[0][1].strip() if len(matches[0]) > 1 and matches[0][1] else ""
                full_name = f"{company_name} {legal_form}".strip()
            else:
                # For simple patterns
                full_name = matches[0].strip()
            
            # Clean up whitespace and validate length
            full_name = re.sub(r'\s+', ' ', full_name)
            if 3 <= len(full_name) <= 100:
                logger.debug("Found company name: '%s'", full_name)
                return full_name
    
    return None


def _parse_llm_keyword_response(llm_response: str, input_documentIntent: List[str]) -> List[str]:
    """
    Parse LLM response to extract valid matching documentIntent.
    
    Args:
        llm_response: Raw LLM response content string
        input_documentIntent: Original input documentIntent to validate against
        
    Returns:
        List of validated matching documentIntent
    """
    # ✅ FIX: llm_response is already a string, not a dict
    logger.info("[_parse_llm_keyword_response] Parsing LLM response", extra={
        "llm_response": llm_response,
        "llm_response_type": type(llm_response).__name__,
        "llm_response_length": len(llm_response) if llm_response else 0,
        "input_documentIntent_count": len(input_documentIntent)
    })
    
    if not llm_response or llm_response.upper().strip() == "NONE":
        logger.info("[_parse_llm_keyword_response] LLM returned NONE or empty response")
        return []
    
    # Split by common delimiters
    potential_documentIntent = re.split(r'[,;|\n]', llm_response)
    matched_documentIntent = []
    
    logger.info("[_parse_llm_keyword_response] Found %d potential documentIntent after splitting", 
                len(potential_documentIntent))
    
    # Clean and validate each potential documentIntent
    for potential in potential_documentIntent:
        cleaned = potential.strip().strip('"\'').strip()
        
        if not cleaned:
            continue

        logger.debug("[_parse_llm_keyword_response] Checking potential documentIntent: '%s'", cleaned)
        
        # Check if this documentIntent was in the original input list (case-insensitive)
        for input_keyword in input_documentIntent:
            if cleaned.lower() == input_keyword.lower():
                matched_documentIntent.append(input_keyword)  # Use original casing
                logger.info("[_parse_llm_keyword_response] ✅ Matched documentIntent: '%s'", input_keyword)
                break
    
    logger.info("[_parse_llm_keyword_response] Final matched documentIntent: %s", matched_documentIntent)
    return list(set(matched_documentIntent))  # Remove duplicates

def _unmask_value(masked_value: str, redaction_result) -> str:
    """
    Unmask a value by replacing redaction tokens with original values.
    
    Args:
        masked_value: Value that may contain redaction tokens
        redaction_result: Redaction result containing token mappings
        
    Returns:
        Unmasked value with original PII restored
    """
    if not masked_value or not redaction_result:
        return masked_value
    
    unmasked_value = str(masked_value)
    
    # Replace each token with its original value
    for token in redaction_result.tokens:
        unmasked_value = unmasked_value.replace(
            token.token_id,
            token.original_value
        )
    
    return unmasked_value
