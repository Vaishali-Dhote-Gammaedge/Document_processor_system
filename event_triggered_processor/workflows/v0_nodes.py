"""
Version 0 Pipeline Nodes — Unified Classify + Schema-Driven Extraction.

Pipeline:
    v0_extract_text  (reuses extract_text_node from nodes.py)
    v0_redact_pii    (reuses redact_pii_node from nodes.py)
    v0_resolve_schema  ← defined here
    v0_extract_fields  (reuses extract_fields_node from nodes.py)
    v0_unmask_values   (reuses unmask_values_node from nodes.py)
    v0_format_response (reuses format_response_node from nodes.py)
    v0_export_to_excel (reuses export_to_excel_node_default from nodes.py)

DynamoDB tables (via env vars):
    INTENTS_TABLE_NAME  — global intents: {document_type, documentIntent[], intentsMatchType}
    SCHEMA_TABLE_NAME   — schema by composite key BU#document_type: {fieldList[], gridList[]}
"""

import json
import os
import time
from typing import Dict, Any

import boto3

from services.config import AzureConfig
from services.llm_service import LLMService
from utils import DynamoDBHelper
from prompts.system_prompts import V0_LLMClassification_system_prompt
from aws_lambda_powertools import Logger

logger = Logger(service="event-processor-v3-langgraph")

AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
SECRETS_NAME = os.environ.get("SECRETS_NAME", "olympus/staging")
INTENTS_TABLE_NAME = os.environ.get("INTENTS_TABLE_NAME", "")
SCHEMA_TABLE_NAME = os.environ.get("SCHEMA_TABLE_NAME", "")
PROMPTS_TABLE_NAME = os.environ.get("PROMPTS_TABLE_NAME", "")

dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)

# ---------------------------------------------------------------------------
# Prompt keys
# ---------------------------------------------------------------------------
CLASSIFICATION_SYSTEM_PROMPT_ID = "V0_LLMClassification_system_prompt"   # local — system_prompts.py
CLASSIFICATION_USER_PROMPT_ID   = "AutoClassification_LLM_PROMPT"         # DynamoDB — same as WelcomePack
EXTRACTION_PROMPT_ID = "RawTextToLLM_PROMPT"  # same as version 1


def _fetch_classification_prompt() -> str:
    """Return the V0 classification system prompt from system_prompts.py."""
    return V0_LLMClassification_system_prompt


# ---------------------------------------------------------------------------
# Node 3 of version 0 pipeline
# ---------------------------------------------------------------------------
async def resolve_doc_type_and_schema_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Version 0 Node 3: Resolve document type and fetch extraction schema.

    Resolution order:
    1. payload_document_type present  -> use it directly for schema lookup.
       No matching schema found       -> fail as unsupported.
    2. payload_document_type absent   -> exact keyword intent match on RAW
                                         extracted_text (before redaction) so
                                         intent keywords are never masked.
    3. No intent match                -> classification LLM on redacted_text
                                         (PII-safe for external LLM call).
    4. Low LLM confidence             -> still proceed (low confidence is not a blocker).
    5. Resolved type has no schema
       for BU + document_type         -> fail as unsupported.
    6. On success                     -> inject field_list + gridlist into state
                                         so extract_fields_node can run.

    Args:
        state: Must contain  extracted_text  (raw) and  redacted_text  and  bu.
               Optionally contains  payload_document_type  (per-file, from documentCategory).

    Returns:
        Updated state with resolved_document_type, field_list, gridlist,
        classification_source — OR error + unsupported_reason on failure.
    """
    start_time = time.time()
    logger.info("[v0][resolve_doc_type_and_schema_node] Starting for document %s", state.get("document_id"))

    try:
        bu = (state.get("bu") or "").strip()
        extracted_text = state.get("extracted_text", "")  # raw text — used for intent matching
        redacted_text = state.get("redacted_text", "")    # redacted text — used for LLM fallback only
        payload_doc_type = (state.get("payload_document_type") or "").strip()
        allowed_categories = state.get("allowed_categories") or []

        if not extracted_text:
            logger.warning("[v0][resolve_doc_type_and_schema_node] extracted_text is empty; intent match will be skipped")

        resolved_doc_type = None
        classification_source = None
        intents_table = None  # will be reused in step 3 if step 2 loaded it

        # ------------------------------------------------------------------
        # STEP 1: payload documentType provided — skip classification entirely.
        #         Also applies when DocCategory (top-level) has exactly 1 value —
        #         single category means the caller already knows the doc type.
        # ------------------------------------------------------------------
        effective_doc_type = payload_doc_type or (
            allowed_categories[0] if len(allowed_categories) == 1 else None
        )
        if effective_doc_type:
            source_field = "documentCategory (per-doc)" if payload_doc_type else "DocCategory (top-level, single value)"
            logger.info(
                "[v0][resolve_doc_type_and_schema_node] Document type provided via %s: '%s'. "
                "Skipping intent match and LLM classification — going directly to schema lookup.",
                source_field, effective_doc_type
            )
            resolved_doc_type = effective_doc_type
            classification_source = "payload"

        else:
            # redacted_text is required for intent match and LLM classification
            if not redacted_text:
                return {
                    "error": "[v0] resolve_doc_type_and_schema: redacted_text is empty and no document type provided",
                    "status": "error"
                }
            # ------------------------------------------------------------------
            # STEP 2: Exact keyword intent match (global intents table)
            # ------------------------------------------------------------------
            if not INTENTS_TABLE_NAME:
                logger.warning(
                    "[v0][resolve_doc_type_and_schema_node] INTENTS_TABLE_NAME not configured; skipping intent match"
                )
            else:
                try:
                    dynamo_resource = boto3.resource("dynamodb", region_name=AWS_REGION)
                    intents_table = dynamo_resource.Table(INTENTS_TABLE_NAME)
                    scan_resp = intents_table.scan()
                    intent_records = scan_resp.get("Items", [])
                    logger.info(
                        "[v0][resolve_doc_type_and_schema_node] Loaded %d intent records from %s",
                        len(intent_records), INTENTS_TABLE_NAME
                    )

                    # Filter to allowed_categories if provided
                    if allowed_categories:
                        intent_records = [
                            r for r in intent_records
                            if r.get("document_type", "") in allowed_categories
                        ]
                        logger.info(
                            "[v0][resolve_doc_type_and_schema_node] Filtered to %d records matching allowed_categories: %s",
                            len(intent_records), allowed_categories
                        )

                    # Use RAW extracted text for intent matching so keywords
                    # are never accidentally redacted before comparison.
                    text_lower = extracted_text.lower()
                    best_intent_match = None
                    best_match_count = 0

                    for record in intent_records:
                        doc_type_candidate = record.get("document_type", "")
                        document_intents = record.get("documentIntent", [])
                        match_type = (record.get("intentsMatchType") or "OR").upper()

                        if not doc_type_candidate or not document_intents:
                            continue

                        matched = [kw for kw in document_intents if kw.lower().strip() in text_lower]

                        if match_type == "AND":
                            is_match = len(matched) == len(document_intents)
                        else:  # OR
                            is_match = len(matched) > 0

                        if is_match and len(matched) > best_match_count:
                            best_match_count = len(matched)
                            best_intent_match = doc_type_candidate

                    if best_intent_match:
                        resolved_doc_type = best_intent_match
                        classification_source = "intent_exact"
                        logger.info(
                            "[v0][resolve_doc_type_and_schema_node] Intent match -> %s (%d keyword(s) matched)",
                            resolved_doc_type, best_match_count
                        )

                except Exception as intent_err:
                    logger.warning(
                        "[v0][resolve_doc_type_and_schema_node] Intent table scan failed: %s", str(intent_err)
                    )

            # ------------------------------------------------------------------
            # STEP 3: LLM fallback classification on already-redacted text
            # ------------------------------------------------------------------
            if not resolved_doc_type:
                logger.info("[v0][resolve_doc_type_and_schema_node] No intent match; calling classification LLM")
                try:
                    # Use allowed_categories to restrict LLM options if provided,
                    # otherwise collect all doc types from intents table.
                    available_types = []
                    if allowed_categories:
                        available_types = allowed_categories
                    elif INTENTS_TABLE_NAME and intents_table is not None:
                        try:
                            scan_resp2 = intents_table.scan(ProjectionExpression="document_type")
                            available_types = [
                                r["document_type"]
                                for r in scan_resp2.get("Items", [])
                                if r.get("document_type")
                            ]
                        except Exception:
                            pass

                    doc_types_str = "\n- ".join(available_types) if available_types else "(no predefined types)"

                    # Build doc_type_context (category + description) — same as WelcomePack
                    if intents_table is not None:
                        try:
                            full_scan = intents_table.scan()
                            all_records = full_scan.get("Items", [])
                            if allowed_categories:
                                all_records = [r for r in all_records if r.get("document_type") in allowed_categories]
                            context_lines = [
                                f"- {r['document_type']}: {r.get('categoryDescription', '').strip()}"
                                for r in all_records
                                if r.get("document_type") and r.get("categoryDescription")
                            ]
                            doc_type_context = (
                                "Available Document Types with context:\n" + "\n".join(context_lines)
                                if context_lines else ""
                            )
                        except Exception:
                            doc_type_context = ""
                    else:
                        doc_type_context = ""

                    # Fetch user prompt template from DynamoDB (same key as WelcomePack)
                    if not PROMPTS_TABLE_NAME:
                        raise RuntimeError("PROMPTS_TABLE_NAME env var not configured")

                    prompt_item = dynamodb_helper.get_item(
                        table_name=PROMPTS_TABLE_NAME,
                        key={"prompt_id": CLASSIFICATION_USER_PROMPT_ID}
                    )
                    if not prompt_item or not prompt_item.get("PROMPT"):
                        raise RuntimeError(
                            f"Classification user prompt '{CLASSIFICATION_USER_PROMPT_ID}' "
                            f"not found or 'PROMPT' field missing in DynamoDB table '{PROMPTS_TABLE_NAME}'"
                        )

                    document_context = state.get("document_context", "")
                    classification_prompt = prompt_item["PROMPT"].format(
                        doc_type=doc_types_str,
                        doc_type_context=doc_type_context,
                        document_text=redacted_text,
                        document_context=document_context,
                    )
                    logger.info(
                        "[v0][resolve_doc_type_and_schema_node] Classification user prompt loaded and formatted "
                        "(length=%d)", len(classification_prompt)
                    )

                    try:
                        config = AzureConfig.from_env()
                    except (ValueError, KeyError):
                        config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)

                    llm_service = LLMService(config=config)
                    classification_prompt_text = _fetch_classification_prompt()
                    llm_resp = await llm_service.chat_completion(
                        messages=[
                            {"role": "system", "content": classification_prompt_text},
                            {"role": "user", "content": classification_prompt},
                        ],
                        max_tokens=100,
                        temperature=0.3,
                        response_format="json_object",
                        job_id=state.get("job_id"),
                        purpose="Classification",
                    )

                    raw_content = (
                        llm_resp.get("content", "{}") if isinstance(llm_resp, dict) else str(llm_resp)
                    )
                    parsed = json.loads(raw_content) if isinstance(raw_content, str) else raw_content

                    llm_detected = (parsed.get("Detected_Doc_Type") or "").strip()
                    llm_suggested = (parsed.get("Suggested_Doc_Type") or "").strip()
                    llm_confidence = parsed.get("Confidence_Score")

                    logger.info(
                        "[v0][resolve_doc_type_and_schema_node] LLM result: detected=%s suggested=%s confidence=%s",
                        llm_detected, llm_suggested, llm_confidence
                    )

                    # Low confidence is NOT a blocker — still proceed
                    if llm_detected and llm_detected.upper() != "NONE":
                        resolved_doc_type = llm_detected
                    elif llm_suggested and llm_suggested.upper() != "NONE":
                        resolved_doc_type = llm_suggested

                    if resolved_doc_type:
                        classification_source = "llm_fallback"
                        logger.info(
                            "[v0][resolve_doc_type_and_schema_node] ✅ Document type resolved via LLM: '%s' "
                            "(confidence=%s)",
                            resolved_doc_type, llm_confidence
                        )
                    else:
                        logger.warning(
                            "[v0][resolve_doc_type_and_schema_node] ⚠️ LLM could not determine document type. "
                            "Raw LLM response: %s", raw_content
                        )

                except Exception as llm_err:
                    logger.error(
                        "[v0][resolve_doc_type_and_schema_node] LLM classification error: %s", str(llm_err)
                    )

        # ------------------------------------------------------------------
        # STEP 4: Still no doc type resolved — fail the file
        # ------------------------------------------------------------------
        if not resolved_doc_type:
            msg = "Could not determine document type via payload, intent match, or LLM classification"
            logger.warning("[v0][resolve_doc_type_and_schema_node] %s", msg)
            return {
                "error": msg,
                "unsupported_reason": msg,
                "status": "error",
            }

        logger.info(
            "[v0][resolve_doc_type_and_schema_node] ✅ Resolved document type: '%s' via source: '%s'",
            resolved_doc_type, classification_source
        )

        # ------------------------------------------------------------------
        # STEP 5: Fetch schema from DynamoDB by schema_key
        # ------------------------------------------------------------------
        if not SCHEMA_TABLE_NAME:
            return {
                "error": "SCHEMA_TABLE_NAME env var not configured",
                "status": "error",
            }

        logger.info(
            "[v0][resolve_doc_type_and_schema_node] Fetching schema for schema_key: %s from table: %s",
            resolved_doc_type, SCHEMA_TABLE_NAME
        )

        schema_item = dynamodb_helper.get_item(
            table_name=SCHEMA_TABLE_NAME,
            key={"schema_key": resolved_doc_type}
        )

        if not schema_item:
            msg = (
                f"No schema found for document type '{resolved_doc_type}' "
                f"(lookup key schema_key={resolved_doc_type})"
            )
            logger.warning("[v0][resolve_doc_type_and_schema_node] ⚠️ %s", msg)
            return {
                "error": msg,
                "unsupported_reason": msg,
                "resolved_document_type": resolved_doc_type,
                "classification_source": classification_source,
                "status": "error",
            }

        field_list = schema_item.get("fieldList", [])
        grid_list = schema_item.get("gridList", [])

        logger.info(
            "[v0][resolve_doc_type_and_schema_node] ✅ Schema fetched for '%s': fields=%d grids=%d. "
            "fieldList=%s | gridList=%s",
            resolved_doc_type, len(field_list), len(grid_list),
            [f.get("fieldName") for f in field_list] if field_list else [],
            [g.get("gridName") for g in grid_list] if grid_list else []
        )

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(
            "[v0][resolve_doc_type_and_schema_node] Success: doc_type=%s source=%s "
            "fields=%d grids=%d (%.0f ms)",
            resolved_doc_type, classification_source, len(field_list), len(grid_list), elapsed_ms
        )

        return {
            "resolved_document_type": resolved_doc_type,
            "classification_source": classification_source,
            "field_list": field_list,
            "gridlist": grid_list,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "resolve_doc_type_and_schema": elapsed_ms,
            },
        }

    except Exception as e:
        logger.error(
            "[v0][resolve_doc_type_and_schema_node] Unexpected error: %s", str(e), exc_info=True
        )
        return {
            "error": f"resolve_doc_type_and_schema failed: {str(e)}",
            "status": "error",
        }
