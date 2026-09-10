"""
Version 2e workflow for large PDFs.

Pipeline:
  v2e_extract_text -> [<=5 pages: fall back to v2] / [>5: continue]
    -> v2e_redact_pii
    -> v2e_locate_pages       (1st LLM call: field -> page numbers)
    -> v2e_image_extraction   (unique pages -> single or chunked ImageToLLM)
    -> v2e_consolidate -> END

For small documents (<= 5 pages), routing falls back to version 2.
"""

import asyncio
import json
import os
import time
from typing import Dict, Any

from aws_lambda_powertools import Logger

from workflows.state import ProcessingState
from workflows.nodes import extract_text_node, redact_pii_node 
from workflows.Gneric_Img_Extrct_node import (
    node1_ocr_extraction,
    node2_pii_redaction,
    node3_pii_polygon_mapping,
    node4_image_masking,
    node5_vision_llm_extraction,
    node6_unredaction,
)
from models.input_schema import FieldDefinition
from services.llm_service import LLMService
from services.config import AzureConfig
from utils import DynamoDBHelper, S3Helper

logger = Logger(service="event-processor-v3-langgraph")

# Environment variables
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")
SECRETS_NAME = os.environ.get("SECRETS_NAME", "olympus/staging")
PROMPTS_TABLE_NAME = os.environ.get("PROMPTS_TABLE_NAME", "olympus-prompts")

dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)
s3_helper = S3Helper(region_name=AWS_REGION)

MAX_PAGES_PER_LLM = int(os.environ.get("MAX_PAGES_PER_LLM", "5"))

# Page-count check
V2E_MIN_PAGES = 5

# Max chunks processed at the same time
V2E_MAX_CONCURRENT_CHUNKS = int(os.environ.get("V2E_MAX_CONCURRENT_CHUNKS", "3"))

async def v2e_extract_text(state: ProcessingState) -> ProcessingState:
    """
    Step 1: Extract full document text and compute total_pages for fallback/continue routing.
    """
    start_time = time.time()
    logger.info("[v2e_extract_text] Starting full-text extraction for v2e")
    result = await extract_text_node(state)
    if result.get("error"):
        return result

    # Determine total page count from the extracted pages
    total_pages = None
    try:
        pages = json.loads(result.get("extracted_text", "[]"))
        if not isinstance(pages, list):
            raise ValueError("extracted_text is not a list of pages")
        total_pages = len(pages)
    except Exception as e:
        logger.error("[v2e_extract_text] Could not parse pages for page count: %s", str(e))
        return {
            "error": f"v2e page-count parse failed: {str(e)}",
            "status": "error",
        }

    elapsed_ms = (time.time() - start_time) * 1000
    logger.info("[v2e_extract_text] Extraction complete", extra={
        "total_pages": total_pages,
        "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
    })
    return {**result, "total_pages": total_pages}


def route_after_v2e_extract(state: ProcessingState) -> str:
    """
    Route by page count: small docs go to v2 fallback, large docs stay in v2e.
    """
    if state.get("error"):
        return "error"
    total_pages = state.get("total_pages")
    if total_pages is None:
        logger.error("[v2e] Missing total_pages after v2e_extract_text")
        return "error"
    if total_pages <= V2E_MIN_PAGES:
        logger.info("[v2e] Small document -> fallback to version 2",
                    extra={"total_pages": total_pages})
        return "fallback_v2"
    logger.info("[v2e] Large document -> continue v2e", extra={"total_pages": total_pages})
    return "continue"


async def v2e_redact_pii(state: ProcessingState) -> ProcessingState:
    """Step 2: Redact PII by reusing the base redact_pii_node."""
    start_time = time.time()
    logger.info("[v2e_redact_pii] Redacting PII for v2e")
    result = await redact_pii_node(state)
    if not result.get("error"):
        elapsed_ms = (time.time() - start_time) * 1000
        logger.info("[v2e_redact_pii] Redaction complete", extra={
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
        })
    return result


async def v2e_locate_pages(state: ProcessingState) -> ProcessingState:
    """
    Step 3: locate each field's page number(s).

    Sends the redacted text (page by page) + the field list using the
    VERSION_2E_PROMPT and stores the field -> page(s) mapping in field_page_map.
    """
    start_time = time.time()
    logger.info("[v2e_locate_pages] Starting page-location LLM call")

    try:
        redacted_text = state.get("redacted_text", "")
        if not redacted_text:
            raise ValueError("No redacted text available for page location")

        document_id = state.get("document_id", "")
        language_code = state.get("language_code", "en")
        document_context = state.get("document_context", "") or ""
        field_objects = [FieldDefinition(**f) for f in state.get("field_list", [])]

        # Build the field list for the prompt (fieldKey + fieldName + fieldContext)
        fields_list = "\n".join(
            f'- fieldKey: "{f.fieldKey}", fieldName: "{f.fieldName}"'
            + (f', fieldContext: "{f.fieldContext}"' if f.fieldContext else "")
            for f in field_objects
        )

        prompt_item = dynamodb_helper.get_item(
            table_name=PROMPTS_TABLE_NAME,
            key={"prompt_id": "VERSION_2E_PROMPT"},
        )
        if not prompt_item or "PROMPT" not in prompt_item:
            raise ValueError("VERSION_2E_PROMPT not found or missing PROMPT field in DynamoDB")

        prompt_template = str(prompt_item["PROMPT"])
        user_prompt = prompt_template.format(
            language_code=language_code,
            document_id=document_id,
            document_context=document_context,
            fields_list=fields_list,
            document_text=redacted_text,
        )
        logger.info("[v2e_locate_pages] COMPLETE PROMPT SENT TO LLM", extra={
            "complete_prompt": user_prompt,
            "document_id": document_id,
            "language_code": language_code,
            "document_context": document_context,
            "num_fields": len(field_objects),
            "prompt_length": len(user_prompt),
            "redacted_text_length": len(redacted_text),
        })

        # Load Azure config and call the LLM
        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)

        llm_service = LLMService(config=config)
        llm_response_dict = await llm_service.chat_completion(
            messages=[{"role": "user", "content": user_prompt}],
            job_id=state.get("job_id"),
            purpose="RawTextToLLM_2e",
        )

        logger.info("[v2e_locate_pages] Raw LLM response before JSON parse", extra={
            "llm_response_keys": list(llm_response_dict.keys()) if isinstance(llm_response_dict, dict) else [],
            "llm_response_content_preview": str(llm_response_dict.get("content", ""))[:4000]
            if isinstance(llm_response_dict, dict) else str(llm_response_dict)[:4000],
        })

        raw_content = llm_response_dict.get("content", llm_response_dict)
        if isinstance(raw_content, (dict, list)):
            parsed_content = raw_content
        else:
            content = str(raw_content or "").strip()
            if content.startswith("```"):
                if content.startswith("```json"):
                    content = content[len("```json"):]
                else:
                    content = content[len("```"):]
                if content.endswith("```"):
                    content = content[:-3]
                content = content.strip()
            if not content:
                raise ValueError("LLM returned empty content for page location")
            parsed_content = json.loads(content)

        # Expected format: [{"fieldKey": pageNumber}] or [{"fieldKey": [pageNumbers]}]
        if not isinstance(parsed_content, list):
            raise ValueError(
                f"locate-pages LLM response must be a JSON array, got {type(parsed_content).__name__}"
            )

        field_page_map = []
        for item in parsed_content:
            if not isinstance(item, dict):
                continue
            for field_key, page_numbers in item.items():
                if not field_key:
                    continue
                if not isinstance(page_numbers, list):
                    page_numbers = [page_numbers] if page_numbers not in (None, "", "NA") else []
                field_page_map.append({
                    "fieldKey": field_key,
                    "pageNumbers": page_numbers,
                })

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info("[v2e_locate_pages] Page location complete", extra={
            "fields_located": len(field_page_map),
            "field_page_map": field_page_map,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
        })
        return {
            "field_page_map": field_page_map,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "v2e_locate_pages": elapsed_ms,
            },
        }

    except Exception as e:
        logger.error("[v2e_locate_pages] Error locating pages: %s", str(e))
        return {
            "error": f"v2e page location failed: {str(e)}",
            "status": "error",
        }


async def v2e_image_extraction(state: ProcessingState) -> ProcessingState:
    """
    Step 4: Image extraction.

    Computes the unique pages that contain fields, then splits them into chunks
    of MAX_PAGES_PER_LLM. Each chunk is image-processed via the version 2 flow;
    a single chunk is just the "few pages" path.
    """
    start_time = time.time()
    logger.info("[v2e_image_extraction] Building page plan from located pages")

    try:
        field_page_map = state.get("field_page_map", [])
        unique_pages = _collect_unique_pages(field_page_map)
        if not unique_pages:
            logger.warning("[v2e_image_extraction] No pages identified; continuing with NA fallback")
            return {
                "v2e_page_chunks": [],
                "v2e_chunk_results": [],
                "no_pages_identified": True,
                "status": "processing",
                "node_timings": {
                    **(state.get("node_timings") or {}),
                    "v2e_image_extraction": (time.time() - start_time) * 1000,
                },
            }

        page_chunks = _chunk_pages(unique_pages, MAX_PAGES_PER_LLM)
        logger.info("[v2e_image_extraction] Page plan ready", extra={
            "unique_pages": unique_pages,
            "num_chunks": len(page_chunks),
            "chunk_size": MAX_PAGES_PER_LLM,
            "page_chunks": page_chunks,
        })

        # Download the original PDF once, then process the chunks through the version 2 image pipeline. 
        pdf_bytes = s3_helper.download_file(state["s3_bucket"], state["s3_key"])
        semaphore = asyncio.Semaphore(V2E_MAX_CONCURRENT_CHUNKS)

        async def _process_chunk_limited(chunk_pages, idx):
            async with semaphore:
                return await _process_chunk(state, pdf_bytes, chunk_pages, idx)

        
        chunk_results = await asyncio.gather(*[
            asyncio.create_task(
                _process_chunk_limited(chunk_pages, idx),
                name=f"v2e-chunk-{idx}-pages-{chunk_pages[0]}-{chunk_pages[-1]}",
            )
            for idx, chunk_pages in enumerate(page_chunks)
        ])

        logger.info("[v2e_image_extraction] All chunks processed", extra={
            "num_chunks": len(chunk_results),
            "failed_chunks": sum(1 for r in chunk_results if r.get("error"))
        })
        return {
            "v2e_page_chunks": page_chunks,
            "v2e_chunk_results": list(chunk_results),
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "v2e_image_extraction": (time.time() - start_time) * 1000,
            },
        }

    except Exception as e:
        logger.error("[v2e_image_extraction] Error building page plan: %s", str(e))
        return {
            "error": f"v2e image extraction failed: {str(e)}",
            "status": "error",
        }


async def v2e_consolidate(state: ProcessingState) -> ProcessingState:
    """
    Step 5: Consolidate the per-chunk results into one final response.

    Merge rules:
    - Fields are merged by fieldKey; values from all chunks are combined and
      empty/"NA" placeholders are dropped when a real value exists.
    - gridValuesList from all chunks is concatenated.
    The final_response shape matches version 2 (node7_format_validate).
    """
    start_time = time.time()
    logger.info("[v2e_consolidate] Consolidating chunk results")

    try:
        chunk_results = state.get("v2e_chunk_results", []) or []
        document_id = state.get("document_id", "")
        meta_data = state.get("meta_data", False) or False

        def _remap_page_number(page_value: Any, chunk_pages: list) -> Any:
            """Map chunk-local page numbers (1..N) back to original document pages."""
            text = str(page_value).strip()
            if text in ("", "NA", "None", "null"):
                return page_value
            try:
                page_idx = int(text)
            except (ValueError, TypeError):
                return page_value

            if 1 <= page_idx <= len(chunk_pages):
                return str(chunk_pages[page_idx - 1])
            return page_value

        def _remap_grid_pages(grid_item: dict, chunk_pages: list) -> None:
            if not isinstance(grid_item, dict):
                return

            if "pageNumber" in grid_item:
                grid_item["pageNumber"] = _remap_page_number(grid_item.get("pageNumber", ""), chunk_pages)

            for row in grid_item.get("rowList", []) or []:
                if not isinstance(row, dict):
                    continue
                if "pageNumber" in row:
                    row["pageNumber"] = _remap_page_number(row.get("pageNumber", ""), chunk_pages)

                for field_item in row.get("fieldValuesList", []) or []:
                    if not isinstance(field_item, dict):
                        continue
                    for fv in field_item.get("fieldValues", []) or []:
                        if not isinstance(fv, dict):
                            continue
                        if "pageNumber" in fv:
                            fv["pageNumber"] = _remap_page_number(fv.get("pageNumber", ""), chunk_pages)

        field_name_to_key = {
            str(f.get("fieldName", "")).strip(): str(f.get("fieldKey", "")).strip()
            for f in (state.get("field_list") or [])
            if str(f.get("fieldName", "")).strip() and str(f.get("fieldKey", "")).strip()
        }

        # 1) Merge fields (by fieldKey) and grids across all successful chunks
        merged_fields: Dict[str, Any] = {}
        merged_grids: list = []

        for chunk_index, chunk in enumerate(chunk_results):
            if chunk.get("error"):
                continue
            data = chunk.get("data") or {}
            if not isinstance(data, dict):
                continue
            chunk_pages = chunk.get("pages", []) or []
            if not isinstance(chunk_pages, list):
                chunk_pages = []

            chunk_grids = data.get("gridValuesList", [])
            if not isinstance(chunk_grids, list):
                chunk_grids = []
            for grid_item in chunk_grids:
                _remap_grid_pages(grid_item, chunk_pages)

            field_items = []
            chunk_field_values_list = data.get("fieldValuesList", [])
            if isinstance(chunk_field_values_list, list) and chunk_field_values_list:
                # Metadata path can already return canonical fieldValuesList shape.
                # Reuse it directly instead of treating the entire list as one field value.
                for field_item in chunk_field_values_list:
                    if not isinstance(field_item, dict):
                        continue

                    raw_fk = str(field_item.get("fieldKey", "")).strip()
                    raw_fn = str(field_item.get("fieldName", raw_fk)).strip() or raw_fk
                    if not raw_fk and not raw_fn:
                        continue

                    canonical_fk = field_name_to_key.get(raw_fn, raw_fk or raw_fn)

                    raw_values = field_item.get("fieldValues", [])
                    if isinstance(raw_values, dict):
                        raw_values = [raw_values]
                    if not isinstance(raw_values, list):
                        raw_values = []

                    normalized_values = []
                    for value_item in raw_values:
                        if not isinstance(value_item, dict):
                            continue
                        remapped_page_number = _remap_page_number(
                            value_item.get("pageNumber", ""), chunk_pages
                        )
                        normalized_values.append({
                            "retrievedValue": value_item.get("retrievedValue", "NA"),
                            "confidenceScore": value_item.get("confidenceScore", ""),
                            "pageNumber": remapped_page_number,
                            "sectionName": value_item.get("sectionName", ""),
                            # Always force the correct documentId — never trust the LLM's value
                            "documentId": document_id,
                        })

                    if not normalized_values:
                        normalized_values = [{
                            "retrievedValue": "NA",
                            "confidenceScore": "",
                            "pageNumber": "",
                            "sectionName": "",
                            "documentId": document_id,
                        }]

                    field_items.append({
                        "fieldKey": canonical_fk,
                        "fieldName": raw_fn,
                        "fieldValues": normalized_values,
                    })
            else:
                for field_name, value in data.items():
                    if field_name in ("gridValuesList", "fieldValuesList"):
                        continue

                    canonical_fk = field_name_to_key.get(field_name, field_name)

                    field_items.append({
                        "fieldKey": canonical_fk,
                        "fieldName": field_name,
                        "fieldValues": [{
                            "retrievedValue": value,
                            "confidenceScore": "",
                            "sectionName": "",
                        }],
                    })
                
            for field_item in field_items or []:
                fk = field_item.get("fieldKey")
                if not fk:
                    continue
                if fk not in merged_fields:
                    merged_fields[fk] = field_item
                else:
                    merged_fields[fk].setdefault("fieldValues", []).extend(
                        field_item.get("fieldValues", []) or []
                    )
            merged_grids.extend(chunk_grids)
        # Grid cleanup: keep the version with the most real values.
        def _grid_real_count(g: dict) -> int:
            return sum(
                str(fv.get("retrievedValue", "")).strip() not in ("", "NA", "None", "null")
                for row in g.get("rowList", []) or []
                for fi in row.get("fieldValuesList", []) or []
                for fv in fi.get("fieldValues", []) or []
            )

        best_by_key: dict[str, dict] = {}
        for grid_item in merged_grids:
            key = str(grid_item.get("gridKey", "")).strip().lower()
            if not key:
                continue
            if key not in best_by_key or _grid_real_count(grid_item) > _grid_real_count(best_by_key[key]):
                best_by_key[key] = grid_item
        merged_grids = list(best_by_key.values())

        # Always force the correct documentId on every grid + row fieldValue —
        # regardless of meta_data — since node7_format_validate (which normally
        # does this) is never run per-chunk in the v2e pipeline (_process_chunk
        # only runs node1..node6). Without this, non-metaData grids keep
        # whatever (often empty/wrong) documentId the LLM returned.
        for grid_item in merged_grids:
            if not isinstance(grid_item, dict):
                continue
            # Rebuild the dict so documentId appears right after gridKey/gridName
            # (instead of being appended at the end) — matches the key order used
            # elsewhere (node7_format_validate) for consistency in the API response.
            reordered = {
                "gridKey": grid_item.get("gridKey", ""),
                "gridName": grid_item.get("gridName", grid_item.get("gridKey", "")),
                "documentId": document_id,
            }
            reordered.update({
                k: v for k, v in grid_item.items()
                if k not in ("gridKey", "gridName", "documentId")
            })
            grid_item.clear()
            grid_item.update(reordered)
            for row in grid_item.get("rowList", []) or []:
                if not isinstance(row, dict):
                    continue
                for field_item in row.get("fieldValuesList", []) or []:
                    if not isinstance(field_item, dict):
                        continue
                    for fv in field_item.get("fieldValues", []) or []:
                        if not isinstance(fv, dict):
                            continue
                        fv["documentId"] = document_id

        if meta_data:
            for grid_item in merged_grids:
                if not isinstance(grid_item, dict):
                    continue
                grid_item.setdefault("pageNumber", "")
                grid_item.setdefault("sectionName", "")
                grid_item.setdefault("confidenceScore", "")
                for row in grid_item.get("rowList", []) or []:
                    if not isinstance(row, dict):
                        continue
                    row.setdefault("pageNumber", "")
                    row.setdefault("sectionName", "")
                    row.setdefault("confidenceScore", "")
                    for field_item in row.get("fieldValuesList", []) or []:
                        if not isinstance(field_item, dict):
                            continue
                        for fv in field_item.get("fieldValues", []) or []:
                            if not isinstance(fv, dict):
                                continue
                            fv.setdefault("retrievedValue", "NA")
                            fv.setdefault("confidenceScore", "")
                            fv.setdefault("pageNumber", "")
                            fv.setdefault("sectionName", "")

        # 2) Clean each field's values + stamp documentId
        def _is_real(v):
            return str(v.get("retrievedValue", "")).strip() not in ("", "NA", "None", "null")

        final_fields = []
        for fk, field_item in merged_fields.items():
            values = field_item.get("fieldValues", []) or []
            real_values = [v for v in values if _is_real(v)]
            seen_rv: set = set()
            deduped = []
            for v in (real_values if real_values else values):
                rv = str(v.get("retrievedValue", ""))
                if rv not in seen_rv:
                    seen_rv.add(rv)
                    deduped.append(v)
            chosen_values = deduped
            if meta_data:
                chosen = chosen_values if chosen_values else [{
                    "retrievedValue": "NA",
                    "confidenceScore": "",
                    "pageNumber": "",
                    "sectionName": "",
                    "documentId": document_id,
                }]
                for fv in chosen:
                    fv.setdefault("confidenceScore", "")
                    fv.setdefault("pageNumber", "")
                    fv.setdefault("sectionName", "")
                    # Always force the correct documentId — never trust the LLM's value
                    fv["documentId"] = document_id
            else:
                joined_parts = [
                    str(v.get("retrievedValue", "")).strip()
                    for v in chosen_values
                    if str(v.get("retrievedValue", "")).strip() not in ("", "NA", "None", "null")
                ]
                joined_value = ", ".join(joined_parts) if joined_parts else "NA"
                chosen = [{"retrievedValue": joined_value, "confidenceScore": "", "sectionName": ""}]
                for fv in chosen:
                    fv["documentId"] = document_id

            field_item["fieldValues"] = chosen
            final_fields.append(field_item)

        if not final_fields:
            for f in (state.get("field_list") or []):
                fk = f.get("fieldKey", "")
                if not fk:
                    continue
                fn = f.get("fieldName", fk)
                final_fields.append({
                    "fieldKey": fk,
                    "fieldName": fn,
                    "fieldValues": [{
                        "retrievedValue": "NA",
                        "confidenceScore": "",
                        "pageNumber": "",
                        "sectionName": "",
                        "documentId": document_id,
                    }],
                })

        # 3) Build the final response (same shape as version 2's node7)
        final_response = {
            "bu": state.get("bu", ""),
            "version": state.get("version", ""),
            "status": "success",
            "extractedData": final_fields,
        }
        if merged_grids:
            final_response["gridValuesList"] = merged_grids

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info("[v2e_consolidate] Consolidation complete", extra={
            "num_fields": len(final_fields),
            "num_grids": len(merged_grids),
            "final_response": final_response,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
        })
        return {
            "final_response": final_response,
            "status": "completed",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "v2e_consolidate": elapsed_ms,
            },
        }

    except Exception as e:
        logger.error("[v2e_consolidate] Error consolidating: %s", str(e))
        return {
            "error": f"v2e consolidation failed: {str(e)}",
            "status": "error",
        }


# ============================================================================
# Helpers
# ============================================================================

def _collect_unique_pages(field_page_map: list) -> list:
    """
    Collect the sorted, de-duplicated page numbers from the locate-pages output.

    field_page_map is the list of {fieldKey, fieldName, pageNumbers: [...]} items.
    Page numbers may arrive as ints or strings; non-numeric values are skipped.
    """
    pages = set()
    for field in field_page_map or []:
        for page in field.get("pageNumbers", []) or []:
            try:
                pages.add(int(page))
            except (ValueError, TypeError):
                continue  
    return sorted(pages)


def _chunk_pages(pages: list, chunk_size: int) -> list:
    """Split a list of page numbers into groups of at most chunk_size."""
    if chunk_size < 1:
        chunk_size = 1
    return [pages[i:i + chunk_size] for i in range(0, len(pages), chunk_size)]


def _normalize_chunk_field_key(text: str) -> str:
    """Normalize keys so fieldKey/fieldName can be matched against locate-pages output."""
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def _filter_fields_for_chunk(field_list: list, field_page_map: list, chunk_pages: list) -> list:
    """
    Keep only fields whose located pages intersect the current chunk pages.

    locate-pages may return either a fieldKey-like string or a fieldName-like string,
    so match against both forms.
    """
    chunk_page_set = set()
    for page in chunk_pages or []:
        try:
            chunk_page_set.add(int(page))
        except (ValueError, TypeError):
            continue

    if not chunk_page_set:
        return []

    filtered_fields = []
    for field in field_list or []:
        field_key = str(field.get("fieldKey", "")).strip()
        field_name = str(field.get("fieldName", "")).strip()
        normalized_key = _normalize_chunk_field_key(field_key)
        normalized_name = _normalize_chunk_field_key(field_name)
        if not normalized_key and not normalized_name:
            continue

        matched_pages = set()
        for item in field_page_map or []:
            located_key = _normalize_chunk_field_key(item.get("fieldKey", ""))
            if not located_key or located_key not in (normalized_key, normalized_name):
                continue

            for page in item.get("pageNumbers", []) or []:
                try:
                    matched_pages.add(int(page))
                except (ValueError, TypeError):
                    continue

        if matched_pages & chunk_page_set:
            filtered_fields.append(field)

    return filtered_fields


def _build_sub_pdf(pdf_bytes: bytes, page_numbers: list) -> bytes:
    """
    Build a new PDF containing only the given page numbers.

    Out-of-range page numbers are skipped. Returns the sub-PDF as bytes.
    """
    import fitz  

    src = fitz.open(stream=pdf_bytes, filetype="pdf")
    out = fitz.open()
    try:
        for page in page_numbers:
            idx = int(page) - 1  
            if 0 <= idx < len(src):
                out.insert_pdf(src, from_page=idx, to_page=idx)
        return out.tobytes()
    finally:
        out.close()
        src.close()


async def _process_chunk(state: ProcessingState, pdf_bytes: bytes,
                         chunk_pages: list, idx: int) -> Dict[str, Any]:
    """
    Process one chunk of pages through the version 2 image pipeline.

    Builds a sub-PDF of chunk_pages, uploads it to S3, runs the v2 nodes
    on it, and returns that chunk's extracted (unredacted) data.
    The temporary sub-PDF is always deleted afterwards (success or failure).
    """
    bucket = state["s3_bucket"]
    job_id = state.get("job_id", "unknown")
    sub_key = f"v2e_chunks/{job_id}/chunk_{idx}.pdf"
    chunk_label = f"CHUNK-{idx} pages={chunk_pages}"
    chunk_start_time = time.time()

    try:
        # Build + upload the sub-PDF for this chunk
        sub_pdf = _build_sub_pdf(pdf_bytes, chunk_pages)
        s3_helper.upload_file(bucket, sub_key, sub_pdf, "application/pdf")
        logger.info("[v2e_chunk] ===== %s START =====", chunk_label, extra={
            "chunk": idx, "pages": chunk_pages, "sub_key": sub_key,
        })

        # Per-chunk state points at the sub-PDF and only includes fields that
        # belong to this chunk's pages.
        chunk_field_list = _filter_fields_for_chunk(
            state.get("field_list") or [],
            state.get("field_page_map") or [],
            chunk_pages,
        )
        logger.info("[v2e_chunk] Filtered fields for chunk", extra={
            "chunk": idx,
            "pages": chunk_pages,
            "filtered_field_count": len(chunk_field_list),
            "filtered_field_keys": [f.get("fieldKey") for f in chunk_field_list],
        })
        chunk_state = {**state, "s3_key": sub_key, "field_list": chunk_field_list, "chunk_original_pages": chunk_pages}
        for node in (node1_ocr_extraction, node2_pii_redaction, node3_pii_polygon_mapping,
                     node4_image_masking, node5_vision_llm_extraction, node6_unredaction):
            node_start_time = time.time()
            chunk_state.update(await node(chunk_state))
            node_execution_time_seconds = round(time.time() - node_start_time, 2)
            if chunk_state.get("error"):
                logger.error("[v2e_chunk] ===== %s FAILED at %s: %s =====",
                             chunk_label, node.__name__, chunk_state["error"], extra={
                                 "chunk": idx,
                                 "pages": chunk_pages,
                                 "node": node.__name__,
                                 "node_execution_time_seconds": node_execution_time_seconds,
                             })
                return {"chunk": idx, "pages": chunk_pages,
                        "error": chunk_state["error"], "data": {}}

            logger.info("[v2e_chunk] Node execution complete", extra={
                "chunk": idx,
                "pages": chunk_pages,
                "node": node.__name__,
                "node_execution_time_seconds": node_execution_time_seconds,
            })

        chunk_data = chunk_state.get("unredacted_data", {})
        if not isinstance(chunk_data, dict):
            chunk_data = {}

        logger.info("[v2e_chunk] ===== %s END =====", chunk_label, extra={
            "chunk": idx,
            "pages": chunk_pages,
            "chunk_data": chunk_data,
            "node_execution_time_seconds": round(time.time() - chunk_start_time, 2),
        })
        return {"chunk": idx, "pages": chunk_pages,
                "data": chunk_data}

    except Exception as e:
        logger.error("[v2e_chunk] ===== %s EXCEPTION: %s =====", chunk_label, str(e))
        return {"chunk": idx, "pages": chunk_pages, "error": str(e), "data": {}}

    finally:
        try:
            s3_helper.delete_file(bucket, sub_key)
        except Exception as cleanup_err:
            logger.warning("[v2e _process_chunk] failed to delete temp sub-PDF %s: %s",
                           sub_key, cleanup_err)