"""
ImageToLLM_prompt Extraction Nodes - Image-based Document Processing with Vision LLM
Uses polygon-based masking and Azure GPT-4 Vision for extraction.

Flow: OCR Extract → PII Redact → Map PII to Polygons → Mask Image → Vision LLM Extract → Unredact → Format Output
"""
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import azure.core.exceptions
from typing import Dict, Any, List, Tuple
import operator
from datetime import datetime
import json
import time
import io
import base64
import os
import asyncio
import boto3
import re
import traceback
from PIL import Image, ImageDraw
from pdf2image import convert_from_bytes
from aws_lambda_powertools import Logger
from azure.core.pipeline.policies import RetryPolicy
from azure.core.pipeline.transport import RequestsTransport
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, DocumentAnalysisFeature
from azure.identity import DefaultAzureCredential, ClientSecretCredential
from prompts.field_mapping import get_extraction_type, get_aliases
from models.input_schema import FieldDefinition
from prompts.grid_prompt import ImageToLLM_GRID_PROMPT, ImageToLLM_GRID_PROMPT_SIMPLE
from prompts.system_prompts import ImageToLLM_System_Prompt


# CHANGED: Import ProcessingState from state.py
from workflows.state import ProcessingState

from services.azure_extractor import AzureDocumentIntelligenceOCR
from services.gateway_redaction_service import GatewayRedactionService
from services.image_processing import quality_gate_enhance_image
from services.llm_service import LLMService
from services.config import AzureConfig
from utils import S3Helper, DynamoDBHelper

logger = Logger(service="event-processor-v3-langgraph")

# Environment variables
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
PROMPTS_TABLE_NAME = os.environ.get('PROMPTS_TABLE_NAME', 'olympus-prompts')
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT = os.environ.get(
    'AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT',
    'https://form-rpa-blueprism-weu-nonprod.cognitiveservices.azure.com'
)
SAVE_MASKED_IMAGE_VERSION2 = os.environ.get('SAVE_MASKED_IMAGE_VERSION2', 'true').lower() == 'true'
# Max pages sent to the LLM as images (version 2)
MAX_PAGES_PER_LLM = int(os.environ.get('MAX_PAGES_PER_LLM', '5'))
dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)
s3_helper = S3Helper(region_name=AWS_REGION)


# ============================================================================
# ImageToLLM_prompt EXTRACTION NODES (Using ProcessingState)
# ============================================================================
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=10),
    retry=retry_if_exception_type(azure.core.exceptions.ServiceRequestError)
)
def call_azure_ocr_with_retry(client, file_bytes):
    return client.begin_analyze_document(
        "prebuilt-layout",
        file_bytes,
        content_type="application/octet-stream",
    ).result()
    
    
async def node1_ocr_extraction(state: ProcessingState) -> ProcessingState:
    """
    Node 1: OCR Extraction with polygon coordinates.

    Supports two OCR engines:
    - OCR_TECH=AWS  (default): AWS Textract
    - OCR_TECH=AZURE:          Azure Document Intelligence

    Required logic:
    - If input is PDF: process max 3 pages, converting each to PNG before sending to OCR.
    - If input is an image: treat as single page, send original bytes to OCR.
    """
    start_time = time.time()
    s3_bucket = state.get("s3_bucket")
    s3_key = state.get("s3_key", "")
    document_id = state.get("document_id")
    file_extension = os.path.splitext(s3_key)[1].lower()

    # Determine which OCR engine to use (mirrors OCR_TECH logic used in other flows)
    brazil_ocr = os.getenv("OCR_TECH", "").upper()

    logger.info("[node1_ocr_extraction] Starting OCR extraction", extra={
        "document_id": document_id,
        "s3_bucket": s3_bucket,
        "s3_key": s3_key,
        "file_extension": file_extension,
        "ocr_engine": brazil_ocr or "AWS"
    })

    try:
        # 1) Download file from S3
        file_bytes = s3_helper.download_file(s3_bucket, s3_key)
        logger.info("[node1_ocr_extraction] File downloaded from S3", extra={
            "document_id": document_id,
            "file_size_bytes": len(file_bytes)
        })

        is_pdf = (file_extension == ".pdf")
        logger.info("[node1_ocr_extraction] Detected input type", extra={
            "document_id": document_id,
            "is_pdf": is_pdf,
            "pdf_max_pages": MAX_PAGES_PER_LLM
        })

        page_data: List[Dict[str, Any]] = []
        full_text_parts: List[str] = []
        all_page_images: List[Dict[str, Any]] = []

        # ======================================================================
        # AZURE DOCUMENT INTELLIGENCE PATH
        # ======================================================================
        if brazil_ocr == "AZURE":
            logger.info("[node1_ocr_extraction] Using Azure Document Intelligence OCR", extra={
                "document_id": document_id
            })

            azure_ocr = AzureDocumentIntelligenceOCR()

            if is_pdf:
                # ----------------------------------------------------------------
                # PDF path: submit the WHOLE PDF as a SINGLE Azure DI call and
                # render PIL images with fitz concurrently.
                # 3 separate page-image calls → 1 multi-page call  (3× fewer round trips)
                # Azure DI + fitz run in parallel → dominated by the single Azure DI call.
                # ----------------------------------------------------------------
                pdf_filename = os.path.basename(s3_key) or "document.pdf"
                logger.info("[node1_ocr_extraction] PDF: submitting full document to Azure DI (single call) + rendering images with fitz concurrently", extra={
                    "document_id": document_id,
                    "pdf_filename": pdf_filename
                })

                ocr_coro = azure_ocr.extract_with_polygons_from_bytes(file_bytes, pdf_filename)
                images_coro = asyncio.to_thread(_load_page_images, file_bytes, MAX_PAGES_PER_LLM)

                try:
                    ocr_result, page_images = await asyncio.gather(ocr_coro, images_coro)
                except Exception as e:
                    logger.error("[node1_ocr_extraction] Azure DI or fitz rendering failed", extra={
                        "document_id": document_id,
                        "error": str(e)
                    }, exc_info=True)
                    raise

                if not page_images:
                    raise ValueError("No pages loaded from PDF")

                pil_by_page = {p["page_number"]: p["image"] for p in page_images}

                for az_page_data in ocr_result.get("pages", []):
                    page_number = az_page_data["page_number"]
                    words = az_page_data.get("words", [])
                    lines = az_page_data.get("lines", [])

                    pil_image = pil_by_page.get(page_number)
                    if pil_image is None:
                        logger.warning("[node1_ocr_extraction] No PIL image for page %d — skipping", page_number, extra={"document_id": document_id})
                        continue
                    # Use angle already detected by Azure DI in the OCR call (no extra API call)
                    detected_angle = float(az_page_data.get("angle", 0) or 0)
                    min_angle_threshold = float(os.getenv("MIN_AZURE_ANGLE_THRESHOLD", "0.5"))
                    if abs(detected_angle) >= min_angle_threshold:
                        pil_image = pil_image.rotate(-detected_angle, expand=True, fillcolor=(255, 255, 255))
                        angle_meta = {"angle_corrected": True, "detected_angle": detected_angle}
                    else:
                        angle_meta = {"angle_corrected": False, "detected_angle": detected_angle}
                    logger.info("[node1_ocr_extraction] Angle correction applied", extra={
                        "document_id": document_id,
                        "page_number": page_number,
                        **angle_meta
                    })
                    # Quality-gate enhancement (geometry-preserving — polygons still valid)
                    processed_image, quality_meta = quality_gate_enhance_image(
                        image=pil_image,
                        threshold=float(os.getenv("IMG_QUALITY_THRESHOLD", "0.5")),
                        laplacian_reference=float(os.getenv("IMG_QUALITY_LAPLACIAN_REF", "100.0")),
                        context="v2_shared_preprocess",
                        document_id=document_id,
                    )
                    logger.info("[node1_ocr_extraction] Azure OCR page processed", extra={
                        "document_id": document_id,
                        "page_number": page_number,
                        "num_words": len(words),
                        "num_lines": len(lines),
                        "quality_enhanced": quality_meta.get("enhanced"),
                    })

                    page_text = "\n".join(line["content"] for line in lines if line.get("content"))
                    if page_text:
                        full_text_parts.append(page_text)

                    page_data.append({
                        "page_number": page_number,
                        "width": processed_image.width,
                        "height": processed_image.height,
                        "unit": "pixel",
                        "words": words,
                        "lines": lines,
                    })
                    all_page_images.append({"page_number": page_number, "image": processed_image})

                # Fallback: use Azure DI's consolidated full_text if no per-line text was built
                if not full_text_parts and ocr_result.get("full_text"):
                    full_text_parts.append(ocr_result["full_text"])

            else:
                # ----------------------------------------------------------------
                # Single image path: quality-gate + single Azure DI call
                # (no parallelism needed for one page)
                # ----------------------------------------------------------------
                try:
                    page_images = _load_page_images(file_bytes, num_pages=1)
                    if not page_images:
                        raise ValueError("No pages loaded from file")
                    logger.info("[node1_ocr_extraction] Pages loaded for masking", extra={
                        "document_id": document_id,
                        "pages_loaded": len(page_images)
                    })
                except Exception as e:
                    logger.error("[node1_ocr_extraction] Failed loading page image", extra={
                        "document_id": document_id,
                        "error": str(e)
                    }, exc_info=True)
                    raise
                 # ← ANGLE CORRECTION 
                page_images[0]["image"], angle_meta = await _correct_image_orientation_via_azure(
                    image=page_images[0]["image"],
                    document_id=document_id,
                    azure_ocr=azure_ocr,
                    page_number=1
                )
                logger.info("[node1_ocr_extraction] Angle correction applied", extra={
                    "document_id": document_id,
                    "page_number": 1,
                    **angle_meta
                })
                page_data_item, page_image_item, page_text = await _process_single_page_azure(
                    page_images[0], azure_ocr, document_id
                )
                if page_text:
                    full_text_parts.append(page_text)
                page_data.append(page_data_item)
                all_page_images.append(page_image_item)

        # ======================================================================
        # AWS TEXTRACT PATH (default)
        # ======================================================================
        else:
            logger.info("[node1_ocr_extraction] Using AWS Textract OCR", extra={
                "document_id": document_id
            })

            textract = boto3.client("textract", region_name=AWS_REGION)

            if is_pdf:
                # 2a) PDF: convert up to MAX_PAGES_PER_LLM pages to images
                try:
                    page_images = _load_page_images(file_bytes, num_pages=MAX_PAGES_PER_LLM)
                    if not page_images:
                        raise ValueError("No pages loaded from PDF")
                    logger.info("[node1_ocr_extraction] PDF converted to page images", extra={
                        "document_id": document_id,
                        "pages_loaded": len(page_images),
                        "page_numbers": [p.get("page_number") for p in page_images]
                    })
                except Exception as e:
                    logger.error("[node1_ocr_extraction] Failed converting PDF to images", extra={
                        "document_id": document_id,
                        "error": str(e)
                    }, exc_info=True)
                    raise

                # 3a) Process all PDF pages in parallel via asyncio.to_thread
                logger.info("[node1_ocr_extraction] Processing %d Textract page(s) in parallel", len(page_images), extra={"document_id": document_id})
                page_results = await asyncio.gather(
                    *[
                        _process_single_page_textract(
                            page_info, textract, document_id, s3_key, len(file_bytes)
                        )
                        for page_info in page_images
                    ]
                )

                # Collect results in ascending page order
                for page_data_item, page_image_item, text_lines in sorted(
                    page_results, key=lambda r: r[0]["page_number"]
                ):
                    full_text_parts.extend(text_lines)
                    page_data.append(page_data_item)
                    all_page_images.append(page_image_item)

            else:
                # 2b) Image: only one page; send ORIGINAL BYTES to Textract
                logger.info("[node1_ocr_extraction] Using original bytes for non-PDF Textract payload", extra={
                    "document_id": document_id,
                    "payload_source": "original_file_bytes",
                    "textract_payload_size_bytes": len(file_bytes),
                    "file_extension": file_extension
                })

                logger.info("[node1_ocr_extraction] Calling Textract.detect_document_text", extra={
                    "document_id": document_id,
                    "page_number": 1,
                    "image_bytes_size": len(file_bytes)
                })

                try:
                    response = textract.detect_document_text(Document={"Bytes": file_bytes})
                except Exception as tex_e:
                    logger.error("[node1_ocr_extraction] Textract.detect_document_text failed", extra={
                        "document_id": document_id,
                        "page_number": 1,
                        "error": str(tex_e),
                        "error_type": type(tex_e).__name__,
                        "s3_key": s3_key,
                        "file_size_bytes": len(file_bytes),
                        "payload_source": "original_file_bytes"
                    }, exc_info=True)
                    raise

                # Load PIL image for downstream masking
                try:
                    loaded = _load_page_images(file_bytes, num_pages=1)
                    if not loaded:
                        raise ValueError("Could not load non-PDF file into PIL image")
                    image = loaded[0]["image"]
                except Exception as e:
                    logger.error("[node1_ocr_extraction] Failed to load non-PDF input as image", extra={
                        "document_id": document_id,
                        "error": str(e)
                    }, exc_info=True)
                    raise

                words: List[Dict[str, Any]] = []
                lines: List[Dict[str, Any]] = []

                for block in response.get("Blocks", []):
                    if block.get("BlockType") == "LINE":
                        polygon = []
                        for point in block.get("Geometry", {}).get("Polygon", []) or []:
                            polygon.extend([point.get("X"), point.get("Y")])
                        text = block.get("Text", "")
                        lines.append({"content": text, "polygon": polygon, "spans": []})
                        if text:
                            full_text_parts.append(text)

                    elif block.get("BlockType") == "WORD":
                        polygon = []
                        for point in block.get("Geometry", {}).get("Polygon", []) or []:
                            polygon.extend([point.get("X"), point.get("Y")])
                        words.append({
                            "content": block.get("Text", ""),
                            "polygon": polygon,
                            "confidence": block.get("Confidence"),
                            "span": None
                        })

                page_data.append({
                    "page_number": 1,
                    "width": image.width,
                    "height": image.height,
                    "unit": "pixel",
                    "words": words,
                    "lines": lines
                })
                all_page_images.append({"page_number": 1, "image": image})

                logger.info("[node1_ocr_extraction] Image OCR completed", extra={
                    "document_id": document_id,
                    "page_number": 1,
                    "num_words": len(words),
                    "num_lines": len(lines)
                })

        # ======================================================================
        # Common return — identical structure regardless of OCR engine
        # ======================================================================
        raw_text = "\n".join(full_text_parts)
        elapsed_ms = (time.time() - start_time) * 1000

        logger.info("=" * 80)
        logger.info(">>> EXTRACTED OCR OUTPUT <<<")
        logger.info("=" * 80)
        logger.info(raw_text)
        logger.info("=" * 80)

        logger.info("[node1_ocr_extraction] OCR extraction completed", extra={
            "document_id": document_id,
            "ocr_engine": brazil_ocr or "AWS",
            "elapsed_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
            "text_length": len(raw_text),
            "num_pages": len(page_data)
        })

        return {
            **state,
            "ocr_result": {"pages": page_data},
            "raw_text": raw_text,
            "page_images": all_page_images,
            "file_bytes": file_bytes,
            "extracted_text": raw_text,
            "status": "ocr_completed",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "ocr_extraction": elapsed_ms
            },
            "messages": (state.get("messages") or []) + [
                f"OCR completed ({brazil_ocr or 'AWS'}): {len(raw_text)} characters, {len(page_data)} pages"
            ]
        }

    except Exception as e:
        logger.error("[node1_ocr_extraction] OCR extraction failed", extra={
            "error": str(e),
            "document_id": document_id,
            "s3_key": s3_key,
            "ocr_engine": brazil_ocr or "AWS"
        }, exc_info=True)

        return {
            **state,
            "error": f"OCR extraction failed: {str(e)}",
            "status": "error"
        }


async def node2_pii_redaction(state: ProcessingState) -> ProcessingState:
    """
    Node 2: PII Redaction using Azure Text Analytics via Gateway service.
    Identifies PII entities and their positions in the text.
    
    Args:
        state: Current ProcessingState with raw_text
    
    Returns:
        Updated ProcessingState with redacted_text and redaction_result
    """
    start_time = time.time()
    logger.info("[node2_pii_redaction] Starting PII redaction", extra={
        "document_id": state.get("document_id"),
        "text_length": len(state.get("raw_text", ""))
    })
    
    try:
        # Load Azure config
        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        
        gateway_service = GatewayRedactionService(config=config)
        
        raw_text = state.get("raw_text", "")
        if not raw_text:
            raise ValueError("No raw text available for redaction")
        
        # Redact PII
        redaction_result = await gateway_service.redact_async(raw_text)
        logger.info("Redaction Result : %s",redaction_result)
        
        # Log redaction details``
        entity_map = {token.token_id: token.original_value for token in redaction_result.tokens}
        entity_types = list(set(token.category for token in redaction_result.tokens))
        logger.info("Entity Map : %s",entity_map)
        
        logger.info("[node2_pii_redaction] PII redacted", extra={
            "num_tokens": len(redaction_result.tokens),
            "entity_types": entity_types,
            "sample_entities": list(entity_map.keys())[:5]
        })
        logger.info("[node2_pii_redaction] Redaction result details", extra={
            "tokens": [
    {
        "token_id": token.token_id,
        "original_value": token.original_value,
        "category": getattr(token, "category", None),
        "entity_type": getattr(token, "category", None)  # <-- changed from "entity_type"
    }
                for token in redaction_result.tokens
            ],
            "redacted_text_preview": redaction_result.redacted_text  # first 200 chars
        })
        elapsed_ms = (time.time() - start_time) * 1000
        
        logger.info("[node2_pii_redaction] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
            "entities_redacted": len(state.get('redacted_entities', []))
        })
        
        # ✅ Return ProcessingState compatible dict
        return {
            **state,
            "redacted_text": redaction_result.redacted_text,
            "redaction_result": redaction_result,
            "status": "pii_redacted",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "pii_redaction": elapsed_ms
            },
            "messages": (state.get("messages") or []) + [
                f"PII redacted: {len(redaction_result.tokens)} tokens"
            ]
        }
        
    except Exception as e:
        logger.error("[node2_pii_redaction] PII redaction failed", extra={
            "error": str(e),
            "document_id": state.get("document_id")
        }, exc_info=True)
        
        # Continue without redaction if it fails
        return {
            **state,
            "redacted_text": state.get("raw_text", ""),
            "redaction_result": None,
            "messages": (state.get("messages") or []) + [
                f"PII redaction failed, continuing without redaction: {str(e)}"
            ]
        }


async def node3_pii_polygon_mapping(state: ProcessingState) -> ProcessingState:
    """
    Node 3: Map PII tokens to polygon coordinates.
    Matches redacted tokens with OCR word/line polygons for precise masking.
    
    Args:
        state: Current ProcessingState with ocr_result and redaction_result
    
    Returns:
        Updated ProcessingState with pii_polygon_map
    """
    start_time = time.time()
    logger.info("[node3_pii_polygon_mapping] Starting PII to polygon mapping", extra={
        "document_id": state.get("document_id")
    })
    
    try:
        redaction_result = state.get("redaction_result")
        if not redaction_result or not redaction_result.tokens:
            logger.info("[node3_pii_polygon_mapping] No PII  tokens to map")
            return {
                **state,
                "pii_polygon_map": [],
                "status": "polygon_mapping_skipped"
            }
        
        ocr_result = state.get("ocr_result", {})
        pii_polygon_map = []
        
        # For each PII token, find matching words/lines in OCR result
        for token in redaction_result.tokens:
            original_value = token.original_value
            token_id = token.token_id
            matched_count_before = len(pii_polygon_map)

            for page in ocr_result.get("pages", []):
                page_num = page["page_number"]
                pii_words = original_value.lower().strip().split()
                is_single_word = len(pii_words) == 1

                # Word-level: ONLY for single-word PII, exact match only
                if is_single_word:
                    for word in page.get("words", []):
                        if _text_match(original_value, word.get("content", ""), fuzzy=False):
                            pii_polygon_map.append({
                                "token_id": token_id,
                                "original_value": original_value,
                                "entity_type": token.category,
                                "page_number": page_num,
                                "polygon": word["polygon"],
                                "content": word["content"],
                                "match_type": "word"
                            })

                # Multi-word PII: try consecutive word-union first (tight box around exact words only)
                # Guards: words must be CONSECUTIVE in OCR list AND on the same line (y-spread check).
                # Falls back to line-level, then per-word fallback.
                else:
                    page_words = page.get("words", [])
                    significant_pii_words = [w for w in pii_words if len(w) > 1]

                    # --- Attempt 1: consecutive word-union ---
                    word_polygons = []
                    word_contents = []
                    if significant_pii_words:
                        for wi, word in enumerate(page_words):
                            # Try anchoring the first PII word at position wi
                            if not _text_match(significant_pii_words[0], word.get("content", ""), fuzzy=False):
                                continue
                            # Check remaining PII words appear consecutively after wi
                            candidate_polygons = [word["polygon"]]
                            candidate_contents = [word["content"]]
                            match_all = True
                            for offset, pii_word in enumerate(significant_pii_words[1:], start=1):
                                next_wi = wi + offset
                                if next_wi >= len(page_words):
                                    match_all = False
                                    break
                                next_word = page_words[next_wi]
                                if not _text_match(pii_word, next_word.get("content", ""), fuzzy=False):
                                    match_all = False
                                    break
                                candidate_polygons.append(next_word["polygon"])
                                candidate_contents.append(next_word["content"])

                            if not match_all:
                                continue

                            # Validate all matched words are on approximately the same line
                            y_centers = [
                                (min(p[1::2]) + max(p[1::2])) / 2
                                for p in candidate_polygons
                            ]
                            avg_word_height = sum(
                                max(p[1::2]) - min(p[1::2]) for p in candidate_polygons
                            ) / len(candidate_polygons)
                            y_spread = max(y_centers) - min(y_centers)

                            if y_spread <= avg_word_height * 1.5:
                                # Words consecutive and on same line — accept
                                word_polygons = candidate_polygons
                                word_contents = candidate_contents
                                break  # stop at first valid consecutive match

                    if word_polygons:
                        # Union all word polygons into one tight bounding box
                        all_x = [word_polygons[i][j] for i in range(len(word_polygons)) for j in range(0, len(word_polygons[i]), 2)]
                        all_y = [word_polygons[i][j] for i in range(len(word_polygons)) for j in range(1, len(word_polygons[i]), 2)]
                        min_x, max_x = min(all_x), max(all_x)
                        min_y, max_y = min(all_y), max(all_y)
                        unioned_polygon = [min_x, min_y, max_x, min_y, max_x, max_y, min_x, max_y]
                        pii_polygon_map.append({
                            "token_id": token_id,
                            "original_value": original_value,
                            "entity_type": token.category,
                            "page_number": page_num,
                            "polygon": unioned_polygon,
                            "content": " ".join(word_contents),
                            "match_type": "word_union"
                        })
                    else:
                        # --- Attempt 2: line-level fallback (masks full line) ---
                        line_matched = False
                        for line in page.get("lines", []):
                            if _text_match(original_value, line.get("content", ""), fuzzy=True):
                                pii_polygon_map.append({
                                    "token_id": token_id,
                                    "original_value": original_value,
                                    "entity_type": token.category,
                                    "page_number": page_num,
                                    "polygon": line["polygon"],
                                    "content": line["content"],
                                    "match_type": "line"
                                })
                                line_matched = True

                        # --- Attempt 3: partial word fallback (OCR split across lines) ---
                        if not line_matched and len(pii_polygon_map) == matched_count_before:
                            for pii_word in pii_words:
                                if len(pii_word) <= 1:
                                    continue
                                for word in page_words:
                                    if _text_match(pii_word, word.get("content", ""), fuzzy=False):
                                        pii_polygon_map.append({
                                            "token_id": token_id,
                                            "original_value": original_value,
                                            "entity_type": token.category,
                                            "page_number": page_num,
                                            "polygon": word["polygon"],
                                            "content": word["content"],
                                            "match_type": "word_fallback"
                                        })

            # Log any token that found no polygon match at all
            if len(pii_polygon_map) == matched_count_before:
                all_line_contents = [
                    line.get("content", "")
                    for page in ocr_result.get("pages", [])
                    for line in page.get("lines", [])
                ]
                logger.warning(
                    f"[node3] NO POLYGON MATCH for token={token_id!r} value={original_value!r} "
                    f"category={token.category}",
                    extra={
                        "token_id": token_id,
                        "original_value": original_value,
                        "category": str(token.category),
                        "ocr_lines_sample": all_line_contents[:20],
                    }
                )
        
        elapsed_ms = (time.time() - start_time) * 1000

        logger.info("=" * 80)
        logger.info(">>> FINAL EXTRACTED ENTITIES WE ARE MASKING <<<")
        logger.info("=" * 80)
        for item in pii_polygon_map:
            logger.info(
                f"  TOKEN={item['token_id']}  VALUE={item['original_value']!r}"
                f"  TYPE_VAL2={item['entity_type']}  PAGE={item['page_number']}"
                f"  MATCH={item['match_type']}  CONTENT={item['content']!r}"
            )
        logger.info(f"  TOTAL: {len(pii_polygon_map)} polygon region(s) to mask")
        logger.info("=" * 80)

        logger.info("[node3_pii_polygon_mapping] Polygon mapping completed", extra={
            "num_pii_tokens": len(redaction_result.tokens),
            "num_polygon_mappings": len(pii_polygon_map),
            "elapsed_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })
        
        # ✅ Return ProcessingState compatible dict
        return {
            **state,
            "pii_polygon_map": pii_polygon_map,
            "status": "polygon_mapped",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "pii_polygon_mapping": elapsed_ms
            },
            "messages": (state.get("messages") or []) + [
                f"Mapped {len(pii_polygon_map)} PII polygons"
            ]
        }
        
    except Exception as e:
        logger.error("[node3_pii_polygon_mapping] Polygon mapping failed", extra={
            "error": str(e),
            "document_id": state.get("document_id"),
            "tokens": [str(token) for token in getattr(state.get("redaction_result", None), "tokens", [])][:10]  # log up to 10 tokens as string
        }, exc_info=True)
        
        return {
            **state,
            "error": f"Polygon mapping failed: {str(e)}",
            "status": "error"
        }


async def node4_image_masking(state: ProcessingState) -> ProcessingState:
    """
    Node 4: Mask PII regions in images using Pillow.
    Draws black boxes over PII polygons to create masked images for Vision LLM.
    Overlays the token ID text in the masked region for unredaction.
    """
    start_time = time.time()
    logger.info("[node4_image_masking] Starting image masking", extra={
        "document_id": state.get("document_id"),
        "num_pages": len(state.get("page_images", []))
    })

    try:
        page_images = state.get("page_images", [])
        pii_polygon_map = state.get("pii_polygon_map", [])

        if not page_images:
            raise ValueError("No page images available for masking")

        masked_images = []
        masked_image_urls = []

        # Group polygons by page
        polygons_by_page = {}
        for pii_item in pii_polygon_map:
            page_num = pii_item["page_number"]
            if page_num not in polygons_by_page:
                polygons_by_page[page_num] = []
            polygons_by_page[page_num].append(pii_item)

        # Mask each page
        for page_info in page_images:
            page_num = page_info["page_number"]
            image = page_info["image"]

            # Create a copy for masking
            masked_image = image.copy()
            draw = ImageDraw.Draw(masked_image)
            # Image dimensions for scaling Textract normalized coords (0.0–1.0) → pixels
            img_w, img_h = image.width, image.height

            # Draw black boxes over PII polygons and overlay token ID
            page_polygons = polygons_by_page.get(page_num, [])
            for pii_item in page_polygons:
                polygon = pii_item["polygon"]
                token_id = pii_item.get("token_id", "[REDACTED]")
                original_value = pii_item.get("original_value", "")
                # Skip short PII entities (< 3 chars) to avoid false positives
                if len(original_value.strip()) <= 3:
                    logger.info(f"[node4_image_masking] Skipping short PII: '{original_value}'")
                    continue
                # ✅ Add validation
                if not polygon or len(polygon) < 8:  # Need at least 4 points (8 coords)
                    logger.warning(f"[node4_image_masking] Invalid polygon for PII: {token_id}")
                    continue
                if polygon and len(polygon) >= 4:
                    # Scale Textract normalized coords (0.0–1.0) to actual pixel coordinates
                    points = [(polygon[i] * img_w, polygon[i+1] * img_h) for i in range(0, len(polygon), 2)]
                    draw.polygon(points, fill="black", outline="black")
                    # --- Overlay token ID text from left side of the polygon ---
                    try:
                        xs = [pt[0] for pt in points]
                        ys = [pt[1] for pt in points]
                        left_x = int(min(xs) + 4)
                        mid_y = int((min(ys) + max(ys)) / 2)
                        # Calculate font size from polygon height to match original text
                        text_height = max(ys) - min(ys)
                        font_size = max(6, int(text_height * 0.4))
                        from PIL import ImageFont
                        try:
                            font = ImageFont.truetype("arial.ttf", size=font_size)
                        except Exception:
                            font = ImageFont.load_default(size=font_size)
                        spaced_token = " ".join(str(token_id))
                        text_bbox = draw.textbbox((left_x, mid_y), spaced_token, font=font, anchor="lm")
                        box_pad = 2
                        box_x0 = max(0, int(min(min(xs), text_bbox[0]) - box_pad))
                        box_y0 = max(0, int(min(min(ys), text_bbox[1]) - box_pad))
                        box_x1 = min(img_w, int(max(max(xs), text_bbox[2]) + box_pad))
                        box_y1 = min(img_h, int(max(max(ys), text_bbox[3]) + box_pad))
                        draw.rectangle([(box_x0, box_y0), (box_x1, box_y1)], fill="black", outline="black")
                        draw.text((left_x, mid_y), spaced_token, fill="white", font=font, anchor="lm")
                        
                    except Exception as e:
                        logger.warning(f"[node4_image_masking] Failed to overlay token text: {e}")
                    # --------------------------------------------------------

            # Convert to RGB for Vision LLM
            save_image = masked_image.convert("RGB") if masked_image.mode in ("RGBA", "P", "LA") else masked_image

            # Optimal resize for GPT-4 Vision (max dimension 2048px for "high" detail)
            max_dimension = 2048
            if max(save_image.size) > max_dimension:
                ratio = max_dimension / max(save_image.size)
                new_size = (int(save_image.width * ratio), int(save_image.height * ratio))
                save_image = save_image.resize(new_size, Image.Resampling.LANCZOS)
                logger.info("[node4_image_masking] Resized image for LLM", extra={
                    "page_number": page_num,
                    "original_size": (masked_image.width, masked_image.height),
                    "new_size": new_size
                })

             # Compress to JPEG with optimized quality
            buffered = io.BytesIO()
            save_image.save(buffered, format="JPEG", quality=85, optimize=True, progressive=True)
            jpeg_bytes = buffered.getvalue()
            
            # Calculate size reduction
            # original_buffer = io.BytesIO()
            # masked_image.save(original_buffer, format="PNG")
            # original_size = len(original_buffer.getvalue())
            # compression_ratio = (1 - len(jpeg_bytes) / original_size) * 100
            
            img_base64 = base64.b64encode(jpeg_bytes).decode('utf-8')
            
            # logger.info("[node4_image_masking] Image optimized for LLM", extra={
            #     "page_number": page_num,
            #     "original_size_kb": round(original_size / 1024, 2),
            #     "compressed_size_kb": round(len(jpeg_bytes) / 1024, 2),
            #     "compression_ratio_percent": round(compression_ratio, 2),
            #     "final_dimensions": save_image.size
            # })

            # Save masked image to S3 for V2 payloads only (if toggle is enabled)
            version = state.get("version", "")
            job_id = state.get("job_id", "unknown")
            
            if SAVE_MASKED_IMAGE_VERSION2 and version in ("2", "0b","2e"):
                try:
                    original_pages = state.get("chunk_original_pages")
                    real_page_num = original_pages[page_num - 1] if original_pages and page_num <= len(original_pages) else page_num
                    s3_key_masked = f"masked_images/{job_id}/page-{real_page_num}-masked.jpg"
                    s3_key_masked = f"masked_images/{job_id}/page-{page_num}-masked.jpg"
                    s3_helper.upload_file(
                        bucket=state.get("s3_bucket"),
                        key=s3_key_masked,
                        data=jpeg_bytes,
                        content_type="image/jpeg"
                    )
                    s3_url_masked = f"s3://{state.get('s3_bucket')}/{s3_key_masked}"
                    logger.info("[node4_image_masking] Masked image uploaded to S3 (V2)", extra={
                        "page_number": page_num,
                        "version": version,
                        "job_id": job_id,
                        "s3_url": s3_url_masked,
                        "file_size_kb": round(len(jpeg_bytes) / 1024, 2)
                    })
                except Exception as s3_error:
                    logger.warning(f"[node4_image_masking] Failed to upload masked image to S3: {s3_error}")

            masked_image_urls.append(f"data:image/jpeg;base64,{img_base64}")
            masked_images.append({"page_number": page_num, "image": save_image})
            logger.info("[node4_image_masking] Masked page", extra={
                "page_number": page_num,
                "num_masked_regions": len(page_polygons)
            })

        elapsed_ms = (time.time() - start_time) * 1000

        logger.info("[node4_image_masking] Image masking completed", extra={
            "num_pages_masked": len(masked_images),
            "elapsed_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)

        })

        # Return ProcessingState compatible dict
        return {
            **state,
            "masked_images": masked_images,
            "masked_image_urls": masked_image_urls,
            "status": "images_masked",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "image_masking": elapsed_ms
            },
            "messages": (state.get("messages") or []) + [
                f"Masked {len(masked_images)} images"
            ]
        }

    except Exception as e:
        logger.error("[node4_image_masking] Image masking failed", extra={
            "error": str(e),
            "document_id": state.get("document_id")
        }, exc_info=True)

        return {
            **state,
            "error": f"Image masking failed: {str(e)}",
            "status": "error"
        }


async def node5_vision_llm_extraction(state: ProcessingState) -> ProcessingState:
    """
    Node 5: Extract structured data using GPT-4 Vision LLM on masked images.
    Sends masked images to Azure OpenAI GPT-4 Vision for field extraction.
    
    Args:
        state: Current ProcessingState with masked_image_urls and document_context
    
    Returns:
        Updated ProcessingState with vision_llm_response and extracted_data
    """
    start_time = time.time()
    logger.info("[node5_vision_llm_extraction] Starting Vision  PK LLM extraction", extra={
        "document_id": state.get("document_id"),
        "num_images": len(state.get("masked_image_urls", []))
    })
    
    try:
        masked_image_urls = state.get("masked_image_urls", [])
        if not masked_image_urls:
            raise ValueError("No masked images available for Vision LLM extraction")
        
        document_context = state.get("document_context", "")
        document_id = state.get("document_id")
        logger.info("[node5_vision_llm_extraction] Document Context : %s",document_context)
        
        masked_image_urls = state.get("masked_image_urls", [])

        field_list = state.get("field_list", [])
        
        logger.info("[node5_vision_llm_extraction] Extraction parameters", extra={
            "has_document_context": bool(document_context),
            "field_list": field_list
        })
        # Build Vision LLM prompt
        try:
            meta_data = state.get("meta_data", False) or False
            image_prompt_id = "ImageToLLM_prompt_with_metaData" if meta_data else "ImageToLLM_prompt_without_metaData"
            logger.info("[node5_vision_llm_extraction] metaData=%s → prompt_id=%s", meta_data, image_prompt_id)
            prompt_item = dynamodb_helper.get_item(
                table_name=PROMPTS_TABLE_NAME,
                key={"prompt_id": image_prompt_id}
            )
            if not prompt_item or "PROMPT" not in prompt_item:
                error_msg = f"{image_prompt_id} not found or PROMPT field missing in DynamoDB"
                logger.error("[node5_vision_llm_extraction] %s", error_msg)
                return {
                    **state,
                    "error": error_msg,
                    "status": "error"
                }
            prompt_template = prompt_item["PROMPT"]
            logger.info("[node5_vision_llm_extraction] Prompt loaded from DynamoDB", extra={
                "prompt_template": prompt_template
            })
            if not prompt_template:
                error_msg = "ImageToLLM_prompt is empty"
                logger.error("[node5_vision_llm_extraction] %s", error_msg)
                return {
                    **state,
                    "error": error_msg,
                    "status": "error"
                }
            logger.info("[node5_vision_llm_extraction] ✅ Loaded prompt successfully", extra={
                "prompt_length": len(prompt_template),
                "prompt_preview": prompt_template
            })
        except Exception as e:
            error_msg = f"Error loading ImageToLLM_prompt: {str(e)}"
            logger.error("[node5_vision_llm_extraction] %s", error_msg, exc_info=True)
            return {
                **state,
                "error": error_msg,
                "status": "error"
            }      
        logger.info("[node5_vision_llm_extraction] Formatting prompt template")
        try:
            # Convert field_list dicts to FieldDefinition objects
            field_objects = [FieldDefinition(**field_dict) for field_dict in state["field_list"]]
            # Send fieldName to LLM (node7 _normalize_to_field_values_list remaps back to fieldKey)
            fields_list = ", ".join(f'"{field.fieldName}"' for field in field_objects)

            field_list_language_code = state.get("fieldListLanguageCode","")
            logger.info("field_list_language_code : %s",field_list_language_code)
            
            # Prepare field instructions for prompt — send fieldName only (node7 remaps to fieldKey)
            field_instructions = []
            for field in field_objects:
                # Build instruction string
                instruction = f"""
                    FieldName: "{field.fieldName}"
                    - fieldType: {field.fieldType}"""
                if field.fieldContext:  # Attribute access
                    instruction += f"\n- fieldContext: {field.fieldContext}"  # Attribute access 
                field_instructions.append(instruction)
            field_instructions_str = "\n".join(field_instructions)

            # Build grid-related format variables (empty strings when no grids requested)
            grid_list = state.get("gridlist", [])
            logger.info(
                "[node5_vision_llm_extraction] gridlist from state",
                extra={
                    "gridlist_count": len(grid_list),
                    "gridlist_keys": [g.get('gridKey') for g in grid_list]
                }
            )
            grid_table_definitions = ""
            all_grid_examples = []
            if grid_list:
                for grid in grid_list:
                    grid_key = grid.get('gridKey', '')
                    grid_name = grid.get('gridName', grid_key)
                    grid_table_definitions += f'  "{grid_key}" ({grid_name})'
                    grid_context = grid.get('gridContext', '')
                    if grid_context:
                        grid_table_definitions += f" [gridContext: {grid_context}]"
                    grid_fields = grid.get('fieldList', [])
                    if grid_fields:
                        field_keys = [f.get('fieldKey', '') for f in grid_fields]
                        grid_table_definitions += f'Table: "{grid_key}" ({grid_name}):\n'
                        for gf in grid_fields:
                            fk = gf.get('fieldKey', '')
                            fn = gf.get('fieldName', fk)
                            ft = gf.get('fieldType', '')
                            fc = gf.get('fieldContext', '')
                            line = f'  - fieldName="{fn}" (fieldType={ft})'  # fieldKey hidden from LLM; node7 remaps after
                            if fc:
                                line += f": [fieldContext: {fc}]"
                            grid_table_definitions += line + "\n"
                                                
                        grid_table_definitions += "\n"
                for _g in grid_list:
                    _gk = _g.get('gridKey', 'table_key')
                    _gn = _g.get('gridName', _gk)
                    _gfname_map = {f.get('fieldKey', ''): f.get('fieldName', f.get('fieldKey', '')) for f in _g.get('fieldList', [])}
                    _gfkeys = [f.get('fieldKey', '') for f in _g.get('fieldList', [])]
                    if meta_data:
                        _fields_json = ', '.join(
                            f'{{"fieldName": "{_gfname_map.get(fk, fk)}", "fieldValues": [{{"retrievedValue": "cell_value", "confidenceScore": "confidence_score", "pageNumber": "page_number", "sectionName": "section_name"}}]}}'
                            for fk in _gfkeys
                        )  # fieldKey hidden from LLM; node7 remaps after
                        all_grid_examples.append(
                            f'{{"gridKey": "{_gk}", "gridName": "{_gn}", "pageNumber": "1", "sectionName": "section_name", "confidenceScore": "confidence_score", "rowList": [{{"order": "1", "pageNumber": "1", "sectionName": "section_name", "confidenceScore": "confidence_score", "fieldValuesList": [{_fields_json}]}}]}}'
                        )
                    else:
                        _fields_json = ', '.join(
                            f'{{"fieldName": "{_gfname_map.get(fk, fk)}", "fieldValues": [{{"retrievedValue": "cell_value"}}]}}'
                            for fk in _gfkeys
                        )  # fieldKey hidden from LLM; node7 remaps after
                        all_grid_examples.append(
                            f'{{"gridKey": "{_gk}", "gridName": "{_gn}", "rowList": [{{"order": "1", "fieldValuesList": [{_fields_json}]}}]}}'
                        )

            # Build token reference list for prompt
            redaction_result = state.get("redaction_result")
            token_lines = ""
            if redaction_result and redaction_result.tokens:
                token_lines = "\n".join(
                    f"  {token.token_id}"
                    for token in redaction_result.tokens
                )
            
            logger.info("[node5_vision_llm_extraction] Token lines being sent to LLM prompt", extra={
                "num_tokens": len(redaction_result.tokens) if redaction_result else 0,
                "token_lines": token_lines
            })

            format_args = {
                "document_id": document_id,
                "document_context": document_context,
                "fields_list": fields_list,
                "field_instructions": field_instructions_str,
                "language_code": state.get("language_code", "en-US"),
                "field_list_language_code": field_list_language_code,
                "grid_table_definitions": grid_table_definitions,
                "grid_values_example": '[' + ',\n '.join(all_grid_examples) + ']' if all_grid_examples else "",
                "all_grid_keys": ', '.join(repr(g.get('gridKey', '')) for g in grid_list),
                "token_lines": token_lines
            }
            logger.info("DEBUG: field_list for prompt", extra={"field_list": format_args["fields_list"]})
            logger.info("[node5_vision_llm_extraction] Format arguments prepared", extra={
                "format_args_keys": list(format_args.keys()),
                "field_list_length": len(format_args["fields_list"])
            })
            if not grid_list or grid_list == []:
                user_prompt = prompt_template.format(**format_args)
            elif grid_list:
                grid_prompt_template = ImageToLLM_GRID_PROMPT if meta_data else ImageToLLM_GRID_PROMPT_SIMPLE
                grid_prompt = grid_prompt_template.format(**format_args)
                user_prompt = f"{prompt_template.format(**format_args)}\n{grid_prompt}"
            logger.info("[node5_vision_llm_extraction] ✅ Prompt formatted successfully", extra={
                "final_prompt_length": len(user_prompt),
                "final_prompt_preview": user_prompt
            })
        except KeyError as ke:
            error_msg = f"Prompt template missing required placeholder: {ke}"
            logger.error("[node5_vision_llm_extraction] %s", error_msg, extra={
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
            logger.error("[node5_vision_llm_extraction] %s", error_msg, exc_info=True)
            return {
                **state,
                "error": error_msg,
                "status": "error"
            }

        logger.info("[node5_vision_llm_extraction] Masked images being sent to LLM", extra={
            "masked_image_urls_count": len(masked_image_urls),
            "masked_image_urls_preview": masked_image_urls[:3]  # Show first 3 for brevity
        })
        content = [{"type": "text", "text": user_prompt}]
        # Add all masked images to the request
        for idx, img_url in enumerate(masked_image_urls):
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": img_url,
                    "detail": "high"
                }
            })
            
            logger.debug(f"[node5_vision_llm_extraction] Added image {idx + 1}/{len(masked_image_urls)}")
        
        messages = [
            {"role": "system", "content": ImageToLLM_System_Prompt},
            {"role": "user", "content": content}
        ]
        
        logger.info("[node5_vision_llm_extraction] Calling Vision LLM", extra={
            "num_images": len(masked_image_urls),
            "prompt_length": len(user_prompt)
        })
        
        # Get Azure OpenAI configuration
        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        
        # Initialize LLM service
        llm_service = LLMService(config=config)
        
        # Call Azure OpenAI GPT-4 Vision
        vision_response = await llm_service.chat_completion(
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.1,
            max_tokens=4096,
            job_id=state.get("job_id"),
            purpose="ImageToLLM",
        )
        
        # Parse and validate response
        response_content = vision_response.get("content", "{}")
        logger.info(f"[node5_vision_llm_extraction] LLM Response : {response_content}")
        
        if not response_content or response_content.strip() == "":
            raise ValueError("Vision LLM returned empty response")
        
        cleaned_response = response_content.strip()

        if cleaned_response.startswith("```"):
            cleaned_response = re.sub(r"^```json\s*", "", cleaned_response)
            cleaned_response = re.sub(r"\s*```$", "", cleaned_response)

        try:
            extracted_data = json.loads(cleaned_response)
        except json.JSONDecodeError as e:
            # LLM sometimes appends extra trailing content after a valid JSON
            # object/array (e.g. repeated output, stray text). Recover by
            # decoding only the first valid JSON value and ignoring the rest,
            # instead of hard-failing the whole chunk.
            try:
                extracted_data, end_idx = json.JSONDecoder().raw_decode(cleaned_response)
                trailing = cleaned_response[end_idx:].strip()
                logger.warning(
                    "[node5_vision_llm_extraction] Vision LLM response had trailing extra data "
                    "after valid JSON — recovered using raw_decode",
                    extra={"json_error": str(e), "trailing_data_preview": trailing[:300]}
                )
            except json.JSONDecodeError:
                logger.error(f"[node5_vision_llm_extraction] Failed to parse Vision LLM response: {str(e)}")
                raise ValueError(f"Vision LLM response is not valid JSON: {str(e)}")
        
        if isinstance(extracted_data, list):
            normalized_data = {}
            for item in extracted_data:
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("gridValuesList"), list):
                    normalized_data.setdefault("gridValuesList", []).extend(item.get("gridValuesList", []))
                    item = {k: v for k, v in item.items() if k != "gridValuesList"}
                normalized_data.update(item)
            extracted_data = normalized_data

        if not isinstance(extracted_data, dict):
            raise ValueError(
                f"Vision LLM response must be a JSON object, got {type(extracted_data).__name__}"
            )

        # ── Remap gridValuesList: fieldName → fieldKey ────────────────────────
        # LLM only sees fieldName (fieldKey hidden in prompt); remap back here so
        # node6 unredaction and node7 formatting always see correct fieldKey.
        raw_grid_list = extracted_data.get("gridValuesList", [])
        if raw_grid_list and isinstance(raw_grid_list, list):
            input_grid_list = state.get("gridlist", [])
            grid_field_maps = {}
            for g in input_grid_list:
                gk = g.get('gridKey', '')
                fn_to_fk = {}
                fk_to_fn = {}
                for f in g.get('fieldList', []):
                    fk = f.get('fieldKey', '')
                    fn = f.get('fieldName', fk)
                    if fk:
                        fn_to_fk[fn] = fk
                        fn_to_fk[fn.casefold()] = fk
                        fk_to_fn[fk] = fn
                grid_field_maps[gk] = (fn_to_fk, fk_to_fn)
            for grid_item in raw_grid_list:
                gk = grid_item.get('gridKey', '')
                fn_to_fk, fk_to_fn = grid_field_maps.get(gk, ({}, {}))
                if not fn_to_fk:
                    continue
                for row in grid_item.get('rowList', []):
                    fvl = row.get('fieldValuesList', [])
                    for idx, field_item in enumerate(fvl):
                        raw_key = field_item.get('fieldKey', '') or field_item.get('fieldName', '')
                        if raw_key in fk_to_fn:
                            resolved_fk = raw_key
                            resolved_fn = fk_to_fn[raw_key]
                        else:
                            resolved_fk = fn_to_fk.get(raw_key) or fn_to_fk.get(raw_key.casefold(), raw_key)
                            resolved_fn = fk_to_fn.get(resolved_fk, raw_key)
                        # Rebuild with correct key order: fieldKey → fieldName → fieldValues → rest
                        reordered = {"fieldKey": resolved_fk, "fieldName": resolved_fn}
                        reordered.update({k: v for k, v in field_item.items() if k not in ("fieldKey", "fieldName")})
                        fvl[idx] = reordered
            logger.info("[node5_vision_llm_extraction] Grid fieldName→fieldKey remapping applied", extra={
                "grid_count": len(raw_grid_list)
            })

        logger.info("[node5_vision_llm_extraction] Vision LLM raw response", extra={
            "vision_response": vision_response,
            "response_content_preview": response_content[:300] if isinstance(response_content, str) else str(response_content)[:300],
            "extracted_data_preview": str(extracted_data)[:300]
        })
        elapsed_ms = (time.time() - start_time) * 1000

        # ── Normalise LLM output shape ────────────────────────────────────────
        # The LLM may return:
        #   (a) a list of flat dicts  → [{"fieldKey": "value", ...}]   (merge → flat dict)
        #   (b) a list of fieldValuesList items → [{"fieldKey":..,"fieldValues":[..]}]
        #   (c) a dict with fieldValuesList wrapper → {"fieldValuesList": [...]}
        #   (d) a flat dict → {"fieldKey": "value", ...}
        # node7 _normalize_to_field_values_list handles (b), (c), (d).
        # We only need to collapse (a) here so it enters node7 as a flat dict.

        if isinstance(extracted_data, list):
            # Detect: are the list items proper fieldValuesList entries?
            is_fvl = any(
                isinstance(item, dict) and "fieldKey" in item and "fieldValues" in item
                for item in extracted_data
            )
            if is_fvl:
                # Already proper fieldValuesList — wrap and pass through
                field_values_list = extracted_data
            else:
                # List of flat dicts — merge into one flat dict so node7 normalises it
                merged: dict = {}
                for item in extracted_data:
                    if isinstance(item, dict):
                        merged.update(item)
                extracted_data = merged
                field_values_list = merged  # node7 will convert
        elif isinstance(extracted_data, dict) and "fieldValuesList" in extracted_data:
            field_values_list = extracted_data["fieldValuesList"]
        else:
            field_values_list = extracted_data  # flat dict or unknown — node7 normalises

        # Count non-empty fields for logging
        if isinstance(field_values_list, list) and field_values_list and isinstance(field_values_list[0], dict) and "fieldValues" in field_values_list[0]:
            non_empty_fields = len([
                item for item in field_values_list
                if any(str(fv.get("retrievedValue", "")) not in ["", "NA", "REDACTED"]
                       for fv in item.get("fieldValues", []))
            ])
            num_fields = len(field_values_list)
        elif isinstance(field_values_list, dict):
            values = [v for k, v in field_values_list.items() if k not in ("confidence_score", "confidenceScore")]
            non_empty_fields = len([v for v in values if v not in ["", "NA", "REDACTED", None]])
            num_fields = len(values)
        else:
            non_empty_fields = 0
            num_fields = 0

        logger.info("[node5_vision_llm_extraction] Vision LLM extraction completed", extra={
            "num_fields_extracted": num_fields,
            "non_empty_fields": non_empty_fields,
            "elapsed_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),
        })

        # ✅ Return ProcessingState compatible dict
        return {
            **state,
            "extracted_data": extracted_data,
            "vision_llm_response": vision_response,
            "llm_response": {"fieldValuesList": field_values_list} if isinstance(field_values_list, list) else {"fieldValuesList": [field_values_list]},
            "status": "data_extracted",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "vision_llm_extraction": elapsed_ms
            },
            "messages": (state.get("messages") or []) + [
                f"Vision LLM extracted {non_empty_fields}/{num_fields} fields successfully"
            ]
        }
        
    except Exception as e:
        logger.error("[node5_vision_llm_extraction] Vision LLM extraction failed", extra={
            "error": str(e),
            "error_type": type(e).__name__,
            "document_id": state.get("document_id")
        }, exc_info=True)
        
        return {
            **state,
            "error": f"Vision LLM extraction failed: {str(e)}",
            "status": "error",
            "extracted_data": {},
            "messages": (state.get("messages") or []) + [
                f"Vision LLM extraction error: {str(e)}"
            ]
        }


async def node6_unredaction(state: ProcessingState) -> ProcessingState:
    """
    Node 6: Unredact PII in extracted data.
    Replaces "REDACTED" placeholders with original PII values from redaction_result.
    
    Args:
        state: Current ProcessingState with extracted_data and redaction_result
    
    Returns:
        Updated ProcessingState with unredacted_data
    """
    start_time = time.time()
    logger.info("[node6_unredaction] Starting unredaction", extra={
        "document_id": state.get("document_id")
    })
    
    try:
        import copy
        extracted_data = state.get("extracted_data", {})
        redaction_result = state.get("redaction_result")
        
        if not redaction_result:
            logger.info("[node6_unredaction] No redaction data, skipping unredaction")
            return {
                **state,
                "unredacted_data": extracted_data,
                "unmasked_response": {"fieldValuesList": [extracted_data]},
                "status": "unredaction_skipped"
            }
        
        # Deep copy to avoid mutation
        unredacted_data = copy.deepcopy(extracted_data)
        
        # Build token map
        token_map = {token.token_id: token.original_value for token in redaction_result.tokens}
        
        # Replace tokens recursively
        num_replaced = _replace_tokens_recursive(unredacted_data, token_map)
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        logger.info("[node6_unredaction] Token map for unredaction", extra={
            "token_map": token_map
        })
        logger.info("[node6_unredaction] Extracted data before unredaction", extra={
            "extracted_data": extracted_data
        })

        logger.info("[node6_unredaction] Unredaction completed", extra={
            "unredacted_data": unredacted_data,
            "num_tokens_replaced": num_replaced,
            "elapsed_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),

        })
        
        # ✅ Return ProcessingState compatible dict
        return {
            **state,
            "unredacted_data": unredacted_data,
            "unmasked_response": {"fieldValuesList": [unredacted_data]},
            "status": "unredacted",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "unredaction": elapsed_ms
            },
            "messages": (state.get("messages") or []) + [
                f"Unredacted {num_replaced} tokens"
            ]
        }
        
    except Exception as e:
        logger.error("[node6_unredaction] Unredaction failed", extra={
            "error": str(e),
            "document_id": state.get("document_id")
        }, exc_info=True)
        
        # Continue with extracted data if unredaction fails
        return {
            **state,
            "unredacted_data": state.get("extracted_data", {}),
            "messages": (state.get("messages") or []) + [
                f"Unredaction failed, using extracted data: {str(e)}"
            ]
        }


async def node7_format_validate(state: ProcessingState) -> ProcessingState:
    """
    Node 7: Format and validate final output for ImageToLLM_prompt extraction.

    Converts unredacted data to final fieldValuesList format.

    Args:
        state: Current ProcessingState with unredacted_data

    Returns:
        Updated ProcessingState with final_response matching compile_job_results expectations
    """
    start_time = time.time()
    logger.info("[node7_format_validate] ========== FORMATTING IMAGE EXTRACTION OUTPUT ==========")
    logger.info("[node7_format_validate] Starting output formatting", extra={
        "document_id": state.get("document_id")
    })

    try:
        # Gather all required fields from state
        unredacted_data = state.get("unredacted_data", {})
        node_timings = state.get("node_timings", {})
        total_time_ms = sum(node_timings.values())
        document_context = state.get("document_context", "")

        # Separate gridValuesList from regular field data (present when gridList was in the request)
        grid_values_list = unredacted_data.get("gridValuesList", []) if isinstance(unredacted_data, dict) else []
        extracted_fields = (
            {k: v for k, v in unredacted_data.items() if k != "gridValuesList"}
            if grid_values_list else unredacted_data
        )

        if (
            isinstance(extracted_fields, dict)
            and list(extracted_fields.keys()) == ["fieldValuesList"]
            and isinstance(extracted_fields["fieldValuesList"], list)
        ):
            logger.info(
                "[node7_format_validate] Unwrapping LLM fieldValuesList from extractedData dict",
                extra={"num_fields": len(extracted_fields["fieldValuesList"])}
            )
            extracted_fields = extracted_fields["fieldValuesList"]

        field_list = state.get("field_list", []) or []
        document_id = state.get("document_id", "")
        meta_data = state.get("meta_data", False) or False

        # Build fieldName → fieldKey map for remapping when metaData=True
        # casefold keys so lookup is case-insensitive (matches LLM casing variations)
        field_name_to_key = {
            f.get("fieldName", "").casefold(): f.get("fieldKey", "")
            for f in field_list
            if f.get("fieldName") and f.get("fieldKey")
        }
        # Also keep original fieldName for preserving correct casing in fieldName field
        field_name_canonical = {
            f.get("fieldName", "").casefold(): f.get("fieldName", "")
            for f in field_list
            if f.get("fieldName")
        }

        def _is_canonical_fvl(items):
            """True when every item already has fieldValues (canonical shape)."""
            return (
                isinstance(items, list)
                and bool(items)
                and all(isinstance(i, dict) and "fieldValues" in i for i in items)
            )

        if meta_data and _is_canonical_fvl(extracted_fields):
            # LLM returned fieldName only — remap to add fieldKey (case-insensitive lookup)
            for item in extracted_fields:
                if "fieldKey" not in item or not item["fieldKey"]:
                    fn = item.get("fieldName", "")
                    matched_key = field_name_to_key.get(fn.casefold(), fn)
                    item["fieldKey"] = matched_key
                    # Normalise fieldName to canonical casing from payload
                    item["fieldName"] = field_name_canonical.get(fn.casefold(), fn)
            field_values_list = extracted_fields
            logger.info(
                "[node7_format_validate] metaData=True — remapped fieldName→fieldKey in fieldValuesList",
                extra={"field_count": len(field_values_list)}
            )
        else:
            field_values_list = _normalize_to_field_values_list(
                extracted_fields=extracted_fields,
                field_list=field_list,
                document_id=document_id
            )
            logger.info(
                "[node7_format_validate] Normalized fieldValuesList",
                extra={"field_count": len(field_values_list)}
            )

        logger.info(
            "[node7_format_validate] gridValuesList from unredacted data",
            extra={"grid_count": len(grid_values_list)}
        )
        # Per-grid diagnostics
        if isinstance(unredacted_data, dict):
            input_grid_keys = {g.get('gridKey', '') for g in state.get("gridlist", [])}
            returned_grid_keys = {item.get("gridKey") for item in grid_values_list} if grid_values_list else set()
            for gk in input_grid_keys:
                if gk not in returned_grid_keys:
                    logger.warning("[node7_format_validate] GridKey '%s': not found in LLM gridValuesList response", gk)
                else:
                    total_rows = sum(len(item.get("rowList", [])) for item in grid_values_list if item.get("gridKey") == gk)
                    if total_rows == 0:
                        logger.info("[node7_format_validate] GridKey '%s': LLM returned 0 rows", gk)
                    else:
                        logger.info("[node7_format_validate] GridKey '%s': %d rows extracted", gk, total_rows)

        # Inject gridName and fix documentIds from input (LLM often generates random UUIDs)
        if grid_values_list:
            input_grid_list = state.get("gridlist", [])
            grid_name_map = {g.get('gridKey', ''): g.get('gridName', g.get('gridKey', '')) for g in input_grid_list}
            for grid_item in grid_values_list:
                gk = grid_item.get('gridKey', '')
                gn = grid_name_map.get(gk, grid_item.get('gridName', gk))
                # Rebuild dict so documentId appears right after gridKey/gridName
                # (not appended at the end) — set it here BEFORE reordering, since
                # adding it after the reorder would just re-append it last again.
                updated_item = {"gridKey": gk, "gridName": gn, "documentId": document_id}
                updated_item.update({
                    k: v for k, v in grid_item.items()
                    if k not in ("gridKey", "gridName", "documentId")
                })
                grid_item.clear()
                grid_item.update(updated_item)
                # Fix documentId in every fieldValue of every row
                for row in grid_item.get("rowList", []):
                    for field_item in row.get("fieldValuesList", []):
                        for fv in field_item.get("fieldValues", []):
                            fv["documentId"] = document_id

        # Build final response in the expected format
        final_response = {
            # "messageTypeVersion": message_type_version,
            # "requestIdentifier": request_identifier,
            "bu":state.get("bu",""),
            "version":state.get("version",""),
            "status": "success",
            "fieldValuesList": field_values_list,
        }
        if grid_values_list:
            final_response["gridValuesList"] = grid_values_list

        elapsed_ms = (time.time() - start_time) * 1000

        logger.info("[node7_format_validate] Final response ready", extra={
            "fields_count": len(field_values_list),
            "grids_count": len(grid_values_list) if grid_values_list else 0,
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })

        return {
            **state,
            "final_response": final_response,
            "status": "completed",
            "processing_time_ms": total_time_ms,
            "node_timings": {
                **node_timings,
                "format_validate": elapsed_ms
            }
        }

    except Exception as e:
        logger.error("[node7_format_validate] ❌ Formatting/validation failed", extra={
            "error": str(e),
            "document_id": state.get("document_id")
        }, exc_info=True)

        return {
            **state,
            "error": f"Output formatting failed: {str(e)}",
            "status": "error"
        }


def _normalize_to_field_values_list(
    extracted_fields: Any,
    field_list: List[Dict[str, Any]],
    document_id: str
) -> List[Dict[str, Any]]:
    """
    Normalize mixed LLM extraction payloads into fieldValuesList format.

    Supported input shapes:
    - dict: {"FieldKeyOrName": "value"} or value object
    - list: already in fieldValuesList-like format
    """
    key_to_name: Dict[str, str] = {}
    name_to_key: Dict[str, str] = {}

    for field in field_list:
        if not isinstance(field, dict):
            continue
        field_key = (field.get("fieldKey") or "").strip()
        field_name = (field.get("fieldName") or field_key).strip()
        if not field_key:
            continue
        key_to_name[field_key] = field_name
        name_to_key[field_name.casefold()] = field_key

    def _resolve_field_identity(raw_key: str) -> Tuple[str, str]:
        raw_key = (raw_key or "").strip()
        if not raw_key:
            return "", ""
        if raw_key in key_to_name:
            return raw_key, key_to_name[raw_key]
        mapped_key = name_to_key.get(raw_key.casefold())
        if mapped_key:
            return mapped_key, key_to_name.get(mapped_key, raw_key)
        return raw_key, key_to_name.get(raw_key, raw_key)

    def _clean(val: Any) -> str:
        """Replace newlines/tabs with a space and strip surrounding whitespace."""
        if val is None:
            return "NA"
        s = str(val).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").replace("\t", " ")
        return " ".join(s.split())  # collapse multiple spaces

    def _build_field_value(raw_val: Any) -> Dict[str, Any]:
        if isinstance(raw_val, dict):
            retrieved_value = raw_val.get("retrievedValue", raw_val.get("value", raw_val.get("text", "NA")))
            return {
                "documentId": str(raw_val.get("documentId") or document_id or ""),
                "retrievedValue": _clean(retrieved_value),
            }

        return {
            "documentId": str(document_id or ""),
            "retrievedValue": _clean(raw_val),
        }

    if isinstance(extracted_fields, list):
        normalized_list: List[Dict[str, Any]] = []
        for item in extracted_fields:
            if not isinstance(item, dict):
                continue

            raw_key = item.get("fieldKey") or item.get("fieldName") or ""
            field_key, mapped_name = _resolve_field_identity(raw_key)
            if not field_key:
                continue

            field_name = item.get("fieldName") or mapped_name or field_key
            raw_values = item.get("fieldValues")

            if isinstance(raw_values, list) and raw_values:
                field_values = [_build_field_value(v) for v in raw_values]
            elif raw_values is not None:
                field_values = [_build_field_value(raw_values)]
            else:
                fallback_value = item.get("retrievedValue", "NA")
                field_values = [_build_field_value(fallback_value)]

            normalized_list.append(
                {
                    "fieldKey": field_key,
                    "fieldName": str(field_name),
                    "fieldValues": field_values,
                }
            )
        return normalized_list

    if isinstance(extracted_fields, dict):
        normalized_list = []
        for raw_key, raw_val in extracted_fields.items():
            if raw_key in ["confidence_score", "confidenceScore"]:
                continue
            field_key, field_name = _resolve_field_identity(str(raw_key))
            if not field_key:
                continue
            normalized_list.append(
                {
                    "fieldKey": field_key,
                    "fieldName": field_name,
                    "fieldValues": [_build_field_value(raw_val)],
                }
            )
        return normalized_list

    return []

async def node8_export_to_excel_node_default(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 8: Export extracted fields to Excel (default implementation).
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
# ============================================================================
# Helper Functions
# ============================================================================
def _text_match(search_text: str, target_text: str, fuzzy: bool = True) -> bool:
    """
    Check if search_text matches target_text (case-insensitive, with optional fuzzy matching).
    """
    search_lower = re.sub(r"\s+", " ", (search_text or "").lower()).strip()
    target_lower = re.sub(r"\s+", " ", (target_text or "").lower()).strip()

    # OCR-safe normalized forms (remove punctuation and spacing noise).
    search_compact = re.sub(r"[^a-z0-9]", "", search_lower)
    target_compact = re.sub(r"[^a-z0-9]", "", target_lower)
    
    if search_lower == target_lower:
        return True

    if search_compact and target_compact and search_compact == target_compact:
        return True
    
    if fuzzy and search_lower in target_lower:
        return True

    if fuzzy and search_compact and target_compact and search_compact in target_compact:
        return True

    
    return False
    

async def _process_single_page_azure(
    page_info: Dict[str, Any],
    azure_ocr: 'AzureDocumentIntelligenceOCR',
    document_id: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """
    Process one page with Azure DI OCR: quality-gate (CPU) then a single Azure DI call
    that returns both polygon data and the page angle.  If the detected angle is significant
    a second call is made on the rotated image — this is rare and still runs in parallel with
    other pages, so total wall-clock time stays low.

    Returns:
        (page_data_item, page_image_entry, page_text)
    """
    page_number = page_info["page_number"]
    image = page_info["image"]
    min_angle_threshold = float(os.getenv("MIN_AZURE_ANGLE_THRESHOLD", "0.5"))

    # CPU-only quality-gate enhancement
    processed_image, quality_meta = quality_gate_enhance_image(
        image=image,
        threshold=float(os.getenv("IMG_QUALITY_THRESHOLD", "0.5")),
        laplacian_reference=float(os.getenv("IMG_QUALITY_LAPLACIAN_REF", "100.0")),
        context="v2_shared_preprocess",
        document_id=document_id,
    )
    logger.info("[_process_single_page_azure] Quality gate applied", extra={
        "document_id": document_id,
        "page_number": page_number,
        "quality_score": quality_meta.get("quality_score"),
        "enhanced": quality_meta.get("enhanced"),
    })

    # Convert to PNG bytes
    img_buffer = io.BytesIO()
    processed_image.save(img_buffer, format="PNG")
    image_bytes = img_buffer.getvalue()

    # Single Azure DI call — returns polygons AND page angle (replaces separate angle probe)
    logger.info("[_process_single_page_azure] Calling Azure DI OCR (combined angle+polygons)", extra={
        "document_id": document_id,
        "page_number": page_number,
        "image_bytes_size": len(image_bytes),
    })
    try:
        ocr_result = await azure_ocr.extract_with_polygons_from_bytes(
            image_bytes, f"page_{page_number}.png"
        )
    except Exception as az_e:
        logger.error("[_process_single_page_azure] Azure DI OCR failed", extra={
            "document_id": document_id,
            "page_number": page_number,
            "error": str(az_e),
            "error_type": type(az_e).__name__,
        }, exc_info=True)
        raise

    az_pages = ocr_result.get("pages", [])
    detected_angle = float(az_pages[0].get("angle", 0) or 0) if az_pages else 0.0

    # If rotation is significant, rotate the image and re-OCR once (still runs in parallel
    # with other pages so wall-clock cost is the same as a single sequential pass)
    if abs(detected_angle) >= min_angle_threshold:
        logger.info("[_process_single_page_azure] Significant angle detected — rotating and re-running OCR", extra={
            "document_id": document_id,
            "page_number": page_number,
            "detected_angle": detected_angle,
        })
        processed_image = processed_image.rotate(
            detected_angle, expand=True, resample=Image.Resampling.BICUBIC
        )
        img_buffer = io.BytesIO()
        processed_image.save(img_buffer, format="PNG")
        image_bytes = img_buffer.getvalue()
        try:
            ocr_result = await azure_ocr.extract_with_polygons_from_bytes(
                image_bytes, f"page_{page_number}_rotated.png"
            )
        except Exception as az_e:
            logger.error("[_process_single_page_azure] Azure DI OCR (post-rotation) failed", extra={
                "document_id": document_id,
                "page_number": page_number,
                "error": str(az_e),
            }, exc_info=True)
            raise
        az_pages = ocr_result.get("pages", [])
    else:
        logger.info("[_process_single_page_azure] No significant rotation", extra={
            "document_id": document_id,
            "page_number": page_number,
            "detected_angle": detected_angle,
        })

    if az_pages:
        az_page = az_pages[0]
        words = az_page.get("words", [])
        lines = az_page.get("lines", [])
    else:
        words, lines = [], []

    page_text = ocr_result.get("full_text") or "\n".join(
        line["content"] for line in lines if line.get("content")
    )

    logger.info("[_process_single_page_azure] Page completed", extra={
        "document_id": document_id,
        "page_number": page_number,
        "num_words": len(words),
        "num_lines": len(lines),
        "angle_corrected": abs(detected_angle) >= min_angle_threshold,
    })

    page_data_item = {
        "page_number": page_number,
        "width": processed_image.width,
        "height": processed_image.height,
        "unit": "pixel",
        "words": words,
        "lines": lines,
    }
    page_image_item = {"page_number": page_number, "image": processed_image}
    return page_data_item, page_image_item, page_text


async def _process_single_page_textract(
    page_info: Dict[str, Any],
    textract_client: Any,
    document_id: str,
    s3_key: str,
    file_bytes_len: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """
    Process one page with AWS Textract OCR using asyncio.to_thread so multiple pages
    can run concurrently without blocking the event loop.

    Returns:
        (page_data_item, page_image_entry, text_lines)
    """
    page_number = page_info["page_number"]
    image = page_info["image"]

    img_buffer = io.BytesIO()
    image.save(img_buffer, format="PNG")
    image_bytes = img_buffer.getvalue()

    logger.info("[_process_single_page_textract] Calling Textract", extra={
        "document_id": document_id,
        "page_number": page_number,
        "image_bytes_size": len(image_bytes),
    })

    try:
        response = await asyncio.to_thread(
            textract_client.detect_document_text,
            Document={"Bytes": image_bytes}
        )
    except Exception as tex_e:
        logger.error("[_process_single_page_textract] Textract failed", extra={
            "document_id": document_id,
            "page_number": page_number,
            "error": str(tex_e),
            "error_type": type(tex_e).__name__,
            "s3_key": s3_key,
            "file_size_bytes": file_bytes_len,
            "image_bytes_size": len(image_bytes),
        }, exc_info=True)
        raise

    words: List[Dict[str, Any]] = []
    lines: List[Dict[str, Any]] = []
    text_lines: List[str] = []

    for block in response.get("Blocks", []):
        if block.get("BlockType") == "LINE":
            polygon = []
            for point in block.get("Geometry", {}).get("Polygon", []) or []:
                polygon.extend([point.get("X"), point.get("Y")])
            text = block.get("Text", "")
            lines.append({"content": text, "polygon": polygon, "spans": []})
            if text:
                text_lines.append(text)
        elif block.get("BlockType") == "WORD":
            polygon = []
            for point in block.get("Geometry", {}).get("Polygon", []) or []:
                polygon.extend([point.get("X"), point.get("Y")])
            words.append({
                "content": block.get("Text", ""),
                "polygon": polygon,
                "confidence": block.get("Confidence"),
                "span": None,
            })

    logger.info("[_process_single_page_textract] Page completed", extra={
        "document_id": document_id,
        "page_number": page_number,
        "num_words": len(words),
        "num_lines": len(lines),
    })

    page_data_item = {
        "page_number": page_number,
        "width": image.width,
        "height": image.height,
        "unit": "pixel",
        "words": words,
        "lines": lines,
    }
    page_image_item = {"page_number": page_number, "image": image}
    return page_data_item, page_image_item, text_lines


async def _correct_image_orientation_via_azure(
    image: Image.Image,
    document_id: str,
    azure_ocr: 'AzureDocumentIntelligenceOCR',
    page_number: int = 1
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Detect page angle with Azure DI and rotate the page image when needed."""
    try:
        min_angle_threshold = float(os.getenv("MIN_AZURE_ANGLE_THRESHOLD", "0.5"))

        # Azure DI expects bytes; use PNG to preserve quality for detection.
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        probe_bytes = buffer.getvalue()

        result = await azure_ocr.extract_from_bytes(
            probe_bytes,
            f"{document_id}_page_{page_number}.png",
            apply_quality_gate=False
        )

        detected_angle = 0.0
        if result.get("pages"):
            detected_angle = float(result["pages"][0].get("angle", 0) or 0)

        if abs(detected_angle) < min_angle_threshold:
            return image, {
                "angle_detected": detected_angle,
                "angle_corrected": False,
                "reason": "below_threshold",
                "threshold": min_angle_threshold
            }

        rotation_to_apply = detected_angle

        corrected_image = image.rotate(rotation_to_apply, expand=True, resample=Image.Resampling.BICUBIC)

        return corrected_image, {
            "angle_detected": detected_angle,
            "angle_corrected": True,
            "rotation_applied": rotation_to_apply,
            "threshold": min_angle_threshold
        }

    except Exception as e:
        logger.warning(f"[AngleCorrect] Failed on page {page_number}, skipping correction: {e}")
        return image, {"error": str(e), "angle_corrected": False}


def _load_page_images(file_bytes: bytes, num_pages: int) -> List[Dict[str, Any]]:
    """
    Load up to num_pages images from a PDF or image file using fitz (PyMuPDF).
    Returns a list of dicts with page_number and PIL Image objects.
    """
    import fitz  # PyMuPDF
    from PIL import Image
    import io

    logger.info("[_load_page_images] Loading page images (fitz)", extra={
        "file_size_bytes": len(file_bytes),
        "expected_pages": num_pages
    })
    if num_pages > 3:
        logger.info(f"total pages is {num_pages} but only 3 pages can be analyzed")
    else:
        logger.info("Pdf has been uploaded and converted to Image max 3 pages allowed")

    try:
        # Try PDF with fitz
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        images = []
        for i in range(min(num_pages, len(doc))):
            page = doc[i]
            pix = page.get_pixmap(dpi=300)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            images.append({"page_number": i+1, "image": img})
        doc.close()
        logger.info(f"[_load_page_images] ✅ Loaded {len(images)} pages from PDF using fitz")
        return images
    except Exception as pdf_error:
        logger.warning(f"[_load_page_images] Not a PDF or failed to load as PDF with fitz: {pdf_error}")
        # Fallback: try as image
        logger.info("[_load_page_images] Trying to load as image")
        try:
            image = Image.open(io.BytesIO(file_bytes))
            image.load()
            logger.info(f"[_load_page_images] ✅ Loaded image: {image.format} {image.size}")
            return [{"page_number": 1, "image": image}]
        except Exception as img_error:
            error_msg = f"Failed to load as image. Error: {str(img_error)}"
            logger.error(f"[_load_page_images] ❌ {error_msg}")
            raise ValueError(error_msg)


def _replace_tokens_recursive(data: Any, token_map: Dict[str, str]) -> int:
    """
    Recursively replace PII tokens in data structure.
    """
    count = 0
    
    if isinstance(data, dict):
        for key in data:
            if isinstance(data[key], str):
                for token_id, original_value in token_map.items():
                    if token_id in data[key]:
                        data[key] = data[key].replace(token_id, original_value)
                        count += 1
            else:
                count += _replace_tokens_recursive(data[key], token_map)
    elif isinstance(data, list):
        for i, item in enumerate(data):
            if isinstance(item, str):
                for token_id, original_value in token_map.items():
                    if token_id in item:
                        data[i] = item.replace(token_id, original_value)
                        count += 1
            else:
                count += _replace_tokens_recursive(item, token_map)
    
    return count


# Export all nodes
__all__ = [
    "node1_ocr_extraction",
    "node2_pii_redaction",
    "node3_pii_polygon_mapping",
    "node4_image_masking",
    "node5_vision_llm_extraction",
    "node6_unredaction",
    "node7_format_validate"
]