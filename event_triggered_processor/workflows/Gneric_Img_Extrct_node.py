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
from prompts.grid_prompt import ImageToLLM_GRID_PROMPT
from prompts.system_prompts import ImageToLLM_System_Prompt


# ✅ CHANGED: Import ProcessingState from state.py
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
            "pdf_max_pages": 3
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

            # Load PIL images (needed for masking in node4 regardless of OCR engine)
            num_pages_to_load = 3 if is_pdf else 1
            try:
                page_images = _load_page_images(file_bytes, num_pages=num_pages_to_load)
                if not page_images:
                    raise ValueError("No pages loaded from file")
                logger.info("[node1_ocr_extraction] Pages loaded for masking", extra={
                    "document_id": document_id,
                    "pages_loaded": len(page_images)
                })
            except Exception as e:
                logger.error("[node1_ocr_extraction] Failed loading page images", extra={
                    "document_id": document_id,
                    "error": str(e)
                }, exc_info=True)
                raise

            for page_info in page_images:
                page_number = page_info["page_number"]
                image = page_info["image"]

                # Angle correction via Azure DI page angle 
                image, angle_meta = await _correct_image_orientation_via_azure(
                    image=image,
                    document_id=document_id,
                    azure_ocr=azure_ocr,
                    page_number=page_number
                )
                logger.info("[node1_ocr_extraction] Angle correction applied", extra={
                    "document_id": document_id,
                    "page_number": page_number,
                    **angle_meta
                })

                # apply quality-gated enhancement  and reuse this image downstream.
                processed_image, quality_meta = quality_gate_enhance_image(
                    image=image,
                    threshold=float(os.getenv("IMG_QUALITY_THRESHOLD", "0.5")),
                    laplacian_reference=float(os.getenv("IMG_QUALITY_LAPLACIAN_REF", "100.0")),
                    context="v2_shared_preprocess",
                    document_id=document_id,
                )
                logger.info("[node1_ocr_extraction] Applied shared enhancement for Azure page", extra={
                    "document_id": document_id,
                    "page_number": page_number,
                    "quality_score": quality_meta.get("quality_score"),
                    "laplacian_variance": quality_meta.get("laplacian_variance"),
                    "threshold": quality_meta.get("threshold"),
                    "enhanced": quality_meta.get("enhanced")
                })

                # Convert page image to PNG bytes for Azure DI
                img_buffer = io.BytesIO()
                processed_image.save(img_buffer, format="PNG")
                image_bytes = img_buffer.getvalue()

                logger.info("[node1_ocr_extraction] Calling Azure Document Intelligence OCR", extra={
                    "document_id": document_id,
                    "page_number": page_number,
                    "image_bytes_size": len(image_bytes)
                })

                try:
                    ocr_result = await azure_ocr.extract_with_polygons_from_bytes(
                        image_bytes, f"page_{page_number}.png"
                    )
                except Exception as az_e:
                    logger.error("[node1_ocr_extraction] Azure DI OCR failed", extra={
                        "document_id": document_id,
                        "page_number": page_number,
                        "error": str(az_e),
                        "error_type": type(az_e).__name__
                    }, exc_info=True)
                    raise

                # Azure DI returns one page per image call — take index 0
                az_pages = ocr_result.get("pages", [])
                if az_pages:
                    az_page = az_pages[0]
                    words = az_page.get("words", [])
                    lines = az_page.get("lines", [])
                else:
                    words, lines = [], []

                for line in lines:
                    if line.get("content"):
                        full_text_parts.append(line["content"])

                page_data.append({
                    "page_number": page_number,
                    "width": processed_image.width,
                    "height": processed_image.height,
                    "unit": "pixel",   # polygons are normalized 0-1; node4 scales by img_w/img_h
                    "words": words,
                    "lines": lines
                })
                all_page_images.append({"page_number": page_number, "image": processed_image})

                logger.info("[node1_ocr_extraction] Azure OCR page completed", extra={
                    "document_id": document_id,
                    "page_number": page_number,
                    "num_words": len(words),
                    "num_lines": len(lines)
                })

        # ======================================================================
        # AWS TEXTRACT PATH (default)
        # ======================================================================
        else:
            logger.info("[node1_ocr_extraction] Using AWS Textract OCR", extra={
                "document_id": document_id
            })

            textract = boto3.client("textract", region_name=AWS_REGION)

            if is_pdf:
                # 2a) PDF: convert up to 3 pages to images
                try:
                    page_images = _load_page_images(file_bytes, num_pages=3)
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

                # 3a) Send each page (max 3) to Textract
                for page_info in page_images:
                    page_number = page_info["page_number"]
                    image = page_info["image"]

                    # Convert the page image to PNG bytes for Textract
                    img_buffer = io.BytesIO()
                    image.save(img_buffer, format="PNG")
                    image_bytes = img_buffer.getvalue()

                    logger.info("[node1_ocr_extraction] Prepared Textract payload (PDF page)", extra={
                        "document_id": document_id,
                        "page_number": page_number,
                        "payload_source": "pdf_page_png_bytes",
                        "page_size": getattr(image, "size", None),
                        "page_mode": getattr(image, "mode", None),
                        "textract_payload_size_bytes": len(image_bytes)
                    })

                    logger.info("[node1_ocr_extraction] Calling Textract.detect_document_text", extra={
                        "document_id": document_id,
                        "page_number": page_number,
                        "image_bytes_size": len(image_bytes)
                    })

                    try:
                        response = textract.detect_document_text(Document={"Bytes": image_bytes})
                    except Exception as tex_e:
                        logger.error("[node1_ocr_extraction] Textract.detect_document_text failed", extra={
                            "document_id": document_id,
                            "page_number": page_number,
                            "error": str(tex_e),
                            "error_type": type(tex_e).__name__,
                            "s3_key": s3_key,
                            "file_size_bytes": len(file_bytes),
                            "image_bytes_size": len(image_bytes),
                            "payload_source": "pdf_page_png_bytes"
                        }, exc_info=True)
                        raise

                    # Parse Textract response blocks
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
                        "page_number": page_number,
                        "width": image.width,
                        "height": image.height,
                        "unit": "pixel",
                        "words": words,
                        "lines": lines
                    })
                    all_page_images.append({"page_number": page_number, "image": image})

                    logger.info("[node1_ocr_extraction] Page OCR completed", extra={
                        "document_id": document_id,
                        "page_number": page_number,
                        "num_words": len(words),
                        "num_lines": len(lines)
                    })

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

            for page in ocr_result.get("pages", []):
                page_num = page["page_number"]
                pii_words = original_value.lower().strip().split()
                is_single_word = len(pii_words) == 1

                # Word-level: ONLY for single-word PII, exact match only
                if is_single_word:
                    for word in page.get("words", []):
                        if word["content"].lower().strip() == original_value.lower().strip():
                            pii_polygon_map.append({
                                "token_id": token_id,
                                "original_value": original_value,
                                "entity_type": token.category,
                                "page_number": page_num,
                                "polygon": word["polygon"],
                                "content": word["content"],
                                "match_type": "word"
                            })

                # Line-level: exact match for multi-word PII
                else:
                    for line in page.get("lines", []):
                        if original_value.lower().strip() in line["content"].lower().strip():
                            pii_polygon_map.append({
                                "token_id": token_id,
                                "original_value": original_value,
                                "entity_type": token.category,
                                "page_number": page_num,
                                "polygon": line["polygon"],
                                "content": line["content"],
                                "match_type": "line"
                            })
        
        elapsed_ms = (time.time() - start_time) * 1000
        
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
                        draw.text((left_x, mid_y), token_id, fill="white", font=font, anchor="lm")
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
            original_buffer = io.BytesIO()
            masked_image.save(original_buffer, format="PNG")
            original_size = len(original_buffer.getvalue())
            compression_ratio = (1 - len(jpeg_bytes) / original_size) * 100
            
            img_base64 = base64.b64encode(jpeg_bytes).decode('utf-8')
            
            logger.info("[node4_image_masking] Image optimized for LLM", extra={
                "page_number": page_num,
                "original_size_kb": round(original_size / 1024, 2),
                "compressed_size_kb": round(len(jpeg_bytes) / 1024, 2),
                "compression_ratio_percent": round(compression_ratio, 2),
                "final_dimensions": save_image.size
            })

            # Save masked image to S3 for V2 payloads only (if toggle is enabled)
            version = state.get("version", "")
            job_id = state.get("job_id", "unknown")
            
            if SAVE_MASKED_IMAGE_VERSION2 and version == "2":
                try:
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

        # ✅ Return ProcessingState compatible dict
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
            prompt_item = dynamodb_helper.get_item(
                table_name=PROMPTS_TABLE_NAME,
                key={"prompt_id": "ImageToLLM_prompt"}
            )
            if not prompt_item or "PROMPT" not in prompt_item:
                error_msg = "ImageToLLM_prompt not found or PROMPT field missing in DynamoDB"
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
            fields_list = ", ".join(f'"{f.get("fieldKey")}"' for f in field_list)
            # Convert field_list dicts to FieldDefinition objects
            field_objects = [FieldDefinition(**field_dict) for field_dict in state["field_list"]]

            field_list_language_code = state.get("fieldListLanguageCode","")
            logger.info("field_list_language_code : %s",field_list_language_code)
            
            # Prepare field instructions for prompt with extraction type and aliases (like their working code)
            field_instructions = []
            for field in field_objects:
            # Determine extraction type from mapping
                extraction_type = get_extraction_type(field.fieldKey)
                
                # Get aliases from mapping
                aliases = get_aliases(field.fieldKey)
                
                # Build instruction string
                instruction = f"""
                    FieldKey: "{field.fieldKey}"
                    - FieldName: {field.fieldName}
                    - Type: {field.fieldType}
                    - ExtractionType: {extraction_type}
                    - Aliases: {", ".join(aliases) if aliases else "N/A"}"""
                if field.fieldContext:  # ✅ Attribute access
                    instruction += f"\n- Context: {field.fieldContext}"  # ✅ Attribute access 
                # if field.get("fieldHelpText"):
                #     instruction += f'\n- Description: {field["fieldHelpText"]}'
                # if field.get("additionalPrompt"):
                #     instruction += f'\n- Search Instructions: {field["additionalPrompt"]}'
                # if field.get("additionalContext"):
                #     instruction += f'\n- Context: {field["additionalContext"]}'
                # context_list = field.get("fieldContextList") or []
                # if context_list:
                #     instruction += "\n- Additional Context:"
                #     for ctx in sorted(context_list, key=lambda x: x.get('order', 0)):
                #         instruction += f'\n  - {ctx.get("context", "")}'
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
                        grid_table_definitions += f" [Context: {grid_context}]"
                    grid_fields = grid.get('fieldList', [])
                    if grid_fields:
                        field_keys = [f.get('fieldKey', '') for f in grid_fields]
                        grid_table_definitions += f'Table: "{grid_key}" ({grid_name}):\n'
                        for gf in grid_fields:
                            fk = gf.get('fieldKey', '')
                            fn = gf.get('fieldName', fk)
                            ft = gf.get('fieldType', '')
                            fc = gf.get('fieldContext', '')
                            line = f'  - fieldKey="{fk}" ({fn}, type={ft})'
                            if fc:
                                line += f": [Context: {fc}]"
                            grid_table_definitions += line + "\n"
                                                
                        grid_table_definitions += "\n"
                for _g in grid_list:
                    _gk = _g.get('gridKey', 'table_key')
                    _gn = _g.get('gridName', _gk)
                    _gfname_map = {f.get('fieldKey', ''): f.get('fieldName', f.get('fieldKey', '')) for f in _g.get('fieldList', [])}
                    _gfkeys = [f.get('fieldKey', '') for f in _g.get('fieldList', [])]
                    _fields_json = ', '.join(
                        f'{{"fieldKey": "{fk}", "fieldName": "{_gfname_map.get(fk, fk)}", "fieldValues": [{{"retrievedValue": "cell_value", "confidenceScore": "", "pageNumber": "", "sectionName": ""}}]}}'
                        for fk in _gfkeys
                    )
                    all_grid_examples.append(
                        f'{{"gridKey": "{_gk}", "gridName": "{_gn}", "documentId": "<document_id>", "pageNumber": "1", "sectionName": "", "confidenceScore": "", "rowList": [{{"order": "1", "pageNumber": "1", "sectionName": "", "confidenceScore": "", "fieldValuesList": [{_fields_json}]}}]}}'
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
                grid_prompt = ImageToLLM_GRID_PROMPT.format(**format_args)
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
        
        try:
            extracted_data = json.loads(response_content)
        except json.JSONDecodeError as e:
            logger.error(f"[node5_vision_llm_extraction] Failed to parse Vision LLM response: {str(e)}")
            raise ValueError(f"Vision LLM response is not valid JSON: {str(e)}")
        logger.info("[node5_vision_llm_extraction] Vision LLM raw response", extra={
            "vision_response": vision_response,
            "response_content_preview": response_content[:300] if isinstance(response_content, str) else str(response_content)[:300],
            "extracted_data_preview": str(extracted_data)[:300]
        })
        elapsed_ms = (time.time() - start_time) * 1000
        
        # Count non-empty extractions
        non_empty_fields = len([v for v in extracted_data.values() if v not in ["", "NA", "REDACTED", None]])
        
        logger.info("[node5_vision_llm_extraction] Vision LLM extraction completed", extra={
            "num_fields_extracted": len(extracted_data),
            "non_empty_fields": non_empty_fields,
            "elapsed_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2),

        })
        
        # ✅ Return ProcessingState compatible dict
        return {
            **state,
            "extracted_data": extracted_data,
            "vision_llm_response": vision_response,
            "llm_response": {"fieldValuesList": [extracted_data]},  # For compatibility
            "status": "data_extracted",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "vision_llm_extraction": elapsed_ms
            },
            "messages": (state.get("messages") or []) + [
                f"Vision LLM extracted {non_empty_fields}/{len(extracted_data)} fields successfully"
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

    Converts unredacted data to extractedData format with image URLs and OCR text
    required by compile_job_results.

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
        masked_image_urls = state.get("masked_image_urls", [])
        page_images = []
        page_images_data = state.get("page_images", [])
        request_identifier = state.get("request_identifier", "")
        document_context = state.get("document_context", "")
        message_type_version = state.get("messageTypeVersion", "1.0")
        extraction_type = "image"

        # Convert page images to base64 or use URLs
        for idx, page_info in enumerate(page_images_data):
            try:
                if "image" in page_info and page_info["image"]:
                    buffered = io.BytesIO()
                    page_info["image"].save(buffered, format="PNG")
                    img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
                    page_images.append(f"data:image/png;base64,{img_base64}")
                elif "url" in page_info:
                    page_images.append(page_info["url"])
                else:
                    logger.warning(f"[node7_format_validate] Page {idx} has no image or URL", extra={
                        "page_index": idx
                    })
            except Exception as img_error:
                logger.error(f"[node7_format_validate] Failed to process page {idx} image: {img_error}", extra={
                    "page_index": idx
                })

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
        document_id = state.get("document_id", "")
        if grid_values_list:
            input_grid_list = state.get("gridlist", [])
            grid_name_map = {g.get('gridKey', ''): g.get('gridName', g.get('gridKey', '')) for g in input_grid_list}
            for grid_item in grid_values_list:
                gk = grid_item.get('gridKey', '')
                # Fix documentId at the grid level
                grid_item["documentId"] = document_id
                if gk in grid_name_map:
                    # Insert gridName right after gridKey
                    updated_item = {"gridKey": gk, "gridName": grid_name_map[gk]}
                    updated_item.update({k: v for k, v in grid_item.items() if k not in ("gridKey", "gridName")})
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
            "extractedData": extracted_fields,
        }
        if grid_values_list:
            final_response["gridValuesList"] = grid_values_list

        elapsed_ms = (time.time() - start_time) * 1000

        logger.info("[node7_format_validate] Final response", extra={
            "final_response": final_response,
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
        with pd.ExcelWriter(output_buffer, engine='xlsxwriter') as writer:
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
    search_lower = search_text.lower().strip()
    target_lower = target_text.lower().strip()
    
    if search_lower == target_lower:
        return True
    
    if fuzzy and search_lower in target_lower:
        return True

    
    return False
    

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