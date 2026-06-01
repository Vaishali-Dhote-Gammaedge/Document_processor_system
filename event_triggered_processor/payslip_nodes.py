"""
Payslip-specific node functions for the LangGraph document processing workflow.

These nodes handle the payslip processing pipeline:
1. prepare_payslip_node: Download and prepare PDF
2. redact_text_payslip_node: Extract text and detect PII
3. mask_images_payslip_node: Render pages and mask PII visually
4. extract_per_page_payslip_node: Extract data from masked images with LLM
5. format_payslip_output_node: Format and unmask final output
"""

import asyncio
import json
import time
import os, io, re
import traceback
import pandas as pd
from services.excel_exporter import extract_data
from typing import Dict, Any

from botocore.exceptions import ClientError
from models.input_schema import FieldDefinition
from services.gateway_redaction_service import GatewayRedactionService
from services.config import AzureConfig
from utils import S3Helper, DynamoDBHelper
from services.per_page_extractor import unredact_data, format_payslip_response
import pdfplumber
from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")

# Environment variables for config
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
PROMPTS_TABLE_NAME = os.environ['PROMPTS_TABLE_NAME']

# Initialize DynamoDB helper
dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)


async def prepare_payslip_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 1: Prepare payslip for processing (in-memory).
    Downloads PDF from S3 as bytes, prepares field list.
    """
    start_time = time.time()
    logger.info("[prepare_payslip_node] Preparing payslip document")
    
    try:
        logger.info("state:%s", state)
        # Download file from S3 as bytes
        s3_helper = S3Helper(region_name=AWS_REGION)
        file_bytes = s3_helper.download_file(state["s3_bucket"], state["s3_key"])
        
        filename = state["s3_key"].split('/')[-1]
        logger.info(f"Downloaded {len(file_bytes)} bytes for {filename}")
        
        # Prepare fields_needed (extract just field names from field_list)
        field_objects = [FieldDefinition(**field_dict) for field_dict in state["field_list"]]
        fields_needed = [field.fieldKey for field in field_objects]
        
        # Use gridlist from state (already populated in app.py from request.gridList)
        gridlist = state.get("gridlist", [])
        
        elapsed_ms = (time.time() - start_time) * 1000
        # logger.info(f"[prepare_payslip_node] Prepared payslip in {elapsed_ms:.2f}ms")
        logger.info("[prepare_payslip_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })
        
        result = {
            "pdf_bytes": file_bytes,
            "pdf_filename": filename,
            "fields_needed": fields_needed,
            "gridlist": gridlist,
            "document_type": "pdf_readable",
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "prepare_payslip": elapsed_ms
            }
        }
        
        # Log state after node execution
        logger.info("[prepare_payslip_node] NODE COMPLETE", extra={
            "node": "prepare_payslip",
            "status": result["status"],
            "pdf_filename": result["pdf_filename"],
            "pdf_size_bytes": len(file_bytes),
            "fields_count": len(fields_needed),
            "fields_needed": fields_needed,
            "gridlist_count": len(gridlist),
            "document_type": result["document_type"],
            "elapsed_ms": elapsed_ms,
            "node_timings": result["node_timings"]
        })
        
        state["pdf_bytes"] = file_bytes
        state["fields_needed"] = fields_needed
        state["gridlist"] = gridlist
        state["document_type"] = "pdf_readable"
        state["pdf_filename"] = filename
        return result
        
    except Exception as e:
        logger.error(f"[prepare_payslip_node] Error: {str(e)}")
        return {
            "error": f"Payslip preparation failed: {str(e)}",
            "status": "error"
        }



async def redact_text_payslip_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 2: Extract text from PDF and redact PII with Azure Gateway.
    Stores both redacted text and PII token positions for image masking.
    """
    start_time = time.time()
    logger.info("[redact_text_payslip_node] Starting text extraction and PII redaction")
    #extract first page text
    pdf_bytes = state["pdf_bytes"]
    try:
        markdown_output = ""
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            first_page = pdf.pages[0]
            # Extract text
            text = first_page.extract_text()
            if text:
                markdown_output += f"## Extracted Text\n\n{text}\n\n"
        logger.info("markdown text from 1st page of pdf", extra={"markdown_output": markdown_output})
    except Exception as e:
        logger.error(f"[redact_text_payslip_node] ERROR: {str(e)}", exc_info=True)
        return {
            "error": f"Text extraction for 1st page failed: {str(e)}",
            "status": "error"
        }        
    try:
        # Extract markdown text from all pages
        full_text = ""
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n"
                logger.info(f"Extracted text from page {page_num + 1}, length: {len(page_text) if page_text else 0} chars", extra={"markdown_text": page_text})
            logger.info(f"Total extracted text length from all pages: {len(full_text)} chars")


        import fitz
        
        
        pdf_filename = state.get("pdf_filename", "unknown.pdf")
        
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page_count = len(doc)
        
        # Extract full text with positions
        # full_text = ""
        text_positions = {}  # {text: [(page_num, bbox), ...]}
        total_text_blocks = 0
        
        for page_num in range(page_count):
            page = doc[page_num]
            text_dict = page.get_text("dict")
            page_text_length = 0
            page_blocks = 0
            
            # Collect text and positions
            for block in text_dict["blocks"]:
                if block.get("type") == 0:  # Text block
                    page_blocks += 1
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            text = span.get("text", "").strip()
                            bbox = span.get("bbox")  # (x0, y0, x1, y1)
                            
                            if text and bbox:
                                if text not in text_positions:
                                    text_positions[text] = []
                                text_positions[text].append((page_num, bbox))
                                # full_text += text + " "
                                page_text_length += len(text)
            
            total_text_blocks += page_blocks
            logger.info(f"  Page {page_num + 1}: {page_blocks} blocks, {page_text_length} chars")
        
        doc.close()
        
        # Redact PII with Azure Gateway
        logger.info("Starting PII redaction with Azure Gateway...")
        
        try:
            config = AzureConfig.from_env()
            logger.info("Loaded Azure config from environment")
        except (ValueError, KeyError):
            logger.info("Loading Azure config from Secrets Manager")
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)
        
        gateway_service = GatewayRedactionService(config=config)
        redaction_result = await gateway_service.redact_async(text=full_text, language=state["language_code"])
        markdown_output_redacted = await gateway_service.redact_async(text=markdown_output, language=state["language_code"])
        markdown_output = markdown_output_redacted.redacted_text
        logger.info("Completed PII redaction with Azure Gateway", extra={"redaction_result": redaction_result})
        logger.info("Redacted markdown text from 1st page of pdf", extra={"redacted_markdown_output": markdown_output})
        logger.info("PII redaction complete:")
        logger.info(f"  PII entities found: {len(redaction_result.tokens)}")
        
        # Log each PII token found
        for idx, token in enumerate(redaction_result.tokens, 1):
            logger.info(f"  PII {idx}: '{token.original_value}' → '{token.token_id}' (category: {token.category.value}, confidence: {token.confidence_score:.2f})")
        
        entity_map = {token.original_value: token.token_id for token in redaction_result.tokens}

        # Map redaction tokens to PDF positions
        logger.info("Mapping PII tokens to PDF positions...")
        pii_positions_with_tokens = []  # [(page_num, bbox, token_id, original_value), ...]
        token_mapping_stats = {"exact_match": 0, "partial_match": 0, "no_match": 0}
        
        for token in redaction_result.tokens:
            original_value = token.original_value.strip()
            found_positions = []
            
            # Try exact matching first
            if original_value in text_positions:
                found_positions = text_positions[original_value]
                token_mapping_stats["exact_match"] += 1
                logger.info(f"  Exact match for '{original_value}': {len(found_positions)} positions")
            else:
                # Try partial matching for multi-word PII
                for text, positions in text_positions.items():
                    if original_value in text or text in original_value:
                        found_positions.extend(positions)
                        token_mapping_stats["partial_match"] += 1
                        logger.info(f"  Partial match for '{original_value}' in '{text}': {len(positions)} positions")
                        break
            
            if found_positions:
                # Store with token information
                for page_num, bbox in found_positions:
                    pii_positions_with_tokens.append((page_num, bbox, token.token_id, token.original_value))
                # Log page numbers where this PII appears
                pages_found = set(page_num + 1 for page_num, bbox in found_positions)
                logger.info(f"    Found on pages: {sorted(pages_found)}")
            else:
                token_mapping_stats["no_match"] += 1
                logger.warning(f"  No position found for PII: '{original_value}'")
        
        logger.info(f"PII position mapping summary:")
        logger.info(f"  Exact matches: {token_mapping_stats['exact_match']}")
        logger.info(f"  Partial matches: {token_mapping_stats['partial_match']}")
        logger.info(f"  No matches: {token_mapping_stats['no_match']}")
        logger.info(f"  Total positions to mask: {len(pii_positions_with_tokens)}")
        
        # Group positions by page
        positions_by_page = {}
        for page_num, bbox, token_id, original_value in pii_positions_with_tokens:
            if page_num not in positions_by_page:
                positions_by_page[page_num] = []
            positions_by_page[page_num].append((bbox, token_id, original_value))
        
        for page_num in sorted(positions_by_page.keys()):
            logger.info(f"  Page {page_num + 1}: {len(positions_by_page[page_num])} PII regions to mask")
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        result = {
            "first_page_text": markdown_output if markdown_output else "",  
            "redacted_text": redaction_result.redacted_text,
            "redaction_result": redaction_result,
            "pii_positions_with_tokens": pii_positions_with_tokens,
            "status": "processing",
            "entity_map": entity_map,
            "node_timings": {
                **(state.get("node_timings") or {}),
                "redact_text_payslip": elapsed_ms
            }
        }
        
        logger.info("Results of redact text payslip node", extra={"result": result})

        # Log state after node execution
        logger.debug("[redact_text_payslip_node] NODE COMPLETE", extra={
            "node": "redact_text_payslip",
            "status": result["status"],
            "pdf_filename": pdf_filename,
            "page_count": page_count,
            "extracted_text_length": len(full_text),
            "redacted_text_length": len(redaction_result.redacted_text),
            "pii_tokens_found": len(redaction_result.tokens),
            "pii_positions_count": len(pii_positions_with_tokens),
            "pages_with_pii": len(positions_by_page),
            "mapping_stats": token_mapping_stats,
            "elapsed_ms": elapsed_ms,
            "node_timings": result["node_timings"]
        })
        
        state["redacted_text"] = redaction_result.redacted_text
        state["redaction_result"] = redaction_result
        state["pii_positions_with_tokens"] = pii_positions_with_tokens
        state["first_page_text"] = markdown_output if markdown_output else ""
        return result
        
    except Exception as e:
        logger.error(f"[redact_text_payslip_node] ERROR: {str(e)}", exc_info=True)
        return {
            "error": f"Text redaction failed: {str(e)}",
            "status": "error"
        }

async def mask_text_payslip_node(state: Dict[str, Any]) -> Dict[str, Any]:
    
    import fitz
    import io
    s = time.time()
    pdf_bytes = state["pdf_bytes"]
    entity_map = state["entity_map"]  # {old_text: new_text}

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_replacements = 0
    # entity_map = {"Mevrouw R.J. Bakker": "Person_1", "8.1 (0108-3108)": "PHONENUMBER_2"}
    for page_num in range(len(doc)):
        page = doc[page_num]
        words = page.get_text("words")
        if len(entity_map.items())>0:
            for old_text, new_text in entity_map.items():
                if len(old_text.strip()) > 3:
                    text_instances = page.search_for(old_text)
                    if not text_instances:
                        continue
                    for inst in text_instances:
                        font_size = 6.0
                        for word_tuple in words:
                            word_bbox = fitz.Rect(word_tuple[0], word_tuple[1], word_tuple[2], word_tuple[3])
                            if word_bbox.intersects(inst):
                                font_size = (word_tuple[3] - word_tuple[1]) * 0.5
                                break
                        actual_text_height = font_size * 0.5
                        bbox_height = inst.y1 - inst.y0
                        if bbox_height > actual_text_height * 1.3:
                            vertical_center = (inst.y0 + inst.y1) / 2
                            adjusted_y0 = vertical_center - (actual_text_height / 2)
                            adjusted_y1 = vertical_center + (actual_text_height / 2)
                            redact_rect = fitz.Rect(inst.x0, adjusted_y0, inst.x1, adjusted_y1)
                        else:
                            redact_rect = fitz.Rect(inst.x0, inst.y0, inst.x1, inst.y1)

                        # Redact the old text (cover with white)
                        page.add_redact_annot(redact_rect, fill=(1, 1, 1))
                        page.apply_redactions()

                        y_position = redact_rect.y1 + (font_size)*0.4
                        font_name = "hebo"
                        try:
                            page.insert_text(
                                (redact_rect.x0, y_position),
                                new_text,
                                fontsize=font_size,
                                fontname=font_name,
                                color=(0, 0, 0)
                            )
                            total_replacements += 1
                        except Exception as e:
                            try:
                                page.insert_text(
                                    (inst.x0, y_position),
                                    new_text,
                                    fontsize=font_size,
                                    fontname="helv",
                                    color=(0, 0, 0)
                                )
                                total_replacements += 1
                            except Exception as e2:
                                pass

    output_buffer = io.BytesIO()
    doc.save(output_buffer)
    doc.close()
    e = time.time()
    print(f"Total replacements made: {total_replacements}")
    print(f"Time taken: {e - s:.2f} seconds")

    # Upload to S3
    s3_helper = S3Helper(region_name=AWS_REGION)
    bucket_name = state["s3_bucket"]
    job_id = state["job_id"]
    pdf_filename = state["pdf_filename"]
    key = f"outputs/{job_id}/redacted_{pdf_filename}"
    s3_helper.upload_file(
        bucket=bucket_name,
        key=key,
        data=output_buffer.getvalue(),
        content_type="application/pdf"
    )
    logger.info("pdf with masked text uploaded to s3", extra={"s3_bucket": bucket_name, "s3_key": key})
    state["redacted_pdf_filepath"] = key
    elapsed_ms = (time.time() - s) * 1000

    logger.info("state of redact text node", extra={"state": state})
    logger.info("[mask_images_payslip_node] Node completed", extra={
        "node_execution_time_ms": elapsed_ms,
        "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
    })
    return state

async def mask_images_payslip_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 3: Render PDF pages as images and mask PII locations visually.
    Uses PIL to draw white rectangles and overlay redacted text.
    """
    start_time = time.time()
    logger.info("[mask_images_payslip_node] Starting page rendering and PII masking")
    logger.info("state of mask images node", extra={"state": state})
    try:
        import fitz
        from PIL import Image, ImageDraw, ImageFont
        import io
        s3_helper = S3Helper(region_name=AWS_REGION)
        logger.info("Downloading redacted PDF for image masking from S3", extra={"s3_bucket": state["s3_bucket"], "s3_key": state["redacted_pdf_filepath"]})
        pdf_bytes = s3_helper.download_file(state["s3_bucket"], state["redacted_pdf_filepath"])
        # pdf_bytes = state["pdf_bytes"]
        pii_positions = state.get("pii_positions_with_tokens", [])
        pdf_filename = state.get("pdf_filename", "unknown.pdf")
        
        logger.info(f"📄 Masking PII in: {pdf_filename}")
        logger.info(f"📍 Total PII positions to mask: {len(pii_positions)}")
        
        # Group by page for logging
        positions_by_page = {}
        for page_num, bbox, token_id, original_value in pii_positions:
            if page_num not in positions_by_page:
                positions_by_page[page_num] = []
            positions_by_page[page_num].append((bbox, token_id, original_value))
        
        for page_num in sorted(positions_by_page.keys()):
            logger.info(f"  Page {page_num + 1}: {len(positions_by_page[page_num])} regions to mask")
        
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        masked_page_images = []
        total_masked = 0
        
        # Try to load a font for text renderin        
        for page_num in range(len(doc)):
            page = doc[page_num]
            page_start = time.time()
            
            # Render page as image (300 DPI for quality)
            pix = page.get_pixmap(dpi=300)
            
            logger.info(f"🖼️ Page {page_num + 1}: Rendered at 300 DPI ({pix.width}x{pix.height})")
            
            # Convert to PIL Image for masking
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            draw = ImageDraw.Draw(img)
            
            # Convert back to bytes
            img_bytes_io = io.BytesIO()
            img.save(img_bytes_io, format='PNG')
            masked_img_bytes = img_bytes_io.getvalue()
            
            s3_helper = S3Helper(region_name=AWS_REGION)
            bucket_name = state["s3_bucket"]
            key = f"outputs/{state['job_id']}/masked_page_{page_num + 1}.png"
            s3_helper.upload_file(
                bucket=bucket_name,
                key=key,
                data=masked_img_bytes,
                content_type="image/png"
            )

            masked_page_images.append({
                'data': masked_img_bytes,
                'page': page_num + 1,
                'format': 'png',
                'size': len(masked_img_bytes)
            })
            
            page_elapsed = (time.time() - page_start) * 1000
        doc.close()
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        logger.info(f"✅ Image masking complete:")
        logger.info(f"  Pages processed: {len(masked_page_images)}")
        logger.info(f"  Total PII regions masked: {total_masked}")
        logger.info(f"  Total processing time: {elapsed_ms:.2f}ms")
        logger.info(f"  Average per page: {elapsed_ms / len(masked_page_images):.1f}ms")
        
        result = {
            "masked_page_images": masked_page_images,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "mask_images_payslip": elapsed_ms
            }
        }
        
        # Log state after node execution
        logger.info("[mask_images_payslip_node] ✅ NODE COMPLETE", extra={
            "node": "mask_images_payslip",
            "status": result["status"],
            "pdf_filename": pdf_filename,
            "pages_processed": len(masked_page_images),
            "total_pii_masked": total_masked,
            "pii_positions_input": len(pii_positions),
            "pages_with_pii": len(positions_by_page),
            "masked_pages_info": [{"page": img["page"], "format": img["format"], "size": img["size"]} for img in masked_page_images],
            "elapsed_ms": elapsed_ms,
            "node_timings": result["node_timings"]
        })
        
        state["masked_page_images"] = masked_page_images
        return result
        
    except Exception as e:
        logger.error(f"[mask_images_payslip_node] ❌ ERROR: {str(e)}", exc_info=True)
        return {
            "error": f"Image masking failed: {str(e)}",
            "status": "error"
        }

        


async def extract_per_page_payslip_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 4: Extract data from masked page images using LLM.
    Sends all masked pages to Azure OpenAI in PARALLEL for faster processing.
    """
    start_time = time.time()
    logger.info("[extract_per_page_payslip_node] Starting parallel per-page extraction")
    
    try:
        from prompts.prompt_builder import build_extraction_prompt
        from services.image_processing import extract_data_with_llm_async
        
        masked_page_images = state["masked_page_images"]
        fields_to_extract = state["fields_needed"]
        grid_list = state["gridlist"]
        
        logger.info(f"Extracting {len(fields_to_extract)} fields from {len(masked_page_images)} pages IN PARALLEL")
        
        # ====== FETCH PAYSLIP PROMPT FROM DYNAMODB ======
        logger.info("[extract_per_page_payslip_node] Fetching PAYSLIP_PROMPT from DynamoDB")
        
        try:
            prompt_item = dynamodb_helper.get_item(
                table_name=PROMPTS_TABLE_NAME,
                key={"prompt_id": "PAYSLIP_PROMPT"}
            )
            
            if not prompt_item:
                error_msg = "Prompt 'PAYSLIP_PROMPT' not found in DynamoDB"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            base_prompt_template = prompt_item.get("PROMPT", None)
            
            if not base_prompt_template:
                error_msg = f"'PROMPT' field missing for 'PAYSLIP_PROMPT'. Keys: {list(prompt_item.keys())}"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            logger.info(
                "Loaded PAYSLIP_PROMPT successfully",
                extra={"prompt_id": "PAYSLIP_PROMPT", "prompt_length": len(base_prompt_template)}
            )
        
        except ValueError:
            raise
        except Exception as e:
            error_msg = f"Unexpected DynamoDB error for prompt 'PAYSLIP_PROMPT': {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise RuntimeError(error_msg) from e
        
        async def process_single_page(page_info):
            """Process a single page asynchronously"""
            page_num = page_info['page']
            logger.info(f"[Page {page_num}] Starting extraction")
            logger.info(f"[Page {page_num}] grid_list: {grid_list}")
            logger.info(f"[Page {page_num}] fields_to_extract: {fields_to_extract}")
            
            # Build extraction prompt using fetched template
            try:
                page_prompt = build_extraction_prompt(
                    base_template=base_prompt_template,
                    fields_to_extract=fields_to_extract,
                    grid_list=grid_list,
                    content=f"Analyzing page {page_num} of payslip document"
                )
            except Exception as prompt_error:
                logger.warning(f"[Page {page_num}] Prompt builder failed: {prompt_error}, using simple prompt")
                page_prompt = f"Extract these fields from the payslip image: {', '.join(fields_to_extract)}"
            
            # Send to LLM for extraction (async)
            llm_result = await extract_data_with_llm_async(page_info['data'], page_prompt)
            
            # Parse result
            parsed_result = {}
            if isinstance(llm_result, str):
                try:
                    parsed_result = json.loads(llm_result)
                except json.JSONDecodeError:
                    parsed_result = {"raw_text": llm_result}
            else:
                parsed_result = llm_result
            
            logger.info(f"[Page {page_num}] Extraction complete")
            logger.info(f"[Page {page_num}] parsed_result: {parsed_result}")
            
            chunk = {
                "file": state["pdf_filename"],
                "page": page_num,
                "llm_result": parsed_result,
                "llm_processing_successful": bool(parsed_result)
            }
            
            logger.info(f"[Page {page_num}] processed: {'success' if chunk['llm_processing_successful'] else 'failed'}")
            return chunk
        
        # Process all pages in parallel using asyncio.gather
        logger.info(f"Starting parallel extraction of {len(masked_page_images)} pages...")
        all_chunks = await asyncio.gather(*[
            process_single_page(page_info) 
            for page_info in masked_page_images
        ])
        
        extraction_result = {
            "all_chunks": all_chunks,
            "entity_maps": {}  # Will use redaction_result for unmasking
        }
        
        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"[extract_per_page_payslip_node] ✅ PARALLEL extraction completed: {len(all_chunks)} pages in {elapsed_ms:.2f}ms")
        logger.info("extraction_result:%s", extraction_result)

        result = {
            "extraction_result": extraction_result,
            "status": "processing",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "extract_per_page_payslip": elapsed_ms
            }
        }
        
        logger.info(f"Reached here2")

        # Log state after node execution
        successful_chunks = sum(1 for chunk in all_chunks if chunk.get('llm_processing_successful', False))
        logger.info("[extract_per_page_payslip_node] NODE COMPLETE", extra={
            "node": "extract_per_page_payslip",
            "status": result["status"],
            "total_chunks": len(all_chunks),
            "successful_chunks": successful_chunks,
            "failed_chunks": len(all_chunks) - successful_chunks,
            "pages_processed": [chunk["page"] for chunk in all_chunks],
            "fields_extracted_count": len(fields_to_extract),
            "elapsed_ms": elapsed_ms,
            "node_timings": result["node_timings"]
        })
        
        state["extraction_result"] = extraction_result
        return result
        
    except Exception as e:
        logger.error(f"[extract_per_page_payslip_node] Error: {str(e)}")
        return {
            "error": f"Per-page extraction failed: {str(e)}",
            "status": "error"
        }


async def format_payslip_output_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 5: Format payslip output to match ExtractionResponse format.
    Unmasks redacted values and formats as standard output.
    """
    start_time = time.time()
    logger.info("[format_payslip_output_node] Formatting payslip output")
    
    try:
        from models.output_schema import ExtractionResponse
        logger.info("state:%s", state)
        state["pdf_bytes"] = ""  # Clear PDF bytes to save memory
        extraction_result = state.get("extraction_result", {})
        redaction_result = state.get("redaction_result")
        
        # Build entity map for unmasking
        entity_maps = {}
        if redaction_result:
            for token in redaction_result.tokens:
                entity_maps[token.token_id] = token.original_value
        
        logger.info(f"Entity maps for unmasking: {entity_maps}")
        # Apply unredaction if needed
        if entity_maps:
            logger.info(f"Applying unredaction to {len(entity_maps)} entities")
            for chunk in extraction_result.get('all_chunks', []):
                logger.info("chunk before unredaction:%s", chunk)
                if chunk.get('llm_processing_successful', False):
                    logger.info("Reached here 4")
                    if chunk.get('llm_result'):
                        logger.info("Reached here 5")
                        chunk['llm_result'] = unredact_data(chunk['llm_result'], entity_maps)
        logger.info("Reached here 3")
        # Use format_payslip_response to create proper structure
        payslip_response = format_payslip_response(
            bu=state.get("bu",""),
            version=state.get("version",""),
            extraction_result=extraction_result,
            # request_identifier=state.get("request_identifier", ""),
            # message_type_version="1.0",
            field_list=state.get("fields_needed", []),
            grid_list=state.get("gridlist", [])
        )
        logger.info("payslip_response:%s", payslip_response)
        
        # Return the array of page responses directly - NO aggregation
        # Each page should have its own messageTypeVersion, requestIdentifier, fieldValuesList, gridValuesList
        final_response = payslip_response
        
        elapsed_ms = (time.time() - start_time) * 1000
        total_time = sum(state.get("node_timings", {}).values()) + elapsed_ms
        
        logger.info(f"[format_payslip_output_node] Formatted in {elapsed_ms:.2f}ms (total: {total_time:.2f}ms)")
        
        result = {
            "final_response": final_response,
            "status": "success",
            "processing_time_ms": total_time,
            "node_timings": {
                **(state.get("node_timings") or {}),
                "format_payslip_output": elapsed_ms
            }
        }
        logger.info("model dump result:%s", result)
        # Log final state after node execution
        logger.info("[format_payslip_output_node] NODE COMPLETE", extra={
            "node": "format_payslip_output",
            "status": result["status"],
            "entities_unmasked": len(entity_maps),
            "chunks_processed": len(extraction_result.get('all_chunks', [])),
            "request_identifier": state.get("request_identifier", ""),
            "elapsed_ms": elapsed_ms,
            "total_processing_time_ms": total_time,
            "node_timings": result["node_timings"]
        })
        
        return result
        
    except Exception as e:
        logger.error(f"[format_payslip_output_node] Error: {str(e)}")
        return {
            "error": f"Payslip output formatting failed: {str(e)}",
            "status": "error"
        }

async def export_to_excel_node(state: dict) -> dict:
    """
    Node: Export extracted dataframes to Excel and upload to S3.
    Appends new document data as new rows in the same sheet in S3.
    Uses xlsxwriter for writing.
    """
    start_time = time.time()
    logger.info("[export_to_excel_node] Starting formatting and export to Excel")
    try:
        final_response = state["final_response"]
        dfs = extract_data(final_response)
        combined_df = pd.concat(dfs, ignore_index=True)

        s3_helper = S3Helper(region_name=AWS_REGION)
        bucket_name = state["s3_bucket"]
        key = f"outputs/{state['job_id']}/final_output.xlsx"
        sheet_name = state['pdf_filename'].replace('.pdf', '')
        sheet_name = sheet_name[:31]  # Excel sheet name max length is 31 chars
        sheet_name = re.sub(r'[\\/*?:[\]]', '_', sheet_name)  # Replace invalid chars
        # Try to download the existing Excel file from S3
        try:
            existing_file_bytes = s3_helper.download_file(bucket=bucket_name, key=key)
            existing_buffer = io.BytesIO(existing_file_bytes)
            existing_df = pd.read_excel(existing_buffer, sheet_name=sheet_name, engine="openpyxl")
            updated_df = pd.concat([existing_df, combined_df], ignore_index=True)
            logger.info("[export_to_excel_node] Appended new data to existing Excel file")
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                updated_df = combined_df
                logger.info("[export_to_excel_node] No existing Excel file found, creating new one")
            else:
                raise

        # Write updated DataFrame to Excel in memory using xlsxwriter
        output_buffer = io.BytesIO()
        with pd.ExcelWriter(output_buffer, engine='xlsxwriter') as writer:
            updated_df.to_excel(writer, index=False, sheet_name=sheet_name)
        output_buffer.seek(0)
        excel_bytes = output_buffer.read()

        # Upload to S3 (overwrite or create)
        s3_helper.upload_file(
            bucket=bucket_name,
            key=key,
            data=excel_bytes,
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"[export_to_excel_node] Exported and uploaded Excel in {elapsed_ms:.2f}ms")
        logger.info("[export_to_excel_node] Node completed", extra={
            "node_execution_time_ms": elapsed_ms,
            "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
        })

        return {
            "excel_s3_key": key,
            "status": "success",
            "node_timings": {
                **(state.get("node_timings") or {}),
                "export_to_excel": elapsed_ms
            }
        }

    except Exception as e:
        traceback.print_exc()
        logger.error(f"[export_to_excel_node] Error: {str(e)}", exc_info=True)
        return {
            "error": f"Export to Excel failed: {str(e)}",
            "status": "error"
        }
