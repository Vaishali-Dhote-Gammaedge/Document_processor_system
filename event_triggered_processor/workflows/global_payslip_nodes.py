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
import os, re
import io
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import traceback
from models.input_schema import FieldDefinition
from services.gateway_redaction_service import GatewayRedactionService
from services.llm_service import *
from services.config import AzureConfig
from utils import S3Helper, DynamoDBHelper
from services.per_page_extractor import unredact_data, format_payslip_response
from services.excel_exporter import extract_data
from langchain_core.output_parsers import  PydanticOutputParser
from pydantic import create_model
import pdfplumber
import fitz  # PyMuPDF
from aws_lambda_powertools import Logger
from services.image_processing import extract_data_with_llm_async, extract_data_with_llm_async_list, draw_table_lines_on_page, extract_data_with_llm_async_bedrock, extract_data_with_llm_async_list_bedrock
from prompts.system_prompts import Payslip_System_Prompt, Default_System_Prompt, Doc_Seperator_System_Prompt
# from pdf2docx import Converter
# from docx import Document
# from docx2pdf import convert

logger = Logger(service="event-processor-v3-langgraph")

# Environment variables for config
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
SECRETS_NAME = os.environ.get('SECRETS_NAME', 'olympus/staging')
PROMPTS_TABLE_NAME = os.environ['PROMPTS_TABLE_NAME']

# Initialize DynamoDB helper
dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)


# ---------------------------------------------------------------------------
# LLM result cleanup helper
# ---------------------------------------------------------------------------

def _clean_llm_result(llm_result):
    """
    Clean LLM result that may be wrapped in a {'raw_text': '...'} dict.
    - Unwraps raw_text wrapper if present
    - Parses inner JSON string if needed
    - Ensures final result is always a list
    """
    # Unwrap raw_text wrapper if present
    if isinstance(llm_result, dict) and set(llm_result.keys()) == {"raw_text"}:
        raw = llm_result["raw_text"]
        if isinstance(raw, str):
            raw = raw.strip()
            # Remove wrapping {'raw_text': '...'} if the LLM returned it as a string
            raw_text_prefix = re.compile(r"^\{['\"]raw_text['\"]\s*:\s*['\"]" , re.IGNORECASE)
            if raw_text_prefix.match(raw):
                raw = re.sub(r"^\{['\"]raw_text['\"]\s*:\s*['\"]" , "", raw)
                raw = re.sub(r"['\"]\s*\}$", "", raw).strip()
            try:
                llm_result = json.loads(raw)
            except json.JSONDecodeError:
                json_match = re.search(r"(\[.*\]|\{.*\})", raw, re.DOTALL)
                if json_match:
                    try:
                        llm_result = json.loads(json_match.group(1))
                    except json.JSONDecodeError:
                        llm_result = raw
                else:
                    llm_result = raw

    # Ensure result is always a list
    if isinstance(llm_result, dict):
        llm_result = [llm_result]
    elif not isinstance(llm_result, list):
        llm_result = [llm_result] if llm_result else []

    return llm_result


# ---------------------------------------------------------------------------
# PyMuPDF helpers for word-level bounding-box employee segmentation
# ---------------------------------------------------------------------------

def _normalize(text: str) -> str:
    """Lower-case, collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _extract_words(page) -> List[Tuple[float, float, float, float, str]]:
    """Non-empty words as (x0, y0, x1, y1, text) tuples."""
    return [
        (x0, y0, x1, y1, t)
        for x0, y0, x1, y1, t, *_ in page.get_text("words")
        if t.strip()
    ]


def _group_into_lines(
    words: List[Tuple],
    y_tolerance: float = 4.0,
) -> List[List[Tuple]]:
    """
    Cluster words into visual rows using the vertical centre of each word.
    Returns a list of lines; each line is a list of words sorted left-to-right.
    """
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: List[List[Tuple]] = []
    current_line = [words_sorted[0]]
    for word in words_sorted[1:]:
        cy_prev = (current_line[-1][1] + current_line[-1][3]) / 2
        cy_curr = (word[1] + word[3]) / 2
        if abs(cy_curr - cy_prev) <= y_tolerance:
            current_line.append(word)
        else:
            lines.append(sorted(current_line, key=lambda w: w[0]))
            current_line = [word]
    lines.append(sorted(current_line, key=lambda w: w[0]))
    return lines


def find_anchor_value(
    page,
    anchor_label: str,
    value_regex: str = r"[A-Za-z0-9][A-Za-z0-9\-_/.]*",
    search_below_pts: float = 80.0,
    y_tolerance: float = 4.0,
) -> Optional[str]:
    """
    Return the value associated with *anchor_label* on this page, or None.

    Strategy A – LEFT-RIGHT layout: value sits to the RIGHT of the anchor on the same line.
    Strategy B – TOP-DOWN layout:   value sits BELOW the anchor within its horizontal span.
    """
    words = _extract_words(page)
    if not words:
        return None

    anchor_tokens = _normalize(anchor_label).split()
    n = len(anchor_tokens)
    value_re = re.compile(value_regex)
    lines = _group_into_lines(words, y_tolerance)

    for line_idx, line in enumerate(lines):
        norm_line = [_normalize(w[4]) for w in line]
        for i in range(len(norm_line) - n + 1):
            if norm_line[i : i + n] != anchor_tokens:
                continue

            label_words = line[i : i + n]
            lx0 = min(w[0] for w in label_words)
            lx1 = max(w[2] for w in label_words)
            ly0 = min(w[1] for w in label_words)  # noqa: F841
            ly1 = max(w[3] for w in label_words)
            anchor_cx = (lx0 + lx1) / 2
            h_margin = max((lx1 - lx0) * 0.6, 20.0)
            words_after = line[i + n:]

            first_right = next(
                (w for w in words_after if value_re.fullmatch(w[4].strip())), None
            )

            if first_right and any(c.isdigit() for c in first_right[4]):
                # LEFT-RIGHT layout: value is on the same line
                return first_right[4].strip()

            # Pass 1 – immediately next visual line, same x-column (tight match)
            if line_idx + 1 < len(lines):
                next_line = lines[line_idx + 1]
                tight_below = [
                    w for w in next_line
                    if w[1] >= ly1 - 2.0
                    and abs((w[0] + w[2]) / 2 - anchor_cx) <= h_margin
                    and value_re.fullmatch(w[4].strip())
                ]
                if tight_below:
                    tight_below.sort(key=lambda w: abs((w[0] + w[2]) / 2 - anchor_cx))
                    return tight_below[0][4].strip()

            # Pass 2 – extended search up to search_below_pts below the anchor
            below_by_line: Dict[int, List[Tuple]] = {}
            for next_idx in range(line_idx + 1, len(lines)):
                for w in lines[next_idx]:
                    if w[1] < ly1:
                        continue
                    if w[1] > ly1 + search_below_pts:
                        break
                    w_cx = (w[0] + w[2]) / 2
                    if abs(w_cx - anchor_cx) <= h_margin and value_re.fullmatch(w[4].strip()):
                        below_by_line.setdefault(next_idx, []).append(w)
                if below_by_line:
                    break

            if below_by_line:
                first_idx = min(below_by_line)
                candidates = below_by_line[first_idx]
                candidates.sort(key=lambda w: abs((w[0] + w[2]) / 2 - anchor_cx))
                return candidates[0][4].strip()

            # Pass 3 – last resort: accept any right-side token
            if first_right:
                return first_right[4].strip()

    return None


def segment_pdf_by_employee(
    anchor_label: str,
    pdf_path: Optional[str] = None,
    pdf_bytes: Optional[bytes] = None,
    value_regex: str = r"[A-Za-z0-9][A-Za-z0-9\-_/.]*",
    search_below_pts: float = 80.0,
    verbose: bool = False,
) -> List[Dict]:
    """
    Segment a multi-employee payslip PDF into per-employee page ranges using
    PyMuPDF word-level bounding boxes.  Accepts either a file path or raw bytes.

    Continuation pages that do not repeat the header inherit the last seen
    employee ID (fill-forward).  Returns a list of dicts:
        {employee_id, start_page (1-indexed), end_page (1-indexed), page_count}
    """
    if pdf_bytes is not None:
        doc = fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
    elif pdf_path is not None:
        doc = fitz.open(pdf_path)
    else:
        raise ValueError("Either pdf_path or pdf_bytes must be provided")

    n_pages = len(doc)

    # Step 1: raw per-page detection
    raw_ids: List[Optional[str]] = []
    for i in range(n_pages):
        emp_id = find_anchor_value(doc[i], anchor_label, value_regex, search_below_pts)
        raw_ids.append(emp_id)
        if verbose:
            status = emp_id if emp_id else "— (not found, will inherit)"
            logger.info(f"  Page {i + 1:>4}: {anchor_label} = {status}")

    doc.close()

    # Step 2: fill-forward — continuation pages inherit last known ID
    filled_ids: List[Optional[str]] = []
    last_known: Optional[str] = None
    for emp_id in raw_ids:
        if emp_id is not None:
            last_known = emp_id
        filled_ids.append(last_known)

    # Fill backward for leading pages with no anchor
    if filled_ids and filled_ids[0] is None:
        first_known = next((v for v in filled_ids if v is not None), None)
        if first_known:
            for idx in range(len(filled_ids)):
                if filled_ids[idx] is None:
                    filled_ids[idx] = first_known
                else:
                    break

    # Step 3: emit segments on ID change
    segments: List[Dict] = []
    current_emp: Optional[str] = None
    start_idx: int = 0

    for i, emp_id in enumerate(filled_ids):
        if emp_id is None:
            continue
        if current_emp is None:
            current_emp = emp_id
            start_idx = i
        elif emp_id != current_emp:
            segments.append({
                "employee_id": current_emp,
                "start_page":  start_idx + 1,
                "end_page":    i,
                "page_count":  i - start_idx,
            })
            current_emp = emp_id
            start_idx = i

    if current_emp is not None:
        segments.append({
            "employee_id": current_emp,
            "start_page":  start_idx + 1,
            "end_page":    n_pages,
            "page_count":  n_pages - start_idx,
        })

    return segments


# ---------------------------------------------------------------------------
# Numeric-comma substitution helpers
# ---------------------------------------------------------------------------
# Problem: LLMs reading payslip images confuse the decimal comma used in
# European numbers (e.g. 8.348,77) with a period, producing wrong values.
# Fix: Before rendering, replace "," inside numbers with "*".
#      After extraction, restore "*" → ",".
# ---------------------------------------------------------------------------

_NUM_COMMA_RE = re.compile(r'(?<=\d),(?=\d)')
_NUM_STAR_RE  = re.compile(r'(?<=\d)\*(?=\d)')


def _replace_numeric_commas_in_doc(doc) -> int:
    """
    Scan every page of *doc* for commas sitting between two digit characters
    and replace ONLY that comma glyph with "*".

    Works at the character level (rawdict).  Characters are flattened across
    ALL spans within each visual line before the digit-comma-digit check is
    performed.  This catches commas that sit at a span boundary (e.g. one
    span ends with "11412" and the next begins with ",04"), which was the
    root cause of some commas being missed when checking within a single span.

    Returns the total number of replacements made.
    """
    total = 0
    for page in doc:
        comma_targets = []  # [(fitz.Rect, font_name, font_size), ...]

        try:
            raw = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        except Exception:
            continue

        for block in raw.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                # Flatten chars from ALL spans in this visual line so that
                # cross-span boundaries are checked correctly
                flat: List[Dict] = []
                for span in line.get("spans", []):
                    fn = span.get("font", "helv")
                    fs = span.get("size", 10.0)
                    for ch in span.get("chars", []):
                        if ch.get("c") is not None:
                            flat.append({
                                "c":    ch["c"],
                                "bbox": ch["bbox"],
                                "font": fn,
                                "size": fs,
                            })

                for idx, ch in enumerate(flat):
                    if ch["c"] != ",":
                        continue
                    prev_c = flat[idx - 1]["c"] if idx > 0 else ""
                    next_c = flat[idx + 1]["c"] if idx < len(flat) - 1 else ""
                    if prev_c.isdigit() and next_c.isdigit():
                        comma_targets.append((
                            fitz.Rect(ch["bbox"]),
                            ch["font"],
                            ch["size"],
                        ))

        if not comma_targets:
            continue

        # Remove the comma glyph (no fill — transparent) and insert "*" in its place
        for bbox, font_name, font_size in comma_targets:
            page.add_redact_annot(bbox, fill=None)   # erase glyph, no coloured rect
            page.apply_redactions()

            y_pos = bbox.y1 - font_size * 0.15
            try:
                page.insert_text((bbox.x0, y_pos), "*",
                                 fontsize=font_size, fontname=font_name, color=(0, 0, 0))
                total += 1
            except Exception:
                try:
                    page.insert_text((bbox.x0, y_pos), "*",
                                     fontsize=font_size, fontname="helv", color=(0, 0, 0))
                    total += 1
                except Exception:
                    pass

    return total


def _restore_numeric_commas(data):
    """
    Recursively walk *data* (dict / list / str) and replace every
    digit-star-digit pattern back to digit-comma-digit.
    """
    if isinstance(data, str):
        return _NUM_STAR_RE.sub(',', data)
    if isinstance(data, dict):
        return {k: _restore_numeric_commas(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_restore_numeric_commas(item) for item in data]
    return data


# async def export_to_excel_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
#     """
#     Node 5: Format extracted data and export to Excel.
#     Unmasks PII tokens back to original values.
#     """
    # start_time = time.time()
    # logger.info("[export_to_excel_node] Starting formatting and export to Excel")
    
    # try:
    #     final_response = state["final_response"]
    #     # dataframes containing extracted data
    #     dfs = extract_data(final_response)
    #     combined_df = pd.concat(dfs, ignore_index=True)  # Combine all into one DataFrame

    #     output_buffer = io.BytesIO()
    #     with pd.ExcelWriter(output_buffer, engine='xlsxwriter') as writer:
    #         combined_df.to_excel(writer, index=False, sheet_name=state['pdf_filename'])
    #     output_buffer.seek(0)
    #     excel_bytes = output_buffer.read()

    #     # Upload to S3
    #     s3_helper = S3Helper(region_name=AWS_REGION)
    #     bucket_name = state["s3_bucket"]
    #     key = f"outputs/{state['job_id']}/{state['pdf_filename']}_extracted_data.xlsx"
    #     s3_helper.upload_file(bucket=bucket_name, key=key, data=excel_bytes, content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    #     elapsed_ms = (time.time() - start_time) * 1000
    #     logger.info(f"[export_to_excel_node] Exported and uploaded Excel in {elapsed_ms:.2f}ms")

    #     return {
    #         "excel_s3_key": key,
    #         "status": "success",
    #         "node_timings": {
    #             **(state.get("node_timings") or {}),
    #             "export_to_excel": elapsed_ms
    #         }
    #     }

    # except Exception as e:
    #     traceback.print_exc()
    #     logger.error(f"[export_to_excel_node] Error: {str(e)}", exc_info=True)
    #     return {
    #         "error": f"Export to Excel failed: {str(e)}",
    #         "status": "error"
    #     }

from botocore.exceptions import ClientError

async def export_to_excel_node_global(state: dict) -> dict:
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
        logger.info("[export_to_excel_node] S3 Download Parameters", extra={
        "bucket_name": bucket_name,
        "key": key,
        "job_id": state['job_id'],
        "s3_url": f"s3://{bucket_name}/{key}"
            })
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

async def process_employee(filename,employee_name, start_page, end_page, image_data_list, prompt, job_id=None, purpose=None):
    # Collect image paths for the employee's page range
    image_paths = []
    for page_num in range(start_page, end_page + 1):
        image_paths.append(image_data_list[page_num - 1]['data'])  # page_num is 1-based index
    # Call LLM with these images only dont send all
    logger.info("here is the prompt being sent to llm", extra={"prompt": prompt})
    llm_result = await extract_data_with_llm_async_list_bedrock(
        image_paths,
        prompt=prompt,
        type_hint="image",
        logger=logger,
        job_id=job_id,
        purpose=purpose,
    )
    # result = await call_llm(employee_name, image_paths)
                    # Parse result
    parsed_result = {}
    logger.info("raw llm result for employee ", extra={"employee_name": employee_name, "llm_result": llm_result})
    def fix_leading_zeros(text: str) -> str:
        # Fix 1: Unquoted leading-zero integers e.g. 0387 → "0387"
        text = re.sub(
            r'(?<=[:\[,])\s*0\d+(?=\s*[,\}\]])',
            lambda m: f' "{m.group().strip()}"',
            text
        )
        # Fix 2: Unquoted European decimals e.g. 767,22 → "767,22"
        text = re.sub(
            r'(?<=[:\[,])\s*(\d+),(\d+)(?=\s*[,\}\]])',
            lambda m: f' "{m.group(1).strip()},{m.group(2)}"',
            text
        )
        return text
    llm_result = llm_result.strip()
    llm_result = fix_leading_zeros(llm_result)
    if isinstance(llm_result, str):
        try:

            parsed_result = json.loads(llm_result)
        except json.JSONDecodeError:
            parsed_result = {"raw_text": llm_result}
    else:
        parsed_result = llm_result

    # Clean raw_text wrapper and ensure result is a list before creating chunk
    parsed_result = _clean_llm_result(parsed_result)
    logger.info("cleaned llm result for employee ", extra={"employee_name": employee_name, "parsed_result": parsed_result})
    chunk = {
        "file": filename,
        "page": start_page,
        "llm_result": parsed_result,
        "llm_processing_successful": bool(llm_result)
    }
    

    logger.info(f"page number : {start_page} to {end_page} chunk", extra={"chunk": chunk})
    return chunk

async def prepare_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 1: Prepare payslip for processing (in-memory).
    Downloads PDF from S3 as bytes, prepares field list.
    """
    start_time = time.time()
    bu = state.get("bu", "unknown")
    version = state.get("version", "unknown")
    logger.info(f"[prepare_payslip_node] Starting for BU: {bu}, Version: {version}")
    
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
        logger.info(f"[prepare_payslip_node] Prepared payslip in {elapsed_ms:.2f}ms")
        
        result = {
            "pdf_bytes": file_bytes,
            "pdf_filename": filename,
            "fields_needed": fields_needed,
            "gridlist": gridlist,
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
            "elapsed_ms": elapsed_ms,
            "node_timings": result["node_timings"]
        })
        
        state["pdf_bytes"] = file_bytes
        state["fields_needed"] = fields_needed
        state["gridlist"] = gridlist
        state["pdf_filename"] = filename

        logger.info("prepare payslip node results", extra = {"state" : state, "result":  result})
        return result
    
    except Exception as e:
        logger.error(f"[prepare_payslip_node] Error: {str(e)}")
        return {
            "error": f"Payslip preparation failed: {str(e)}",
            "status": "error"
        }


async def redact_text_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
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
        full_text = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text()
                if page_text:
                    full_text.append(page_text + "\n")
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
        # Replace spaces between two consecutive numbers with a bullet (•)
        def replace_space_between_numbers(text):
            # This regex finds a digit, a space, then another digit
            return re.sub(r'(?<=\d) (?=\d)', '   •   ', text)
        temp_text = []
        for page_text in full_text:
            temp_text.append(replace_space_between_numbers(page_text))

        redaction_result = await gateway_service.redact_async_page_level(text=temp_text, language=state["language_code"], min_confidence=0.6)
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
        

        # Log per page text and redaction info in S3 word document
        try:
            from docx import Document
            doc = Document()
            doc.add_heading(f"Payslip Text Extraction & Redaction Report: {pdf_filename}", level=1)
            doc.add_paragraph(f"Total pages: {page_count}")
            doc.add_paragraph(f"Total PII tokens found: {len(redaction_result.tokens)}")
            doc.add_paragraph(f"Total PII positions mapped: {len(pii_positions_with_tokens)}")
            doc.add_paragraph("")

            # Add extracted text per page
            doc.add_heading("Extracted Text Per Page", level=2)
            with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    doc.add_heading(f"Page {page_num + 1}", level=3)
                    doc.add_paragraph(page_text if page_text else "[No text found]")

            # Add PII redaction info
            doc.add_heading("PII Redaction Info", level=2)
            for idx, token in enumerate(redaction_result.tokens, 1):
                doc.add_paragraph(
                    f"{idx}. '{token.original_value}' → '{token.token_id}' "
                    f"(category: {token.category.value}, confidence: {token.confidence_score:.2f})"
                )


            # Save to bytes and upload to S3
            output_buffer = io.BytesIO()
            doc.save(output_buffer)
            output_buffer.seek(0)
            word_bytes = output_buffer.read()

            s3_helper = S3Helper(region_name=AWS_REGION)
            bucket_name = state["s3_bucket"]
            job_id = state["job_id"]
            word_key = f"outputs/{job_id}/{pdf_filename}_redaction_report.docx"
            s3_helper.upload_file(
            bucket=bucket_name,
            key=word_key,
            data=word_bytes,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )
            logger.info("Redaction report Word document uploaded to S3", extra={"s3_bucket": bucket_name, "s3_key": word_key})
            # state["redaction_report_docx"] = word_key
        except Exception as docx_exc:
            logger.warning(f"Failed to generate/upload Word redaction report: {docx_exc}")
        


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

async def mask_text_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
    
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
                        # Try to get font and font size from the words in the bbox
                        font_size = 10.0  # default
                        font_name = "helv"  # default
                        for word_tuple in words:
                            word_bbox = fitz.Rect(word_tuple[0], word_tuple[1], word_tuple[2], word_tuple[3])
                            if word_bbox.intersects(inst):
                                font_size = max((word_tuple[3] - word_tuple[1]) * 0.7, 8.0)
                                # Try to get font name if available (pdfplumber doesn't provide, but fitz does in spans)
                                # We'll use spans for more accuracy
                                for span in page.get_text("dict")["blocks"]:
                                    if span.get("type") == 0:
                                        for line in span.get("lines", []):
                                            for sp in line.get("spans", []):
                                                span_bbox = fitz.Rect(sp["bbox"])
                                                if span_bbox.intersects(inst):
                                                    font_name = sp.get("font", "helv")
                                                    font_size = sp.get("size", font_size)
                                                    break
                                break

                        actual_text_height = font_size * 0.6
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

                        y_position = redact_rect.y1 + (font_size) * 0.2
                        try:
                            page.insert_text(
                                (redact_rect.x0, y_position),
                                new_text,
                                fontsize=font_size,
                                fontname=font_name,
                                color=(0, 0, 0),
                                render_mode=2
                            )
                            total_replacements += 1
                        except Exception as e:
                            try:
                                page.insert_text(
                                    (inst.x0, y_position),
                                    new_text,
                                    fontsize=font_size,
                                    fontname="helv",
                                    color=(0, 0, 0),
                                    render_mode=2
                                )
                                total_replacements += 1
                            except Exception as e2:
                                pass

    # Replace digit,digit → digit*digit so the LLM cannot confuse comma with period
    # comma_subs = _replace_numeric_commas_in_doc(doc)
    # logger.info(f"[mask_text_payslip_node] Numeric-comma substitutions made: {comma_subs}")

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

    logger.info("state of redact text node", extra={"state": state})
    elapsed_ms = (time.time() - s) * 1000
    logger.info("[mask_text_payslip_node_global] Node completed", extra={
        "node_execution_time_ms": elapsed_ms,
        "node_execution_time_seconds": round(elapsed_ms / 1000, 2)
    })
    return state

async def mask_images_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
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

            # Enrich page with table grid-lines so the LLM can see row/column structure
            # n_tables = draw_table_lines_on_page(page)
            # logger.info(f"🗃️ Page {page_num + 1}: drew lines for {n_tables} table(s)")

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


async def extract_per_page_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 4: Extract data from masked page images using LLM.
    Sends all masked pages to Azure OpenAI in PARALLEL for faster processing.
    """
    start_time = time.time()
    logger.info("[extract_per_page_payslip_node] Starting parallel per-page extraction")
    #print(f"markdown text from 1st page of pdf for anchor key extraction", state["first_page_text"])
    logger.info("current state of graph", extra={"state": state["first_page_text"]})
    try:
        from prompts.prompt_builder import build_extraction_prompt
        
        masked_page_images = state["masked_page_images"]
        fields_to_extract = state["fields_needed"]
        grid_list = state["gridlist"]
        logger.info("here is the context for fields required", extra={"context": state["contextList"] if state["contextList"] else "No context provided"})
        logger.info(f"Extracting {len(fields_to_extract)} fields from {len(masked_page_images)} pages IN PARALLEL")
        
        # ====== FETCH PAYSLIP PROMPT FROM DYNAMODB ======
        logger.info("[extract_per_page_payslip_node] Fetching PAYSLIP_PROMPT from DynamoDB")
        if state["language_code"] == "sp":
            system_prompt = Payslip_System_Prompt
            prompt_id = "PAYSLIP_PROMPT"
            try:   
                prompt_item = dynamodb_helper.get_item(
                    table_name=PROMPTS_TABLE_NAME,
                    key={"prompt_id": prompt_id}
                )
                
                if not prompt_item:
                    error_msg = f"""Prompt '{prompt_id}' not found in DynamoDB"""
                    logger.error(error_msg)
                    raise ValueError(error_msg)
                
                base_prompt_template = prompt_item.get("PROMPT", None)
                
                if not base_prompt_template:
                    error_msg = f"'PROMPT' field missing for '{prompt_id}'. Keys: {list(prompt_item.keys())}"
                    logger.error(error_msg)
                    raise ValueError(error_msg)  
                logger.info(
                f"Loaded {prompt_id} successfully",
                extra={"prompt_id": prompt_id, "prompt_length": len(base_prompt_template)}
            )
        
            except ValueError:
                raise
            except Exception as e:
                error_msg = f"Unexpected DynamoDB error for prompt 'PAYSLIP_PROMPT': {str(e)}"
                logger.error(error_msg, exc_info=True)
                raise RuntimeError(error_msg) from e            
        else:
            system_prompt = Default_System_Prompt 
            prompt_id_emp = "DOC_SEPERATOR_PROMPT"
            prompt_id = "DEFAULT_PROMPT"    
            try:
                prompt_item = dynamodb_helper.get_item(
                    table_name=PROMPTS_TABLE_NAME,
                    key={"prompt_id": prompt_id}
                )

                prompt_item_emp_seperator = dynamodb_helper.get_item(
                    table_name=PROMPTS_TABLE_NAME,
                    key={"prompt_id": prompt_id_emp}
                )
                
                if not prompt_item:
                    error_msg = f"""Prompt '{prompt_id}' not found in DynamoDB"""
                    logger.error(error_msg)
                    raise ValueError(error_msg)
                
                base_prompt_template = prompt_item.get("PROMPT", None)
                doc_anchor_field_item = prompt_item_emp_seperator.get("ANCHORFIELD", None)
                doc_anchor_fields = [anchor_map.get(state["language_code"]) for anchor_map in doc_anchor_field_item if state["language_code"] in anchor_map]
                emp_prompt_template = prompt_item_emp_seperator.get("PROMPT", None)

                if not base_prompt_template:
                    error_msg = f"'PROMPT' field missing for '{prompt_id}'. Keys: {list(prompt_item.keys())}"
                    logger.error(error_msg)
                    raise ValueError(error_msg)  
                logger.info(
                f"Loaded {prompt_id} successfully",
                extra={"prompt_id": prompt_id, "prompt_length": len(base_prompt_template)}
            )
        
            except ValueError:
                raise
            except Exception as e:
                error_msg = f"Unexpected DynamoDB error for prompt 'PAYSLIP_PROMPT': {str(e)}"
                logger.error(error_msg, exc_info=True)
                raise RuntimeError(error_msg) from e  
        ###################### Change made by rahul on 26-12-2025 to extract dynamic employees range ###################
        logger.info("current state of graph", extra={"state": state})
        if state["language_code"] != "sp":
            """Get the exact anchor field key name in doc"""
            logger.info("markdown text from 1st page of pdf for anchor key extraction", extra={"first_page_text": state["first_page_text"]})
            anchor_result = await extract_data_with_llm_async(
                image_data=masked_page_images[0]['data'],
                prompt=emp_prompt_template.format(doc_anchor_fields=doc_anchor_fields, markdown_text=state["first_page_text"], type_hint="text"),
                system_prompt=Doc_Seperator_System_Prompt,
                job_id=state.get("job_id"),
                purpose="Payslip",
            )
            print(anchor_result)
            logger.info("Anchor extraction result for employee segmentation", extra={"anchor_result": anchor_result})
            # ── PyMuPDF bounding-box employee segmentation ─────────────────────
            if not anchor_result or str(anchor_result).strip().lower() in ["none", "null", ""]:
                # No usable anchor found: treat each page as a separate employee
                logger.info("No anchor found for employee segmentation, treating each page as separate employee")
                doc_temp = fitz.open(stream=io.BytesIO(state["pdf_bytes"]), filetype="pdf")
                n_pages_temp = len(doc_temp)
                doc_temp.close()
                employees_dict = [
                    {f"Employee{idx}": {"startpage": idx, "endpage": idx}}
                    for idx in range(1, n_pages_temp + 1)
                ]
            else:
                logger.info("Performing employee segmentation based on anchor result")
                segments = segment_pdf_by_employee(
                    anchor_label=anchor_result,
                    pdf_bytes=state["pdf_bytes"],
                    verbose=False,
                )
                logger.info("Employee segmentation results", extra={"segments": segments})

                if not segments:
                    # Segmentation found nothing: treat each page as separate
                    doc_temp = fitz.open(stream=io.BytesIO(state["pdf_bytes"]), filetype="pdf")
                    n_pages_temp = len(doc_temp)
                    doc_temp.close()
                    employees_dict = [
                        {f"Employee{idx}": {"startpage": idx, "endpage": idx}}
                        for idx in range(1, n_pages_temp + 1)
                    ]
                else:
                    employees_dict = []
                    emp_counter = 1
                    for seg in segments:
                        start_page = seg["start_page"]
                        end_page = seg["end_page"]
                        # Split large ranges into chunks of max 4 pages
                        for chunk_start in range(start_page, end_page + 1, 4):
                            chunk_end = min(chunk_start + 3, end_page)
                            employees_dict.append({
                                f"Employee{emp_counter}": {
                                    "startpage": chunk_start,
                                    "endpage": chunk_end,
                                }
                            })
                            emp_counter += 1

                    for employee_dict in employees_dict:
                        for employee, pages in employee_dict.items():
                            print(f"{employee} -> startpage: {pages['startpage']}, endpage: {pages['endpage']}")
        if state["language_code"] == "sp":
            async def process_single_page(page_info):
                """Process a single page asynchronously"""
                page_num = page_info['page']
                logger.info(f"[Page {page_num}] Starting extraction")
                # logger.info(f"[Page {page_num}] grid_list: {grid_list}")
                # logger.info(f"[Page {page_num}] fields_to_extract: {fields_to_extract}")
                logger.info("grid list to be extracted", extra={"grid_list": grid_list})
                logger.info("fields_to_extract:", extra={"fields_to_extract": fields_to_extract})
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
                llm_result = await extract_data_with_llm_async(page_info['data'], page_prompt,system_prompt=system_prompt, job_id=state.get("job_id"), purpose="Payslip")
                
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
                #logger.info(f"[Page {page_num}] parsed_result: {parsed_result}")
                
                logger.info(f"[Page {page_num}] parsed_result:", extra={"parsed_result": parsed_result})

                chunk = {
                    "file": state["pdf_filename"],
                    "page": page_num,
                    "llm_result": parsed_result,
                    "llm_processing_successful": bool(parsed_result)
                }
                

                logger.info(f"[Page {page_num}] chunk:", extra={"chunk": chunk})
                logger.info(f"[Page {page_num}] processed: {'success' if chunk['llm_processing_successful'] else 'failed'}")
                return chunk
            
            # Process all pages in parallel using asyncio.gather
            logger.info(f"Starting parallel extraction of {len(masked_page_images)} pages...")
            all_chunks = await asyncio.gather(*[
                process_single_page(page_info) 
                for page_info in masked_page_images
            ])
        else:
            
            logger.info("grid list to be extracted", extra={"grid_list": grid_list})
            logger.info("fields_to_extract:", extra={"fields_to_extract": fields_to_extract})
            tasks = []
            for emp_dict in employees_dict:
                for employee_name, pages in emp_dict.items():
                    start_page = pages['startpage']
                    end_page = pages['endpage']
                    if end_page-start_page > 5:
                        logger.warning(f"Employee {employee_name} has a large page range ({start_page}-{end_page}). Consider breaking it down for better performance.")
                    else:
                        tasks.append(process_employee(filename=state["pdf_filename"], employee_name=employee_name, start_page=start_page, end_page=end_page, image_data_list=masked_page_images, prompt=base_prompt_template.format(fields_to_extract=fields_to_extract, grid_list=grid_list, context_list=state["contextList"] if state["contextList"] else "", input_json=json.dumps(state["input_json"]),list_of_redacted_entitites =[token.token_id for token in  state["redaction_result"].tokens] if state["redaction_result"] else []), job_id=state.get("job_id"), purpose="Payslip"))
            all_chunks = await asyncio.gather(*tasks)
        
        
        extraction_result = {
            "all_chunks": all_chunks,
            "entity_maps": {}  # Will use redaction_result for unmasking
        }
        
        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"[extract_per_page_payslip_node] ✅ PARALLEL extraction completed: {len(all_chunks)} pages in {elapsed_ms:.2f}ms")
        logger.info("extractation_result", extra={"extraction_result": extraction_result})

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
        print("Extraction result", extraction_result)
        print("Return result", result)
        state["extraction_result"] = extraction_result
        return result
        
    except Exception as e:
        logger.error(f"[extract_per_page_payslip_node] Error: {str(e)}")
        logger.info(traceback.print_exc())
        return {
            "error": f"Per-page extraction failed: {str(e)}",
            "status": "error"
        }


async def format_payslip_output_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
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
        
        logger.info("extraction_result before formatting", extra={"extraction_result": extraction_result})
        logger.info("redaction_result before formatting", extra={"redaction_result": redaction_result})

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
        # Restore digit*digit → digit,digit in every extracted chunk
        # logger.info("Restoring numeric commas (digit*digit → digit,digit) in extraction results")
        # for chunk in extraction_result.get('all_chunks', []):
        #     if chunk.get('llm_result'):
        #         chunk['llm_result'] = _restore_numeric_commas(chunk['llm_result'])

        logger.info("Reached here 3")
        # Use format_payslip_response to create proper structure
        payslip_response = format_payslip_response(
            extraction_result=extraction_result,
            bu=state.get("bu", ""),
            version=state.get("version", ""),
            # request_identifier=state.get("request_identifier", ""),
            # message_type_version="1.0",
            field_list=state.get("fields_needed", []),
            grid_list=state.get("gridlist", [])
        )
        logger.info("payslip_response:%s", payslip_response)
        state["final_response"] = payslip_response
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
        # logger.info("model dump result:%s", result)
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
        logger.info("final result of payslip extraction", extra={"result": result})
        logger.info("final states of payslip extraction", extra={"state": state})
        return result
        
    except Exception as e:
        traceback.print_exc()
        logger.error(f"[format_payslip_output_node] Error: {str(e)}")
        return {
            "error": f"Payslip output formatting failed: {str(e)}",
            "status": "error"
        }