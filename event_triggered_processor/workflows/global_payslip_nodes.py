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
import concurrent.futures
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
import traceback
from models.input_schema import FieldDefinition
from services.gateway_redaction_service import GatewayRedactionService
from services.llm_service import *
from services.config import AzureConfig
from utils import S3Helper, DynamoDBHelper
from models.redaction_models import RedactionResult
from services.per_page_extractor import unredact_data, format_payslip_response
from services.excel_exporter import extract_data, extract_data_by_grid
from langchain_core.output_parsers import  PydanticOutputParser
from pydantic import create_model
import pdfplumber
from aws_lambda_powertools import Logger
from services.image_processing import extract_data_with_llm_async, extract_data_with_llm_async_list, draw_table_lines_on_page, extract_data_with_llm_async_bedrock, extract_data_with_llm_async_list_bedrock, BEDROCK_REQUEST_CONCURRENCY, BEDROCK_TIMEOUT_SECONDS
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

TEXT_REDACTION_BATCH_SIZE = int(os.environ.get("PAYSLIP_TEXT_REDACTION_BATCH_SIZE", "25"))
MAX_PARALLEL_PAGES = int(os.environ.get('MAX_PARALLEL_PAGES', '0'))  # 0 = auto
AZURE_OPENAI_CONCURRENCY = int(os.environ.get('AZURE_OPENAI_CONCURRENCY', '30'))
_THREAD_POOL_WORKERS = int(os.environ.get('THREAD_POOL_WORKERS', '50'))
EXTRACT_TASK_TIMEOUT_SECONDS = int(os.environ.get('EXTRACT_TASK_TIMEOUT_SECONDS', '90'))
_thread_pool = concurrent.futures.ThreadPoolExecutor(
    max_workers=_THREAD_POOL_WORKERS,
    thread_name_prefix="page-worker",
)


def _get_thread_pool(min_workers: int = 0) -> concurrent.futures.ThreadPoolExecutor:
    global _thread_pool
    needed = max(_THREAD_POOL_WORKERS, min_workers)
    if _thread_pool._shutdown or _thread_pool._max_workers < needed:
        _thread_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=needed, thread_name_prefix="page-worker"
        )
    return _thread_pool


def _replace_space_between_numbers(text: str) -> str:
    """Replace spaces between consecutive digits before redaction."""
    return re.sub(r'(?<=\d) (?=\d)', '   •   ', text)


def _load_masked_page_bytes(page_info: Dict[str, Any], s3_helper: S3Helper, bucket_name: str) -> bytes:
    """Load a masked page image from inline bytes or S3."""
    if page_info.get("data"):
        return page_info["data"]
    s3_key = page_info.get("s3_key")
    if not s3_key:
        raise ValueError(f"Masked page {page_info.get('page')} is missing both data and s3_key")
    return s3_helper.download_file(bucket_name, s3_key)


def _collect_pii_positions(doc, tokens) -> Tuple[List[Tuple[int, Tuple, str, str]], Dict[str, int]]:
    """Scan the PDF once and collect exact/partial matches only for token values."""
    exact_lookup: Dict[str, List[Any]] = {}
    partial_candidates: List[Any] = []
    for token in tokens:
        original_value = token.original_value.strip()
        if not original_value:
            continue
        exact_lookup.setdefault(original_value, []).append(token)
        partial_candidates.append(token)

    token_matches: Dict[str, Dict[str, List[Tuple[int, Tuple, str, str]]]] = {
        token.token_id: {"exact": [], "partial": []}
        for token in partial_candidates
    }

    for page_num in range(len(doc)):
        page = doc[page_num]
        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    span_text = span.get("text", "").strip()
                    bbox = span.get("bbox")
                    if not span_text or not bbox:
                        continue

                    for token in exact_lookup.get(span_text, []):
                        token_matches[token.token_id]["exact"].append(
                            (page_num, bbox, token.token_id, token.original_value)
                        )

                    for token in partial_candidates:
                        original_value = token.original_value.strip()
                        if not original_value or original_value == span_text:
                            continue
                        if original_value in span_text or span_text in original_value:
                            token_matches[token.token_id]["partial"].append(
                                (page_num, bbox, token.token_id, token.original_value)
                            )

    pii_positions_with_tokens: List[Tuple[int, Tuple, str, str]] = []
    token_mapping_stats = {"exact_match": 0, "partial_match": 0, "no_match": 0}

    for token in partial_candidates:
        matches = token_matches[token.token_id]
        found_positions = matches["exact"] or matches["partial"]
        if matches["exact"]:
            token_mapping_stats["exact_match"] += 1
        elif matches["partial"]:
            token_mapping_stats["partial_match"] += 1
        else:
            token_mapping_stats["no_match"] += 1
            continue
        pii_positions_with_tokens.extend(found_positions)

    return pii_positions_with_tokens, token_mapping_stats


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
    import fitz  # lazy: avoid top-level segfault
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
    import fitz  # lazy: avoid top-level segfault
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


from botocore.exceptions import ClientError


def _sanitize_sheet_name(name: str) -> str:
    name = name[:31]
    return re.sub(r'[\\/*?:\[\]]', '_', name)


async def generate_excel_for_merged_chunks(
    final_response: list,
    job_id: str,
    s3_bucket: str,
    pdf_filename: str,
    version: str = "3",
    is_gv_job: bool = False,
) -> str:
    """
    Generate Excel from the complete merged final_response and upload to S3.
    Called once after all chunk results are merged. Never called inside a chunk worker.
    """
    _start = time.time()
    logger.info(
        "[generate_excel_for_merged_chunks] Generating Excel from merged response",
        extra={"job_id": job_id, "pages": len(final_response), "version": version},
    )
    s3_helper = S3Helper(region_name=AWS_REGION)
    key = f"outputs/{job_id}/final_output.xlsx"
    is_gv = (version == "7") or is_gv_job

    if is_gv:
        grid_dfs = extract_data_by_grid(final_response)
        output_buffer = io.BytesIO()
        with pd.ExcelWriter(output_buffer, engine="xlsxwriter") as writer:
            for sname, df in grid_dfs.items():
                df.to_excel(writer, index=False, sheet_name=_sanitize_sheet_name(sname))
    else:
        dfs = extract_data(final_response)
        combined_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        output_buffer = io.BytesIO()
        with pd.ExcelWriter(output_buffer, engine="xlsxwriter") as writer:
            combined_df.to_excel(writer, index=False, sheet_name=_sanitize_sheet_name(pdf_filename))

    output_buffer.seek(0)
    s3_helper.upload_file(
        bucket=s3_bucket,
        key=key,
        data=output_buffer.read(),
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    _elapsed = (time.time() - _start) * 1000
    logger.info(
        f"[MERGE_EXCEL_COMPLETE] Post-merge Excel: {_elapsed:.0f} ms | {len(final_response)} pages | {key}",
        extra={"event": "merge_excel_complete", "job_id": job_id,
               "elapsed_ms": round(_elapsed), "pages": len(final_response)},
    )
    return key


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

async def export_to_excel_node_global(state: dict) -> dict:
    """
    Node: Export extracted dataframes to Excel and upload to S3.

    GV flow (version==7):  one sheet per grid, append across documents.
    Regular payslip:       all grids combined into one sheet.
    Chunked regular:       SKIPPED — Excel generated post-merge by generate_excel_for_merged_chunks.
    """
    start_time = time.time()
    logger.info("[export_to_excel_node] Starting formatting and export to Excel")

    # Only generate Excel when the caller explicitly requested it via outputFormat.
    output_format = (state.get("outputFormat") or "").lower()
    if output_format != "excel":
        logger.info(
            "[export_to_excel_node] Skipping Excel export — outputFormat is '%s', not 'excel'",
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
        final_response = state["final_response"]
        s3_helper = S3Helper(region_name=AWS_REGION)
        bucket_name = state["s3_bucket"]
        key = f"outputs/{state['job_id']}/final_output.xlsx"
        is_gv = (state.get("version", "") == "7") or bool(state.get("is_gv_job"))

        _ORDERED_NODES = [
            "prepare_payslip", "redact_text_payslip", "mask_text_payslip",
            "mask_images_payslip", "extract_per_page_payslip", "format_payslip_output", "export_to_excel",
        ]

        # Chunked regular payslip: skip — only partial data in this chunk worker
        if state.get("chunk_mode") and not is_gv:
            _timings = state.get("node_timings") or {}
            _chunk_total = sum(_timings.get(n, 0) for n in _ORDERED_NODES[:-1])
            _lines = []
            for _n in _ORDERED_NODES[:-1]:
                _ms = _timings.get(_n)
                if _ms is not None:
                    _lines.append(f"  {_n:<35} {_ms:>9.0f} ms  ({_ms/1000:>6.2f} s)")
            _lines.append(f"  {'export_to_excel':<35} {'DEFERRED (post-merge)':>15}")
            _lines.append(f"  {'CHUNK TOTAL':<35} {_chunk_total:>9.0f} ms  ({_chunk_total/1000:>6.2f} s)")
            logger.info(
                "[CHUNK_PIPELINE_COMPLETE] Global Payslip Flow (chunk worker)\n" + "\n".join(_lines),
                extra={"event": "chunk_pipeline_complete", "job_id": state.get("job_id", ""),
                       "chunk_info": state.get("chunk_info"),
                       **{f"timing_{k}_ms": round(v) for k, v in _timings.items()},
                       "timing_chunk_total_ms": round(_chunk_total)},
            )
            return {"excel_s3_key": None, "status": "success",
                    "node_timings": {**_timings, "export_to_excel": 0}}

        if is_gv:
            grid_dfs = extract_data_by_grid(final_response)
            existing_sheets = {}
            try:
                existing_file_bytes = s3_helper.download_file(bucket=bucket_name, key=key)
                xl = pd.ExcelFile(io.BytesIO(existing_file_bytes), engine="openpyxl")
                for sheet in xl.sheet_names:
                    existing_sheets[sheet] = xl.parse(sheet)
            except ClientError as e:
                if e.response['Error']['Code'] != 'NoSuchKey':
                    raise
            for grid_key, new_df in grid_dfs.items():
                sname = _sanitize_sheet_name(grid_key)
                if sname in existing_sheets:
                    existing_sheets[sname] = pd.concat([existing_sheets[sname], new_df], ignore_index=True)
                else:
                    existing_sheets[sname] = new_df
            output_buffer = io.BytesIO()
            with pd.ExcelWriter(output_buffer, engine='xlsxwriter') as writer:
                for sname, df in existing_sheets.items():
                    df.to_excel(writer, index=False, sheet_name=sname)
        else:
            dfs = extract_data(final_response)
            combined_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
            output_buffer = io.BytesIO()
            with pd.ExcelWriter(output_buffer, engine='xlsxwriter') as writer:
                combined_df.to_excel(writer, index=False, sheet_name=_sanitize_sheet_name(state.get("pdf_filename", "Sheet1")))

        output_buffer.seek(0)
        s3_helper.upload_file(bucket=bucket_name, key=key, data=output_buffer.read(),
                              content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        elapsed_ms = (time.time() - start_time) * 1000
        all_timings = {**(state.get("node_timings") or {}), "export_to_excel": elapsed_ms}
        total_time = sum(all_timings.get(n, 0) for n in _ORDERED_NODES)
        summary_lines = []
        for _node in _ORDERED_NODES:
            _ms = all_timings.get(_node)
            if _ms is not None:
                summary_lines.append(f"  {_node:<35} {_ms:>9.0f} ms  ({_ms/1000:>6.2f} s)")
        summary_lines.append(f"  {'TOTAL':<35} {total_time:>9.0f} ms  ({total_time/1000:>6.2f} s)")
        logger.info(
            "[PIPELINE_COMPLETE] Global Payslip Flow\n" + "\n".join(summary_lines),
            extra={"event": "pipeline_complete", "job_id": state.get("job_id", ""),
                   "pdf_filename": state.get("pdf_filename", ""),
                   "page_count": len(final_response or []),
                   **{f"timing_{k}_ms": round(v) for k, v in all_timings.items()},
                   "timing_total_ms": round(total_time)},
        )
        return {"excel_s3_key": key, "status": "success", "node_timings": all_timings}

    except Exception as e:
        traceback.print_exc()
        logger.error(f"[export_to_excel_node] Error: {str(e)}", exc_info=True)
        return {"error": f"Export to Excel failed: {str(e)}", "status": "error"}

async def process_employee(filename, employee_name, start_page, end_page, image_data_list, prompt, document_id):
    # Fix #4: fetch images from S3 in parallel via to_thread so we don't block
    # the asyncio event loop. Synchronous S3 reads inside an async function were
    # serializing the whole pipeline and dropping effective concurrency.
    bucket_name = None
    s3_helper = None
    if image_data_list:
        bucket_name = image_data_list[0].get("bucket")
        if bucket_name:
            s3_helper = S3Helper(region_name=AWS_REGION)
    fetch_tasks = [
        asyncio.to_thread(
            _load_masked_page_bytes,
            image_data_list[page_num - 1],
            s3_helper,
            bucket_name,
        )
        for page_num in range(start_page, end_page + 1)
    ]
    image_paths = await asyncio.gather(*fetch_tasks)
    # Call LLM with these images only dont send all 
    logger.info("here is the prompt being sent to llm", extra={"prompt": prompt})
    try:
        llm_result = await asyncio.wait_for(
            extract_data_with_llm_async_list_bedrock(image_paths, prompt=prompt, type_hint="image", logger=logger),
            timeout=EXTRACT_TASK_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.error(f"[process_employee] Bedrock call timed out after {EXTRACT_TASK_TIMEOUT_SECONDS}s for {employee_name} pages {start_page}-{end_page}")
        return {
            "file": filename, "page": start_page, "document_id": document_id,
            "llm_result": {"error": f"Bedrock timeout after {EXTRACT_TASK_TIMEOUT_SECONDS}s"},
            "llm_processing_successful": False,
        }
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
        "document_id": document_id,
        "llm_result": parsed_result,
        "llm_processing_successful": bool(llm_result)
    }
    

    logger.info(f"page number : {start_page} to {end_page} chunk", extra={"chunk": chunk})
    return chunk

async def prepare_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 1: Prepare payslip for processing.
    Downloads PDF from S3. In chunk mode reads chunk_info and sets chunk_mode in state.
    """
    start_time = time.time()
    bu = state.get("bu", "unknown")
    version = state.get("version", "unknown")
    logger.info(f"[prepare_payslip_node] Starting for BU: {bu}, Version: {version}")

    chunk_info = state.get("chunk_info")
    chunk_mode = chunk_info is not None
    if chunk_mode:
        logger.info(
            f"[prepare_payslip_node] CHUNK MODE pages "
            f"{chunk_info.get('page_start')}-{chunk_info.get('page_end')}",
            extra={"chunk_id": chunk_info.get("chunk_id"),
                   "page_start": chunk_info.get("page_start"),
                   "page_end": chunk_info.get("page_end")},
        )

    try:
        s3_helper = S3Helper(region_name=AWS_REGION)
        file_bytes = s3_helper.download_file(state["s3_bucket"], state["s3_key"])
        filename = state["s3_key"].split('/')[-1]
        logger.info(f"Downloaded {len(file_bytes)} bytes for {filename}")

        field_objects = [FieldDefinition(**field_dict) for field_dict in state["field_list"]]
        fields_needed = [field.fieldKey for field in field_objects]
        gridlist = state.get("gridlist", [])

        if not fields_needed and gridlist:
            for grid in gridlist:
                for field in grid.get('fieldList', []):
                    fk = field.get('fieldKey')
                    if fk and fk not in fields_needed:
                        fields_needed.append(fk)

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"[prepare_payslip_node] Prepared payslip in {elapsed_ms:.2f}ms")
        result = {
            "pdf_bytes": file_bytes,
            "pdf_filename": filename,
            "fields_needed": fields_needed,
            "gridlist": gridlist,
            "status": "processing",
            "chunk_mode": chunk_mode,
            "chunk_info": chunk_info,
            "node_timings": {**(state.get("node_timings") or {}), "prepare_payslip": elapsed_ms},
        }
        logger.info("[prepare_payslip_node] NODE COMPLETE", extra={
            "node": "prepare_payslip", "pdf_filename": filename,
            "pdf_size_bytes": len(file_bytes), "chunk_mode": chunk_mode, "elapsed_ms": elapsed_ms,
        })
        state["pdf_bytes"] = file_bytes
        state["fields_needed"] = fields_needed
        state["gridlist"] = gridlist
        state["pdf_filename"] = filename
        state["chunk_mode"] = chunk_mode
        state["chunk_info"] = chunk_info
        return result

    except Exception as e:
        logger.error(f"[prepare_payslip_node] Error: {str(e)}")
        return {"error": f"Payslip preparation failed: {str(e)}", "status": "error"}


async def redact_text_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 2: Extract text from PDF and redact PII.
    In chunk mode processes only the chunk page range.
    Uses pdfplumber + single parallel Gateway call.
    """
    start_time = time.time()
    logger.info("[redact_text_payslip_node] Starting text extraction and PII redaction")
    pdf_bytes = state["pdf_bytes"]

    chunk_mode = state.get("chunk_mode", False)
    chunk_info = state.get("chunk_info")
    page_start = 1
    page_end = None
    if chunk_mode and chunk_info:
        page_start = chunk_info.get("page_start", 1)
        page_end = chunk_info.get("page_end")
        logger.info(f"[redact_text_payslip_node] CHUNK MODE pages {page_start}-{page_end}")

    try:
        pdf_filename = state.get("pdf_filename", "unknown.pdf")
        markdown_output = ""
        page_texts = []
        non_empty = 0

        # Fix #5: Parallel pdfplumber.extract_text across page batches.
        # Sequential extraction on 650 pages takes 100-180s on a single core.
        # Splitting into N worker batches (each opening its own pdfplumber doc)
        # cuts this to 15-40s on Lambda's ~5 vCPUs.
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            total_pages = len(pdf.pages)
        start_idx = page_start - 1
        end_idx = page_end if page_end else total_pages
        n_pages = end_idx - start_idx

        def _extract_page_range(_pdf_bytes, _s, _e):
            out = []
            with pdfplumber.open(io.BytesIO(_pdf_bytes)) as _pdf:
                for _i in range(_s, _e):
                    out.append((_i, _pdf.pages[_i].extract_text() or ""))
            return out

        if n_pages > 0:
            _n_workers = min(max(1, (os.cpu_count() or 1) * 2), max(1, n_pages))
            _batch = max(1, (n_pages + _n_workers - 1) // _n_workers)
            _loop = asyncio.get_running_loop()
            _pool = _get_thread_pool(min_workers=_n_workers)
            _tasks = []
            _b = start_idx
            while _b < end_idx:
                _e2 = min(_b + _batch, end_idx)
                _tasks.append(_loop.run_in_executor(_pool, _extract_page_range, pdf_bytes, _b, _e2))
                _b = _e2
            _batch_results = await asyncio.gather(*_tasks)
            _flat = sorted([item for sub in _batch_results for item in sub], key=lambda x: x[0])
            for _pn, _ptxt in _flat:
                if _pn == start_idx and _ptxt:
                    markdown_output = f"## Extracted Text\n\n{_ptxt}\n\n"
                if _ptxt:
                    non_empty += 1
                page_texts.append(_ptxt)

        page_count = len(page_texts)
        logger.info(f"Extracted text from {page_count} pages ({non_empty} non-empty)")

        try:
            config = AzureConfig.from_env()
        except (ValueError, KeyError):
            config = AzureConfig.from_secrets_manager(SECRETS_NAME, AWS_REGION)

        gateway_service = GatewayRedactionService(config=config)

        # ── Gently cap gateway concurrency in chunk mode ──
        # Full hard-divide (concurrency // N) was too aggressive and doubled
        # latency for each chunk worker. Instead subtract 2 slots per extra
        # chunk worker (e.g. 2 chunks → concurrency-2, 3 chunks → concurrency-4)
        # so combined cluster load stays roughly at single-Lambda baseline while
        # keeping each worker fast. Retry logic handles any residual 429s.
        if chunk_mode and chunk_info:
            _total_chunks = max(1, int(chunk_info.get("total_chunks", 1)))
            _scaled_gw = max(1, gateway_service.redaction_concurrency - (_total_chunks - 1) * 2)
            if _scaled_gw != gateway_service.redaction_concurrency:
                logger.info(
                    f"[CHUNKING] Scaling gateway concurrency "
                    f"{gateway_service.redaction_concurrency} → {_scaled_gw} "
                    f"({_total_chunks} chunk workers, subtract {(_total_chunks-1)*2} slots)"
                )
                gateway_service.redaction_concurrency = _scaled_gw

        temp_text = [_replace_space_between_numbers(t) for t in page_texts]

        redaction_result, markdown_output_redacted = await asyncio.gather(
            gateway_service.redact_async_page_level(
                text=temp_text, language=state["language_code"], min_confidence=0.6
            ),
            gateway_service.redact_async(text=markdown_output, language=state["language_code"]),
        )
        markdown_output = markdown_output_redacted.redacted_text

        entity_map = {token.original_value: token.token_id for token in redaction_result.tokens}
        # GatewayRedactionService.redact_async_page_level returns a single
        # deduplicated token list for the whole document (no per-page maps).
        # Apply the full entity_map to every page so masking actually runs.
        page_entity_maps = [entity_map for _ in range(page_count)]
        pii_positions_with_tokens = []

        elapsed_ms = (time.time() - start_time) * 1000
        result = {
            "first_page_text": markdown_output,
            "redacted_text": redaction_result.redacted_text,
            "redaction_result": redaction_result,
            "pii_positions_with_tokens": pii_positions_with_tokens,
            "status": "processing",
            "entity_map": entity_map,
            "page_entity_maps": page_entity_maps,
            "node_timings": {**(state.get("node_timings") or {}), "redact_text_payslip": elapsed_ms},
        }
        logger.info("[redact_text_payslip_node] NODE COMPLETE", extra={
            "node": "redact_text_payslip", "page_count": page_count,
            "pii_tokens_found": len(redaction_result.tokens), "elapsed_ms": elapsed_ms,
        })
        state["redacted_text"] = redaction_result.redacted_text
        state["redaction_result"] = redaction_result
        state["pii_positions_with_tokens"] = pii_positions_with_tokens
        state["page_entity_maps"] = page_entity_maps
        state["first_page_text"] = markdown_output
        return result

    except Exception as e:
        logger.error(f"[redact_text_payslip_node] ERROR: {str(e)}", exc_info=True)
        return {"error": f"Text redaction failed: {str(e)}", "status": "error"}


def _mask_single_page_bytes(
    page_num: int,
    pdf_bytes: bytes,
    entity_map: Dict[str, str],
) -> tuple:
    """
    Mask PII on a single PDF page. Returns (page_num, single_page_pdf_bytes).
    Thread-safe: opens its own fitz document.
    """
    import fitz as _fitz
    import io as _io
    doc = _fitz.open(stream=_io.BytesIO(pdf_bytes), filetype="pdf")
    # Fix #6: short-circuit when there is no PII to mask on this page.
    # Skips the expensive get_text("dict") + per-token search_for loop entirely.
    if not entity_map:
        single_doc = _fitz.open()
        single_doc.insert_pdf(doc, from_page=page_num, to_page=page_num)
        buf = _io.BytesIO()
        single_doc.save(buf)
        single_doc.close()
        doc.close()
        return page_num, buf.getvalue()
    page = doc[page_num]
    span_index = []
    pending = []
    if entity_map:
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") == 0:
                for line in block.get("lines", []):
                    for sp in line.get("spans", []):
                        span_index.append((_fitz.Rect(sp["bbox"]), sp.get("font", "helv"), max(sp.get("size", 10.0), 8.0)))
        for old_text, new_text in entity_map.items():
            if len(old_text.strip()) <= 3:
                continue
            for inst in page.search_for(old_text):
                font_size, font_name = 10.0, "helv"
                for sr, sf, ss in span_index:
                    if sr.intersects(inst):
                        font_name, font_size = sf, ss
                        break
                actual_h = font_size * 0.6
                bbox_h = inst.y1 - inst.y0
                if bbox_h > actual_h * 1.3:
                    vc = (inst.y0 + inst.y1) / 2
                    redact_rect = _fitz.Rect(inst.x0, vc - actual_h/2, inst.x1, vc + actual_h/2)
                else:
                    redact_rect = _fitz.Rect(inst.x0, inst.y0, inst.x1, inst.y1)
                page.add_redact_annot(redact_rect, fill=(1, 1, 1))
                pending.append((redact_rect, new_text, font_size, font_name, inst.x0))
    if pending:
        page.apply_redactions()
    for redact_rect, new_text, font_size, font_name, inst_x0 in pending:
        y_pos = redact_rect.y1 + font_size * 0.2
        try:
            page.insert_text((redact_rect.x0, y_pos), new_text, fontsize=font_size, fontname=font_name, color=(0,0,0))
        except Exception:
            try:
                page.insert_text((inst_x0, y_pos), new_text, fontsize=font_size, fontname="helv", color=(0,0,0))
            except Exception:
                pass
    single_doc = _fitz.open()
    single_doc.insert_pdf(doc, from_page=page_num, to_page=page_num)
    buf = _io.BytesIO()
    single_doc.save(buf)
    single_doc.close()
    doc.close()
    return page_num, buf.getvalue()


def _render_page_and_upload(
    page_num: int,
    pdf_bytes: bytes,
    bucket_name: str,
    job_id: str,
    s3_helper: "S3Helper",
    abs_page_num: int = 0,
) -> Dict[str, Any]:
    """
    Render a single PDF page to 150 DPI PNG and upload to S3.
    abs_page_num is the 1-indexed absolute page used for the S3 key (0 = use page_num+1).
    Thread-safe: opens its own fitz document.
    """
    import fitz as _fitz
    import io as _io
    doc = _fitz.open(stream=_io.BytesIO(pdf_bytes), filetype="pdf")
    pix = doc[page_num].get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    doc.close()
    key = f"outputs/{job_id}/masked_page_{abs_page_num if abs_page_num else page_num + 1}.png"
    s3_helper.upload_file(bucket=bucket_name, key=key, data=img_bytes, content_type="image/png")
    return {"page": page_num + 1, "bucket": bucket_name, "s3_key": key, "format": "png", "size": len(img_bytes)}


async def mask_text_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 2b: Mask PII text in PDF using parallel per-page processing.
    In chunk mode processes only chunk pages and uploads to chunk-specific S3 key.
    """
    start_time = time.time()
    pdf_bytes = state["pdf_bytes"]
    entity_map = state["entity_map"]
    page_entity_maps = state.get("page_entity_maps") or []

    chunk_mode = state.get("chunk_mode", False)
    chunk_info = state.get("chunk_info")

    import fitz  # lazy: avoid top-level segfault
    _doc_tmp = fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
    total_pages = len(_doc_tmp)
    _doc_tmp.close()

    if chunk_mode and chunk_info:
        page_start_1idx = chunk_info.get("page_start", 1)
        page_end_1idx = chunk_info.get("page_end", total_pages)
        start_idx = page_start_1idx - 1
        end_idx = page_end_1idx
    else:
        start_idx = 0
        end_idx = total_pages
    n_pages = end_idx - start_idx

    loop = asyncio.get_running_loop()
    pool = _get_thread_pool(min_workers=n_pages)
    mask_sem = asyncio.Semaphore(min(n_pages, (os.cpu_count() or 1) * 4))

    async def _bounded_mask(abs_page_num):
        async with mask_sem:
            rel_idx = abs_page_num - start_idx
            page_map = page_entity_maps[rel_idx] if rel_idx < len(page_entity_maps) else entity_map
            return await loop.run_in_executor(pool, _mask_single_page_bytes, abs_page_num, pdf_bytes, page_map)

    page_results = await asyncio.gather(*[_bounded_mask(i) for i in range(start_idx, end_idx)])
    page_results = sorted(page_results, key=lambda x: x[0])

    merged_doc = fitz.open()
    for _, page_bytes_out in page_results:
        pg_doc = fitz.open(stream=io.BytesIO(page_bytes_out), filetype="pdf")
        merged_doc.insert_pdf(pg_doc)
        pg_doc.close()
    output_buffer = io.BytesIO()
    merged_doc.save(output_buffer)
    merged_doc.close()

    s3_helper = S3Helper(region_name=AWS_REGION)
    bucket_name = state["s3_bucket"]
    job_id = state["job_id"]
    pdf_filename = state["pdf_filename"]
    if chunk_mode and chunk_info:
        chunk_id = chunk_info.get("chunk_id", 0)
        key = f"outputs/{job_id}/redacted_chunk_{chunk_id}_{pdf_filename}"
    else:
        key = f"outputs/{job_id}/redacted_{pdf_filename}"
    s3_helper.upload_file(bucket=bucket_name, key=key, data=output_buffer.getvalue(), content_type="application/pdf")
    logger.info("pdf with masked text uploaded to s3", extra={"s3_bucket": bucket_name, "s3_key": key})
    state["redacted_pdf_filepath"] = key

    elapsed_ms = (time.time() - start_time) * 1000
    state["node_timings"] = {**(state.get("node_timings") or {}), "mask_text_payslip": elapsed_ms}
    logger.info("[mask_text_payslip_node_global] NODE COMPLETE", extra={
        "pages_processed": n_pages, "chunk_mode": chunk_mode, "elapsed_ms": elapsed_ms,
    })
    return state


async def mask_images_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 3: Render PDF pages as images in parallel and upload to S3.
    In chunk mode uses absolute page numbers for S3 keys (Bug 5 fix — no collision).
    """
    start_time = time.time()
    logger.info("[mask_images_payslip_node] Starting parallel page rendering")
    try:
        s3_helper = S3Helper(region_name=AWS_REGION)
        pdf_bytes = s3_helper.download_file(state["s3_bucket"], state["redacted_pdf_filepath"])

        chunk_mode = state.get("chunk_mode", False)
        chunk_info = state.get("chunk_info")

        import fitz  # lazy: avoid top-level segfault
        _doc_tmp = fitz.open(stream=pdf_bytes, filetype="pdf")
        n_pages = len(_doc_tmp)
        _doc_tmp.close()

        page_start_abs = chunk_info.get("page_start", 1) if (chunk_mode and chunk_info) else 1
        if chunk_mode and chunk_info:
            logger.info(f"[mask_images_payslip_node] CHUNK MODE {n_pages} pages (abs start {page_start_abs})")

        bucket_name = state["s3_bucket"]
        job_id_val = state["job_id"]
        shared_s3 = S3Helper(region_name=AWS_REGION)
        _cpu_count = os.cpu_count() or 1
        render_concurrency = MAX_PARALLEL_PAGES if MAX_PARALLEL_PAGES > 0 else min(n_pages, _cpu_count * 4)

        loop = asyncio.get_running_loop()
        pool = _get_thread_pool(min_workers=render_concurrency)
        render_sem = asyncio.Semaphore(render_concurrency)

        async def _bounded_render(relative_page_idx):
            async with render_sem:
                abs_page = page_start_abs + relative_page_idx
                result = await loop.run_in_executor(
                    pool, _render_page_and_upload,
                    relative_page_idx, pdf_bytes, bucket_name, job_id_val, shared_s3, abs_page
                )
                if chunk_mode:
                    result["page"] = abs_page
                return result

        page_results = await asyncio.gather(*[_bounded_render(i) for i in range(n_pages)])
        masked_page_images = sorted(page_results, key=lambda x: x["page"])

        state["pdf_bytes"] = None  # free memory after rendering

        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"[mask_images_payslip_node] NODE COMPLETE: {n_pages} pages in {elapsed_ms:.0f}ms")
        result = {
            "masked_page_images": masked_page_images,
            "status": "processing",
            "node_timings": {**(state.get("node_timings") or {}), "mask_images_payslip": elapsed_ms},
        }
        state["masked_page_images"] = masked_page_images
        return result

    except Exception as e:
        logger.error(f"[mask_images_payslip_node] ERROR: {str(e)}", exc_info=True)
        return {"error": f"Image masking failed: {str(e)}", "status": "error"}


async def extract_per_page_payslip_node_global(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Node 4: Extract data from masked page images using LLM.
    Sends all masked pages to Azure OpenAI in PARALLEL for faster processing.
    """
    start_time = time.time()
    logger.info("[extract_per_page_payslip_node] Starting parallel per-page extraction")
    try:
        import fitz  # lazy: avoid top-level segfault
        from prompts.prompt_builder import build_extraction_prompt
        
        masked_page_images = state["masked_page_images"]
        fields_to_extract = state["fields_needed"]
        grid_list = state["gridlist"]
        meta_data = state.get("meta_data", False) or False
        bucket_name = state["s3_bucket"]
        s3_helper = S3Helper(region_name=AWS_REGION)
        logger.info("here is the context for fields required", extra={"context": state["contextList"] if state["contextList"] else "No context provided"})
        logger.info(f"Extracting {len(fields_to_extract)} fields from {len(masked_page_images)} pages IN PARALLEL")
        
        # ====== ROUTING ======
        # Spanish payslips currently produce better results through the generic
        # employee-segmentation flow, so route ALL languages through it.
        # To re-enable the Spanish single-page template path, restore this to:
        #     use_spanish_template = state["language_code"] in ("sp", "es")
        use_spanish_template = False

        # ====== FETCH PAYSLIP PROMPT FROM DYNAMODB ======
        logger.info("[extract_per_page_payslip_node] Fetching payslip prompt from DynamoDB", extra={"meta_data": meta_data})
        if use_spanish_template:
            prompt_id = "PAYSLIP_PROMPT_WITH_METADATA" if meta_data else "PAYSLIP_PROMPT_WITHOUT_METADATA"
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
                error_msg = f"Unexpected DynamoDB error for prompt '{prompt_id}': {str(e)}"
                logger.error(error_msg, exc_info=True)
                raise RuntimeError(error_msg) from e            
        else:
            prompt_id_emp = "DOC_SEPERATOR_PROMPT"
            prompt_id = "PAYSLIP_PROMPT_WITH_METADATA" if meta_data else "PAYSLIP_PROMPT_WITHOUT_METADATA"
            logger.info("[extract_per_page_payslip_node] Fetching prompts for employee segmentation from DynamoDB")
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
                error_msg = f"Unexpected DynamoDB error for prompt '{prompt_id}': {str(e)}"
                logger.error(error_msg, exc_info=True)
                raise RuntimeError(error_msg) from e  
        ###################### Change made by rahul on 26-12-2025 to extract dynamic employees range ###################
        # ── CHUNK MODE SHORTCUT ────────────────────────────────────────────────────────────
        # In chunk mode the coordinator already ran anchor detection + segment_pdf_by_employee
        # for the full document and placed the per-employee page ranges in
        # chunk_info["employee_segments"]. Re-running those steps (1 LLM call +
        # full PDF page scan) costs 30-50 s per chunk worker and is the primary
        # cause of the 900 s Lambda timeout.
        #
        # We must use the REAL employee segments here, not a naive 4-page batch
        # over the chunk's page window. Naive batching produces groups that
        # straddle two employees (e.g. [21-24] covering pages 21-22 of EMP_A and
        # 23-24 of EMP_B), which causes the LLM to extract fields for BOTH
        # employees, leading to duplicated employees in the final output.
        _skip_segmentation = False
        _seg_chunk_mode = state.get("chunk_mode", False)
        _seg_chunk_info = state.get("chunk_info")
        if not use_spanish_template and _seg_chunk_mode and _seg_chunk_info:
            _cp_start = _seg_chunk_info.get("page_start", 1)
            _cp_end   = _seg_chunk_info.get("page_end", _cp_start)
            _real_segments = _seg_chunk_info.get("employee_segments") or []
            employees_dict = []
            _emp_ctr = 1

            if _real_segments:
                # Preferred path: real employee boundaries. Split each segment
                # into 4-page sub-groups (matches the non-chunked branch below)
                # so each Bedrock call stays within image-payload limits.
                for _seg in _real_segments:
                    _seg_sp = _seg.get("start_page")
                    _seg_ep = _seg.get("end_page")
                    if _seg_sp is None or _seg_ep is None:
                        continue
                    for _sub_start in range(_seg_sp, _seg_ep + 1, 4):
                        _sub_end = min(_sub_start + 3, _seg_ep)
                        employees_dict.append({
                            f"Employee{_emp_ctr}": {
                                "startpage": _sub_start,
                                "endpage": _sub_end,
                            }
                        })
                        _emp_ctr += 1
                logger.info(
                    f"[CHUNKING] Used real employee segments: "
                    f"{len(_real_segments)} employees → {len(employees_dict)} sub-groups "
                    f"for page range {_cp_start}-{_cp_end}",
                    extra={"chunk_id": _seg_chunk_info.get("chunk_id"),
                           "employees": len(_real_segments),
                           "groups": len(employees_dict)},
                )
            else:
                # Fallback: coordinator didn't pass segments (older invocation
                # or detection failed). Use naive 4-page batching — this can
                # straddle employee boundaries and cause duplicate entries,
                # but is better than re-running anchor detection.
                logger.warning(
                    f"[CHUNKING] No employee_segments in chunk_info — "
                    f"falling back to naive 4-page batching (may duplicate "
                    f"employees on group boundaries)"
                )
                for _abs_start in range(_cp_start, _cp_end + 1, 4):
                    _abs_end = min(_abs_start + 3, _cp_end)
                    employees_dict.append({
                        f"Employee{_emp_ctr}": {"startpage": _abs_start, "endpage": _abs_end}
                    })
                    _emp_ctr += 1
            _skip_segmentation = True
        # ── END CHUNK MODE SHORTCUT ────────────────────────────────────────────────────────

        if not use_spanish_template and not _skip_segmentation:
            """Get the exact anchor field key name in doc"""
            logger.info("markdown text from 1st page of pdf for anchor key extraction", extra={"first_page_text": state["first_page_text"]})
            anchor_result = await extract_data_with_llm_async(
                image_data=_load_masked_page_bytes(masked_page_images[0], s3_helper, bucket_name),
                prompt=emp_prompt_template.format(doc_anchor_fields=doc_anchor_fields, markdown_text=state["first_page_text"], type_hint="text")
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

                # ── In chunk mode extract only this chunk's PDF pages for segmentation ──
                # This avoids scanning the full document (e.g. 1071 pages) when only
                # 421 pages are relevant, which was a major source of timeout.
                _seg_chunk_mode = state.get("chunk_mode", False)
                _seg_chunk_info = state.get("chunk_info")
                if _seg_chunk_mode and _seg_chunk_info:
                    _seg_page_start = _seg_chunk_info.get("page_start", 1)  # 1-indexed
                    _seg_page_end   = _seg_chunk_info.get("page_end")        # 1-indexed inclusive
                    _full_doc_tmp = fitz.open(stream=io.BytesIO(state["pdf_bytes"]), filetype="pdf")
                    _chunk_doc_tmp = fitz.open()
                    _chunk_doc_tmp.insert_pdf(_full_doc_tmp,
                                              from_page=_seg_page_start - 1,
                                              to_page=_seg_page_end - 1)
                    _seg_pdf_bytes = _chunk_doc_tmp.tobytes()
                    _chunk_doc_tmp.close()
                    _full_doc_tmp.close()
                    _seg_page_offset = _seg_page_start - 1  # absolute = relative + offset
                    logger.info(f"[CHUNKING] segment_pdf_by_employee: scanning chunk pages "
                                f"{_seg_page_start}-{_seg_page_end} only (not full PDF)")
                else:
                    _seg_pdf_bytes   = state["pdf_bytes"]
                    _seg_page_offset = 0

                segments = segment_pdf_by_employee(
                    anchor_label=anchor_result,
                    pdf_bytes=_seg_pdf_bytes,
                    verbose=False,
                )

                # Re-apply absolute page offset when chunk-only PDF was used
                if _seg_page_offset > 0:
                    for _s in segments:
                        _s["start_page"] += _seg_page_offset
                        _s["end_page"]   += _seg_page_offset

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
        if use_spanish_template:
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
                page_bytes = _load_masked_page_bytes(page_info, s3_helper, bucket_name)
                llm_result = await extract_data_with_llm_async(page_bytes, page_prompt)

                llm_result_preview = llm_result[:1000] if isinstance(llm_result, str) else str(llm_result)[:1000]
                logger.info(f"[extract_per_page_payslip_node] LLM raw response payslip (page={page_num}) preview={llm_result_preview}")
                logger.info("[extract_per_page_payslip_node] LLM raw response payslip (page)", extra={"page": page_num, "llm_result_preview": llm_result_preview})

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
                    "document_id": state.get("document_id", ""),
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

            # ===== CHUNKING: filter employees to this chunk's page range =====
            chunk_mode_ex = state.get("chunk_mode", False)
            chunk_info_ex = state.get("chunk_info")
            chunk_page_start = chunk_info_ex.get("page_start", 1) if (chunk_mode_ex and chunk_info_ex) else 1
            chunk_page_end = chunk_info_ex.get("page_end") if (chunk_mode_ex and chunk_info_ex) else None

            if chunk_mode_ex and chunk_info_ex and chunk_page_end is not None:
                offset = chunk_page_start - 1
                filtered = []
                for emp_d in employees_dict:
                    for ename, epages in emp_d.items():
                        sp, ep = epages['startpage'], epages['endpage']
                        if sp <= chunk_page_end and ep >= chunk_page_start:
                            filtered.append({ename: {
                                "startpage": max(sp, chunk_page_start) - offset,
                                "endpage":   min(ep, chunk_page_end)   - offset,
                            }})
                employees_dict = filtered
                logger.info(f"[CHUNKING] Filtered to {len(employees_dict)} employee groups for pages {chunk_page_start}-{chunk_page_end}")
            # ===== END CHUNKING =====

            # ── Bedrock concurrency: use full value per chunk worker ──
            # Bedrock already has exponential retry on throttling (429/503).
            # Each Lambda runs in isolation — dividing by total_chunks halved
            # throughput for no gain. Use the full configured concurrency so
            # each chunk worker completes as fast as possible.
            _scaled_bedrock = BEDROCK_REQUEST_CONCURRENCY
            logger.info(
                f"[CHUNKING] Bedrock concurrency: using full {_scaled_bedrock} "
                f"(retry handles any throttling)"
            )

            _emp_sem = asyncio.Semaphore(_scaled_bedrock)

            async def _bounded_process_employee(**kwargs):
                async with _emp_sem:
                    return await process_employee(**kwargs)

            tasks = []
            for emp_dict in employees_dict:
                for employee_name, pages in emp_dict.items():
                    start_page = pages['startpage']
                    end_page = pages['endpage']
                    if end_page - start_page > 5:
                        logger.warning(f"Employee {employee_name} large range ({start_page}-{end_page}), processing anyway.")
                    tasks.append(_bounded_process_employee(
                        filename=state["pdf_filename"], employee_name=employee_name,
                        start_page=start_page, end_page=end_page,
                        image_data_list=masked_page_images,
                        document_id=state.get("document_id", ""),
                        prompt=base_prompt_template.format(
                            fields_to_extract=fields_to_extract, grid_list=grid_list,
                            context_list=state["contextList"] if state["contextList"] else "",
                            input_json=json.dumps(state["input_json"]),
                            list_of_redacted_entitites=[
                                token.token_id for token in state["redaction_result"].tokens
                            ] if state["redaction_result"] else []
                        )
                    ))
            logger.info(f"[extract_per_page] Starting bounded extraction: {len(tasks)} groups, concurrency={_scaled_bedrock} (BEDROCK_REQUEST_CONCURRENCY={BEDROCK_REQUEST_CONCURRENCY})")
            all_chunks = await asyncio.gather(*tasks)

            # Restore absolute page numbers if in chunk mode
            if chunk_mode_ex and chunk_info_ex and chunk_page_start > 1:
                page_offset = chunk_page_start - 1
                for ch in all_chunks:
                    if isinstance(ch, dict) and 'page' in ch:
                        ch['page'] = ch['page'] + page_offset
                logger.info(f"[CHUNKING] Restored absolute page numbers (offset +{page_offset})")
        
        
        extraction_result = {
            "all_chunks": all_chunks,
            "entity_maps": {}  # Will use redaction_result for unmasking
        }
        
        elapsed_ms = (time.time() - start_time) * 1000
        logger.info(f"[extract_per_page_payslip_node] ✅ PARALLEL extraction completed: {len(all_chunks)} pages in {elapsed_ms:.2f}ms")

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
            meta_data=state.get("meta_data", False) or False,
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
            "elapsed_ms": elapsed_ms,
            "node_timings": result["node_timings"]
        })
        return result
        
    except Exception as e:
        traceback.print_exc()
        logger.error(f"[format_payslip_output_node] Error: {str(e)}")
        return {
            "error": f"Payslip output formatting failed: {str(e)}",
            "status": "error"
        }