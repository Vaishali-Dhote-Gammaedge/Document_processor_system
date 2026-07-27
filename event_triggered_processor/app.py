"""
Event Processor Lambda Function - V3 (LangGraph Edition)
Enterprise-grade implementation with LangGraph state machine orchestration

This Lambda function processes uploaded files from S3, performs redaction using Azure and OpenAI,
and stores results in DynamoDB.

Features:
- ✅ LangGraph state machine orchestration
- ✅ Azure Text Analytics PII redaction
- ✅ Azure OpenAI field extraction
- ✅ Multi-format document support (PDF, DOCX, images)
- ✅ Type-safe with Pydantic models
- ✅ AWS Lambda Powertools integration
- ✅ Structured workflow with explicit state transitions
- ✅  Final Output Structure
"""

import os
import json
import asyncio
import urllib.parse
from typing import Dict, Any
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()
from botocore.exceptions import ClientError
from aws_lambda_powertools import Logger, Tracer, Metrics
from aws_lambda_powertools.metrics import MetricUnit
from aws_lambda_powertools.utilities.typing import LambdaContext

# Our services
from models import ProcessingRequest
from utils import S3Helper, DynamoDBHelper
from workflows import get_processing_graph 
# from audit_service import write_audit_log
import traceback

# Initialize Powertools
logger = Logger(service="event-processor-v3-langgraph")
tracer = Tracer(service="event-processor-v3-langgraph")
metrics = Metrics(namespace="AIGI_FIT", service="event-processor-v3-langgraph")

# Environment Variables
S3_BUCKET_NAME = os.environ['S3_BUCKET_NAME']
JOB_TABLE_NAME = os.environ['JOBS_TABLE_NAME']
PROMPTS_TABLE_NAME = os.environ['PROMPTS_TABLE_NAME']
SECRETS_NAME = os.environ['SECRETS_NAME']
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-1')
# AUDIT_LOG_TABLE = os.environ.get('AUDIT_LOG_TABLE')

from services.secrets_service import load_secrets_from_aws

# Global cache for secrets (loaded once per Lambda container)
_secrets_cache = None

# AWS Helpers
s3_helper = S3Helper(region_name=AWS_REGION)
dynamodb_helper = DynamoDBHelper(region_name=AWS_REGION)

#Decimal to int/float converter
from decimal import Decimal
def convert_decimal(obj):
    if isinstance(obj,Decimal):
        return int(obj) if obj % 1 == 0 else float(obj)
    raise TypeError

@tracer.capture_method
def parse_s3_url(s3_url: str) -> tuple[str, str]:
    """
    Parse S3 URL to extract bucket and key.
    
    Args:
        s3_url: S3 URL in format 's3://bucket-name/key/path'
    
    Returns:
        Tuple of (bucket_name, key)
    
    Raises:
        ValueError: If URL format is invalid
    """
    if not s3_url.startswith('s3://'):
        raise ValueError(f"Invalid S3 URL format: {s3_url}")
    
    # Remove s3:// prefix and split on first /
    path = s3_url[5:]  # Remove 's3://'
    parts = path.split('/', 1)
    
    if len(parts) != 2:
        raise ValueError(f"Invalid S3 URL format: {s3_url}")
    
    bucket = parts[0]
    key = parts[1]
    
    return bucket, key


@tracer.capture_method
def upload_result_to_s3(job_id: str, filename: str, result_data: Any) -> str:
    """
    Upload processing result to S3 output bucket.
    
    Args:
        job_id: Job identifier
        filename: Original filename (used for S3 key)
        result_data: Result dictionary to upload as JSON
    
    Returns:
        S3 URL in format 's3://bucket/outputs/job_id/filename.json'
    """
    try:
        # Generate S3 key
        s3_key = f"outputs/{job_id}/{filename}.json"
        
        # Convert result to JSON bytes
        json_bytes = json.dumps(result_data, ensure_ascii=False).encode('utf-8')
        
        # Upload to S3
        s3_helper.upload_file(
            bucket=S3_BUCKET_NAME,
            key=s3_key,
            data=json_bytes,
            content_type='application/json'
        )
        
        # Return S3 URL
        s3_url = f"s3://{S3_BUCKET_NAME}/{s3_key}"
        logger.info(f"Uploaded result to S3: {s3_url}")
        
        return s3_url
    
    except Exception as e:
        logger.error(f"Failed to upload result to S3: {str(e)}")
        raise


@tracer.capture_method
def download_result_from_s3(s3_url: str) -> Any:
    """
    Download and parse JSON result from S3.
    
    Args:
        s3_url: S3 URL in format 's3://bucket/key'
    
    Returns:
        Parsed JSON data as dictionary
    """
    try:
        bucket, key = parse_s3_url(s3_url)
        logger.info(f"Downloading result from S3: {s3_url}")

        # Download from S3
        json_bytes = s3_helper.download_file(bucket=bucket, key=key)
        
        # Parse JSON
        result_data = json.loads(json_bytes.decode('utf-8'))
        
        logger.info(f"Downloaded result from S3: {s3_url}")
        return result_data
    
    except Exception as e:
        logger.error(f"Failed to download result from S3: {str(e)}")
        raise


@tracer.capture_method
def extract_job_id_from_s3_key(s3_key: str) -> str:
    """
    Extract job_id from S3 object key.
    
    S3 key format: uploads/{job_id}/{filename}
    
    Args:
        s3_key: S3 object key from event
    
    Returns:
        job_id string
    """
    parts = s3_key.split('/')
    if len(parts) < 2:
        raise ValueError(f"Invalid S3 key format: {s3_key}")
    
    job_id = parts[1]
    logger.info("Extracted job_id from s3 key : %s",job_id)
    logger.info("Extracted job_id from S3 key", extra={
        "s3_key": s3_key,
        "job_id": job_id
    })
    return job_id


@tracer.capture_method
def find_file_index(job_id: str, filename: str) -> int:
    """
    Find the array index of a file in the files array.
    
    Args:
        job_id: Unique job identifier
        filename: Filename to search for
    
    Returns:
        Index of file in files array
        
    Raises:
        ValueError: If file not found in job
    """
    try:
        item = dynamodb_helper.get_item(
            table_name=JOB_TABLE_NAME,
            key={'job_id': job_id}
        )
        
        if not item:
            raise ValueError(f"Job {job_id} not found in DynamoDB")
        
        files = item.get('files', [])
        
        # Find file by filename
        for index, file in enumerate(files):
            if file.get('filename') == filename:
                logger.info("File index found", extra={
                    "job_id": job_id,
                    "file_name": filename,
                    "index": index
                })
                return index
        
        # File not found
        raise ValueError(f"File {filename} not found in job {job_id}")
        
    except ClientError as e:
        logger.exception("Error finding file index", extra={
            "job_id": job_id,
            "file_name": filename
        })
        raise


@tracer.capture_method
def update_file_status_atomic(
    job_id: str,
    file_index: int,
    status: str,
    entity_map: dict | None = None,
    **kwargs
) -> None:
    """
    Atomically update a single file's status and attributes in the files array.
    
    Args:
        job_id: Unique job identifier
        file_index: Index of file in files array
        status: New status (PENDING, PROCESSING, COMPLETED, FAILED)
        **kwargs: Additional fields to update
    """
    # Build update expression
    update_expr_parts = [
        f'files[{file_index}].#status = :status',
        'updated_at = :job_updated_at'
    ]
    expr_names = {'#status': 'status'}
    expr_values = {
        ':status': status,
        ':job_updated_at': datetime.utcnow().isoformat() + 'Z'
    }
    
    # if entity_map is not None:
    #     expr_names['#entity_map'] = 'entity_map'
    #     expr_values[':entity_map'] = entity_map
    #     update_expr_parts.append(f'files[{file_index}].#entity_map = :entity_map')

    # Add optional fields dynamically
    for key, value in kwargs.items():
        if value is not None:
            update_expr_parts.append(f'files[{file_index}].{key} = :{key}')
            expr_values[f':{key}'] = value
    
    update_expression = 'SET ' + ', '.join(update_expr_parts)
    
    try:
        dynamodb_helper.update_item(
            table_name=JOB_TABLE_NAME,
            key={'job_id': job_id},
            update_expression=update_expression,
            expression_values=expr_values,
            expression_names=expr_names
        )

        if status == "COMPLETED":
            metrics.add_metric("FilesProcessed", MetricUnit.Count, 1)
        elif status == "FAILED":
            metrics.add_metric("FilesFailed", MetricUnit.Count, 1)
        
        logger.info("File status updated atomically", extra={
            "job_id": job_id,
            "file_index": file_index,
            "status": status
        })
        metrics.add_metric(name="FileStatusUpdated", unit=MetricUnit.Count, value=1)
        
    except ClientError as e:
        logger.exception("Failed to update file status", extra={
            "job_id": job_id,
            "file_index": file_index,
            "status": status
        })
        raise


@tracer.capture_method
def check_and_finalize_job(job_id: str) -> None:
    """
    Check if all files in a job are completed/failed, and if so, compile final results.
    This function is called after each file completes to detect job completion.
    
    Race condition safe: Uses DynamoDB conditional expressions to ensure only ONE
    Lambda instance finalizes the job, even if multiple Lambdas check simultaneously.
    
    Args:
        job_id: Unique job identifier
    """
    try:
        # Get current job state
        job_item = dynamodb_helper.get_item(
            table_name=JOB_TABLE_NAME,
            key={'job_id': job_id}
        )
        
        if not job_item:
            logger.warning("Job not found during finalization check", extra={"job_id": job_id})
            return
        
        # Check current job status - skip if already finalized
        current_status = job_item.get('status', 'PENDING')
        if current_status in ['COMPLETED', 'FAILED']:
            logger.info("Job already finalized by another Lambda", extra={
                "job_id": job_id,
                "status": current_status
            })
            metrics.add_metric(name="JobAlreadyFinalized", unit=MetricUnit.Count, value=1)
            return
        
        # Get files array
        files = job_item.get('files', [])
        total_files = len(files)
        
        if total_files == 0:
            logger.warning("Job has no files", extra={"job_id": job_id})
            return
        
        # Count file statuses
        completed_count = sum(1 for f in files if f.get('status') == 'COMPLETED')
        failed_count = sum(1 for f in files if f.get('status') == 'FAILED')
        processing_count = sum(1 for f in files if f.get('status') == 'PROCESSING')
        pending_count = sum(1 for f in files if f.get('status') == 'PENDING')
        
        logger.info("Job completion check", extra={
            "job_id": job_id,
            "total_files": total_files,
            "completed": completed_count,
            "failed": failed_count,
            "processing": processing_count,
            "pending": pending_count
        })
        
        # Check if all files are in terminal state (COMPLETED or FAILED)
        files_finished = completed_count + failed_count
        
        if files_finished < total_files:
            logger.info("Job not yet complete - files still processing", extra={
                "job_id": job_id,
                "finished": files_finished,
                "total": total_files
            })
            metrics.add_metric(name="JobCompletionCheck", unit=MetricUnit.Count, value=1)
            return
        
        # All files finished - compile results and update job status
        logger.info("All files completed - finalizing job", extra={
            "job_id": job_id,
            "completed_files": completed_count,
            "failed_files": failed_count
        })
        
        # Compile final results
        final_result = compile_job_results(job_id, job_item)

        # Inject bu and version at the top of the response (stored in DynamoDB)
        input_schema = job_item.get('input_schema', {})
        if isinstance(final_result, dict):
            final_result = {
                'bu': input_schema.get('bu', ''),
                'version': input_schema.get('version', ''),
                **final_result
            }

        # Determine job status
        if failed_count == total_files:
            job_status = 'FAILED'
        else:
            job_status = 'COMPLETED'  # Even partial success = COMPLETED
        
        # Update job status atomically (race-safe)
        update_job_status_atomic(job_id, job_status, final_result)
        
        logger.info("Job finalized successfully", extra={
            "job_id": job_id,
            "final_status": job_status,
            "completed_files": completed_count,
            "failed_files": failed_count
        })
        metrics.add_metric(name="JobFinalized", unit=MetricUnit.Count, value=1)
        
    except Exception as e:
        logger.exception("Error during job finalization check", extra={"job_id": job_id})
        metrics.add_metric(name="JobFinalizationError", unit=MetricUnit.Count, value=1)
        # Don't raise - this is a best-effort check, shouldn't fail file processing


def _group_grids_by_document(flat_grids: list) -> list:
    """
    Transform a flat list of grid objects into the expected grouped-by-document format.

    Input:  [{"gridKey": "Grid1", "documentId": "Doc1", ...}, ...]
    Output: [{"documentId": "Doc1", "gridValues": [{"gridKey": "Grid1", ...}, ...]}, ...]
    """
    doc_order = []
    doc_map: Dict[str, list] = {}
    for grid_item in flat_grids:
        doc_id = grid_item.get("documentId", "")
        if doc_id not in doc_map:
            doc_map[doc_id] = []
            doc_order.append(doc_id)
        doc_map[doc_id].append(grid_item)
    return [{"documentId": doc_id, "gridValues": doc_map[doc_id]} for doc_id in doc_order]

@tracer.capture_method
def compile_job_results(job_id: str, job_item: Dict[str, Any]) -> Any:
    """
    Compile final results from all file results into aggregated structure.

    Routes processing based on 'version' parameter from input_schema:
    - Version 1: rawTextToLLM (text extraction with redaction) - WITH confidence scores
    - Version 2: imageToLLM (image-based extraction) - WITH confidence scores
    - Version 3: Payslip Brazil (grid-based extraction, stored in S3) - NO confidence scores
    - Version 4: Welcome Pack/AutoClassification - WITH confidence scores
    - Version 5: Classification Validation - WITH confidence scores
    - Version 6: Contract (standard text extraction) - NO confidence scores
    - Version 9: Playground (Extraction with Client Prompt)

    Supports two output scopes:
    - Parent scope (default): Aggregates all documents into single fieldValuesList
    - Child scope: Returns document-level results (document_list format)
    """
    logger.info("=" * 80)
    logger.info(f"[compile_job_results] STARTING COMPILATION FOR JOB: {job_id}")
    logger.info("=" * 80)

    # Get files and input schema
    files = job_item.get('files', [])
    logger.info(f"[compile_job_results] Retrieved {len(files)} files from job_item")
    logger.info(f"[compile_job_results] Files data: {files}")

    num_files = len(files)
    input_schema = job_item.get('input_schema', {})
    logger.info(f"[compile_job_results] Retrieved input_schema", extra={
        "input_schema_keys": list(input_schema.keys()) if input_schema else []
    })

    documents_list = input_schema.get("documentsList", [])

    document_name_to_id = {
        str(doc.get("documentName", "")): str(doc.get("documentId", ""))
        for doc in documents_list
        if isinstance(doc, dict) and doc.get("documentName")
    }

    def resolve_document_id(filename: str) -> str:
        mapped_id = document_name_to_id.get(filename)
        if mapped_id:
            return mapped_id
        return os.path.splitext(filename)[0] if filename else ""

    # Extract bu and version from input_schema
    bu = input_schema.get('bu', '')
    version = input_schema.get('version', '1')

    logger.info(f"[compile_job_results] Extracted parameters:", extra={
        "bu": bu,
        "version": version,
        "num_files": num_files
    })

    # Get scope settings
    fieldList_scope = input_schema.get('fieldList_scope', 'parent')
    gridList_scope = input_schema.get('gridList_scope', 'parent')
    client_prompt = input_schema.get('clientPrompt')
    document_context = input_schema.get('documentContext') or input_schema.get('document_context')

    logger.info(
        f"[compile_job_results] Configuration summary for job {job_id}:",
        extra={
            "job_id": job_id,
            "files": num_files,
            "version": version,
            "bu": bu,
            "fieldListScope": fieldList_scope,
            "gridListScope": gridList_scope,
            "has_client_prompt": bool(client_prompt),
            "has_document_context": bool(document_context)
        }
    )

    # ERROR CASE: No files
    if not files:
        logger.error(f"[compile_job_results] ❌ ERROR: No files found for job {job_id}")
        error_result = {
            "bu": bu,
            "version": version,
            "status": "failed",
            "error": "No files processed"
        }
        logger.info(f"[compile_job_results] Returning error result: {error_result}")
        return error_result

    # Playground Extraction with client_prompt
    if version == "9":
        logger.info(f"[compile_job_results] ROUTE: Playground Result Compilation")
        logger.info(f"[compile_job_results] clientPrompt: {client_prompt[:100]}...")
        logger.info(f"[compile_job_results] Retrieved {len(documents_list)} documents from documentsList")

        document_responses = []
        total_processing_time = 0

        for idx, file_data in enumerate(files):
            logger.info(f"[compile_job_results] Processing file {idx + 1}/{len(files)}")
            result_json = file_data.get("result_json")

            if not result_json:
                logger.warning(f"[compile_job_results] File {idx} has no result_json, skipping")
                continue

            logger.info(f"[compile_job_results] Parsing result_json for file {idx}")
            result = json.loads(result_json)
            final_response_wrapper = result.get("final_response", {})

            # Find the corresponding documentId and documentName for this file
            filename = file_data.get("filename")
            document_id = ""
            document_name = filename
            for doc in documents_list:
                if doc.get("documentName") == filename:
                    document_id = doc.get("documentId", "")
                    break

            document_responses.append({
                "documentId": document_id,
                "documentName": document_name,
                "final_response": final_response_wrapper
            })

            total_processing_time += file_data.get("processing_duration_ms", 0)
            logger.info(f"[compile_job_results] File {idx} processing time: {file_data.get('processing_duration_ms', 0)}ms")

        final_result = {
            "bu": bu,
            "version": version,
            "status": "success",
            "responses": document_responses,
            "processingTime": total_processing_time,
            "documentsList": documents_list
        }

        logger.info(f"[compile_job_results] ✅ Generic response compiled successfully", extra={
            "job_id": job_id,
            "bu": bu,
            "version": version,
            "processing_time": total_processing_time,
            "responses_count": len(document_responses)
        })
        logger.info(f"[compile_job_results] Final result: {final_result}")
        return final_result

    # VERSION 3: Payslip response is list-based and should be compiled directly.
    if str(version) == "3":
        logger.info(f"[compile_job_results] ROUTE: Version 3 payslip direct list compilation for job {job_id}")

        compiled_pages = []

        for idx, file_data in enumerate(files):
            filename = file_data.get('filename', f'file_{idx}')
            result_json = file_data.get('result_json')

            if not result_json:
                logger.warning(f"[compile_job_results] Payslip file {filename} missing result_json, skipping")
                continue

            try:
                if isinstance(result_json, str) and result_json.startswith('s3://'):
                    result = download_result_from_s3(result_json)
                elif isinstance(result_json, str):
                    result = json.loads(result_json)
                else:
                    result = result_json

                if isinstance(result, dict) and 'final_response' in result:
                    result = result['final_response']

                if isinstance(result, list):
                    compiled_pages.extend(result)
                    logger.info(
                        f"[compile_job_results] Added {len(result)} payslip page results from {filename}"
                    )
                elif isinstance(result, dict):
                    compiled_pages.append(result)
                    logger.info(
                        f"[compile_job_results] Added single payslip result object from {filename}"
                    )
                else:
                    logger.warning(
                        f"[compile_job_results] Unsupported payslip result type for {filename}: {type(result).__name__}"
                    )
            except Exception as e:
                logger.error(
                    f"[compile_job_results] Error compiling payslip result for {filename}",
                    extra={
                        "error": str(e),
                        "error_type": type(e).__name__
                    },
                    exc_info=True
                )

        logger.info(
            f"[compile_job_results] Compiled version 3 payslip result with {len(compiled_pages)} entries"
        )
        return compiled_pages

    # CHILD SCOPE - Document-level output
    if fieldList_scope == 'child' or gridList_scope == 'child':
        logger.info(f"[compile_job_results] 🔀 ROUTE: Child scope detected for job {job_id}")
        logger.info(f"[compile_job_results] Generating document-level output (document_list format)")

        document_list = []
        overall_status = "success"

        # Get field_list for field name mapping
        field_list = input_schema.get('fieldList', [])
        field_key_to_name = {f.get('fieldKey'): f.get('fieldName', f.get('fieldKey')) for f in field_list}

        # Process each file individually (single or multiple)
        for idx, file_data in enumerate(files):
            filename = file_data.get('filename', f'file_{idx}')
            logger.info(f"[compile_job_results] Processing file {idx + 1}/{num_files}: {filename}")

            result_json = file_data.get('result_json')
            if not result_json:
                logger.warning(f"[compile_job_results] ⚠️ File {filename} missing result_json, skipping")
                overall_status = "partial_success"
                continue

            try:
                logger.info(f"[compile_job_results] Parsing result_json for {filename}...")

                # Handle S3 URL, JSON string, or dict
                if isinstance(result_json, str) and result_json.startswith('s3://'):
                    logger.info(f"[compile_job_results] Downloading from S3: {result_json}")
                    result = download_result_from_s3(result_json)
                elif isinstance(result_json, str):
                    result = json.loads(result_json)
                else:
                    result = result_json

                logger.info(f"[compile_job_results] Parsed result structure for {filename}:", extra={
                    "has_final_response": 'final_response' in result if isinstance(result, dict) else False,
                    "result_keys": list(result.keys()) if isinstance(result, dict) else "not_a_dict"
                })

                # ✅ Extract the actual response (handle nested final_response)
                if 'final_response' in result:
                    logger.info(f"[compile_job_results] 🔓 Unwrapping 'final_response' wrapper for {filename}")
                    result = result['final_response']
                    logger.info(f"[compile_job_results] Unwrapped result keys: {list(result.keys()) if isinstance(result, dict) else 'not_a_dict'}")
                else:
                    logger.info(f"[compile_job_results] No 'final_response' wrapper found in {filename}")

                # Skip failed results
                if result.get('status') in ['failed', 'error']:
                    logger.warning(f"[compile_job_results] ⚠️ Skipping failed file: {filename} (status: {result.get('status')})")
                    overall_status = "partial_success"
                    continue

                # Get extracted data (support multiple key names)
                extracted_data = (
                    result.get('extractedData') or 
                    result.get('extractedFields') or 
                    result.get('fieldValuesList') or 
                    {}
                )

                logger.info(f"[compile_job_results] Extracted data type for {filename}: {type(extracted_data).__name__}")

                # Only get global_confidence if extracted_data is a dict
                if isinstance(extracted_data, dict):
                    global_confidence = (
                        extracted_data.get('confidence_score') or 
                        extracted_data.get('confidenceScore') or 
                        result.get('confidence_score') or
                        result.get('confidenceScore') or 
                        ""
                    )
                else:
                    # For list-based, set global_confidence to "" or handle differently if needed
                    global_confidence = ""
                # Build field_value_list for this document
                field_values = []

                # Handle extractedData/extractedFields format (dict of key-value pairs)
                if isinstance(extracted_data, dict):
                    logger.info(f"[compile_job_results] Processing dict format with {len(extracted_data)} fields")

                    for key, value in extracted_data.items():
                        # Skip confidence score fields
                        if key in ["confidence_score", "confidenceScore"]:
                            continue

                        # Extract field value and metadata
                        if isinstance(value, dict):
                            retrieved_value = value.get("retrievedValue", value.get("value", value.get("text", "NA")))
                            confidence_score = value.get("confidenceScore", value.get("confidence", global_confidence))
                            page_number = value.get("pageNumber", value.get("page_number", "1"))
                            section_name = value.get("sectionName", value.get("section_name", ""))
                        else:
                            retrieved_value = value
                            confidence_score = global_confidence
                            page_number = "1"
                            section_name = ""

                        # Format confidence score
                        if isinstance(confidence_score, (int, float, Decimal)):
                            confidence_score = f"{float(confidence_score):.2f}"
                        elif confidence_score in [None, "NA"]:
                            confidence_score = ""
                        else:
                            confidence_score = str(confidence_score)

                        # Build field value object
                        field_value_obj = {
                            "documentId": resolve_document_id(filename),
                            "retrievedValue": retrieved_value,
                            "pageNumber": str(page_number) if page_number is not None else "",
                            "sectionName": str(section_name) if section_name is not None else ""
                        }

                        # ✅ Only add confidenceScore for version 1 , 2 , 4 , 5
                        if version in ["1", "2" , "4" , "5"]:
                            field_value_obj["confidenceScore"] = confidence_score

                        field_values.append({
                            "fieldKey": key,
                            "fieldName": field_key_to_name.get(key, key),
                            "fieldValues": [field_value_obj]
                        })
                elif isinstance(extracted_data, list):
                    logger.info(f"[compile_job_results] Processing fieldValuesList format with {len(extracted_data)} fields")

                    for field_item in extracted_data:
                        if not isinstance(field_item, dict):
                            logger.warning(
                                f"[compile_job_results] Skipping invalid field item for {filename}: expected dict, got {type(field_item).__name__}"
                            )
                            continue

                        field_key = field_item.get("fieldKey")
                        if not field_key:
                            logger.warning(f"[compile_job_results] Skipping field item without fieldKey for {filename}")
                            continue

                        normalized_field_values = []
                        for field_value in field_item.get("fieldValues", []):
                            if not isinstance(field_value, dict):
                                continue

                            normalized_field_value = {
                                "documentId": field_value.get("documentId") or resolve_document_id(filename),
                                "retrievedValue": field_value.get("retrievedValue", "NA"),
                                "pageNumber": str(field_value.get("pageNumber", "")) if field_value.get("pageNumber") is not None else "",
                                "sectionName": str(field_value.get("sectionName", "")) if field_value.get("sectionName") is not None else ""
                            }

                            if version in ["1", "2", "4", "5"]:
                                confidence_score = field_value.get("confidenceScore", "")
                                if isinstance(confidence_score, (int, float, Decimal)):
                                    confidence_score = f"{float(confidence_score):.2f}"
                                elif confidence_score in [None, "NA"]:
                                    confidence_score = ""
                                else:
                                    confidence_score = str(confidence_score)
                                normalized_field_value["confidenceScore"] = confidence_score

                            normalized_field_values.append(normalized_field_value)

                        field_values.append({
                            "fieldKey": field_key,
                            "fieldName": field_item.get("fieldName", field_key_to_name.get(field_key, field_key)),
                            "fieldValues": normalized_field_values
                        })
                else:
                    logger.warning(
                        f"[compile_job_results] Unsupported extracted data type for {filename}: {type(extracted_data).__name__}"
                    )

                # Get document info
                document_id = resolve_document_id(filename)
                document_name = filename

                doc = {
                    "documentId": document_id,
                    "documentName": document_name,
                    "field_value_list": field_values,
                }
                if "gridValuesList" in result and result["gridValuesList"]:
                    doc["gridValuesList"] = result["gridValuesList"]
                document_list.append(doc)

                logger.info(f"[compile_job_results] Added document to list: {document_id}")

            except json.JSONDecodeError as e:
                logger.error(f"[compile_job_results] ❌ JSON parse error for file {filename}", extra={
                    "error": str(e)
                })
                overall_status = "partial_success"
            except Exception as e:
                logger.error(f"[compile_job_results] ❌ Error processing file {filename}", extra={
                    "error": str(e),
                    "error_type": type(e).__name__
                }, exc_info=True)
                overall_status = "partial_success"

        # Build final result
        final_result = {
            "bu": bu,
            "version": version,
            "status": overall_status,
            "document_list": document_list
        }

        logger.info(
            f"[compile_job_results] ✅ Compiled child-scope result for job {job_id}:",
            extra={
                "job_id": job_id,
                "total_documents": len(document_list),
                "overall_status": overall_status,
                "bu": bu,
                "version": version
            }
        )
        logger.info(f"[compile_job_results] Final child-scope result: {final_result}")
        return final_result

    # PARENT SCOPE - Aggregate all files (single or multiple)
    logger.info(f"[compile_job_results] 🔀 ROUTE: Parent scope aggregation for job {job_id}")
    logger.info(f"[compile_job_results] Aggregating {num_files} files for version {version}")
    
    # Get field_list for field name mapping
    field_list = input_schema.get('fieldList', [])
    field_key_to_name = {f.get('fieldKey'): f.get('fieldName', f.get('fieldKey')) for f in field_list}
    
    # Initialize aggregation containers
    results = []  # ✅ Collect all document results first (for pivoting)
    statuses = set()
    
    logger.info(f"[compile_job_results] Initialized aggregation containers")
    
    # ========================================================================
    # Step 1: Collect results from all files
    # ========================================================================
    for idx, file_data in enumerate(files):
        filename = file_data.get('filename', f'file_{idx}')
        logger.info(f"[compile_job_results] Processing file {idx + 1}/{num_files}: {filename}")
        
        result_json = file_data.get('result_json')
        
        logger.info(f"[compile_job_results] Retrieved result_json for file {idx}", extra={
            "has_result_json": bool(result_json),
            "result_json_preview": str(result_json)[:500] if result_json else "None"
        })
        if not result_json:
            logger.warning(f"[compile_job_results] ⚠️ File {idx} ({filename}) has no result_json, skipping")
            continue
        
        try:
            logger.info(f"[compile_job_results] Processing result_json for file {idx}...")
            
            # Handle S3 URL, JSON string, or dict
            if isinstance(result_json, str) and result_json.startswith('s3://'):
                logger.info(f"[compile_job_results] Downloading result from S3 for file {idx}: {result_json}")
                result = download_result_from_s3(result_json)
            elif isinstance(result_json, str):
                logger.info(f"[compile_job_results] Parsing JSON string for file {idx}")
                result = json.loads(result_json)
            else:
                logger.info(f"[compile_job_results] Using result_json as-is (already dict)")
                result = result_json
            logger.info("")
            
            
            logger.info(f"[compile_job_results] Result structure before unwrapping:", extra={
                "file_idx": idx,
                "document_name": filename,
                "result_type": type(result).__name__,
                "result_keys": list(result.keys()) if isinstance(result, dict) else "not_a_dict",
                "has_final_response": 'final_response' in result if isinstance(result, dict) else False
            })
            
            # ✅ Extract final_response wrapper if present
            if 'final_response' in result:
                logger.info(f"[compile_job_results] 🔓 Unwrapping 'final_response' wrapper for file {idx} ({filename})")
                logger.info(f"[compile_job_results] BEFORE unwrap - keys: {list(result.keys())}")
                result = result['final_response']
                logger.info(f"[compile_job_results] ✅ Successfully unwrapped final_response for file {idx}")
                logger.info(f"[compile_job_results] AFTER unwrap - keys: {list(result.keys()) if isinstance(result, dict) else 'not_a_dict'}")
            else:
                logger.info(f"[compile_job_results] No 'final_response' wrapper found for file {idx}, using result as-is")
            
            # Skip failed results
            if result.get('status') in ['failed', 'error'] or result.get('errorType'):
                logger.warning(f"[compile_job_results] ⚠️ Skipping failed result from file {idx} ({filename})", extra={
                    "status": result.get('status'),
                    "error_type": result.get('errorType'),
                    "error": result.get('error')
                })
                statuses.add('failed')
                continue
            
            # Track status
            statuses.add(result.get('status', 'success'))
            
            # ✅ Extract extractedData/extractedFields (RAW format from LLM)
            extracted_data = (
                result.get('extractedData') or 
                result.get('extractedFields') or 
                result.get('fieldValuesList') or 
                {}
            )
            
            # ✅ Build document result object for pivoting
            doc_result = {
                "documentId": resolve_document_id(filename),
                "extractedFields": extracted_data,
                "sectionName": result.get("sectionName", ""),
                "gridValuesList": result.get("gridValuesList", [])
            }

            results.append(doc_result)
            logger.info(f"[compile_job_results] Added document result: {doc_result['documentId']}")
            
        except Exception as e:
            logger.error(f"[compile_job_results] ❌ Error processing file {idx} ({filename})", extra={
                "error": str(e),
                "error_type": type(e).__name__
            }, exc_info=True)
            statuses.add('failed')
    
    logger.info(f"[compile_job_results] Collected {len(results)} document results")
    
    # ========================================================================
    # Step 2: PIVOT - Aggregate by fieldKey across all documents
    # ========================================================================
    logger.info(f"[compile_job_results] 🔄 Pivoting results by fieldKey for version {version}...")

    all_field_values_lists = []
    dict_based_results = []

    for doc in results:
        # If extractedFields is a list, collect all entries
        if isinstance(doc.get('extractedFields'), list):
            all_field_values_lists.extend(doc['extractedFields'])
        # If extractedFields is a dict, collect for aggregation
            logger.info(f"[compile_job_results] count of all_field_values_lists:{len(all_field_values_lists)}", extra={"documentId": doc.get("documentId")})
        elif isinstance(doc.get('extractedFields'), dict):
            dict_based_results.append({
                "documentId": doc.get("documentId"),
                "extractedFields": doc["extractedFields"]
            })
            logger.info(f"[compile_job_results] count of all_field_values_lists:{len(dict_based_results)}", extra={"documentId": doc.get("documentId")})

     # Contract: aggregate fieldValuesList
    field_map = {}
    final_field_values_list=[]
    if all_field_values_lists and all_field_values_lists not in [None, []]:
        try:
            for field_item in all_field_values_lists:
                field_key = field_item.get('fieldKey')
                field_name = field_item.get('fieldName', field_key)  # Default to fieldKey if missing
                field_values = field_item.get('fieldValues', [])
                logger.info(f"[compile_job_results] field_values: {field_values}")
                # if version != "1":
                #     field_values = [
                #         {k: v for k, v in fv.items() if k != "confidenceScore"}
                #         for fv in field_values
                #     ]

                if field_key not in field_map:
                    field_map[field_key] = {
                        "fieldName": field_name,
                        "fieldValues": []
                    }
                # Add all fieldValues from this document
                field_map[field_key]["fieldValues"].extend(field_values)
        except json.JSONDecodeError as e:
            logger.error("Failed to parse result_json", extra={
                "job_id": job_id,
                "file_name": file_data.get('filename'),
                "error": str(e)
            })
        
        # Convert field_map to final structure
        final_field_values_list = [
            {
                "fieldKey": field_key,
                "fieldName": field_data["fieldName"],  # ✅ Add fieldName
                "fieldValues": field_data["fieldValues"]
            }
            for field_key, field_data in field_map.items()
        ]
        logger.info(f"[compile_job_results] final_field_values_list: {final_field_values_list}")
    # all_field_values_lists = []
    # for doc in results:
    #      # If fieldValuesList is a list, collect it
    #     if isinstance(doc.get('fieldValuesList'), list):
    #         all_field_values_lists.extend(doc['fieldValuesList'])
    #     # If extractedData is a dict, collect for aggregation
    #     elif isinstance(result.get('extractedData'), dict):
    #         all_field_values_lists.append(result.get('extractedData'))
    #     # Guard: skip if "extractedFields" is missing or None
    #     logger.info(f"[compile_job_results] Collected field values: {all_field_values_lists}")
    #     if (
    #         "extractedFields" not in doc
    #         or not doc["extractedFields"]
    #         or not isinstance(doc["extractedFields"], dict)
    #         ):
    #         logger.warning(f"Skipping document {doc.get('documentId', 'unknown')} - 'extractedFields' missing or not a dict")
    #         continue
    #     # Get global confidence for this document
    #     global_confidence = doc["extractedFields"].get("confidence_score", 
    #                         doc["extractedFields"].get("confidenceScore", ""))
    if dict_based_results and isinstance(dict_based_results, list) and dict_based_results not in [None, []]:
        for doc in dict_based_results:
            extracted_fields = doc["extractedFields"]
            document_id = doc["documentId"]
            global_confidence = extracted_fields.get("confidence_score", extracted_fields.get("confidenceScore", ""))
            # Iterate through all fields in this document
            for field_key, value in doc["extractedFields"].items():
                # Skip confidence score fields
                if field_key in ["confidence_score", "confidenceScore"]:
                    continue
                
                # Extract field metadata
                if isinstance(value, dict):
                    retrieved_value = value.get("retrievedValue", value.get("value", value.get("text", "NA")))
                    confidence_score = value.get("confidenceScore", value.get("confidence", global_confidence))
                    page_number = value.get("pageNumber", value.get("page_number", "1"))
                    section_name = value.get("sectionName", value.get("section_name", doc.get("sectionName", "")))
                else:
                    retrieved_value = value
                    confidence_score = global_confidence
                    page_number = "1"
                    section_name = doc.get("sectionName", "")
                
                # Format confidence score
                if isinstance(confidence_score, (int, float, Decimal)):
                    confidence_score = f"{float(confidence_score):.2f}"
                elif confidence_score in [None, "NA"]:
                    confidence_score = ""
                else:
                    confidence_score = str(confidence_score)
                
                # ✅ PIVOT OPERATION: Add to field_map
                if field_key not in field_map:
                    field_map[field_key] = []
                
                # Build field value object
                field_value_obj = {
                    "documentId": doc["documentId"],
                    "retrievedValue": retrieved_value,
                    "pageNumber": str(page_number) if page_number is not None else "",
                    "sectionName": str(section_name) if section_name is not None else ""
                }
                
                # ✅ Only add confidenceScore for version 1 , 2 , 4 , 5
                if version in ["1", "2", "4", "5"]:
                    field_value_obj["confidenceScore"] = confidence_score
                
                field_map[field_key].append(field_value_obj)
        final_field_values_list = [
            {
                "fieldKey": field_key,
                "fieldName": field_key_to_name.get(field_key, field_key),
                "fieldValues": field_values
            }
            for field_key, field_values in field_map.items()
        ]        
    
    logger.info(f"[compile_job_results] Pivoted into {len(field_map)} unique fields")
    
    # ========================================================================
    # Step 3: Build final aggregated_field_values_list
    # ========================================================================
    # final_field_values_list = [
    #     {
    #         "fieldKey": field_key,
    #         "fieldName": field_key_to_name.get(field_key, field_key),
    #         "fieldValues": field_values
    #     }
    #     for field_key, field_values in field_map.items()
    # ]

    logger.info(f"[compile_job_results] Built fieldValuesList with {len(final_field_values_list)} fields",
                extra={"final_field_values_list": final_field_values_list})

    # Aggregate gridValuesList across all documents
    all_grid_values = []
    for doc in results:
        all_grid_values.extend(doc.get("gridValuesList", []))

    logger.info(f"[compile_job_results] Aggregated gridValuesList with {len(all_grid_values)} items: {all_grid_values}")
    # ========================================================================
    # Step 4: Determine final status
    # ========================================================================
    if len(statuses) == 0:
        overall_status = "success"
    elif len(statuses) == 1:
        overall_status = list(statuses)[0]
    else:
        overall_status = "mixed"  # ✅ Use "mixed" not "partial_success"
    
    logger.info(f"[compile_job_results] Final status determined: {overall_status} (from {len(statuses)} unique statuses)")
    
    # ========================================================================
    # ROUTE BASED ON VERSION - Return appropriate response structure
    # ========================================================================
    logger.info(f"[compile_job_results] Routing to version-specific handler: version={version}")
    
    # ========================================================================
    # VERSION 1: rawTextToLLM - ONLY fieldValuesList (WITH confidence scores)
    # ========================================================================
    if version == "1":
        logger.info(f"[compile_job_results]  VERSION 1: rawTextToLLM (text extraction)")
        
        compiled_result = {
            "bu": bu,
            "version": version,
            "status": overall_status,
            "fieldValuesList": final_field_values_list
        }
        if all_grid_values:
            compiled_result["gridValuesList"] = _group_grids_by_document(all_grid_values)
        logger.info(f"[compile_job_results] ✅ Compiled VERSION 1 result", extra={
            "job_id": job_id,
            "bu": bu,
            "version": version,
            "fields_count": len(final_field_values_list),
            "status": overall_status
        })
        logger.info(f"[compile_job_results] Final result: {compiled_result}")
        return compiled_result
    
    # ========================================================================
    # VERSION 2: imageToLLM - ONLY fieldValuesList (WITH confidence scores)
    # ========================================================================
    elif version == "2":
        logger.info(f"[compile_job_results]  VERSION 2: imageToLLM (image extraction)")
        
        compiled_result = {
            "bu": bu,
            "version": version,
            "status": overall_status,
            "fieldValuesList": final_field_values_list
        }
        if all_grid_values:
            compiled_result["gridValuesList"] = _group_grids_by_document(all_grid_values)
        logger.info(f"[compile_job_results]  gridValuesList values: {compiled_result.get('gridValuesList', [])}")
        logger.info(f"[compile_job_results] ✅ Compiled VERSION 2 result", extra={
            "job_id": job_id,
            "bu": bu,
            "version": version,
            "fields_count": len(final_field_values_list),
            "status": overall_status
        })
        logger.info(f"[compile_job_results] Final result: {compiled_result}")
        return compiled_result
    
    # ========================================================================
    # VERSION 3: Payslip Brazil - Should NOT aggregate (stored in S3)
    # ========================================================================
    elif version == "3":
        logger.warning(
            f"[compile_job_results] ⚠️ VERSION 3: Payslip Brazil - This should store in S3, not aggregate!",
            extra={
                "job_id": job_id,
                "message": "Payslip workflow should not reach compile_job_results - results should be in S3"
            }
        )
        
        # Fallback: Return aggregated data (should not happen in normal flow)
        fallback_result = {
            "bu": bu,
            "version": version,
            "status": overall_status,
            "fieldValuesList": final_field_values_list
        }
        if all_grid_values:
            fallback_result["gridValuesList"] = _group_grids_by_document(all_grid_values)
        logger.warning(f"[compile_job_results] Returning fallback aggregation for payslip (v3)")
        return fallback_result
    
    # ========================================================================
    # VERSION 4: Welcome Pack / AutoClassification withconfidence scores
    # ========================================================================
    elif version == "4":
        logger.info(f"[compile_job_results] 📦 VERSION 4: Welcome Pack / AutoClassification")
        
        # Aggregate documentsList, classification_method, and total_processing_time from all files
        aggregated_documents_list = []
        classification_methods = set()
        total_processing_time = 0
        statuses_v4 = set()
        
        for idx, file_data in enumerate(files):
            result_json = file_data.get('result_json')
            if not result_json:
                continue
            
            try:
                # Parse result
                if isinstance(result_json, str) and result_json.startswith('s3://'):
                    result = download_result_from_s3(result_json)
                elif isinstance(result_json, str):
                    result = json.loads(result_json)
                else:
                    result = result_json
                
                # Unwrap final_response
                if 'final_response' in result:
                    result = result['final_response']
                
                # Extract documentsList
                if (isinstance(result, dict) and 
                    'documentsList' in result and 
                    isinstance(result['documentsList'], list)):
                    aggregated_documents_list.extend(result['documentsList'])
                    
                    # Extract metadata
                    classification_method = result.get("classification_method", "direct keyword")
                    processing_time = result.get("total_processing_time_ms", 0)
                    status = result.get("status", "success")
                    
                    classification_methods.add(classification_method)
                    total_processing_time += processing_time
                    statuses_v4.add(status)
                    
                    logger.info(f"[compile_job_results] File {idx} v4 metadata: method={classification_method}, time={processing_time}ms")
                
            except Exception as e:
                logger.error(f"[compile_job_results] Error extracting v4 data from file {idx}: {str(e)}")
        
        # Determine final status
        if len(statuses_v4) == 0:
            final_status = overall_status
        elif len(statuses_v4) == 1:
            final_status = list(statuses_v4)[0]
        else:
            final_status = "mixed"
        
        compiled_result = {
            "bu": bu,
            "version": version,
            "documentsList": aggregated_documents_list,
            "status": final_status,
            "classification_method": ", ".join(sorted(classification_methods)) if classification_methods else "direct keyword",
            "total_processing_time_ms": total_processing_time
        }
        
        logger.info(f"[compile_job_results] ✅ Compiled Welcome Pack (v4) result", extra={
            "job_id": job_id,
            "documents_count": len(aggregated_documents_list),
            "status": final_status,
            "classification_method": compiled_result["classification_method"],
            "total_processing_time_ms": total_processing_time
        })
        logger.info(f"[compile_job_results] Final result: {compiled_result}")
        return compiled_result
    
    # ========================================================================
    # VERSION 5: Classification Validation with confidence scores
    # ========================================================================
    elif version == "5":
        logger.info(f"[compile_job_results] ✅ VERSION 5: Classification Validation")
        
        # Aggregate documentsList and total_processing_time from all files
        aggregated_documents_list = []
        total_processing_time = 0
        statuses_v5 = set()
        
        for idx, file_data in enumerate(files):
            result_json = file_data.get('result_json')
            if not result_json:
                continue
            
            try:
                # Parse result
                if isinstance(result_json, str) and result_json.startswith('s3://'):
                    result = download_result_from_s3(result_json)
                elif isinstance(result_json, str):
                    result = json.loads(result_json)
                else:
                    result = result_json
                
                # Unwrap final_response
                if 'final_response' in result:
                    result = result['final_response']
                
                # Extract documentsList
                if (isinstance(result, dict) and 
                    'documentsList' in result and 
                    isinstance(result['documentsList'], list)):
                    aggregated_documents_list.extend(result['documentsList'])
                    
                    # Extract metadata
                    processing_time = result.get("total_processing_time_ms", 0)
                    status = result.get("status", "success")
                    
                    total_processing_time += processing_time
                    statuses_v5.add(status)
                    
                    logger.info(f"[compile_job_results] File {idx} v5 metadata: time={processing_time}ms, status={status}")
                
            except Exception as e:
                logger.error(f"[compile_job_results] Error extracting v5 data from file {idx}: {str(e)}")
        
        # Determine final status
        if len(statuses_v5) == 0:
            final_status = overall_status
        elif len(statuses_v5) == 1:
            final_status = list(statuses_v5)[0]
        else:
            final_status = "mixed"
        
        compiled_result = {
            "bu": bu,
            "version": version,
            "documentsList": aggregated_documents_list,
            "status": final_status,
            "total_processing_time_ms": total_processing_time
        }
        
        logger.info(f"[compile_job_results] ✅ Compiled Classification Validation (v5) result", extra={
            "job_id": job_id,
            "documents_count": len(aggregated_documents_list),
            "status": final_status,
            "total_processing_time_ms": total_processing_time
        })
        logger.info(f"[compile_job_results] Final result: {compiled_result}")
        return compiled_result
    
    # ========================================================================
    # VERSION 6: Contract - ONLY fieldValuesList (NO confidence scores)
    # ========================================================================
    elif version == "6":
        logger.info(f"[compile_job_results] 📄 VERSION 6: Contract (standard text extraction)")
        
        compiled_result = {
            "bu": bu,
            "version": version,
            "status": overall_status,
            "fieldValuesList": final_field_values_list
        }
        if all_grid_values:
            compiled_result["gridValuesList"] = _group_grids_by_document(all_grid_values)
        logger.info(f"[compile_job_results] ✅ Compiled VERSION 6 result", extra={
            "job_id": job_id,
            "bu": bu,
            "version": version,
            "fields_count": len(final_field_values_list),
            "status": overall_status
        })
        logger.info(f"[compile_job_results] Final result: {compiled_result}")
        return compiled_result
    
    # ========================================================================
    # VERSION 2e: Large-PDF ImageToLLM - same output shape as version 2
    # ========================================================================
    elif version == "2e":
        logger.info(f"[compile_job_results] VERSION 2e: Large-PDF imageToLLM (v2e)")

        compiled_result = {
            "bu": bu,
            "version": version,
            "status": overall_status,
            "fieldValuesList": final_field_values_list
        }
        if all_grid_values:
            compiled_result["gridValuesList"] = _group_grids_by_document(all_grid_values)
        logger.info(f"[compile_job_results] Compiled VERSION 2e result", extra={
            "job_id": job_id,
            "bu": bu,
            "version": version,
            "fields_count": len(final_field_values_list),
            "status": overall_status
        })
        logger.info(f"[compile_job_results] Final result: {compiled_result}")
        return compiled_result

    # ========================================================================
    # UNKNOWN VERSION: Default aggregation (fallback)
    # ========================================================================
    else:
        logger.warning(
            f"[compile_job_results] ⚠️ UNKNOWN VERSION '{version}' - Using default aggregation",
            extra={
                "job_id": job_id,
                "version": version,
                "message": "This version is not explicitly handled, using fallback logic"
            }
        )
        
        fallback_result = {
            "bu": bu,
            "version": version,
            "status": overall_status,
            "fieldValuesList": final_field_values_list
        }
        
        logger.info(f"[compile_job_results] ✅ Compiled default aggregation for unknown version {version}")
        logger.info(f"[compile_job_results] Final result: {fallback_result}")
        return fallback_result
        
@tracer.capture_method
def update_job_status_atomic(
    job_id: str,
    status: str,
    final_result: Dict[str, Any]
) -> None:
    """
    Atomically update job status with final compiled results.
    
    Uses conditional expression to prevent race conditions when multiple
    Lambdas try to finalize the job simultaneously.
    
    For payslip jobs: uploads final_result to S3 and stores S3 URL.
    For other jobs: stores JSON string in DynamoDB.
    
    Args:
        job_id: Unique job identifier
        status: Final job status (COMPLETED or FAILED)
        final_result: Compiled result dictionary
    """
    try:
        # Detect if this is a payslip result (array format or has gridValuesList)
        is_payslip = False
        if isinstance(final_result, list):
            is_payslip = True
        elif isinstance(final_result, dict) and final_result.get('gridValuesList'):
            is_payslip = True
        
        # For payslip: upload to S3 and store URL
        # For others: store JSON string in DynamoDB
        if is_payslip:
            logger.info(f"Payslip job finalized - uploading final result to S3 for job {job_id}")
            s3_url = upload_result_to_s3(job_id, "final_result", final_result)
            final_result_json = s3_url
            logger.info(f"Payslip final result stored in S3: {s3_url}")
        else:
            # Non-payslip: store JSON string in DynamoDB
            final_result_json = json.dumps(final_result, ensure_ascii=False,default=convert_decimal)
            logger.info(f"Non-payslip final result stored in DynamoDB for job {job_id}")
        
        # Current timestamp
        timestamp = datetime.utcnow().isoformat() + 'Z'
          # Build update expression
        update_expression = (
            'SET #status = :status, '
            'final_result = :final_result, '
            'updated_at = :updated_at, '
            'completed_at = :completed_at'
        )
        
        expression_attribute_names = {
            '#status': 'status'
        }
        
        expression_attribute_values = {
            ':status': status,
            ':final_result': final_result_json,
            ':updated_at': timestamp,
            ':completed_at': timestamp
        }
        
        # Conditional expression - only update if status is NOT already COMPLETED/FAILED
        # This prevents race condition where multiple Lambdas try to finalize
        condition_expression = (
            'attribute_exists(job_id) AND '
            '(#status <> :completed AND #status <> :failed)'
        )
        
        # Add COMPLETED and FAILED to expression values
        expression_attribute_values[':completed'] = 'COMPLETED'
        expression_attribute_values[':failed'] = 'FAILED'
        
        # Perform conditional update
        dynamodb_helper.update_item(
            table_name=JOB_TABLE_NAME,
            key={'job_id': job_id},
            update_expression=update_expression,
            expression_values=expression_attribute_values,
            expression_names=expression_attribute_names,
            condition_expression=condition_expression
        )
        
        logger.info("Job status updated successfully", extra={
            "job_id": job_id,
            "status": status
        })
        metrics.add_metric(name="JobStatusUpdated", unit=MetricUnit.Count, value=1)
        
    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code')
        
        if error_code == 'ConditionalCheckFailedException':
            # Another Lambda already updated the job - this is expected
            logger.info("Job already finalized by another Lambda instance", extra={
                "job_id": job_id
            })
            metrics.add_metric(name="ConditionalUpdateConflict", unit=MetricUnit.Count, value=1)
        else:
            # Unexpected error
            logger.exception("Failed to update job status", extra={
                "job_id": job_id,
                "status": status
            })
            metrics.add_metric(name="JobStatusUpdateFailed", unit=MetricUnit.Count, value=1)
            raise


@tracer.capture_method
def find_document_id_by_filename(request: ProcessingRequest, filename: str) -> str:
    """
    Find document ID from documentsList by matching filename to documentName or documentURL.
    
    Logic:
    - Search documentsList for a document where documentName matches filename
    - If found, return its documentId
    - Otherwise, return empty string ""
    
    Args:
        request: Parsed ProcessingRequest with documentsList
        filename: Current filename being processed
    
    Returns:
        documentId matching the filename, or empty string if not found
    """
    logger.info("Finding document ID for filename", extra={
        "file_name": filename,
        "documents_count": len(request.documentsList) if request.documentsList else 0
    })
    
    # Check if documentsList exists and has documents
    if not request.documentsList or len(request.documentsList) == 0:
        logger.warning("❌ No documents in documentsList - returning empty string")
        return ""
    
    # Search for matching document by filename
    for doc in request.documentsList:
        doc_name = doc.documentName if hasattr(doc, 'documentName') else None
        
        if doc_name == filename:
            doc_id = doc.documentId if hasattr(doc, 'documentId') else ""
            logger.info(f"✅ Found matching document: '{doc_name}' → documentId: '{doc_id}'")
            return doc_id
    
    # No match found - log warning and return empty string
    logger.warning(f"❌ No document found matching file_name '{filename}' - returning empty string")
    return ""


@tracer.capture_method
async def process_document(
    s3_bucket: str,
    s3_key: str,
    filename: str,
    job_id: str,
    input_schema: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Main document processing pipeline using LangGraph state machine.
    
    Steps (orchestrated by LangGraph):
    1. extract_text_node - Extract text from S3 document
    2. redact_pii_node - Redact PII using Gateway service
    3. extract_fields_node - Extract fields using LLM
    4. unmask_values_node - Unmask redacted values
    5. format_response_node - Format final ExtractionResponse
    
    Args:
        s3_bucket: S3 bucket name
        s3_key: S3 object key
        filename: Original filename
        job_id: Job identifier
        input_schema: Input schema with field definitions
    
    Returns:
        Processing result dictionary with ExtractionResponse structure
    """
    try:        # Parse input schema
        request = ProcessingRequest(**input_schema)
        logger.info("Input schema for default extraction", extra={
            "input_schema": input_schema
        })
        logger.info("request", extra={
            "request": request
        })
        # Find correct document ID by matching filename to documentURL
        document_id = find_document_id_by_filename(request, filename)

        #Extract version from input schema for routing
        version = input_schema.get("version", "1")
        logger.info("Version for file routing : %s",version)

        # Extract file categorization
        file_categorization = None
        for doc in request.documentsList:
            if doc.documentName == filename:
                file_categorization = doc.file_category  # property from DocumentItem
                break
        logger.info(
            f"Document '{filename}' has categorization '{file_categorization}'",
            extra={"file_name": filename, "file_categorization": file_categorization}
        )
         # Validate and normalize
        if file_categorization and isinstance(file_categorization, str):
            file_categorization = file_categorization.strip().lower()
            if not file_categorization:  # Empty after strip
                file_categorization = None
        else:
            file_categorization = None

        # logger.info("Document has categorization",extra={"filename": filename, "file_categorization": file_categorization})

        # Extract requestIdentifier from input_schema (use empty string if not provided)
        request_identifier = request.requestIdentifier or ""
        
        # NEW FORMAT: Extract version and bu
        version = getattr(request, 'version', None)
        bu = getattr(request, 'bu', None)
        
        fieldListLanguageCode = getattr(request, 'fieldListLanguageCode', None)
        # Extract outputFormat (NEW format - optional)
        outputFormat = getattr(request, 'outputFormat', 'json')
        
        #  Extract document_context (optional field)
        document_context = input_schema.get("documentContext") or input_schema.get("document_context")

        document_language = input_schema.get("documentLanguage") or input_schema.get("document_language")
        # Extract client_prompt from input_schema if present
        client_prompt = input_schema.get('clientPrompt', None)
        if document_context:
            logger.info("Document context provided for generic extraction", extra={
                "document_context_length": len(document_context),
                "document_context_preview": document_context[:100]
            })
        else:
            logger.info("No document context provided - using default extraction")
        
        logger.info("Request-level fields extracted", extra={
            "version": version,
            "bu": bu,
            "fieldListLanguageCode": fieldListLanguageCode,
            "outputFormat": outputFormat,
            "has_document_context": bool(document_context),
            "has_client_prompt": bool(client_prompt)
        })
        # Extract version from document metadata
        version = request.version  # This is a string like "1", "2", "3", etc.
        logger.info(f"Request version: {version}", extra={
            "version": version,
        })
       # Initialize document-level fields
        document_category = None
        document_language = None
        document_context = None
        document_type = None
        document_id_from_list = None
        # Find the matching document in documentsList
        for doc in request.documentsList:
            if doc.documentName == filename:
                # Extract all document fields
                document_id_from_list = doc.documentId if hasattr(doc, 'documentId') else None
                document_type = doc.documentType if hasattr(doc, 'documentType') else None
                document_category = doc.documentCategory if hasattr(doc, 'documentCategory') else None
                document_language = doc.documentLanguage if hasattr(doc, 'documentLanguage') else None
                document_context = doc.documentContext if hasattr(doc, 'documentContext') else None
                
                logger.info("Document-level fields extracted", extra={
                    "file_name": filename,
                    "documentId": document_id_from_list,
                    "documentType": document_type,
                    "documentCategory": document_category,
                    "documentLanguage": document_language,
                    "has_documentContext": bool(document_context)
                })
                break

        # Extract documentCategoryToValidate for classification validation workflow
        document_category_to_validate = None
        for doc in input_schema.get("documentsList", []):
            if doc.get("documentName") == filename:
                document_category_to_validate = (
                    doc.get("documentCategoryToValidate")
                    or doc.get("document_category_to_validate")
                )
                if not document_category_to_validate:
                    for attr in doc.get("associatedAttributesList", []):
                        key = attr.get("key")
                        value = attr.get("value")
                        if key in [
                            "documentCategoryToValidate",
                            "document_category_to_validate"
                        ]:
                            document_category_to_validate = value
                            break
                break

        if isinstance(document_category_to_validate, str):
            document_category_to_validate = document_category_to_validate.strip() or None
        else:
            document_category_to_validate = None

        logger.info("Resolved documentCategoryToValidate from input", extra={
            "document_name": filename,
            "documentCategoryToValidate": document_category_to_validate
        })
        
        logger.info("Processing document with identifiers", extra={
            "document_id": document_id,
            "job_id": job_id,
            "version": version,
            "bu": bu
        })

        # ✅ ADD: Detect generic extraction workflow
        if  document_context:
            logger.info("Default extraction PK workflow detected", extra={
                "has_document_context": bool(document_context),
                "version": version
            })
            logger.info(f"Extracted document_context: {document_context}")   
            # # Validate at least one is provided for generic flows
            # if file_category in ["default", "default_image"]:
            #     if not document_context:
            #         logger.warning("Generic extraction category but missing document_context", extra={
            #             "file_category": file_category,
            #             "file_name": filename
            #         })

        

        logger.info("Processing document with identifiers", extra={
            "document_id": document_id,
            "job_id": job_id,
            "version": version
        })
          # Get the compiled LangGraph workflow
        logger.info("Loading LangGraph processing workflow")
        graph = get_processing_graph()
        # Prepare initial state
        # Convert gridList to list of dicts for state
        gridlist = [grid.model_dump() for grid in request.gridList] if request.gridList else []
        try:
            context_result = []

            # # Process fieldList
            # for field in request.fieldList:
            #     # print("field:", field)
            #     # print("field keys:", field.fieldKey)
            #     context_result.append({
            #         "fieldKey": field.fieldKey,
            #         "additionalContext": field.additionalContext if hasattr(field, "additionalContext") else ""#,
            #         # "fieldContextList": field.get("fieldContextList", [])
            #     })
            
            # Process fieldList - prioritize fieldContext over old fields
            for field in request.fieldList:
                # Get field context (NEW format only)
                field_context = getattr(field, 'fieldContext', '') or ''
                
                context_result.append({
                    "fieldKey": field.fieldKey,
                    "fieldContext": field_context
                })

            # Process gridList fields - extract fieldContext and gridContext
            for grid in request.gridList:
                # Get grid-level context (NEW format)
                grid_context = getattr(grid, 'gridContext', '') or ''
                
                for field in grid.fieldList:
                    # Get field context (NEW format)
                    field_context = getattr(field, 'fieldContext', '') or ''
                    
                    context_result.append({
                        "fieldKey": field.fieldKey,
                        "fieldContext": field_context,
                        "gridContext": grid_context
                    })
                    
            logger.info("Context extraction completed", extra={
                "context_fields_count": len(context_result)
            })
            
        except Exception as e:
            logger.exception("Error extracting context from fields")
            context_result = []
        # Initialize keywords_list as None or an empty list, depending on your workflow requirements
        # Convert keywords_list from Pydantic models to dicts BEFORE adding to state
        # keywords_list = []
        
        # if request.keywords_list:
        #     keywords_list = [kw.model_dump() for kw in request.keywords_list]
        #     logger.info("Converted keywords_list to dicts", extra={
        #         "keywords_list": keywords_list,
        #         "count": len(keywords_list),
        #         "first_item_type": type(keywords_list[0]).__name__ if keywords_list else None
        #     })
            
        intents = []
        if hasattr(request, 'intents')  and request.intents:
            # Build a normalized intents list once. Do not append while iterating the same list.
            intents = [
                {
                    "category": intent.category,
                    "categoryDescription": (intent.categoryDescription or ""),
                    "documentIntent": intent.documentIntent or [],
                    "intentsMatchType": intent.intentsMatchType or "OR"
                }
                for intent in request.intents
            ]
            logger.info("Converted intents to dicts", extra={
                "intents": intents,
                "count": len(intents),
                "first_item_type": type(intents[0]).__name__ if intents else None
            })

        node_timings = None
        extracted_siren = None
        extracted_company_name = None
        extracted_text_str = None  
        llm_classification_complete = None
        llm_matched_results = None
        welcome_pack_result = None
        matched_results = None
        best_match = None
        
        # Determine Schema Source
        field_list = []
        grid_list = []
        schema_source = "None"

        # Parent Level Schema
        if request.fieldList or request.gridList:
            field_list = request.fieldList or []
            grid_list = request.gridList or []
            schema_source = "parent level schema"

        # Document Level Schema
        else:
            for doc in request.documentsList:
                if doc.documentName == filename:
                    field_list = doc.fieldList or []
                    grid_list = doc.gridList or []
                    schema_source = "document level schema"
                    break

            logger.info(
            "Schema Level",
            extra={
                "schema_source": schema_source,
                "field_list_count": len(field_list),
                "grid_list_count": len(grid_list)
            }
            )
        #Converting gridList and fieldList into dict if they are pydantic model or keep them as they are
        grid_list_dict = [
            grid.model_dump() if hasattr(grid, "model_dump") else grid
            for grid in grid_list
        ] if grid_list else []
        logger.info("Converted grid_list to dicts", extra={
            "grid_list": grid_list_dict,
            "count": len(grid_list_dict),
            "first_item_type": type(grid_list_dict[0]).__name__ if grid_list_dict else None
        })
        field_list_dicts = [
            field.model_dump() if hasattr(field, "model_dump") else field
            for field in field_list
        ] if field_list else []

        initial_state = {
            "job_id": job_id if job_id is not None else "",
            "document_id": document_id,
            "s3_bucket": s3_bucket,
            "s3_key": s3_key,
            "file_categorization": file_categorization,
            "field_list": field_list_dicts,
            
              # ========== NEW FIELDS ==========
            "bu": bu,  # NEW: Business unit (MANDATORY)
            "version": version,  # NEW: Workflow version (MANDATORY)
            
            "fieldListLanguageCode": fieldListLanguageCode or 'en',  # NEW: Language for prompts
            "outputFormat": outputFormat,  # NEW: Output format (json/excel/csv)

            "language_code": document_language or 'en',
            "request_identifier": request_identifier,
            "request_id": job_id,
            # "file_category": file_category,
    # ========== EXTRACTION RESULTS ==========
            "extracted_text": None,
            "extraction_metadata": None,
            "redacted_text": None,
            "redaction_result": None,
            "entity_map": None,
            "llm_response": None,
            "unmasked_response": None,
            "final_response": None,
            # ========== PROCESSING STATE ==========
            "status": "processing",
            "error": None,
            "processing_time_ms": None,
            "node_timings": {},
            "entity_map": {},
            # Payslip-specific fields (initialized as None)
            "pdf_bytes": None,
            "pdf_filename": None,
            "fields_needed": None,
            "gridlist": grid_list_dict,
            # "document_type": None,
            "masking_result": None,
            "extraction_result": None,
            "unredacted_response": None,
            "pii_positions_with_tokens": None,
            "masked_page_images": None,
            "first_page_text": None,
            "input_json": input_schema,
            "contextList": context_result if context_result else "",
            
             # ========== DOCUMENT CONTEXT ==========
            "document_context": document_context,  # NEW: Extracted from doc.documentContext (not input_schema.get())
            "document_category": document_category,
            "redacted_pdf_filepath": "",
            # Welcome Pack -specific fields (initialized as None)
            # "keywords_list": keywords_list,
            "intents": intents,
            "extracted_text_str": None,
            "welcome_pack_result": None,
            "matched_results": None,
            "best_match": None,
            "llm_classification_complete": None,
            "llm_matched_results": None,
            "node_timings": None,
            "extracted_siren": None,
            "extracted_company_name": None,
            "client_prompt": client_prompt,
            "detected_doc_type": None,
            "suggested_doc_type": None,
            "confidence_score": None,

            # Generic Image Extraction fields (initialized as None)
            "ocr_result": None,
            "raw_text": None,
            "page_images": None,
            "file_bytes": None,
            "pii_polygon_map": None,
            "masked_images": None,
            "masked_image_urls": None,
            "extracted_data": None,
            "vision_llm_response": None,
            "unredacted_data": None,
            "messages": [],
            
            # Classification Validation fields
            "documentCategoryToValidate": document_category_to_validate,
            "classification_extracted_text":None,
            "classification_redacted_text":None,
            "validation_status": None,
            "confidence_score": None,
            "suggested_doc_type": None,
            "suggested_doc_confidence_score": None

            
        }

        logger.info("Initial state prepared for LangGraph", extra={"initial state": initial_state})

        # Invoke the graph (state machine execution)
        logger.info(f"Invoking LangGraph workflow for document {document_id}")
        final_state = await graph.ainvoke(initial_state)
          # Check for errors
        if final_state.get("error"):
            logger.error(f"LangGraph workflow failed: {final_state['error']}")
            return {
                'bu': bu,
                'version': version,
                # 'messageTypeVersion': '1.0',
                # 'requestIdentifier': request_identifier,  # ✅ Use from input_schema, not job_id
                'status': 'failed',
                'fieldValuesList': [],
                'job_id': job_id,
                'filename': filename,
                'error': final_state['error'],
                'errorType': 'WORKFLOW_ERROR'
            }
        
        # Extract final response
        #result = final_state.get("final_response", {})
        final_response = final_state.get("final_response", {})
          # Add job_id and filename for logging/tracking
        entity_map = final_state.get("entity_map",{})

        logger.info(f"Entity Map in payslip {entity_map}")

        result = {
            "bu": bu,
            "version": version,
            "status": final_state.get("status", "success"),
            "final_response": final_response,
            "processing_time_ms": final_state.get("processing_time_ms"),
            "node_timings": final_state.get("node_timings")
        }
        result['job_id'] = job_id
        result['filename'] = filename
        result['file_category'] = final_state.get("file_category")
        result['entity_map'] = entity_map



        logger.info(f"LangGraph workflow completed: {result.get('status') if isinstance(result, dict) else 'success'}", extra={
            "document_id": document_id,
            "processing_time_ms": result.get("processing_time_ms"),
            "node_timings": result.get("node_timings")
        })
        return result
        
    except Exception as e:
        logger.error(f"Document processing failed: {str(e)}", exc_info=True)

        return {
            'bu': bu,
            'version': version,
            # 'messageTypeVersion': '1.0',
            # 'requestIdentifier': '',  # ✅ Use empty string on exception (can't access input_schema)
            'status': 'failed',
            'fieldValuesList': [],
            'job_id': job_id,
            'filename': filename,
            'error': str(e),
            'errorType': 'PROCESSING_ERROR'
        }


@logger.inject_lambda_context(log_event=True)
@tracer.capture_lambda_handler
@metrics.log_metrics(capture_cold_start_metric=True)
def lambda_handler(event: Dict[str, Any], context: LambdaContext) -> Dict[str, Any]:
    """
    Lambda handler for S3 event processing.
    
    Event structure (from SQS):
    {
        "Records": [{
            "body": {
                "Records": [{
                    "s3": {
                        "bucket": {"name": "bucket-name"},
                        "object": {"key": "uploads/{job_id}/{filename}"}
                    }
                }]
            }
        }]
    }
    """
    # Use asyncio.run() to execute async code

    return asyncio.run(_async_handler(event, context))


async def _async_handler(event: Dict[str, Any], context: LambdaContext) -> Dict[str, Any]:
    """
    Internal async handler for processing.
    """    
    processing_start = datetime.utcnow()
    job_id = None
    filename = None
    
    # Load secrets once per Lambda container (using global cache)
    global _secrets_cache
    if _secrets_cache is None:
        try:
            load_secrets_from_aws()
            _secrets_cache = True
            logger.info("Secrets loaded successfully")
        except Exception as e:
            logger.error("FATAL: Could not load secrets on startup", extra={"error": str(e)})
            raise

    try:
        # Parse SQS message
        sqs_record = event['Records'][0]
        s3_event = json.loads(sqs_record['body'])
        s3_record = s3_event['Records'][0]
        
        s3_bucket = s3_record['s3']['bucket']['name']
        s3_key = s3_record['s3']['object']['key']
        s3_key = urllib.parse.unquote_plus(s3_key)
        
        logger.info("Processing S3 event", extra={
            "bucket": s3_bucket,
            "key": s3_key
        })
        
        # Extract job_id and filename
        job_id = extract_job_id_from_s3_key(s3_key)
        filename = s3_key.split('/')[-1]
        
            # Set global logging context for ALL subsequent logs
        logger.append_keys(
            job_id=job_id,
            document_name=filename
        )
         # Now automatically includes job_id and document_name
        logger.info("Processing file for job", extra={
            "s3_key": s3_key
        })

        # Get job details for input schema
        job_item = dynamodb_helper.get_item(
            table_name=JOB_TABLE_NAME,
            key={'job_id': job_id}
        )
        
        if not job_item:
            raise ValueError(f"Job {job_id} not found")
        
        #Fetching input schema from job item
        input_schema = job_item.get('input_schema', {})
        
        #Fetching segregation_value from input schema
        segregation_value = input_schema.get("segregation_value","UNKNOWN")
        logger.info(f"Segregation Value : {segregation_value}")
        metrics.add_dimension(name="execution_segregation",value=segregation_value)
        
        # Find file index in DynamoDB
        file_index = find_file_index(job_id, filename)
          # Update file status to PROCESSING
        update_file_status_atomic(
            job_id,
            file_index,
            'PROCESSING',
            processing_started_at=processing_start.isoformat() + 'Z'
        )

        # client_prompt = input_schema.get('client_prompt',"")
        # logger.info(f"Client Prompt Fetched from Job Items : {client_prompt}")
        # metrics.add_metric(name="ClientPromptPresence", unit=MetricUnit.Count, value=1)
        # document_context = input_schema.get('documentContext') or input_schema.get('document_context')
        # Process document using LangGraph workflow (NO file download needed - nodes handle S3)
        logger.info(f"Invoking LangGraph workflow for {filename}")
        result = await process_document(s3_bucket, s3_key, filename, job_id, input_schema)
        logger.info("")
        
        # Calculate processing duration
        processing_end = datetime.utcnow()
        duration_ms = int((processing_end - processing_start).total_seconds() * 1000)
        
        # Determine file category from result to decide storage location
        # file_category = result.get('file_category')
        version = result.get('version', 'unknown')
        if version == 'unknown':
            logger.error("no version found in result, defaulting to unknown") 
        # For payslip documents: upload to S3 and store S3 URL in DynamoDB
        # For other documents: store full JSON in DynamoDB (existing behavior)
        # if file_category == 'payslip' or file_category == 'payslip_global':
        if version == '3':
            logger.info(f"Payslip detected - uploading result to S3 for {filename}")
            
            # Upload result to S3
            s3_url = upload_result_to_s3(job_id, filename, result)
            
            # Store S3 URL as result_json
            result_json = s3_url
            
            logger.info(f"Payslip result stored in S3: {s3_url}")
        else:
            # Non-payslip: store full JSON in DynamoDB (existing behavior)
            result_json = json.dumps(result, ensure_ascii=False)
            logger.info(f"Non-payslip result stored in DynamoDB for {filename}")

        logger.info(f"Entity map from result----{result.get('entity_map')}")
        # Update file status to COMPLETED
        entity_map = result.get("entity_map")
        update_file_status_atomic(
            job_id,
            file_index,
            entity_map=entity_map,
            status= 'COMPLETED',
            result_json=result_json,
            processing_duration_ms=duration_ms,
            completed_at=processing_end.isoformat() + 'Z'
        )
        
        # Check and finalize job if all files are processed
        check_and_finalize_job(job_id)
        
        logger.info("File processing completed successfully", extra={
            "job_id": job_id,
            "file_name": filename,
            "duration_ms": duration_ms
        })
        metrics.add_metric(name="FileProcessingSuccess", unit=MetricUnit.Count, value=1)
        metrics.add_metric(name="FileProcessingDuration", unit=MetricUnit.Milliseconds, value=duration_ms)
        # write_audit_log(event, job_id, "SUCCESS", None)
        return {
            'statusCode': 200,
            'body': json.dumps({
                'job_id': job_id,
                'filename': filename,
                'status': 'COMPLETED'
            },ensure_ascii=False)
        }
        
    except Exception as e:
        logger.exception("Error processing file")
        metrics.add_metric(name="FileProcessingError", unit=MetricUnit.Count, value=1)
        
        # Update file status to FAILED
        if job_id and filename:
            try:
                processing_end = datetime.utcnow()
                duration_ms = int((processing_end - processing_start).total_seconds() * 1000)
                
                file_index = find_file_index(job_id, filename)
                
                update_file_status_atomic(
                    job_id,
                    file_index,
                    'FAILED',
                    error_message=str(e),
                    processing_duration_ms=duration_ms,
                    failed_at=processing_end.isoformat() + 'Z'
                )
                
                # Check and finalize job if all files are processed
                check_and_finalize_job(job_id)
                
                logger.info("File marked as FAILED", extra={
                    "job_id": job_id,
                    "file_name": filename,
                    "error": str(e)
                })
                
            except Exception as update_error:
                logger.exception("Failed to update file status to FAILED", extra={
                    "original_error": str(e),
                    "update_error": str(update_error)
                })
        
        # Re-raise to trigger SQS retry
        raise