"""
Presigned URL Generator Lambda Function with Authentication
Project: Olympus
Owner: Deepak Kumar Singh
Email: deepak.singh@adp.com

This Lambda function:
1. Authenticates requests via JWT Bearer tokens
2. Validates tokens against MS Graph API (with caching)
3. Supports multiple file uploads (up to 10 files)
4. Generates presigned S3 URLs for each file
5. Creates job records in DynamoDB with user tracking
6. Logs all API requests for audit/compliance
"""

import os
import uuid
import json
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional
import boto3
from botocore.exceptions import ClientError
from aws_lambda_powertools import Logger, Tracer, Metrics
from aws_lambda_powertools.metrics import MetricUnit
from aws_lambda_powertools.utilities.typing import LambdaContext
from pydantic import ValidationError

# Import custom modules
from auth_service import authenticate_request
from audit_service import write_audit_log
from models import UploadRequest, UploadResponse, PresignedUrlInfo, ErrorResponse

# Initialize Powertools
logger = Logger(service="presigned-url-generator")
tracer = Tracer(service="presigned-url-generator")
metrics = Metrics(namespace="AIGI_FIT", service="presigned-url-generator")

# AWS Clients
s3_client = boto3.client('s3', region_name='eu-west-3')
dynamodb = boto3.resource('dynamodb', region_name='eu-west-3')

# Environment Variables
S3_BUCKET_NAME = os.environ['S3_BUCKET_NAME']
GUARD_BUCKET_NAME = os.environ.get('GUARD_BUCKET_NAME', S3_BUCKET_NAME)  # Guard bucket for uploads; falls back to S3_BUCKET_NAME if not set
STAGE = os.environ.get('STAGE', 'dev')
JOB_TABLE_NAME = os.environ['JOBS_TABLE_NAME']
TOKEN_CACHE_TABLE = os.environ.get('TOKEN_CACHE_TABLE')
AUDIT_LOG_TABLE = os.environ.get('AUDIT_LOG_TABLE')
PRESIGNED_URL_EXPIRY = int(os.environ.get('PRESIGNED_URL_EXPIRY'))
MAX_FILE_SIZE_MB = int(os.environ.get('MAX_FILE_SIZE_MB'))
allowed_file_type = "pdf,jpg,jpeg,png,txt,doc,docx,xls,xlsx,csv,application/pdf,image/jpeg,image/jpg,image/png,text/plain,application/txt,text/txt,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document,application/vnd.ms-excel,application/vnd.openxmlformats-officedocument.spreadsheetml.sheet,text/csv"
ALLOWED_FILE_TYPES = set(
    t.strip().lower() for t in allowed_file_type.split(",") if t.strip()
)
# Common CORS headers returned on every response
CORS_HEADERS = {
    'Content-Type': 'application/json',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, x-api-key',
}

# DynamoDB Table
job_table = dynamodb.Table(JOB_TABLE_NAME)


@tracer.capture_method
def validate_file_metadata(file_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate single file metadata from documentsList
    
    Args:
        file_metadata: Dict with filename, fileType from documentsList
    
    Returns:
        Dict with validation result
        
    """
    filename = file_metadata.get('filename', '')
    file_type = file_metadata.get('fileType', '')
    file_size = file_metadata.get('fileSize', 0)  # Optional field
    
    errors = []
    
    # Validate file size (if provided)
    if file_size > 0:
        max_size_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
        if file_size > max_size_bytes:
            errors.append(f"{filename}: File size {file_size} bytes exceeds maximum {MAX_FILE_SIZE_MB}MB")
            logger.warning("File size validation failed", extra={
                "file_name": filename,
                "file_size": file_size,
                "max_size": max_size_bytes
            })
    
    # Validate file type
    if file_type.lower() not in ALLOWED_FILE_TYPES:
        logger.info(f"File type validation check: {ALLOWED_FILE_TYPES}, {file_type}")
        errors.append(f"{filename}: File type '{file_type}' not allowed. Allowed types: {', '.join(ALLOWED_FILE_TYPES)}")
        logger.warning("File type validation failed", extra={
            "file_name": filename,
            "file_type": file_type,
            "allowed_types": ALLOWED_FILE_TYPES
        })
   
    # Sanitize filename
    #sanitized_filename = "".join(c for c in filename if c.isalnum() or c in (' ', '.', '-', '_'))
    sanitized_filename = filename
    if sanitized_filename != filename:
        logger.info("Filename sanitized", extra={
            "original": filename,
            "sanitized": sanitized_filename
        })
    
    if errors:
        logger.warning("Validation errors found", extra={
            "error": str(errors)
        })
        
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "sanitized_filename": sanitized_filename,
        "file_type": file_type.lower(),
        "file_size": file_size
    }


@tracer.capture_method
def validate_all_files(documents_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validate all documents in the documentsList
      Args:
        documents_list: List of document dicts from input_schema.documentsList
    
    Returns:
        Dict with overall validation result
    """
    all_errors = []
    sanitized_files = []
    
    for idx, doc in enumerate(documents_list):
        # Extract file metadata from document
        file_data = {
            'filename': doc.get('documentName', ''),
            'fileType': doc.get('documentType', ''),
            'fileSize': doc.get('fileSize', 0)  # Optional
        }
        
        result = validate_file_metadata(file_data)
        if not result['valid']:
            all_errors.extend(result['errors'])
        else:
            sanitized_files.append({
                'document_id': doc.get('documentId', f'doc{idx + 1}'),
                'original_filename': doc.get('documentName', ''),
                'sanitized_filename': result['sanitized_filename'],
                'file_type': result['file_type'],
                'file_size': result['file_size'],
                 # NEW FORMAT: Store additional document metadata
                'document_category': doc.get('documentCategory'), 
                'document_language': doc.get('documentLanguage'), 
                'document_context': doc.get('documentContext'), 
                # OLD FORMAT: Keep for backward compatibility
                'associated_attributes': doc.get('associatedAttributesList', [])
            })
    
    return {
        "valid": len(all_errors) == 0,
        "errors": all_errors,
        "sanitized_files": sanitized_files
    }


@tracer.capture_method
def create_job_record(job_id: str, user_id: str, user_email: str, files: List[Dict[str, Any]], input_schema: dict) -> None:
    """
    Create job record in DynamoDB with multiple files
    
    Args:
        job_id: Unique job identifier
        user_id: Azure AD user ID
        user_email: User email address
        files: List of file metadata dicts
        input_schema: Input schema with field definitions for processing
    """
    now = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    ttl_date = datetime.now(timezone.utc) + timedelta(days=30)
    ttl = int(ttl_date.timestamp())
      # Build files array for DynamoDB
    files_array = []
    for file_data in files:
        files_array.append({
            # File Identity
            'filename': file_data['sanitized_filename'],
            'original_filename': file_data['original_filename'],
            'file_type': file_data['file_type'],
            'file_size': file_data['file_size'],
            's3_key': file_data['s3_key'],
            
            # File Status & Tracking
            'status': 'PENDING',
            'processing_started_at': None,
            'processing_duration_ms': None,
            'completed_at': None,            
            'failed_at': None,
            'error_message': None,
            'result_json': None,
            'retry_count': 0
        })
    
    item = {
        'job_id': job_id,
        'user_id': user_id,
        'user_email': user_email,
        'status': 'PENDING',
        'files': files_array,
        'total_files': len(files_array),
        'input_schema': input_schema,  # ✅ Store input schema for processing
        'created_at': now,
        'updated_at': now,
        'expires_at': ttl_date.isoformat() + 'Z',
        'ttl': ttl,
        'presigned_url_generated_at': now,
        'retry_count': 0,
        'progress': 0,
        # Job-level timestamps for tracking
        'processing_started_at': None,
        'completed_at': None,
        'failed_at': None
    }
    
    try:
        job_table.put_item(Item=item)
        logger.info("Job record created", extra={
            "job_id": job_id,
            "user_id": user_id,
            "files_count": len(files_array)
        })
        metrics.add_metric(name="JobCreated", unit=MetricUnit.Count, value=1)
        metrics.add_metric(name="FilesQueued", unit=MetricUnit.Count, value=len(files_array))
    except ClientError as e:
        logger.exception("Failed to create job record", extra={"job_id": job_id})
        metrics.add_metric(name="JobCreationFailed", unit=MetricUnit.Count, value=1)
        raise


@tracer.capture_method
def generate_presigned_url(s3_key: str, content_type: str) -> dict:
    """
    Generate presigned S3 POST URL
    
    Args:
        s3_key: S3 object key
        content_type: MIME type of the file
    
    Returns:
        Dictionary with 'url' and 'fields' for S3 POST upload
    """    
    try:
        # Calculate max file size in bytes
        max_file_size_bytes = (MAX_FILE_SIZE_MB-95) * 1024 * 1024
        
        # # Guard bucket key includes STAGE prefix for copier lambda to identify the stack
        # # DynamoDB s3_key remains without STAGE (post-copy path in main bucket)
        # guard_s3_key = f"uploads/{STAGE}/{s3_key[len('uploads/'):]}"
        
        # presigned_response = s3_client.generate_presigned_post(
        #     Bucket=GUARD_BUCKET_NAME,
        #     Key=guard_s3_key,
        #     Fields={
        #         'Content-Type': content_type
        #     },
        #     Conditions=[
        #         ['eq', '$Content-Type', content_type],
        #         ['content-length-range', 1, max_file_size_bytes],
        #         ['eq', '$key', guard_s3_key]
        #     ],
        #     ExpiresIn=PRESIGNED_URL_EXPIRY
        # )
        
        # logger.info("Presigned URL generated", extra={"guard_s3_key": guard_s3_key, "dynamo_s3_key": s3_key})
        
        # Route to guard bucket for non-local stages (GuardDuty scans files here first)
        if STAGE == 'local' or GUARD_BUCKET_NAME == S3_BUCKET_NAME:
            upload_bucket = S3_BUCKET_NAME
            upload_key = s3_key
        else:
            # Guard bucket key includes STAGE prefix so copier lambda knows which stack
            upload_bucket = GUARD_BUCKET_NAME
            upload_key = f"uploads/{STAGE}/{s3_key[len('uploads/'):]}"

        presigned_response = s3_client.generate_presigned_post(
            Bucket=upload_bucket,
            Key=upload_key,
            Fields={
                'ContentType': content_type
            },
            Conditions=[
                {'bucket': upload_bucket},
                {'Content-Type': content_type},
                ['content-length-range', 1, max_file_size_bytes],
                ['eq', '$key', upload_key]
            ],
            ExpiresIn=PRESIGNED_URL_EXPIRY
        )
        
        logger.info("Presigned URL generated", extra={"upload_bucket": upload_bucket, "upload_key": upload_key, "dynamo_s3_key": s3_key})
        metrics.add_metric(name="PresignedURLGenerated", unit=MetricUnit.Count, value=1)
        
        return presigned_response
    except ClientError as e:
        logger.exception("Failed to generate presigned URL", extra={"s3_key": s3_key})
        metrics.add_metric(name="PresignedURLFailed", unit=MetricUnit.Count, value=1)
        raise


@logger.inject_lambda_context(log_event=True)
@tracer.capture_lambda_handler
@metrics.log_metrics(capture_cold_start_metric=True)
def lambda_handler(event: Dict[str, Any], context: LambdaContext) -> Dict[str, Any]:
    """
    Lambda handler for presigned URL generation with authentication
    
    Event structure:
    {
        "headers": {
            "Authorization": "Bearer <JWT_TOKEN>",
            "x-api-key": "<API_KEY>"
        },
        "body": {
            "files": [
                {
                    "filename": "document1.pdf",
                    "fileType": "pdf",
                    "fileSize": 1024000
                },
                {
                    "filename": "document2.docx",
                    "fileType": "docx",
                    "fileSize": 512000
                }
            ]
        }
    }
    """
    user_info = None
    job_id = None
    # ============================================================
    # Handle CORS preflight (OPTIONS) — must respond before auth
    # ============================================================
    if event.get('httpMethod') == 'OPTIONS' or event.get('requestContext', {}).get('http', {}).get('method') == 'OPTIONS':
        return {
            'statusCode': 200,
            'headers': CORS_HEADERS,
            'body': ''
        }
    try:
        # ============================================================
        # STEP 1: Authenticate Request
        # ============================================================
        
        is_authenticated, user_info, auth_error = authenticate_request(event)
        
        if not is_authenticated:
            logger.warning("Authentication failed", extra={"error": auth_error})
            metrics.add_metric(name="AuthenticationFailed", unit=MetricUnit.Count, value=1)
            
            # Write audit log for failed authentication
            write_audit_log(event,None, "UNAUTHORIZED", auth_error)
            
            return {
                'statusCode': 403,
                'headers': CORS_HEADERS,
                'body': json.dumps({
                    'error': 'Unauthorized',
                    'message': auth_error
                })
            }
        
        logger.info(f"User_info : {user_info}")
        logger.info("Request authenticated")
        metrics.add_metric(name="AuthenticationSuccess", unit=MetricUnit.Count, value=1)
        
        # ============================================================
        # STEP 2: Parse and Validate Request Body
        # ============================================================
        if isinstance(event.get('body'), str):
            body = json.loads(event['body'])
        else:
            body = event.get('body', event)
        logger.info(f"Raw request body: {body}")

        # Validate with Pydantic model
        try:
            upload_request = UploadRequest(**body)
        except ValidationError as e:
            logger.warning("Request validation failed", extra={"errors": e.errors()})
            metrics.add_metric(name="ValidationError", unit=MetricUnit.Count, value=1)
            
            error_details = [f"{err['loc'][0] if err.get('loc') else 'request'}: {err['msg']}" for err in e.errors()]
            
            # Write audit log
            write_audit_log(event,None, "FAILED", "Request validation failed")
            
            return {
                'statusCode': 400,
                'headers': CORS_HEADERS,
                'body': json.dumps({
                    'error': 'Validation failed',
                    'details': error_details
                })
            }

        # ============================================================
        # STEP 3: Extract Files from documentsList and Validate
        # ============================================================
        documents_list = upload_request.documentsList
        
        logger.info("Extracting files from documentsList", extra={
            "documents_count": len(documents_list)
        })
        
        validation_result = validate_all_files(documents_list)
        
        if not validation_result['valid']:
            logger.warning("File validation failed", extra={"errors": validation_result['errors']})
            metrics.add_metric(name="FileValidationError", unit=MetricUnit.Count, value=1)
            
            # Write audit log
            write_audit_log(event, None, "FAILED", "File validation failed")
            
            return {
                'statusCode': 400,
                'headers': CORS_HEADERS,
                'body': json.dumps({
                    'error': 'File validation failed',
                    'details': validation_result['errors']
                })
            }  

        # ============================================================
        # STEP 4: Generate Job ID and S3 Keys
        # ============================================================
        job_id = str(uuid.uuid4())
        logger.append_keys(job_id=job_id)
        sanitized_files = validation_result['sanitized_files']
          # Add S3 keys to file metadata
        for file_data in sanitized_files:
            s3_key = f"uploads/{job_id}/{file_data['sanitized_filename']}"
            file_data['s3_key'] = s3_key
        
        # ============================================================
        # STEP 4.5: Update documentsList with S3 URLs
        # ============================================================
        input_schema_dict = upload_request.model_dump()
        input_schema_dict["fieldList_scope"] = upload_request.fieldList_scope
        input_schema_dict["gridList_scope"] = upload_request.gridList_scope
        logger.info("Request configuration", extra={
            "bu": upload_request.bu,
            "version": upload_request.version,
            "outputFormat": upload_request.outputFormat
        })
        # ============================================================
        # STEP 4.6: Deriving Segregation Value for Metrices
        # ============================================================
        segregation_value = None
        bu_code = upload_request.bu
        version = upload_request.version

        file_categorization = "unknown"

        # Extracting file category from document list
        docs = upload_request.documentsList
        if docs:
           # Priority 1: NEW format (documentCategory)
            if hasattr(docs[0], 'documentCategory') and docs[0].get('documentCategory'):
                file_categorization = docs[0].get('documentCategory')
            # Priority 2: OLD format (associatedAttributesList)
            elif docs[0].get('associatedAttributesList'):
                attrs = docs[0].get('associatedAttributesList', [])
                for attr in attrs:
                    if attr.get('key') == 'file-categorization':
                        file_categorization = attr.get('value')
                        break

        segregation_value = bu_code if bu_code else "unknown_bu"
        input_schema_dict["segregation_value"] = segregation_value
        metrics.add_dimension(name="execution_segregation",value=segregation_value)
        logger.info("BU Code : %s",bu_code)
        logger.info("File Category : %s",file_categorization)
        logger.info("Segregation Value : %s",segregation_value)
        logger.info(f"Input Schema : {input_schema_dict}")
        
        # Update documentURL in documentsList to match uploaded files
        if 'documentsList' in input_schema_dict:
            for idx, doc in enumerate(input_schema_dict['documentsList']):
                # Match by index or documentId
                if idx < len(sanitized_files):
                    file_data = sanitized_files[idx]
                    s3_url = f"s3://{S3_BUCKET_NAME}/{file_data['s3_key']}"
                    doc['documentURL'] = s3_url
                    
                    logger.info('Updated documentURL for document', extra={
                        'document_id': doc.get('documentId'),
                        'file_name': file_data['sanitized_filename'],
                        's3_url': s3_url,
                        'document_category': file_data.get('document_category'),
                        'document_language': file_data.get('document_language')
                    })
        logger.info("Processing presigned URL request", extra={
            "job_id": job_id,
            "user_id": user_info['user_id'],
            "files_count": len(sanitized_files)
        })

        # ============================================================
        # STEP 5: Create Job Record in DynamoDB
        # ============================================================
        create_job_record(
            job_id,
            user_info['user_id'],
            user_info['email'],
            sanitized_files,
            input_schema_dict,
        )
          # ============================================================
        # STEP 6: Generate Presigned URLs for All Files
        # ============================================================
        upload_urls = []
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=PRESIGNED_URL_EXPIRY)).isoformat().replace('+00:00', 'Z')
        
        for file_data in sanitized_files:
            presigned_response = generate_presigned_url(file_data['s3_key'], file_data['file_type'])
            
            upload_urls.append(PresignedUrlInfo(
                filename=file_data['sanitized_filename'],
                presigned_url=presigned_response['url'],
                s3_key=file_data['s3_key'],
                expires_at=expires_at,
                fields=presigned_response.get('fields', {})
            ))
        
        # ============================================================
        # STEP 7: Write Audit Log
        # ============================================================
        write_audit_log(event, job_id, "SUCCESS", None)
        
        # ============================================================
        # STEP 8: Build Response
        # ============================================================
        response_data = UploadResponse(
            job_id=job_id,
            upload_urls=upload_urls,
            max_file_size_mb=MAX_FILE_SIZE_MB,
            expires_at=expires_at
        )
        
        logger.info("Presigned URL request successful", extra={
            "job_id": job_id,
            "user_id": user_info['user_id'],
            "files_count": len(upload_urls)
        })
        metrics.add_metric(name="RequestSuccess", unit=MetricUnit.Count, value=1)
        
        return {
            'statusCode': 200,
            'headers': CORS_HEADERS,
            'body': json.dumps(response_data.dict())
        }
        
    except Exception as e:
        logger.exception("Unexpected error processing request")
        metrics.add_metric(name="RequestError", unit=MetricUnit.Count, value=1)
        
        # Write audit log for error
        write_audit_log(event, job_id, "FAILED", str(e))
        
        return {
            'statusCode': 500,
            'headers': CORS_HEADERS,
            'body': json.dumps({
                'error': 'Internal server error',
                'message': str(e)
            })
        }
