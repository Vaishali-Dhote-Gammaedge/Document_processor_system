"""
Job Status Poller Lambda Function
Project: Olympus
Owner: Deepak Kumar Singh
Email: deepak.singh@adp.com

This Lambda function retrieves job status from DynamoDB and returns results to clients.
Uses AWS Lambda Powertools for structured logging, tracing, and metrics.
"""

import os
import json
from urllib.parse import quote
from typing import Dict, Any, Optional

import base64
import boto3
from botocore.exceptions import ClientError
from botocore.config import Config
from aws_lambda_powertools import Logger, Tracer, Metrics
from aws_lambda_powertools.metrics import MetricUnit
from aws_lambda_powertools.utilities.typing import LambdaContext

# Import custom modules
from auth_service import authenticate_request
from audit_service import write_audit_log

# Initialize Powertools
logger = Logger(service="job-status-poller")
tracer = Tracer(service="job-status-poller")
metrics = Metrics(namespace="AIGI_FIT", service="job-status-poller")

# AWS Clients
dynamodb = boto3.resource('dynamodb')
s3_client = boto3.client('s3')

# Environment Variables
JOB_TABLE_NAME = os.environ['JOBS_TABLE_NAME']
AUDIT_LOG_TABLE = os.environ.get('AUDIT_LOG_TABLE')
S3_BUCKET_NAME = os.environ['S3_BUCKET_NAME']

FILE_PENDING_TIMEOUT_SECONDS = 15
MAX_RESPONSE_BYTES = int(os.environ.get('MAX_RESPONSE_BYTES', 5 * 1024 * 1024))
# Internal ALB DNS — used to build download URLs instead of presigned S3 URLs (blocked by SCP)
# Example: "internal-olympus-alb-123456.eu-west-3.elb.amazonaws.com"
INTERNAL_ALB_DNS = os.environ.get('INTERNAL_ALB_DNS')
# Public API Gateway base URL — used to build browser-accessible download URLs
# Example: "https://djvgu5zlue.execute-api.eu-west-3.amazonaws.com/dev"
API_GATEWAY_URL = os.environ.get('API_GATEWAY_URL')

# DynamoDB Table
job_table = dynamodb.Table(JOB_TABLE_NAME)

CORS_HEADERS = {
    'Content-Type': 'application/json',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization, x-api-key',
    'Access-Control-Max-Age': '86400',
}


def is_file_in_s3(bucket: str, s3_key: str) -> bool:
    """Check if a file exists in S3 using head_object."""
    try:
        encoded_key = quote(s3_key, safe='/')
        logger.info("Checking file existence in S3", extra={"bucket": bucket, "s3_key": s3_key, "encoded_key": encoded_key})
        s3_client.head_object(Bucket=bucket, Key=s3_key)
        logger.info("File found in S3", extra={"bucket": bucket, "s3_key": s3_key})
        return True
    except ClientError as e:
        error_code = e.response['Error']['Code']
        logger.warning("S3 HeadObject response", extra={"bucket": bucket, "s3_key": s3_key, "error_code": error_code, "error": str(e)})
        if error_code in ('404', 'NoSuchKey'):
            return False
        if error_code == '403':
            logger.warning("S3 HeadObject forbidden — treating as file not found for BLOCKED detection", extra={"bucket": bucket, "s3_key": s3_key})
            return False
        raise


@tracer.capture_method
def parse_s3_url(s3_url: str) -> tuple:
    """
    Parse S3 URL to extract bucket and key.
    
    Args:
        s3_url: S3 URL in format 's3://bucket-name/key/path'
    
    Returns:
        Tuple of (bucket_name, key)
    """
    logger.info("Parsing S3 URL", extra={"s3_url": s3_url})
    if not s3_url.startswith('s3://'):
        raise ValueError(f"Invalid S3 URL format: {s3_url}")
    
    path = s3_url[5:]  # Remove 's3://'
    parts = path.split('/', 1)
    
    if len(parts) != 2:
        raise ValueError(f"Invalid S3 URL format: {s3_url}")
    
    return parts[0], parts[1]


def build_alb_download_url(job_id: str) -> Optional[str]:
    """
    Build a download URL for a completed job.

    Presigned S3 URLs are blocked by the SCP, so downloads are routed through
    this same Lambda via /download/{job_id}, which fetches the file from S3
    using the Lambda IAM role.

    Prefers the public API Gateway URL (browser-accessible, requires auth).
    Falls back to the internal ALB URL (VPN/Direct Connect only).
    """
    if API_GATEWAY_URL:
        return f"{API_GATEWAY_URL}/download/{job_id}"
    if INTERNAL_ALB_DNS:
        logger.warning("API_GATEWAY_URL not set — falling back to internal ALB URL (VPN only)")
        return f"https://{INTERNAL_ALB_DNS}/download/{job_id}"
    logger.warning("Neither API_GATEWAY_URL nor INTERNAL_ALB_DNS set — download_url will be None")
    return None


@tracer.capture_method
def download_result_from_s3(s3_url: str) -> Dict[str, Any]:
    """
    Download and parse JSON result from S3.
    
    Args:
        s3_url: S3 URL in format 's3://bucket/key'
    
    Returns:
        Parsed JSON data as dictionary
    """
    try:
        bucket, key = parse_s3_url(s3_url)
        
        # Download from S3
        response = s3_client.get_object(Bucket=bucket, Key=key)
        json_bytes = response['Body'].read()
        
        # Parse JSON
        result_data = json.loads(json_bytes.decode('utf-8'))
        
        logger.info(f"Downloaded result from S3: {s3_url}")
        return result_data
    
    except Exception as e:
        logger.error(f"Failed to download result from S3: {str(e)}")
        raise


@tracer.capture_method
def get_job_status(job_id: str) -> Optional[Dict[str, Any]]:
    """
    Retrieve job status from DynamoDB
    
    Args:
        job_id: Unique job identifier
    
    Returns:
        Dict with job details or None if not found
    """
    try:
        response = job_table.get_item(Key={'job_id': job_id})
        
        if 'Item' not in response:
            logger.warning("Job not found", extra={"job_id": job_id})
            metrics.add_metric(name="JobNotFound", unit=MetricUnit.Count, value=1)
            return None
        
        item = response['Item']
        logger.info("Job status retrieved", extra={
            "job_id": job_id,
            "status": item.get('status')
        })

        #fetching segregation value from item's input schema
        segregation_value = item.get("input_schema",{}).get("segregation_value","unknown")
        logger.info("Segregation Value : %s",segregation_value)
        metrics.add_dimension(name="execution_segregation",value=segregation_value)
        metrics.add_metric(name="JobStatusRetrieved", unit=MetricUnit.Count, value=1)
        
        # Parse final_result if present (new aggregated result for multi-file jobs)
        if item.get('status') == 'COMPLETED' and item.get('final_result'):
            try:
                logger.info("Parsing final_result", extra={"job_id": job_id, "final_result": item.get('final_result'), "items": item})
                final_result_value = item['final_result']
                
                # Check if it's an S3 URL (payslip stored in S3)
                if isinstance(final_result_value, str) and final_result_value.startswith('s3://'):
                    logger.info(f"Detected S3 URL in final_result: {final_result_value}")
                    item['result'] = download_result_from_s3(final_result_value)
                    logger.info("Downloaded final_result from S3", extra={"job_id": job_id})
                else:
                    # Parse JSON string from DynamoDB
                    item['result'] = json.loads(final_result_value)
                    logger.info("Parsed final_result (aggregated)", extra={"job_id": job_id})

                try:
                    # Build internal ALB URL — no presigned S3 URL (blocked by SCP).
                    # The /download/{job_id} route on this Lambda proxies the S3 fetch via IAM role.
                    item['download_url'] = build_alb_download_url(job_id)
                except Exception as e:
                    logger.error(f"Failed to build ALB download URL: {str(e)}", extra={"job_id": job_id})
                    item['download_url'] = None
                # Remove the raw string version to avoid duplication
                del item['final_result']
            except json.JSONDecodeError as e:
                logger.warning("Failed to parse final_result", extra={
                    "job_id": job_id,
                    "error": str(e)
                })
            except Exception as e:
                logger.error("Failed to process final_result", extra={
                    "job_id": job_id,
                    "error": str(e)
                })
        
        # Fallback: Parse result_json if present (legacy single-file result)
        elif item.get('status') == 'COMPLETED' and item.get('result_json'):
            try:
                result_json_value = item['result_json']
                
                # Check if it's an S3 URL (payslip stored in S3)
                if isinstance(result_json_value, str) and result_json_value.startswith('s3://'):
                    logger.info(f"Detected S3 URL in result_json: {result_json_value}")
                    item['result'] = download_result_from_s3(result_json_value)
                    logger.info("Downloaded result_json from S3", extra={"job_id": job_id})
                else:
                    # Parse JSON string from DynamoDB
                    item['result'] = json.loads(result_json_value)
                    logger.info("Parsed result_json (legacy)", extra={"job_id": job_id})
                
                # Remove the raw string version to avoid duplication
                del item['result_json']
            except json.JSONDecodeError as e:
                logger.warning("Failed to parse result_json", extra={
                    "job_id": job_id,
                    "error": str(e)
                })
            except Exception as e:
                logger.error("Failed to process result_json", extra={
                    "job_id": job_id,
                    "error": str(e)
                })
        logger.info("Final response", extra={"response": item})
        logger.info("Job Status Poller completed")
        return item
        
    except ClientError as e:
        logger.exception("Failed to retrieve job status", extra={"job_id": job_id})
        metrics.add_metric(name="JobStatusRetrievalFailed", unit=MetricUnit.Count, value=1)
        raise


@tracer.capture_method
def handle_download_request(job_id: str) -> Dict[str, Any]:
    """
    Serve the processed output Excel directly from S3 using the Lambda IAM role.
    Called when the ALB routes GET /download/{job_id} to this Lambda.

    No presigned URL is generated — the Lambda calls s3_client.get_object()
    using its execution role, which is allowed by the SCP because the call
    originates from inside the VPC via the S3 Gateway Endpoint.
    """
    # 1. Look up the job to get the S3 key
    try:
        response = job_table.get_item(Key={'job_id': job_id})
        job = response.get('Item')
    except ClientError as e:
        logger.error("DynamoDB error in download handler", extra={"error": str(e), "job_id": job_id})
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps({'error': 'Failed to look up job'}),
            'isBase64Encoded': False
        }

    if not job:
        return {
            'statusCode': 404,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps({'error': f'Job {job_id} not found'}),
            'isBase64Encoded': False
        }

    if job.get('status') != 'COMPLETED':
        return {
            'statusCode': 409,
            'headers': {'Content-Type': 'application/json'},
            'body': json.dumps({'error': f"Job not completed yet. Status: {job.get('status', 'UNKNOWN')}"}),
            'isBase64Encoded': False
        }

    # 2. Derive the output Excel S3 key
    # For payslip jobs: final_result is an s3:// URL → swap final_result.json → final_output.xlsx
    # For other jobs (v2, v1, v6): final_result is a JSON string in DynamoDB → construct key directly
    final_result_value = job.get('final_result')
    if final_result_value and isinstance(final_result_value, str) and final_result_value.startswith('s3://'):
        bucket, key = parse_s3_url(final_result_value)
        key = key.replace('final_result.json', 'final_output.xlsx')
    else:
        # Non-payslip jobs: Excel is always at outputs/{job_id}/final_output.xlsx
        bucket = S3_BUCKET_NAME
        key = f"outputs/{job_id}/final_output.xlsx"

    # 3. Fetch from S3 via IAM role — no presigned URL
    logger.info("Fetching output file from S3 via IAM role", extra={"bucket": bucket, "key": key, "job_id": job_id})
    try:
        s3_response = s3_client.get_object(Bucket=bucket, Key=key)
        file_bytes = s3_response['Body'].read()
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code in ('NoSuchKey', '404'):
            logger.warning("Output file not found in S3", extra={"key": key})
            return {
                'statusCode': 404,
                'headers': {'Content-Type': 'application/json'},
                'body': json.dumps({'error': 'Output file not found in S3'}),
                'isBase64Encoded': False
            }
        logger.error("S3 access error", extra={"error": str(e), "key": key})
        raise

    # 4. Return file as base64-encoded binary response (required by ALB for binary payloads)
    metrics.add_metric(name="FileDownloadSuccess", unit=MetricUnit.Count, value=1)
    metrics.add_metric(name="BytesServed", unit=MetricUnit.Bytes, value=len(file_bytes))
    logger.info("Returning output file to client", extra={"job_id": job_id, "bytes": len(file_bytes)})

    # ── DEBUG: Verify bytes integrity before encoding ─────────────────
    import hashlib
    encoded_body = base64.b64encode(file_bytes).decode('utf-8')
    md5_hex = hashlib.md5(file_bytes).hexdigest()
    logger.info("Binary debug info", extra={
        "job_id": job_id,
        "raw_bytes_len": len(file_bytes),
        "encoded_len": len(encoded_body),
        "md5_checksum": md5_hex,
        "first_32_encoded": encoded_body[:32],  # Valid xlsx always starts with 'UEsD' (PK zip header)
        "last_16_encoded": encoded_body[-16:],
    })
    # Log full base64 string so it can be extracted and decoded externally
    # to verify Lambda is not corrupting the file before API Gateway touches it.
    # Use: python decode_from_cloudwatch.py <log_group> <log_stream> <job_id>
    logger.info("FULL_BASE64_PAYLOAD", extra={
        "job_id": job_id,
        "base64_body": encoded_body,
    })
    # ── END DEBUG ──────────────────────────────────────────────────────
    return {
        'statusCode': 200,
        'headers': {
            'Content-Type': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            'Content-Disposition': f'attachment; filename="result_{job_id}.xlsx"',
            # 'Content-Length': str(len(file_bytes)),
            'Cache-Control': 'no-store, no-cache'
        },
        'isBase64Encoded': True,
        'body': encoded_body
    }


@logger.inject_lambda_context(log_event=True)
@tracer.capture_lambda_handler
@metrics.log_metrics(capture_cold_start_metric=True)
def lambda_handler(event: Dict[str, Any], context: LambdaContext) -> Dict[str, Any]:
    """
    Lambda handler for job status polling
    
    Event structure:
    {
        "pathParameters": {
            "jobId": "550e8400-e29b-41d4-a716-446655440000"
        }
    }
    """
    # ============================================================
    # Handle CORS Preflight (OPTIONS) — must respond before auth
    # ============================================================
    if event.get('httpMethod') == 'OPTIONS' or event.get('requestContext', {}).get('http', {}).get('method') == 'OPTIONS':
        return {
            'statusCode': 200,
            'headers': CORS_HEADERS,
            'body': ''
        }

    # ============================================================
    # Handle CORS Preflight (OPTIONS) — must respond before auth
    # ============================================================
    if event.get('httpMethod') == 'OPTIONS' or event.get('requestContext', {}).get('http', {}).get('method') == 'OPTIONS':
        return {
            'statusCode': 200,
            'headers': CORS_HEADERS,
            'body': ''
        }

    try:
        # ============================================================
        # STEP 0: Fetching API Key
        # ============================================================
        logger.info("Received request", extra={"event": event})
        headers = event.get('headers') or {}

        api_key = None

        for key,value in headers.items():
            if key.lower()=="x-api-key":
                api_key = value
                break
    

        # ============================================================
        # STEP 1: Authenticate Request
        # ============================================================
        is_authenticated, user_info, auth_error = authenticate_request(event)
        
        if not is_authenticated:
            logger.warning("Authentication failed", extra={"error": auth_error})
            metrics.add_metric(name="AuthenticationFailed", unit=MetricUnit.Count, value=1)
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
        # STEP 1.5: Route /download/{job_id} to download handler
        # ALB sends the raw path in event['path']; API Gateway uses event['rawPath']
        # ============================================================
        request_path = (event.get('path') or event.get('rawPath') or '').rstrip('/')
        if request_path.startswith('/download/'):
            path_parts = request_path.strip('/').split('/')
            download_job_id = path_parts[1] if len(path_parts) >= 2 else None
            if not download_job_id:
                return {
                    'statusCode': 400,
                    'headers': {'Content-Type': 'application/json'},
                    'body': json.dumps({'error': 'Missing job_id in download path. Use /download/{job_id}'}),
                    'isBase64Encoded': False
                }
            logger.info("Routing to download handler", extra={"job_id": download_job_id})
            write_audit_log(event, download_job_id, "SUCCESS", None)
            return handle_download_request(download_job_id)

        # Extract job_id from path parameters (API Gateway sends as 'jobId')
        path_parameters = event.get('pathParameters', {})
        job_id = path_parameters.get('jobId') or path_parameters.get('job_id')  # Support both formats
        
        if not job_id:
            logger.warning("Missing job_id in path parameters")
            metrics.add_metric(name="ValidationError", unit=MetricUnit.Count, value=1)
            write_audit_log(event,None, "FAILED", "Job ID Missing")

            return {
                'statusCode': 400,
                'headers': CORS_HEADERS,
                'body': json.dumps({
                    'error': 'Missing job_id in path parameters'
                })
            }
        
          # Set global logging context
        logger.append_keys(job_id=job_id)
        logger.info("Processing job status request")  # Now includes job_id automatically
        # logger.info("Processing job status request", extra={"job_id": job_id})
        
        # Get job status from DynamoDB
        job_data = get_job_status(job_id)
        
        if job_data is None:
            logger.error("Job Data is None",extra={"job_data" : job_data})
            write_audit_log(event, job_id, "FAILED", "Job Data is None")
            return {
                'statusCode': 404,
                'headers': CORS_HEADERS,
                'body': json.dumps({
                    'error': 'Job not found',
                    'job_id': job_id
                })
            }
        
        # Check if job is completed
        logger.info("Job Status", extra={"job_id": job_data['status']})
        if job_data['status'] != 'COMPLETED':
            # If PENDING, check if file actually made it to S3 after 15s grace period
            if job_data['status'] == 'PENDING':
                from datetime import datetime, timezone
                created_at_str = job_data.get('created_at', '')
                try:
                    created_at = datetime.fromisoformat(created_at_str.replace('Z', '+00:00'))
                    logger.info("Created at", extra={"job_id creation": created_at})
                    elapsed = (datetime.now(timezone.utc) - created_at).total_seconds()
                    logger.info("Elapsed time", extra={"job_id": job_id, "elapsed": elapsed})

                    if elapsed > FILE_PENDING_TIMEOUT_SECONDS:
                        logger.info("Checking for file existence in S3 after timeout", extra={"job_id": job_id})
                        files = job_data.get('files', [])
                        logger.info("Files to check", extra={"job_id": job_id, "files": files})
                        all_missing = all(
                            not is_file_in_s3(S3_BUCKET_NAME, f['s3_key'])
                            for f in files if f.get('s3_key')
                        )
                        logger.info("File existence check completed", extra={"job_id": job_id, "all_missing": all_missing})
                        if all_missing:
                            logger.warning("Files not found in S3 after timeout — possible virus or extension mismatch", extra={"job_id": job_id})
                            metrics.add_metric(name="FileMissingAfterTimeout", unit=MetricUnit.Count, value=1)
                            return {
                                'statusCode': 422,
                                'headers': CORS_HEADERS,
                                'body': json.dumps({
                                    'job_id': job_id,
                                    'status': 'BLOCKED',
                                    'message': 'File may contain a virus or has a mismatched extension. Upload was rejected.'
                                })
                            }
                except Exception as e:
                    logger.warning("Timeout check failed — skipping BLOCKED check", extra={"job_id": job_id, "error": str(e)})

            return {
                'statusCode': 200,
                'headers': CORS_HEADERS,
                'body': json.dumps({
                    'error': 'Job not completed yet',
                    'status': job_data['status'],
                    'job_id': job_id
                })
            }
        
        # Return final_result directly (already parsed in get_job_status)
        final_result = job_data.get('result', {})

        logger.info("Final Result Fetched",extra = {"final_result" : final_result})
        logger.info("Job status request successful", extra={
            "job_id": job_id,
            "status": job_data['status']
        })
        metrics.add_metric(name="RequestSuccess", unit=MetricUnit.Count, value=1)
        write_audit_log(event, job_id , "SUCCESS", None)
        
        output_format = job_data.get('input_schema', {}).get('outputFormat', '')
        version = job_data.get('input_schema',{}).get('version','')
        logger.info("download_url : %s",job_data.get('download_url'))
        logger.info("output format : %s",output_format)
        logger.info("version : %s",version)
        if (
            job_data.get('download_url')
            and output_format == 'excel'
            and version in ['1', '2', '2e', '3', '6']
        ):
            download_url = job_data.get('download_url')
            if isinstance(final_result, dict):
                final_result["download_url"] = download_url
            elif isinstance(final_result, list):
                for item in final_result:
                    if isinstance(item, dict):
                        item["download_url"] = download_url

        body = json.dumps(final_result, default=str)
        body_size = len(body.encode('utf-8'))
        logger.info("Response payload size", extra={
            "job_id": job_id,
            "response_size_bytes": body_size,
            "response_size_mb": round(body_size / (1024 * 1024), 2),
        })

        if str(version) == '3' and body_size > MAX_RESPONSE_BYTES:
            logger.warning("Response too large to inline — returning download_url only", extra={
                "job_id": job_id,
                "response_size_bytes": body_size,
                "response_size_mb": round(body_size / (1024 * 1024), 2),
            })
            metrics.add_metric(name="ResultTooLargeToInline", unit=MetricUnit.Count, value=1)
            download_url = job_data.get('download_url') or build_alb_download_url(job_id)
            body = json.dumps({
                'job_id': job_id,
                'status': job_data['status'],
                'result_too_large': True,
                'message': 'Result too large to return. Use download_url to get the Excel.',
                'download_url': download_url
            }, default=str)

        return {
            'statusCode': 200,
            'headers': CORS_HEADERS,
            'body': body
        }
        
    except Exception as e:
        logger.exception("Unexpected error processing request")
        metrics.add_metric(name="RequestError", unit=MetricUnit.Count, value=1)
        write_audit_log(event, job_id, "FAILED", "Unexpected Error")
        return {
            'statusCode': 500,
            'headers': CORS_HEADERS,
            'body': json.dumps({
                'error': 'Internal server error',
                'message': str(e)
            })
        }
