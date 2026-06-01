"""
Audit Service for API Request Logging
Project: Olympus
Owner: Deepak Kumar Singh

Logs all API requests to DynamoDB for compliance and analytics.
"""

import os
import uuid
from datetime import datetime, timedelta
from typing import Dict, Any, Optional

import boto3
from botocore.exceptions import ClientError
from aws_lambda_powertools import Logger

# Initialize Logger
logger = Logger(service="audit-service", child=True)

# AWS Clients
dynamodb = boto3.resource('dynamodb')

# Environment Variables
AUDIT_LOG_TABLE = os.environ.get('AUDIT_LOG_TABLE')
AUDIT_LOG_TTL_DAYS = int(os.environ.get('AUDIT_LOG_TTL_DAYS', '90'))

# DynamoDB Table
audit_log_table = dynamodb.Table(AUDIT_LOG_TABLE) if AUDIT_LOG_TABLE else None


def hash_token(token: str) -> str:
    """
    Hash token for privacy (only first 8 chars + SHA256)
    
    Args:
        token: Full token string
    
    Returns:
        Hashed token representation
    """
    import hashlib
    if not token or len(token) < 8:
        return "INVALID"
    
    # Store first 8 chars + SHA256 hash
    prefix = token[:8]
    hash_suffix = hashlib.sha256(token.encode('utf-8')).hexdigest()[:16]
    return f"{prefix}...{hash_suffix}"


def hash_api_key(api_key: str) -> str:
    """
    Hash API key for privacy (only first 8 chars)
    
    Args:
        api_key: Full API key
    
    Returns:
        Hashed API key (first 8 chars)
    """
    if not api_key or len(api_key) < 8:
        return "INVALID"
    return api_key[:8] + "..." + api_key[-4:]


def write_audit_log(
    event: Dict[str, Any],
    job_id: Optional[str] = None,
    status: str = "SUCCESS",
    error_message: Optional[str] = None
) -> bool:
    """
    Write audit log entry to DynamoDB
    
    Args:
        event: Lambda event object
        user_info: User authentication info (user_id, email, token)
        job_id: Job ID if request created a job
        status: Request status (SUCCESS, FAILED, UNAUTHORIZED)
        error_message: Error message if request failed
    
    Returns:
        True if logged successfully
    """
    if not audit_log_table:
        logger.warning("Audit log table not configured")
        return False
    
    try:
        # Generate request ID
        request_id = str(uuid.uuid4())
        logger.info(f"Request_ID Generated : {request_id}")
        now = datetime.utcnow()
        timestamp = now.isoformat() + 'Z'
        
        # Calculate TTL (90 days from now)
        ttl_date = now + timedelta(days=AUDIT_LOG_TTL_DAYS)
        ttl = int(ttl_date.timestamp())
        logger.info(f"TTL : {ttl}")
        
        # Extract API key from headers
        headers = event.get('headers') or {}
        api_key = None
        
        for key, value in headers.items():
            if key.lower() == 'x-api-key':
                api_key = value
                break

        requestContext = event.get('requestContext') or {}

        endpoint = "UNKNOWN"
        source_ip = "UNKNOWN"

        #Extract endpoint info
        if requestContext:
            http_method = requestContext.get('httpMethod','UNKNOWN')
            resource_path = requestContext.get('resourcePath','UNKNOWN')
            endpoint = f"{http_method}{resource_path}"

        #Extract source IP
        source_identity = requestContext.get('identity') or {}
        source_ip = source_identity.get('sourceIp','UNKNOWN')


        
        # Build audit log item
        item = {
            'request_id': request_id,
            'timestamp': timestamp,
            'endpoint': endpoint,
            'status': status,
            'source_ip': source_ip,
            'ttl': ttl
        }
        
        
        # Add API key hash if present
        if api_key:
            item['api_key'] = hash_api_key(api_key)
        
        # Add job ID if provided
        if job_id:
            item['job_id'] = job_id
        
        # Add error message if present
        if error_message:
            item['error_message'] = error_message[:500]  # Truncate long errors
        
        # Write to DynamoDB
        logger.debug("Final audit log item",extra={"item" : item})
        audit_log_table.put_item(Item=item)
        
        logger.info("Audit log written", extra={
            "request_id": request_id,
            "user_id": item.get('user_id'),
            "endpoint": endpoint,
            "status": status
        })
        
        return True
        
    except ClientError :
        logger.exception("DynamoDB error writing audit log")
        return False
    except Exception :
        logger.exception("Unexpected error writing audit log")
        return False


def query_user_audit_logs(user_id: str, start_date: Optional[str] = None, limit: int = 100) -> list:
    """
    Query audit logs for a specific user
    
    Args:
        user_id: Azure AD user ID
        start_date: Optional ISO 8601 start date filter
        limit: Maximum number of records to return
    
    Returns:
        List of audit log items
    """
    if not audit_log_table:
        logger.warning("Audit log table not configured")
        return []
    
    try:
        # Query using GSI (user_id-timestamp-index)
        query_params = {
            'IndexName': 'user_id-timestamp-index',
            'KeyConditionExpression': '#user_id = :user_id',
            'ExpressionAttributeNames': {
                '#user_id': 'user_id'
            },
            'ExpressionAttributeValues': {
                ':user_id': user_id
            },
            'Limit': limit,
            'ScanIndexForward': False  # Most recent first
        }
        
        # Add start date filter if provided
        if start_date:
            query_params['KeyConditionExpression'] += ' AND #timestamp >= :start_date'
            query_params['ExpressionAttributeNames']['#timestamp'] = 'timestamp'
            query_params['ExpressionAttributeValues'][':start_date'] = start_date
        
        response = audit_log_table.query(**query_params)
        
        items = response.get('Items', [])
        
        logger.info("Audit logs queried", extra={
            "user_id": user_id,
            "count": len(items)
        })
        
        return items
        
    except ClientError as e:
        logger.error("DynamoDB error querying audit logs", extra={"error": str(e)})
        return []
    except Exception as e:
        logger.error("Unexpected error querying audit logs", extra={"error": str(e)})
        return []