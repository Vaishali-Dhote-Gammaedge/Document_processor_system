"""
AWS Helper Utilities.

Provides helper functions for AWS services:
- S3 (download/upload)
- DynamoDB (read/write)
- Secrets Manager (retrieve secrets)

Used by the Lambda handler for AWS integrations.
"""

import boto3
from botocore.exceptions import ClientError
from typing import Dict, Any, Optional

from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")


class S3Helper:
    """Helper for S3 operations."""
    
    def __init__(self, region_name: str = "us-east-1"):
        """Initialize S3 helper."""
        self.client = boto3.client('s3', region_name=region_name)
    
    def download_file(self, bucket: str, key: str) -> bytes:
        """
        Download file from S3.
        
        Args:
            bucket: S3 bucket name
            key: S3 object key
        
        Returns:
            File content as bytes
        
        Raises:
            ClientError: If download fails
        """
        logger.info(f"Attempting to download from s3:",{
            "bucket": bucket,
            "key": key
        })
        try:
            response = self.client.get_object(Bucket=bucket, Key=key)
            file_bytes = response['Body'].read()
            logger.info(f"Downloaded {len(file_bytes)} bytes from s3://{bucket}/{key}")
            return file_bytes
        
        except ClientError as e:
            logger.error(f"Failed to download from S3: {str(e)}")
            raise
    
    def upload_file(self, bucket: str, key: str, data: bytes, content_type: Optional[str] = None):
        """
        Upload file to S3.
        
        Args:
            bucket: S3 bucket name
            key: S3 object key
            data: File content as bytes
            content_type: Optional content type
        
        Raises:
            ClientError: If upload fails
        """
        try:
            kwargs = {'Bucket': bucket, 'Key': key, 'Body': data}
            if content_type:
                kwargs['ContentType'] = content_type
            
            self.client.put_object(**kwargs)
            logger.info(f"Uploaded {len(data)} bytes to s3://{bucket}/{key}")
        
        except ClientError as e:
            logger.error(f"Failed to upload to S3: {str(e)}")
            raise

    def delete_file(self, bucket: str, key: str):
        """
        Delete an object from S3 (used to clean up temporary files).

        Args:
            bucket: S3 bucket name
            key: S3 object key

        Raises:
            ClientError: If deletion fails
        """
        try:
            self.client.delete_object(Bucket=bucket, Key=key)
            logger.info(f"Deleted s3://{bucket}/{key}")

        except ClientError as e:
            logger.error(f"Failed to delete from S3: {str(e)}")
            raise


class DynamoDBHelper:
    """Helper for DynamoDB operations."""
    
    def __init__(self, region_name: str = "us-east-1"):
        """Initialize DynamoDB helper."""
        self.resource = boto3.resource('dynamodb', region_name=region_name)
    
    def get_item(self, table_name: str, key: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Get item from DynamoDB table.
        
        Args:
            table_name: DynamoDB table name
            key: Primary key (e.g., {'job_id': 'abc123'})
        
        Returns:
            Item dictionary or None if not found
        """
        try:
            table = self.resource.Table(table_name)
            response = table.get_item(Key=key)
            return response.get('Item')
        
        except ClientError as e:
            logger.error(f"Failed to get item from DynamoDB: {str(e)}")
            raise
    
    def put_item(self, table_name: str, item: Dict[str, Any]):
        """
        Put item into DynamoDB table.
        
        Args:
            table_name: DynamoDB table name
            item: Item to store

        """
        try:
            table = self.resource.Table(table_name)
            table.put_item(Item=item)
            logger.info(f"Stored item in {table_name}")
        
        except ClientError as e:
            logger.error(f"Failed to put item to DynamoDB: {str(e)}")
            raise
    
    def update_item(
        self,
        table_name: str,
        key: Dict[str, Any],
        update_expression: str,
        expression_values: Dict[str, Any],
        expression_names: Optional[Dict[str, str]] = None,
        condition_expression: Optional[str] = None
    ):
        """
        Update item in DynamoDB table.
        
        Args:
            table_name: DynamoDB table name
            key: Primary key
            update_expression: DynamoDB update expression
            expression_values: Expression attribute values
            expression_names: Expression attribute names (optional)
            condition_expression: Conditional expression for atomic updates (optional)
        """
        try:
            table = self.resource.Table(table_name)
            
            kwargs = {
                'Key': key,
                'UpdateExpression': update_expression,
                'ExpressionAttributeValues': expression_values
            }
            
            if expression_names:
                kwargs['ExpressionAttributeNames'] = expression_names
            
            if condition_expression:
                kwargs['ConditionExpression'] = condition_expression
            
            table.update_item(**kwargs)
            logger.info(f"Updated item in {table_name}")
        
        except ClientError as e:
            logger.error(f"Failed to update item in DynamoDB: {str(e)}")
            raise


class SecretsManagerHelper:
    """Helper for AWS Secrets Manager."""
    
    def __init__(self, region_name: str = "us-east-1"):
        """Initialize Secrets Manager helper."""
        self.client = boto3.client('secretsmanager', region_name=region_name)
    
    def get_secret(self, secret_name: str) -> Dict[str, Any]:
        """
        Get secret from AWS Secrets Manager.
        
        Args:
            secret_name: Secret name or ARN
        
        Returns:
            Secret value as dictionary
        
        Raises:
            ClientError: If retrieval fails
        """
        try:
            response = self.client.get_secret_value(SecretId=secret_name)
            
            if 'SecretString' in response:
                import json
                return json.loads(response['SecretString'])
            else:
                raise ValueError("Secret is not a string (binary secrets not supported)")
        
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'ResourceNotFoundException':
                logger.error(f"Secret '{secret_name}' not found")
            elif error_code == 'AccessDeniedException':
                logger.error(f"Access denied to secret '{secret_name}'")
            else:
                logger.error(f"Failed to retrieve secret: {str(e)}")
            raise
