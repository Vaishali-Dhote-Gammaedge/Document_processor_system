"""
Secrets Service for Event Triggered Processor Lambda
Handles AWS Secrets Manager integration - loads secrets into env at startup.
"""

import os
import json
import boto3
from aws_lambda_powertools import Logger

logger = Logger(service="secrets-service", child=True)

def load_secrets_from_aws():
    try:
        AWS_REGION = os.environ.get('AWS_REGION', 'eu-west-3')
        secret_name = os.environ['SECRETS_NAME']
        
        secrets_client = boto3.client('secretsmanager', region_name=AWS_REGION)
        
        logger.info(f"Loading secrets from AWS Secrets Manager: {secret_name}")
        
        response = secrets_client.get_secret_value(SecretId=secret_name)
        
        if 'SecretString' in response:
            secret_dict = json.loads(response['SecretString'])
            for key, value in secret_dict.items():
                os.environ[key] = value
                logger.info(f"Loaded secret key: {key}")
            logger.info(f"Successfully loaded {len(secret_dict)} secrets from AWS Secrets Manager")
            return secret_dict
        else:
            logger.error("Secret is binary, not string format")
            raise ValueError("Secret must be stored as JSON string")
            
    except Exception as e:
        logger.error(f"Failed to load secrets: {str(e)}")
        raise