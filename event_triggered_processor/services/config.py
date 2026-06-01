"""
Azure Configuration Service.

Manages Azure credentials and configuration for:
- Azure Text Analytics (PII redaction)
- Azure OpenAI (LLM)
- Bearer token authentication

Based on: src/missing_info/core/config.py
Adapted for AWS Lambda environment (uses Secrets Manager).
"""

import os
import json
from dataclasses import dataclass
from typing import Optional, Dict, Any
import boto3
from botocore.exceptions import ClientError


@dataclass
class AzureConfig:
    """
    Azure configuration with credentials.
    
    Supports loading from:
    1. AWS Secrets Manager (production)
    2. Environment variables (development)
    3. .env file (local testing)
    
    Required credentials:
        - AZURE_CLIENT_ID: Azure AD application client ID
        - AZURE_TENANT_ID: Azure AD tenant ID
        - AZURE_CLIENT_SECRET: Azure AD application client secret
        - AZURE_TEXT_ANALYTICS_ENDPOINT: Azure Text Analytics endpoint
        - AZURE_OPENAI_ENDPOINT: Azure OpenAI endpoint
        - AZURE_OPENAI_API_VERSION: API version (e.g., "2024-02-15-preview")
        - AZURE_OPENAI_DEPLOYMENT: Model deployment name
    """
    
    # Azure AD credentials
    client_id: str
    tenant_id: str
    client_secret: str
    
    # Azure Text Analytics (for redaction)
    text_analytics_endpoint: str
    
    # Azure OpenAI (for LLM)
    openai_endpoint: str
    openai_api_version: str
    openai_deployment: str
    
    # Bearer token configuration
    token_url: str
    scope: str
      # Optional configuration
    language: str = "en"
    enable_caching: bool = True
    max_retries: int = 3
    timeout_seconds: int = 300
    llm_provider: str = "azure"  # or "bedrock"
    
    # SSL certificate path (for corporate proxies)
    cert_path: Optional[str] = None
      # Gateway configuration (for network-restricted environments)
    gateway_endpoint: Optional[str] = None
    gateway_api_key: Optional[str] = None
    
    @property
    def use_gateway(self) -> bool:
        """Auto-detect if Gateway should be used (if endpoint is configured)."""
        return bool(self.gateway_endpoint and self.gateway_api_key)

    @classmethod
    def from_secrets_manager(cls, secret_name: str, region_name: str = "us-west-3") -> "AzureConfig":
        """
        Load configuration from AWS Secrets Manager.
        
        This is the preferred method for production Lambda functions.
        
        Args:
            secret_name: Name or ARN of the secret in Secrets Manager
            region_name: AWS region (default: us-east-1)
        
        Returns:
            AzureConfig instance
        
        Raises:
            ValueError: If secret not found or missing required fields
        """
        try:
            client = boto3.client('secretsmanager', region_name=region_name)
            response = client.get_secret_value(SecretId=secret_name)
            
            if 'SecretString' in response:
                secret_data = json.loads(response['SecretString'])
            else:
                raise ValueError("Secret is not a string (binary secrets not supported)")
            
            # Extract required fields
            return cls._from_dict(secret_data)
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'ResourceNotFoundException':
                raise ValueError(f"Secret '{secret_name}' not found in Secrets Manager")
            elif error_code == 'AccessDeniedException':
                raise ValueError(f"Access denied to secret '{secret_name}'")
            else:
                raise ValueError(f"Failed to retrieve secret: {str(e)}")

    @classmethod
    def from_env(cls, env_path: Optional[str] = None) -> "AzureConfig":
        """
        Load configuration from environment variables.
        
        Optionally loads from .env file first (for local development).
        
        Args:
            env_path: Path to .env file (optional)
        
        Returns:
            AzureConfig instance
        
        Raises:
            ValueError: If required environment variables are missing
        """
        # Try to load .env file if path provided
        if env_path:
            try:
                from dotenv import load_dotenv
                load_dotenv(env_path)
            except ImportError:
                pass  # python-dotenv not installed, skip
          # Build dict from environment variables
        env_data = {
            'client_id': os.getenv('AZURE_CLIENT_ID'),
            'tenant_id': os.getenv('AZURE_TENANT_ID'),
            'client_secret': os.getenv('AZURE_CLIENT_SECRET'),
            'text_analytics_endpoint': os.getenv('AZURE_TEXT_ANALYTICS_ENDPOINT'),
            'openai_endpoint': os.getenv('AZURE_OPENAI_ENDPOINT'),
            'openai_api_version': os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-15-preview'),
            'openai_deployment': os.getenv('AZURE_OPENAI_DEPLOYMENT'),
            'token_url': os.getenv('AZURE_BEARER_TOKEN_URL'),
            'scope': os.getenv('AZURE_AD_SCOPE'),
            'language': os.getenv('AZURE_LANGUAGE', 'en'),            
            'cert_path': os.getenv('SSL_CERT_PATH'),
            # Gateway configuration (check ENV first, then Secrets Manager)
            'gateway_endpoint': os.getenv('AZURE_GATEWAY_ENDPOINT'),
            'gateway_api_key': os.getenv('AZURE_GATEWAY_API_KEY'),  # Will be fetched from secrets if not in ENV
        }
        
        return cls._from_dict(env_data)

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "AzureConfig":
        """
        Create config from dictionary.
        
        Args:
            data: Dictionary with configuration values
        
        Returns:
            AzureConfig instance
        
        Raises:
            ValueError: If required fields are missing
        """
        # Validate required fields
        required_fields = [
            'client_id', 'tenant_id', 'client_secret',
            'text_analytics_endpoint', 'openai_endpoint',
            'openai_api_version', 'openai_deployment',
            'token_url', 'scope'
        ]
        
        missing_fields = [field for field in required_fields if not data.get(field)]
        
        if missing_fields:
            raise ValueError(
                f"Missing required configuration fields: {', '.join(missing_fields)}\n"
                f"Please check your AWS Secrets Manager configuration or environment variables."
            )
          # Create config instance
        return cls(
            client_id=data['client_id'],
            tenant_id=data['tenant_id'],
            client_secret=data['client_secret'],
            text_analytics_endpoint=data['text_analytics_endpoint'].rstrip('/'),
            openai_endpoint=data['openai_endpoint'].rstrip('/'),
            openai_api_version=data['openai_api_version'],
            openai_deployment=data['openai_deployment'],
            token_url=data['token_url'],
            scope=data['scope'],
            language=data.get('language', 'en'),
            enable_caching=data.get('enable_caching', True),
            max_retries=int(data.get('max_retries', 3)),
            timeout_seconds=int(data.get('timeout_seconds', 300)),           
            cert_path=data.get('cert_path'),
            # Gateway configuration
            gateway_endpoint=data.get('gateway_endpoint'),
            gateway_api_key=data.get('gateway_api_key'),
        )

    def validate(self) -> None:
        """
        Validate configuration values.
        
        Raises:
            ValueError: If configuration is invalid
        """
        # Validate client ID
        if not self.client_id or len(self.client_id) < 10:
            raise ValueError("Invalid AZURE_CLIENT_ID")
        
        # Validate tenant ID
        if not self.tenant_id or len(self.tenant_id) < 10:
            raise ValueError("Invalid AZURE_TENANT_ID")
        
        # Validate client secret
        if not self.client_secret or len(self.client_secret) < 10:
            raise ValueError("Invalid AZURE_CLIENT_SECRET")
        
        # Validate endpoints
        if not self.text_analytics_endpoint.startswith("https://"):
            raise ValueError("AZURE_TEXT_ANALYTICS_ENDPOINT must start with https://")
        
        if not self.openai_endpoint.startswith("https://"):
            raise ValueError("AZURE_OPENAI_ENDPOINT must start with https://")
        
        if not self.token_url.startswith("https://"):
            raise ValueError("AZURE_BEARER_TOKEN_URL must start with https://")
        
        # Validate scope
        if not self.scope:
            raise ValueError("Invalid AZURE_AD_SCOPE")
        
        # Validate retries
        if self.max_retries < 0 or self.max_retries > 10:
            raise ValueError("max_retries must be between 0 and 10")
        
        # Validate timeout
        if self.timeout_seconds < 1 or self.timeout_seconds >= 600:
            raise ValueError("timeout_seconds must be between 1 and 600")

    def __repr__(self) -> str:
        """Safely represent config without exposing secrets."""
        return (
            f"AzureConfig("
            f"client_id='{self.client_id[:8]}...', "
            f"tenant_id='{self.tenant_id[:8]}...', "
            f"text_analytics='{self.text_analytics_endpoint}', "
            f"openai='{self.openai_endpoint}', "
            f"deployment='{self.openai_deployment}', "
            f"language='{self.language}')"
        )


@dataclass
class BedrockConfig:
    """
    AWS Bedrock configuration with credentials.
    
    Supports loading from:
    1. AWS Secrets Manager (production)
    2. Environment variables (development)
    3. .env file (local testing)
    
    Required credentials:
        - AZURE_CLIENT_ID: Azure AD application client ID (for Gateway auth)
        - AZURE_TENANT_ID: Azure AD tenant ID (for Gateway auth)
        - AZURE_CLIENT_SECRET: Azure AD application client secret (for Gateway auth)
        - AZURE_TEXT_ANALYTICS_ENDPOINT: Azure Text Analytics endpoint
        - BEDROCK_MODEL_ID: Bedrock model ID (e.g., "anthropic.claude-3-sonnet-20240229-v1:0")
        - BEDROCK_REGION: AWS region for Bedrock (e.g., "us-east-1")
    """
    
    # Azure AD credentials
    client_id: str
    tenant_id: str
    client_secret: str
    
    # Azure Text Analytics (for redaction)
    text_analytics_endpoint: str
    
    # AWS Bedrock (for LLM)
    bedrock_endpoint: str
    bedrock_api_version: str
    bedrock_deployment: str
    
    # Bearer token configuration
    token_url: str
    scope: str
    
    # Optional configuration
    language: str = "en"
    enable_caching: bool = True
    max_retries: int = 3
    timeout_seconds: int = 300
    max_tokens: int = 100000
    temperature: float = 0.0
    llm_provider: str = "bedrock"
    
    # SSL certificate path (for corporate proxies)
    cert_path: Optional[str] = None
    
    # Gateway configuration (for network-restricted environments)
    gateway_endpoint: Optional[str] = None
    gateway_api_key: Optional[str] = None
    
    @property
    def use_gateway(self) -> bool:
        """Auto-detect if Gateway should be used (if endpoint is configured)."""
        return bool(self.gateway_endpoint and self.gateway_api_key)

    @classmethod
    def from_secrets_manager(cls, secret_name: str, region_name: str = "us-west-3") -> "BedrockConfig":
        """
        Load configuration from AWS Secrets Manager.
        
        This is the preferred method for production Lambda functions.
        
        Args:
            secret_name: Name or ARN of the secret in Secrets Manager
            region_name: AWS region (default: us-west-3)
        
        Returns:
            BedrockConfig instance
        
        Raises:
            ValueError: If secret not found or missing required fields
        """
        try:
            client = boto3.client('secretsmanager', region_name=region_name)
            response = client.get_secret_value(SecretId=secret_name)
            
            if 'SecretString' in response:
                secret_data = json.loads(response['SecretString'])
            else:
                raise ValueError("Secret is not a string (binary secrets not supported)")
            
            # Extract required fields
            return cls._from_dict(secret_data)
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == 'ResourceNotFoundException':
                raise ValueError(f"Secret '{secret_name}' not found in Secrets Manager")
            elif error_code == 'AccessDeniedException':
                raise ValueError(f"Access denied to secret '{secret_name}'")
            else:
                raise ValueError(f"Failed to retrieve secret: {str(e)}")

    @classmethod
    def from_env(cls, env_path: Optional[str] = None) -> "BedrockConfig":
        """
        Load configuration from environment variables.
        
        Optionally loads from .env file first (for local development).
        
        Args:
            env_path: Path to .env file (optional)
        
        Returns:
            BedrockConfig instance
        
        Raises:
            ValueError: If required environment variables are missing
        """
        # Try to load .env file if path provided
        if env_path:
            try:
                from dotenv import load_dotenv
                load_dotenv(env_path)
            except ImportError:
                pass  # python-dotenv not installed, skip
        
        # Build dict from environment variables
        env_data = {
            'client_id': os.getenv('AZURE_CLIENT_ID'),
            'tenant_id': os.getenv('AZURE_TENANT_ID'),
            'client_secret': os.getenv('AZURE_CLIENT_SECRET'),
            'text_analytics_endpoint': os.getenv('AZURE_TEXT_ANALYTICS_ENDPOINT'),
            'bedrock_endpoint': os.getenv('BEDROCK_ENDPOINT'),
            'bedrock_api_version': os.getenv('BEDROCK_API_VERSION', '2024-02-15-preview'),
            'bedrock_deployment': os.getenv('BEDROCK_DEPLOYMENT'),
            'max_tokens': int(os.getenv('BEDROCK_MAX_TOKENS', '60000')),
            'temperature': float(os.getenv('BEDROCK_TEMPERATURE', '0.0')),
            'token_url': os.getenv('AZURE_BEARER_TOKEN_URL'),
            'scope': os.getenv('AZURE_AD_SCOPE'),
            'language': os.getenv('AZURE_LANGUAGE', 'en'),            
            'cert_path': os.getenv('SSL_CERT_PATH'),
            # Gateway configuration (check ENV first, then Secrets Manager)
            'gateway_endpoint': os.getenv('AZURE_GATEWAY_ENDPOINT'),
            'gateway_api_key': os.getenv('AZURE_GATEWAY_API_KEY'),  # Will be fetched from secrets if not in ENV
        }
        
        return cls._from_dict(env_data)

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "BedrockConfig":
        """
        Create config from dictionary.
        
        Args:
            data: Dictionary with configuration values
        
        Returns:
            BedrockConfig instance
        
        Raises:
            ValueError: If required fields are missing
        """
        # Validate required fields
        required_fields = [
            'client_id', 'tenant_id', 'client_secret',
            'text_analytics_endpoint', 'bedrock_endpoint',
            'bedrock_api_version', 'bedrock_deployment',
            'token_url', 'scope'
        ]
        
        missing_fields = [field for field in required_fields if not data.get(field)]
        
        if missing_fields:
            raise ValueError(
                f"Missing required configuration fields: {', '.join(missing_fields)}\n"
                f"Please check your AWS Secrets Manager configuration or environment variables."
            )
        
        # Create config instance
        return cls(
            client_id=data['client_id'],
            tenant_id=data['tenant_id'],
            client_secret=data['client_secret'],
            text_analytics_endpoint=data['text_analytics_endpoint'].rstrip('/'),
            bedrock_endpoint=data['bedrock_endpoint'].rstrip('/'),
            bedrock_api_version=data['bedrock_api_version'],
            bedrock_deployment=data['bedrock_deployment'],
            token_url=data['token_url'],
            scope=data['scope'],
            language=data.get('language', 'en'),
            enable_caching=data.get('enable_caching', True),
            max_retries=int(data.get('max_retries', 3)),
            timeout_seconds=int(data.get('timeout_seconds', 300)),           
            cert_path=data.get('cert_path'),
            # Gateway configuration
            gateway_endpoint=data.get('gateway_endpoint'),
            gateway_api_key=data.get('gateway_api_key'),
        )

    def validate(self) -> None:
        """
        Validate configuration values.
        
        Raises:
            ValueError: If configuration is invalid
        """
        # validate azureAD credentials
        if not self.client_id or len(self.client_id) < 10:
            raise ValueError("Invalid AZURE_CLIENT_ID")
        if not self.tenant_id or len(self.tenant_id) < 10:
            raise ValueError("Invalid AZURE_TENANT_ID")
        if not self.client_secret or len(self.client_secret) < 10:
            raise ValueError("Invalid AZURE_CLIENT_SECRET")
        # Validate endpoints
        if not self.text_analytics_endpoint.startswith("https://"):
            raise ValueError("AZURE_TEXT_ANALYTICS_ENDPOINT must start with https://")
        
        if not self.token_url.startswith("https://"):
            raise ValueError("AZURE_BEARER_TOKEN_URL must start with https://")
        
        # # Validate Bedrock configuration
        # if not self.bedrock_model_id:
        #     raise ValueError("Invalid BEDROCK_MODEL_ID")
        
        # if not self.bedrock_region:
        #     raise ValueError("Invalid BEDROCK_REGION")
        
        # Validate scope
        if not self.scope:
            raise ValueError("Invalid AZURE_AD_SCOPE")
        
        # Validate retries
        if self.max_retries < 0 or self.max_retries > 10:
            raise ValueError("max_retries must be between 0 and 10")
        
        # Validate timeout
        if self.timeout_seconds < 1 or self.timeout_seconds >= 600:
            raise ValueError("timeout_seconds must be between 1 and 600")

    def __repr__(self) -> str:
        """Safely represent config without exposing secrets."""
        return (
            f"BedrockConfig("
            f"client_id='{self.client_id[:8]}...', "
            f"tenant_id='{self.tenant_id[:8]}...', "
            f"text_analytics='{self.text_analytics_endpoint}', "
            f"bedrock_endpoint='{self.bedrock_endpoint}', "
            f"bedrock_api_version='{self.bedrock_api_version}', "
            f"bedrock_deployment='{self.bedrock_deployment}', "
            f"language='{self.language}')"
        )
